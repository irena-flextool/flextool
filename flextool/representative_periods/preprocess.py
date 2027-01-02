"""Main orchestrator for representative periods pre-processing.

Reads time series from a FlexTool Spine database, runs greedy convex hull
clustering, computes convex weights, and writes results back to the database.
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
from spinedb_api import SpineDBAPIError
from flextool._errors import FlexToolConfigError
from flextool.engine.input._input_steps import plain_values
from flextool.input_data import InputData, MapValue
from flextool.input_derivation._fixed_flow_share import shares_of
from flextool.input_writer import (
    WAIT_S,
    AddAlternative,
    AddEntity,
    Change,
    RemoveValues,
    SetActivity,
    SetValue,
    Wait,
    write_input,
)
from flextool.representative_periods import force_include
from flextool.representative_periods.clustering import greedy_convex_hull_clustering
from flextool.representative_periods.netload import (
    build_group_capacities,
    build_netload_matrix,
    demand_match_default_caps,
)
from flextool.representative_periods._built_in_storages import BuiltInStorages, built_in_storages
from flextool.representative_periods._scenario_input import read_scenario
from flextool.representative_periods.netload_inputs import read_netload_inputs, split_series
from flextool.representative_periods.scenario_stack import hidden_by, other_scenarios, place_on_top
from flextool.representative_periods.weights import compute_weight_matrix
from flextool.run_input import refuse_nodal_file
from flextool.scenario_solves import solves_of
from flextool.sqlite_url import as_db_url
from flextool.update_flextool.extensions import shipped_tags

_logger = logging.getLogger(__name__)


def _read_time_series(
    data: InputData,
    storages: BuiltInStorages,
) -> tuple[
    dict[str, list[tuple[str, float]]],
    dict[str, list[tuple[str, float]]],
    dict[str, float],
]:
    """The profile and inflow time series of the scenario in *data*.

    Returns:
        Tuple of ``(profiles, inflows, demand_scalars)``. ``profiles`` and
        ``inflows`` each map entity name to a list of ``(timestep_key, value)``
        pairs (the time-varying series that feed clustering). ``demand_scalars``
        maps node name to its *scalar* (constant) inflow value as a float — the
        constant demand levels dropped from clustering but needed by
        force-include as per-region demand weights ``D_r``.

    Time-varying series are the lists of ``(timestep, value)`` pairs
    (:func:`~flextool.representative_periods.netload_inputs.split_series`: a
    stochastic series or an Array is left out with a message).
    ``plain_values`` returns a scalar float as a *string*; a constant inflow
    has no variation, so it adds nothing to the clustering matrix, and it is
    collected into ``demand_scalars`` instead (coerced via ``float(...)``,
    skipping any value that does not coerce).
    """
    profiles, scalar_profiles = split_series(plain_values(data, "profile", "profile"), "profile")
    inflows, scalar_inflows = split_series(storages.inflows, "inflow", storages.labels)
    # Collect the scalar inflows as demand levels. A scalar comes back as a
    # string from plain_values; coerce and skip anything non-numeric.
    demand_scalars: dict[str, float] = {}
    for k, v in scalar_inflows.items():
        try:
            demand_scalars[k] = float(v)
        except (TypeError, ValueError):
            continue
    if scalar_profiles or scalar_inflows:
        print(
            f"  Skipping {len(scalar_profiles)} scalar profile(s) and "
            f"{len(scalar_inflows)} scalar inflow(s) — clustering only "
            f"considers time-varying series."
        )
    return profiles, inflows, demand_scalars


def _read_region_maps(
    data: InputData,
    storages: BuiltInStorages,
    region_groups: list[str],
    demand_scalars: dict[str, float],
) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, list[str]]]:
    """Build node-group demand-weighting maps for force-include (structural).

    For each named region group, resolve its member nodes via ``group__node``
    membership, then:

    * ``region_profiles[r]`` = ``{profile: weight}`` of the profiles attached (via ``unit__node__profile``)
      to a node that is a member of region ``r``.
    * ``region_demand[r]`` = the scalar demand over region ``r``'s member nodes:
      ``Σ max(0, −demand_scalars[node])`` (demand is negative inflow; a positive
      scalar is supply and adds nothing).
    * ``region_nodes[r]`` = the member node names of region ``r`` (used by the
      per-region force-include mode to filter inflow / demand series per region).

    Purely structural — no name parsing. ``group__node`` is ``(group, node)``;
    ``unit__node__profile`` is ``(unit, node, profile)``.

    Args:
        data: The input of the scenario.
        storages: Its built-in storages.
        region_groups: Names of the region node-groups to weight by.
        demand_scalars: Node name -> scalar demand level (from ``_read_time_series``).

    Returns:
        Tuple of ``(region_profiles, region_demand, region_nodes)``.
    """
    wanted = set(region_groups)

    # region -> set of member node names
    region_node_sets: dict[str, set[str]] = {r: set() for r in region_groups}
    for group_name, node_name in data.entities("group__node"):
        if group_name in wanted:
            region_node_sets[group_name].add(node_name)
            # A built-in storage's state node is in the groups of its node.
            region_node_sets[group_name].update(storages.state_nodes_of.get(node_name, ()))

    # node -> {profile: weight}: 1, and of a unit whose fixed_flow_share splits its output over nodes, the share of each of them, whichever has the profile.
    split = shares_of(data, "output")
    node_profiles: dict[str, list[tuple[str, str, float]]] = {}
    for unit, node_name, profile_name in data.entities("unit__node__profile"):
        shares = split.get(unit, {})
        for node, share in (shares if node_name in shares else {node_name: 1.0}).items():
            node_profiles.setdefault(node, []).append((profile_name, unit, share))

    region_profiles: dict[str, dict[str, float]] = {}
    region_demand: dict[str, float] = {}
    region_nodes: dict[str, list[str]] = {}
    for region in region_groups:
        nodes = region_node_sets[region]
        # A profile counts once in a region, with the largest weight of its units there: each unit's shares in the region added up.
        of_unit: dict[tuple[str, str], dict[str, float]] = {}
        for node_name in sorted(nodes):
            for profile_name, unit, share in node_profiles.get(node_name, []):
                if share > 0.0:
                    of_unit.setdefault((profile_name, unit), {})[node_name] = share
        profs: dict[str, float] = {}
        for (profile_name, _unit), at in of_unit.items():
            profs[profile_name] = max(profs.get(profile_name, 0.0), min(1.0, round(sum(at.values()), 12)))
        region_profiles[region] = profs
        region_nodes[region] = sorted(nodes)
        region_demand[region] = sum(
            max(0.0, -demand_scalars[n]) for n in nodes if n in demand_scalars
        )
        print(
            f"  Region '{region}': {len(nodes)} member node(s), "
            f"{len(profs)} profile(s), D_r = {region_demand[region]:.3f}"
        )

    return region_profiles, region_demand, region_nodes


def _read_timeline(data: InputData) -> tuple[str, list[str]]:
    """The name of the main timeline, the first one with step durations, and its time steps in order."""
    timeline_name, durations = next(iter(plain_values(data, "timeline", "timestep_duration").items()), ("", None))
    if not isinstance(durations, list) or not durations:
        raise FlexToolConfigError(
            f"The scenario '{data.scenario}' has no timeline with time steps (timestep_duration of a timeline).  No periods were selected.")
    print(f"Using timeline: '{timeline_name}' with {len(durations)} timesteps")
    return timeline_name, [entry[0] for entry in durations]


def _written_key_type(data: InputData, timeline_name: str) -> str:
    """The type of the time steps as the keys of a map to write: that of the timeline's own keys (the input has dates and
    durations as text)."""
    for stored in data.values("timeline", "timestep_duration"):
        if stored.entity == (timeline_name,) and isinstance(stored.value, MapValue):
            return stored.value.key_type
    return "str"


def _build_clustering_matrix(
    profiles: dict[str, list[tuple[str, float]]],
    inflows: dict[str, list[tuple[str, float]]],
    timestep_keys: list[str],
    period_length: int,
    labels: dict[str, str] | None = None,
) -> tuple[np.ndarray, int]:
    """Build the clustering matrix from time series data.

    Each time series is split into periods, normalized to [0,1],
    and stacked as features.

    Args:
        profiles: Profile time series (name -> [(key, value), ...]).
        inflows: Inflow time series (name -> [(key, value), ...]).
        timestep_keys: Ordered list of timestep keys from the timeline.
        period_length: Number of timesteps per period, at most those of the timeline.

    Returns:
        Tuple of (C, n_base_periods) where C has shape
        (n_features * period_length, n_base_periods).
    """
    n_total = len(timestep_keys)
    n_base_periods = n_total // period_length
    n_dropped = n_total - n_base_periods * period_length

    if n_dropped > 0:
        print(f"Warning: Dropping {n_dropped} timesteps from end of timeline")

    n_used = n_base_periods * period_length
    key_set = set(timestep_keys[:n_used])

    # Collect all time series into a list of 1D arrays
    all_series: list[np.ndarray] = []
    series_names: list[str] = []

    combined_ts: dict[str, list[tuple[str, float]]] = {}
    for name, data in profiles.items():
        combined_ts[f"profile:{name}"] = data
    for name, data in inflows.items():
        # A built-in storage's inflow is named by its storage (labels, from built_in_storages).
        combined_ts[f"inflow of {labels[name]}" if labels and name in labels else f"inflow:{name}"] = data

    for ts_name, ts_data in combined_ts.items():
        # Build a lookup from key to value
        ts_dict = {k: v for k, v in ts_data}

        # Check if this time series covers the timeline
        available_keys = key_set & ts_dict.keys()
        if len(available_keys) < n_used:
            if len(available_keys) == 0:
                print(f"  Skipping '{ts_name}': no matching timesteps")
                continue
            print(
                f"  Warning: Skipping '{ts_name}': only {len(available_keys)}/{n_used} "
                f"timesteps available"
            )
            continue

        # Extract values in timeline order
        values = np.array([ts_dict[k] for k in timestep_keys[:n_used]], dtype=np.float64)

        # Skip constant time series (no variation, adds no information)
        val_min = values.min()
        val_max = values.max()
        if val_max == val_min:
            print(f"  Skipping '{ts_name}': constant value ({val_min})")
            continue

        # Normalize to [0, 1]
        values = (values - val_min) / (val_max - val_min)

        all_series.append(values)
        series_names.append(ts_name)

    if not all_series:
        raise ValueError("No valid time series found for clustering.")

    print(f"Using {len(all_series)} time series features for clustering")
    for name in series_names:
        print(f"  - {name}")

    # Stack features: each base period d has a feature vector of length
    # (n_features * period_length)
    # Reshape each series to (n_base_periods, period_length) then stack
    feature_blocks: list[np.ndarray] = []
    for values in all_series:
        # Reshape to (n_base_periods, period_length)
        reshaped = values[:n_used].reshape(n_base_periods, period_length)
        feature_blocks.append(reshaped)

    # Stack along feature dimension: (n_base_periods, n_features * period_length)
    feature_matrix = np.hstack(feature_blocks)  # (n_base_periods, n_features * period_length)

    # Transpose to get C of shape (n_features * period_length, n_base_periods)
    C = feature_matrix.T

    print(
        f"Clustering matrix shape: {C.shape} "
        f"({len(all_series)} features x {period_length} timesteps, {n_base_periods} periods)"
    )

    return C, n_base_periods


def _build_timeset_duration_map(
    rep_indices: list[int],
    timestep_keys: list[str],
    period_length: int,
    key_type: str = "str",
) -> MapValue:
    """The map of representative period start keys, of the type *key_type*, to period durations."""
    keys = [timestep_keys[idx * period_length] for idx in rep_indices]
    values = [float(period_length)] * len(rep_indices)
    return MapValue("x", key_type, keys, values)


def _build_weights_map(
    W: np.ndarray,
    rep_indices: list[int],
    timestep_keys: list[str],
    period_length: int,
    n_base_periods: int,
    key_type: str = "str",
) -> MapValue:
    """Build the nested map of representative_period_weights, its keys of the type *key_type*.

    Outer keys = base period starting timesteps.
    Inner keys = representative period starting timesteps.
    Inner values = weights (only non-zero entries are included).

    Both levels carry an ``index_name`` (``base_period`` / ``representative_period``)
    so the self-describing-xlsx export labels the two index columns
    meaningfully instead of falling back to the stochastic-sheet defaults
    (``forecast`` / ``branch_time``); the names round-trip with the map.
    """
    rep_start_keys = [timestep_keys[idx * period_length] for idx in rep_indices]

    outer_keys: list[str] = []
    outer_values: list[MapValue] = []

    for d in range(n_base_periods):
        base_start_key = timestep_keys[d * period_length]

        # Only include non-zero weights (sparse)
        inner_keys: list[str] = []
        inner_values: list[float] = []
        for r_idx, rep_key in enumerate(rep_start_keys):
            weight = float(W[d, r_idx])
            if weight > 1e-10:
                inner_keys.append(rep_key)
                inner_values.append(weight)

        if inner_keys:
            outer_keys.append(base_start_key)
            outer_values.append(
                MapValue("representative_period", key_type, inner_keys, inner_values)
            )

    return MapValue("base_period", key_type, outer_keys, outer_values)


def _write_results_to_db(
    db_url: str,
    timeset_name: str,
    alternative_name: str,
    timeline_name: str,
    timeset_duration: MapValue,
    weights: MapValue,
    solve_period_timesets: dict[str, list],
    *,
    alternative_description: str | None = None,
    place: Change | None = None,
    wait: float | Wait = WAIT_S,
) -> None:
    """Write the selection to the alternative *alternative_name* and point the ``period_timeset`` of the solves at it: whole, in
    one commit, or not at all (``InputWriteError``; an earlier selection in the alternative then stays).

    The timeset gets its values anew, and the ``period_timeset`` values that an earlier run gave other solves in the alternative
    go: this run writes the ones it was asked for.  The database gets the extension *complex solves*, which has the weights, when
    it lacks it.  *place* is the change that puts the alternative into a scenario, if it goes into one.
    *alternative_description* is the text of the alternative; ``None`` gives ``Representative periods: <timeset>``."""
    periods_of = {solve: list(dict.fromkeys(str(entry[0]) for entry in rows))
                  for solve, rows in solve_period_timesets.items() if isinstance(rows, list)}
    timeset = (timeset_name,)
    changes: list[Change] = [
        AddAlternative(alternative_name, alternative_description or f"Representative periods: {timeset_name}"),
        AddEntity("timeset", timeset),
        SetActivity("timeset", timeset, alternative_name, True),
        SetValue("timeset", timeset, "timeline", alternative_name, timeline_name),
        SetValue("timeset", timeset, "timeset_duration", alternative_name, timeset_duration),
        SetValue("timeset", timeset, "representative_period_weights", alternative_name, weights),
        RemoveValues("solve", alternative_name, "period_timeset"),
    ]
    for solve, periods in periods_of.items():
        changes += [SetActivity("solve", (solve,), alternative_name, True),
                    SetValue("solve", (solve,), "period_timeset", alternative_name,
                             MapValue("x", "str", periods, [timeset_name] * len(periods)))]
    if place is not None:
        changes.append(place)
    written = write_input(db_url, changes, f"Representative periods: {timeset_name}", extensions=["complex_solves"], wait=wait)
    for name in written.extensions:
        print(f"Installed the extension {shipped_tags().titles[name]} ({name}): the representative periods need it.")
    for solve, periods in periods_of.items():
        print(f"  Updated solve '{solve}' period_timeset -> '{timeset_name}' for periods {periods}")
    print(f"Wrote {written.changed} items to database")


def _warn_of_the_alternative(db_url: str, data: InputData, alternative: str, solves: list[str], *, written_to: str | None,
                             wait: float | Wait) -> None:
    """Warn of what the write of a selection into an *alternative* that is there does elsewhere, or does not do: other scenarios
    get the new periods too, and the scenario that was read does not when it has the alternative below another selection.
    *written_to* is the scenario that the alternative goes on top of."""
    scenarios = data.whole.scenarios
    if others := other_scenarios(scenarios, alternative, data.scenario, written_to):
        _logger.warning("The alternative '%s' is also in other scenarios, which get the new representative periods too, whatever they had: "
                        "%s.  To keep theirs, give another name with --alternative-name.", alternative, ", ".join(others))
    if written_to != data.scenario and (
            hiding := hidden_by(db_url, scenarios[data.scenario], alternative, solves, wait=wait, also_selections=True)):
        _logger.warning("Scenario '%s' has the alternative '%s', but does not use its representative periods: %s above it in the scenario "
                        "sets the same.  To put it on top, use --add-to-scenario.", data.scenario, alternative,
                        ", ".join(f"'{name}'" for name in hiding))


def preprocess_representative_periods(
    db_url: str,
    scenario_name: str,
    n_rp: int,
    period_length: int,
    *,
    force_peak_load: bool = False,
    force_highest_net_load: bool = False,
    force_window: int | None = None,
    vg_weight: float = 0.5,
    region_groups: list[str] | None = None,
    force_region_scope: bool = False,
    force_region_budget: int | None = None,
    solves: list[str] | None = None,
    alternative_name: str | None = None,
    alternative_description: str | None = None,
    netload_clustering: bool = False,
    vre_penetration: float = 1.0,
    solved_caps: dict[str, float] | None = None,
    add_to_scenario: bool = False,
    new_scenario: str | None = None,
    warn: bool = True,
    wait: float | Wait = WAIT_S,
) -> str:
    """Select representative periods and write results to database.

    Args:
        db_url: Spine database URL (e.g., 'sqlite:///path.sqlite')
        scenario_name: Name of the scenario to read time series from
        n_rp: Number of representative periods to select
        period_length: Length of each period in timesteps (typically hours)
        force_peak_load: Force-include the peak-net-load base period (Flag A).
        force_highest_net_load: Force-include the sustained-net-load base
            period (Flag B — the energy-adequacy fix).
        force_window: Sub-window length (timesteps) for Flag B; ``None`` means
            the whole-period mean.
        vg_weight: Convex blend weight in [0, 1] on the VG-shortfall term of the
            net-load signal; the inflow-demand term gets ``1 - vg_weight``.
        region_groups: Optional list of node-group names for demand-weighting
            the VG term (``Σ_r D_r · mean_{p∈r}(1 - avail)``). ``None`` (default)
            keeps the unweighted system aggregate — the byte-parity path.
        force_region_scope: Opt in to the per-region budgeted force-include mode
            (requires ``region_groups``). ``False`` (default) keeps the
            single system-coincident signal — the byte-parity path. When ``True``,
            net load is scored independently per region group and the forced set
            is chosen by greedy budgeted coverage of each region's worst lull.
        force_region_budget: Cap on the number of forced periods under region
            scope. ``None`` (default) derives a sane cap from ``n_rp`` as
            ``max(1, n_rp // 2)`` so forced periods never dominate the
            representative set; ignored when ``force_region_scope`` is ``False``.
        solves: The solves whose ``period_timeset`` is repointed at the new RP
            timeset. ``None`` (default): the scenario's investment solves (those
            with ``invest_periods``), or every solve with a ``period_timeset``
            when the scenario has no investment solve. A name not
            with a ``period_timeset`` in the scenario raises ``FlexToolConfigError``. The alternative's
            earlier ``period_timeset`` values (of any solve) are removed first,
            so a rerun into the same alternative repoints only these solves.
        alternative_name: Optional override for the output alternative name. It
            also names the ``timeset`` entity (kept equal, as in the default
            path), so distinct overrides yield distinct alternatives *and*
            distinct timeset entities — the guard against two scenarios sharing
            an ``n_rp``/``period_length`` colliding on the same names. ``None``
            (default) derives both from ``n_rp``/``period_length`` (plus any
            force suffix), byte-identical to the current behaviour.
        alternative_description: Optional override for the alternative's
            description text. ``None`` (default) keeps the byte-parity
            ``Representative periods: <timeset>`` string.
        netload_clustering: Opt in to the real-MW net-load clustering matrix
            (``netload.build_netload_matrix`` over demand-match-sized VRE caps)
            instead of the per-series normalized profile/inflow stack. ``False``
            (default) keeps ``_build_clustering_matrix`` — the byte-parity path.
            Single-shot only: iteration-0 demand-match capacities, no solve
            feedback (that is ``netload_iterate``). When ``True`` the default output name is
            ``netload_{n_rp}rp_{period_length}h`` so it never collides with the
            hull path's ``hull_*`` timeset/alternative.
        vre_penetration: Energy-share target passed to
            ``demand_match_default_caps`` when ``netload_clustering`` is ``True``
            (``1.0`` = full-energy VRE match). Ignored on the default path.
        solved_caps: Optional per-investable-VRE-unit TOTAL capacities from a
            prior solve, threaded into ``build_group_capacities`` so the
            net-load signal is built over the *solved* fleet instead of the
            iteration-0 demand-match default. ``None`` (default) reproduces the
            single-shot behaviour byte-for-byte (demand-match caps
            only). Only consulted when ``netload_clustering`` is ``True``; the
            solve-iteration driver (``netload_iterate``) feeds each iteration's
            invested caps back through this argument.
        add_to_scenario: Put the output alternative on top of the scenario too,
            in the same commit, also when it is in the scenario already
            (``scenario_stack.place_on_top``, which refuses when an alternative
            of the user's above it sets the periods of the solves).
        new_scenario: Put it on top of a copy of the scenario with this name,
            in the same commit, in place of *add_to_scenario*; the scenario
            itself stays as it is.  A repeated call finds the copy.
        warn: Warn of the other scenarios that have the alternative, and when
            the scenario has it but does not use it.
        wait: How many seconds a database that another program is using is
            waited for, by the read and by the write.

    Returns:
        Name of the created timeset entity.

    With no force flag set (the default) the forced-index set is empty and both
    the selected ``rep_indices`` and the emitted Maps are byte-identical to the
    pure-hull path — this is the opt-in byte-parity contract.
    """
    if add_to_scenario and new_scenario is not None:
        raise ValueError("a selection goes into the scenario or into a new one, not both")
    for asked, what in ((n_rp, "The number of representative periods"), (period_length, "The length of a representative period in time steps")):
        if asked < 1:
            raise FlexToolConfigError(f"{what} must be at least 1, not {asked}.  No periods were selected.")
    # ------------------------------------------------------------------
    # 1. Read the scenario
    # ------------------------------------------------------------------
    print(f"Reading time series from database (scenario: '{scenario_name}')...")
    data = read_scenario(db_url, scenario_name, wait=wait)
    storages = built_in_storages(data)
    profiles, inflows, demand_scalars = _read_time_series(data, storages)
    print(
        f"  Found {len(profiles)} profiles, {len(inflows)} node inflows, "
        f"{len(demand_scalars)} scalar demand level(s)"
    )

    # ------------------------------------------------------------------
    # 2. Determine timeline and solves
    # ------------------------------------------------------------------
    timeline_name, timestep_keys = _read_timeline(data)
    if period_length > len(timestep_keys):
        raise FlexToolConfigError(
            f"A representative period of {period_length} time steps is longer than the timeline '{timeline_name}', which has "
            f"{len(timestep_keys)}.  Give a period length of at most {len(timestep_keys)} time steps, or a scenario with a longer "
            f"timeline.  No periods were selected.")
    key_type = _written_key_type(data, timeline_name)

    # Read solve period_timeset mappings so we can update them
    solve_period_timesets: dict = plain_values(data, "solve", "period_timeset")

    # The solves to repoint: the named ones, else the scenario's investment
    # solves (those with invest_periods) — a dispatch solve (a full-year
    # check of the invested fleet) keeps its own timeset unless named. A
    # scenario without an investment solve repoints every solve with a
    # period_timeset (representative periods for a dispatch). A requested
    # solve that has no period_timeset in the DB is a user error (typo /
    # wrong scenario) — fail loudly rather than silently no-op.
    if solves is None:
        solves = [info.name for info in solves_of(data)
                  if info.has_invest_periods and info.name in solve_period_timesets]
        if not solves:
            solves = sorted(solve_period_timesets)
    chosen_solves = solves

    def place_of(alternative: str) -> Change | None:
        target = data.scenario if add_to_scenario else new_scenario
        place = None if target is None else place_on_top(
            db_url, data.whole.scenarios, data.scenario, alternative, chosen_solves, wait=wait, new_scenario=new_scenario)
        if warn:
            _warn_of_the_alternative(db_url, data, alternative, chosen_solves, written_to=target, wait=wait)
        return place

    # (before the selection; without a name it is known only after it)
    place = None if alternative_name is None else place_of(alternative_name)
    missing = [s for s in solves if s not in solve_period_timesets]
    if missing:
        with_periods = ", ".join(sorted(solve_period_timesets)) or "none"
        raise FlexToolConfigError(
            f"The representative periods are for the solve(s) {', '.join(missing)}, which have no period_timeset in the scenario "
            f"'{data.scenario}': it is not set, the solve does not exist, or a higher alternative hides it with a null.  "
            f"Solves of the scenario with a period_timeset: {with_periods}.  Nothing was changed.")
    solve_period_timesets = {
        s: solve_period_timesets[s] for s in solves
    }

    # Node-group demand-weighting / per-region maps (only when region
    # groups requested).
    region_profiles: dict[str, dict[str, float]] | None = None
    region_demand: dict[str, float] | None = None
    region_nodes: dict[str, list[str]] | None = None
    if region_groups:
        region_profiles, region_demand, region_nodes = _read_region_maps(
            data, storages, region_groups, demand_scalars
        )

    netload_inputs = read_netload_inputs(data, storages) if netload_clustering else None

    # ------------------------------------------------------------------
    # 3. Build clustering matrix
    # ------------------------------------------------------------------
    print("Building clustering matrix...")
    if netload_clustering:
        # Net-load mode: size the investable VRE fleet by the iteration-0
        # demand-match default UNLESS the caller feeds back a prior solve's
        # capacities via ``solved_caps`` (the solve-iteration driver), then
        # build the real-MW net-load matrix. Same C shape
        # (n_features · period_length, n_base_periods) the hull path emits, so
        # everything downstream (clustering, force-include seeding, weights,
        # DB write) is unchanged.
        default_caps = demand_match_default_caps(
            netload_inputs, timestep_keys, vre_penetration
        )
        caps = build_group_capacities(
            netload_inputs, default_caps, solved_caps=solved_caps
        )
        C, n_base_periods, _agg_names = build_netload_matrix(
            netload_inputs, caps, timestep_keys, period_length
        )
    else:
        C, n_base_periods = _build_clustering_matrix(
            profiles, inflows, timestep_keys, period_length, labels=storages.labels
        )

    # ------------------------------------------------------------------
    # 4. Force-include adequacy-critical base periods (opt-in) — computed
    #    BEFORE clustering so the greedy hull can be SEEDED with them.
    # ------------------------------------------------------------------
    # Under region scope, resolve the None budget to an n_rp-derived cap so
    # forced periods never dominate the representative set (documented default).
    effective_region_budget = force_region_budget
    if force_region_scope and effective_region_budget is None:
        effective_region_budget = max(1, n_rp // 2)
    # Force-include composes independently of the clustering matrix: it operates
    # on the same profiles and inflows, so it runs unchanged in
    # netload mode. NOTE: force-include's net-load definition here
    # (``force_include.build_netload_hourly``, a capacity-UNWEIGHTED
    # ``1 − mean(avail)`` VG signal) DIFFERS from the capacity-weighted real-MW
    # net load the netload clustering matrix uses. Unifying the two into one
    # signal is a deliberate open question left to a later phase; for now each
    # keeps its own definition on purpose.
    forced_indices = force_include.compute_forced_indices(
        profiles,
        inflows,
        timestep_keys,
        period_length,
        n_base_periods,
        force_peak_load=force_peak_load,
        force_highest_net_load=force_highest_net_load,
        force_window=force_window,
        vg_weight=vg_weight,
        region_profiles=region_profiles,
        region_demand=region_demand,
        force_region_scope=force_region_scope,
        force_region_budget=effective_region_budget,
        region_nodes=region_nodes,
    )

    # ------------------------------------------------------------------
    # 4b. Run clustering (seeded by the forced periods when forcing is active)
    # ------------------------------------------------------------------
    # The pure (unseeded) hull is always computed: with no force flag it IS the
    # representative set (byte-parity default path); when forcing is active it is
    # only the naming baseline (how many forced periods displaced a clustered
    # pick). Empty forced set → rep_indices == pure_hull → byte-parity default.
    print(
        f"Running greedy convex hull clustering (selecting {n_rp} from "
        f"{n_base_periods} periods)..."
    )
    pure_hull = sorted(greedy_convex_hull_clustering(C, n_rp))
    print(f"Selected representative period indices: {pure_hull}")

    if not forced_indices:
        rep_indices = pure_hull
        n_forced = 0
    else:
        # Seed the greedy hull with the forced periods so the remaining
        # (n_rp - |forced|) picks are chosen to COMPLEMENT them — the clustering
        # never spends budget on a period a forced extreme already represents.
        # The total stays pinned at n_rp: forced periods consume part of the
        # budget, they never grow it beyond n_rp.
        rep_indices = sorted(
            greedy_convex_hull_clustering(C, n_rp, seed_indices=forced_indices)
        )
        # Suffix count = forced periods that displaced a pure-hull pick (i.e.
        # were not already selected by the unseeded clustering). Zero leaves the
        # pure-hull name untouched, preserving the default-path name.
        n_forced = len(set(forced_indices) - set(pure_hull))

    if forced_indices:
        forced_start_keys = [
            timestep_keys[idx * period_length] for idx in forced_indices
        ]
        print(
            f"Force-include (seeded): forced base periods "
            f"{forced_indices} (starts {forced_start_keys}); "
            f"{n_forced} displaced a clustered pick."
        )
        print(f"Final representative period indices: {rep_indices}")

    # ------------------------------------------------------------------
    # 5. Compute weights
    # ------------------------------------------------------------------
    print("Computing convex weights...")
    W = compute_weight_matrix(C, rep_indices)

    # Compute projection errors for summary
    R = C[:, rep_indices]
    errors = np.array([
        np.linalg.norm(R @ W[d, :] - C[:, d]) for d in range(n_base_periods)
    ])
    mean_error = float(errors.mean())
    max_error = float(errors.max())

    # ------------------------------------------------------------------
    # 6. Build output
    # ------------------------------------------------------------------
    # Naming rule: base is the pure-hull name ``hull_{n_rp}rp_{PL}h``. Append a
    # ``+f{n_forced}`` suffix whenever forced periods displaced a clustered pick
    # (``n_forced > 0`` = forced periods the unseeded hull would not have
    # selected). When ``n_forced == 0`` (default, or a forced index that was
    # already a hull pick) the name is unchanged, preserving byte-parity of the
    # default path and not overwriting the pure-hull timeset.
    suffix = f"+f{n_forced}" if n_forced > 0 else ""
    # Net-load mode gets a distinct ``netload_*`` prefix so its timeset /
    # alternative never collides with the hull path's ``hull_*`` name.
    name_prefix = "netload" if netload_clustering else "hull"
    default_name = f"{name_prefix}_{n_rp}rp_{period_length}h{suffix}"
    if alternative_name is None:
        # Byte-parity default: derive both names from n_rp/period_length.
        alternative_name = default_name
        place = place_of(alternative_name)
    # Tie the timeset ENTITY name to the alternative so distinct callers never
    # collide on the entity either (the entity is not alternative-scoped).
    timeset_name = alternative_name

    timeset_duration_map = _build_timeset_duration_map(
        rep_indices, timestep_keys, period_length, key_type
    )
    weights_map = _build_weights_map(
        W, rep_indices, timestep_keys, period_length, n_base_periods, key_type
    )

    # ------------------------------------------------------------------
    # 7. Print summary (before the write: a selection that cannot be written is in the log)
    # ------------------------------------------------------------------
    print("\n--- Representative Periods Summary ---")
    print(f"  Representative periods selected: {n_rp}")
    print(f"  Mean projection error: {mean_error:.6f}")
    print(f"  Max projection error:  {max_error:.6f}")
    print(f"  Timeset name:     '{timeset_name}'")
    print(f"  Alternative name: '{alternative_name}'")

    rep_start_keys = [timestep_keys[idx * period_length] for idx in rep_indices]
    print(f"  Representative period starts: {rep_start_keys}")

    # ------------------------------------------------------------------
    # 8. Write to the database
    # ------------------------------------------------------------------
    print("Writing results to database...")
    _write_results_to_db(
        db_url,
        timeset_name,
        alternative_name,
        timeline_name,
        timeset_duration_map,
        weights_map,
        solve_period_timesets,
        alternative_description=alternative_description,
        place=place,
        wait=wait,
    )

    return timeset_name


def main() -> None:
    """CLI entry point for representative periods preprocessing."""
    parser = argparse.ArgumentParser(
        description="Select representative periods using greedy convex hull clustering "
        "and write results to a FlexTool Spine database.",
    )
    parser.add_argument(
        "db_url",
        help="Path or Spine database URL of the input database (e.g., 'sqlite:///path/to/db.sqlite')",
    )
    parser.add_argument(
        "scenario",
        help="Name of the scenario to read time series from",
    )
    parser.add_argument(
        "n_rp",
        type=int,
        help="Number of representative periods to select",
    )
    parser.add_argument(
        "period_length",
        type=int,
        help="Length of each period in timesteps (e.g., 24 for daily, 168 for weekly)",
    )
    parser.add_argument(
        "--force-peak-load",
        action="store_true",
        help="Force-include the base period with the highest instantaneous "
        "net load (Flag A, capacity-adequacy).",
    )
    parser.add_argument(
        "--force-highest-net-load",
        action="store_true",
        help="Force-include the base period with the greatest sustained net "
        "load (Flag B, energy-adequacy — the multi-carrier fix).",
    )
    parser.add_argument(
        "--force-window",
        type=int,
        default=None,
        help="Sub-window length in timesteps for the sustained net-load score "
        "(default: whole period).",
    )
    parser.add_argument(
        "--vg-weight",
        type=float,
        default=0.5,
        help="Convex blend weight in [0,1] on the VG-shortfall term of the "
        "net-load signal; the inflow-demand term gets 1 - vg_weight (default: 0.5).",
    )
    parser.add_argument(
        "--region-groups",
        type=str,
        default=None,
        help="Comma-separated node-group names to demand-weight the net-load "
        "VG term (e.g. 'decomp_AUS,decomp_JAP,decomp_KOR'). Omitted → unweighted "
        "system aggregate (byte-parity default).",
    )
    parser.add_argument(
        "--force-region-scope",
        action="store_true",
        help="Score net load PER region group and greedily force each region's "
        "worst lull under a budget cap, instead of forcing the single "
        "system-coincident worst period. Requires --region-groups.",
    )
    parser.add_argument(
        "--force-region-budget",
        type=int,
        default=None,
        help="Max forced periods under --force-region-scope (default: derived "
        "from n_rp as max(1, n_rp // 2)).",
    )
    parser.add_argument(
        "--solves",
        type=str,
        default=None,
        help="Comma-separated solve names whose period_timeset should point at "
        "the new RP timeset (e.g. 'invest_solve'). Omitted → the scenario's "
        "investment solves (those with invest_periods), or every solve with a "
        "period_timeset when it has none. A name absent from the "
        "DB is an error. The alternative's earlier solve repoints are replaced.",
    )
    parser.add_argument(
        "--alternative-name",
        type=str,
        default=None,
        help="Override the output alternative name (also names the timeset "
        "entity). Give distinct scenarios distinct names so they don't collide "
        "on the alternative or the timeset entity. Omitted → derive from "
        "n_rp/period_length (plus any force suffix).",
    )
    parser.add_argument(
        "--alternative-description",
        type=str,
        default=None,
        help="Override the created alternative's description text. Omitted → "
        "'Representative periods: <timeset>'.",
    )
    parser.add_argument(
        "--netload-clustering",
        action="store_true",
        help="Cluster on the real-MW net-load signal (demand − VRE·avail over "
        "demand-match-sized caps) instead of the per-series normalized "
        "profile/inflow stack. Output name defaults to netload_{n_rp}rp_{PL}h. "
        "Single-shot (iteration-0 caps, no solve feedback).",
    )
    parser.add_argument(
        "--vre-penetration",
        type=float,
        default=1.0,
        help="Energy-share target for the demand-match VRE sizing under "
        "--netload-clustering (1.0 = full-energy match; default 1.0). Ignored "
        "without --netload-clustering.",
    )
    place = parser.add_mutually_exclusive_group()
    place.add_argument(
        "--add-to-scenario",
        action="store_true",
        help="Put the alternative on top of the scenario too, also when it is in it already, in one write with the selection. "
        "Refused when an alternative of yours above it sets the periods of the solves.",
    )
    place.add_argument(
        "--new-scenario",
        metavar="NAME",
        default=None,
        help="Make a scenario of this name with the alternatives of the scenario and the new one on top, in one write with the "
        "selection; the scenario itself stays as it is.",
    )

    args = parser.parse_args()
    refuse_nodal_file(args.db_url)
    region_groups = (
        [g.strip() for g in args.region_groups.split(",") if g.strip()]
        if args.region_groups
        else None
    )
    solves = (
        [s.strip() for s in args.solves.split(",") if s.strip()]
        if args.solves
        else None
    )

    try:
        preprocess_representative_periods(
            db_url=as_db_url(args.db_url),
            scenario_name=args.scenario,
            n_rp=args.n_rp,
            period_length=args.period_length,
            force_peak_load=args.force_peak_load,
            force_highest_net_load=args.force_highest_net_load,
            force_window=args.force_window,
            vg_weight=args.vg_weight,
            region_groups=region_groups,
            force_region_scope=args.force_region_scope,
            force_region_budget=args.force_region_budget,
            solves=solves,
            alternative_name=args.alternative_name,
            alternative_description=args.alternative_description,
            netload_clustering=args.netload_clustering,
            vre_penetration=args.vre_penetration,
            add_to_scenario=args.add_to_scenario,
            new_scenario=args.new_scenario,
        )
    except (ValueError, RuntimeError, FlexToolConfigError, SpineDBAPIError) as e:
        # The preprocessor's own refusals (and a database it cannot read): the message is the whole story.  Any
        # other exception is a bug and keeps its traceback.
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    from flextool.cli._console import run_tool

    run_tool(main)
