"""Main orchestrator for representative periods pre-processing.

Reads time series from a FlexTool Spine database, runs greedy convex hull
clustering, computes convex weights, and writes results back to the database.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import spinedb_api as api
from spinedb_api import DatabaseMapping, import_data, Map
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.spinedb_backend._time_series_maps import read_time_series_as_maps

from flextool.engine.input._db_reader import DictMode, params_to_dict
from flextool.input_derivation._fixed_flow_share import given_shares, shares_in_use
from flextool.gui.solve_reader import read_scenario_solves
from flextool.representative_periods import force_include
from flextool.representative_periods.clustering import greedy_convex_hull_clustering
from flextool.representative_periods.netload import (
    build_group_capacities,
    build_netload_matrix,
    demand_match_default_caps,
)
from flextool.representative_periods._built_in_storages import built_in_storages
from flextool.representative_periods.netload_inputs import read_netload_inputs, split_series
from flextool.representative_periods.weights import compute_weight_matrix


def _read_time_series(
    db: DatabaseMapping,
) -> tuple[
    dict[str, list[tuple[str, float]]],
    dict[str, list[tuple[str, float]]],
    dict[str, float],
]:
    """Read profile and inflow time series from the database.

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
    ``params_to_dict`` returns a scalar float as a *string*; a constant inflow
    has no variation, so it adds nothing to the clustering matrix, and it is
    collected into ``demand_scalars`` instead (coerced via ``float(...)``,
    skipping any value that does not coerce).
    """
    raw_profiles = params_to_dict(
        db=db, cl="profile", par="profile", mode=DictMode.DICT
    )
    raw_inflows = params_to_dict(
        db=db, cl="node", par="inflow", mode=DictMode.DICT
    )
    # A built-in storage's inflow, under its state node's name (built_in_storages).
    storages = built_in_storages(db)
    raw_inflows.update(storages.inflows)
    profiles, scalar_profiles = split_series(raw_profiles, "profile")
    inflows, scalar_inflows = split_series(raw_inflows, "inflow", storages.labels)
    # Collect the scalar inflows as demand levels. A scalar comes back as a
    # string from params_to_dict; coerce and skip anything non-numeric.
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
    db: DatabaseMapping,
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

    Purely structural — no name parsing. ``group__node`` ``element_name_list`` is
    ``(group, node)`` (dimension order group=0, node=1); ``unit__node__profile``
    is ``(unit, node, profile)`` (node=1, profile=2).

    Args:
        db: Scenario-filtered database mapping.
        region_groups: Names of the region node-groups to weight by.
        demand_scalars: Node name -> scalar demand level (from ``_read_time_series``).

    Returns:
        Tuple of ``(region_profiles, region_demand, region_nodes)``.
    """
    wanted = set(region_groups)

    # region -> set of member node names
    region_node_sets: dict[str, set[str]] = {r: set() for r in region_groups}
    state_nodes_of = built_in_storages(db).state_nodes_of
    for item in db.get_entity_items(entity_class_name="group__node"):
        group_name, node_name = item["element_name_list"]
        if group_name in wanted:
            region_node_sets[group_name].add(node_name)
            # A built-in storage's state node is in the groups of its node.
            region_node_sets[group_name].update(state_nodes_of.get(node_name, ()))

    # node -> {profile: weight}: 1, and of a unit whose fixed_flow_share splits its output over nodes, the share of each of them, whichever has the profile.
    split = shares_in_use(given_shares(db, "output"))
    node_profiles: dict[str, list[tuple[str, str, float]]] = {}
    for item in db.get_entity_items(entity_class_name="unit__node__profile"):
        unit, node_name, profile_name = item["element_name_list"]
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


def _get_timeline_keys(db: DatabaseMapping) -> list[str]:
    """Determine the main timeline and return ordered timestep keys.

    Reads all timelines and returns the timestep keys from the first one found.
    """
    timelines = params_to_dict(
        db=db, cl="timeline", par="timestep_duration", mode=DictMode.DICT
    )
    if not timelines:
        raise ValueError("No timeline found in the database.")

    # Use the first timeline available
    timeline_name = next(iter(timelines))
    timeline_data = timelines[timeline_name]
    print(f"Using timeline: '{timeline_name}' with {len(timeline_data)} timesteps")

    # timeline_data is a list of (timestep_key, duration) pairs
    timestep_keys = [entry[0] for entry in timeline_data]
    return timestep_keys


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
        period_length: Number of timesteps per period.

    Returns:
        Tuple of (C, n_base_periods) where C has shape
        (n_features * period_length, n_base_periods).
    """
    n_total = len(timestep_keys)
    n_base_periods = n_total // period_length
    n_dropped = n_total - n_base_periods * period_length

    if n_base_periods == 0:
        raise ValueError(
            f"Timeline has {n_total} timesteps but period_length is {period_length}. "
            f"Need at least {period_length} timesteps."
        )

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
) -> Map:
    """Build a Map of representative period start keys to period durations."""
    keys = [timestep_keys[idx * period_length] for idx in rep_indices]
    values = [float(period_length)] * len(rep_indices)
    return Map(keys, values)


def _build_weights_map(
    W: np.ndarray,
    rep_indices: list[int],
    timestep_keys: list[str],
    period_length: int,
    n_base_periods: int,
) -> Map:
    """Build a nested Map of representative_period_weights.

    Outer keys = base period starting timesteps.
    Inner keys = representative period starting timesteps.
    Inner values = weights (only non-zero entries are included).

    Both levels carry an ``index_name`` (``base_period`` / ``representative_period``)
    so the self-describing-xlsx export labels the two index columns
    meaningfully instead of falling back to the stochastic-sheet defaults
    (``forecast`` / ``branch_time``); the names round-trip with the Map.
    """
    rep_start_keys = [timestep_keys[idx * period_length] for idx in rep_indices]

    outer_keys: list[str] = []
    outer_values: list[Map] = []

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
                Map(inner_keys, inner_values, index_name="representative_period")
            )

    return Map(outer_keys, outer_values, index_name="base_period")


def _install_complex_solves(db_url: str) -> None:
    """Install the database extension *complex solves* (it holds ``representative_period_weights``) into the
    database at *db_url* when it lacks it, and say so.  A database at an older data version has every extension
    once it has the definition at all; one without the definition must be migrated first (raises ``RuntimeError``
    naming the command)."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.extensions import install_into, shipped_tags
    from flextool.update_flextool.frozen import read_db_version_ro, sqlite_path_from

    path = sqlite_path_from(db_url)
    version = None if path is None else read_db_version_ro(path)
    if version != FLEXTOOL_DB_VERSION:
        with open_database_mapping(db_url) as db:
            defined = db.get_item("parameter_definition", entity_class_name="timeset",
                                  name="representative_period_weights")
        if not defined:
            raise RuntimeError(f"The database is at data version {version}, without representative_period_weights: "
                               f"migrate it first (flextool-migrate-database {path or db_url}).")
        return
    with open_database_mapping(db_url) as db:
        added = install_into(db, ["complex_solves"])
        if added:
            db.commit_session("Added the extension complex_solves for representative periods")
    for name in sorted(added):
        print(f"Installed the extension {shipped_tags().titles[name]} ({name}): the representative periods need it.")


def _write_results_to_db(
    db_url: str,
    timeset_name: str,
    alternative_name: str,
    timeline_name: str,
    timeset_duration_map: Map,
    weights_map: Map,
    solve_period_timesets: dict,
    alternative_description: str | None = None,
) -> None:
    """Write clustering results to the database in a new alternative.

    Also updates each solve's period_timeset to point to the new RP timeset.
    Opens a NEW connection WITHOUT scenario filter. ``alternative_description``
    overrides the alternative's description text; ``None`` (default) keeps the
    byte-parity ``Representative periods: <timeset>`` string.
    """
    # Clean overwrite (separate connection, committed BEFORE the import below).
    # Spine's ``import_data`` MERGES the indexes of a Map value into any existing
    # value for the same (entity, parameter, alternative) rather than replacing
    # it. Without this purge, re-running the generator into an existing timeset
    # would UNION the fresh representative periods with the stale ones (leaving
    # orphaned periods in ``timeset_duration`` / ``representative_period_weights``).
    # The purge must be its own committed session: a same-session
    # remove-then-import restores the removed item and merges anyway. Scalar
    # params (``timeline``) overwrite cleanly and need no purge.
    with open_database_mapping(db_url) as db:
        db.fetch_all("parameter_value")
        _purged = False
        for _map_param in ("timeset_duration", "representative_period_weights"):
            # A database without the class or the parameter gives no rows; any other error stops the rewrite
            # (a purge read as "nothing to purge" would union the old periods with the new ones).
            _existing = list(
                db.find_parameter_values(
                    entity_class_name="timeset",
                    parameter_definition_name=_map_param,
                )
            )
            for _pv in _existing:
                if (
                    _pv["entity_name"] == timeset_name
                    and _pv["alternative_name"] == alternative_name
                ):
                    _pv.remove()
                    _purged = True
        # The alternative's solve repoints of an earlier run go too: this run
        # writes the ones it was asked for.
        for _pv in db.get_parameter_value_items(entity_class_name="solve", alternative_name=alternative_name):
            if _pv["parameter_definition_name"] == "period_timeset":
                _pv.remove()
                _purged = True
        if _purged:
            db.commit_session(
                f"Clear stale representative periods before rewrite: {timeset_name}"
            )

    _install_complex_solves(db_url)
    with open_database_mapping(db_url) as db:
        # Create alternative
        description = (
            alternative_description
            if alternative_description
            else f"Representative periods: {timeset_name}"
        )
        alternatives = [(alternative_name, description)]

        # Create timeset entity
        entities = [("timeset", timeset_name)]

        # Set parameter values (5-tuple: class, entity, param, value, alternative)
        parameter_values = [
            ("timeset", timeset_name, "timeline", timeline_name, alternative_name),
            ("timeset", timeset_name, "timeset_duration", timeset_duration_map, alternative_name),
            ("timeset", timeset_name, "representative_period_weights", weights_map, alternative_name),
        ]

        # Update each solve's period_timeset to use the new RP timeset
        entity_alternatives = [
            ("timeset", timeset_name, alternative_name, True),
        ]
        for solve_name, pts_data in solve_period_timesets.items():
            # pts_data is a list of (period, timeset) tuples or a Map
            if isinstance(pts_data, list):
                periods = [entry[0] for entry in pts_data]
            elif isinstance(pts_data, api.Map):
                periods = list(pts_data.indexes)
            else:
                continue
            # Replace all timesets with the new RP timeset
            new_map = Map(
                [str(p) for p in periods],
                [timeset_name] * len(periods),
            )
            parameter_values.append(
                ("solve", solve_name, "period_timeset", new_map, alternative_name)
            )
            entity_alternatives.append(
                ("solve", solve_name, alternative_name, True)
            )
            print(f"  Updated solve '{solve_name}' period_timeset -> '{timeset_name}' for periods {[str(p) for p in periods]}")

        count, errors = import_data(
            db,
            alternatives=alternatives,
            entities=entities,
            parameter_values=parameter_values,
            entity_alternatives=entity_alternatives,
        )

        if errors:
            for err in errors:
                print(f"  DB import error: {err}")
            raise RuntimeError(f"Failed to write results: {len(errors)} errors")

        db.commit_session(f"Add representative periods: {timeset_name}")
        print(f"Wrote {count} items to database")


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
            present in the database raises ``ValueError``. The alternative's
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

    Returns:
        Name of the created timeset entity.

    With no force flag set (the default) the forced-index set is empty and both
    the selected ``rep_indices`` and the emitted Maps are byte-identical to the
    pure-hull path — this is the opt-in byte-parity contract.
    """
    # ------------------------------------------------------------------
    # 1. Read from DB with scenario filter
    # ------------------------------------------------------------------
    print(f"Reading time series from database (scenario: '{scenario_name}')...")
    scen_config = api.filters.scenario_filter.scenario_filter_config(scenario_name)
    with open_database_mapping(db_url) as db:
        read_time_series_as_maps(db)   # Spine time series are read as time maps
        api.filters.scenario_filter.scenario_filter_from_dict(db, scen_config)
        db.fetch_all("parameter_value")

        profiles, inflows, demand_scalars = _read_time_series(db)
        storage_labels = built_in_storages(db).labels
        print(
            f"  Found {len(profiles)} profiles, {len(inflows)} node inflows, "
            f"{len(demand_scalars)} scalar demand level(s)"
        )

        # ------------------------------------------------------------------
        # 2. Determine timeline
        # ------------------------------------------------------------------
        timestep_keys = _get_timeline_keys(db)

        # Also read the timeline name for later use
        timelines = params_to_dict(
            db=db, cl="timeline", par="timestep_duration", mode=DictMode.DICT
        )
        timeline_name = next(iter(timelines))

        # Read solve period_timeset mappings so we can update them
        solve_period_timesets: dict = params_to_dict(
            db=db, cl="solve", par="period_timeset", mode=DictMode.DICT
        )

        # The solves to repoint: the named ones, else the scenario's investment
        # solves (those with invest_periods) — a dispatch solve (a full-year
        # check of the invested fleet) keeps its own timeset unless named. A
        # scenario without an investment solve repoints every solve with a
        # period_timeset (representative periods for a dispatch). A requested
        # solve that has no period_timeset in the DB is a user error (typo /
        # wrong scenario) — fail loudly rather than silently no-op.
        if solves is None:
            solves = [info.name for info in read_scenario_solves(db_url, scenario_name)
                      if info.has_invest_periods and info.name in solve_period_timesets]
            if not solves:
                solves = sorted(solve_period_timesets)
        missing = [s for s in solves if s not in solve_period_timesets]
        if missing:
            raise ValueError(
                f"--solves named solve(s) with no period_timeset in the "
                f"database: {missing}. Available solves: "
                f"{sorted(solve_period_timesets)}."
            )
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
                db, region_groups, demand_scalars
            )

        # Net-load inputs are read INSIDE the scenario filter so the builder
        # sees scenario-specific existing caps / invest_method / group flag —
        # the same filtered mapping the profile/inflow reads use above. The
        # returned NetloadInputs dataclass captures the data, so it survives
        # after the mapping closes.
        netload_inputs = read_netload_inputs(db) if netload_clustering else None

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
            profiles, inflows, timestep_keys, period_length, labels=storage_labels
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
    # Tie the timeset ENTITY name to the alternative so distinct callers never
    # collide on the entity either (the entity is not alternative-scoped).
    timeset_name = alternative_name

    timeset_duration_map = _build_timeset_duration_map(
        rep_indices, timestep_keys, period_length
    )
    weights_map = _build_weights_map(
        W, rep_indices, timestep_keys, period_length, n_base_periods
    )

    # ------------------------------------------------------------------
    # 7. Write to DB (new connection, no scenario filter)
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
    )

    # ------------------------------------------------------------------
    # 8. Print summary
    # ------------------------------------------------------------------
    print("\n--- Representative Periods Summary ---")
    print(f"  Representative periods selected: {n_rp}")
    print(f"  Mean projection error: {mean_error:.6f}")
    print(f"  Max projection error:  {max_error:.6f}")
    print(f"  Timeset name:     '{timeset_name}'")
    print(f"  Alternative name: '{alternative_name}'")

    rep_start_keys = [timestep_keys[idx * period_length] for idx in rep_indices]
    print(f"  Representative period starts: {rep_start_keys}")

    return timeset_name


def main() -> None:
    """CLI entry point for representative periods preprocessing."""
    parser = argparse.ArgumentParser(
        description="Select representative periods using greedy convex hull clustering "
        "and write results to a FlexTool Spine database.",
    )
    parser.add_argument(
        "db_url",
        help="Spine database URL (e.g., 'sqlite:///path/to/db.sqlite')",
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

    args = parser.parse_args()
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
            db_url=args.db_url,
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
        )
    except (ValueError, RuntimeError, api.SpineDBAPIError) as e:
        # The preprocessor's own refusals (and a database it cannot read): the message is the whole story.  Any
        # other exception is a bug and keeps its traceback.
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    from flextool.cli._console import run_tool

    run_tool(main)
