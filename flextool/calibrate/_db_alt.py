"""Idempotent write of the per-scenario adequacy-calibration alternative.

Each calibrator iteration needs the current per-node
``energy_margin_adder`` (and its enabling ``energy_margin_method =
inflow_adder``) applied to the model *without editing the fixture's own
alternatives*.  We do that by writing a dedicated calibration alternative
named ``<scenario>_adeq_calib`` and appending it to the scenario's
alternative stack at the TOP rank, so its values WIN over any baseline the
scenario already sets while leaving that baseline untouched.

The writes use :func:`spinedb_api.import_data` with ``on_conflict="replace"``:
a value is written whole, whatever stood there, so re-writing a changed adder
updates the single existing row.  The default (``"merge"``) would join a map
with the stored one, also with one that was removed in the same session, and
time steps of another calibration would stay in the margin.  The first write of a calibration clears the alternative's node
values (``clear=True``), so a re-calibration of the scenario replaces the
earlier one instead of inheriting its adders on the nodes it does not bump.
A calibration that fails puts the earlier node values back
(:func:`calib_alt_node_values` / :func:`restore_calib_alt`), so the database
holds the latest calibration that finished.  Re-writing an *identical* state leaves nothing to commit, which
:meth:`DatabaseMapping.commit_session` signals by raising
:class:`NothingToCommit` — caught and treated as success.

The scenario link is wired SEPARATELY from the parameter import, by adding
only the single new ``(scenario, alt)`` row at the top rank.  We must NOT
route it through ``import_data(scenario_alternatives=...)``: that path
re-derives the scenario's ENTIRE ordered stack and re-yields every existing
link with freshly recomputed *1-based* ranks.  On a database whose stack is
stored with a different rank base (real FlexTool models use *0-based* ranks),
every existing link's rank then shifts by one and collides on the
``(scenario, rank)`` unique key — surfacing as spurious "already a
scenario_alternative" errors for the untouched baseline alternatives.  The
single-row append below is base-agnostic and idempotent (mirrors
``representative_periods.scenario_stack.add_alternative_to_scenario``).

This module never solves and never touches the network beyond the target
SpineDB.
"""

from __future__ import annotations

from collections import defaultdict

from spinedb_api import import_data
from flextool.update_flextool.db_handle import open_database_mapping
from spinedb_api.exception import NothingToCommit
from spinedb_api.parameter_value import Map
from flextool.input_data import MapValue, MapView, load_input
from flextool.sqlite_url import as_db_url

# Suffix appended to a scenario name to form its calibration alternative.
_CALIB_ALT_SUFFIX = "_adeq_calib"


def _adder_map(cells: dict[tuple[str, str], float]) -> Map:
    """Build a 2-D ``(period → time → float)`` Map from per-cell adders.

    *cells* is ``{(period, time): adder}`` (the ``timed`` sizer's output for
    one node).  The nested ``Map`` round-trips through ``import_data`` into the
    ``pdt_energy_margin_adder.csv`` spec the emitter reads, placing each cell's
    value at exactly that invest ``(period, time)``.  Periods and times are
    emitted in sorted order for a deterministic, idempotent write.
    """
    by_period: dict[str, dict[str, float]] = defaultdict(dict)
    for (period, time), value in cells.items():
        by_period[str(period)][str(time)] = float(value)
    periods = sorted(by_period)
    inner_maps = []
    for period in periods:
        times = sorted(by_period[period])
        inner_maps.append(
            Map(times, [by_period[period][t] for t in times], index_name="time")
        )
    return Map(periods, inner_maps, index_name="period")


def calib_alt_name(scenario: str) -> str:
    """Return the calibration alternative name for *scenario*.

    A pure naming helper (``f"{scenario}{_CALIB_ALT_SUFFIX}"``) so callers
    and tests agree on the alternative the calibrator writes into without
    duplicating the string literal.
    """
    return f"{scenario}{_CALIB_ALT_SUFFIX}"


def write_calib_alt(
    url: str,
    scenario: str,
    per_node_adder: "dict[str, float | dict[tuple[str, str], float]]",
    *,
    clear: bool = False,
) -> None:
    """Write (or update) the calibration alternative for *scenario*.

    For every ``node -> adder`` in *per_node_adder*, set both
    ``energy_margin_method = inflow_adder`` and ``energy_margin_adder`` on that
    node under the ``<scenario>_adeq_calib`` alternative, and append that
    alternative to *scenario*'s stack at the top rank (higher rank wins; the
    existing stack is left intact).

    The adder value is EITHER a scalar float (the ``uniform`` sizer — a
    constant per-timestep margin) OR a ``{(period, time): float}`` map (the
    ``timed`` sizer — per-cell margin), written as a 2-D
    ``period → time → float`` :class:`spinedb_api.parameter_value.Map` that
    the emitter ingests as ``pdt_energy_margin_adder.csv``.  Both share the
    idempotent-overwrite path.

    Idempotent: re-writing a changed adder replaces the value of the single
    row; re-writing an identical state
    commits nothing (:class:`NothingToCommit` is swallowed).  An empty
    *per_node_adder* still materialises the alternative and its scenario
    link — so a baseline (k=0) iteration is solved *through* the calibration
    alternative from the start, keeping the alternative stack constant
    across every iteration.

    Parameters
    ----------
    url:
        Target SpineDB — a bare path (promoted to ``sqlite:///``) or a full
        SQLAlchemy URL.
    scenario:
        The model scenario whose stack the calibration alternative joins.
    per_node_adder:
        ``{node_name: adder_MWh}``.  May be empty (baseline iteration).
    clear:
        Remove every ``node`` parameter value of the alternative first, in the
        same commit as the write: the first write of a calibration (its
        baseline) passes it, so an earlier calibration of the scenario leaves
        no adders behind and the database holds the latest calibration only.
        Values of other classes in the alternative stay.  The calibration
        loop puts the earlier values back when it fails
        (:func:`restore_calib_alt`).
    """
    alt = calib_alt_name(scenario)

    pvs: list[tuple] = []
    for node, adder in per_node_adder.items():
        pvs.append(("node", node, "energy_margin_method", "inflow_adder", alt))
        value = _adder_map(adder) if isinstance(adder, dict) else float(adder)
        pvs.append(("node", node, "energy_margin_adder", value, alt))

    with open_database_mapping(as_db_url(url)) as db:
        # 0. A new calibration replaces an earlier one: its node values go, in the same commit as the write below.
        if clear:
            stale = [v["id"] for v in db.get_parameter_value_items(alternative_name=alt, entity_class_name="node")]
            if stale:
                db.remove_items("parameter_value", *stale)
        # 1. Materialise the calibration alternative and its per-node adders.
        #    Deliberately NO ``scenario_alternatives`` here — see the module
        #    docstring: routing the link through import_data re-ranks the whole
        #    stack (1-based) and collides on 0-based real-model stacks.
        _count, errors = import_data(
            db,
            alternatives=[alt],
            parameter_values=pvs,
            on_conflict="replace",
        )
        assert not errors, errors
        try:
            db.commit_session("adeq_calib iteration")
        except NothingToCommit:
            # Re-writing an identical state changes nothing to persist.
            pass

        # 2. Append the calibration alternative to the scenario's stack at the
        #    TOP rank (max existing rank + 1, so its values WIN over the
        #    baseline).  Idempotent + base-agnostic: touch ONLY the single new
        #    (scenario, alt) row, leaving every existing link's rank untouched.
        existing = db.get_scenario_alternative_items(scenario_name=scenario)
        if not any(sa["alternative_name"] == alt for sa in existing):
            next_rank = max((sa["rank"] for sa in existing), default=0) + 1
            db.add_scenario_alternative(
                scenario_name=scenario, alternative_name=alt, rank=next_rank
            )
            try:
                db.commit_session("adeq_calib scenario link")
            except NothingToCommit:
                pass


def calib_alt_node_values(url: str, scenario: str) -> list[tuple]:
    """The ``node`` parameter values of *scenario*'s calibration alternative, as
    ``import_data`` rows ``(class, node, parameter, value, alternative)``: what a
    new calibration replaces, kept so a failed one can put it back
    (:func:`restore_calib_alt`).  Empty without the alternative.

    Read from the database and not through the input loader: the values go back as they are stored, and the loader gives
    some in another form (a time series as a map)."""
    from spinedb_api import from_database

    alt = calib_alt_name(scenario)
    with open_database_mapping(as_db_url(url)) as db:
        return [
            ("node", v["entity_byname"][0], v["parameter_definition_name"],
             from_database(v["value"], v["type"]), alt)
            for v in db.get_parameter_value_items(alternative_name=alt, entity_class_name="node")
        ]


def restore_calib_alt(url: str, scenario: str, values: list[tuple]) -> None:
    """Put back the node values *values* (:func:`calib_alt_node_values`) of
    *scenario*'s calibration alternative, in one commit: the node values a failed
    calibration wrote go, the earlier calibration's come back exactly as they were."""
    alt = calib_alt_name(scenario)
    with open_database_mapping(as_db_url(url)) as db:
        written = [v["id"] for v in db.get_parameter_value_items(alternative_name=alt, entity_class_name="node")]
        if written:
            db.remove_items("parameter_value", *written)
        if values:
            _count, errors = import_data(db, alternatives=[alt], parameter_values=values, on_conflict="replace")
            assert not errors, errors
        try:
            db.commit_session("adeq_calib restore after a failed calibration")
        except NothingToCommit:
            pass


def own_energy_margins(url: str, scenario: str) -> dict[str, str]:
    """The nodes that have an energy margin of their own under *scenario*: ``{node: what it is}``, e.g.
    ``"inflow_multiplier 1.1"``.

    A margin of its own is ``energy_margin_method = inflow_multiplier`` with a multiplier other than 1, or
    ``inflow_adder`` with an adder other than 0 (a per-period or per-time-step adder with any value other than 0).
    The calibrator reads this after clearing its own alternative, so what it finds is the user's.
    """
    wanted = ("energy_margin_method", "energy_margin_multiplier", "energy_margin_adder")
    values: dict[str, dict[str, object]] = defaultdict(dict)
    data = load_input(as_db_url(url), scenario, parameters=[("node", name) for name in wanted], classes=["node"])
    for name in wanted:
        for stored in data.values("node", name):
            values[stored.entity[0]][name] = stored.value
    own: dict[str, str] = {}
    for node in sorted(values):
        method = values[node].get("energy_margin_method")
        if method == "inflow_multiplier":
            multiplier = values[node].get("energy_margin_multiplier", 1.0)
            if isinstance(multiplier, (int, float)) and multiplier != 1.0:
                own[node] = f"inflow_multiplier {multiplier:g}"
        elif method == "inflow_adder":
            adder = values[node].get("energy_margin_adder", 0.0)
            if isinstance(adder, (int, float)):
                if adder != 0.0:
                    own[node] = f"inflow_adder {adder:g}"
            elif _any_nonzero(adder):
                own[node] = "inflow_adder (per period or time step)"
    return own


def _any_nonzero(value: object) -> bool:
    """Whether a (nested) map holds a number other than 0."""
    if isinstance(value, (MapValue, MapView)):
        return any(_any_nonzero(v) for v in value.values)
    return isinstance(value, (int, float)) and value != 0.0


__all__ = ["calib_alt_name", "calib_alt_node_values", "own_energy_margins", "restore_calib_alt", "write_calib_alt"]
