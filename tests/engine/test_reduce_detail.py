"""Solve-level unit-detail reduction (``solve.reduce_unit_detail_method``, database version 79).

A level only removes or relaxes detail that the cascade produced from the entity data
(``preprocess._reduce_detail.apply_reduce_detail``, run on each sub-solve right after ``load_flextool``).

Hand-built model (on ``tests/fixtures/tests.json``, alternative ``init`` only: one period p2020, timeset ``2day``
cut to two 1-h steps; never a checked-in ``.sqlite``): node ``elec`` with a demand of 100 MW, commodity node
``fuel`` at 20 CUR/MWh, unit ``g1`` fuel -> elec (existing 100 MW, ``min_load_efficiency`` with efficiency 0.5,
efficiency_at_min_load 0.4, min_load 0.5, binary startup, min_uptime 2 h, ramp_method both with ramp_speed 0.005 per minute and
ramp_cost 1 on its output), an ``exclusive_mip`` connection ``c1`` elec -> elec2 (100 MW) with a 10 MW demand at ``elec2``,
and the user constraint ``c_online`` (units online of g1 ≥ 0.5).

The fuel of the reduced units: ``test_reduce_detail_full_load.py``.
"""
from __future__ import annotations

import json

import polars as pl
import pytest

from flextool.engine.input._solve_config import (
    N_1_SOLVE_METHODS, REDUCE_NETWORK_DETAIL_METHODS, REDUCE_SYSTEM_DETAIL_METHODS, REDUCE_UNIT_DETAIL_METHODS,
)
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._reduce_detail import (
    MIN_LOAD_FIELDS, MIN_TIME_FIELDS, ONLINE_FIELDS, RAMP_FIELDS, apply_reduce_detail, system_parts, unit_parts,
)
from tests.engine._unit_db import RunCache, b64, build, utf8

pytestmark = pytest.mark.solver

SOLVE = "y2020_2day_dispatch"
_RUNS = RunCache()


def _base_entities() -> list:
    return [["node", "elec", None], ["node", "fuel", None], ["commodity", "fuelc", None],
            ["group__node", ["electricity", "elec"], None], ["commodity__node", ["fuelc", "fuel"], None],
            ["unit", "g1", None], ["unit__inputNode", ["g1", "fuel"], None],
            ["unit__outputNode", ["g1", "elec"], None]]


def _base_values() -> list:
    return [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")],
            ["solve", SOLVE, "solver_mip_gap", b64(0.0)],
            ["node", "elec", "node_type", b64("balance")], ["node", "elec", "inflow", b64(-100.0)],
            ["node", "fuel", "node_type", b64("commodity")], ["commodity", "fuelc", "price", b64(20.0)],
            ["unit", "g1", "conversion_method", b64("min_load_efficiency")], ["unit", "g1", "efficiency", b64(0.5)],
            ["unit", "g1", "efficiency_at_min_load", b64(0.4)], ["unit", "g1", "min_load", b64(0.5)],
            ["unit", "g1", "existing", b64(100.0)], ["unit", "g1", "startup_method", b64("integer")]]


def _full_entities() -> list:
    return _base_entities() + [
        ["node", "elec2", None], ["group__node", ["electricity", "elec2"], None],
        ["connection", "c1", None], ["connection__node__node", ["c1", "elec", "elec2"], None],
        ["constraint", "c_online", None]]


def _full_values(unit_level: str | None = None) -> list:
    out = "unit__outputNode"
    vals = _base_values() + [
        ["unit", "g1", "minimum_time_method", b64("min_uptime")], ["unit", "g1", "min_uptime", b64(2.0)],
        [out, ["g1", "elec"], "ramp_method", b64("both")], [out, ["g1", "elec"], "ramp_speed_up", b64(0.005)],
        [out, ["g1", "elec"], "ramp_speed_down", b64(0.005)], [out, ["g1", "elec"], "ramp_cost", b64(1.0)],
        ["node", "elec2", "node_type", b64("balance")], ["node", "elec2", "inflow", b64(-10.0)],
        ["connection", "c1", "existing", b64(100.0)], ["connection", "c1", "transfer_method", b64("exclusive_mip")],
        ["unit", "g1", "constraint_online_coeff",
         b64({"index_type": "str", "index_name": "constraint", "data": [["c_online", 1.0]]}, "map")],
        ["constraint", "c_online", "sense", b64("greater_than")], ["constraint", "c_online", "constant", b64(0.5)]]
    if unit_level is not None:
        vals.append(["solve", SOLVE, "reduce_unit_detail_method", b64(unit_level)])
    return vals


def _solve(tmp_path_factory, alt: str, values: list, entities: list):
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=["init"], entities=entities)
    assert len(steps) == 1, list(steps)
    step = next(iter(steps.values()))
    assert step.solution is not None, "solve produced no solution"
    return step


def _all_families(pb) -> tuple[set[str], set[str], set[str]]:
    """(row families, column families, families of the integer columns) of a built problem."""
    m = pb.canonicalise()
    rows = {n.split("[", 1)[0] for n in m.row_names}
    cols = {n.split("[", 1)[0] for n in m.col_names}
    ints = {m.col_names[i].split("[", 1)[0] for i in range(len(m.col_names)) if m.col_int[i]}
    return rows, cols, ints


def _families(pb) -> tuple[set[str], set[str]]:
    """(row families, families of the integer columns) of a built problem."""
    m = pb.canonicalise()
    rows = {n.split("[", 1)[0] for n in m.row_names}
    ints = {m.col_names[i].split("[", 1)[0] for i in range(len(m.col_names)) if m.col_int[i]}
    return rows, ints


# ---------------------------------------------------------------------------
# value lists and resolution


def test_engine_values_are_the_schema_value_lists() -> None:
    """The resolver accepts exactly the shipped value lists, in order."""
    from flextool._resources import package_data_path

    with open(package_data_path("schemas/spinedb_schema.json"), encoding="utf-8") as fh:
        schema = json.load(fh)
    lists: dict[str, list[str]] = {}
    for row in schema["parameter_value_lists"]:
        lists.setdefault(row[0], []).append(row[1])
    assert tuple(lists["reduce_unit_detail_methods"]) == REDUCE_UNIT_DETAIL_METHODS
    assert tuple(lists["reduce_system_detail_methods"]) == REDUCE_SYSTEM_DETAIL_METHODS
    assert tuple(lists["reduce_network_detail_methods"]) == REDUCE_NETWORK_DETAIL_METHODS
    assert tuple(lists["n_1_solve_methods"]) == N_1_SOLVE_METHODS


def test_level_parts() -> None:
    """online contains every integers_min_limits effect; system values split in the fixed word order."""
    from flextool.engine.preprocess._reduce_detail import NETWORK_PARTS, UNIT_PARTS, network_parts

    assert tuple(UNIT_PARTS) == REDUCE_UNIT_DETAIL_METHODS
    assert unit_parts("none") == frozenset()
    assert unit_parts("integers_ramps_min_limits") == {"integers", "ramps", "min_limits"}
    assert unit_parts("online") == {"integers", "min_limits", "online"}
    assert unit_parts("online_ramps") == {"integers", "ramps", "min_limits", "online"}
    assert system_parts("none") == frozenset()
    assert system_parts("inertia_non_synchronous") == {"inertia", "non_synchronous"}
    assert system_parts("reserves_inertia_non_synchronous") == {"reserves", "inertia", "non_synchronous"}
    assert tuple(NETWORK_PARTS) == REDUCE_NETWORK_DETAIL_METHODS
    assert network_parts("none") == frozenset()
    for value, parts in (("n_1", {"n_1"}), ("dc_power_flow", {"n_1", "dc_power_flow"})):
        assert network_parts(value) == parts
        assert network_parts(f"whole_units_{value}") == {"whole_units", *parts}
    for bad in ("online_integers", "relax"):
        with pytest.raises(FlexToolConfigError):
            unit_parts(bad)
    with pytest.raises(FlexToolConfigError):
        system_parts("inertia_reserves")
    with pytest.raises(FlexToolConfigError, match="reduce_network_detail_method = 'angles'.*none, whole_units, n_1, whole_units_n_1, dc_power_flow, whole_units_dc_power_flow"):
        network_parts("angles")


def test_resolver_roll_realization_and_unknown(tmp_path_factory) -> None:
    """A roll and a realization solve take the base / parent solve's value; absent and blank are none; case is
    ignored; an unknown value raises naming the solve and the valid values."""
    from flextool.engine.input._solve_config import SolveConfig

    sc = object.__new__(SolveConfig)
    sc.reduce_unit_detail_method = {"inv": "Online ", "typo": "onlin", "blank": "  "}
    sc.reduce_system_detail_method = {"inv": "reserves"}
    sc.reduce_network_detail_method = {"inv": "dc_power_flow"}
    sc.n_1_solve_method = {"inv": "Violated_constraints"}
    sc.realized_dispatch_parent = {"inv__realized_dispatch": "inv"}
    assert sc.reduce_unit_detail_for("inv") == "online"
    assert sc.reduce_unit_detail_for("inv_roll_3") == "online"
    assert sc.reduce_unit_detail_for("inv__realized_dispatch") == "online"
    assert sc.reduce_unit_detail_for("inv__realized_dispatch_roll_2") == "online"
    assert sc.reduce_system_detail_for("inv__realized_dispatch") == "reserves"
    assert sc.reduce_network_detail_for("inv__realized_dispatch_roll_2") == "dc_power_flow"
    assert sc.reduce_network_detail_for("other") == "none"
    assert sc.n_1_solve_method_for("inv__realized_dispatch_roll_2") == "violated_constraints"
    assert sc.n_1_solve_method_for("other") == "automatic"
    assert sc.reduce_unit_detail_for("other") == "none"
    assert sc.reduce_unit_detail_for("blank") == "none"
    assert sc.reduce_system_detail_for("other") == "none"
    with pytest.raises(FlexToolConfigError, match="solve 'typo'.*online_ramps"):
        sc.reduce_unit_detail_for("typo_roll_1")


# ---------------------------------------------------------------------------
# per level: the row families and integer columns


# The row / column families each part removes from the rd_full model: the exact direction switch
# (integers), the ramp limits and ramp cost with the start-up / shut-down capacity reduction of the
# ramp-limited online unit (ramps, _online._cap_reduction), min load and min up time (min_limits), every online row
# and column and the user constraint that counts units online (online).
_EXACT = ({"maxFlow_exact_forward", "maxFlow_exact_reverse"}, {"v_exact_forward"})
_RAMPS = ({"ramp_sink_up_constraint", "ramp_sink_down_constraint", "ramp_change_eq", "maxFlow_online_shutdown_integer"},
          {"v_ramp_up", "v_ramp_down"})
_MIN_LIMITS = ({"minFlow_minload_integer", "minimum_uptime_integer"}, set())
_ONLINE = ({"maxOnline_integer", "online_change_integer", "maxStartup_integer", "maxShutdown_integer",
            "maxFlow_online_integer", "maxFlow_online_shutdown_integer", "process_constraint_greater_than"},
           {"v_online_integer", "v_startup_integer", "v_shutdown_integer"})


def _removed(*parts) -> tuple[set[str], set[str]]:
    return set().union(*(p[0] for p in parts)), set().union(*(p[1] for p in parts))


@pytest.mark.parametrize("level, removed, ints", [
    ("none", _removed(), {"v_online_integer", "v_exact_forward"}),
    ("integers", _removed(_EXACT), set()),
    ("integers_ramps", _removed(_EXACT, _RAMPS), set()),
    ("integers_min_limits", _removed(_EXACT, _MIN_LIMITS), set()),
    ("integers_ramps_min_limits", _removed(_EXACT, _RAMPS, _MIN_LIMITS), set()),
    ("online", _removed(_EXACT, _MIN_LIMITS, _ONLINE), set()),
    ("online_ramps", _removed(_EXACT, _RAMPS, _MIN_LIMITS, _ONLINE), set()),
])
def test_row_families_per_level(tmp_path_factory, level, removed, ints) -> None:
    """Each level removes exactly its row and column families, adds none, and leaves no integer column unless
    none."""
    step = _solve(tmp_path_factory, "rd_full", _full_values(), _full_entities())
    none_rows, none_cols, _ = _all_families(build(step.flex_data))
    reduced, report = apply_reduce_detail(step.flex_data, level)
    rows, cols, int_families = _all_families(build(reduced))
    removed_rows, removed_cols = removed
    assert none_rows - rows == removed_rows, level
    assert none_cols - cols == removed_cols, level
    assert rows - none_rows == set() and cols - none_cols == set(), level
    assert int_families == ints
    if level == "none":
        assert reduced is step.flex_data and not report.changed
    else:
        assert report.removed["exact"] == ["c1"]
        assert report.removed["integer_online"] == ["g1"]
        # Integer online columns are relaxed in place (same family name) only while online variables remain.
        assert reduced.relax_integrality is (level.startswith("integers"))
    if level.startswith("online"):
        assert report.removed["user_constraints"] == ["c_online"]
        assert report.removed["min_load_efficiency"] == ["g1"]
        assert len(report.warnings) == 1 and "c_online" in report.warnings[0]
    elif level != "none":
        assert report.notes["fractional_online_constraints"] == ["c_online"]
        assert not report.warnings


def test_field_lists_cover_the_unit_fields(tmp_path_factory) -> None:
    """Every FlexData field of the unit-detail features is cleared by online_ramps or deliberately kept: a new
    field of these features must be added to one of the two lists."""
    import dataclasses
    import re

    from flextool.engine.preprocess.flex_data import FlexData

    kept = {
        "dt_ramp_link", "dt_online_wrap", "dt_ramp_carry",  # step predecessors of online_change and min up/down
        "p_startup_cost",  # unread without the start-up cost sets
        "p_slope", "p_section",  # folded, not cleared (min_load_efficiency)
        "process_min_load_eff", "process_exact", "p_process_constraint_online_coeff",  # cleared by name below
        "relax_integrality",
        "p_process_sink_max_share_of_capacity",  # a capacity cap, not a min limit
        "ed_cumulative_min_capacity", "pd_group_cumulative_min_capacity",  # investment limits
        "process_piecewise_needs_online",  # a property of the curve (the efficiency rises from its first point)
    }
    cleared = set(RAMP_FIELDS + MIN_LOAD_FIELDS + MIN_TIME_FIELDS + ONLINE_FIELDS)
    pattern = re.compile(r"online|uptime|downtime|ramp|minload|min_load|exact|startup|min_capacity|mintime|integer")
    fields = {f.name for f in dataclasses.fields(FlexData) if pattern.search(f.name)}
    assert fields - cleared - kept == set()
    step = _solve(tmp_path_factory, "rd_full", _full_values(), _full_entities())
    reduced, _ = apply_reduce_detail(step.flex_data, "online_ramps")
    for name in cleared | {"process_min_load_eff", "process_exact", "p_process_constraint_online_coeff"}:
        assert getattr(reduced, name) is None, name


def test_ramp_carry_kept_without_ramps_and_cleared_with_ramps(tmp_path_factory) -> None:
    """The carried roll-end flow stays under integers / online (ramp limits and ramp cost still need it); every
    *ramps level clears it with the ramp-limit and ramp-cost sets (process_source_sink_ramp_cost, p_ramp_cost_arc,
    the source of the output par.process_ramp_cost)."""
    from polar_high import Param

    step = _solve(tmp_path_factory, "rd_full", _full_values(), _full_entities())
    fd = step.flex_data
    assert fd.process_source_sink_ramp_cost.height > 0 and fd.p_ramp_cost_arc is not None
    carry = Param(("p", "source", "sink", "d", "t"),
                  pl.DataFrame({"p": ["g1"], "source": ["g1"], "sink": ["elec"], "d": ["p2020"], "t": ["t0001"],
                                "value": [0.5]}))
    import copy
    with_carry = copy.copy(fd)
    with_carry.p_roll_continue_flow = carry
    with_carry.p_roll_continue_flow_duration = carry
    for level in ("integers", "integers_min_limits", "online"):
        reduced, _ = apply_reduce_detail(with_carry, level)
        assert reduced.p_roll_continue_flow is carry and reduced.p_roll_continue_flow_duration is carry, level
        assert reduced.process_source_sink_ramp_cost is fd.process_source_sink_ramp_cost, level
        assert reduced.p_ramp_cost_arc is fd.p_ramp_cost_arc, level
    for level in ("integers_ramps", "integers_ramps_min_limits", "online_ramps"):
        reduced, report = apply_reduce_detail(with_carry, level)
        assert reduced.p_roll_continue_flow is None and reduced.p_roll_continue_flow_duration is None, level
        assert reduced.process_source_sink_ramp_cost is None and reduced.p_ramp_cost_arc is None, level
        assert report.removed["ramp_costs"] == ["g1"] and report.removed["ramp_limits"] == ["g1"], level


def test_online_from_the_database_solves(tmp_path_factory) -> None:
    """reduce_unit_detail_method = online authored on the solve: the run is an LP without online variables, the
    user constraint and the exact binary; g1 serves elec and, through c1, elec2."""
    step = _solve(tmp_path_factory, "rd_db_online", _full_values("online"), _full_entities())
    rows, ints = _families(build(step.flex_data))
    assert ints == set()
    assert not any(r.startswith(("maxOnline", "online_change", "maxFlow_exact", "process_constraint")) for r in rows)
    out = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "g1")
    assert out["value"].sum() > 0


# ---------------------------------------------------------------------------
# warm start


def test_warm_reuse_blocked_by_relax_integrality(tmp_path_factory) -> None:
    """Two sub-solves whose data differ only by integers on a binary unit (no exact connection): the warm LP is not
    reused, and the blocker names relax_integrality."""
    from flextool.engine.solve._warm import _reuse_blocker

    step = _solve(tmp_path_factory, "rd_base", _base_values(), _base_entities())
    reduced, report = apply_reduce_detail(step.flex_data, "integers")
    assert report.removed == {"integer_online": ["g1"]}
    assert _reuse_blocker(step.flex_data, reduced) == "relax_integrality"
    assert _reuse_blocker(step.flex_data, apply_reduce_detail(step.flex_data, "none")[0]) is None


# ---------------------------------------------------------------------------
# rolling: the online / ramp carry check sees the reduced data


def test_rolling_online_with_ramp_limit_runs_two_rolls(tmp_path_factory) -> None:
    """Rolling fullYear dispatch cut to 48 h (horizon 36, jump 24: two rolls), coal_plant with linear startup and a
    ramp limit, reduce_unit_detail_method online.  Roll 1 hands over its roll-end flow (ramps are kept) but no
    online carry (no online variables).  The carry check runs on the reduced data (no online process), so roll 2
    builds and ramps from roll 1's flow."""
    from tests.engine._unit_db import PLANT, fullyear_roll_first_hours

    out = "unit__outputNode"
    rel = [PLANT, "west"]
    solve = "dispatch_fullYear_roll"
    vals = fullyear_roll_first_hours(48.0) + [
        ["solve", solve, "rolling_solve_horizon", b64(36.0)], ["solve", solve, "rolling_solve_jump", b64(24.0)],
        ["solve", solve, "reduce_unit_detail_method", b64("online")],
        ["unit", PLANT, "startup_method", b64("linear")],
        [out, rel, "ramp_method", b64("ramp_limit")], [out, rel, "ramp_speed_up", b64(0.005)],
        [out, rel, "ramp_speed_down", b64(0.005)]]
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="rd_roll_online", values=vals,
                                  base_chain=["init", "west", "coal", "fullYear", solve])
    rolls = list(steps.values())
    assert len(rolls) == 2, list(steps)
    second = rolls[1]
    assert second.solution is not None
    fd = second.flex_data
    assert fd.process_online is None and fd.p_roll_continue_online is None
    assert fd.dt_ramp_carry is not None and fd.dt_ramp_carry.height > 0
    assert fd.p_roll_continue_flow is not None
    assert {str(p) for p in utf8(fd.p_roll_continue_flow.frame)["p"].to_list()} == {PLANT}
    rows, ints = _families(build(fd))
    assert {"ramp_sink_up_constraint", "ramp_sink_down_constraint"} <= rows
    assert not any(r.startswith(("maxOnline", "online_change")) for r in rows) and ints == set()
    # The same check on the authored online set (where load_flextool used to run it) raises: the move is needed.
    import copy

    from flextool.engine.preprocess.params._ramp_links import check_online_ramp_carry

    authored = copy.copy(fd)
    authored.process_online = pl.DataFrame({"p": [PLANT]})
    with pytest.raises(ValueError, match="no online carry"):
        check_online_ramp_carry(authored)
