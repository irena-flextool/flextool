"""One unit of a plant with *integer* start-ups fails in the large-failure reserve requirement (``engine/model/_failure.py``, the exact rule).

The town of ``test_reserve_one_unit_fails.py``: ``plant``, 3 units of 100 MW at 10 CUR/MWh with ``large_failure_ratio`` 1, and ``g2``, 100 MW
at 50 CUR/MWh that can hold a share of its capacity as upward reserve; a shortfall costs 5000 CUR/MW.  Hand values, per hour.  What one unit
loses, its own reserve included, is min(x + own, 100), x = the output of the plant and own = the reserve it holds.

* **load 90 and 240**, no own reserve: 90 and 100.  Where the solve leaves out integers: 90/3 = 30 and 240/3 = 80.
* **own reserve**, load 90, the plant can hold 0.1 · 300 = 30: min(x + 30, 100) ≤ 30 + g2.  g2 can hold 70: x = 90 (100 ≤ 100).  60: either
  x + 30 ≤ 90, or 100 ≤ 90, which does not hold: x = 60 and g2 runs 30.  (The whole plant: x ≤ g2, 70 in the first case.)
* **two plants**: plant (3 x 100) and ``big``, 2 units of 150 MW at 20 CUR/MWh.  Load 440: 300 + 140, one unit of ``big`` can carry its 140, more than
  the 100 of plant.  Load 500: 300 + 200, a full unit of ``big``: 150.
* **maintenance**: one of the three units is away.  Loads 200 and 90: 100 and 90.  Two away and load 90: one unit, 90, nothing to decide.
* **a minimum output**: a profile keeps the plant at 0.4 · 300 = 120 MW or more: 100 in every step, nothing to decide.
* **a coarse step**: one flow, one number of units online and one reserve per day, so one decision per day.
* **built in the same solve**, 2 units and one more built, load 240: the new capacity fails with the unit, 240 − 100 = 140 (the linear rule: 120).  The
  dispatch solve after it has 3 units: 100.
* **a consumer**, downward reserve: efficiency 0.5, 0.4 at the minimum output 0.4, so a unit online draws 5/3 per MW of output and 1/3 of its 100 MW.
  A full unit draws 200 MW.  Output 120 with two units: 200 + 200/3 = 266.7, so 200.  Output 50 with one: 250/3 + 100/3 = 116.7.
* **units online that are not available**: the same consumer, 3 (or 2) units, kept online for 3 hours, runs at all that is available, and one
  of them is away in the third hour.  It draws its 100/3 there all the same: 200 · 5/3 + 100 = 433.3 (100 · 5/3 + 200/3 = 233.3), more than the
  400 (200) of the units available.  One full unit is 200 in every hour but the first, in which none is available.
* **two inputs** in the group, each of which could feed the unit alone: a full unit takes 200 MW in all.  2 units with 200 MW of output take 400, so
  200.  With *input_share_max* 0.7 and 0.5, and a ``large_failure_ratio`` 1 and 0.5: 140 of the first and 60 of the second, 170.
* **two outputs** with ``large_failure_ratio`` 1 and 0.5: a full unit has all of its 100 MW at the first, so 100.  150 + 100 MW: 200, so 100.  50 + 60 MW:
  80.
* **circuits**: a link of 2 x 100 MW from cheap power (20 CUR/MWh) to a town of 150 MW, where g2 runs 150 − f and can hold min(50, 100 − (150 − f)).  The
  loss min(f, 100) is at least 50 more than that at every flow f, so the link carries all 150: 100 against 50.  A circuit carries one
  direction, so 100 is right too for a link with a method of two flows that may hold reserve itself (``max_share`` not given), and with both ends in
  the group.
* **below one full unit** the need holds the plant's own reserve and all reserve counts: load 50, the plant holds 30 of the 80 that a
  timeseries asks for: need 80, counted 80.
* **random plants** against a mixed-integer model of the test's own: per plant and step a choice between "all of the output and of the reserve" and
  "one full unit", written without the number of units; and **random flows** the same way: a consumer with a *min_load_efficiency*, a unit with two inputs
  and a link.  There no unit may lose more, with the reserve it holds, than the reserve and the shortfall of the group.
"""
from __future__ import annotations

import random

import highspy
import polars as pl
import pytest

from flextool.engine.model._reserve import _group_nodes, _n_1_failing, reserve_shortfall_scale
from tests.db_utils import named_apart
from tests.engine._lp_rows import assert_same_lp, lp_by_name
from tests.engine._unit_db import RunCache, b64, build, utf8
from tests.engine.test_reserve_one_unit_fails import (
    AVAILABLE, LINK, PROVIDER, ROLLING, SOLVE, _consumer, _link, _mw, _near, _report, _steps, _times, _town,
)

pytestmark = pytest.mark.solver

_RUNS = RunCache()
INTEGER = {"startup_method": "integer", "startup_cost": 1.0}
BINARY = "v_full_unit_fails"


def _plant(load, **kwargs) -> tuple[list, list]:
    return _town(load, plant={**INTEGER, **kwargs.pop("plant", {})}, **kwargs)


def _run(tmp_path_factory, alt: str, cases: dict, steps: int, extra=()) -> dict:
    entities, values = [], [*_steps(steps), ["solve", SOLVE, "solver_mip_gap", b64(0.0)], *extra]
    for case, rows in cases.items():
        named = named_apart(f"_{case}", *rows)
        entities += named[0]
        values += named[1]
    return _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=entities, values=values)[0]


def _reduced(level: str) -> list:
    return [["solve", SOLVE, "reduce_unit_detail_method", b64(level)]]


def _binaries(step, case: str = "") -> int:
    """The number of columns that say whether a full unit fails, of the plants of *case*."""
    if BINARY not in step.solution._vars:
        return 0
    assert step.solution._vars[BINARY].integer
    return utf8(step.solution._vars[BINARY].frame.select("p")).filter(pl.col("p").str.ends_with(f"_{case}") | pl.lit(not case)).height


def _two_plants() -> tuple[list, list]:
    entities, values = _plant([440.0, 500.0], g2={"existing": 200.0})
    entities += [["unit", "big", None], ["unit__outputNode", ["big", "town"], None], [PROVIDER, ["rs", "up", "big", "town"], None]]
    values += [["unit__outputNode", ["big", "town"], "other_operational_cost", b64(20.0)],
               [PROVIDER, ["rs", "up", "big", "town"], "max_share", b64(0.0)],
               [PROVIDER, ["rs", "up", "big", "town"], "large_failure_ratio", b64(1.0)],
               *(["unit", "big", name, b64(v)] for name, v in {**INTEGER, "virtual_unitsize": 150.0, "existing": 2.0}.items())]
    return entities, values


def _with_minimum() -> tuple[list, list]:
    entities, values = _plant([240.0, 150.0])
    entities += [["profile", "floor", None], ["unit__node__profile", ["plant", "town", "floor"], None]]
    values += [["profile", "floor", "profile", b64(0.4)],
               ["unit__node__profile", ["plant", "town", "floor"], "profile_method", b64("lower_limit")]]
    return entities, values


def _consumer_and_heat() -> dict:
    entities, values = _consumer()
    changed = {("sea", "inflow"): _times([-120.0, -50.0]), ("town", "inflow"): b64(-100.0), ("g2", "existing"): b64(1000.0),
               ("plant", "startup_method"): b64("integer")}
    consumer = entities, [[*v[:3], changed.get((v[1], v[2]), v[3])] if isinstance(v[1], str) else v for v in values]
    entities, values = _plant([150.0, 50.0])
    heat = [entities + [["node", "fuel", None], ["unit__inputNode", ["plant", "fuel"], None], ["node", "heat", None],
                        ["group__node", ["g", "heat"], None], ["unit__outputNode", ["plant", "heat"], None],
                        [PROVIDER, ["rs", "up", "plant", "heat"], None]],
            values + [["node", "fuel", "node_type", b64("balance")], ["node", "fuel", "inflow", b64(500.0)], ["node", "fuel", "penalty_down", b64(0.0)],
                      ["node", "heat", "node_type", b64("balance")], ["node", "heat", "inflow", _times([-100.0, -60.0])],
                      [PROVIDER, ["rs", "up", "plant", "heat"], "large_failure_ratio", b64(0.5)],
                      [PROVIDER, ["rs", "up", "plant", "heat"], "max_share", b64(0.0)]]]
    return {"draw": consumer, "heat": tuple(heat)}


def test_the_draw_and_the_outputs_of_a_full_unit(tmp_path_factory) -> None:
    (step,) = _run(tmp_path_factory, "oif_flows", _consumer_and_heat(), 2).values()
    assert _report(step, "draw", "requirement_n_1") == _near(200.0, 350.0 / 3.0)
    assert _report(step, "heat", "requirement_n_1") == _near(100.0, 80.0)


def _circuits(method: str) -> tuple[list, list]:
    entities, values = _link()
    return entities, values + [["connection", "link", "transfer_method", b64(method)],
                               *(["connection", "link", name, b64(v)] for name, v in INTEGER.items())]


def test_one_circuit_with_integer_start_ups(tmp_path_factory) -> None:
    cases = {"two": _circuits("regular"), "one": _circuits("no_losses_no_variable_cost")}
    (step,) = _run(tmp_path_factory, "oif_circuits", cases, 1).values()
    for case in cases:
        assert _report(step, case, "requirement_n_1") == _near(100.0)
        assert _report(step, case, "shortfall") == _near(50.0)
        assert _mw(step, f"g2_{case}") == _near(0.0)


def _more_circuits(share: float | None, *, both: bool = False) -> tuple[list, list]:
    """The link with 3 circuits that carry 300 MW."""
    entities, values = _circuits("regular")
    changed = {("link", "existing"): 3.0, ("town", "inflow"): -300.0, ("g2", "existing"): 200.0}
    values = [[*v[:3], b64(changed[v[1], v[2]])] if isinstance(v[1], str) and (v[1], v[2]) in changed else v for v in values
              if v[:3] != [LINK, ["rs", "up", "link", "town"], "max_share"]]
    if both:
        entities = [*entities, ["group__node", ["g", "a"], None], [LINK, ["rs", "up", "link", "a"], None]]
        values += [[LINK, ["rs", "up", "link", "a"], "large_failure_ratio", b64(1.0)], [LINK, ["rs", "up", "link", "a"], "max_share", b64(0.0)]]
    return entities, values + ([] if share is None else [[LINK, ["rs", "up", "link", "town"], "max_share", b64(share)]])


def test_a_circuit_carries_one_direction(tmp_path_factory) -> None:
    cases = {"held": _more_circuits(None), "none": _more_circuits(0.0), "both": _more_circuits(0.0, both=True)}
    (step,) = _run(tmp_path_factory, "oif_directions", cases, 1).values()
    scale = dict(utf8(reserve_shortfall_scale(step.flex_data).frame.lazy().collect()).select("g", "value").iter_rows())
    for case in cases:
        assert _mw(step, f"link_{case}")[0] == pytest.approx(300.0), case
        assert _report(step, case, "requirement_n_1") == _near(100.0), case
        assert _report(step, case, "shortfall") == _near(0.0), case
        assert scale[f"g_{case}"] == pytest.approx(100.0), case


def _idle_consumer(units: float) -> tuple[list, list]:
    """The consumer with a *fixed* output, a minimum uptime and nothing that holds reserve; one of its *units* is away in the third hour."""
    available = (units - 1.0) / units
    entities, values = _consumer()
    changed = {("sea", "inflow"): _times([0.0, *(-100.0 * v for v in (units, units - 1.0, units))]), ("town", "inflow"): b64(-1000.0),
               ("g2", "existing"): b64(2000.0), ("plant", "startup_method"): b64("integer"), ("plant", "existing"): b64(units)}
    values = [[*v[:3], changed.get((v[1], v[2]), v[3])] if isinstance(v[1], str) else v for v in values
              if v[2] not in ("max_share", "penalty_reserve")]
    arc = ["unit__node__profile", ["plant", "sea", "all"]]
    return (entities + [["profile", "all", None], [*arc, None]],
            values + [*([PROVIDER, ["rs", "down", unit, "town"], "max_share", b64(0.0)] for unit in ("plant", "g2")), ["reserve__upDown__group", ["rs", "down", "g"], "penalty_reserve", b64(1.0)],
                      ["profile", "all", "profile", b64(1.0)], [*arc, "profile_method", b64("fixed")],
                      ["unit", "plant", "availability", _times([0.0, 1.0, available, 1.0])],
                      ["unit", "plant", "minimum_time_method", b64("min_uptime")], ["unit", "plant", "min_uptime", b64(3.0)]])


def test_units_online_that_are_not_available_draw_their_section(tmp_path_factory) -> None:
    cases = {"two": _idle_consumer(3.0), "one": _idle_consumer(2.0)}
    (step,) = _run(tmp_path_factory, "oif_idle", cases, 4).values()
    online = utf8(step.solution.value("v_online_integer")).sort("t")
    for case, units in (("two", 3.0), ("one", 2.0)):
        assert online.filter(pl.col("p") == f"plant_{case}")["value"].to_list() == _near(0.0, units, units, units)
        assert _mw(step, f"plant_{case}") == _near(0.0, 100.0 * units, 100.0 * units - 100.0, 100.0 * units)
        assert _report(step, case, "requirement_n_1") == _near(0.0, 200.0, 200.0, 200.0)
        assert _report(step, case, "shortfall") == _near(0.0, 200.0, 200.0, 200.0)
        assert _binaries(step, case) == 3
    scale = utf8(reserve_shortfall_scale(step.flex_data).frame.lazy().collect()).filter((pl.col("g") == "g_two") & (pl.col("t") == "t0003"))
    assert scale["value"].to_list() == _near(200.0)


def _two_inputs(shares: tuple = (None, None), ratio: float = 1.0) -> tuple[list, list]:
    """The consumer without its part-load curve, with coal as a second input: 200 MW of output from 400 MW of power and coal."""
    entities, values = _consumer()
    changed = {("sea", "inflow"): b64(-200.0), ("town", "inflow"): b64(-1000.0), ("g2", "existing"): b64(2000.0), ("plant", "startup_method"): b64("integer")}
    values = [[*v[:3], changed.get((v[1], v[2]), v[3])] if isinstance(v[1], str) else v for v in values
              if v[2] not in ("conversion_method", "efficiency_at_min_load")]
    coal = [PROVIDER, ["rs", "down", "plant", "coal"]]
    entities += [["node", "coal", None], ["group__node", ["g", "coal"], None], ["unit__inputNode", ["plant", "coal"], None], [*coal, None]]
    values += [["node", "coal", "node_type", b64("balance")], ["node", "coal", "inflow", b64(1000.0)], ["node", "coal", "penalty_down", b64(0.0)],
               [*coal, "large_failure_ratio", b64(ratio)], [*coal, "max_share", b64(0.0)],
               *(["unit__inputNode", ["plant", node], "input_share_max", b64(v)] for node, v in zip(("town", "coal"), shares) if v is not None)]
    return entities, values


def test_one_unit_shares_its_input_among_its_fuels(tmp_path_factory) -> None:
    cases = {"free": _two_inputs(), "limited": _two_inputs((0.7, 0.5), 0.5)}
    (step,) = _run(tmp_path_factory, "oif_fuels", cases, 1).values()
    failing = _n_1_failing(step.flex_data, _group_nodes(step.flex_data))["down"]["full"]
    full = dict(failing.select(pl.col("g").cast(pl.Utf8), "full").iter_rows())
    assert full == {"g_free": pytest.approx(200.0), "g_limited": pytest.approx(170.0)}
    assert _report(step, "free", "requirement_n_1") == _near(200.0)


def test_the_need_below_one_full_unit_holds_the_plants_own_reserve(tmp_path_factory) -> None:
    entities, values = _plant([50.0, 50.0], share=0.1, g2_share=0.5, plant={"availability": [1.0, 1.0 / 3.0]})
    group = ["reserve__upDown__group", ["rs", "up", "g"]]
    values = [v for v in values if v[2] != "reserve_method"] + [
        [*group, "reserve_method", b64("timeseries_and_large_failure")], [*group, "reservation", b64(80.0)]]
    (step,) = _run(tmp_path_factory, "oif_below", {"w": (entities, values)}, 2).values()
    for column in ("requirement_n_1", "counted", "provided"):
        assert _report(step, "w", column) == _near(80.0, 80.0), column
    assert _report(step, "w", "shortfall") == _near(0.0, 0.0)


TWO_STEPS = {
    "load": _plant([240.0, 90.0]),
    "own70": _plant(90.0, share=0.1, g2_share=0.7),
    "own60": _plant(90.0, share=0.1, g2_share=0.6),
    "two": _two_plants(),
    "away": _plant([200.0, 90.0], plant={"availability": AVAILABLE}),
    "alone": _plant(90.0, plant={"availability": 1.0 / 3.0}),
    "floor": _with_minimum(),
    "single": _plant(90.0, plant={"existing": 1.0}),
    "none": (lambda e, v: (e, [x for x in v if x[2] != "large_failure_ratio" or "plant" not in x[1]]))(*_two_plants()),
}


@pytest.mark.parametrize("case, output, requirement, binaries", [
    ("load", (240.0, 90.0), (100.0, 90.0), 2), ("own70", (90.0, 90.0), (100.0, 100.0), 2), ("own60", (60.0, 60.0), None, 2),
    ("two", (300.0, 300.0), (140.0, 150.0), 4), ("away", (200.0, 90.0), (100.0, 90.0), 2), ("alone", (90.0, 90.0), (90.0, 90.0), 0),
    ("floor", (240.0, 150.0), (100.0, 100.0), 0), ("single", (90.0, 90.0), (90.0, 90.0), 0), ("none", (300.0, 300.0), None, 2)])
def test_one_full_unit_or_the_whole_output_fails(tmp_path_factory, case, output, requirement, binaries) -> None:
    (step,) = _run(tmp_path_factory, "oif", TWO_STEPS, 2).values()
    assert _mw(step, f"plant_{case}") == _near(*output)
    assert _report(step, case, "shortfall") == _near(0.0, 0.0)
    if requirement:
        assert _report(step, case, "requirement_n_1") == _near(*requirement)
    assert _binaries(step, case) == binaries


def test_the_shortfall_can_cover_one_full_unit(tmp_path_factory) -> None:
    """The scale of the shortfall is the most that can fail: a unit of 100 MW, of ``big`` 150; one unit of 300 MW · 1/3 alone: the plant's
    capacity, as for every plant that fails whole."""
    (step,) = _run(tmp_path_factory, "oif", TWO_STEPS, 2).values()
    scale = utf8(reserve_shortfall_scale(step.flex_data).frame.lazy().collect()).filter(pl.col("t") == "t0001")
    by_group = dict(scale.select("g", "value").iter_rows())
    assert {c: by_group[f"g_{c}"] for c in ("load", "two", "away", "alone")} == {
        "load": pytest.approx(100.0), "two": pytest.approx(150.0), "away": pytest.approx(100.0), "alone": pytest.approx(300.0)}


def test_a_shortfall_is_the_smaller_loss(tmp_path_factory) -> None:
    """g2 can hold nothing: with a penalty of 1 CUR/MW the plant runs and one unit is short."""
    cases = {}
    for case, load in (("low", 90.0), ("high", 240.0)):
        entities, values = _plant(load, g2_share=0.0)
        cases[case] = entities, [[*v[:3], b64(1.0)] if v[2] == "penalty_reserve" else v for v in values]
    (step,) = _run(tmp_path_factory, "oif_short", cases, 1).values()
    assert [_report(step, c, "shortfall") for c in cases] == [_near(90.0), _near(100.0)]


@pytest.mark.parametrize("level", ["integers", "integers_min_limits", "online", "online_ramps"])
def test_a_solve_without_integers_divides_by_the_units(tmp_path_factory, level) -> None:
    """The linear rule at every level, with own reserve too: load 90, own o ≤ 30: (90 + o) / 3 ≤ o + g2."""
    cases = {"load": TWO_STEPS["load"], "own": _plant(90.0, share=0.1, g2_share=0.2), "away": TWO_STEPS["away"], "floor": TWO_STEPS["floor"]}
    (step,) = _run(tmp_path_factory, f"oif_{level}", cases, 2, _reduced(level)).values()
    assert not any(v.integer for v in step.solution._vars.values())
    assert _report(step, "load", "requirement_n_1") == _near(80.0, 30.0)
    assert _report(step, "away", "requirement_n_1") == _near(100.0, 45.0)
    assert _report(step, "floor", "requirement_n_1") == _near(80.0, 50.0)
    assert _mw(step, "plant_own") == _near(90.0, 90.0)
    assert [_report(step, c, "shortfall") for c in cases] == [_near(0.0, 0.0)] * 4
    solved = _run(tmp_path_factory, "oif_integers", cases, 2, _reduced("integers"))
    assert step.obj == pytest.approx(next(iter(solved.values())).obj, rel=1e-9)


def test_relaxed_integers_are_linear_units(tmp_path_factory) -> None:
    """The online case m = 0.4 of the linear units, with *integer* start-ups and the level *integers*: 1.5 units, 50 MW in the middle step."""
    town = _town([300.0, 120.0, 300.0], g2={"availability": [1.0, 0.5, 1.0]},
                 plant={"startup_method": "integer", "startup_cost": 100.0, "min_load": 0.4})
    (step,) = _run(tmp_path_factory, "oif_relaxed", {"m": town}, 3, _reduced("integers")).values()
    assert utf8(step.solution.value("v_online_integer")).sort("t")["value"].to_list() == _near(3.0, 1.5, 3.0)
    assert _report(step, "m", "requirement_n_1") == _near(100.0, 50.0, 100.0)


@pytest.mark.parametrize("shape", ["constant", "time"])
def test_a_rolling_run_and_the_shapes_of_availability(tmp_path_factory, shape) -> None:
    availability = AVAILABLE if shape == "constant" else [AVAILABLE, AVAILABLE]
    cases = {"load": TWO_STEPS["load"], "away": _plant([200.0, 90.0], plant={"availability": availability})}
    solved = _run(tmp_path_factory, f"oif_roll_{shape}", cases, 2, ROLLING)
    assert len(solved) == 2
    assert [r for step in solved.values() for r in _report(step, "load", "requirement_n_1")] == _near(100.0, 90.0)
    assert [r for step in solved.values() for r in _report(step, "away", "requirement_n_1")] == _near(100.0, 90.0)
    other = _run(tmp_path_factory, "oif_roll_constant", {**cases, "away": TWO_STEPS["away"]}, 2, ROLLING)
    for a, b in zip(solved.values(), other.values()):
        assert_same_lp(a, b)


def _chain(first: dict, **plant) -> tuple[list, list]:
    """The solve ``build`` with the parameters *first* before the dispatch solve, both of one step."""
    periods = b64({"value_type": "str", "data": ["p2020"]}, "array")
    entities, values = named_apart("_c", *_plant(240.0, g2={"existing": 300.0}, plant=plant))
    return [["solve", "build", None], *entities], [
        *_steps(1), ["model", "flexTool", "solves", b64({"value_type": "str", "data": ["build", SOLVE]}, "array")],
        ["solve", "build", "solve_mode", b64("single_solve")], ["solve", "build", "realized_periods", periods],
        ["solve", "build", "period_timeset", b64({"index_type": "str", "data": [["p2020", "2day"]]}, "map")],
        *(["solve", "build", name, periods if value is None else b64(value)] for name, value in first.items()), *values]


def test_integers_in_one_of_two_solves(tmp_path_factory) -> None:
    entities, values = _chain({"reduce_unit_detail_method": "integers"})
    solved, _folder, _scenario = _RUNS.get(tmp_path_factory, alt="oif_chain", base_chain=["init"], entities=entities, values=values)
    assert [_report(step, "c", "requirement_n_1") for step in solved.values()] == [_near(80.0), _near(100.0)]


@pytest.mark.parametrize("level, first", [("none", 140.0), ("integers", 120.0)])
def test_capacity_of_the_same_solve_fails_with_the_unit(tmp_path_factory, level, first) -> None:
    entities, values = _chain({"reduce_unit_detail_method": level, "invest_periods": None, "realized_invest_periods": None}, existing=2.0,
                              invest_method="invest_total", invest_min_total=100.0, invest_max_total=100.0, invest_cost=1.0,
                              lifetime_technical=20.0, discount_rate=0.05)
    values = [v for v in values if v[2] != "realized_periods"]
    solved, _folder, _scenario = _RUNS.get(tmp_path_factory, alt=f"oif_build_{level}", base_chain=["init"], entities=entities, values=values)
    build_step, dispatch = solved.values()
    assert _report(build_step, "c", "requirement_n_1") == _near(first)
    assert _report(dispatch, "c", "requirement_n_1") == _near(100.0)


def test_one_decision_per_coarse_step(tmp_path_factory) -> None:
    from tests.engine.test_reserve_one_unit_fails import _liquefier

    step = _liquefier(tmp_path_factory, "oif_coarse", existing=3.0, virtual_unitsize=5.0, startup_method="integer", startup_cost=1.0)
    assert _binaries(step) == 7
    assert len([r for r in lp_by_name(step)[0] if r.startswith("reserve_failure_full_up[")]) == 168


def test_forecasts_decide_for_themselves(tmp_path_factory) -> None:
    """A two-day solve with forecasts: every step of every forecast has its own decision, and its requirement is met."""
    from tests.db_utils import scenario_chain
    from tests.engine.test_coarse_flows import STOCH

    group, provider = ["rs", "up", "g"], ["rs", "up", "coal_plant", "demand_node"]
    solved, _folder, _scenario = _RUNS.get(
        tmp_path_factory, alt="oif_stoch", base_chain=scenario_chain(STOCH, "2_day_stochastic_dispatch"), fixture_json=STOCH,
        entities=[["upDown", "up", None], ["reserve", "rs", None], ["group", "g", None], ["group__node", ["g", "demand_node"], None],
                  ["reserve__upDown__group", group, None], [PROVIDER, provider, None],
                  [PROVIDER, ["rs", "up", "gas_plant", "demand_node"], None]],
        values=[["unit", "coal_plant", "existing", b64(4.0)], ["unit", "coal_plant", "virtual_unitsize", b64(100.0)],
                *(["unit", "coal_plant", name, b64(v)] for name, v in INTEGER.items()),
                ["reserve__upDown__group", group, "reserve_method", b64("large_failure_only")],
                [PROVIDER, provider, "large_failure_ratio", b64(1.0)], [PROVIDER, provider, "max_share", b64(0.0)]])
    from flextool.engine.output._reserve_report import reserve_requirement_report

    step = next(iter(solved.values()))
    assert step.flex_data.dt["d"].n_unique() > 1 and _binaries(step) == step.flex_data.dt.height
    summary, _provider, violations = reserve_requirement_report(step.flex_data, step.solution)
    flow = (utf8(step.solution.value("v_flow")).filter((pl.col("p") == "coal_plant") & (pl.col("sink") == "demand_node"))
            .select(period="d", time="t", mw=pl.col("value") * 100.0))
    both = summary.join(flow, on=["period", "time"])
    assert violations.height == 0 and both.height == step.flex_data.dt.height
    assert both["requirement_n_1"].to_list() == _near(*both.select(pl.min_horizontal("mw", 100.0)).to_series().to_list())
    assert build(step.flex_data).canonicalise().col_int.any()


# ─── random plants against a model of the test's own ───────────────────────

STEPS = 3


def _random_case(seed: int) -> dict:
    """Two plants of a town with random sizes, availability, minimum output, own reserve and ratios, beside g2 and a dear g3 without reserve."""
    r = random.Random(seed)
    plants = {}
    for i, name in enumerate(("p1", "p2")):
        varies = r.random() < 0.5
        available = [r.choice([1.0, 0.75, 2.0 / 3.0, 0.5, 0.34, 0.0]) for _ in range(STEPS)] if varies else [r.choice([1.0, 0.6])] * STEPS
        plants[name] = {"size": r.choice([50.0, 100.0]), "count": r.choice([1.0, 2.0, 3.0, 5.0]), "available": available,
                        "min_load": r.choice([0.0, 0.3, 0.6]), "cost": 10.0 + 4.0 * i, "share": r.choice([0.0, 0.1, 0.3]),
                        "reliability": r.choice([1.0, 0.8]), "ratio": r.choice([1.0, 1.2, 0.5])}
    return {"plants": plants, "load": [float(r.choice([40, 90, 150, 240, 380])) for _ in range(STEPS)],
            "g2_share": r.choice([0.2, 0.5, 0.9]), "penalty": r.choice([5000.0, 25.0])}


def _random_town(case: dict) -> tuple[list, list]:
    entities, values = _town(case["load"], g2_share=case["g2_share"])
    entities = [e for e in entities if "plant" not in e[1]]
    values = [[*v[:3], b64(case["penalty"])] if v[2] == "penalty_reserve" else v for v in values if "plant" not in v[1]]
    for name, p in case["plants"].items():
        link = [PROVIDER, ["rs", "up", name, "town"]]
        entities += [["unit", name, None], ["unit__outputNode", [name, "town"], None], [*link, None]]
        values += [["unit__outputNode", [name, "town"], "other_operational_cost", b64(p["cost"])], [*link, "max_share", b64(p["share"])],
                   [*link, "large_failure_ratio", b64(p["ratio"])], [*link, "reliability", b64(p["reliability"])],
                   ["unit", name, "startup_method", b64("integer")], ["unit", name, "virtual_unitsize", b64(p["size"])],
                   ["unit", name, "existing", b64(p["count"])], ["unit", name, "min_load", b64(p["min_load"])],
                   ["unit", name, "availability", _times(p["available"])]]
    entities += [["unit", "g3", None], ["unit__outputNode", ["g3", "town"], None]]
    values += [["unit", "g3", "existing", b64(1000.0)], ["unit__outputNode", ["g3", "town"], "other_operational_cost", b64(200.0)]]
    return entities, values


def _least_cost(case: dict) -> float:
    """The cost of the case by a mixed-integer model that knows nothing of the engine's rows."""
    total, big = 0.0, 1.0e4
    for t in range(STEPS):
        h = highspy.Highs()
        h.silent()
        h.setOptionValue("mip_rel_gap", 0.0)
        run2, run3, short = (h.addVariable(lb=0.0, obj=c) for c in (50.0, 200.0, case["penalty"]))
        held2 = h.addVariable(lb=0.0, ub=100.0 * case["g2_share"])
        h.addConstr(run2 + held2 <= 100.0)
        out, held = {}, {}
        for name, p in case["plants"].items():
            out[name], held[name] = h.addVariable(lb=0.0, obj=p["cost"]), h.addVariable(lb=0.0, ub=p["share"] * p["count"] * p["size"])
            online = h.addVariable(lb=0.0, ub=p["count"], type=highspy.HighsVarType.kInteger)
            h.addConstr(out[name] + held[name] <= p["available"][t] * p["count"] * p["size"])
            h.addConstr(out[name] + held[name] <= p["size"] * online)
            h.addConstr(out[name] >= p["min_load"] * p["size"] * online)
        h.addConstr(sum(out.values()) + run2 + run3 == case["load"][t])
        for name, p in case["plants"].items():
            can_hold = p["reliability"] if p["share"] > 0.0 else 0.0
            full = h.addVariable(lb=0.0, ub=1.0, type=highspy.HighsVarType.kInteger)
            others = held2 + short + sum(q["reliability"] * held[other] for other, q in case["plants"].items() if other != name)
            h.addConstr(others + big * full - p["ratio"] * out[name] >= 0.0)      # it fails with its own reserve
            h.addConstr(others + p["reliability"] * held[name] - big * full >= p["size"] * max(p["ratio"], can_hold) - big)
        h.minimize()
        assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        total += h.getInfo().objective_function_value
    return total


def test_random_plants_against_a_model_of_its_own(tmp_path_factory) -> None:
    random_cases = {f"r{seed}": _random_case(seed) for seed in range(30)}
    (step,) = _run(tmp_path_factory, "oif_random", {c: _random_town(case) for c, case in random_cases.items()}, STEPS).values()
    costs = {name: p["cost"] for name, p in random_cases["r0"]["plants"].items()} | {"g2": 50.0, "g3": 200.0}
    sizes = dict(utf8(step.flex_data.p_unitsize.frame.lazy().collect()).select("p", "value").iter_rows())
    found = dict.fromkeys(random_cases, 0.0)
    for process, flow in utf8(step.solution.value("v_flow")).select("p", "value").iter_rows():
        unit, case = process.rsplit("_", 1)
        found[case] += costs[unit] * sizes[process] * flow
    shortfalls = 0
    for case, data in random_cases.items():
        short = _report(step, case, "shortfall")
        shortfalls += any(s > 1.0 for s in short)
        found[case] += data["penalty"] * sum(short)
    assert found == {case: pytest.approx(_least_cost(data), rel=1e-6, abs=1e-2) for case, data in random_cases.items()}
    assert 3 < shortfalls < 28 and _binaries(step) > 50


# ─── random flows: a consumer with a part-load curve, a unit with two inputs, a link ───

SLOPE, SECTION = 5.0 / 3.0, 1.0 / 3.0       # the input of ``press`` per unit of output and per unit online, of one unit of capacity
COSTS = {"g2": 50.0, "g3": 200.0, "ga": 15.0, "dump": 30.0, "s2": 120.0, "h2": 60.0, "link": 1.0, "coal": 8.0}


def _random_flows(seed: int) -> dict:
    """``press`` (power to sea, idle draw), ``mix`` (power and coal to heat) and ``link`` (a to town), 1-3 units each, of which some are
    away.  In a town with too much power (``dump`` costs 30 CUR/MWh) the idle draw of units that are not available is worth something."""
    r = random.Random(1000 + seed)

    def plant(shares) -> dict:
        return {"size": r.choice([50.0, 100.0]), "count": r.choice([2.0, 3.0, 3.0, 1.0]), "share": r.choice(shares), "reliability": r.choice([1.0, 0.8]),
                "available": [r.choice([1.0, 1.0, 0.75, 2.0 / 3.0, 0.5, 1.0 / 3.0]) for _ in range(STEPS)]}

    return {"press": plant([0.0, 0.0, 0.2]) | {"ratio": r.choice([1.0, 1.2])},
            "mix": plant([0.0, 0.0, 0.2]) | {"ratios": (1.0, r.choice([1.0, 0.5])), "caps": (r.choice([1.0, 0.6]), r.choice([1.0, 0.7]))},
            "link": plant([1.0]) | {"ratio": r.choice([1.0, 1.2, 0.5])},
            "town": [float(r.choice([500, 250, 0, -100, -250])) for _ in range(STEPS)], "sea": [float(r.choice([40, 100, 120, 200, 300])) for _ in range(STEPS)],
            "heat": [float(r.choice([30, 90, 150])) for _ in range(STEPS)], "g2_share": r.choice([0.2, 0.5, 0.9]), "penalty": r.choice([5000.0, 40.0])}


def _flow_town(case: dict) -> tuple[list, list]:
    nodes = {"town": case["town"], "sea": [-v for v in case["sea"]], "heat": [-v for v in case["heat"]], "a": [0.0] * STEPS, "coal": [1000.0] * STEPS}
    entities = [["group", "g", None], ["reserve", "rs", None], *(["node", n, None] for n in nodes)]
    entities += [["group__node", ["g", n], None] for n in ("town", "coal")]
    values = [row for n, inflow in nodes.items() for row in (
        ["node", n, "node_type", b64("balance")], ["node", n, "inflow", _times(inflow)], ["node", n, "penalty_up", b64(100000.0)],
        ["node", n, "penalty_down", b64(0.0 if n == "coal" else 100000.0)])]
    for direction in ("up", "down"):
        group = ["reserve__upDown__group", ["rs", direction, "g"]]
        entities.append([*group, None])
        values += [[*group, "reserve_method", b64("large_failure_only")], [*group, "penalty_reserve", b64(case["penalty"])]]
    for unit, node, side in (("g2", "town", "output"), ("g3", "town", "output"), ("ga", "a", "output"), ("s2", "sea", "output"), ("h2", "heat", "output"),
                             ("dump", "town", "input")):
        arc = [f"unit__{side}Node", [unit, node]]
        entities += [["unit", unit, None], [*arc, None]]
        values += [["unit", unit, "existing", b64(200.0 if unit == "g2" else 2000.0)], [*arc, "other_operational_cost", b64(COSTS[unit])]]
    for name in ("press", "mix"):
        entities.append(["unit", name, None])
        values += [["unit", name, "startup_method", b64("integer")], ["unit", name, "efficiency", b64(0.5)]]
    values += [["unit", "press", "conversion_method", b64("min_load_efficiency")], ["unit", "press", "efficiency_at_min_load", b64(0.4)],
               ["unit", "press", "min_load", b64(0.4)], ["unit__inputNode", ["mix", "coal"], "other_operational_cost", b64(COSTS["coal"])]]
    entities += [["unit__inputNode", ["press", "town"], None], ["unit__outputNode", ["press", "sea"], None], ["unit__outputNode", ["mix", "heat"], None],
                 ["connection", "link", None], ["connection__node__node", ["link", "a", "town"], None]]
    values += [["connection", "link", "startup_method", b64("integer")], ["connection", "link", "transfer_method", b64("regular")],
               ["connection", "link", "other_operational_cost", b64(COSTS["link"])]]
    for node, cap in zip(("town", "coal"), case["mix"]["caps"]):
        entities.append(["unit__inputNode", ["mix", node], None])
        values.append(["unit__inputNode", ["mix", node], "input_share_max", b64(cap)])
    for name, cls in (("press", "unit"), ("mix", "unit"), ("link", "connection")):
        p = case[name]
        values += [[cls, name, "virtual_unitsize", b64(p["size"])], [cls, name, "existing", b64(p["count"])], [cls, name, "availability", _times(p["available"])]]
    fails = [(PROVIDER, "down", "press", "town", case["press"]["ratio"]), (LINK, "up", "link", "town", case["link"]["ratio"]),
             *((PROVIDER, "down", "mix", node, ratio) for node, ratio in zip(("town", "coal"), case["mix"]["ratios"]))]
    for cls, direction, name, node, ratio in fails:
        link = [cls, ["rs", direction, name, node]]
        entities.append([*link, None])
        values += [[*link, "large_failure_ratio", b64(ratio)], [*link, "reliability", b64(case[name]["reliability"])]]
        if name != "link":                                        # the link has the default max_share
            values.append([*link, "max_share", b64(case[name]["share"])])
    for direction in ("up", "down"):
        entities.append([PROVIDER, ["rs", direction, "g2", "town"], None])
        values.append([PROVIDER, ["rs", direction, "g2", "town"], "max_share", b64(case["g2_share"])])
    return entities, values


class _Lp(highspy.Highs):
    def __init__(self) -> None:
        super().__init__()
        self.silent()
        self.setOptionValue("mip_rel_gap", 0.0)

    def solved(self, *, most: bool = False) -> float:
        (self.maximize if most else self.minimize)()
        assert self.getModelStatus() == highspy.HighsModelStatus.kOptimal
        return self.getInfo().objective_function_value


def _most_of_a_mixer(p: dict) -> float:
    """The most that one full unit takes from the group, the reserve that it could hold included: input 2 per unit of output, each fuel up to its cap."""
    h = _Lp()
    held = p["reliability"] if p["share"] > 0.0 else 0.0
    flows = [h.addVariable(lb=0.0, obj=ratio * p["size"]) for ratio in p["ratios"]]
    for flow, cap in zip(flows, p["caps"]):
        h.addConstr(flow + h.addVariable(lb=0.0, obj=held * p["size"]) <= 2.0 * cap)
    h.addConstr(sum(flows) <= 2.0)
    return h.solved(most=True)


def _least_cost_of_flows(case: dict) -> float:
    """The cost of the case by a mixed-integer model that knows nothing of the engine's rows."""
    total, big = 0.0, 1.0e4
    press, mix, link = (case[k] for k in ("press", "mix", "link"))
    held = {k: case[k]["reliability"] if case[k]["share"] > 0.0 else 0.0 for k in ("press", "mix", "link")}
    for t in range(STEPS):
        h = _Lp()
        v = {k: h.addVariable(lb=0.0, obj=COSTS[k]) for k in ("g2", "g3", "ga", "dump", "s2", "h2")}
        up, down = (h.addVariable(lb=0.0, ub=200.0 * case["g2_share"]) for _ in range(2))
        h.addConstr(v["g2"] + up <= 200.0)
        h.addConstr(down <= v["g2"])
        online = {k: h.addVariable(lb=0.0, ub=case[k]["count"], type=highspy.HighsVarType.kInteger) for k in ("press", "mix", "link")}
        built = {k: case[k]["count"] * case[k]["size"] * case[k]["available"][t] for k in online}
        run = {k: case[k]["size"] * online[k] for k in online}
        sea, more = h.addVariable(lb=0.0), h.addVariable(lb=0.0, ub=press["share"] * press["count"] * press["size"] * (SLOPE + SECTION))
        drawn = SLOPE * sea + SECTION * run["press"]
        h.addConstr(sea >= 0.4 * run["press"])
        for most in (built, run):
            h.addConstr(sea + (1.0 / SLOPE) * more <= most["press"])
        fuels = [h.addVariable(lb=0.0, obj=cost) for cost in (0.0, COSTS["coal"])]
        kept = [h.addVariable(lb=0.0, ub=2.0 * cap * mix["share"] * mix["count"] * mix["size"]) for cap in mix["caps"]]
        for fuel, own, cap in zip(fuels, kept, mix["caps"]):
            for most in (built, run):
                h.addConstr(fuel + own <= 2.0 * cap * most["mix"])
        for most in (built, run):
            h.addConstr(sum(fuels) <= 2.0 * most["mix"])
        there, back = (h.addVariable(lb=0.0, obj=COSTS["link"]) for _ in range(2))
        spare = h.addVariable(lb=0.0, ub=link["count"] * link["size"])
        for most in (built, run):
            h.addConstr(there <= most["link"])
            h.addConstr(back <= most["link"])
            h.addConstr(spare + there - back <= most["link"])
        h.addConstr(v["g2"] + v["g3"] + there - back - v["dump"] - drawn - fuels[0] == -case["town"][t])
        h.addConstr(v["ga"] + back - there == 0.0)
        h.addConstr(sea + v["s2"] == case["sea"][t])
        h.addConstr(0.5 * sum(fuels) + v["h2"] == case["heat"][t])
        short = {d: h.addVariable(lb=0.0, obj=case["penalty"]) for d in ("up", "down")}
        own = {"press": press["reliability"] * more, "mix": mix["reliability"] * sum(kept), "link": link["reliability"] * spare}
        reserve = {"up": up + short["up"] + own["link"], "down": down + short["down"] + own["press"] + own["mix"]}
        for name, direction, flow, full in (
                ("press", "down", press["ratio"] * drawn, press["size"] * (SLOPE + SECTION) * max(press["ratio"], held["press"])),
                ("mix", "down", mix["ratios"][0] * fuels[0] + mix["ratios"][1] * fuels[1], _most_of_a_mixer(mix)),
                ("link", "up", link["ratio"] * there, link["size"] * max(link["ratio"], held["link"]))):
            z = h.addVariable(lb=0.0, ub=1.0, type=highspy.HighsVarType.kInteger) if case[name]["count"] > 1.0 else None
            h.addConstr(reserve[direction] - flow - own[name] + (0.0 if z is None else big * z) >= 0.0)      # it fails with its own reserve
            if z is not None:
                h.addConstr(reserve[direction] - big * z >= full - big)
        total += h.solved()
    return total


def _loss_of_one_unit(case: dict, name: str, online: float, flows: list[float], held: list[float]) -> float:
    """The largest loss that one unit can have, the reserve it holds included, when the plant has these *flows* and holds these reserves
    (per unit of capacity; ``press``: the output and the draw it can add): the others must be able to have the rest."""
    p, h = case[name], _Lp()
    ratios = p["ratios"] if name == "mix" else (p["ratio"] * (SLOPE if name == "press" else 1.0),)
    ends = [(h.addVariable(lb=0.0, ub=flow, obj=ratio), h.addVariable(lb=0.0, ub=own, obj=p["reliability"])) for ratio, flow, own in zip(ratios, flows, held)]
    caps = [2.0 * cap for cap in p["caps"]] if name == "mix" else [1.0]
    room = 1.0e-7
    for (flow, own), cap, all_flow, all_own in zip(ends, caps, flows, held):
        per = 1.0 / SLOPE if name == "press" else 1.0
        h.addConstr(flow + per * own <= cap)
        h.addConstr(flow + per * own >= all_flow + per * all_own - cap * (online - 1.0) - room)
        if name == "press":
            h.addConstr(flow >= 0.4)
            h.addConstr(flow <= all_flow - 0.4 * (online - 1.0) + room)
    if name == "mix":
        h.addConstr(sum(flow for flow, _own in ends) <= 2.0)
        h.addConstr(sum(flow for flow, _own in ends) >= sum(flows) - 2.0 * (online - 1.0) - room)
    return p["size"] * (h.solved(most=True) + (p["ratio"] * SECTION if name == "press" else 0.0))


def test_random_flows_against_a_model_of_its_own(tmp_path_factory) -> None:
    cases = {f"f{seed}": _random_flows(seed) for seed in range(40)}
    (step,) = _run(tmp_path_factory, "oif_flows_random", {c: _flow_town(case) for c, case in cases.items()}, STEPS).values()
    from flextool.engine.output._reserve_report import reserve_requirement_report

    summary, _provider, violations = reserve_requirement_report(step.flex_data, step.solution)
    assert violations.height == 0, violations
    sizes = dict(utf8(step.flex_data.p_unitsize.frame.lazy().collect()).select("p", "value").iter_rows())
    flow = {(p, a.rsplit("_", 1)[0], b.rsplit("_", 1)[0], t): value
            for p, a, b, t, value in utf8(step.solution.value("v_flow")).select("p", "source", "sink", "t", "value").iter_rows()}
    reserve = {(p, n.rsplit("_", 1)[0], ud, t): value for p, n, ud, t, value in utf8(step.solution.value("v_reserve")).select("p", "n", "ud", "t", "value").iter_rows()}
    online = {(p, t): round(value) for p, t, value in utf8(step.solution.value("v_online_integer")).select("p", "t", "value").iter_rows()}
    found = dict.fromkeys(cases, 0.0)
    for (process, source, _sink, _t), value in flow.items():
        name, case = process.rsplit("_", 1)
        found[case] += COSTS.get("coal" if (name, source) == ("mix", "coal") else name, 0.0) * sizes[process] * value
    covered = {}
    for group, direction, t, provided, short in summary.select("node_group", "updown", "time", "provided", "shortfall").iter_rows():
        case = group.rsplit("_", 1)[1]
        covered[case, direction.rsplit("_", 1)[0], t] = provided + short
        found[case] += cases[case]["penalty"] * short
    assert found == {case: pytest.approx(_least_cost_of_flows(data), rel=1e-6, abs=1e-2) for case, data in cases.items()}

    idle = 0
    for (process, t), count in online.items():
        name, case = process.rsplit("_", 1)
        if count == 0:
            continue
        p, arcs = cases[case][name], {"press": (("town", "sea"),), "mix": (("town", "mix"), ("coal", "mix")), "link": (("a", "town"),)}[name]
        flows = [value for source, sink in arcs for (q, a, b, u), value in flow.items() if (q, a, b, u) == (process, source, sink, t)]
        nodes = ("town", "coal") if name == "mix" else ("town",)
        direction = "up" if name == "link" else "down"
        held = [sum(value for (q, n, ud, u), value in reserve.items() if (q, n, u) == (process, node, t) and ud.startswith(direction)) for node in nodes]
        if name == "link":
            # What the circuits hold by stopping a flow away from the town belongs to circuits that bring nothing.
            held = [min(held[0], max(0.0, count - flows[0]))]
        assert len(flows) == len(nodes), process
        idle += name == "press" and count > p["count"] * p["available"][int(t[1:]) - 1] + 1e-6
        assert covered[case, direction, t] >= _loss_of_one_unit(cases[case], name, count, flows, held) - 1e-4, (process, t)
    assert idle > 5 and 10 < summary.filter(pl.col("shortfall") > 1.0).height < summary.height - 10
