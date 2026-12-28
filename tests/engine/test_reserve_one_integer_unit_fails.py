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
* **two outputs** with ``large_failure_ratio`` 1 and 0.5: a full unit has all of its 100 MW at the first, so 100.  150 + 100 MW: 200, so 100.  50 + 60 MW:
  80.
* **circuits**: a link of 2 x 100 MW from cheap power (20 CUR/MWh) to a town of 150 MW, where g2 runs 150 − f and can hold min(50, 100 − (150 − f)).  The
  loss min(f, 100) is at least 50 more than that at every flow f, so the link carries all 150: 100 against 50.
* **random plants** against a mixed-integer model of the test's own: per plant and step a choice between "all of the output and of the reserve" and
  "one full unit", written without the number of units.
"""
from __future__ import annotations

import random

import highspy
import polars as pl
import pytest

from flextool.engine.model._reserve import reserve_shortfall_scale
from tests.db_utils import named_apart
from tests.engine._lp_rows import assert_same_lp, lp_by_name
from tests.engine._unit_db import RunCache, b64, build, utf8
from tests.engine.test_reserve_one_unit_fails import (
    AVAILABLE, PROVIDER, ROLLING, SOLVE, _consumer, _link, _mw, _near, _report, _steps, _times, _town,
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
