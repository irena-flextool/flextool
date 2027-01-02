"""A planning solve for a period that several solves realize: one with unequal ``timeset_weights`` of its own keeps them, as they say how much
of the year each step stands for; one without takes the weights of the solves that realize the period
(``_step_weights.StepWeights.share``).  Its counted hours are those that the weights of these solves give its steps.

The period p1 is t1-t8, 1 h each, 1095 h of the year a step.  Coal costs 10 CUR/MWh, the clean unit 100.  The planning solve U
contains D1, which realizes t1-t4, and mostly D2, which realizes t5-t8.
"""
from __future__ import annotations

import polars as pl
import pytest
import spinedb_api as api

from tests.engine._unit_db import utf8
from tests.engine.test_rolling_timeset_weights import _coal, _map, _run
from tests.engine.test_shared_period_weights import _limit

pytestmark = pytest.mark.solver


def _solve(timesets: "str | dict", *below: str, hands: bool = True, **own) -> dict:
    """A solve on *timesets* (a name: in p1).  With solves *below* it, it realizes nothing and hands its plan to them."""
    of = {"p1": timesets} if isinstance(timesets, str) else timesets
    periods = api.Array(list(of))
    upper = {"contains_solves": api.Array(list(below)), "realized_periods": api.Array([]),
             **({"plans_to_lower_solve_periods": periods} if hands else {})} if below else {"realized_periods": periods}
    return {"period_timeset": _map(of, "period"), "years_represented": _map(dict.fromkeys(of, 1.0), "period"), **upper, **own}


def _invests(*periods: str) -> dict:
    return {"invest_periods": api.Array(list(periods)), "realized_invest_periods": api.Array(list(periods))}


#: The steps that the solves have: (first step, hours, timeset_weights).
TIMESETS = {"early": ("t1", 4, None), "late": ("t5", 4, None),
            "two": ("t2", 2, {"t2": 2.0, "t3": 6.0}),                            # 2 h with demand and 6 h without
            "five": ("t1", 5, {"t1": 1.0, "t2": 1.0, "t3": 1.0, "t4": 1.0, "t5": 4.0}),   # t5 stands for t5-t8
            "all": ("t1", 8, None), "six": ("t1", 6, None), "t1_t2": ("t1", 2, None), "t3_t4": ("t3", 2, None),
            "heavy": ("t1", 4, {"t1": 3.0, "t2": 3.0, "t3": 1.0, "t4": 1.0}),    # 1.5 and 0.5
            "middle": ("t1", 4, {"t1": 1.0, "t2": 3.0, "t3": 3.0, "t4": 1.0}),   # 0.5 and 1.5
            "t2_t3": ("t2", 2, None), "t2": ("t2", 1, None), "t3": ("t3", 1, None), "t5_t6": ("t5", 2, None),
            "alike": ("t1", 8, {f"t{i}": 7.0 for i in range(1, 9)})}
INVEST = _invests("p1")
D1, D2 = {"D1": _solve("early")}, {"D2": _solve("late")}
HEAVY = {"D1": _solve("heavy")}


def _invested(tmp_path_factory, solves: dict, top: list, name: str) -> tuple:
    """Demand of 10 MW in t1-t2 and none in t3-t8; a new free unit costs 30 CUR/kW a year.  The MW that solve *name* builds per
    period, and its costs."""
    steps = _run(tmp_path_factory, first=2.0, solves=solves, timesets=TIMESETS, top=top,
                 entities=[("unit", "new"), ("unit__outputNode", ("new", "e"))], values=[
                     ("node", "e", "inflow", _map({f"t{i}": -10.0 if i < 3 else 0.0 for i in range(1, 9)}, "time")),
                     *(("unit", "new", key, value) for key, value in {
                         "invest_method": "invest_no_limit", "efficiency": 1.0, "fixed_cost": 30.0, "lifetime_technical": 20.0,
                         "virtual_unitsize": 1.0, "discount_rate": 0.05}.items())])
    built = utf8(steps[name].solution.value("v_invest_p")).filter(pl.col("value") > 1e-6)
    assert built["d"].is_unique().all()
    return dict(built.select("d", "value").iter_rows()), steps[name].obj


@pytest.mark.parametrize("solves, top, name", [
    ({"U": _solve("two", "D1", "D2", **INVEST), **D1, **D2}, ["U"], "U"),
    ({"U": _solve("five", "D1", "D2", **INVEST), **D1, **D2}, ["U"], "U"),
    ({"U": _solve("five", "D1", **INVEST), **D1, **D2}, ["U", "D2"], "U"),
    ({"U": _solve("five", "D1", "D2", **INVEST), "D1": _solve("t1_t2"), "D2": _solve("t3_t4")}, ["U"], "U"),
    ({"T": _solve("two", "U", **INVEST), "U": _solve("two", "D1", "D2"), **D1, **D2}, ["T"], "T"),
    ({"T": _solve("two", "U", **INVEST), "U": _solve("two", "D1", "D2", hands=False), **D1, **D2}, ["T"], "T"),
    ({"T": _solve("five", "U", **INVEST), "U": _solve("five", "D1"), **D1, **D2}, ["T", "D2"], "T"),
    ({"T": _solve("five", "U", **INVEST), "U": _solve("five", "D1", hands=False), **D1, **D2}, ["T", "D2"], "T"),
    ({"T": _solve("five", "U", **INVEST), "U": _solve("five", "D1", "D2"), "D1": _solve("t1_t2"), "D2": _solve("t3_t4")}, ["T"], "T"),
    ({"U": _solve("two", "D1", "D2", **INVEST), "D1": _solve("t2"), "D2": _solve("t3")}, ["U"], "U"),
    ({"U": _solve("two", "D1", "D2", **INVEST), "D1": _solve("middle"), **D2}, ["U"], "U"),
    ({"T": _solve("five", "U", **INVEST), "U": _solve("five", "D1"), **HEAVY, **D2}, ["T", "D2"], "T")],
    ids=["sample_of_both", "all_of_one_sample_of_the_other", "sample_of_the_rest_of_the_period", "sample_of_a_look_ahead",
         "three_levels", "three_levels_one_plan", "three_levels_the_rest_later", "three_levels_the_rest_later_one_plan",
         "three_levels_look_ahead", "dispatch_on_the_sample", "other_weights_below", "three_levels_other_weights_below"])
def test_a_sample_keeps_its_weights(tmp_path_factory, solves, top, name):
    """In each sample t1-t2 stand for 2 of the 8 h.  The unit saves 2 h * 1095 * 10 CUR/MWh = 21.9 CUR/kW a year, less than 30, so nothing
    is built: 10 MW * 2 h * 1095 * 10 = 219,000 CUR a year.  Weighed as in D1 and D2, alike, the demand lasted 1/2 (t2 of t2-t3) or
    2/5 of the year (43.8 or 35.04 CUR/kW), and 10 MW were built.  D1 with weights of its own changes nothing, also where
    it counts t2 and t3 as 3 h (*other_weights_below*): U then counts 3 h too, in its costs and in its share of the year."""
    built, cost = _invested(tmp_path_factory, solves, top, name)
    assert built == {} and cost == pytest.approx(219_000.0, rel=1e-6)


@pytest.mark.parametrize("solves, top", [
    ({"U": _solve("all", "D1", "D2", **INVEST), **HEAVY, **D2}, ["U"]),
    ({"U": _solve("all", "D1", "D2", new_stepduration=2.0, **INVEST), **HEAVY, **D2}, ["U"]),
    ({"U": _solve("all", "D1", **INVEST), **HEAVY, **D2}, ["U", "D2"]),
    ({"U": _solve("six", "D1", "D2", **INVEST), "D1": _solve("heavy"), "D2": _solve("t3_t4")}, ["U"]),
    ({"U": _solve("alike", "D1", "D2", **INVEST), **HEAVY, **D2}, ["U"])],
    ids=["all", "longer_steps", "the_rest_of_the_period", "look_ahead", "equal_weights"])
def test_a_solve_with_all_the_time_weighs_it_as_the_solves_below(tmp_path_factory, solves, top):
    """D1 counts t1-t2 1.5 h each, 3 of the 8 h.  The unit saves 3 * 1095 * 10 = 32.85 CUR/kW a year: 10 MW, 300,000 CUR.  By its own
    weights (none) U saw 2 h and built nothing.  (*look_ahead*: 3 of the 6 h that U has, still more than 30.)"""
    built, cost = _invested(tmp_path_factory, solves, top, "U")
    assert built == {"p1": pytest.approx(10.0)} and cost == pytest.approx(300_000.0, rel=1e-6)


def test_a_sample_without_weights_counts_its_steps_alike(tmp_path_factory):
    """U holds t2 (demand, 1.5 h in D1) and t3 (none, 0.5 h): the demand is 1/2 of its time, 43.8 CUR/kW, as its author gave no weights."""
    built, cost = _invested(tmp_path_factory, {"U": _solve("t2_t3", "D1", "D2", **INVEST), **HEAVY, **D2}, ["U"], "U")
    assert built == {"p1": pytest.approx(10.0)} and cost == pytest.approx(300_000.0, rel=1e-6)


def test_each_period_by_itself(tmp_path_factory):
    """U holds a sample of p1 and all of p2, where D1 counts t1-t2 1.5 h each: 21.9 CUR/kW in p1 and 32.85 in p2, so 10 MW in p2 only."""
    built, _cost = _invested(tmp_path_factory, {
        "U": _solve({"p1": "two", "p2": "all"}, "D1", "D2", **_invests("p1", "p2")), "D1": _solve({"p1": "early", "p2": "heavy"}),
        "D2": _solve({"p1": "late", "p2": "late"})}, ["U"], "U")
    assert built == {"p2": pytest.approx(10.0)}


def test_a_storage_plan_on_a_sample(tmp_path_factory):
    """U holds t4-t6: t4 stands for t1-t4 (4 h), t5 and t6 for t5-t8 (2 h each).  Demand is 1 MW in t1-t4, t6 and t8.  Coal cannot run in t6
    and t8, but it can fill the storage in t5 and t7.  A MWh of it saves 90 CUR in t1-t4, where clean power costs 100, and 40 in t6 and
    t8, where it costs 50.  The annual CO2 cap allows 5 MWh of coal.

    U: 1 MW * 4 h in t4, and the last MWh is 0.5 MW in the 2 h of t5.  So 0.5 MWh are stored at the end of t5, where D1 (t1-t5) ends.
    10 * 4 + (5 + 25) * 2 = 100 CUR, 109,500 a year.  With equal weights of 8/3 h: 5 / (8/3) - 1 = 0.875 MWh."""
    no_coal = (6, 8)
    storage = {"storage_method": "round_trip_combined_limit", "unit_size_energy": 1.0, "unit_size_flow": 1.0, "efficiency": 1.0,
               "number_of_existing_storages": 1.0, "storage_binding_method": "bind_forward_only",
               "storage_start_end_method": "fix_start", "storage_state_start": 0.0, "storage_nested_method": "fix_quantity"}
    steps = _run(
        tmp_path_factory, first=2.0, top=["U"], solves={"U": _solve("three", "D1", "D2"), "D1": _solve("t1_t5"), "D2": _solve("t6_t8")},
        timesets={"three": ("t4", 3, {"t4": 2.0, "t5": 1.0, "t6": 1.0}), "t1_t5": ("t1", 5, None), "t6_t8": ("t6", 3, None)},
        entities=[("storage", "S"), ("storage__node", ("S", "e")), ("group", "g"), ("group__node", ("g", "mine"))], values=[
            ("node", "e", "inflow", _map({f"t{i}": -1.0 if i in no_coal or i < 5 else 0.0 for i in range(1, 9)}, "time")),
            ("unit", "coal", "availability", _map({f"t{i}": 0.0 if i in no_coal else 1.0 for i in range(1, 9)}, "time")),
            ("unit__outputNode", ("clean", "e"), "other_operational_cost",
             _map({f"t{i}": 50.0 if i in no_coal else 100.0 for i in range(1, 9)}, "time")),
            ("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", 5 * 1095.0),
            *(("storage", "S", key, value) for key, value in storage.items())])
    upper, first, _second = steps.values()
    levels = [dict(utf8(step.solution.value("v_state")).select("t", "value").iter_rows()) for step in (upper, first)]
    assert upper.obj == pytest.approx(109_500.0, rel=1e-6)
    assert levels[0] == pytest.approx({"t4": 0.0, "t5": 0.5, "t6": 0.0}, abs=1e-6)
    assert levels[1]["t5"] == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("kind", ["price_ladder_annual", "period_total"])
@pytest.mark.parametrize("first, demand, coal, cost", [
    (1.0, [2.0, 2.0, 2.0, 0.0], 13 / 3, 210 * 1.5 * 8760 / 6), (3.0, [3.0, 3.0, 2.0, 0.0], 7.0, 170 * 0.5 * 8760 / 2)],
    ids=["light_first", "heavy_first"])
def test_a_limit_in_a_plan_for_the_later_part(tmp_path_factory, kind, first, demand, coal, cost):
    """A holds t1-t8 and realizes t1-t4, 0.75 MW of coal; U plans t5-t8 and holds all the time of the rolls below it.  The limit is 8 MWh of
    coal in the period, each times its weight, and clean power runs in t7-t8 only.

    Weights 0.5, 1.5: A used 1.5, so U has 6.5 / 1.5 = 13/3 MWh: 4 in t5-t6, 1/3 in t7; 130/3 + 500/3 = 210 CUR of weight 1.5 in 6 h.
    Weights 1.5, 0.5: A used 4.5, so U has 3.5 / 0.5 = 7 MWh: 6 and 1; 70 + 100 = 170 CUR of weight 0.5 in 2 h."""
    limit = _limit(kind, 8760.0)
    steps = _run(tmp_path_factory, first=first, top=["A", "U"], timesets={"late": ("t5", 4, None)}, entities=limit.get("entities", ()),
                 solves={"A": _solve("ts"), "U": _solve("late", "L"),
                         "L": _solve("late", solve_mode="rolling_window", rolling_solve_jump=2.0, rolling_solve_horizon=2.0)},
                 values=[*limit["values"], ("node", "e", "inflow", _map({f"t{i}": -v for i, v in enumerate([0.75] * 4 + demand, 1)}, "time")),
                         ("unit", "clean", "availability", _map({f"t{i}": float(i > 6) for i in range(1, 9)}, "time"))])
    assert _coal(steps["U"]) == pytest.approx(coal, abs=1e-6)
    assert steps["U"].obj == pytest.approx(cost, rel=1e-6)


#: Only coal can run in t1-t4.
LATE_CLEAN = ("unit", "clean", "availability", _map({f"t{i}": float(i > 4) for i in range(1, 9)}, "time"))


def test_a_limit_in_a_plan_on_a_sample_without_weights(tmp_path_factory):
    """A realizes t1-t4 at 0.5 h a step, 0.75 MW of coal, 1.5 of the 8 weighted MWh.  U holds t5-t6 of the rest, which count 1.5 h each: up to
    there the period is 2 + 3 = 5 h, 5 MWh, less 1.5.  So 3.5 / 1.5 = 7/3 MWh of coal.  With 1 h a step of its own it took 2.5."""
    limit = _limit("period_total", 8760.0)
    steps = _run(tmp_path_factory, first=1.0, top=["A", "U"], timesets={**TIMESETS}, entities=limit["entities"],
                 solves={"A": _solve("ts"), "U": _solve("t5_t6", "L"), "L": _solve("late")},
                 values=[*limit["values"], ("node", "e", "inflow", _map({f"t{i}": -0.75 if i < 5 else -2.0 for i in range(1, 9)}, "time")), LATE_CLEAN])
    assert _coal(steps["U"]) == pytest.approx(7 / 3, abs=1e-6)


@pytest.mark.parametrize("first, weight", [(1.0, 1.5), (2.0, 1.0)], ids=["unequal", "equal"])
def test_a_planning_stage_of_a_market_design(tmp_path_factory, first, weight):
    """A realizes t1-t4; the market design has t5-t8, a stage *da* of 4 h and the realization *rt*, 1 h at a time.  10 MW of demand there, 1 MW
    in A, from coal.  *da* fixes its flows for *rt*.  The cap leaves *rt* 18 t (light first: 20 t less 2) or 12 t (equal: 16 less 4), 12 MWh at
    the weight of the step.  With 1 h a step *da* planned 20 * 6 / 8 - 2 = 13 MWh, and *rt* had 1 MWh of unmet demand."""
    used = 4.0 * (2.0 - weight)
    cap = used + 12.0 * weight
    steps = _run(tmp_path_factory, first=first, top=["A", "M"], timesets={"late": ("t5", 4, None)},
                 entities=[("group", "g"), ("group__node", ("g", "mine"))],
                 solves={"A": _solve("ts"), "M": _solve("late", solve_mode="market_design", market_stages=api.Array(["da", "rt"])),
                         "da": _solve("late", solve_mode="rolling_window", rolling_solve_jump=4.0, rolling_solve_horizon=4.0),
                         "rt": _solve("late", solve_mode="rolling_window", rolling_solve_jump=1.0, rolling_solve_horizon=3.0)},
                 values=[("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", cap * 1095.0),
                         LATE_CLEAN,
                         ("node", "e", "inflow", _map({f"t{i}": -1.0 if i < 5 else -10.0 for i in range(1, 9)}, "time"))])
    (da,), rolls = ([s for name, s in steps.items() if name.startswith(stage)] for stage in ("da", "rt"))
    assert _coal(da) == pytest.approx(12.0, abs=1e-6)
    # Each roll of rt has 1 h that it realizes; no demand is unmet: 10,000 CUR/MWh is far above the 100 of the clean unit.
    assert len(rolls) == 4 and max(s.obj for s in rolls) < 3 * 10 * 100 * weight * 1095 * 1.001
