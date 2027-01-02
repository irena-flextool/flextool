"""A CO2 plan (``co2_max_nested_method`` *cap_from_upper_level*) of a solve that holds only the later part of a period.

The period p1 is t1-t8, 1 h each, with equal weights unless a case says otherwise.  Solve A holds them all and realizes t1-t4.  Solve U plans t5-t8 and hands its plan
to L, which it contains and which realizes t5-t8 in two rolls of 2 h without look-ahead.  The annual cap is 8760 t/a, so 8 t in the
period.  Coal emits 1 t per MWh and costs 10 CUR/MWh; the clean unit costs 100 and runs only in t7 and t8, so what is emitted in
each step is unique.  Unmet demand costs 10,000.

What U may emit: 8 t less A's tonnes.  A roll may have emitted in the period, when its horizon ends: A's tonnes, what U planned
up to there, and the part of U's unused allowance that belongs to the hours of U reached.
"""
from __future__ import annotations

import pytest
import spinedb_api as api

from flextool.engine.input._solve_state import FlexToolConfigError
from tests._support.result_frames import read_lean_parquet
from tests.engine._unit_db import utf8, write_run_outputs
from tests.engine.test_rolling_timeset_weights import _coal, _map, _run

pytestmark = pytest.mark.solver

CAP = 8760.0
ROLLS = {"solve_mode": "rolling_window", "rolling_solve_jump": 2.0, "rolling_solve_horizon": 2.0}


def _model(tmp_path_factory, demand: list, *, fee=None, start: str = "t5", first: float = 2.0, forecasts: bool = False, own: "tuple | None" = None,
           top_level: bool = False, just_db: bool = False):
    """The steps of A, U and the two rolls of L with the *demand* of t1-t8 [MW] and a *fee* above the cap.  *start* t1: U and L hold the
    whole period and A does not run.  *first*: the weight of t1-t4, 4 - *first* in t5-t8 (2: equal).  *forecasts*: U plans two equal forecasts from t5, of which f1 is the realized one.
    *own*: the weights of the top planning solve in t5-t8; *top_level*: that is T, which contains U."""
    part = _map({"p1": "late"} if start == "t5" else {"p1": "ts"}, "period")
    solves = {"A": {}, "U": {"period_timeset": part, "contains_solves": api.Array(["L"]), "realized_periods": api.Array([]),
                             "plans_to_lower_solve_periods": api.Array(["p1"])},
              "L": {"period_timeset": part, **ROLLS}}
    if top_level:
        solves["T"] = {**solves["U"], "contains_solves": api.Array(["U"])}
    if own:
        solves["T" if top_level else "U"]["period_timeset"] = _map({"p1": "own"}, "period")
    if forecasts:
        solves["U"]["stochastic_branches"] = _map({"p1": _map({f: _map({"t5": _map({realized: 0.5}, "realized")}, "time")
                                                               for f, realized in (("f1", "yes"), ("f2", "no"))}, "branch")}, "period")
    values = [
        ("node", "e", "inflow", _map({f"t{i}": -mw for i, mw in enumerate(demand, 1)}, "time")),
        ("unit", "clean", "availability", _map({f"t{i}": float(i > 6) for i in range(1, 9)}, "time")),
        ("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", CAP),
        ("group", "g", "co2_max_nested_method", "cap_from_upper_level")]
    if fee is not None:
        values.append(("group", "g", "fee_above_co2_max_annual", fee))
    return _run(tmp_path_factory, first=first, solves=solves, values=values,
                timesets={"late": ("t5", 4, None), **({"own": ("t5", 4, dict(zip(("t5", "t6", "t7", "t8"), own)))} if own else {})},
                top=["A", "T" if top_level else "U"] if start == "t5" else ["U"], entities=[("group", "g"), ("group__node", ("g", "mine"))], just_db=just_db)


def _of_group(steps, field: str) -> list:
    """The value of the group's ``(g, d)`` Param *field* in each of *steps*."""
    return [utf8(getattr(s.flex_data, field).frame)["value"].item() for s in steps]


@pytest.mark.parametrize("demand, emitted, limits", [
    # A 3 t, so U 5: 4 that only coal can give, 1 of the 2 MWh of t7.  Limits 3 + 4 and 3 + 5.
    ([0.75] * 4 + [2.0, 2.0, 2.0, 0.0], [5.0, 4.0, 1.0], [7.0, 8.0]),
    # A 5 t, so U 3: 2 and 1.  Limits 5 + 2 and 5 + 3.
    ([1.25] * 4 + [1.0, 1.0, 2.0, 0.0], [3.0, 2.0, 1.0], [7.0, 8.0]),
    # A 3 t and U 4 of its 5, 3 in t5-t6: 1 t unused, half of it for the first roll.  Limits 3 + 3 + 0.5 and 3 + 4 + 1.
    ([0.75] * 4 + [1.5, 1.5, 1.0, 0.0], [4.0, 3.0, 1.0], [6.5, 8.0]),
    # Nothing emitted before U: 8 t for 8 MWh.
    ([0.0] * 4 + [3.0, 3.0, 2.0, 0.0], [8.0, 6.0, 2.0], [6.0, 8.0])],
    ids=["3t_before", "5t_before", "unused_allowance", "nothing_before"])
def test_the_rolls_may_emit_what_the_upper_solve_planned(tmp_path_factory, demand, emitted, limits):
    _a, *nested = _model(tmp_path_factory, demand).values()
    assert [_coal(s) for s in nested] == pytest.approx(emitted, abs=1e-6)
    assert _of_group(nested[1:], "p_co2_plan_quota_annual") == pytest.approx(limits, abs=1e-6)


@pytest.mark.parametrize("first, demand, before, emitted, limits", [
    # t5-t8 count 1.5.  A 3 MWh, 1.5 t, so 6.5 t are left: 6 t in t5-t6 and a third of a MWh in t7.
    (1.0, [0.75] * 4 + [2.0, 2.0, 2.0, 0.0], 1.5, [13 / 3, 4.0, 1 / 3], [7.5, 8.0]),
    # t5-t8 count 0.5.  A 4.5 t, so 3.5 t are left, 7 MWh of coal: 6 in t5-t6 and 1 in t7.
    (3.0, [0.75] * 4 + [3.0, 3.0, 2.0, 0.0], 4.5, [7.0, 6.0, 1.0], [7.5, 8.0]),
    # t5-t8 count 1.5 and A emits nothing: 8 t are 16/3 MWh, 4 in t5-t6 and 4/3 in t7.
    (1.0, [0.0] * 4 + [2.0, 2.0, 2.0, 0.0], 0.0, [16 / 3, 4.0, 4 / 3], [6.0, 8.0])],
    ids=["light_first", "heavy_first", "nothing_before"])
def test_unequal_weights_end_at_the_cap(tmp_path_factory, first, demand, before, emitted, limits):
    """``timeset_weights`` of *first* in t1-t4 and 4 - *first* in t5-t8 have mean 2: a step counts half its weight.  U weighs t5-t8 as
    A and L do, so its plan is in the tonnes of the rolls, and the period ends at the 8 t of the cap."""
    a, *nested = _model(tmp_path_factory, demand, first=first).values()
    weight = (4.0 - first) / 2
    for step in nested:
        assert set(utf8(step.flex_data.p_timestep_weight.frame)["value"]) == {weight}
    assert [_coal(s) for s in nested] == pytest.approx(emitted, abs=1e-6)
    assert _of_group(nested[1:], "p_co2_plan_quota_annual") == pytest.approx(limits, abs=1e-6)
    assert before + weight * sum(_coal(s) for s in nested[1:]) == pytest.approx(8.0, abs=1e-6)


@pytest.mark.parametrize("first, own, demand, upper, emitted, end", [
    # A 1.5 t, t5-t8 count 6 h: U 2.25, 2.25, .75, .75.  6.5 t left: 1 + 1 MWh at 2.25, 2 t / .75 = 8/3 MWh in t7.  The rolls: 2 MWh are 3 t,
    # then 3.5 t / 1.5 = 7/3 MWh.
    (1.0, (3.0, 3.0, 1.0, 1.0), [1.0, 1.0, 3.0, 0.0], 14 / 3, [2.0, 7 / 3], 8.0),
    # A 4.5 t, t5-t8 count 2 h: U .75, .75, .25, .25.  3.5 t left: 1.5 t and 2 / .25 = 8 MWh.  The rolls: 1 t, then 2.5 / .5 = 5 MWh.
    (3.0, (3.0, 3.0, 1.0, 1.0), [1.0, 1.0, 10.0, 0.0], 10.0, [2.0, 5.0], 8.0),
    # U .75, .75, 2.25, 2.25 plans 3 t in t5-t6, which are 2 MWh of the 4 for the first roll: squeezed.  Then 2 MWh of demand, 3 t.
    (1.0, (1.0, 1.0, 3.0, 3.0), [2.0, 2.0, 2.0, 0.0], 4 + 3.5 / 2.25, [2.0, 2.0], 7.5)], ids=["light_first", "heavy_first", "squeezed"])
def test_a_plan_with_weights_of_its_own_stays_below_the_cap(tmp_path_factory, first, own, demand, upper, emitted, end):
    """U has ``timeset_weights`` that contradict those of A and L.  It keeps their shape, and its hours add up to those of L: its limit is
    what A left of the 8 t, so the last roll may emit up to there, and no more."""
    _a, u, *rolls = _model(tmp_path_factory, [0.75] * 4 + demand, first=first, own=own).values()
    weight = (4.0 - first) / 2
    assert _coal(u) == pytest.approx(upper, abs=1e-6)
    assert [_coal(s) for s in rolls] == pytest.approx(emitted, abs=1e-6)
    assert _of_group(rolls[1:], "p_co2_plan_quota_annual") == pytest.approx([8.0], abs=1e-6)
    assert (2 - weight) * 3.0 + weight * sum(_coal(s) for s in rolls) == pytest.approx(end, abs=1e-6)


@pytest.mark.parametrize("own", [None, (3.0, 3.0, 1.0, 1.0)], ids=["no_weights", "own_weights"])
def test_three_levels_end_at_the_cap(tmp_path_factory, own):
    """T above U above L, all on t5-t8, each handing its plan down: the case *light_first* ends at the 8 t with and without weights in T."""
    _a, *upper, first, second = _model(tmp_path_factory, [0.75] * 4 + [1.0, 1.0, 3.0, 0.0], first=1.0, own=own, top_level=True).values()
    assert len(upper) == 2
    assert [_coal(first), _coal(second)] == pytest.approx([2.0, 7 / 3], abs=1e-6)


def test_a_plan_from_the_start_of_the_period(tmp_path_factory):
    """U and L hold t1-t8 in one solve and in four rolls.  Demand 9 MWh, of which 1 is clean: 2 t in t1-t2, 1 in t3-t4, 4 in t5-t6 and 1 in t7."""
    _u, *rolls = _model(tmp_path_factory, [1.0, 1.0, 0.5, 0.5, 2.0, 2.0, 2.0, 0.0], start="t1").values()
    assert [_coal(s) for s in rolls] == pytest.approx([2.0, 1.0, 4.0, 1.0], abs=1e-6)
    assert _of_group(rolls, "p_co2_plan_quota_annual") == pytest.approx([2.0, 3.0, 7.0, 8.0], abs=1e-6)


def test_the_plan_of_the_realized_forecast(tmp_path_factory):
    """The case of 3 t with a U that plans two equal forecasts: the plan is that of f1, and the limits are the same."""
    _a, _u, *rolls = _model(tmp_path_factory, [0.75] * 4 + [2.0, 2.0, 2.0, 0.0], forecasts=True).values()
    assert [_coal(s) for s in rolls] == pytest.approx([4.0, 1.0], abs=1e-6)
    assert _of_group(rolls, "p_co2_plan_quota_annual") == pytest.approx([7.0, 8.0], abs=1e-6)


def test_a_fee_ladder_goes_on_where_the_earlier_solve_left_it(tmp_path_factory):
    """Above the cap 20 CUR/t for 2190 t/a (2 t in the period), then 200.  A must emit 9 t, 1 above the cap.  U: 0.5 t at t5, which only
    coal can give, and 0.5 of the 2 MWh of t7; then the cheap tier is full, and coal at 10 + 200 costs more than the clean unit.  The
    rolls do the same.  U's plan is 10 t - 8 t = 2 t above the cap, 2190 t/a of the period."""
    ladder = _map({"1": _map({"price": 20.0, "quantity": 2190.0}, "parameter"),
                   "2": _map({"price": 200.0, "quantity": float("inf")}, "parameter")}, "tier")
    _a, *nested = _model(tmp_path_factory, [2.25] * 4 + [0.5, 0.0, 2.0, 0.0], fee=ladder).values()
    assert _of_group(nested[1:], "p_co2_plan_above_annual") == pytest.approx([2190.0] * 2, rel=1e-6)
    assert [_coal(s) for s in nested] == pytest.approx([1.0, 0.5, 0.5], abs=1e-6)
    assert _of_group(nested[1:], "p_co2_plan_quota_annual") == pytest.approx([9.5, 10.0], abs=1e-6)


def test_a_fee_is_not_asked_for_what_is_below_the_cap(tmp_path_factory):
    """The case of 3 t with a fee of 95 CUR/t, which makes coal dearer than the clean unit above the cap only.  The rolls stay below it:
    they pay 40 and 10 + 100 CUR for 1 h of 8760 / 8."""
    _a, _u, *rolls = _model(tmp_path_factory, [0.75] * 4 + [2.0, 2.0, 2.0, 0.0], fee=95.0).values()
    assert [_coal(s) for s in rolls] == pytest.approx([4.0, 1.0], abs=1e-6)
    assert [s.obj for s in rolls] == pytest.approx([40.0 * 1095, 110.0 * 1095], rel=1e-6)


def test_the_table_of_the_plan(tmp_path_factory):
    """The case of 3 t: the limits and the realized tonnes of a roll both count from the start of the period, U's plan from t5."""
    from flextool.engine import run_chain_from_db

    url = _model(tmp_path_factory, [0.75] * 4 + [2.0, 2.0, 2.0, 0.0], just_db=True)
    work = tmp_path_factory.mktemp("work")
    steps = run_chain_from_db(url, "s", work_folder=work, keep_solutions=True)
    table = read_lean_parquet(write_run_outputs(steps, work, "s", tmp_path_factory.mktemp("out")) / "group_co2_plan_dt_gp.parquet")
    table = table.droplevel(0, axis=1) if table.columns.nlevels > 2 else table
    got: dict = {}
    for (solve, _d, t, _g, name), value in table.stack(["group", "parameter"], future_stack=True).dropna().items():
        if str(solve) != "A":
            got.setdefault(str(name), {})[str(t)] = float(value)
    assert got == {"planned": pytest.approx({"t5": 2.0, "t6": 4.0, "t7": 5.0, "t8": 5.0}, abs=1e-6),
                   "realised": pytest.approx({"t5": 5.0, "t6": 7.0, "t7": 8.0, "t8": 8.0}, abs=1e-6),
                   "limit": pytest.approx({"t6": 7.0, "t8": 8.0}, abs=1e-6)}


def test_a_period_of_two_planning_solves_keeps_its_plan(tmp_path_factory):
    """U1 holds p1 and p2, U2 p2 and p3, above rolls of 4 h; 8 t and 9 MWh in each period, of which 3 in t1-t4.  So each period has
    rolls of 3 and 5 t, and p2 is dispatched below U2 only.  Before, L ran p2 below U1 too, and its second roll did not count the
    3 t of the first one: 3 + 6 = 9 t."""
    def solve(*periods: str, **more) -> dict:
        return {"period_timeset": _map(dict.fromkeys(periods, "ts"), "period"), "realized_periods": api.Array(list(periods)),
                "years_represented": _map(dict.fromkeys(periods, 1.0), "period"), **more}

    def plan(*periods: str) -> dict:
        return solve(*periods, realized_periods=api.Array([]), contains_solves=api.Array(["L"]),
                     plans_to_lower_solve_periods=api.Array(list(periods)))

    steps = _run(tmp_path_factory, first=2.0, top=["U1", "U2"], timesets={"all": ("t1", 8, None)},
                 entities=[("group", "g"), ("group__node", ("g", "mine"))],
                 solves={"U1": plan("p1", "p2"), "U2": plan("p2", "p3"),
                         "L": solve("p1", "p2", "p3", **{**ROLLS, "rolling_solve_jump": 4.0, "rolling_solve_horizon": 4.0})},
                 values=[("node", "e", "inflow", _map({f"t{i}": -mw for i, mw in enumerate([0.75] * 4 + [2.0, 2.0, 2.0, 0.0], 1)}, "time")),
                         ("unit", "clean", "availability", _map({f"t{i}": float(i > 6) for i in range(1, 9)}, "time")),
                         ("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", CAP),
                         ("group", "g", "co2_max_nested_method", "cap_from_upper_level")])
    assert [_coal(step) for name, step in steps.items() if name.startswith("L")] == pytest.approx([3.0, 5.0] * 3, abs=1e-6)


@pytest.mark.parametrize("upper, lower, lacks", [
    ("gaps", "ts", "'U' does not hold t3 of p1 and 3 more"), ("ts", "gaps", "'L' does not hold t3 of p1 and 3 more"),
    ("gaps", "gaps", None), ("gaps_2h", "gaps", None)], ids=["upper", "lower", "both", "both_upper_2h"])
def test_solves_with_gaps_in_their_time(tmp_path_factory, upper, lower, lacks):
    """The timeset *gaps* has t1-t2 and t7-t8 only.  A plan for 4 of the 8 h is 4 t of the 8 t, so the run stops (it went on with half of
    the cap, and unmet demand).  With the same gaps in both solves the period is 4 h, and the cap 4 t: 3 t in t1-t2, where only coal can
    run, and 1 of the 2 MWh in t7-t8.  (A solve with gaps cannot roll.)"""
    steps = [f"t{i}" for i in range(1, 9)]

    def run():
        solves = {"U": {"period_timeset": _map({"p1": upper}, "period"), "contains_solves": api.Array(["L"]), "realized_periods": api.Array([]),
                        "plans_to_lower_solve_periods": api.Array(["p1"]), **({"new_stepduration": 2.0} if upper == "gaps_2h" else {})},
                  "L": {"period_timeset": _map({"p1": lower}, "period"), **({} if lower == "gaps" else ROLLS)}}
        return _run(tmp_path_factory, first=2.0, solves=solves, top=["U"], timesets={"all": ("t1", 8, None)},
                    entities=[("group", "g"), ("group__node", ("g", "mine")), ("timeset", "gaps"), ("timeset", "gaps_2h")],
                    values=[*(("timeset", name, key, value) for name in ("gaps", "gaps_2h") for key, value in (
                                ("timeline", "tl"), ("timeset_duration", _map({"t1": 2.0, "t7": 2.0}, "time")))),
                            ("node", "e", "inflow", _map({t: -1.5 if t < "t3" else -1.0 for t in steps}, "time")),
                            ("unit", "clean", "availability", _map({t: float(t > "t6") for t in steps}, "time")),
                            ("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", CAP),
                            ("group", "g", "co2_max_nested_method", "cap_from_upper_level")])
    if lacks:
        with pytest.raises(FlexToolConfigError, match=f"do not cover the same hours.*{lacks}"):
            run()
        return
    nested = list(run().values())
    assert [_coal(s) for s in nested] == pytest.approx([4.0, 4.0], abs=1e-6)
    assert _of_group(nested[1:], "p_co2_plan_quota_annual") == pytest.approx([4.0], abs=1e-6)


@pytest.mark.parametrize("gaps_in, stops", [("p1", False), ("p2", True)], ids=["no_cap", "capped"])
def test_gaps_matter_only_in_a_period_with_a_cap(tmp_path_factory, gaps_in, stops):
    """U lacks t4-t5 of one of its two periods.  The cap is for p2 only: 8 t.  Demand 9 MWh a period, of which 2 in t7-t8, where clean power
    can run.  With the gaps in p1 the plan for p2 holds: all of it, 7 + 1 t in 4 rolls.  p1 has no limit, 9 t."""
    def run():
        periods = {"years_represented": _map({"p1": 1.0, "p2": 1.0}, "period")}
        both = api.Array(["p1", "p2"])
        return _run(tmp_path_factory, first=2.0, top=["U"], timesets={"all": ("t1", 8, None)}, solves={
            "U": {**periods, "period_timeset": _map({p: "gaps" if p == gaps_in else "all" for p in ("p1", "p2")}, "period"),
                  "contains_solves": api.Array(["L"]), "realized_periods": api.Array([]), "plans_to_lower_solve_periods": both},
            "L": {**periods, **ROLLS, "period_timeset": _map({"p1": "all", "p2": "all"}, "period"), "realized_periods": both}},
            entities=[("group", "g"), ("group__node", ("g", "mine")), ("timeset", "gaps")],
            values=[("timeset", "gaps", "timeline", "tl"), ("timeset", "gaps", "timeset_duration", _map({"t1": 3.0, "t6": 3.0}, "time")),
                    ("node", "e", "inflow", _map({f"t{i}": -1.5 if i < 3 else -1.0 for i in range(1, 9)}, "time")),
                    ("unit", "clean", "availability", _map({f"t{i}": float(i > 6) for i in range(1, 9)}, "time")),
                    ("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", _map({"p1": float("inf"), "p2": CAP}, "period")),
                    ("group", "g", "co2_max_nested_method", "cap_from_upper_level")])
    if stops:
        with pytest.raises(FlexToolConfigError, match="CO2 plan for p2 to solve.*'U' does not hold t4 of p2 and 1 more"):
            run()
        return
    _u, *rolls = run().values()
    assert [_coal(s) for s in rolls] == pytest.approx([3.0, 2.0, 2.0, 2.0, 3.0, 2.0, 2.0, 1.0], abs=1e-6)
