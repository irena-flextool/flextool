"""A period that several solves realize parts of has one set of ``timeset_weights`` (``_step_weights.StepWeights.share``): a step
has the weight it has in the first of these solves that holds it, whichever solve realizes it.

The toy of ``test_rolling_timeset_weights``: 10 MW of demand, coal at 10 CUR/MWh, a clean unit at 100.  Solve A holds t1-t8 with weight
1, then 3 (mean 1: 0.5 and 1.5); solve B holds and keeps t5-t8.  One MWh of weight 1 is 8760 / 8 = 1095 MWh a year.  The period is
2 + 6 = 8 h in both.  A plans 80 weighted MWh, 876,000 CUR; B 40 * 1.5 = 60, 657,000 (of the year: 3/4).
"""
from __future__ import annotations

import polars as pl
import pytest
import spinedb_api as api

from flextool.engine.input._solve_state import ActiveTimeEntry, FlexToolConfigError
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.solve._run_model._step_weights import StepWeights
from tests.engine._unit_db import unitsize, utf8
from tests.engine.test_rolling_timeset_weights import (
    CO2_GROUP, HALF, _coal, _map, _run, check_the_results_of_the_year)

MWH = 8760 / 8
#: Clean power only in t5-t8.
CLEAN_LATE = ("unit", "clean", "availability", _map({f"t{i}": 0.0 if i < 5 else 1.0 for i in range(1, 9)}, "time"))


def _solve(timeset: str, **own) -> dict:
    return {"period_timeset": _map({"p1": timeset}, "period"), **own}


def _chain(tmp_path_factory, *, first: float = 1.0, a: "dict | None" = None, b: "dict | None" = None, more: "dict | None" = None,
           timesets: "dict | None" = None, **kwargs):
    """A on timeset ts (t1-t8, *first* then 4 - *first*) and B on late (t5-t8), with the parameters *a* and *b*; *more* solves."""
    solves = {"A": _solve("ts", **(a or {})), "B": _solve("late", **(b or {})), **(more or {})}
    return _run(tmp_path_factory, first=first, solves=solves, timesets={"late": ("t5", 4, None), **(timesets or {})}, **kwargs)


def _values(step, field: str) -> dict:
    return {t: v for t, v in utf8(getattr(step.flex_data, field).frame).select("t", "value").iter_rows()}


def _reached(step) -> float:
    return dict(utf8(step.flex_data.p_co2_f_d_k.frame).select("d", "value").iter_rows())["p1"]


@pytest.mark.solver
@pytest.mark.parametrize("first, late", [(1.0, 1.5), (3.0, 0.5)], ids=["light_first", "heavy_first"])
@pytest.mark.parametrize("scaled", [None, "scale_to_annual_flow", "scale_in_proportion"])
def test_the_later_solve_has_the_weights_of_the_first(tmp_path_factory, first, late, scaled):
    """B weighs t5-t8 as A does.  87,600 MWh a year scaled to a flat profile are the same 10 MW in both.  A loose *period_total*
    limit is there because it refuses a solve that counts more than its period."""
    values = [("node", "e", "inflow_method", scaled), ("node", "e", "annual_flow", 87_600.0)] if scaled else []
    a, b = _chain(tmp_path_factory, first=first, entities=[("constraint", "c")], values=[
        *values, ("constraint", "c", "sense", "less_than"), ("constraint", "c", "constant", 1e6),
        ("constraint", "c", "constraint_period_method", "period_total"),
        ("unit__outputNode", ("coal", "e"), "constraint_flow_coeff", _map({"c": 1.0}, "constraint"))]).values()
    assert list(_values(b, "p_timestep_weight").values()) == pytest.approx([late] * 4)
    assert [_coal(a), _coal(b)] == pytest.approx([80.0, 40.0], rel=1e-6)
    assert [a.obj, b.obj] == pytest.approx([876_000.0, 40 * late * 10 * MWH], rel=1e-6)
    assert [_reached(a), _reached(b)] == [1.0, pytest.approx(1.0)]


def _limit(kind: str, amount: float) -> dict:
    """Coal limited to *amount* MWh a year, by each kind of limit; on a ladder more of it costs 200."""
    if kind.startswith("co2"):
        return {"entities": [("group", "g"), ("group__node", ("g", "mine"))],
                "values": [("group", "g", "co2_method", kind[4:]), ("group", "g", f"co2_max_{kind[4:]}", amount)]}
    if kind.startswith("price"):
        ladder = _map({"1": _map({"price": 10.0, "quantity": amount}, "parameter"),
                       "2": _map({"price": 200.0, "quantity": float("inf")}, "parameter")}, "tier")
        return {"values": [("commodity", "fuel", "price_method", kind), ("commodity", "fuel", kind, ladder)]}
    return {"entities": [("constraint", "c")], "values": [
        ("constraint", "c", "sense", "less_than"), ("constraint", "c", "constant", amount),
        ("constraint", "c", "constraint_period_method", "period_total"),
        ("unit__outputNode", ("coal", "e"), "constraint_flow_coeff", _map({"c": 1.0}, "constraint"))]}


@pytest.mark.solver
@pytest.mark.parametrize("kind", ["co2_annual", "co2_cumulative", "price_ladder_annual", "price_ladder_cumulative", "period_total"])
@pytest.mark.parametrize("first, early, late", [(1.0, 20.0, 60.0), (3.0, 60.0, 20.0)], ids=["light_first", "heavy_first"])
def test_a_limit_holds_over_what_the_solves_realize(tmp_path_factory, kind, first, early, late):
    """Only coal runs in t1-t4, which count *early* weighted MWh of the 80, and the limit allows just these.  A burns them there and
    nothing later; B has nothing left, and the run does not stop.  A: early * 10 + late * 100; B: late * 100."""
    limit = _limit(kind, early * MWH)
    limit["values"].append(CLEAN_LATE)
    a, b = _chain(tmp_path_factory, first=first, **limit).values()
    assert [_coal(a), _coal(b)] == pytest.approx([40.0, 0.0], abs=1e-6)
    assert [a.obj, b.obj] == pytest.approx([(early * 10 + late * 100) * MWH, late * 100 * MWH], rel=1e-6)


@pytest.mark.solver
@pytest.mark.parametrize("weights", [{"first": 1.0}, {"first": 2.0}], ids=["unequal", "equal"])
def test_a_shared_period_is_worth_one_period_to_an_investment(tmp_path_factory, weights):
    """10 MW of a free unit would save the coal of the year, 80 * 1095 * 10 = 876,000, but cost 10,000 kW * 100 = 1,000,000 a year.  So
    A builds nothing, as a single solve over p1.  (With a period of 2 + 4 = 6 h A saw 8/6 of the coal, 1,168,000, and built.)"""
    invest = {"invest_periods": api.Array(["p1"]), "realized_invest_periods": api.Array(["p1"])}
    unit = dict(entities=[("unit", "new"), ("unit__outputNode", ("new", "e"))], values=[
        ("unit", "new", key, value) for key, value in {
            "invest_method": "invest_no_limit", "efficiency": 1.0, "fixed_cost": 100.0, "lifetime_technical": 20.0,
            "virtual_unitsize": 1.0, "discount_rate": 0.05}.items()])
    a, b = _chain(tmp_path_factory, **weights, a=invest, **unit).values()
    single, = _run(tmp_path_factory, **weights, solve=invest, **unit).values()
    for step in (a, single):
        assert step.obj == pytest.approx(876_000.0, rel=1e-6) and _coal(step) == pytest.approx(80.0, rel=1e-6)
        assert float(step.solution.value("v_invest_p")["value"].sum()) == pytest.approx(0.0, abs=1e-9)
    assert b.obj == pytest.approx(657_000.0 if weights["first"] == 1.0 else 438_000.0, rel=1e-6)


@pytest.mark.solver
def test_three_solves_share_a_period(tmp_path_factory):
    """C takes t7-t8 from B: 2 h (t1-t4) + 3 h + 3 h.  Its 20 MWh of coal weigh 1.5: 328,500."""
    steps = _chain(tmp_path_factory, more={"C": _solve("last")}, timesets={"last": ("t7", 2, None)}).values()
    assert [s.obj for s in steps] == pytest.approx([876_000.0, 657_000.0, 328_500.0], rel=1e-6)
    assert [_reached(s) for s in steps] == pytest.approx([1.0, 1.0, 1.0])


@pytest.mark.solver
@pytest.mark.parametrize("a, b, weights", [
    ({}, {"new_stepduration": 2.0}, {"t5": 1.0, "t7": 2.0}),
    ({"new_stepduration": 2.0}, {}, {"t5": 1.0, "t6": 1.0, "t7": 2.0, "t8": 2.0}),
    ({"new_stepduration": 4.0}, {"new_stepduration": 2.0}, {"t5": 1.0, "t7": 2.0})], ids=["1h_2h", "2h_1h", "4h_2h"])
def test_solves_with_steps_of_different_length(tmp_path_factory, a, b, weights):
    """A weighs t1-t4 1, t5-t6 2 and t7-t8 4 (mean 2: 0.5, 1, 2).  B has the weights of the hours that its steps cover, also inside a
    step of A: 20 * 1 + 20 * 2 = 60 weighted MWh."""
    given = {f"t{i}": 1.0 if i < 5 else 2.0 if i < 7 else 4.0 for i in range(1, 9)}
    solves = {"A": _solve("steep", **a), "B": _solve("late", **b)}
    first, second = _run(tmp_path_factory, first=1.0, solves=solves,
                         timesets={"steep": ("t1", 8, given), "late": ("t5", 4, None)}).values()
    assert _values(second, "p_timestep_weight") == pytest.approx(weights)
    assert [first.obj, second.obj] == pytest.approx([876_000.0, 657_000.0], rel=1e-6)


#: t1-t4 weigh 1, t5-t6 3: mean 10 / 6, so 0.6 and 1.8.
SHORT = {f"t{i}": 1.0 if i < 5 else 3.0 for i in range(1, 7)}


@pytest.mark.solver
@pytest.mark.parametrize("b, own, weights", [
    ({}, None, [1.8, 1.8, 1.0, 1.0]),
    ({}, {"t5": 1.0, "t6": 1.0, "t7": 1.0, "t8": 3.0}, [1.8, 1.8, 0.5, 1.5]),
    ({"new_stepduration": 4.0}, None, [1.4])], ids=["no_weights", "own_weights", "one_step_over_both"])
def test_steps_that_the_first_solve_does_not_have(tmp_path_factory, b, own, weights):
    """A holds t1-t6, 6 h.  B adds t7-t8, which stand for their own 2 h, divided by B's own weights: 8 h in all.  A realizes t1-t4,
    24 weighted MWh, 262,800; B 56, 613,200; together the 876,000 of the year.  A's LP holds 6 of the 8 h: 657,000."""
    first, second = _run(tmp_path_factory, first=1.0, solves={"A": _solve("short"), "B": _solve("late", **b)},
                         timesets={"short": ("t1", 6, SHORT), "late": ("t5", 4, own)}).values()
    assert list(_values(first, "p_timestep_weight").values()) == pytest.approx([0.6] * 4 + [1.8] * 2)
    assert list(_values(second, "p_timestep_weight").values()) == pytest.approx(weights)
    assert [first.obj, second.obj] == pytest.approx([657_000.0, 613_200.0], rel=1e-6)
    assert _reached(first) == pytest.approx(6 / 8) and _reached(second) == pytest.approx(1.0)


@pytest.mark.solver
@pytest.mark.parametrize("own, late", [(None, [1.0] * 4), ({"t5": 1.0, "t6": 1.0, "t7": 3.0, "t8": 3.0}, [0.5, 0.5, 1.5, 1.5])],
                         ids=["no_weights", "own_weights"])
def test_steps_that_weigh_nothing_in_the_first_solve(tmp_path_factory, own, late):
    """A has weights for t1-t4 only, so these four stand for its 8 h (weight 2, 0 for t5-t8).  B keeps its own 4 h for t5-t8: the
    period is 12 h.  A: 40 * 2 * 10 * 8760 / 12 = 584,000; B: 40 * 10 * 730 = 292,000; together the 876,000 of the year."""
    a, b = _run(tmp_path_factory, first=1.0, solves={"A": _solve("early"), "B": _solve("late")}, timesets={
        "early": ("t1", 8, dict.fromkeys(["t1", "t2", "t3", "t4"], 1.0)), "late": ("t5", 4, own)}).values()
    assert list(_values(b, "p_timestep_weight").values()) == pytest.approx(late)
    assert [a.obj, b.obj] == pytest.approx([584_000.0, 292_000.0], rel=1e-6)
    assert _reached(a) == pytest.approx(8 / 12) and _reached(b) == pytest.approx(1.0)


LOOK_AHEAD = {"solve_mode": "rolling_window", "rolling_solve_jump": 2.0, "rolling_solve_horizon": 4.0}


@pytest.mark.solver
def test_rolls_with_look_ahead_share_a_period(tmp_path_factory):
    """A in rolls of 2 h that look 2 h ahead, B too.  Weighted hours of A's rolls 2, 4, 6, 3 and of B's 6, 3, each 10 MW * 10 CUR *
    1095.  Reached by A: 2, 1 + 4, 2 + 6 and (nothing of t5-t6 is realized) 2 + 3 of 8; by B 2 + 6 and 2 + 3 + 3."""
    steps = list(_chain(tmp_path_factory, a=LOOK_AHEAD, b=LOOK_AHEAD).values())
    assert [s.obj for s in steps] == pytest.approx([h * 100 * MWH for h in (2, 4, 6, 3, 6, 3)], rel=1e-6)
    assert [_reached(s) for s in steps] == pytest.approx([2 / 8, 5 / 8, 1.0, 5 / 8, 1.0, 1.0])


@pytest.mark.solver
def test_rolls_with_look_ahead_hold_a_limit_over_a_shared_period(tmp_path_factory):
    """Half the coal of the year, 40 weighted MWh, as an annual cap: A's rolls realize some of t1-t4, and B burns the rest."""
    steps = list(_chain(tmp_path_factory, a=LOOK_AHEAD, **_limit("co2_annual", HALF)).values())
    total = 0.0
    for step in steps:
        if step.flex_data.realized_dispatch is None:     # the last two rolls of A: B realizes t5-t8
            continue
        flow = utf8(step.solution.value("v_flow")).filter((pl.col("p") == "coal") & (pl.col("sink") == "e"))
        realized = utf8(step.flex_data.realized_dispatch).select(d="period", t="step")
        weight = utf8(step.flex_data.p_timestep_weight.frame).rename({"value": "w"})
        rows = flow.join(weight, on=["d", "t"]).join(realized, on=["d", "t"], how="semi")
        total += float((rows["value"] * rows["w"]).sum())
    assert total * unitsize(steps[-1], "coal") == pytest.approx(40.0, rel=1e-6)


@pytest.mark.solver
def test_a_forecast_of_a_shared_period_counts_once(tmp_path_factory):
    """B plans two equal forecasts of t5-t8 and then realizes them.  The forecast periods stand for B's own hours, as with equal
    weights: 40 MWh * 10 CUR * 8760 / 4 = 876,000 (6 of 6 weighted hours).  The realization is that of B without forecasts."""
    branches = _map({"p1": _map({name: _map({"t5": _map({realized: 0.5}, "realized")}, "time")
                                 for name, realized in (("f1", "yes"), ("f2", "no"))}, "branch")}, "period")
    stochastic = {"stochastic_branches": branches, "dispatch_realization_method": "within_solve"}
    equal, unequal = ([s.obj for s in _chain(tmp_path_factory, first=first, b=stochastic, **_limit("period_total", 1e6)).values()] for first in (2.0, 1.0))
    assert equal == pytest.approx([876_000.0, 876_000.0, 438_000.0], rel=1e-6)
    assert unequal == pytest.approx([876_000.0, 876_000.0, 657_000.0], rel=1e-6)


def _forecasts(*starts: str) -> dict:
    """Two equal forecasts from each of *starts*, none of them realized."""
    fan = _map({f: _map({t: _map({"no": 0.5}, "realized") for t in starts}, "time") for f in ("f1", "f2")}, "branch")
    return {"stochastic_branches": _map({"p1": fan}, "period"), "dispatch_realization_method": "within_solve"}


def _rolls(hours: float) -> dict:
    return {"solve_mode": "rolling_window", "rolling_solve_jump": hours, "rolling_solve_horizon": hours}


def _weights_by_solve(steps: dict) -> dict:
    return {name: sorted(set(_values(step, "p_timestep_weight").values())) for name, step in steps.items()}


@pytest.mark.solver
@pytest.mark.parametrize("first, light, heavy", [(1.0, 0.5, 1.5), (2.0, 1.0, 1.0)], ids=["unequal", "equal"])
def test_a_declared_realization_solve_that_rolls_with_its_stochastic_solve(tmp_path_factory, first, light, heavy):
    """S plans forecasts in rolls of 4 h, R realizes each roll after it.  No other solve shares the period: both have the weights of
    their timeset, 40 MWh * 10 CUR * 1095 * the weight of the half in each of the four LPs."""
    steps = _run(tmp_path_factory, first=first, timesets={"late": ("t5", 4, None)}, solves={
        "S": _solve("ts", **_rolls(4.0), **_forecasts("t1", "t5")), "R": _solve("ts", **_rolls(4.0))})
    assert _weights_by_solve(steps) == {"S_roll_0": [light], "R_roll_0": [light], "S_roll_1": [heavy], "R_roll_1": [heavy]}
    assert [s.obj for s in steps.values()] == pytest.approx([400 * MWH * w for w in (light, light, heavy, heavy)], rel=1e-6)


@pytest.mark.solver
@pytest.mark.parametrize("first, late", [(1.0, 1.5), (2.0, 1.0)], ids=["unequal", "equal"])
@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolls"])
def test_a_declared_realization_solve_in_a_shared_period(tmp_path_factory, first, late, rolling):
    """A holds t1-t8 (0.5 and 1.5); S plans t5-t8 and R realizes them, in one solve or in rolls of 2 h.  Both have A's weights.  R
    realizes 40 MWh * 10 CUR * 1095 * the weight.  A forecast stands for S's own hours (all of t5-t8: 876,000, in halves for
    the rolls), with any weights."""
    mode = _rolls(2.0) if rolling else {}
    solves = {"A": _solve("ts"), "S": _solve("late", **mode, **_forecasts(*(("t5", "t7") if rolling else ("t5",)))),
              "R": _solve("late", **mode)}
    steps = _run(tmp_path_factory, first=first, solves=solves, timesets={"late": ("t5", 4, None)})
    weights = _weights_by_solve(steps)
    assert weights.pop("A") == sorted({first / 2, late})
    assert set(map(tuple, weights.values())) == {(late,)} and len(weights) == (4 if rolling else 2)
    part = 2 if rolling else 1
    expected = [876_000.0 / part, 400 * MWH * late / part] * part
    assert [s.obj for name, s in steps.items() if name != "A"] == pytest.approx(expected, rel=1e-6)


@pytest.mark.solver
@pytest.mark.parametrize("first", [1.0, 3.0], ids=["light_first", "heavy_first"])
def test_the_results_of_a_shared_period(tmp_path_factory, first):
    """The realized parts make the year of a single solve: 876,000 CUR (0.876 M in summary_solve.csv, where the objectives of A and B
    are 0.876 and 0.657 or 0.219), 87,600 MWh and t of CO2; coal sets the price of 10 in every step."""
    url = _chain(tmp_path_factory, first=first, just_db=True, **CO2_GROUP)
    check_the_results_of_the_year(tmp_path_factory, url, {"A": 0.876, "B": 0.657 if first == 1.0 else 0.219}, ["A"] * 4 + ["B"] * 4)


@pytest.mark.solver
@pytest.mark.parametrize("investor", ["A", "B"])
def test_the_calibrator_sizes_an_adder_for_the_year(tmp_path_factory, investor):
    """The annual energy of 1 MW in every step (``invest_weight_W``) is 8760 MWh: the realized steps of A and B, w * h / share, are 2 h
    and 6 h of 8.  The calibrator takes it from the investment solve's own steps, whose weights are relative to each other."""
    from flextool.calibrate._sizing import invest_weight_W

    invest = {"invest_periods": api.Array(["p1"]), "realized_invest_periods": api.Array(["p1"])}
    url = _chain(tmp_path_factory, just_db=True, **{investor.lower(): invest})
    assert invest_weight_W(url, "s") == pytest.approx(8760.0, rel=1e-9)
    a, b = _chain(tmp_path_factory).values()
    weights = {**_values(a, "p_timestep_weight"), **_values(b, "p_timestep_weight")}
    assert sum(weights.values()) * MWH == pytest.approx(8760.0, rel=1e-9)


#: t1-t6 weigh 1 and t7-t8 5: mean 2, so 0.5 and 2.5.  The period is 6 * 0.5 + 2 * 2.5 = 8 h.
STEEP = {f"t{i}": 1.0 if i < 7 else 5.0 for i in range(1, 9)}


def _storage_plan(tmp_path_factory, **upper) -> list:
    """A (t1-t8), U (t5-t8, with the parameters *upper*) and the two rolls of 2 h of L, which U contains.  1 MW of demand in t5 and in
    t7, which the clean unit serves at 30 and at 20 CUR/MWh and nothing else; a storage holds 1 MWh and cannot be charged."""
    at = {"t5": 30.0, "t7": 20.0}
    steps = [f"t{i}" for i in range(1, 9)]
    solves = {"A": _solve("steep"), "L": _solve("late", **_rolls(2.0)),
              "U": {**_solve("late", contains_solves=api.Array(["L"]), realized_periods=api.Array([])), **upper}}
    storage = {"storage_method": "round_trip_combined_limit", "unit_size_energy": 1.0, "unit_size_flow": 1.0, "efficiency": 1.0,
               "number_of_existing_storages": 1.0, "storage_binding_method": "bind_forward_only",
               "storage_start_end_method": "fix_start", "storage_state_start": 1.0, "storage_nested_method": "fix_quantity"}
    return list(_run(
        tmp_path_factory, first=1.0, solves=solves, top=["A", "U"], timesets={
            "steep": ("t1", 8, STEEP), "late": ("t5", 4, None), "as_below": ("t5", 4, {t: STEEP[t] for t in steps[4:]})},
        entities=[("storage", "S"), ("storage__node", ("S", "e"))], values=[
            ("node", "e", "inflow", _map({t: -1.0 if t in at else 0.0 for t in steps}, "time")),
            ("unit", "coal", "availability", 0.0),
            ("unit", "clean", "availability", _map({t: 0.02 if t in at else 0.0 for t in steps}, "time")),
            ("unit__outputNode", ("clean", "e"), "other_operational_cost", _map({t: at.get(t, 0.0) for t in steps}, "time")),
            *(("storage", "S", key, value) for key, value in storage.items())]).values())


@pytest.mark.solver
@pytest.mark.parametrize("timeset, hands, costs", [
    ("late", True, [43_800.0, 0.0, 54_750.0]), ("late", False, [43_800.0, 0.0, 54_750.0]), ("as_below", True, [21_900.0, 16_425.0, 0.0])],
    ids=["plan", "no_plan", "weights_of_the_rolls"])
def test_a_storage_plan_for_a_part_of_a_period(tmp_path_factory, timeset, hands, costs):
    """There is no limit here.  U weighs t5 and t7 alike, so the MWh of the storage saves most in t5, at 30 CUR, and U pays 20 in t7:
    20 * 8760 / 4 = 43,800 CUR, whether it hands its plan down or not.  The rolls do the same: 0, then 20 * 2.5 * 1095 = 54,750.

    With the weights of the rolls it saves 30 * 0.5 = 15 in t5 or 20 * 2.5 = 50 in t7.  U keeps it for t7 and pays 15 in its period of 6 h:
    15 * 8760 / 6 = 21,900.  The rolls end t6 with the 1 MWh of the plan: 15 * 1095 = 16,425, then 0."""
    _a, *nested = _storage_plan(tmp_path_factory, period_timeset=_map({"p1": timeset}, "period"),
                                **({"plans_to_lower_solve_periods": api.Array(["p1"])} if hands else {}))
    assert list(_values(nested[0], "p_timestep_weight").values()) == ([1.5] * 4 if timeset == "late" else [0.5, 0.5, 2.5, 2.5])
    assert [s.obj for s in nested] == pytest.approx(costs, abs=1e-3)


# ---------------------------------------------------------------------------
# StepWeights on its own


def _weights(timesets: dict, rp: tuple = ()) -> StepWeights:
    """``{solve: (steps, weights or None)}``, each on a timeset of its name; *rp*: with representative periods."""
    class Timeline:
        timeset_weights = {s: w for s, (_steps, w) in timesets.items() if w}
        new_step_durations: dict = {}
        timeset_durations = {s: [(t, 1) for t in steps] for s, (steps, _w) in timesets.items()}
        timelines = {"tl": [(f"t{i}", "1.0") for i in range(1, 9)]}
        timesets__timeline = dict.fromkeys(timesets, "tl")
        rp_weights = {s: {"t1": {"t1": 1.0}} for s in rp}

    class Solves:
        timesets_used_by_solves = {s: [("p", s)] for s in timesets}
    return StepWeights(Solves, Timeline, None)


def _step(t: str) -> ActiveTimeEntry:
    return ActiveTimeEntry(timestep=t, index=int(t[1:]) - 1, duration="1.0")


def _span(_period, step, _duration):
    return "tl", int(step[1:]) - 1, int(step[1:])


T = [f"t{i}" for i in range(1, 9)]


@pytest.mark.parametrize("span", [_span, lambda *_at: None], ids=["by_time", "by_name"])
def test_each_solve_adds_the_hours_that_no_earlier_one_holds(span):
    """A t1-t4 (1, 1, 1, 5: mean 2), B t3-t6 (weights 1, 1, 1, 3), C t5-t8 (none).  B adds t5-t6 as 0.5 and 1.5 (2 h), C t7-t8 as 1
    and 1.  The period is 4 + 2 + 2 = 8 h.  The inflow scaling reads weights of mean 1 over each solve's own steps."""
    weights = _weights({"A": (T[:4], {"t1": 1.0, "t2": 1.0, "t3": 1.0, "t4": 5.0}),
                        "B": (T[2:6], {"t3": 1.0, "t4": 1.0, "t5": 1.0, "t6": 3.0}), "C": (T[4:], None)})
    weights.share({"p": ["A", "B", "C"]}, span)
    hours = {s: [weights.hours(s, "p", _step(t)) for t in steps] for s, steps in (("A", T[:4]), ("B", T[2:6]), ("C", T[4:]))}
    assert hours == {"A": [0.5, 0.5, 0.5, 2.5], "B": [0.5, 2.5, 0.5, 1.5], "C": [0.5, 1.5, 1.0, 1.0]}
    assert [float(w) for w in weights.complete_frame("B")["weight"]] == pytest.approx([0.4, 2.0, 0.4, 1.2])
    assert weights.period_hours("A") == {} and weights.period_hours("B") == {"p": 5.0}


def test_solves_that_share_no_step_and_equal_weights_keep_their_own():
    """A t1-t4 and B t5-t8 (1, 1, 1, 5) hold no step in common; in the second case every weight is the same."""
    late = dict(zip(T[4:], (1.0, 1.0, 1.0, 5.0)))
    weights = _weights({"A": (T[:4], None), "B": (T[4:], late)})
    weights.share({"p": ["A", "B"]}, _span)
    assert [weights.hours("B", "p", _step(t)) for t in T[4:]] == [0.5, 0.5, 0.5, 2.5] and weights.period_hours("B") == {}
    weights = _weights({"A": (T, dict.fromkeys(T, 3.0)), "B": (T[4:], dict.fromkeys(T[4:], 7.0))})
    weights.share({"p": ["A", "B"]}, _span)
    assert weights.period_hours("B") == {}
    assert weights.roll_frames("B", {"p": [_step("t5")]}, [])[1].height == 0


@pytest.mark.parametrize("rp", ["A", "B"])
def test_representative_periods_and_unequal_weights_have_no_common_weight(rp):
    other = "B" if rp == "A" else "A"
    steps = {"A": T, "B": T[4:]}
    of = {s: (steps[s], dict(zip(steps[s], (1.0, 1.0, 1.0, 5.0) * 2)) if s == other else None) for s in ("A", "B")}
    with pytest.raises(FlexToolConfigError, match=f"period 'p'.*timeset '{rp}' of solve '{rp}' has representative_period_weights"):
        _weights(of, rp=(rp,)).share({"p": ["A", "B"]}, _span)


def test_only_solves_that_hold_the_same_steps_need_a_common_weight():
    """A (representative periods) and B (no weights) share t5-t6.  C has unequal weights, on t7-t8 only: nothing stops.  D, unequal
    too, takes t5 from A: the message names A and D, not B or C."""
    late, more = {"t7": 1.0, "t8": 3.0}, {"t5": 1.0, "t6": 3.0}
    of = {"A": (T[:6], None), "B": (T[4:6], None), "C": (T[6:], late)}
    weights = _weights(of, rp=("A",))
    weights.share({"p": ["A", "B", "C"]}, _span)
    assert [weights.hours("B", "p", _step(t)) for t in T[4:6]] == [1.0, 1.0]
    assert [weights.hours("C", "p", _step(t)) for t in T[6:]] == [0.5, 1.5]
    with pytest.raises(FlexToolConfigError, match="^Solves 'A', 'D' realize"):
        _weights({**of, "D": (T[4:6], more)}, rp=("A",)).share({"p": ["A", "B", "C", "D"]}, _span)


def _all_hours(weights: StepWeights, solve: str, steps: list) -> list:
    return [weights.hours(solve, "p", _step(t)) for t in steps]


@pytest.mark.parametrize("raw, own, hours", [
    ((1.0, 3.0), None, [1.5] * 4), ((1.0, 3.0), (7.0,) * 4, [1.5] * 4), ((1.0, 3.0), (1.0, 1.0, 1.0, 5.0), [0.75, 0.75, 0.75, 3.75]),
    ((1.0, 1.0), (1.0, 1.0, 1.0, 5.0), [0.5, 0.5, 0.5, 2.5]), ((1.0, 1.0), None, [1.0] * 4)],
    ids=["no_weights", "equal_weights", "own_weights", "own_above_equal", "all_equal"])
def test_the_weights_of_a_solve_that_only_plans(raw, own, hours):
    """U, t5-t8, plans p, which A (t1-t8: 0.5, 1.5) and B (t5-t8) share.  Its own weights keep their shape and add up to the 6 h of A's weights.
    A and B do not change.  Where all weights are equal nothing is written for U."""
    of = {"A": (T, {t: raw[i > 3] for i, t in enumerate(T)}), "B": (T[4:], None), "U": (T[4:], dict(zip(T[4:], own)) if own else None)}
    alone, weights = _weights(of), _weights(of)
    alone.share({"p": ["A", "B"]}, _span)
    weights.share({"p": ["A", "B"]}, _span, {"p": {"U": {"B": [_step(t) for t in T[4:]]}}})
    assert _all_hours(weights, "U", T[4:]) == pytest.approx(hours)
    assert weights.period_hours("U") == ({"p": pytest.approx(6.0)} if raw == (1.0, 3.0) else {})
    w, h = weights.roll_frames("U", {"p": [_step(t) for t in T[4:]]}, [])
    assert [float(v) for v in w["weight"]] == pytest.approx(hours if own or raw != (1.0, 1.0) else []) and len(h) == (4 if own or len(w) else 0)
    for solve in ("A", "B"):
        assert _all_hours(weights, solve, of[solve][0]) == _all_hours(alone, solve, of[solve][0])
        assert weights.period_hours(solve) == alone.period_hours(solve)
        steps = {"p": [_step(t) for t in of[solve][0]]}
        assert [f.rows() for f in weights.roll_frames(solve, steps, [])] == [f.rows() for f in alone.roll_frames(solve, steps, [])]


@pytest.mark.parametrize("raw, below, hours", [
    ((1.0, 1.0), T[4:], [1.0, 3.0]), ((1.0, 3.0), T[4:], [1.5, 4.5]), ((1.0, 1.0), T[4:6], [0.75, 2.25]), ((1.0, 1.0), [], [0.5, 1.5])],
    ids=["equal", "unequal", "a_part_below", "nothing_below"])
def test_a_sample_counts_the_time_that_the_solves_below_realize(raw, below, hours):
    """U holds t5 and t7 (weights 1 and 3).  It stands for them and for *below*: t5-t8 are 4 h, or 6 h where A weighs them 1.5; t5-t7 are 3 h."""
    of = {"A": (T, {t: raw[i > 3] for i, t in enumerate(T)}), "B": (T[4:], None), "U": ([T[4], T[6]], {"t5": 1.0, "t7": 3.0})}
    weights = _weights(of)
    weights.share({"p": ["A", "B"]}, _span, {"p": {"U": {"B": [_step(t) for t in below]}}})
    assert _all_hours(weights, "U", [T[4], T[6]]) == pytest.approx(hours)


@pytest.mark.parametrize("rp", ["U", "A"])
def test_a_plan_with_representative_periods_keeps_its_own_weights(rp):
    """U or A has representative periods and the others have unequal weights: no common weight for U, and no error."""
    unequal = dict(zip(T, (1.0, 5.0) * 4))
    of = {s: (steps, None if s == rp else {t: unequal[t] for t in steps}) for s, steps in (("A", T[:6]), ("B", T[6:]), ("U", T[4:6]))}
    weights = _weights(of, rp=(rp,))
    weights.share({"p": ["A", "B"]}, _span, {"p": {"U": {"A": [_step(t) for t in T[4:6]]}}})
    alone = _weights(of, rp=(rp,))
    alone.share({"p": ["A", "B"]}, _span)
    assert _all_hours(weights, "U", T[4:6]) == _all_hours(alone, "U", T[4:6]) and weights.period_hours("U") == {}


# ---------------------------------------------------------------------------
# load_flextool outside a run


@pytest.mark.solver
@pytest.mark.parametrize("own, weights", [({}, [0.5] * 4 + [1.5] * 4), ({"new_stepduration": 3.0}, [0.5, 7 / 6, 1.5])], ids=["1h", "3h"])
def test_a_load_without_the_weights_of_the_run_reads_the_database(tmp_path_factory, own, weights):
    """Steps of 3 h: t1-t3 0.5, t4-t6 (0.5 + 1.5 + 1.5) / 3, t7-t8 1.5."""
    from flextool.engine import load_flextool, run_chain_from_db
    from flextool.engine.input._spinedb_reader import SpineDbReader
    from tests._support.load import clone_provider

    def without_frame(solve: dict) -> tuple:
        url = _run(tmp_path_factory, first=1.0, solve=solve, just_db=True)
        step = list(run_chain_from_db(url, "s", work_folder=tmp_path_factory.mktemp("w"), keep_solutions=True).values())[-1]
        provider = FlexDataProvider()
        for key, frame in clone_provider(step.flex_data_provider).items():
            if key != "solve_data/timestep_weight":
                provider.put(key, frame)
        return tmp_path_factory.mktemp("load"), provider, SpineDbReader(url, scenario="s")

    folder, provider, reader = without_frame(own)
    loaded = load_flextool(folder, provider=provider, db_reader=reader)
    assert loaded.p_timestep_weight.frame["value"].to_list() == pytest.approx(weights, rel=1e-12)
    folder, provider, reader = without_frame({**own, "solve_mode": "rolling_window", "rolling_solve_jump": 6.0, "rolling_solve_horizon": 6.0})
    with pytest.raises(ValueError, match="solve_data/timestep_weight"):    # a roll does not know its solve's weights
        load_flextool(folder, provider=provider, db_reader=reader)
