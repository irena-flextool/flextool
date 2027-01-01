"""The jump and the look-ahead of a realization roll in a period that several solves realize parts of.

Period p1 is t1-t8, 1 h each.  A holds t1-t8 and realizes t1-t4; B realizes t5-t8 in rolls of 2 h that look 2 h ahead with two equal
forecasts.  B's first roll has t5-t6 under p1 (the jump) and t7-t8 under the forecasts, its second t7-t8 alone.  A MWh of weight 1
stands for 8760 / 8 = 1095 MWh a year, in the jump and in the forecasts.  (When a forecast had the length of B's own 4 h, its MWh
stood for 2190: twice the cost, and the jump counted half in a limit per period; the numbers in brackets below.)
"""
from __future__ import annotations

import polars as pl
import pytest
import spinedb_api as api

from tests.engine._unit_db import unitsize, utf8
from tests.engine.test_rolling_timeset_weights import CO2_GROUP, _map, _run, check_the_results_of_the_year
from tests.engine.test_shared_period_weights import MWH, _chain, _limit

pytestmark = pytest.mark.solver

T = [f"t{i}" for i in range(1, 9)]


def _fan(start: str) -> dict:
    """Two equal forecasts made at *start*, and the realized data from t5."""
    fan = {f: _map({start: _map({"no": 0.5}, "realized")}, "time") for f in ("f1", "f2")}
    fan["real"] = _map({"t5": _map({"yes": 0.0}, "realized")}, "time")
    return {"stochastic_branches": _map({"p1": _map(fan, "branch")}, "period"), "dispatch_realization_method": "within_solve"}


ROLLS = {"solve_mode": "rolling_window", "rolling_solve_jump": 2.0, "rolling_solve_horizon": 4.0}
LOOK_AHEAD = {**ROLLS, **_fan("t7")}


#: 0.5 in t1-t4, 1 in t5-t6 and 2 in t7-t8 after division by their mean.
STEPPED = [1, 1, 1, 1, 2, 2, 4, 4]


def _weights(weights: "list | None") -> list:
    return [] if weights is None else [("timeset", "ts", "timeset_weights", _map(dict(zip(T, weights)), "time"))]


def _steps(tmp_path_factory, demand: list, clean: list, *, b: dict, weights: "list | None" = None, **more) -> list:
    """*demand* in MW and the price of the *clean* unit in CUR/MWh in t1-t8; coal costs 10."""
    values = [("node", "e", "inflow", _map({t: -v for t, v in zip(T, demand)}, "time")),
              ("unit__outputNode", ("clean", "e"), "other_operational_cost", _map(dict(zip(T, clean)), "time")),
              *more.pop("values", []), *_weights(weights)]
    return list(_chain(tmp_path_factory, first=2.0, b=b, values=values, **more).values())


def _power(step, unit: str = "coal") -> dict:
    """``{period: [MW in its steps]}`` of *unit*."""
    flow = utf8(step.solution.value("v_flow")).filter((pl.col("p") == unit) & (pl.col("sink") == "e")).sort("d", "t")
    size = unitsize(step, unit)
    return {d: [v * size for v in rows["value"]] for (d,), rows in flow.group_by("d", maintain_order=True)}


STORAGE = {"storage_method": "round_trip_combined_limit", "unit_size_energy": 1.0, "unit_size_flow": 1.0, "efficiency": 1.0,
           "number_of_existing_storages": 1.0, "storage_binding_method": "bind_forward_only", "storage_start_end_method": "fix_start",
           "storage_state_start": 1.0}


def _storage_only(price: dict) -> dict:
    """1 MW of demand in the steps with a *price* (CUR/MWh of the clean unit), no coal; a storage holds 1 MWh and cannot be charged."""
    return {"entities": [("storage", "S"), ("storage__node", ("S", "e"))],
            "values": [("node", "e", "inflow", _map({t: -1.0 if v else 0.0 for t, v in price.items()}, "time")),
                       ("unit__outputNode", ("clean", "e"), "other_operational_cost", _map(price, "time")),
                       ("unit", "coal", "availability", 0.0),
                       ("unit", "clean", "availability", _map({t: 0.02 if v else 0.0 for t, v in price.items()}, "time")),
                       *(("storage", "S", k, v) for k, v in STORAGE.items())]}


@pytest.mark.parametrize("weights, t5, first, second", [
    (None, 30.0, 20.0, 20.0), (STEPPED, 45.0, 40.0, 40.0)], ids=["equal", "unequal"])
@pytest.mark.parametrize("b", [LOOK_AHEAD, ROLLS], ids=["forecasts", "no_forecasts"])
def test_a_storage_serves_the_dearer_step(tmp_path_factory, b, weights, t5, first, second):
    """Equal weights: the MWh saves 30 in t5 or 20 in t7, so it is used in t5, and t7 costs 20 in both rolls: 20 * 1095 = 21,900.
    Weights 0.5 (t1-t4), 1 (t5-t6) and 2 (t7-t8), 8 h in all: 45 * 1 in t5 or 20 * 2 = 40 in t7, so again t5.
    (B's own hours are 4 and 6: t7 counted 20 * 8 / 4 = 40 > 30 and 40 * 8 / 6 = 53 > 45, and the storage waited for it.)"""
    model = _storage_only({t: {"t5": t5, "t7": 20.0}.get(t, 0.0) for t in T})
    _a, *rolls = _chain(tmp_path_factory, first=2.0, b=b, entities=model["entities"], values=model["values"] + _weights(weights)).values()
    assert [s.obj for s in rolls] == pytest.approx([first * MWH, second * MWH], abs=1e-3)


@pytest.mark.parametrize("b", [LOOK_AHEAD, ROLLS], ids=["forecasts", "no_forecasts"])
def test_a_roll_keeps_the_co2_cap_in_its_jump(tmp_path_factory, b):
    """8 t; A emits 5, so 3 t are left for the 4 MWh of t5-t6: 2 MWh of coal in t5 and 1 in t6, where clean power is cheaper.
    (2190 * 8 - 2190 * 5 >= 1095 * the jump: 6 t, so the roll emitted 4 and the next one, with 8 - 9 = -1 t, had no solution.)"""
    a, *rolls = _steps(tmp_path_factory, [1.25] * 4 + [2, 2, 0, 0], [200] * 4 + [60, 50, 60, 50], b=b, **_limit("co2_annual", 8760.0))
    assert sum(_power(a)["p1"][:4]) == pytest.approx(5.0)
    assert _power(rolls[0])["p1"][:2] == pytest.approx([2.0, 1.0], abs=1e-6)
    assert [s.obj for s in rolls] == pytest.approx([(3 * 10 + 50) * MWH, 0.0], abs=1e-3)


@pytest.mark.parametrize("weights, t5, t7, hours", [(None, 30, 20, 4), (STEPPED, 45, 40, 6)], ids=["equal", "unequal"])
def test_a_solve_that_only_plans_weighs_all_its_steps_alike(tmp_path_factory, weights, t5, t7, hours):
    """B as one solve that plans t5-t8 with forecasts and then realizes them.  All steps of the plan are forecasts and count B's own *hours*,
    so it uses the storage in t5 too: t7 costs *t7* (with its weight) * 8760 / *hours* in the plan and * 1095 when realized."""
    model = _storage_only({t: {"t5": float(t5), "t7": 20.0}.get(t, 0.0) for t in T})
    _a, plan, real = _chain(tmp_path_factory, first=2.0, b=_fan("t5"), entities=model["entities"], values=model["values"] + _weights(weights)).values()
    assert [plan.obj, real.obj] == pytest.approx([t7 * 8760 / hours, t7 * MWH], abs=1e-3)


#: Coal costs 10 and is limited to 8 MWh of the period, each times its weight; A uses 2 and 6 are left for the 8 of t5-t8.
CLEAN = [200] * 4 + [60, 50, 110, 100]
SPENT = {"equal": dict(demand=[0.5] * 4 + [2] * 4, clean=CLEAN),
         "unequal": dict(demand=[1] * 4 + [2, 2, 1, 1], clean=CLEAN, weights=STEPPED)}
KINDS = pytest.mark.parametrize("kind", ["co2_annual", "co2_cumulative", "price_ladder_annual", "price_ladder_cumulative", "period_total"])


@KINDS
@pytest.mark.parametrize("weights", SPENT)
@pytest.mark.parametrize("b", [LOOK_AHEAD, ROLLS], ids=["forecasts", "no_forecasts"])
def test_a_roll_spends_a_limit_in_the_dearer_hours(tmp_path_factory, b, weights, kind):
    """Clean power is dearest in t7-t8, so 4 MWh of coal are for them (2 + 2, or 1 + 1 of weight 2) and 2 for t5.  Roll 1: 4 * 10 + 2 *
    10 + 2 * 50 = 160; roll 2: 4 * 10.  (With equal weights and a limit per period, roll 1 used 4 in the jump, and roll 2 had 2 left:
    20 + 2 * 100 = 220.  A limit over the run counted the 4 MWh of the forecasts as 8, and the jump got none.)"""
    _a, *rolls = _steps(tmp_path_factory, **SPENT[weights], b=b, **_limit(kind, 8760.0))
    assert _power(rolls[0])["p1"][:2] == pytest.approx([2.0, 0.0], abs=1e-6)
    assert [s.obj for s in rolls] == pytest.approx([160 * MWH, 40 * MWH], rel=1e-6)


@pytest.mark.parametrize("b", [LOOK_AHEAD, ROLLS], ids=["forecasts", "no_forecasts"])
def test_a_roll_pays_a_fee_for_the_excess_of_the_period(tmp_path_factory, b):
    """A emits 3 t, so 5 of the 8 are left; each more costs 45.  Clean power costs 40 more than coal in t6 and at least 50 elsewhere, so
    coal gives all but t6, 6 t with one above the cap: 160 + 45 in roll 1.  Roll 2 has 3 t left for its 4: 40 + 45."""
    limit = _limit("co2_annual", 8760.0)
    limit["values"].append(("group", "g", "fee_above_co2_max_annual", 45.0))
    _a, *rolls = _steps(tmp_path_factory, [0.75] * 4 + [2] * 4, CLEAN, b=b, **limit)
    assert _power(rolls[0])["p1"][:2] == pytest.approx([2.0, 0.0], abs=1e-6)
    assert [s.obj for s in rolls] == pytest.approx([205 * MWH, 85 * MWH], rel=1e-6)


@pytest.mark.parametrize("b", [LOOK_AHEAD, ROLLS], ids=["forecasts", "no_forecasts"])
def test_a_scaled_demand_keeps_its_size_in_the_forecasts(tmp_path_factory, b):
    """43,800 MWh a year are 5 MW in every step, of coal at 10: 4 h in roll 1 (200 * 1095) and 2 h in roll 2."""
    _a, *rolls = _steps(tmp_path_factory, [5] * 8, CLEAN, b=b, values=[
        ("node", "e", "inflow_method", "scale_to_annual_flow"), ("node", "e", "annual_flow", 43_800.0)])
    assert [s.obj for s in rolls] == pytest.approx([200 * MWH, 100 * MWH], rel=1e-6)


@pytest.mark.parametrize("stochastic", [True, False], ids=["forecasts", "no_forecasts"])
def test_a_look_ahead_into_a_shared_period(tmp_path_factory, stochastic):
    """B realizes p1 (t1-t4) and t5-t6 of p2, C t7-t8 of p2: both periods have 4 h.  The MWh of the storage saves 30 in t3 or 20 in t5.
    B's second roll has t3-t4 as its jump and t5-t6 ahead: it uses the storage in t3 and pays 20 * 8760 / 4 = 43,800 in t5, as does
    the third roll.  (With B's own 2 h of p2, t5 cost 20 * 8760 / 2, and the storage waited for it.)"""
    fans = {p: _map({**{f: _map({start: _map({"no": 0.5}, "realized")}, "time") for f in ("f1", "f2")},
                     "real": _map({first: _map({"yes": 0.0}, "realized")}, "time")}, "branch")
            for p, start, first in (("p1", "t3", "t1"), ("p2", "t5", "t5"))}
    own = {"stochastic_branches": _map(fans, "period"), "dispatch_realization_method": "within_solve"} if stochastic else {}
    periods = {"period_timeset": _map({"p1": "early", "p2": "middle"}, "period"), "realized_periods": api.Array(["p1", "p2"]),
               "years_represented": _map({"p1": 1.0, "p2": 1.0}, "period")}
    solves = {"B": {**periods, **ROLLS, **own}, "C": {
        "period_timeset": _map({"p2": "last"}, "period"), "realized_periods": api.Array(["p2"]),
        "years_represented": _map({"p2": 1.0}, "period")}}
    price = {t: {"t3": 30.0, "t5": 20.0}.get(t, 0.0) for t in T}
    steps = _run(tmp_path_factory, first=2.0, solves=solves, **_storage_only(price), timesets={
        "early": ("t1", 4, None), "middle": ("t5", 2, None), "last": ("t7", 2, None)})
    assert [s.obj for s in steps.values()] == pytest.approx([0.0, 43_800.0, 43_800.0, 0.0], abs=1e-3)


@KINDS
@pytest.mark.parametrize("weights, hours", [("equal", 4), ("unequal", 6)])
def test_a_forecast_may_use_what_is_left_of_the_period(tmp_path_factory, kind, weights, hours):
    """B as one solve that plans t5-t8 with forecasts and then realizes them.  6 of the 8 MWh of coal are left, for each forecast and
    for the realization: all but t6.  The plan's period is B's own *hours*, and the realized part counts on top: with 4 h f_d_k is (4 + 4) / 4
    = 2, and 8760 * 2 * 4 / 8760 - 2 = 6.  The plan costs 160 * 8760 / *hours*, the realization 160 * 1095."""
    _a, plan, real = _steps(tmp_path_factory, **SPENT[weights], b=_fan("t5"), **_limit(kind, 8760.0))
    assert utf8(plan.flex_data.p_period_share.frame).filter(pl.col("d") != "p1")["value"].to_list() == pytest.approx([hours / 8760] * 2)
    late = SPENT[weights]["demand"][6]
    for power in (*(v for d, v in _power(plan).items() if d != "p1"), _power(real)["p1"]):
        assert power == pytest.approx([2.0, 0.0, late, late], abs=1e-6)
    assert [plan.obj, real.obj] == pytest.approx([160 * 8760 / hours, 160 * MWH], rel=1e-6)


@pytest.mark.parametrize("first", [1.0, 3.0], ids=["light_first", "heavy_first"])
def test_the_results_are_those_of_the_year(tmp_path_factory, first):
    """Coal only, 10 MW all year: 876,000 CUR, 87,600 MWh and t, a price of 10 in every step.  t5-t8 weigh 1.5 or 0.5: B's first roll
    holds the four, 400 * 1095 * the weight, and the second two of them."""
    url = _chain(tmp_path_factory, first=first, just_db=True, b=LOOK_AHEAD, **CO2_GROUP)
    late = 0.438 * (4 - first) / 2
    check_the_results_of_the_year(tmp_path_factory, url, {"A": 0.876, "B_roll_0": late, "B_roll_1": late / 2},
                                  ["A"] * 4 + ["B_roll_0"] * 2 + ["B_roll_1"] * 2)
