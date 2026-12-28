"""Rolls weigh a time step as the single solve does, in the costs and in what a limit lets them use.

Toy: 8 steps of 1 h, 10 MW of demand; coal at 10 CUR/MWh and a clean unit at 100, one tonne of CO2 per MWh of coal.  A
``timeset_weights`` of 1 in one half and 3 in the other has mean 2, so the steps weigh 0.5 and 1.5, and the halves stand for 1/4
and 3/4 of the year.  One MWh of the solve is 8760 / 8 = 1095 MWh a year times its weight.  Two rolls of 4 h, no look-ahead, or
the same in steps of 2 h.

Coal only: 80 MWh * 1095 = 87,600 MWh a year; 40 * 0.5 * 1095 * 10 = 219,000 CUR in the light roll, 657,000 in the heavy one.
"""
from __future__ import annotations

import polars as pl
import pytest
import spinedb_api as api

from tests.db_utils import new_db
from tests.engine._unit_db import run, unitsize, utf8

pytestmark = pytest.mark.solver

STEPS = [f"t{i}" for i in range(1, 9)]
ROLLS = {"solve_mode": "rolling_window", "rolling_solve_jump": 4.0, "rolling_solve_horizon": 4.0}
HALF = 43_800.0     # half of what coal only would use or emit in a year


def _map(rows: dict, name: str) -> api.Map:
    return api.Map(list(rows), list(rows.values()), index_name=name)


def _run(tmp_path_factory, *, first: float, solve: dict = ROLLS, entities: list = (), values: list = (),
         solves: "dict | None" = None) -> dict:
    """The toy with weight *first* in t1-t4 and 4 - *first* in t5-t8, *solve* as its one solve or *solves*."""
    common = {"solve_mode": "single_solve", "period_timeset": _map({"p1": "ts"}, "period"),
              "years_represented": _map({"p1": 1.0}, "period"), "realized_periods": api.Array(["p1"])}
    solves = {name: {**common, **own} for name, own in (solves or {"s1": solve}).items()}
    entities = [("model", "flextool"), ("timeline", "tl"), ("timeset", "ts"), ("timeset", "ts_up"), ("node", "e"), ("node", "mine"),
                ("commodity", "fuel"), ("commodity__node", ("fuel", "mine")), ("unit", "coal"), ("unit", "clean"),
                ("unit__inputNode", ("coal", "mine")), ("unit__outputNode", ("coal", "e")),
                ("unit__outputNode", ("clean", "e")), *(("solve", s) for s in solves), *entities]
    values = [("model", "flextool", "solves", api.Array([next(iter(solves))])),
              ("timeline", "tl", "timestep_duration", _map(dict.fromkeys(STEPS, 1.0), "time")),
              *((("timeset", ts, name, value)) for ts in ("ts", "ts_up") for name, value in (
                  ("timeline", "tl"), ("timeset_duration", _map({"t1": 8.0}, "time")),
                  ("timeset_weights", _map({t: first if i < 4 else 4.0 - first for i, t in enumerate(STEPS)}, "time")))),
              ("node", "e", "node_type", "balance"), ("node", "e", "inflow", -10.0),
              ("node", "e", "penalty_up", 10_000.0), ("node", "e", "penalty_down", 10_000.0),
              ("node", "mine", "node_type", "commodity"), ("commodity", "fuel", "co2_content", 1.0),
              *((("unit", u, "existing", 50.0)) for u in ("coal", "clean")),
              *((("unit", u, "efficiency", 1.0)) for u in ("coal", "clean")),
              ("unit__outputNode", ("clean", "e"), "other_operational_cost", 100.0),
              *(("solve", s, k, v) for s, own in solves.items() for k, v in own.items()), *values]
    if not any(v[:2] == ("commodity", "fuel") and v[2] == "price_method" for v in values):
        values.append(("unit__outputNode", ("coal", "e"), "other_operational_cost", 10.0))
    url = new_db(tmp_path_factory.mktemp("weights") / "db.sqlite", alternatives=["a"], scenarios=[("s", True)],
                 scenario_alternatives=[("s", "a")], entities=entities,
                 entity_alternatives=[(c, e if isinstance(e, tuple) else (e,), "a", True) for c, e in entities],
                 parameter_values=[(*v, "a") for v in values])
    return run(tmp_path_factory, url, "s")


def _coal(step) -> float:
    """The MWh of coal power in the steps of *step*."""
    flow = utf8(step.solution.value("v_flow")).filter((pl.col("p") == "coal") & (pl.col("sink") == "e"))
    hours = utf8(step.flex_data.p_step_duration.frame).rename({"value": "h"})
    return unitsize(step, "coal") * float(flow.join(hours, on=["d", "t"]).select((pl.col("value") * pl.col("h")).sum()).item())


CASES = pytest.mark.parametrize("first, solve", [(1.0, ROLLS), (3.0, ROLLS), (1.0, {**ROLLS, "new_stepduration": 2.0})],
                                ids=["light_first", "heavy_first", "coarse"])


def _by_roll(first: float, light, heavy) -> list:
    return [light, heavy] if first == 1.0 else [heavy, light]


@CASES
def test_the_costs_of_the_rolls_are_the_single_solve_s(tmp_path_factory, first, solve):
    rolls = [s.obj for s in _run(tmp_path_factory, first=first, solve=solve).values()]
    assert rolls == pytest.approx(_by_roll(first, 219_000.0, 657_000.0), rel=1e-6)
    single, = _run(tmp_path_factory, first=first, solve={}).values()
    assert single.obj == pytest.approx(876_000.0, rel=1e-6) and sum(rolls) == pytest.approx(single.obj, rel=1e-6)


@CASES
@pytest.mark.parametrize("cap", ["annual", "cumulative"])
def test_a_co2_cap_is_shared_by_weighted_hours(tmp_path_factory, first, solve, cap):
    """Half the emissions allowed: each roll may burn half of its coal, 20 of 40 MWh, whatever it weighs.  With an
    allowance by plain hours the light roll had burned all 40 and the heavy one 13.3.  Cost of a roll: weight * 1095 *
    (20 * 10 + 20 * 100) = 1,204,500 and 3,613,500."""
    steps = list(_run(tmp_path_factory, first=first, solve=solve, entities=[("group", "g"), ("group__node", ("g", "mine"))],
                      values=[("group", "g", "co2_method", cap), ("group", "g", f"co2_max_{cap}", HALF)]).values())
    assert [_coal(s) for s in steps] == pytest.approx([20.0, 20.0], rel=1e-6)
    assert [s.obj for s in steps] == pytest.approx(_by_roll(first, 1_204_500.0, 3_613_500.0), rel=1e-6)
    fraction = {d: v for d, v in utf8(steps[-1].flex_data.p_co2_f_d_k.frame).select("d", "value").iter_rows()}
    assert fraction == {"p1": 1.0}


@CASES
@pytest.mark.parametrize("method", ["price_ladder_annual", "price_ladder_cumulative"])
def test_a_price_ladder_is_shared_by_weighted_hours(tmp_path_factory, first, solve, method):
    """43,800 MWh a year at 10 CUR/MWh, more at 50: each roll buys 20 of its 40 MWh at each price, for weight * 1095 *
    (200 + 1000) = 657,000 and 1,971,000 CUR."""
    ladder = _map({"1": _map({"price": 10.0, "quantity": HALF}, "parameter"),
                   "2": _map({"price": 50.0, "quantity": float("inf")}, "parameter")}, "tier")
    steps = _run(tmp_path_factory, first=first, solve=solve, values=[
        ("commodity", "fuel", "price_method", method), ("commodity", "fuel", method, ladder)])
    assert [s.obj for s in steps.values()] == pytest.approx(_by_roll(first, 657_000.0, 1_971_000.0), rel=1e-6)


@CASES
def test_a_period_total_constraint_with_a_fee_is_shared_by_weighted_hours(tmp_path_factory, first, solve):
    """Coal at most 43,800 MWh a year, 20 CUR for each MWh above.  Coal with the fee (30) is cheaper than clean (100), so
    each roll burns 40 MWh.  The fee is on the excess of the period so far: a quarter (light roll) or three quarters
    (heavy roll) of 43,800 after the first roll, all of it after the last, 876,000 CUR."""
    steps = list(_run(tmp_path_factory, first=first, solve=solve, entities=[("constraint", "c")], values=[
        ("constraint", "c", "sense", "less_than"), ("constraint", "c", "constant", HALF),
        ("constraint", "c", "constraint_period_method", "period_total"), ("constraint", "c", "fee_above", 20.0),
        ("unit__outputNode", ("coal", "e"), "constraint_flow_coeff", _map({"c": 1.0}, "constraint"))]).values())
    assert [_coal(s) for s in steps] == pytest.approx([40.0, 40.0], rel=1e-6)
    operation = _by_roll(first, 219_000.0, 657_000.0)
    share = 0.25 if first == 1.0 else 0.75
    assert [s.obj for s in steps] == pytest.approx([operation[0] + share * 876_000.0, operation[1] + 876_000.0], rel=1e-6)


@pytest.mark.parametrize("first", [1.0, 3.0], ids=["light_first", "heavy_first"])
def test_a_plan_of_a_coarser_solve_is_followed_by_weight(tmp_path_factory, first):
    """A single solve in steps of 4 h hands its CO2 plan to the rolls: with half the emissions allowed and a clean unit of
    5 MW, it burns 20 MWh of coal in each half, and so does each roll."""
    solves = {"up": {"new_stepduration": 4.0, "period_timeset": _map({"p1": "ts_up"}, "period"),
                     "contains_solves": api.Array(["low"]), "realized_periods": api.Array([]),
                     "plans_to_lower_solve_periods": api.Array(["p1"])}, "low": ROLLS}
    steps = _run(tmp_path_factory, first=first, solves=solves, entities=[("group", "g"), ("group__node", ("g", "mine"))],
                 values=[("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", HALF),
                         ("group", "g", "co2_max_nested_method", "cap_from_upper_level"),
                         ("unit__outputNode", ("clean", "e"), "max_share_of_capacity", 0.1)])
    assert len(steps) == 3
    assert [_coal(s) for s in steps.values()] == pytest.approx([40.0, 20.0, 20.0], rel=1e-6)
