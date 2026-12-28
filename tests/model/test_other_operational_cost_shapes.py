"""A period × time ``other_operational_cost`` is charged in the objective on every solve type (#74).

The variable-cost terms of the objective are inner-join products of an index set and a cost:

    Σ_{(p,s,k,d,t) ∈ pssdt_varCost_eff_unit_source} v_flow·unitsize·slope · other_operational_cost_source[p,s,d,t]
    (and the same for the unit output side, connections, and processes without an efficiency)

so a cost cell reaches the LP only if its index row exists.  Before the fix the index sets were the per-solve emit
seeds, whose cascade has no period × time tier: a cost authored as a map keyed by period and time had no index
rows and vanished from the objective (single solve, rolls, nested sub-solves, stochastic solves), while the cost
outputs, which multiply the flows by the per-side cost Params, still reported it.

- *What the objective holds, cell by cell.*  A direct unit (the ``eff_unit_*`` terms), a unit with two outputs
  (``noEff``) and a connection, each with a cost of its own on every arc and a twin without costs beside it.  An arc's
  variable must cost more than its twin's by the authored cell times the MWh that it stands for.  Every solve has a map
  by period, one by time step and one by both, on the units' inputs, the units' outputs and the connections in turn (a
  parameter with one shape in the whole model): as a single solve, in rolls, in nested investment sub-solves and in the
  branch periods of a stochastic solve.
- *How much it is.*  The objective and the reported cost of a week with constant costs written as period × time maps
  have a closed form (:func:`_closed_form`).
"""
from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from tests.db_utils import b64_map, scenario_chain
from tests.engine._lp_rows import part_of_lp, step_of
from tests.engine._unit_db import PLANT_CHAIN, RunCache, b64, utf8, write_run_outputs
from tests.model._weekly_rolling import (
    BRANCH_PERIODS, NESTED_CHAIN, NESTED_PERIODS, NO_CHILD_SOLVES, PERIOD, ROLL_CHAIN, SINGLE_SOLVE, STOCHASTICS_JSON,
    T168, deterministic_rolling_json, ptmap,
)

_RUNS = RunCache()

# ---------------------------------------------------------------------------
# Every cell of every shape

T72 = [f"t{i:04d}" for i in range(1, 73)]      # the time steps of timeline y2020 in tests.json
INPUT, OUTPUT, LINE = "unit__inputNode", "unit__outputNode", "connection"
#: The cost of each arc, times :func:`_factor` in each cell: CUR/MWh of its flow.
COSTS_PER_ARC = {(INPUT, "direct"): 3.0, (OUTPUT, "direct"): 2.0, (INPUT, "chp"): 0.7, (OUTPUT, "chp"): 0.4,
                 (LINE, "line"): 1.5}
SIZE, EFFICIENCY = 50.0, 0.4


def _factor(shape: str, periods: list[str], d: str, t: str) -> float:
    """Another value for every period, step or both."""
    period, step = 2.0 + periods.index(d), 1.0 + T72.index(t) / 10.0
    return {"period": period, "time": step, "period_time": period * step}[shape]


def _systems(sink: str, fuel: str, periods: list[str], shapes: dict[str, str]) -> tuple[list, list]:
    """``(entities, values)`` of the system ``paid``, with the shape *shapes* gives to each class, and ``free``, both from
    node *fuel* to node *sink*."""
    def cost(shape: str, v: float) -> list:
        def cell(d: str, t: str) -> float:
            return v * _factor(shape, periods, d, t)
        if shape == "period":
            return b64_map({d: cell(d, T72[0]) for d in periods})
        if shape == "time":
            return b64_map({t: cell(periods[0], t) for t in T72}, "time")
        return ptmap({d: {t: cell(d, t) for t in T72} for d in periods})

    entities, values = [["node", "side", None]], [["node", "side", "node_type", b64("balance")],
                                                 ["node", "side", "inflow", b64(-20.0)]]
    for system in ("paid", "free"):
        direct, chp, line = (f"{kind}_{system}" for kind in ("direct", "chp", "line"))
        arcs = {(INPUT, "direct"): [direct, fuel], (OUTPUT, "direct"): [direct, sink], (INPUT, "chp"): [chp, fuel],
                (OUTPUT, "chp"): [chp, sink], (LINE, "line"): line}
        entities += [["unit", direct, None], ["unit", chp, None], ["connection", line, None],
                     ["connection__node__node", [line, sink, "side"], None], [OUTPUT, [chp, "side"], None],
                     *([cls, ends, None] for (cls, _kind), ends in arcs.items() if cls != LINE)]
        values += [[cls, name, param, b64(value)] for cls, name, param, value in (
            ("unit", direct, "existing", SIZE), ("unit", direct, "efficiency", EFFICIENCY), ("unit", chp, "existing", SIZE),
            ("unit", chp, "efficiency", 0.8), (LINE, line, "existing", SIZE), (LINE, line, "transfer_method", "regular"),
            (LINE, line, "efficiency", 0.9))]
        if system == "paid":
            values += [[arc[0], entity, "other_operational_cost", cost(shapes[arc[0]], COSTS_PER_ARC[arc])]
                       for arc, entity in arcs.items()]
    return entities, values


def _assert_every_cell_is_charged(step, periods: list[str], shapes: dict[str, str], fuel_price: float,
                                  anchor=lambda d: d) -> set[tuple[str, str]]:
    """The costs of the flows as described above; returns the (period, step) cells seen.  *anchor*: the period whose value
    a branch period takes.  A variable is a flow in units of 50 MW; the direct unit without costs pays the fuel of its
    flow, 1 / efficiency per MWh, which gives the weight of the step."""
    paid, free = (part_of_lp(step, f"_{system}")[1] for system in ("paid", "free"))
    flows = [col for col in free if col.startswith("v_flow[")]
    seen, arcs = set(), set()
    for col in flows:
        process, source, sink = arc = tuple(col[len("v_flow["):-1].split(",")[:3])
        d, t = step_of(col)
        (fuel,) = [free[c][2] for c in flows if c.startswith("v_flow[direct*") and step_of(c) == (d, t)]
        weight = fuel / (fuel_price * SIZE / EFFICIENCY)

        def cost(cls: str) -> float:
            return COSTS_PER_ARC[cls, process.removesuffix("*")] * _factor(shapes[cls], periods, anchor(d), t)

        per_mwh = (cost(LINE) if process == "line*" else
                   cost(INPUT) / EFFICIENCY + cost(OUTPUT) if process == "direct*" else       # one variable for both
                   cost(INPUT) if sink == "chp*" else 0.0 if sink == "side" else cost(OUTPUT))
        assert paid[col][2] - free[col][2] == pytest.approx(per_mwh * SIZE * weight, rel=1e-9, abs=1e-9), col
        seen.add((d, t))
        arcs.add(arc)
    assert {process for process, _source, _sink in arcs} == {"direct*", "chp*", "line*"} and len(arcs) == 1 + 3 + 2, arcs
    return seen


def _dt(step) -> set[tuple[str, str]]:
    return set(utf8(step.flex_data.dt).select("d", "t").iter_rows())


SOLVE = "y2020_2day_dispatch"
TWO_PERIODS = ["p2020", "p2025"]
#: The dispatch solve on 12 h of two periods.
SHORT = [["timeset", "2day", "timeset_duration", b64_map({"t0001": 12.0}, None)],
         ["solve", SOLVE, "period_timeset", b64_map({d: "2day" for d in TWO_PERIODS})],
         ["solve", SOLVE, "realized_periods", b64(TWO_PERIODS)],
         ["solve", SOLVE, "years_represented", b64_map({d: 5.0 for d in TWO_PERIODS})]]
#: In windows of 12 h, a jump of 8 h: the second reaches over the change of period.
ROLLS = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_horizon", b64(12.0)],
         ["solve", SOLVE, "rolling_solve_jump", b64(8.0)]]


COAL_PRICE = {"tests.json": 20.0, "stochastics.json": 16.0}


@pytest.mark.parametrize("solves, shapes", [
    (1, {INPUT: "period_time", OUTPUT: "time", LINE: "period"}),
    (3, {INPUT: "period", OUTPUT: "period_time", LINE: "time"})], ids=["single", "rolls"])
def test_every_cell_is_charged(tmp_path_factory, solves, shapes) -> None:
    entities, values = _systems("west", "coal_market", TWO_PERIODS, shapes)
    steps, _, _ = _RUNS.get(tmp_path_factory, alt=f"om_{solves}", base_chain=PLANT_CHAIN, entities=entities,
                            values=values + SHORT + (ROLLS if solves > 1 else []))
    assert len(steps) == solves, list(steps)
    seen = {name: _assert_every_cell_is_charged(step, TWO_PERIODS, shapes, COAL_PRICE["tests.json"])
            for name, step in steps.items()}
    assert all(cells == _dt(steps[name]) for name, cells in seen.items())
    assert set().union(*seen.values()) == {(d, t) for d in TWO_PERIODS for t in T72[:12]}


def test_every_cell_is_charged_in_nested_sub_solves(tmp_path_factory) -> None:
    """The four investment sub-solves of ``invest_5weeks``, each over its own periods."""
    shapes = {INPUT: "time", OUTPUT: "period", LINE: "period_time"}
    entities, values = _systems("west", "coal_market", NESTED_PERIODS, shapes)
    steps, _, _ = _RUNS.get(tmp_path_factory, alt="om_nested", base_chain=NESTED_CHAIN, entities=entities,
                            values=[*values, NO_CHILD_SOLVES])
    assert list(steps) == [f"invest_5weeks_{d}" for d in NESTED_PERIODS]
    seen = [_assert_every_cell_is_charged(step, NESTED_PERIODS, shapes, COAL_PRICE["tests.json"]) for step in steps.values()]
    assert seen == [_dt(step) for step in steps.values()]
    assert {d for cells in seen for d, _t in cells} == set(NESTED_PERIODS)


def test_every_cell_is_charged_in_forecasts(tmp_path_factory) -> None:
    """``2_day_stochastic_dispatch``: the four branch periods take the cells of their anchor ``period1``, which has no
    dispatch of its own."""
    shapes = {INPUT: "period_time", OUTPUT: "period", LINE: "time"}
    entities, values = _systems("demand_node", "coal_market", [PERIOD], shapes)
    steps, _, _ = _RUNS.get(tmp_path_factory, alt="om_stoch", entities=entities, values=values,
                            base_chain=scenario_chain(STOCHASTICS_JSON, "2_day_stochastic_dispatch"),
                            fixture_json=STOCHASTICS_JSON)
    (step,) = steps.values()
    seen = _assert_every_cell_is_charged(step, [PERIOD], shapes, COAL_PRICE["stochastics.json"], anchor=lambda d: PERIOD)
    assert seen == {(d, t) for d in BRANCH_PERIODS for t in T72[:48]}


# ---------------------------------------------------------------------------
# A week with a closed form

COSTS = {"in": 3.0, "out": 2.0, "conn": 1.5}
GAS_CAP = 200.0


def _wind_profile_sum(hours: int) -> float:
    """Σ of the ``system`` wind profile of ``stochastics.json`` over its first ``hours`` steps (85.879296713 over
    168 h)."""
    data = json.loads(STOCHASTICS_JSON.read_text())
    pv = next(v for v in data["parameter_values"] if v[0] == "profile" and v[1] == "wind" and v[4] == "system")
    series = json.loads(base64.b64decode(pv[3][0]))["data"]
    return sum(float(v) for _t, v in series[:hours])


def _closed_form() -> tuple[float, float]:
    """``(objective, other operational cost)`` of the deterministic week with the costs :data:`COSTS`; it starts and ends
    with the reservoir at 2 500 MWh.

    Data (stochastics.json ``system`` + this file): demand 3 000 MW; wind ≤ 4 000 · profile (free); hydro: the
    reservoir's inflow 400 MW reaches demand one-to-one (efficiency 2, half to downriver through hydro_divide) and
    start = end, so hydro delivers 400 · hours MWh in total; gas_plant ≤ 200 MW at 6/0.9 + 2 (out cost) = 8.667;
    coal_plant ≤ 2 000 MW at 16/0.9 + 3/0.9 (in cost on the fuel) = 21.111; link (gas_market → coal_market, 100 MW,
    O&M 1.5) sells into coal_market at 16 what it buys at 6: −8.5 · 100 per hour at its cap whatever else runs.

    Gas is cheaper than coal, so it runs at its cap every hour, and coal is the marginal unit in every hour: the
    residual 3 000 − wind − hydro can stay ≥ 200 everywhere (the windiest hour, profile 0.6527, wind 2 611 MW,
    leaves 389 MW, so hydro delivers at most 189 MW there, above downriver's 100, and the reservoir moves the rest
    to coal hours), there is no curtailment and no slack, and how hydro is spread over the hours does not change
    the cost.  Thermal energy T = 3 000·h − 4 000·Σprofile −
    400·h, gas G = 200·h, coal C = T − G.  Per window: 8.667·G + 21.111·C − 850·h; the objective weighs every hour
    by 8760/168.  O&M: 2·G + 3·C/0.9 + 1.5·100·h.

    168 h: T = 93 282.813, C = 59 682.813, objective **73 436 461.77**, O&M **291 342.71** per week."""
    hours = 168
    t = 3000.0 * hours - 4000.0 * _wind_profile_sum(hours) - 400.0 * hours
    g = GAS_CAP * hours
    c = t - g
    per_window = (6.0 / 0.9 + COSTS["out"]) * g + (16.0 + COSTS["in"]) / 0.9 * c - (16.0 - 6.0 - COSTS["conn"]) * 100.0 * hours
    om = COSTS["out"] * g + COSTS["in"] * c / 0.9 + COSTS["conn"] * 100.0 * hours
    return per_window * 8760.0 / 168.0, om


def _summary(csv_dir: Path) -> tuple[float, float]:
    """``(solver objective, calculated total)`` of ``summary_solve.csv`` (M currency)."""
    objective = total = None
    with open(csv_dir / "summary_solve.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            if "Total cost (calculated) full horizon" in row[0]:
                total = float(row[1])
            elif objective is None and row[0] and not row[0].startswith(('"', "Created", "CapMargin", "Period")):
                try:
                    objective = float(row[1])
                except ValueError:
                    continue
    assert objective is not None and total is not None
    return objective, total


def _other_operational(csv_dir: Path) -> float:
    costs = pd.read_csv(csv_dir / "costs__dt.csv", index_col=[0, 1, 2])
    return float(costs["other operational"].sum())


def test_the_costs_of_a_week(tmp_path_factory) -> None:
    """The week ``1week_rolling`` of ``stochastics.json`` as one solve, without its stochastic data
    (:func:`tests.model._weekly_rolling.deterministic_rolling_json`), gas_plant capped at 200 MW (so that coal_plant runs
    and its input-side cost reaches the objective), the costs as period × time maps: the objective is the closed form of
    :func:`_closed_form`, 73 436 461.77.  The outputs agree with it: the calculated total equals the solver's objective, and
    the O&M output (``costs__dt`` *other operational*, CUR per step, summed over the week) is 291 342.71.  Before the
    fix the objective lacked the O&M cost that its outputs still contained."""
    def week(v: float) -> list:
        return ptmap({PERIOD: {t: v for t in T168}})

    values = [["connection", "link", "existing", b64(100.0)], ["connection", "link", "transfer_method", b64("regular")],
              ["unit", "gas_plant", "existing", b64(GAS_CAP)],
              ["unit__inputNode", ["coal_plant", "coal_market"], "other_operational_cost", week(COSTS["in"])],
              ["unit__outputNode", ["gas_plant", "demand_node"], "other_operational_cost", week(COSTS["out"])],
              ["connection", "link", "other_operational_cost", week(COSTS["conn"])]]
    steps, folder, scenario = _RUNS.get(
        tmp_path_factory, alt="om_week", values=[*values, SINGLE_SOLVE], base_chain=ROLL_CHAIN,
        fixture_json=deterministic_rolling_json(tmp_path_factory), results=True)
    (step,) = steps.values()
    objective, om = _closed_form()
    assert (objective, om) == pytest.approx((73_436_461.77, 291_342.71), abs=0.01)
    assert float(step.solution.obj) == pytest.approx(objective, rel=1e-8)

    out = tmp_path_factory.mktemp("om_week_out")
    write_run_outputs(steps, folder, scenario, out, write_methods=("parquet", "csv"))
    csv_dir = out / "output_csv" / scenario
    reported, total = _summary(csv_dir)
    assert total == pytest.approx(reported, rel=1e-6)
    assert _other_operational(csv_dir) == pytest.approx(om, rel=1e-6)
