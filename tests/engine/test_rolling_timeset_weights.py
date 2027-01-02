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
from tests.engine._unit_db import run, unitsize, utf8, write_run_outputs

pytestmark = pytest.mark.solver

ROLLS = {"solve_mode": "rolling_window", "rolling_solve_jump": 4.0, "rolling_solve_horizon": 4.0}
HALF = 43_800.0     # half of what coal only would use or emit in a year


def _map(rows: dict, name: str) -> api.Map:
    return api.Map(list(rows), list(rows.values()), index_name=name)


def _run(tmp_path_factory, *, first: float, solve: dict = ROLLS, entities: list = (), values: list = (),
         solves: "dict | None" = None, light_hours: "int | None" = None,
         timesets: "dict | None" = None, top: "list | None" = None, just_db: bool = False) -> "dict | str":
    """The toy with weight *first* in t1-t4 and 4 - *first* in t5-t8, *solve* as its one solve or *solves*.  With
    *light_hours*, 10 steps: that many of weight *first*, then 4 - *first*.  *timesets* ``{name: (first step, hours, {step:
    weight} or None)}`` are added; then every solve is in ``model.solves``, or those of *top*.  *values* replace those of the toy.  *just_db*: the database's URL, without a run."""
    n, change = (8, 4) if light_hours is None else (10, light_hours)
    steps = [f"t{i}" for i in range(1, n + 1)]
    common = {"solve_mode": "single_solve", "period_timeset": _map({"p1": "ts"}, "period"),
              "years_represented": _map({"p1": 1.0}, "period"), "realized_periods": api.Array(["p1"])}
    solves = {name: {**common, **own} for name, own in (solves or {"s1": solve}).items()}
    entities = [("model", "flextool"), ("timeline", "tl"), ("timeset", "ts"), ("timeset", "ts_up"), ("node", "e"), ("node", "mine"),
                ("commodity", "fuel"), ("commodity__node", ("fuel", "mine")), ("unit", "coal"), ("unit", "clean"),
                ("unit__inputNode", ("coal", "mine")), ("unit__outputNode", ("coal", "e")),
                ("unit__outputNode", ("clean", "e")), *(("solve", s) for s in solves), *entities]
    base = [("model", "flextool", "solves", api.Array(top or (list(solves) if timesets else [next(iter(solves))]))),
            ("timeline", "tl", "timestep_duration", _map(dict.fromkeys(steps, 1.0), "time")),
            *((("timeset", ts, name, value)) for ts in ("ts", "ts_up") for name, value in (
                ("timeline", "tl"), ("timeset_duration", _map({"t1": float(n)}, "time")),
                ("timeset_weights", _map({t: first if i < change else 4.0 - first for i, t in enumerate(steps)}, "time")))),
            ("node", "e", "node_type", "balance"), ("node", "e", "inflow", -10.0),
            ("node", "e", "penalty_up", 10_000.0), ("node", "e", "penalty_down", 10_000.0),
            ("node", "mine", "node_type", "commodity"), ("commodity", "fuel", "co2_content", 1.0),
            *((("unit", u, "existing", 50.0)) for u in ("coal", "clean")),
            *((("unit", u, "efficiency", 1.0)) for u in ("coal", "clean")),
            ("unit__outputNode", ("clean", "e"), "other_operational_cost", 100.0),
            *(("solve", s, k, v) for s, own in solves.items() for k, v in own.items())]
    given = {v[:3] for v in values}
    values = [*(v for v in base if v[:3] not in given), *values]
    for name, (start, hours, weights) in (timesets or {}).items():
        entities.append(("timeset", name))
        values += [("timeset", name, "timeline", "tl"), ("timeset", name, "timeset_duration", _map({start: float(hours)}, "time"))]
        if weights:
            values.append(("timeset", name, "timeset_weights", _map(weights, "time")))
    if not any(v[:2] == ("commodity", "fuel") and v[2] == "price_method" for v in values):
        values.append(("unit__outputNode", ("coal", "e"), "other_operational_cost", 10.0))
    url = new_db(tmp_path_factory.mktemp("weights") / "db.sqlite", alternatives=["a"], scenarios=[("s", True)],
                 scenario_alternatives=[("s", "a")], entities=entities,
                 entity_alternatives=[(c, e if isinstance(e, tuple) else (e,), "a", True) for c, e in entities],
                 parameter_values=[(*v, "a") for v in values])
    return url if just_db else run(tmp_path_factory, url, "s")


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


#: Ten hours in steps of 4, 4 and 2 h.  ``light_hours``: the weight of each step, the mean of its hours' weights of mean 1 over the
#: ten: 8 of 1 and 2 of 3 have mean 1.4; 7 of 1 and 3 of 3 have mean 1.6, and the second step 3 of 1 and 1 of 3.
UNEVEN = {8: [1 / 1.4, 1 / 1.4, 3 / 1.4], 7: [1 / 1.6, 1.5 / 1.6, 3 / 1.6]}


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolls"])
@pytest.mark.parametrize("light_hours", UNEVEN)
@pytest.mark.parametrize("scaled", [False, True], ids=["as_given", "scale_to_annual_flow"])
def test_a_shorter_last_step_loses_no_hours(tmp_path_factory, scaled, light_hours, rolling):
    """Demand of 10 MW, or 87,600 MWh a year scaled to the same: 10 * 8760 * 10 CUR = 876,000 in the hours and in the coarse
    steps, and a step of weight w and h hours costs w * h * 10 MW * 10 CUR * 876."""
    solve = {"new_stepduration": 4.0, **(ROLLS if rolling else {})}
    values = [("node", "e", "inflow_method", "scale_to_annual_flow"), ("node", "e", "annual_flow", 87_600.0)] if scaled else []
    steps = list(_run(tmp_path_factory, first=1.0, light_hours=light_hours, solve=solve, values=values).values())
    weights = [w for s in steps for w in utf8(s.flex_data.p_timestep_weight.frame).sort(pl.col("t").str.slice(1).cast(pl.Int64))["value"]]
    assert weights == pytest.approx(UNEVEN[light_hours], rel=1e-9)
    costs = [w * h * 10 * 10 * 876 for w, h in zip(UNEVEN[light_hours], (4, 4, 2))]
    assert sum(costs) == pytest.approx(876_000.0)
    assert [s.obj for s in steps] == pytest.approx(costs if rolling else [sum(costs)], rel=1e-6)
    assert sum(_coal(s) for s in steps) == pytest.approx(100.0, rel=1e-6)


def test_the_plan_of_uneven_steps_is_enough_for_the_rolls(tmp_path_factory):
    """Half the emissions allowed and a clean unit of 5 MW: coal gives 5 MW in every step of the plan (4, 4 and 2 h), and
    in the hourly rolls that follow it."""
    solves = {"up": {"new_stepduration": 4.0, "period_timeset": _map({"p1": "ts_up"}, "period"),
                     "contains_solves": api.Array(["low"]), "realized_periods": api.Array([]),
                     "plans_to_lower_solve_periods": api.Array(["p1"])}, "low": ROLLS}
    steps = _run(tmp_path_factory, first=1.0, light_hours=8, solves=solves,
                 entities=[("group", "g"), ("group__node", ("g", "mine"))],
                 values=[("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", HALF),
                         ("group", "g", "co2_max_nested_method", "cap_from_upper_level"),
                         ("unit__outputNode", ("clean", "e"), "max_share_of_capacity", 0.1)])
    assert [_coal(s) for s in steps.values()] == pytest.approx([50.0, 20.0, 20.0, 10.0], rel=1e-6)


#: A group that reports the CO2 of the coal; its cap has no effect.
CO2_GROUP = {"entities": [("group", "g"), ("group__node", ("g", "mine"))],
             "values": [("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", 1e6)]}


def check_the_results_of_the_year(tmp_path_factory, url: str, objectives: dict, solve_of_step: list) -> None:
    """Run the toy and read its output files: 876,000 CUR (0.876 M in summary_solve.csv, beside the *objectives*), 87,600 MWh
    and t of CO2, a price of 10 in every step, each from its solve (*solve_of_step*)."""
    from flextool.engine import run_chain_from_db

    work, out = tmp_path_factory.mktemp("work"), tmp_path_factory.mktemp("out")
    steps = run_chain_from_db(url, "s", work_folder=work, keep_solutions=True)
    folder = write_run_outputs(steps, work, "s", out, write_methods=("parquet", "csv"))

    def table(name: str) -> pl.DataFrame:
        return pl.read_parquet(folder / f"{name}.parquet")

    assert table("CO2_d_g")["('s', 'g')"].to_list() == pytest.approx([87_600.0], rel=1e-6)
    assert table("unit_outputNode_d_ee")["('s', 'coal', 'e')"].to_list() == pytest.approx([87_600.0], rel=1e-6)
    prices = table("node_prices_dt_e")
    assert prices["solve"].to_list() == solve_of_step
    assert prices["('s', 'e')"].to_list() == pytest.approx([10.0] * 8, rel=1e-6)
    summary = next(out.rglob("summary_solve.csv")).read_text(encoding="utf-8").splitlines()
    given = {line.split(",")[0].strip('"'): line.split(",")[1] for line in summary if "," in line}
    assert {s: float(given[s]) for s in objectives} == pytest.approx(objectives, rel=1e-6)
    assert float(given["Operational costs for realized periods (M CUR)"]) == pytest.approx(0.876, rel=1e-6)


@pytest.mark.parametrize("ahead", [False, True], ids=["no_look_ahead", "look_ahead"])
def test_the_results_of_the_rolls_are_the_year(tmp_path_factory, ahead):
    """The realized parts of the rolls, 219,000 and 657,000 CUR.  A first roll that looks ahead to t8 has the 876,000 as its
    objective."""
    url = _run(tmp_path_factory, first=1.0, solve={**ROLLS, "rolling_solve_horizon": 8.0 if ahead else 4.0}, just_db=True, **CO2_GROUP)
    check_the_results_of_the_year(tmp_path_factory, url, {"s1_roll_0": 0.876 if ahead else 0.219, "s1_roll_1": 0.657},
                                  ["s1_roll_0"] * 4 + ["s1_roll_1"] * 4)


@pytest.mark.parametrize("solve", [{}, ROLLS], ids=["single", "rolls"])
def test_the_co2_fee_in_the_results_is_that_of_the_year(tmp_path_factory, solve):
    """Coal only emits 87,600 t a year, 43,800 above the cap, at 20 CUR/t: 876,000 CUR, settled over both rolls."""
    from flextool.engine import run_chain_from_db

    group = {**CO2_GROUP, "values": [("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", HALF),
                                     ("group", "g", "fee_above_co2_max_annual", 20.0)]}
    url = _run(tmp_path_factory, first=1.0, solve=solve, just_db=True, **group)
    work = tmp_path_factory.mktemp("work")
    steps = run_chain_from_db(url, "s", work_folder=work, keep_solutions=True)
    fees = pl.read_parquet(write_run_outputs(steps, work, "s", tmp_path_factory.mktemp("out")) / "group_fee_d_glstp.parquet")
    for value, expected in (("deviation", HALF), ("cost", 876_000.0)):
        assert fees[f"('s', 'g', 'annual', 'above', '1', '{value}')"].to_list() == pytest.approx([expected], rel=1e-6)


#: How the 8 h are solved: options of ``_run``.  "representative": the blocks t1-t2 and t5-t6, the first for 1 of the 4 base periods of 2 h, the other
#: for 3 of them, so they weigh 0.5 and 1.5 too.  "shared": the solve B holds t5-t8 again and realizes them.
WAYS = {
    "single": {"solve": {}}, "rolls": {}, "rolls_look_ahead": {"solve": {**ROLLS, "rolling_solve_horizon": 8.0}},
    "coarse_rolls": {"solve": {**ROLLS, "new_stepduration": 2.0}},
    "shared": {"solves": {"A": {}, "B": {"period_timeset": _map({"p1": "late"}, "period")}}, "timesets": {"late": ("t5", 4, None)}},
    "representative": {
        "solve": {"period_timeset": _map({"p1": "rp"}, "period")}, "entities": [("timeset", "rp")],
        "values": [("timeset", "rp", "timeline", "tl"), ("timeset", "rp", "timeset_duration", _map({"t1": 2.0, "t5": 2.0}, "time")),
                   ("timeset", "rp", "representative_period_weights", api.Map(["t1", "t3", "t5", "t7"], [
                       _map({block: 1.0}, "representative_start") for block in ("t1", "t5", "t5", "t5")], index_name="base_start"))]}}


@pytest.mark.parametrize("way", WAYS)
def test_capacity_factors_are_the_energy_of_the_year_over_that_of_the_capacity(tmp_path_factory, way):
    """Coal gives the 10 MW in t1-t4, which stand for a quarter of the year, the clean unit in t5-t8: 10 x 8760 / 4 = 21,900 and 65,700 MWh a year.
    Of 50 MW that is 0.05 and 0.15 (0.1 and 0.1 without the weights).  Coal is a unit of 50 MW that is online only at full load: 0.2 units in t1-t4,
    0.05 on average."""
    from flextool.engine import run_chain_from_db

    options = WAYS[way]
    early = _map({f"t{i}": 1.0 if i < 5 else 0.0 for i in range(1, 9)}, "time")
    values = [*options.get("values", ()), ("unit", "coal", "availability", early), ("unit", "coal", "startup_method", "linear"),
              ("unit", "coal", "min_load", 1.0)]
    url = _run(tmp_path_factory, first=1.0, just_db=True, **{**options, "values": values})
    work = tmp_path_factory.mktemp("work")
    steps = run_chain_from_db(url, "s", work_folder=work, keep_solutions=True)
    folder = write_run_outputs(steps, work, "s", tmp_path_factory.mktemp("out"))

    def of(table: str, unit: str, *node: str) -> float:
        value, = pl.read_parquet(folder / f"{table}.parquet")[str(("s", unit, *node))]
        return value

    assert [of("unit_outputNode_d_ee", unit, "e") for unit in ("coal", "clean")] == pytest.approx([21_900.0, 65_700.0], rel=1e-6)
    assert [of("unit_outputs_cf_d_ee", unit, "e") for unit in ("coal", "clean")] == pytest.approx([0.05, 0.15], rel=1e-6)
    assert of("unit_inputs_cf_d_ee", "coal", "mine") == pytest.approx(0.05, rel=1e-6)
    assert of("unit_outputs_cf_d_ee", "coal", "e") == of("unit_outputNode_d_ee", "coal", "e") / (50.0 * 8760.0)
    assert of("unit_online_average_d_e", "coal") == pytest.approx(0.05, rel=1e-6)
