"""The yearly results count the time that the dispatch solves of a period realize, whatever time a planning solve holds
(``drop_levels._reduce_share_per_period``).

Toy of ``test_rolling_timeset_weights``: 10 MW of demand in steps of 1 h, coal at 10 CUR/MWh with one tonne of CO2 per MWh.  However many
hours a solve has, a year is 10 MW * 8760 h = 87,600 MWh and t, and 876,000 CUR.  Divided by another length than that of the realized hours, the
results are off by the ratio of the two lengths.
"""
from __future__ import annotations

from types import SimpleNamespace

import polars as pl
import pytest
import spinedb_api as api

from tests.engine._unit_db import write_run_outputs
from tests.engine.test_planning_solve_on_a_sample import NEW_UNIT, TIMESETS, _invests, _solve
from tests.engine.test_rolling_timeset_weights import CO2_GROUP, ROLLS, _run

pytestmark = pytest.mark.solver

YEAR = 87_600.0
HOUR = 1 / 8760
INVEST = _invests("p1")
#: D1 and D2 realize t1-t2 and t3-t4.
TWO = {"D1": _solve("t1_t2"), "D2": _solve("t3_t4")}


def _results(tmp_path_factory, solves: dict, top: list, entities=(), values=()) -> SimpleNamespace:
    """The toy with *solves* and its result files: ``table(name)`` and the lines of ``summary_solve.csv`` ``{title: [numbers]}``."""
    from flextool.engine import run_chain_from_db

    url = _run(tmp_path_factory, first=2.0, solves=solves, timesets=TIMESETS, top=top, just_db=True,
               entities=[*CO2_GROUP["entities"], *entities], values=[*values, *(v for v in CO2_GROUP["values"] if v[:3] not in {v[:3] for v in values})])
    work, out = tmp_path_factory.mktemp("work"), tmp_path_factory.mktemp("out")
    folder = write_run_outputs(run_chain_from_db(url, "s", work_folder=work, keep_solutions=True), work, "s", out, write_methods=("parquet", "csv"))
    lines = next(out.rglob("summary_solve.csv")).read_text(encoding="utf-8").splitlines()
    return SimpleNamespace(table=lambda name: pl.read_parquet(folder / f"{name}.parquet"),
                           summary={line.split(",")[0].strip('"'): line.split(",")[1:] for line in lines if "," in line})


def _check_the_year(got: SimpleNamespace, hours: float) -> None:
    """The results of a year of coal, in a run whose dispatch solves realize *hours* of the period."""
    assert got.table("unit_outputNode_d_ee")["('s', 'coal', 'e')"].to_list() == pytest.approx([YEAR], rel=1e-6)
    assert got.table("CO2_d_g")["('s', 'g')"].to_list() == pytest.approx([YEAR], rel=1e-6)
    assert float(got.summary["Operational costs for realized periods (M CUR)"][0]) == pytest.approx(0.876, rel=1e-6)
    assert got.table("node_prices_dt_e")["('s', 'e')"].to_list() == pytest.approx([10.0] * hours, rel=1e-6)
    assert [float(v) for v in got.summary["Time in use in years"]] == pytest.approx([hours * HOUR], rel=1e-6)


@pytest.mark.parametrize("solves, top, hours", [
    ({"U": _solve("late", "D1", "D2", **INVEST), **TWO}, ["U"], 4),                 # 4 h realized and 4 h of its own: 8 h
    ({"U": _solve("five", "D1", "D2", **INVEST), **TWO}, ["U"], 4),                 # t5 of its own: 5 h
    ({"T": _solve("late", "U", **INVEST), "U": _solve("early", "D1", "D2"), **TWO}, ["T"], 4),
    ({"U": _solve("all", "D1", **INVEST), "D1": _solve("early")}, ["U"], 4),        # 8 h above a dispatch of 4 h
    ({"U": {**_solve("all"), "realized_periods": api.Array([]), **INVEST}, "D1": _solve("early")}, ["U", "D1"], 4),
    ({"U": _solve("t2_t3", "D1", **INVEST), "D1": _solve("early", **{**ROLLS, "rolling_solve_jump": 2.0})}, ["U"], 4),     # a sample above rolls
    ({"U": _solve("t2_t3", "D1", "D2"), **TWO}, ["U"], 4),                          # no investments
], ids=["other_time", "one_hour_more", "three_levels", "longer_above", "longer_before", "sample_above_rolls", "no_investments"])
def test_a_year_is_that_of_the_dispatched_hours(tmp_path_factory, solves, top, hours):
    _check_the_year(_results(tmp_path_factory, solves, top), hours)


def test_a_fee_is_that_of_the_year(tmp_path_factory):
    """Coal only emits 43,800 t a year above the cap, at 20 CUR/t: 876,000 CUR."""
    got = _results(tmp_path_factory, {"U": _solve("late", "D1", "D2", **INVEST), **TWO}, ["U"], values=[
        ("group", "g", "co2_max_annual", YEAR / 2), ("group", "g", "fee_above_co2_max_annual", 20.0)])
    assert float(got.summary["Compliance fees for realized periods (M CUR)"][0]) == pytest.approx(0.876, rel=1e-6)


def test_a_co2_limit_is_met_in_the_yearly_results(tmp_path_factory):
    """Half of the emissions are allowed, and the results show them, not a quarter: 43,800 t, and as much clean power at 100 CUR/MWh."""
    got = _results(tmp_path_factory, {"U": _solve("late", "D1", "D2", **INVEST), **TWO}, ["U"], values=[
        ("group", "g", "co2_max_annual", YEAR / 2)])
    assert got.table("CO2_d_g")["('s', 'g')"].to_list() == pytest.approx([YEAR / 2], rel=1e-6)
    assert float(got.summary["Operational costs for realized periods (M CUR)"][0]) == pytest.approx(0.438 + 4.38, rel=1e-6)


def test_a_period_that_nobody_dispatches_has_the_length_of_its_investment_solve(tmp_path_factory):
    """U holds 8 h of p1 and 2 h of p2 and realizes the investments of both, D1 the dispatch of 4 h of p1.  The new unit costs 30 CUR/kW a year
    and saves 10 CUR/MWh * 8760 h = 87.6: 10 MW from p1 on, a fixed cost of 0.3 M CUR in each period."""
    got = _results(tmp_path_factory, {"U": {**_solve({"p1": "all", "p2": "t2_t3"}), "realized_periods": api.Array([]), **_invests("p1", "p2")},
                                      "D1": _solve("early")}, ["U", "D1"], entities=NEW_UNIT["entities"], values=NEW_UNIT["values"])
    assert got.summary["Period"] == ["p1", "p2"]
    assert [float(v) for v in got.summary["Time in use in years"]] == pytest.approx([4 * HOUR, 2 * HOUR], rel=1e-6)
    assert got.table("unit_outputNode_d_ee").filter(pl.col("period") == "p1")["('s', 'new', 'e')"].to_list() == pytest.approx([YEAR], rel=1e-6)


def test_an_investment_solve_alone(tmp_path_factory):
    """Nobody dispatches p1, so its length is the 4 h of the investment solve."""
    got = _results(tmp_path_factory, {"U": {**_solve("late"), "realized_periods": api.Array([]), **INVEST}}, ["U"],
                   entities=NEW_UNIT["entities"], values=NEW_UNIT["values"])
    assert [float(v) for v in got.summary["Time in use in years"]] == pytest.approx([4 * HOUR], rel=1e-6)


def test_the_penalties_that_an_investment_solve_leaves_out(tmp_path_factory):
    """U leaves out inertia and the non-synchronous limit, so it has no penalty for them; D1 has both.  Half of the 10 MW may be
    non-synchronous and all is: 5 MW * 8760 h * 70 CUR/MWh = 3.066 M CUR.  No unit has inertia: 5000 MWs * 8760 h * 3 CUR/MWs =
    131.4 M CUR."""
    got = _results(tmp_path_factory, {"U": _solve("late", "D1", **INVEST, reduce_system_detail_method="inertia_non_synchronous"),
                                      "D1": _solve("early")}, ["U"], entities=[("group", "sys"), ("group__node", ("sys", "e"))], values=[
        *(("group", "sys", name, value) for name, value in {
            "has_non_synchronous": "yes", "non_synchronous_limit": 0.5, "penalty_non_synchronous": 70.0,
            "has_inertia": "yes", "inertia_limit": 5000.0, "penalty_inertia": 3.0}.items()),
        *(("unit__outputNode", (unit, "e"), "is_non_synchronous", "yes") for unit in ("coal", "clean"))])
    costs = got.table("annualized_costs_d_p")
    assert costs["('s', 'non-synchronous slack penalty')"].to_list() == pytest.approx([3.066], rel=1e-6)
    assert costs["('s', 'inertia slack penalty')"].to_list() == pytest.approx([131.4], rel=1e-6)
    assert float(got.summary["Penalty (slack) costs for realized periods (M CUR)"][0]) == pytest.approx(134.466, rel=1e-6)
