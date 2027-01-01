"""Prices of a solve with integers: HiGHS solves it, fixes every integer at its value and solves the rest, an LP with prices, in the same model
(``engine/solve/_orchestration/_fixed_integers.py``).

**Units.**  B has the demand.  gB 20 CUR/MWh, pB 30 and cB 50, 400 MW each.  gB and pB start whole, pB with a minimum of 200 MW.  Per hour:

* 300 MW: gB alone, one more MWh costs **20**.  pB is off; its 30 is not the price.
* 410 MW: gB full, 8000.  The last 10 MW from cB cost 500; with pB at its minimum of 200, gB gives 210: 4200 + 6000 = 10 200 against 8500.  So cB: **50**.  Without the integers pB gives them: 30.
* 700 MW: gB 400, pB 300: **30**.  A start-up cost of pB makes the run dearer and leaves the price: one more MWh starts nothing."""
from __future__ import annotations

import dataclasses
import re

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.output._horizon_dump import _duals_valid
from flextool.engine.output._prices import solution_node_prices
from flextool.engine.solve._orchestration import _fixed_integers, _lp_solver
from flextool.engine.solve._orchestration._lp_solver import LpSolver, integer_values
from flextool.run_record import set_log_only_sink
from tests._support.result_files import result_files
from tests.engine._unit_db import b64, make_db, write_run_outputs
from tests.model._n_1_db import SOLVE, dc_model
from tests.model.test_whole_units import CAN_BUILD
from tests.model.test_whole_units import _model as _link_model

pytestmark = pytest.mark.solver


def _model(demand: float, *extra, integer: bool = True) -> tuple[list, list]:
    units = [["unit", u, name, b64(value)] for u, least in (("gB", 0.1), ("pB", 0.5)) for name, value in (("startup_method", "integer"), ("min_load", least))] if integer else []
    return dc_model({"ab": ("A", "B", {"existing": 100.0})}, demand, method="regular", units={"gB": 20.0, "pB": 30.0, "cB": 50.0},
                    extra=[*units, ["solve", SOLVE, "solver_mip_gap", b64(0.0)], *extra])


@pytest.fixture
def solves(monkeypatch) -> list:
    """``(outcome, cost of the integer solve, cost of the result)`` of each solve."""
    out, real = [], LpSolver.solve

    def solve(self, data, settings):
        outcome = real(self, data, dataclasses.replace(settings, keep_integer_solution=True))
        out.append((outcome, None if outcome.integer is None else outcome.integer.solution.obj, outcome.solution.obj))
        return outcome

    monkeypatch.setattr(LpSolver, "solve", solve)
    return out


def _run(tmp_path_factory, model: tuple[list, list], work=None):
    url, scenario = make_db(tmp_path_factory, alt="prices", entities=model[0], values=model[1], base_chain=["init"])
    return next(iter(run_chain_from_db(url, scenario, work_folder=work or tmp_path_factory.mktemp("w"), keep_solutions=True).values()))


def _prices(step, node: str = "B") -> list[float]:
    found = solution_node_prices(step.solution, step.flex_data, inv_scale=1.0 / step.solution.objective_scale)
    return found.filter(pl.col("n").cast(pl.String) == node)["price"].to_list()


def _no_dearer(solves: list) -> None:
    for _outcome, integer, result in solves:
        assert integer is not None and result <= integer + 1e-6 * abs(integer)


@pytest.mark.parametrize("demand, price", [(300.0, 20.0), (410.0, 50.0), (700.0, 30.0)])
def test_the_price_with_the_units_online_as_they_are(tmp_path_factory, solves, demand, price) -> None:
    step = _run(tmp_path_factory, _model(demand))
    assert _duals_valid(step.solution) and len(_prices(step)) == 2
    assert _prices(step) == pytest.approx([price] * 2, rel=1e-6)
    _no_dearer(solves)


def test_a_start_up_cost_is_not_in_the_price(tmp_path_factory, solves) -> None:
    without = _run(tmp_path_factory, _model(700.0))
    dearer = _run(tmp_path_factory, _model(700.0, ["unit", "pB", "startup_cost", b64(50.0)]))
    assert dearer.solution.obj >= without.solution.obj
    assert _prices(dearer) == pytest.approx([30.0] * 2, rel=1e-6)
    _no_dearer(solves)


def test_a_search_that_a_limit_stops_has_prices(tmp_path_factory, monkeypatch, solves) -> None:
    """HiGHS counts the time of all runs of one model together: a limit that the search has used up would end the LP at once."""
    import highspy

    real, limits = _lp_solver.solve_with_fixed_integers, []

    def again(sol, judge):
        sol.highs.setOptionValue("time_limit", 5.0)
        with monkeypatch.context() as patch:
            patch.setattr(highspy.Highs, "getRunTime", lambda _h: 7.0)
            found = real(sol, judge)
        limits.append(sol.highs.getOptionValue("time_limit")[1])
        return found

    judge = _lp_solver.classify_acceptance

    def classify(sol, **kwargs):
        found = judge(sol, **kwargs)
        return dataclasses.replace(found, near_optimal=True, limit_stopped=True, model_status="kTimeLimit", message="stopped") if any(v.integer for v in sol._vars.values()) else found

    monkeypatch.setattr(_lp_solver, "solve_with_fixed_integers", again)
    monkeypatch.setattr(_lp_solver, "classify_acceptance", classify)
    step = _run(tmp_path_factory, _model(410.0))
    assert limits == [12.0] and _prices(step) == pytest.approx([50.0] * 2, rel=1e-6)
    assert solves[0][0].acceptance.limit_stopped and solves[0][0].prices.model_status == "kOptimal"
    _no_dearer(solves)


@pytest.mark.parametrize("how", ["iteration_limit", "raises"])
def test_a_second_solve_that_fails_leaves_the_integer_result(tmp_path_factory, monkeypatch, coded_log, caplog, solves, how) -> None:
    if how == "raises":
        monkeypatch.setattr(_fixed_integers, "_freed_rows", lambda sol: 1 / 0)
    else:
        real = _fixed_integers._solve

        def solve(sol):
            sol.highs.setOptionValue("presolve", "off")
            sol.highs.setOptionValue("simplex_iteration_limit", 0)
            return real(sol)

        monkeypatch.setattr(_fixed_integers, "_solve", solve)
    work, out = tmp_path_factory.mktemp("w"), tmp_path_factory.mktemp("out")
    with result_files(True):
        step = _run(tmp_path_factory, _model(410.0), work)
    [(outcome, _integer, _cost)] = solves
    assert outcome.acceptance.model_status == "kOptimal" and outcome.prices is None and not _duals_valid(step.solution)
    # 400 x 20 + 10 x 50 in each hour.
    assert step.solution.obj / 8760.0 == pytest.approx(8500.0, rel=1e-6)
    [line] = [line for line in coded_log().splitlines() if line.startswith("Warning:") and "W-0670" in line]
    assert ("(kIterationLimit)" if how == "iteration_limit" else "(an error of the solver)") in line
    with caplog.at_level("INFO"):
        folder = write_run_outputs({step.solve_name: step}, work, "s", out)
    prices = pl.read_parquet(folder / "node_prices_dt_e.parquet")
    assert prices.select(c for c in prices.columns if "'B'" in c).to_series().null_count() == 2
    assert "has no prices (integer variables, and the solve with the integers fixed failed)" in caplog.text


def test_without_integers_there_is_one_solve(tmp_path_factory, monkeypatch, solves) -> None:
    monkeypatch.setattr(_lp_solver, "solve_with_fixed_integers", lambda *_: pytest.fail("solved again"))
    step = _run(tmp_path_factory, _model(410.0, integer=False))
    assert [(outcome.prices, outcome.integer, outcome.prices_seconds) for outcome, *_ in solves] == [(None, None, 0.0)]
    assert _prices(step) == pytest.approx([30.0] * 2, rel=1e-6)


def test_the_integers_stay_those_of_the_search_and_the_log_has_both_times(tmp_path_factory, solves) -> None:
    log: list[str] = []
    set_log_only_sink(log.append)
    try:
        step = _run(tmp_path_factory, _model(700.0))
    finally:
        set_log_only_sink(None)
    [(outcome, *_)] = solves
    result, integer = integer_values(step.solution), integer_values(outcome.integer.solution)
    assert "v_online_integer" in result and {name: frame["value"].to_list() for name, frame in result.items()} == {name: frame["value"].to_list() for name, frame in integer.items()}
    assert sum(bool(re.search(r"the integer solve took [\d.]+ s and the solve with the integers fixed, for the prices, [\d.]+ s", line)) for line in log) == 1


def test_the_co2_price(tmp_path_factory) -> None:
    """Coal at 10 CUR/MWh for 10 MW in 8 hours, whole, on from 1 MW; a clean unit at 100.  45 % of the CO2 of coal alone allows 36 MWh of it: in at least one hour coal is on and neither at its
    minimum nor full, or two hours share, so a tonne less costs 100 - 10 = 90 and a tonne more saves as much."""
    from tests.engine.test_rolling_timeset_weights import HALF
    from tests.process_outputs.test_no_duals import CO2, _cells, _outputs

    limit = {**CO2, "values": [(*value[:3], 0.9 * HALF if value[2] == "co2_max_annual" else value[3]) for value in CO2["values"]]}
    folder, _, _ = _outputs(tmp_path_factory, a={}, b={}, model=limit, integer=True)
    assert _cells(folder, "co2_price_annual_d_g", "g") == pytest.approx([90.0], rel=1e-6)


def test_a_whole_line_has_no_marginal_value_yet_and_a_linear_one_has(tmp_path_factory) -> None:
    """A link of 50 MW units from A (20 CUR/MWh) to B (50), 130 MW at B, 1000 CUR an hour and unit: 3 or 2 units are built.  The value of more of it is in the dual of the row that makes it whole,
    which the table does not read: the cell is empty, never 0.  Of any size the link is built until it is worth 0."""
    found = {}
    for integer in (True, False):
        work, out = tmp_path_factory.mktemp("w"), tmp_path_factory.mktemp("out")
        with result_files(True):
            step = _run(tmp_path_factory, _link_model(CAN_BUILD, 130.0, integer=integer), work)
        folder = write_run_outputs({step.solve_name: step}, work, "s", out)
        table = pl.read_parquet(folder / "dual_invest_effective_connection_d_e.parquet")
        found[integer] = table.select(c for c in table.columns if "'link'" in c).to_series().to_list()
        assert _duals_valid(step.solution)
    assert found == {True: [None], False: [pytest.approx(0.0, abs=1e-6)]}
