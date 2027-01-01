"""A solve without prices has empty cells in every result, never 0, and the log says so (``process_outputs._no_duals``).  Here: with integer variables, where the solve with the integers
fixed, which has the prices (``tests/engine/test_prices_after_integers.py``), fails.

The toy of ``tests/engine/test_rolling_timeset_weights``, 8 steps of 1 h with equal weights and 10 MW of demand at e: coal at 10 CUR/MWh, a clean unit at 100.
Solve A holds t1-t8 and decides the investments, solve B holds t5-t8 again and realizes them, so A keeps t1-t4.

* Linear: coal sets the price of 10 in every step.  1 kW of the free unit ``new`` saves 8760 h x 10 / 1000 = 87.6 CUR of coal a year and costs 100, so one kW
  more is worth -12.4.
* With integer start-ups A has neither.  B without the integers (``reduce_unit_detail_method``) is an LP: 10.
* Half of the CO2 of coal allowed, in B an LP: a tonne less costs 100 - 10 = 90, and that is the price of the period; the hours of A have none (as 0 they would halve it).
* A line of the demand node with ``exclusive_mip`` has an integer variable in each roll: no price anywhere.
"""
from __future__ import annotations

import logging

import openpyxl
import polars as pl
import pytest
import spinedb_api as api

from flextool.engine import run_chain_from_db
from flextool.engine.solve._orchestration import _fixed_integers
from flextool.process_outputs._no_duals import MARKER, log_solves_without_duals
from flextool.process_outputs.roll_store import StoredRolls
from flextool.scenario_comparison.plan_union import union_raw_data
from flextool.update_flextool.db_handle import open_database_mapping
from tests.engine._unit_db import write_run_outputs
from tests.engine.test_rolling_timeset_weights import HALF, ROLLS, _map, _run

pytestmark = pytest.mark.solver

STEPS = [f"t{i}" for i in range(1, 9)]
INTEGER = [("unit", "coal", "startup_method", "integer"), ("unit", "coal", "min_load", 0.1)]
INVESTS = {"invest_periods": api.Array(["p1"]), "realized_invest_periods": api.Array(["p1"])}
NEW = {"entities": [("unit", "new"), ("unit__outputNode", ("new", "e"))],
       "values": [("unit", "new", name, value) for name, value in {
           "invest_method": "invest_no_limit", "efficiency": 1.0, "fixed_cost": 100.0, "lifetime_technical": 20.0, "virtual_unitsize": 1.0,
           "discount_rate": 0.05}.items()]}
CO2 = {"entities": [("group", "g"), ("group__node", ("g", "mine"))],
       "values": [("group", "g", "co2_method", "annual"), ("group", "g", "co2_max_annual", HALF)]}


def _outputs(tmp_path_factory, *, a: dict, b: dict, model: dict, integer: bool):
    """The parquet folder of the two solves, their raw results and the folder of all outputs."""
    solves = {"A": a, "B": {"period_timeset": _map({"p1": "late"}, "period"), **b}}
    url = _run(tmp_path_factory, first=2.0, solves=solves, timesets={"late": ("t5", 4, None)}, just_db=True, entities=model["entities"],
               values=[*model["values"], *(INTEGER if integer else [])])
    work, out = tmp_path_factory.mktemp("work"), tmp_path_factory.mktemp("out")
    steps = run_chain_from_db(url, "s", work_folder=work, keep_solutions=True)
    folder = write_run_outputs(steps, work, "s", out, write_methods=("parquet", "csv", "excel", "spinedb", "plot"),
                               results_db_url="sqlite:///" + (out / "results.sqlite").as_posix())
    return folder, work, out


@pytest.fixture(scope="module", autouse=True)
def no_second_solve():
    def fails(_sol):
        raise RuntimeError("no solution")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_fixed_integers, "_solve", fails)
        yield


@pytest.fixture(scope="module")
def runs(tmp_path_factory, no_second_solve) -> dict:
    """The investment with and without integers in solve A."""
    lp = {"reduce_unit_detail_method": "integers"}
    return {name: _outputs(tmp_path_factory, a=INVESTS, b=lp, model=NEW, integer=name == "integer") for name in ("linear", "integer")}


def _cells(folder, table: str, *column: str) -> list:
    return pl.read_parquet(folder / f"{table}.parquet")[str(("s", *column))].to_list()


def test_prices_and_marginal_values_of_a_solve_with_integers_are_empty(runs) -> None:
    linear, integer = runs["linear"][0], runs["integer"][0]
    assert _cells(linear, "node_prices_dt_e", "e") == pytest.approx([10.0] * 8, rel=1e-6)
    assert _cells(linear, "dual_invest_effective_unit_d_e", "new") == pytest.approx([-12.4], rel=1e-6)
    assert _cells(integer, "node_prices_dt_e", "e") == [None] * 4 + [pytest.approx(10.0, rel=1e-6)] * 4
    assert _cells(integer, "dual_invest_effective_unit_d_e", "new") == [None]


def test_the_files_have_no_number_for_a_price_that_is_not_known(runs) -> None:
    _, _, out = runs["integer"]
    rows = next(out.rglob("node_prices__dt.csv")).read_text(encoding="utf-8").splitlines()
    assert rows[1:] == [f"A,p1,t{i}," for i in range(1, 5)] + [f"B,p1,t{i},10" for i in range(5, 9)]
    sheet = openpyxl.load_workbook(next(out.rglob("*.xlsx")))["node_prices__dt"]
    assert [row[3] for row in sheet.iter_rows(min_row=2, max_row=9, values_only=True)] == [None] * 4 + [pytest.approx(10.0)] * 4
    with open_database_mapping("sqlite:///" + (out / "results.sqlite").as_posix()) as db:
        (price,) = db.find_parameter_values(parameter_definition_name="price_t")
        assert not db.find_parameter_values(parameter_definition_name="invest_marginal")
        of_solve = price["parsed_value"]
        assert list(of_solve.indexes) == ["B"]
        (steps,) = of_solve.values[0].values
        assert list(steps.indexes) == STEPS[4:] and list(steps.values) == pytest.approx([10.0] * 4)


def test_every_raw_dual_of_the_solve_is_empty(runs) -> None:
    """Also those that no table of this model shows: a writer of duals that does not know of the rule would give a number here."""
    store = StoredRolls(runs["integer"][1] / "output_raw")
    names = [name for name in ("v_dual_node_balance", "v_dual_invest_unit", "v_dual_reserve__upDown__group__period__t", "v_dual_co2_max_annual",
                               "v_dual_maxInvest_units", "v_dual_minInvest_total") if "A" in store.solves_with(name)]
    assert len(names) == 6 and store.solves_with(MARKER) == ["A"]
    of_a = {name: store.table(name, empty_cells=True).where(rows=pl.col("solve") == "A").values for name in names}
    assert of_a["v_dual_node_balance"].width and of_a["v_dual_invest_unit"].width
    assert {name: sum(column.count() for column in cells.iter_columns()) for name, cells in of_a.items()} == dict.fromkeys(names, 0)


def test_a_comparison_keeps_the_empty_prices(runs) -> None:
    table = union_raw_data({name: folder for name, (folder, _, _) in runs.items()}, "node_prices_dt_e")
    prices = {scenario: line.tolist() for (scenario, _), line in zip(table.columns.rows(), table.values, strict=True)}
    assert prices["linear"] == pytest.approx([10.0] * 8) and prices["integer"] == pytest.approx([float("nan")] * 4 + [10.0] * 4, nan_ok=True)


def test_the_co2_price_of_a_period_is_that_of_the_solves_with_prices(tmp_path_factory) -> None:
    folder, _, _ = _outputs(tmp_path_factory, a={}, b={"reduce_unit_detail_method": "integers"}, model=CO2, integer=True)
    assert _cells(folder, "co2_price_annual_d_g", "g") == pytest.approx([90.0], rel=1e-6)


def test_a_link_with_an_integer_direction_has_no_prices_and_the_log_says_so_once(tmp_path_factory, caplog) -> None:
    link = {"entities": [("node", "far"), ("connection", "link"), ("connection__node__node", ("link", "e", "far"))],
            "values": [("node", "far", "node_type", "balance"), ("node", "far", "inflow", -9.0), ("connection", "link", "existing", 50.0),
                       ("node", "far", "penalty_up", 10_000.0), ("node", "far", "penalty_down", 10_000.0),
                       ("connection", "link", "transfer_method", "exclusive_mip"), ("connection", "link", "efficiency", 0.9)]}
    work, out = tmp_path_factory.mktemp("work"), tmp_path_factory.mktemp("out")
    url = _run(tmp_path_factory, first=2.0, solve=ROLLS, just_db=True, **link)
    steps = run_chain_from_db(url, "s", work_folder=work, keep_solutions=True)
    with caplog.at_level(logging.INFO):
        folder = write_run_outputs(steps, work, "s", out)
    assert len(steps) == 2
    for node in ("e", "far"):
        assert _cells(folder, "node_prices_dt_e", node) == [None] * 8
    # 10 MW of demand and 9 / 0.9 through the link: the dispatch itself is there.
    assert _cells(folder, "unit_outputNode_dt_ee", "coal", "e") == pytest.approx([20.0] * 8, rel=1e-6)
    assert [record.getMessage() for record in caplog.records if "has no prices" in record.getMessage()] == [
        "Solve 's1' has no prices (integer variables, and the solve with the integers fixed failed): empty in the results."]


def test_the_log_line_of_a_solve_whose_rolls_differ(caplog) -> None:
    class Rolls:
        solves = ["plan", "day_roll_0", "day_roll_1", "day_roll_2", "late"]

        def solves_with(self, name: str) -> list:
            return ["day_roll_0", "day_roll_2", "late"] if name == MARKER else []

        def reports(self, name: str) -> list:
            return [pl.DataFrame({"why": [why]}) for why in ("integer variables", "integer variables", "none from the solver")]

    with caplog.at_level(logging.INFO):
        log_solves_without_duals(Rolls())
    assert [record.getMessage() for record in caplog.records] == [
        "Solve 'day' has no prices in 2 of its 3 rolls (integer variables): empty in the results.",
        "Solve 'late' has no prices (none from the solver): empty in the results."]
