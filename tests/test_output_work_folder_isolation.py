"""The results of a run come from the run itself, not from files in its work folder.

* The marginal values of investments are split by entity class (``v_dual_invest_{unit,connection,node}``) and those of a
  group limit are spread to the members of the group from the run's own data, not from ``input/*.csv``, which only a run
  with ``--csv-dump`` writes; so the dump changes no output.
* A work folder that an earlier run used (the command line run again in the same folder) is cleared of that run's
  ``output_raw/`` and hand-over files before the first solve.

The scenarios are those of ``tests/fixtures/tests.json``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from flextool.engine import run_chain_from_db
from tests._support.result_frames import read_lean_parquet
from flextool.process_outputs.write_outputs import _group_entity_invest, write_outputs
from tests._support.output_compare import diff_output_trees
from tests.engine._unit_db import FULLYEAR_ROLL_CHAIN, fullyear_roll_first_hours, make_db

OUTPUT_CONFIG = Path(__file__).parents[1] / "flextool" / "schemas" / "default_plots.yaml"


def _run_cli_like(db_url: str, scenario: str, work: Path, *, csv_dump: bool = False) -> Path:
    """Run *scenario* the way the command line does: the solves, then the outputs from the last one; returns *work*."""
    steps = run_chain_from_db(input_db_url=db_url, scenario_name=scenario, work_folder=work, warm=False, csv_dump=csv_dump)
    last = next(reversed(steps.values()))
    if csv_dump:
        last.flex_data_provider.snapshot_processed_inputs(work)
    write_outputs(scenario, output_location=str(work / "out"), subdir=scenario, output_config_path=str(OUTPUT_CONFIG),
                  write_methods=["parquet"], raw_output_dir=str(work / "output_raw"), flex_data=last.flex_data,
                  solution=last.solution, solve_name=last.solve_name, flex_data_provider=last.flex_data_provider)
    return work


@pytest.fixture(scope="module")
def fresh_run(test_db_url, tmp_path_factory):
    """``fresh_run(scenario)``: the work folder of its run in an empty folder without a dump, one run per scenario.  The
    tests only read it."""
    done: dict[str, Path] = {}

    def run(scenario: str) -> Path:
        if scenario not in done:
            done[scenario] = _run_cli_like(test_db_url, scenario, tmp_path_factory.mktemp(f"fresh_{scenario}"))
        return done[scenario]
    return run


@pytest.mark.parametrize("scenario, expected", [
    ("multi_year", {"unit": {"coal_plant"}, "connection": set(), "node": set()}),
    ("wind_battery_invest", {"unit": set(), "connection": {"battery_inverter"}, "node": {"battery"}}),
])
def test_marginal_values_of_investments_are_split_by_entity_class(fresh_run, scenario: str, expected: dict) -> None:
    """In every solve that decides an investment, the three files have the columns of the scenario's investments (the
    entities with an ``invest_method`` in the JSON), and together those of ``v_invest``."""
    raw = fresh_run(scenario) / "output_raw"
    solves = [part.name.removeprefix("v_invest__") for part in sorted(raw.glob("v_invest__*.parquet"))
              if read_lean_parquet(part).columns.size]
    assert solves
    for solve in solves:
        by_class = {cls: set(read_lean_parquet(raw / f"v_dual_invest_{cls}__{solve}").columns) for cls in expected}
        assert by_class == expected, solve
        assert set(read_lean_parquet(raw / f"v_invest__{solve}").columns) == set().union(*expected.values()), solve


def test_invest_marginal_includes_not_built_reduced_cost(fresh_run) -> None:
    """``multi_year`` builds no coal_plant in p2020: the marginal value there is the reduced cost of the investment, the
    loss per kW of building one.  Only its sign and size are derived: a loss, more than 1 CUR/kW where a kW costs 400."""
    table = read_lean_parquet(
        fresh_run("multi_year") / "out" / "output_parquet" / "multi_year" / "dual_invest_effective_unit_d_e.parquet")
    assert table.loc["p2020", ("multi_year", "coal_plant")] < -1.0


@pytest.mark.parametrize("scenario", ["5weeks_invest_fullYear_dispatch_coal_wind", "multi_year"])
def test_csv_dump_does_not_change_outputs(test_db_url, fresh_run, tmp_path, scenario: str) -> None:
    """``--csv-dump`` writes ``input/*.csv`` and ``solve_data/*.csv`` beside the outputs, which are the same without it."""
    dumped = _run_cli_like(test_db_url, scenario, tmp_path, csv_dump=True)
    assert (dumped / "input" / "process_unit.csv").is_file()
    assert diff_output_trees(fresh_run(scenario), dumped, scenario) == []


def test_group_entity_invest_comes_from_the_provider(test_db_url, tmp_path) -> None:
    """The members of the groups with an investment limit.  In ``multi_year_one_solve`` the JSON has one such group,
    ``wind_coal`` (``invest_method`` ``invest_total``), with the units coal_plant and wind_plant."""
    steps = run_chain_from_db(input_db_url=test_db_url, scenario_name="multi_year_one_solve", work_folder=tmp_path)
    members = _group_entity_invest(next(reversed(steps.values())).flex_data_provider)
    assert set(zip(members["group"], members["entity"])) == {("wind_coal", "coal_plant"), ("wind_coal", "wind_plant")}


# ---------------------------------------------------------------------------
# A work folder that an earlier run used
# ---------------------------------------------------------------------------

def test_a_used_work_folder_gives_the_outputs_of_an_empty_one(
        test_db_url, fresh_run, tmp_path_factory, tmp_path, caplog) -> None:
    """``base`` in the folder of a rolling run of another model (3 rolls of 4 h with a battery) with a dump, and with a
    hand-over file that only older versions wrote.  Left there, the parquets of the rolls would be read as earlier solves of
    ``base``."""
    url, rolls = make_db(tmp_path_factory, alt="three_rolls", values=fullyear_roll_first_hours(12.0),
                         base_chain=FULLYEAR_ROLL_CHAIN)
    run_chain_from_db(input_db_url=url, scenario_name=rolls, work_folder=tmp_path, csv_dump=True)
    raw, solve_data = tmp_path / "output_raw", tmp_path / "solve_data"
    old_solves = [f"dispatch_fullYear_roll_roll_{k}" for k in range(3)]
    mirrors = [solve_data / "p_roll_continue_state.csv", solve_data / "period_capacity.csv"]
    mirrors[1].write_text("period\nX\n", encoding="utf-8")

    def of_the_rolls() -> list[str]:
        return [solve for solve in old_solves if (raw / f"v_flow__{solve}.parquet").is_file()
                and solve in (raw / "_solve_order.txt").read_text(encoding="utf-8")]

    assert of_the_rolls() == old_solves and all(path.is_file() for path in mirrors), "the earlier run left nothing"

    with caplog.at_level(logging.INFO):
        _run_cli_like(test_db_url, "base", tmp_path)
    assert not list(raw.glob("*__dispatch_fullYear_roll*")) and of_the_rolls() == []
    assert "roll" not in (raw / "_solve_order.txt").read_text(encoding="utf-8")
    assert not any(path.exists() for path in mirrors)
    assert any("Removed" in r.message and "output_raw" in r.message for r in caplog.records)
    assert diff_output_trees(tmp_path, fresh_run("base"), "base") == []


@pytest.mark.release_only  # no CI job runs it; run at each minor release (pyproject markers)
def test_a_folder_used_by_a_nested_run_with_other_storages(test_db_url, fresh_run, tmp_path) -> None:
    """``multi_year`` after a nested full-year run whose battery and inverter it does not have: with that run's files left
    there, the outputs would name entities that this model lacks."""
    nested = "multi_fullYear_battery_nested_24h_invest_one_solve"
    run_chain_from_db(input_db_url=test_db_url, scenario_name=nested, work_folder=tmp_path, csv_dump=True)
    assert len(list((tmp_path / "output_raw").glob("v_flow__*.parquet"))) > 72
    _run_cli_like(test_db_url, "multi_year", tmp_path)
    assert diff_output_trees(tmp_path, fresh_run("multi_year"), "multi_year") == []
