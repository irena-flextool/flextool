"""A run, a comparison and the workbook imports work where nothing but spinedb-api can import pandas or pyarrow.

FlexTool requires neither (``pyproject.toml``); they are installed only as requirements of spinedb-api.  The static check in
``test_invariant_guards.py`` finds the imports and the names of polars' own conversions; this test finds the rest: a table of
theirs used without an import, or a polars function that loads one of them.

Hand values: in ``base`` the node ``west`` has a demand and no unit, so all of it is unserved in each of the 48 steps, and its price is its
``penalty_up``, 900.  The imported workbooks are the synthetic
ones of ``test_specification_excel_import`` (node ``n1``, ``inflow`` -10) and an export of the same database.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import openpyxl
import polars as pl
import pytest

from flextool.sqlite_url import sqlite_file_path
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database
from tests.db_utils import new_db, stored_values
from tests.test_specification_excel_import import _V25_TEMPLATE, _current_layout_workbook

ROOT = Path(__file__).resolve().parents[1]


def _command(module: str, *args: object) -> str:
    """The output of a command run without pandas and pyarrow."""
    done = subprocess.run([sys.executable, "-m", "tests._support.without_pandas", module, *map(str, args)], cwd=ROOT,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=300)
    assert done.returncode == 0, f"{module}:\n{done.stdout[-3000:]}\n{done.stderr[-5000:]}"
    return done.stdout


def test_the_block_blocks(tmp_path):
    """A command that imports pandas fails here, and spinedb-api still works."""
    (tmp_path / "uses_pandas.py").write_text("def main():\n    import pandas\n", encoding="utf-8")
    (tmp_path / "uses_spine.py").write_text(
        "def main():\n    from spinedb_api import Map, to_database\n    to_database(Map(['a'], [1.0]))\n", encoding="utf-8")
    codes = {}
    for name in ("uses_pandas", "uses_spine"):
        codes[name] = subprocess.run(
            [sys.executable, "-m", "tests._support.without_pandas", name], cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(tmp_path)])}).returncode
    assert codes == {"uses_pandas": 1, "uses_spine": 0}


def test_a_run_with_every_output_and_a_comparison(test_db_url, tmp_path):
    db = tmp_path / "input.sqlite"
    shutil.copyfile(sqlite_file_path(test_db_url), db)
    results = tmp_path / "results.sqlite"
    for scenario in ("base", "coal"):
        (tmp_path / scenario).mkdir()
        _command("flextool.cli.cmd_run_flextool", f"sqlite:///{db.as_posix()}", "--scenario-name", scenario,
                 "--work-folder", tmp_path / scenario, "--output-location", tmp_path, "--write-plot-data",
                 "--results-db-url", f"sqlite:///{results.as_posix()}",
                 "--write-methods", "plot", "parquet", "excel", "csv", "spinedb")
    _command("flextool.cli.cmd_scenario_results", "--parquet-base-dir", tmp_path / "output_parquet",
             "--alternatives", "base", "coal", "--plot-dir", tmp_path / "compared", "--write-to-xlsx",
             "--write-dispatch-xlsx", "--dispatch-plots", "--comparison-parquet-dir", tmp_path / "compared_parquet")

    csv = pl.read_csv(tmp_path / "output_csv" / "base" / "node_prices__dt.csv")
    assert csv["west"].to_list() == [900.0] * 48
    assert _column(tmp_path / "output_excel" / "output_base.xlsx", "node_prices__dt", "west") == pytest.approx([900.0] * 48)
    assert _column(tmp_path / "compared" / "compare_2_scens.xlsx", "node_prices__dt", "base") == pytest.approx([900.0] * 48)
    stored = stored_values(f"sqlite:///{results.as_posix()}")["node", ("west",), "price_t", "base"]
    assert list(stored.values[0].values[0].values) == pytest.approx([900.0] * 48)       # per solve, period and step
    compared = pl.read_parquet(tmp_path / "compared_parquet" / "node_prices_dt_e.parquet")
    assert compared["('base', 'west')"].to_list() == pytest.approx([900.0] * 48)
    for folder in ("output_plots/base", "output_plots/coal", "compared"):
        assert any((tmp_path / folder).glob("*.png")), folder


def _column(workbook: Path, sheet: str, heading: str) -> list[float]:
    """The numbers below the first cell of the sheet that says *heading*."""
    book = openpyxl.load_workbook(workbook, read_only=True)
    try:
        rows = list(book[sheet].iter_rows(values_only=True))
    finally:
        book.close()
    column = next(row.index(heading) for row in rows if heading in row)
    return [row[column] for row in rows if isinstance(row[column], (int, float))]


def test_a_flextool_3_workbook_is_read(tmp_path):
    db = tmp_path / "input.sqlite"
    initialize_database(str(_V25_TEMPLATE), str(db))
    book = _current_layout_workbook(tmp_path / "book.xlsx")
    _command("flextool.cli.cmd_read_tabular_input", f"sqlite:///{db.as_posix()}", "--tabular-file-path", book, "--migration-follows")
    with open_database_mapping(f"sqlite:///{db.as_posix()}") as mapping:
        values = {(pv["entity_byname"], pv["parameter_definition_name"]): pv["parsed_value"]
                  for pv in mapping.find_parameter_values(entity_class_name="node")}
    assert values[("n1",), "inflow"] == -10.0


def test_a_database_goes_to_a_workbook_and_back(tmp_path):
    source = new_db(tmp_path / "source.sqlite", alternatives=["init"], entities=[["node", "n1", None]],
                    parameter_values=[["node", "n1", "inflow", -10.0, "init"]])
    _command("flextool.cli.cmd_export_to_tabular", source, tmp_path / "book.xlsx")
    back = new_db(tmp_path / "back.sqlite")
    _command("flextool.cli.cmd_read_self_describing_tabular_input", tmp_path / "book.xlsx", back)
    assert stored_values(back)["node", ("n1",), "inflow", "init"] == -10.0
