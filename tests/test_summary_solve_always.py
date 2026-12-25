"""Every run writes ``summary_solve.csv`` into ``output_csv/<scenario>/``, whatever the write methods.

A run of ``coal`` (``tests/fixtures/tests.json``) with ``--write-methods parquet`` (CSV output off):

* ``output_csv/coal/`` holds ``summary_solve.csv`` and the run's ``timings.csv`` (written by every run before this
  change) and no other file: none of the CSV tables, ``units.csv`` or ``datapackage.json``.
* The summary's solve block has one row, the scenario's one solve ``y2020_2day_dispatch``; its period block is
  ``Period,p2020`` with the time in use 2 days of 24 one-hour steps: 48 / 8760 = 0.00547945205479 years.
* A later CSV write from the parquet results (the window's **Gen.**, ``read_parquet_dir``) keeps the summary
  (it cannot make it again), lists it in ``units.csv``, and writes the tables beside it.
* The window counts the folder as holding Scenario csvs only after that write.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

OUTPUT_CONFIG = Path(__file__).resolve().parents[1] / "flextool" / "schemas" / "default_plots.yaml"


@pytest.fixture(scope="module")
def run_without_csv(test_db_url, test_solver_config_dir, tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("summary_always")
    result = subprocess.run(
        [sys.executable, "-m", "flextool.cli.cmd_run_flextool", test_db_url, "--scenario-name", "coal",
         "--solver-config-dir", str(test_solver_config_dir), "--work-folder", str(folder / "work"),
         "--output-location", str(folder / "out"), "--write-methods", "parquet", "--threads", "1"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=folder, timeout=600,
        env=dict(os.environ, PYTHONIOENCODING="utf-8"),
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    return folder / "out"


def test_a_run_without_csv_output_writes_only_the_summary(run_without_csv: Path) -> None:
    csv_dir = run_without_csv / "output_csv" / "coal"
    assert sorted(p.name for p in csv_dir.iterdir()) == ["summary_solve.csv", "timings.csv"]
    lines = (csv_dir / "summary_solve.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith('"Diagnostic results from all solves. Output at (UTC): ')
    head = lines.index('"Solve","Objective","Total cost from solver, includes all penalty costs"')
    solves = [line.split(",")[0] for line in lines[head + 1:] if not line.startswith('"')][:1]
    assert solves == ["y2020_2day_dispatch"]
    assert lines[head + 2].startswith('"Total cost (calculated) full horizon (M CUR)"')   # one solve row only
    period = lines.index("Period,p2020")
    assert lines[period + 1] == f'"Time in use in years",{48 / 8760:.12g}'


def test_a_later_csv_write_keeps_the_summary(run_without_csv: Path) -> None:
    from flextool.gui.data_models import ProjectSettings
    from flextool.gui.scenario_lists import ExecutedScenarioManager
    from flextool.process_outputs.write_outputs import write_outputs

    csv_dir = run_without_csv / "output_csv" / "coal"
    summary = (csv_dir / "summary_solve.csv").read_bytes()
    settings = ProjectSettings()
    settings.bare_output_owners = {"coal": 1}   # the folder output_csv/coal is source 1's
    manager = ExecutedScenarioManager(run_without_csv, settings)
    assert manager.check_outputs([(1, "coal")])["1|coal"]["has_csvs"] is False

    write_outputs("coal", output_location=str(run_without_csv), subdir="coal",
                  output_config_path=str(OUTPUT_CONFIG), read_parquet_dir=True, write_methods=["csv"])

    names = {p.name for p in csv_dir.iterdir()}
    assert {"summary_solve.csv", "timings.csv", "units.csv", "datapackage.json"} <= names
    assert len(names) > 4
    assert (csv_dir / "summary_solve.csv").read_bytes() == summary
    with open(csv_dir / "units.csv", encoding="utf-8", newline="") as f:
        assert "summary_solve.csv" in {row["file"] for row in csv.DictReader(f)}
    assert manager.check_outputs([(1, "coal")])["1|coal"]["has_csvs"] is True
