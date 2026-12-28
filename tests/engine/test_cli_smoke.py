"""CLI subprocess smoke tests: the default run path, ``--csv-dump`` and the group flows of a run's outputs.

A Benders run from the command line is in ``test_benders_final_solve.py``; the options that a run hands to the engine
(``--highs-threads`` and the others) are in ``test_cli_run_options.py``.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import new_db

pytestmark = pytest.mark.platform


FLEXTOOL_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# End-to-end: the default CLI invocation drives the native cascade against
# ``work_base``.
# ---------------------------------------------------------------------------


@pytest.fixture
def work_base_db_with_scenario(tmp_path, scenario_workdir):
    """Provide the path to ``work_base/tests.sqlite`` plus the first
    scenario name discovered in it.  Skips when the fixture isn't on
    disk (e.g. in a sparse checkout).
    """
    sqlite = scenario_workdir("base") / "tests.sqlite"
    with open_database_mapping("sqlite:///" + str(sqlite)) as db:
        scenarios = sorted(s.name for s in db.query(db.scenario_sq).all())
    return sqlite, scenarios[0]


def test_cli_subprocess_e2e(work_base_db_with_scenario, tmp_path) -> None:
    """``cmd_run_flextool`` runs end-to-end and produces the canonical
    user-facing ``output_parquet/<scenario>/`` tree.

    ``output_raw/`` is engine-internal scaffolding that
    ``write_outputs`` consumes; without ``--csv-dump`` the CLI deletes
    it on a successful run, so the user-visible contract is the
    canonical output tree under ``--output-location``.
    """
    sqlite, scenario = work_base_db_with_scenario
    work_folder = tmp_path / "work"
    work_folder.mkdir()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "flextool.cli.cmd_run_flextool",
            f"sqlite:///{sqlite}",
            "--scenario-name", scenario,
            "--work-folder", str(work_folder),
            "--write-methods", "csv", "parquet",
            "--output-location", str(tmp_path),
        ],
        capture_output=True,
        text=True,
        cwd=str(FLEXTOOL_ROOT),
        timeout=300,
    )

    assert result.returncode == 0, (
        f"CLI failed (rc={result.returncode}):\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    output_parquet = tmp_path / "output_parquet" / scenario
    assert output_parquet.exists() and output_parquet.is_dir(), (
        f"canonical output_parquet/<scenario>/ missing: {output_parquet}"
    )
    parquets = list(output_parquet.glob("*.parquet"))
    assert parquets, (
        f"expected at least one .parquet under {output_parquet}"
    )
    # output_raw/ is engine-internal; without --csv-dump it must be
    # cleaned up on a successful run.
    output_raw = work_folder / "output_raw"
    assert not output_raw.exists(), (
        f"output_raw/ should be deleted without --csv-dump but still "
        f"exists at {output_raw}"
    )


def test_cli_csv_dump_keeps_output_raw(
    work_base_db_with_scenario, tmp_path,
) -> None:
    """With ``--csv-dump`` the engine-internal ``output_raw/`` survives
    the run alongside the canonical output tree, for debug inspection.
    """
    sqlite, scenario = work_base_db_with_scenario
    work_folder = tmp_path / "work"
    work_folder.mkdir()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "flextool.cli.cmd_run_flextool",
            f"sqlite:///{sqlite}",
            "--scenario-name", scenario,
            "--work-folder", str(work_folder),
            "--write-methods", "csv", "parquet",
            "--output-location", str(tmp_path),
            "--csv-dump",
        ],
        capture_output=True,
        text=True,
        cwd=str(FLEXTOOL_ROOT),
        timeout=300,
    )

    assert result.returncode == 0, (
        f"CLI failed (rc={result.returncode}):\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    output_parquet = tmp_path / "output_parquet" / scenario
    assert output_parquet.exists() and any(output_parquet.glob("*.parquet")), (
        f"canonical output_parquet/<scenario>/ missing under "
        f"--csv-dump: {output_parquet}"
    )
    output_raw = work_folder / "output_raw"
    assert output_raw.exists() and any(output_raw.iterdir()), (
        f"output_raw/ should survive --csv-dump but is missing/empty: "
        f"{output_raw}"
    )
    assert list(output_raw.glob("v_flow__*.parquet")), "the results of the solve are a file per table"


@pytest.mark.parametrize("csv_dump, of, says", [
    (False, "this run", True), (True, "this run", False), (False, "another run", False), (False, "no run", False)])
def test_a_run_that_did_not_finish_says_how_to_look_at_its_results(tmp_path, monkeypatch, caplog, csv_dump, of, says) -> None:
    """Without ``--csv-dump`` the finished solves are in one file that only FlexTool reads: one line names it and the
    option.  Nothing with the option (the files are there), when no solve finished, or when the file is of another run: an
    earlier one, or one that took over the folder and stopped this one."""
    import polars as pl

    from flextool.cli.cmd_run_flextool import _say_how_to_look_at_raw_results
    from flextool.process_outputs import roll_store

    if of != "no run":
        store = roll_store.RollStore(tmp_path / "output_raw")
        block = store.begin("s1")
        block.report("r", pl.DataFrame({"x": [1]}))
        store.finish(block)
    if of == "another run":
        monkeypatch.setattr(roll_store, "_RUNS", {"this run"})      # the other run has a process of its own
    with caplog.at_level("INFO"):
        _say_how_to_look_at_raw_results(tmp_path, csv_dump=csv_dump)
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == int(says)
    assert all("rolls.arrows" in line and "repeat the run with --csv-dump" in line for line in lines)


# ---------------------------------------------------------------------------
# Group-flow output wiring — the production CLI must populate the group-flow
# column families in ``group_flows__dt.csv``.  Regression lock for the
# provider-wiring bug (cmd_run_flextool called write_outputs without
# flex_data_provider → single-solve backfill got no provider → group sets
# stayed empty → from_unitGroup / from_connectionGroup columns vanished).
# ---------------------------------------------------------------------------


TESTS_JSON_FIXTURE = FLEXTOOL_ROOT / "tests" / "fixtures" / "tests.json"
GROUP_SCENARIO = "aggregate_outputs_network_coal_wind_chp"


@pytest.fixture
def group_scenario_db(tmp_path):
    """Materialise ``tests.json`` (which carries the
    ``aggregate_outputs_network_coal_wind_chp`` group scenario) into a
    fresh SQLite and return ``(db_url, scenario_name)``.

    Per repo rule we build the DB from JSON/schema — never read a
    checked-in ``.sqlite``.
    """

    db_url = new_db(tmp_path / "group_scenario.sqlite", TESTS_JSON_FIXTURE)
    return db_url, GROUP_SCENARIO


def _group_flows_family_levels(csv_path: Path) -> set[str]:
    """Return the set of column-family names from ``group_flows__dt.csv``.

    The CSV has a 3-row MultiIndex header (group / family / detail).  The
    family names live on the *second* header row (``level_1``); read it
    raw so we don't depend on pandas' MultiIndex parsing of duplicate
    group names.
    """
    with open(csv_path, "r", encoding="utf-8") as fh:
        fh.readline()  # group level (row 0)
        family_row = fh.readline().rstrip("\n")  # family level (row 1)
    # Drop the three leading index columns (solve, period, time) which the
    # family row backfills with ``Unnamed: *_level_1`` placeholders.
    cells = family_row.split(",")[3:]
    return {c for c in cells if c and not c.startswith("Unnamed:")}


def test_cli_group_flows_columns_present(group_scenario_db, tmp_path) -> None:
    """``cmd_run_flextool`` on the group scenario must emit
    ``group_flows__dt.csv`` *with* the group-flow column families.

    The production CLI path (``write_outputs`` driven from
    ``cmd_run_flextool``) must forward the live ``flex_data_provider`` so
    the single-solve ``_backfill_group_indicator_sets`` can populate the
    ``nodeGroupDispatch*`` / ``*Indicators`` sets.  Without that, the
    ``from_unitGroup`` / ``from_connectionGroup`` / ``from_unit`` /
    ``to_connectionGroup`` families silently disappear from
    ``group_flows__dt.csv`` (only slack / inflow / internal_losses
    survive).  This asserts they are present — the regression lock.
    """
    db_url, scenario = group_scenario_db
    work_folder = tmp_path / "work"
    work_folder.mkdir()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "flextool.cli.cmd_run_flextool",
            db_url,
            "--scenario-name", scenario,
            "--work-folder", str(work_folder),
            "--write-methods", "csv",
            "--output-location", str(tmp_path),
        ],
        capture_output=True,
        text=True,
        cwd=str(FLEXTOOL_ROOT),
        timeout=600,
    )

    assert result.returncode == 0, (
        f"CLI failed (rc={result.returncode}):\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    csv_path = tmp_path / "output_csv" / scenario / "group_flows__dt.csv"
    assert csv_path.exists(), (
        f"group_flows__dt.csv missing under {csv_path.parent}:\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    families = _group_flows_family_levels(csv_path)
    missing = {"from_unitGroup", "from_connectionGroup"} - families
    assert not missing, (
        f"group_flows__dt.csv is missing the group-flow column "
        f"families {sorted(missing)} (the provider-wiring bug).  "
        f"families present: {sorted(families)}\n"
        f"CLI stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_backfill_group_indicator_sets_requires_provider(tmp_path) -> None:
    """STRICT contract lock: on the in-memory output path a Provider is
    REQUIRED.  ``_backfill_group_indicator_sets`` must RAISE on
    ``provider=None`` (a wiring bug), while an explicit *empty* Provider
    (a group-less in-memory run) must be tolerated → no raise, empty sets.
    """
    from types import SimpleNamespace

    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.process_outputs.write_outputs import (
        _backfill_group_indicator_sets,
    )

    # Missing Provider → wiring bug → raise.
    s = SimpleNamespace()
    with pytest.raises(ValueError, match="Provider is REQUIRED"):
        _backfill_group_indicator_sets(s, str(tmp_path), provider=None)

    # Empty Provider (no group keys) → tolerated, sets stay untouched.
    s2 = SimpleNamespace()
    _backfill_group_indicator_sets(s2, str(tmp_path), provider=FlexDataProvider())
    assert not hasattr(s2, "nodeGroupDispatch")
