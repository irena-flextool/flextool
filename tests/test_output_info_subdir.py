"""The Output-info database records each run's result folder, and its readers find the run's parquets there.

A run (``cmd_run_flextool``) given an Output-info database (its second positional argument, ``--output-db-url`` in
the docs) writes the ``scenario`` entity's ``output_location`` and, since the result folder may be named with
``--output-subdir``, ``output_subdir``.  The readers: ``db_reader.read_scenario_folders`` (scenario comparison: the
folder is the scenario's identity there), ``cmd_write_outputs`` with ``--output-locations-db-url`` (re-creating
outputs).  A record without ``output_subdir`` (a run of an earlier FlexTool, which wrote the scenario-named folder)
reads as the scenario name.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from flextool.scenario_comparison.db_reader import read_scenario_folders, recorded_output_subdir
from flextool.scenario_key import OUTPUT_SUBDIR_PARAMETER
from flextool.safe_names import UnsafeNameError
from flextool.update_flextool.db_handle import open_database_mapping

REPO = Path(__file__).resolve().parents[1]


def _output_info_db(path: Path, runs: dict[str, tuple[Path, str | None]]) -> str:
    """An Output-info database as ``cmd_run_flextool`` writes it: per scenario its own alternative, entity and
    ``output_location``; ``output_subdir`` when the tuple's second item is given."""
    from spinedb_api import import_data

    url = "sqlite:///" + path.as_posix()
    with open_database_mapping(url, create=True) as db:
        import_data(
            db,
            entity_classes=[("scenario", ())],
            parameter_definitions=[("scenario", "output_location"), ("scenario", OUTPUT_SUBDIR_PARAMETER)],
            alternatives=list(runs),
            entities=[("scenario", s) for s in runs],
            parameter_values=[("scenario", s, "output_location", str(loc), s) for s, (loc, _) in runs.items()]
            + [("scenario", s, OUTPUT_SUBDIR_PARAMETER, sub, s) for s, (_, sub) in runs.items() if sub],
        )
        db.commit_session("output info")
    return url


def test_readers_use_the_recorded_folder(tmp_path):
    """``base`` ran into ``output_parquet/base_2/`` of project A; ``old`` (no folder recorded) into ``old/``."""
    url = _output_info_db(tmp_path / "run_locations.sqlite",
                          {"base": (tmp_path / "A", "base_2"), "old": (tmp_path / "B", None)})
    assert read_scenario_folders(url) == {"base_2": str(tmp_path / "A"), "old": str(tmp_path / "B")}
    with open_database_mapping(url) as db:
        assert recorded_output_subdir(db, "base") == "base_2"
        assert recorded_output_subdir(db, "old") == "old"


def test_a_recorded_folder_that_is_no_folder_name_is_refused(tmp_path):
    url = _output_info_db(tmp_path / "run_locations.sqlite", {"base": (tmp_path, "../elsewhere")})
    with open_database_mapping(url) as db, pytest.raises(UnsafeNameError):
        recorded_output_subdir(db, "base")


def test_write_outputs_from_the_output_info_reads_the_recorded_folder(tmp_path, monkeypatch):
    """``cmd_write_outputs --output-locations-db-url`` (a Toolbox alternative filter naming ``base``) writes from
    ``output_parquet/base_2/``; before, it read ``output_parquet/base/``."""
    from spinedb_api.filters.alternative_filter import alternative_filter_config
    from spinedb_api.filters.tools import append_filter_config

    import flextool.cli.cmd_write_outputs as cwo

    url = _output_info_db(tmp_path / "run_locations.sqlite", {"base": (tmp_path / "A", "base_2")})
    calls: list[dict] = []
    monkeypatch.setattr(cwo, "write_outputs", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(cwo, "ensure_settings_db", lambda url: None)
    filtered = append_filter_config(url, alternative_filter_config(["base"]))
    monkeypatch.setattr(sys, "argv", ["write_outputs", "--output-locations-db-url", filtered,
                                      "--write-methods", "csv"])
    cwo.main()
    assert [(c["scenario_name"], c["output_location"], c["subdir"]) for c in calls] == [
        ("base", str(tmp_path / "A"), "base_2")]


@pytest.mark.solver
def test_a_run_records_its_folder(tmp_path):
    """The ``base`` scenario of ``tests.json`` run with ``--output-subdir base_7`` and an Output-info database: the
    record names ``base_7`` and the location; the comparison reader maps ``base_7`` to the location."""
    from tests.db_utils import json_to_db
    from flextool.update_flextool.db_migration import migrate_database

    db_url = json_to_db(REPO / "tests" / "fixtures" / "tests.json", tmp_path / "input.sqlite")
    migrate_database(db_url)
    info_url = "sqlite:///" + (tmp_path / "run_locations.sqlite").as_posix()
    env = dict(os.environ, FLEXTOOL_THREADS="1", PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "flextool.cli.cmd_run_flextool", db_url, info_url,
         "--scenario-name", "base", "--work-folder", str(tmp_path / "work"),
         "--output-location", str(tmp_path / "out"), "--output-subdir", "base_7", "--write-methods", "parquet"],
        capture_output=True, text=True, encoding="utf-8", cwd=str(REPO), env=env, timeout=600,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert (tmp_path / "out" / "output_parquet" / "base_7").is_dir()
    with open_database_mapping(info_url) as db:
        assert recorded_output_subdir(db, "base") == "base_7"
    assert read_scenario_folders(info_url) == {"base_7": str(tmp_path / "out")}
