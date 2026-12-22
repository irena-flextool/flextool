"""The Output-info database records each run's result folder, and its readers find the run's parquets there.

A run (``cmd_run_flextool``) given an Output-info database (its second positional argument, ``--output-db-url`` in
the docs) writes a ``scenario`` entity named after its result folder (``--output-subdir``, by default the scenario
name) with its ``output_location`` in the alternative named after the scenario (``scenario_key.recorded_runs``).  So
two runs of one scenario into two folders keep a record each, and a default run writes what earlier FlexTools wrote
(entity = alternative = scenario name).  The readers: ``db_reader.read_scenario_folders`` (scenario comparison: the
folder is the scenario's identity there), ``cmd_write_outputs`` with ``--output-locations-db-url`` (re-creating
outputs), ``cmd_open_results_db.output_locations_from_db``.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from flextool.scenario_comparison.db_reader import read_scenario_folders
from flextool.scenario_key import recorded_runs
from flextool.update_flextool.db_handle import open_database_mapping

REPO = Path(__file__).resolve().parents[1]


def _output_info_db(path: Path, runs: list[tuple[str, str, Path]]) -> str:
    """An Output-info database as ``cmd_run_flextool`` writes it: per run ``(scenario, result folder, location)``
    the entity named after the folder, its ``output_location`` in the scenario's alternative."""
    from spinedb_api import import_data

    url = "sqlite:///" + path.as_posix()
    with open_database_mapping(url, create=True) as db:
        import_data(
            db,
            entity_classes=[("scenario", ())],
            parameter_definitions=[("scenario", "output_location")],
            alternatives=sorted({scenario for scenario, _, _ in runs}),
            entities=sorted({("scenario", folder) for _, folder, _ in runs}),
            parameter_values=[("scenario", folder, "output_location", str(loc), scenario)
                              for scenario, folder, loc in runs],
        )
        db.commit_session("output info")
    return url


def test_readers_use_the_recorded_folders(tmp_path):
    """``base`` ran into ``base_2/`` of project A and into ``base_7/`` of project C; ``old`` (an earlier FlexTool's
    record: entity = alternative = scenario) into ``old/`` of B."""
    url = _output_info_db(tmp_path / "run_locations.sqlite", [
        ("base", "base_2", tmp_path / "A"), ("base", "base_7", tmp_path / "C"), ("old", "old", tmp_path / "B")])
    assert read_scenario_folders(url) == {
        "base_2": str(tmp_path / "A"), "base_7": str(tmp_path / "C"), "old": str(tmp_path / "B")}
    with open_database_mapping(url) as db:
        assert recorded_runs(db, "base") == {"base_2": str(tmp_path / "A"), "base_7": str(tmp_path / "C")}
        assert recorded_runs(db, "old") == {"old": str(tmp_path / "B")}
        assert recorded_runs(db, "nothing") == {}

    from flextool.cli.cmd_open_results_db import output_locations_from_db
    # Alternatives in name order (base, old): A, C, then B.
    assert output_locations_from_db(url) == [str(tmp_path / "A"), str(tmp_path / "C"), str(tmp_path / "B")]


def _write_outputs_calls(monkeypatch, url: str, alternatives: list[str]) -> list[dict]:
    """``cmd_write_outputs --output-locations-db-url`` through a Toolbox alternative filter; ``write_outputs`` is
    replaced by a recorder."""
    from spinedb_api.filters.alternative_filter import alternative_filter_config
    from spinedb_api.filters.tools import append_filter_config

    import flextool.cli.cmd_write_outputs as cwo

    calls: list[dict] = []
    monkeypatch.setattr(cwo, "write_outputs", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(cwo, "ensure_settings_db", lambda url: None)
    filtered = append_filter_config(url, alternative_filter_config(alternatives))
    monkeypatch.setattr(sys, "argv", ["write_outputs", "--output-locations-db-url", filtered,
                                      "--write-methods", "csv"])
    cwo.main()
    return calls


def test_write_outputs_from_the_output_info_reads_each_recorded_folder(tmp_path, monkeypatch):
    """The filter names ``base``, which ran into ``base_2/`` of A and ``base_7/`` of C: both are written; before,
    only ``output_parquet/base/`` was read."""
    url = _output_info_db(tmp_path / "run_locations.sqlite", [
        ("base", "base_2", tmp_path / "A"), ("base", "base_7", tmp_path / "C"), ("other", "other", tmp_path / "B")])
    calls = _write_outputs_calls(monkeypatch, url, ["base"])
    assert sorted((c["scenario_name"], c["output_location"], c["subdir"]) for c in calls) == [
        ("base", str(tmp_path / "A"), "base_2"), ("base", str(tmp_path / "C"), "base_7")]


def test_a_recorded_folder_that_is_no_folder_name_is_refused(tmp_path, monkeypatch):
    url = _output_info_db(tmp_path / "run_locations.sqlite", [("base", "../elsewhere", tmp_path)])
    with pytest.raises(SystemExit) as exit_info:
        _write_outputs_calls(monkeypatch, url, ["base"])
    assert exit_info.value.code == 1


@pytest.mark.solver
def test_a_run_records_its_folder(tmp_path):
    """The ``base`` scenario of ``tests.json`` run twice with one Output-info database, with ``--output-subdir
    base_7`` and without: two records, ``base_7`` and ``base``, both mapped to the location."""
    from tests.db_utils import json_to_db
    from flextool.update_flextool.db_migration import migrate_database

    db_url = json_to_db(REPO / "tests" / "fixtures" / "tests.json", tmp_path / "input.sqlite")
    migrate_database(db_url)
    info_url = "sqlite:///" + (tmp_path / "run_locations.sqlite").as_posix()
    env = dict(os.environ, FLEXTOOL_THREADS="1", PYTHONIOENCODING="utf-8")
    for subdir in (["--output-subdir", "base_7"], []):
        result = subprocess.run(
            [sys.executable, "-m", "flextool.cli.cmd_run_flextool", db_url, info_url,
             "--scenario-name", "base", "--work-folder", str(tmp_path / "work"),
             "--output-location", str(tmp_path / "out"), *subdir, "--write-methods", "parquet"],
            capture_output=True, text=True, encoding="utf-8", cwd=str(REPO), env=env, timeout=600,
        )
        assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert (tmp_path / "out" / "output_parquet" / "base_7").is_dir()
    assert (tmp_path / "out" / "output_parquet" / "base").is_dir()
    with open_database_mapping(info_url) as db:
        assert recorded_runs(db, "base") == {"base_7": str(tmp_path / "out"), "base": str(tmp_path / "out")}
    assert read_scenario_folders(info_url) == {"base_7": str(tmp_path / "out"), "base": str(tmp_path / "out")}
