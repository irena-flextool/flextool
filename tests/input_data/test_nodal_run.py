"""A nodal-db file as the input of ``flextool-run``, and what the commands say that cannot take one.  The scenarios of the
stored file are no whole models: the runs here end before a solve."""

from __future__ import annotations

import importlib
import json
import logging
import os
import sys
from pathlib import Path

import pytest

from flextool.assistant.errors import ToolError
from flextool.assistant.inputs import _db
from flextool.cli import cmd_run_flextool, cmd_time_runs
from flextool.run_input import RunInput, input_address
from flextool.source_kinds import NODAL, SERVER, SQLITE
from flextool.update_flextool import FLEXTOOL_DB_VERSION, db_handle, value_list_history
from flextool.update_flextool.migrate_before_run import migrate_before_run
from tests.input_data.test_nodal_loader import PROPERTY, change

duckdb = pytest.importorskip("duckdb", minversion="2.0")


@pytest.fixture
def named(tmp_path, unpacked) -> Path:
    """The file with a name that says nothing of its kind, in a folder with spaces and other letters."""
    folder = tmp_path / "my päth #1"
    folder.mkdir()
    (folder / "a model.db").write_bytes(unpacked)
    return folder / "a model.db"


def test_the_input_of_a_run(named, monkeypatch):
    monkeypatch.chdir(named.parent)
    for given in (named, str(named), "a model.db"):
        found = RunInput.of(given)
        assert (found.address, found.kind, found.file, found.shown, found.scenario) == (
            str(given), NODAL, Path(given), str(given), None)
    url = f"sqlite:///{named}?spinedbfilter=cfg:scenario:up"
    found = RunInput.of(url)
    assert (found.address, found.kind, found.file, found.scenario) == (url, NODAL, named, "up")


@pytest.mark.parametrize("path", ["gone.duckdb", "C:\\my files\\gone.duckdb", "/a b/gone.sqlite"])
def test_a_file_that_is_not_there_is_left_to_the_reader(path):
    """It says that the file does not exist."""
    assert (RunInput.of(path).address, RunInput.of(path).kind) == (f"sqlite:///{path}", SQLITE)
    assert input_address(path) == f"sqlite:///{path}"


def test_the_address_of_spine_toolbox_is_that_of_the_database_behind_it(monkeypatch):
    behind = {"http://127.0.0.1:5": "sqlite:////a/b.sqlite?spinedbfilter=cfg:scenario:s", "http://127.0.0.1:6": "postgresql://me:secret@host/db"}
    monkeypatch.setattr(db_handle, "get_db_url_from_server", lambda url: behind.get(url, url))
    found = RunInput.of("http://127.0.0.1:5")
    assert (found.address, found.kind, found.file, found.scenario) == (behind["http://127.0.0.1:5"], SQLITE, Path("/a/b.sqlite"), "s")
    found = RunInput.of("http://127.0.0.1:6")
    assert (found.kind, found.file, found.shown) == (SERVER, None, "postgresql://me:***@host/db")


@pytest.fixture
def run(tmp_path, monkeypatch, caplog):
    """``flextool-run`` with the arguments: its exit code and what it logged."""
    monkeypatch.setattr(value_list_history, "warn_at_run_start", lambda url: pytest.fail("W-0490 is for Spine databases"))

    def _run(*arguments: object) -> tuple[object, str]:
        monkeypatch.setattr(sys, "argv", ["flextool-run", *map(str, arguments), "--work-folder", str(tmp_path / "work"),
                                          "--output-location", str(tmp_path / "results")])
        caplog.clear()
        with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
            cmd_run_flextool.main()
        return stopped.value.code, caplog.text

    return _run


def test_a_run_without_a_scenario_names_the_option_only(run, named):
    code, said = run(named)
    assert code == 1
    assert f"No scenario to run for {named}: pass --scenario-name.\n" in said


@pytest.mark.parametrize("scenario, says", [
    ("no_such", "The input database has no scenario 'no_such'."), ("empty", "No alternatives in the scenario, i.e. empty scenario.")])
def test_a_scenario_that_cannot_run_is_refused_as_in_a_spine_database(run, named, tmp_path, monkeypatch, scenario, says):
    monkeypatch.chdir(named.parent)
    code, said = run("a model.db", "--scenario-name", scenario)
    assert (code, says in said) == (1, True)
    record = json.loads((tmp_path / "results" / "output_parquet" / scenario / "_run_status.json").read_text(encoding="utf-8"))
    assert record["error"]["message"] == says
    assert (record["input"]["db_url"], record["input"]["db_version"]) == ("a model.db", FLEXTOOL_DB_VERSION)
    assert Path(record["input"]["db_path"]) == named.resolve()


def test_migrate_changes_nothing_and_says_that_there_is_no_upgrade(run, file):
    change(file, PROPERTY.format("90", "template_version"))
    before = file.read_bytes()
    code, said = run(file, "--migrate", "--scenario-name", "up")
    assert code == 1
    assert "A nodal-db file cannot be upgraded yet: convert the Spine database again." in said
    assert migrate_before_run(str(file)) is None
    assert file.read_bytes() == before and sorted(os.listdir(file.parent)) == ["case.duckdb", "results", "work"]


#: Each command that writes to its input database, or needs what only a Spine database has.
REFUSING = {
    "flextool.cli.cmd_migrate_database": ["{file}"],
    "flextool.cli.cmd_extensions": ["list", "{file}"],
    "flextool.cli.cmd_freeze_database": ["{file}", "--status"],
    "flextool.cli.cmd_repair_value_list": ["{file}"],
    "flextool.cli.cmd_reset_defaults": ["{file}"],
    "flextool.cli.cmd_flatten_storages": ["{file}"],
    "flextool.cli.cmd_read_tabular_input": ["{file}", "--tabular-file-path", "a.xlsx"],
    "flextool.cli.cmd_read_self_describing_tabular_input": ["a.xlsx", "{file}"],
    "flextool.cli.cmd_import_sensitivities": ["a.xlsm", "b.xlsm", "{file}"],
    "flextool.cli.cmd_read_matpower": ["a.m", "{file}"],
    "flextool.cli.cmd_read_old_flextool": ["a.xlsm", "{file}"],
    "flextool.calibrate._cli": ["{file}", "up", "--iterations", "2"],
    "flextool.representative_periods.preprocess": ["{file}", "up", "2", "24"],
    "flextool.representative_periods.netload_iterate": ["{file}", "up", "--n-rp", "2", "--period-length", "24", "--iterations", "2"],
}


@pytest.mark.parametrize("module, form", [
    (module, form) for module in REFUSING for form in ("{}", "sqlite:///{}")
    if "flatten" not in module or form == "{}"])        # (that command takes a file only)
def test_a_command_that_writes_to_its_database_says_what_to_use(named, monkeypatch, module, form):
    before = named.read_bytes()
    database = form.format(named)
    monkeypatch.setattr(sys, "argv", [module, *(argument.format(file=database) for argument in REFUSING[module])])
    with pytest.raises(SystemExit) as stopped:
        importlib.import_module(module).main()
    assert str(stopped.value.code).startswith(
        "a model.db is a nodal-db file. FlexTool runs the scenarios of such a file but cannot change it: "
        "use the Spine database that it was converted from.")
    assert named.read_bytes() == before and os.listdir(named.parent) == ["a model.db"]


@pytest.mark.parametrize("create", [False, True])
def test_a_tool_that_opens_it_as_a_spine_database_says_the_same(named, create):
    with pytest.raises(db_handle.DatabaseNotOpenedError, match=r"^a model\.db is a nodal-db file\. FlexTool runs"):
        db_handle.database_mapping(f"sqlite:///{named}", create=create)


def test_the_timing_runs_take_the_file_itself(named, tmp_path):
    arguments = cmd_time_runs.build_parser().parse_args(["--db", str(named), "--scenario", "up", "low_only"])
    runs = cmd_time_runs.collect_runs(arguments, tmp_path / "copies")
    assert [(one.db_url, one.scenario) for one in runs] == [(str(named.resolve()), "low_only"), (str(named.resolve()), "up")]
    assert not (tmp_path / "copies").exists()


def test_the_assistant_reads_it(file):
    """It is told what to do with a file of another version: not the upgrade of a Spine database."""
    assert sorted(_db.load_uncached(file).data.whole.scenarios) == ["down", "empty", "low_only", "up"]
    change(file, PROPERTY.format("90", "template_version"))
    with pytest.raises(ToolError, match="convert the Spine database again"):
        _db.load_uncached(file)
