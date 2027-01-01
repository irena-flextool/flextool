"""A run whose input another program is using waits for it, says after a while what it waits for, and ends with a message that
names the file.  So does each other opening of a database on the way to the solves."""

from __future__ import annotations

import logging
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing

import pytest

from flextool.cli import cmd_run_flextool
from flextool.engine.solve._orchestration import _entry
from flextool.input_data import _when_free
from flextool.process_outputs import _output_settings
from flextool.update_flextool.initialize_database import initialize_database
from flextool._resources import package_data_path
from tests.db_utils import new_db
from tests.input_data.test_load_when_free import _locked, _wait_told
from tests.input_data.test_nodal_loader import _WRITER

WAIT = 0.3


@pytest.fixture(autouse=True)
def short_wait(monkeypatch):
    monkeypatch.setattr(_when_free, "SAY_AFTER", 0.1)
    monkeypatch.setattr(_entry, "LONGEST_WAIT", WAIT)
    monkeypatch.setattr(_output_settings, "LONGEST_WAIT", WAIT)


def _run(tmp_path, monkeypatch, caplog, file, *more) -> tuple[object, list[str], str]:
    """``flextool-run`` of the scenario ``s``: its exit code, what was said of the wait, and the whole log."""
    monkeypatch.setattr(sys, "argv", ["flextool-run", str(file), "--scenario-name", "s", "--work-folder", str(tmp_path / "work"),
                                      "--output-location", str(tmp_path / "results"), *more])
    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
        cmd_run_flextool.main()
    return stopped.value.code, _wait_told(caplog.records), caplog.text


def _said(file) -> list[str]:
    return [f"Waiting for {file}: another program is using it (at most {WAIT:g} s)."]


def _ends(file) -> str:
    return f"{file.name} is in use by another program (waited {WAIT:g} s): close it, or let it finish, and run the step again."


@pytest.fixture
def spine(tmp_path):
    new_db(tmp_path / "in.sqlite", alternatives=["base"], scenarios=[("s", True)], scenario_alternatives=[("s", "base")])
    return tmp_path / "in.sqlite"


def test_a_run_names_the_spine_database_that_it_waits_for(tmp_path, monkeypatch, caplog, spine):
    with closing(_locked(spine)):
        code, waited, log = _run(tmp_path, monkeypatch, caplog, spine)
    assert (code, waited) == (1, _said(spine)) and _ends(spine) in log


def test_a_run_names_the_nodal_db_file_that_it_waits_for(tmp_path, monkeypatch, caplog, file):
    pytest.importorskip("duckdb", minversion="2.0")
    with subprocess.Popen([sys.executable, "-c", _WRITER, str(file)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          encoding="utf-8") as other:
        assert other.stdout.readline() == "open\n"
        code, waited, log = _run(tmp_path, monkeypatch, caplog, file)
        other.stdin.close()
    assert (code, waited) == (1, _said(file)) and _ends(file) in log


def test_a_run_goes_on_when_the_database_is_free_and_says_nothing_of_a_free_one(tmp_path, monkeypatch, caplog, spine):
    """The database has no model, which is the error of a run that has read it."""
    monkeypatch.setattr(_entry, "LONGEST_WAIT", 60.0)
    with closing(_locked(spine)) as other:
        release = threading.Timer(1.0, other.execute, ["ROLLBACK"])
        release.start()
        code, waited, log = _run(tmp_path, monkeypatch, caplog, spine)
        release.join()
    assert (code, len(waited)) == (1, 1) and "in use by another program" not in log
    caplog.clear()
    assert _run(tmp_path, monkeypatch, caplog, spine)[:2] == (1, [])


def test_a_run_names_the_settings_database_that_it_waits_for(tmp_path, monkeypatch, caplog, spine):
    settings = tmp_path / "my settings.sqlite"
    initialize_database(str(package_data_path("schemas/output_settings_template.json")), str(settings))
    with closing(_locked(settings)):
        code, waited, log = _run(tmp_path, monkeypatch, caplog, spine, "--settings-db-url", str(settings))
    assert (code, waited) == (1, _said(settings)) and _ends(settings) in log


def test_a_lock_that_is_only_read_by_others_does_not_make_a_run_wait(tmp_path, monkeypatch, caplog, spine):
    """A program that has begun to write, and has not come to its commit, lets others read."""
    with closing(sqlite3.connect(spine, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        assert _run(tmp_path, monkeypatch, caplog, spine)[:2] == (1, [])
