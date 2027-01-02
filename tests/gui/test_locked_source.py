"""An input source that another program has locked for a moment, through the window: what is in it is "not known now".

Project ``P``: ``a.sqlite`` (source 1, scenarios s1 and s2) and ``c.sqlite`` (source 2, u1 and u2), with the ticks 1|s1 and
2|u1 and the order u2, u1, s1.  An exclusive SQLite lock on ``c.sqlite`` is the other program.  Expected by hand: the ticks
and the order of source 2 stay in ``settings.yaml`` whatever is clicked meanwhile; its row shows ▶, never ✓, until the
2-second check of the window has read it, which needs no *Refresh*; and nothing waits longer than the one short wait.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_locked_source.py --run-gui -n 1
"""
from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from spinedb_api import Array

from flextool.gui import input_facts
from flextool.gui.check_tree import CHECK_OFF, CHECK_ON
from flextool.gui.db_version_check import _upgrade_locked
from flextool.gui.dialogs import calibrate_dialog
from flextool.gui.settings_io import load_project_settings
from flextool.update_flextool import FLEXTOOL_DB_VERSION, frozen, other_programs
from flextool.update_flextool.frozen import lock_wait, locked_ro
from flextool.update_flextool.other_programs import OtherPrograms
from tests.db_utils import leave_unfinished_commit, new_db
from tests.gui.test_gui_messages import _set_version
from tests.gui.window_kit import boxes, click_row, column, make_database, make_project, press, row

pytestmark = pytest.mark.gui

A, C = "input_sources/a.sqlite", "input_sources/c.sqlite"
TICKS = ["1|s1", "2|u1"]
ORDER = ["2|u2", "2|u1", "1|s1"]


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as con:
        con.execute("BEGIN EXCLUSIVE")
        yield
        con.execute("ROLLBACK")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return make_project(tmp_path, sources={"a.sqlite": ["s1", "s2"], "c.sqlite": ["u1", "u2"]},
                        checked_available_scenarios=TICKS, scenario_order=ORDER, bare_output_owners={"u1": 2},
                        input_source_numbers={A: 1, C: 2})


def _waits_of_the_window(patch: pytest.MonkeyPatch, name: str) -> list[float]:
    """The seconds that SQLite may wait for a lock in each connection that the window's own thread opens to the database *name*."""
    waits: list[float] = []
    connect = sqlite3.connect

    def noting(database, timeout=5.0, *args, **kwargs):
        if name in str(database) and threading.current_thread() is threading.main_thread():
            waits.append(timeout)
        return connect(database, timeout, *args, **kwargs)

    patch.setattr(sqlite3, "connect", noting)
    patch.setattr(sqlite3.dbapi2, "connect", noting)         # (the one that Spine's library uses)
    return waits


def _status(window, source: str) -> str:
    return window.input_sources_tree.set(source, "status")


def _saved(project: Path) -> tuple[set[str], list[str]]:
    settings = load_project_settings(project)
    return set(settings.checked_available_scenarios), [key for key in settings.scenario_order if key.startswith("2|")]


def test_a_source_locked_when_the_project_opens_keeps_its_settings_and_is_read_when_it_is_free(
        open_window, project: Path, monkeypatch) -> None:
    window = open_window()
    with _locked(project / C):
        with monkeypatch.context() as patch:
            waits = _waits_of_the_window(patch, "c.sqlite")
            window._switch_project("P")
            window.update()
        assert waits and sum(waits) < 4        # (12.6 s with a wait of 5 s in each probe)
        assert (_status(window, A), _status(window, C)) == ("✓", "▶")
        assert sorted(column(window.available_tree, "scenario_name")) == ["s1", "s2"]
        assert _saved(project) == ({"1|s1", "2|u1"}, ["2|u2", "2|u1"])
        assert load_project_settings(project).bare_output_owners == {"u1": 2}
        click_row(window.available_tree, row(window.available_tree, "s2"), "check")
        assert _saved(project) == ({"1|s1", "1|s2", "2|u1"}, ["2|u2", "2|u1"])
        window._check_lock_files()
        assert _status(window, C) == "▶"
    window._check_lock_files()
    tree = window.available_tree
    assert _status(window, C) == "✓"
    assert {name: tree.set(row(tree, name), "check") for name in ("s1", "s2", "u1", "u2")} == {
        "s1": CHECK_ON, "s2": CHECK_ON, "u1": CHECK_ON, "u2": CHECK_OFF}
    assert window.avail_scenario_mgr.get_order() == [*ORDER, "1|s2"]
    assert window.add_to_execution_btn.cget("text").startswith("Add 3 checked scenarios")


def test_a_refresh_waits_once_and_shortly_for_a_locked_source(open_window, project: Path, monkeypatch) -> None:
    window = open_window("P")
    asked: list[float] = []
    connect = frozen._connect_ro

    def counting(path, timeout=None):
        if Path(path).name == "c.sqlite":
            asked.append(frozen._wait.get())
        return connect(path, timeout)

    with _locked(project / C):
        monkeypatch.setattr(frozen, "_connect_ro", counting)
        window._on_refresh_sources()
        assert asked == [input_facts.PROBE_WAIT_S]
        assert _status(window, C) == "▶"
        window._check_lock_files()
        assert asked[1:] == [0]


def test_a_source_whose_writer_was_killed_does_not_stay_in_editing(open_window, project: Path) -> None:
    """Found when the project opens, and by the 2-second check while it is open."""
    leave_unfinished_commit(project / C)
    window = open_window("P")
    assert _status(window, C) == "✓"
    leave_unfinished_commit(project / C)
    window._check_lock_files()
    assert _status(window, C) == "✓"
    assert {"u1", "u2"} <= set(column(window.available_tree, "scenario_name"))
    assert _saved(project) == ({"1|s1", "2|u1"}, ["2|u2", "2|u1"])


def test_the_lock_goes_while_the_database_editor_stays_open(open_window, project: Path, monkeypatch) -> None:
    window = open_window("P")
    os.utime(project / C, (1, 1))           # changed since it was read
    with _locked(project / C):
        window._refresh_input_sources()
    monkeypatch.setattr(window.db_editor_mgr, "is_editor_running", lambda path: Path(path).name == "c.sqlite")
    window._check_lock_files()
    assert _status(window, C) == "▶"
    assert {"u1", "u2"} <= set(column(window.available_tree, "scenario_name"))


@pytest.mark.parametrize(("version", "status"), [(90, "old"), (999, "newer")])
def test_a_source_found_at_another_version_when_it_is_free_is_not_upgraded_by_itself(
        open_window, project: Path, version: int, status: str) -> None:
    _set_version(project / C, version)
    window = open_window()
    with _locked(project / C):
        window._switch_project("P")
    window._check_lock_files()
    source = window.input_source_mgr.source_by_key(C)
    assert (source.status, source.other_version, _status(window, C)) == (status, version, "✗")
    assert window.input_sources_tree.item(C, "tags") == ("error",)
    assert _saved(project)[0] == {"1|s1", "2|u1"}


def test_a_source_that_went_or_was_replaced_while_it_was_not_known_loses_its_settings(open_window, project: Path) -> None:
    """As without a lock: replaced by a database with u2 and w, the tick of u1 goes; deleted, all of source 2 go."""
    window = open_window("P")
    with _locked(project / C):
        window._refresh_input_sources()
    (project / C).unlink()
    make_database(project / C, ["u2", "w"])
    window._check_lock_files()
    window._prune_dangling_scenario_state()
    settings = window.project_settings
    assert (settings.checked_available_scenarios, settings.scenario_order) == (["1|s1"], ["2|u2", "1|s1"])
    with _locked(project / C):
        window._refresh_input_sources()
    (project / C).unlink()
    window._refresh_input_sources()
    window._prune_dangling_scenario_state()
    assert settings.scenario_order == ["1|s1"]


def test_a_run_of_a_locked_source_says_so(open_window, project: Path) -> None:
    window = open_window("P")
    with _locked(project / C), boxes(window, "close") as texts:
        press(window.add_to_execution_btn)
    assert "Another program is writing their input sources:" in texts[0] and "c.sqlite" in texts[0]
    assert "not up to date" not in texts[0]
    assert [job.scenario_name for job in window.execution_mgr.get_jobs()] == ["s1"]


def test_the_calibration_window_reads_a_source_again_when_a_button_is_pressed_and_when_it_is_raised(
        open_window, project: Path, monkeypatch) -> None:
    """The lock comes after the window's own check of the sources.  s1 can be calibrated meanwhile."""
    for source, scenario in ((A, "s1"), (C, "u1")):
        (project / source).unlink()
        new_db(project / source, scenarios=[(scenario, True, "")], alternatives=[("base", "")],
               scenario_alternatives=[(scenario, "base")], entities=[("model", "m", None), ("solve", "one", None)],
               parameter_values=[("model", "m", "solves", Array(["one"]), "base")])
    window = open_window("P")
    monkeypatch.setattr(input_facts, "LOCK_TIMEOUT_S", 0.1)
    launched: list[list[str]] = []
    for launch in ("launch_calibration_jobs", "launch_rp_jobs"):
        monkeypatch.setattr(calibrate_dialog, launch,
                            lambda *_a, jobs, **_k: launched.append([job.scenario for job in jobs]))
    monkeypatch.setattr(window, "_migrate_sources_before_run", lambda scenarios: scenarios)
    with _locked(project / C):
        press(window.calibrate_btn)
        dialog = window._calibrate_dialog
        reason = dialog._reason_var.get()
        assert reason.startswith("Left out: the solves of scenario u1 could not be read. c.sqlite is being written")
        assert "untick" in reason
        dialog._run_button.invoke()
        dialog._solve_vars["one"].set(True)
    dialog._rp_button.invoke()
    assert dialog._reason_var.get() == ""
    assert launched == [["s1"], ["s1", "u1"]]

    click_row(window.available_tree, row(window.available_tree, "u1"), "check")
    window._open_calibrate_dialog()
    assert window._calibrate_dialog is dialog
    assert [dialog._scenario_name(sc) for sc in dialog._scenarios] == ["s1"]


def test_the_short_wait_ends_with_its_block(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(frozen, "_BUSY_TIMEOUT_S", 0.1)
    make_database(tmp_path / "x.sqlite", ["s"])
    (tmp_path / "junk.sqlite").write_text("no database " * 100, encoding="utf-8")
    with _locked(tmp_path / "x.sqlite"):
        with lock_wait(0):
            assert locked_ro(tmp_path / "x.sqlite") and frozen._wait.get() == 0
        assert frozen._wait.get() is None and locked_ro(tmp_path / "x.sqlite")
    assert not any(locked_ro(tmp_path / name) for name in ("x.sqlite", "junk.sqlite", "none.sqlite"))


def test_an_upgrade_leaves_a_locked_database_alone(project, monkeypatch):
    """Spine would wait for the lock for half an hour, without a word."""
    monkeypatch.setattr(other_programs, "SHORT_WAIT_S", 0.1)
    file = project / C
    _set_version(file, FLEXTOOL_DB_VERSION - 1)
    before = file.read_bytes()
    messages: list[str] = []
    begun = time.monotonic()
    with _locked(file), OtherPrograms(file) as others:
        assert _upgrade_locked(file, file.name, messages, None, None, False, others) == (False, True, messages)
    assert time.monotonic() - begun < 10
    assert len(messages) == 1 and "c.sqlite: not upgraded: c.sqlite is being written by another program" in messages[0]
    assert file.read_bytes() == before and sorted(p.name for p in file.parent.iterdir()) == ["a.sqlite", "c.sqlite"]
