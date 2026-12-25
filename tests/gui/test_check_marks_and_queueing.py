"""Check marks, the run button's count and what F9 does with scenarios that are already queued, through the window.

The project starts empty; ``five.sqlite`` (scenarios ``s1`` … ``s5``) is then added as a new source (number 1).
Expected values by hand:

* a new source arrives ticked with its five scenarios checked: the button reads "Add 5 checked scenarios to / the
  execution list [F9]" and is enabled; with one checked "Add 1 checked scenario …"; with none the plain label,
  disabled;
* unticking the only source empties Available scenarios and shows "Tick an input source to list its scenarios";
  ticking it lists the five again and hides the line;
* F9 twice with no database editor opened: the second press queues nothing new and asks nothing, and the running
  ``s1`` stays running; with ``s3`` checked as well only ``s3`` is added;
* ``s1`` running since 10:00 and ``s2`` waiting, ``s1``…``s3`` checked: an editor session on ``five.sqlite`` from
  09:50 to 09:55 asks nothing (queue s1 running, s2, s3); one from 10:01 to 10:02 asks, and the answers leave
  Cancel: s1 running, s2 · Add only: s1 running, s2, s3 · Restart all: s1 stopped, s2, s1, s3 (the stopped one
  queued again, in checked order after the waiting one).

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_check_marks_and_queueing.py
--run-gui -n 1
"""
from __future__ import annotations

import gc
import tkinter as tk
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest

from flextool.gui import main_window as main_window_module
from flextool.gui.execution_manager import ExecutionManager, JobStatus, JobType
from flextool.gui.main_window import CHECK_OFF, CHECK_ON

pytestmark = pytest.mark.gui

SCENARIOS = ["s1", "s2", "s3", "s4", "s5"]
SOURCE = "input_sources/five.sqlite"


def _database(path: Path, scenarios: list[str]) -> None:
    from spinedb_api import import_data

    from flextool._resources import package_data_path
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.initialize_database import initialize_database

    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path), verbose=False)
    with open_database_mapping("sqlite:///" + path.as_posix()) as db:
        import_data(db, scenarios=[(s, True, "") for s in scenarios],
                    scenario_alternatives=[(s, "Base") for s in scenarios])
        db.commit_session("scenarios")


@pytest.fixture
def window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[main_window_module.MainWindow]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEXTOOL_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(main_window_module.MainWindow, "_startup", lambda self: None)
    # Jobs stay where the test puts them (no engine); the execution window is not opened.
    monkeypatch.setattr(ExecutionManager, "start", lambda self: None)
    monkeypatch.setattr(main_window_module.MainWindow, "_open_or_raise_execution_window", lambda self: None)
    project = tmp_path / "projects" / "P"
    (project / "input_sources").mkdir(parents=True)
    (project / "output_parquet").mkdir()
    try:
        main = main_window_module.MainWindow()
    except tk.TclError:
        pytest.skip("No display available")
    try:
        main.update()
        main._switch_project("P")
        main.update()
        assert main.input_sources_tree.get_children() == ()
        old_sources = set(main.input_sources_tree.get_children())
        _database(project / "input_sources" / "five.sqlite", SCENARIOS)
        main._refresh_input_sources()
        main._autocheck_new_sources(old_sources)
        main.update()
        yield main
    finally:
        main.destroy()
        gc.collect()


def _checks(tree) -> dict[str, str]:
    return {tree.set(iid, "scenario_name"): tree.set(iid, "check") for iid in tree.get_children()}


def _set_checked(main, names: set[str]) -> None:
    tree = main.available_tree
    for iid in tree.get_children():
        tree.set(iid, "check", CHECK_ON if tree.set(iid, "scenario_name") in names else CHECK_OFF)
    main._on_available_toggled(list(tree.get_children()))


def _queue(main) -> list[tuple[str, JobStatus]]:
    return [(j.scenario_name, j.status) for j in main.execution_mgr.get_jobs() if j.job_type == JobType.SCENARIO]


def test_a_new_source_arrives_checked_and_the_button_counts(window):
    main = window
    assert [main.input_sources_tree.set(i, "check") for i in main.input_sources_tree.get_children()] == [CHECK_ON]
    assert _checks(main.available_tree) == dict.fromkeys(SCENARIOS, CHECK_ON)
    button = main.add_to_execution_btn
    assert button.cget("text") == "Add 5 checked scenarios to\nthe execution list [F9]"
    assert str(button.cget("state")) == "normal"

    _set_checked(main, {"s4"})
    assert button.cget("text") == "Add 1 checked scenario to\nthe execution list [F9]"

    _set_checked(main, set())
    assert button.cget("text") == "Add checked scenarios to\nthe execution list [F9]"
    assert str(button.cget("state")) == "disabled"


def test_no_source_ticked_lists_nothing_and_says_why(window):
    main = window
    tree = main.input_sources_tree
    tree.set(SOURCE, "check", CHECK_OFF)
    main._on_input_sources_toggled([SOURCE])
    main.update()
    assert main.available_tree.get_children() == ()
    assert main.available_hint.winfo_manager() == "place"
    assert main.available_hint.cget("text") == "Tick an input source to list its scenarios"

    tree.set(SOURCE, "check", CHECK_ON)
    main._on_input_sources_toggled([SOURCE])
    main.update()
    assert sorted(_checks(main.available_tree)) == SCENARIOS
    assert main.available_hint.winfo_manager() == ""


class _Asked(list):
    """The titles of the questions and notes the window shows; :attr:`answer` is what each question gets."""

    answer: str | None = None

    def ask(self, _parent, title, *_text, **_kw) -> str | None:
        self.append(title)
        return self.answer

    def tell(self, _parent, title, *_text, **_kw) -> None:
        self.append(title)


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> _Asked:
    titles = _Asked()
    module = main_window_module._execution.message_box
    monkeypatch.setattr(module, "ask", titles.ask)
    monkeypatch.setattr(module, "tell", titles.tell)
    return titles


def _run_s1(main) -> None:
    """Queue s1 and s2, then s1 starts running at 10:00 (s2 waits)."""
    _set_checked(main, {"s1", "s2"})
    main._on_add_to_execution()
    job = main.execution_mgr.get_jobs()[0]
    assert job.scenario_name == "s1"
    job.status, job.start_time = JobStatus.RUNNING, datetime(2026, 12, 23, 10, 0)


def test_queuing_again_adds_only_the_new_ones_without_asking(window, asked):
    main = window
    _run_s1(main)
    main._on_add_to_execution()
    assert _queue(main) == [("s1", JobStatus.RUNNING), ("s2", JobStatus.PENDING)]
    _set_checked(main, {"s1", "s2", "s3"})
    main._on_add_to_execution()
    assert _queue(main) == [("s1", JobStatus.RUNNING), ("s2", JobStatus.PENDING), ("s3", JobStatus.PENDING)]
    assert asked == []
    # The checks stay after queueing.
    assert _checks(main.available_tree) == {"s1": CHECK_ON, "s2": CHECK_ON, "s3": CHECK_ON,
                                            "s4": CHECK_OFF, "s5": CHECK_OFF}


def _edited(main, opened: tuple[int, int], closed: tuple[int, int]) -> None:
    path = main.input_source_mgr.resolve_path(main._source_for_iid(SOURCE))
    session = main.db_editor_mgr.record_open(path, datetime(2026, 12, 23, *opened))
    main.db_editor_mgr.close_session(session, datetime(2026, 12, 23, *closed))


def test_an_editor_session_before_the_run_asks_nothing(window, asked):
    main = window
    _run_s1(main)
    _edited(main, (9, 50), (9, 55))
    _set_checked(main, {"s1", "s2", "s3"})
    main._on_add_to_execution()
    assert asked == []
    assert _queue(main) == [("s1", JobStatus.RUNNING), ("s2", JobStatus.PENDING), ("s3", JobStatus.PENDING)]


@pytest.mark.parametrize(("answer", "expected"), [
    (None, [("s1", JobStatus.RUNNING), ("s2", JobStatus.PENDING)]),
    ("add", [("s1", JobStatus.RUNNING), ("s2", JobStatus.PENDING), ("s3", JobStatus.PENDING)]),
    ("restart", [("s1", JobStatus.KILLED), ("s2", JobStatus.PENDING), ("s1", JobStatus.PENDING),
                 ("s3", JobStatus.PENDING)]),
])
def test_an_editor_session_after_the_run_started_asks(window, asked, answer, expected):
    main = window
    _run_s1(main)
    _edited(main, (10, 1), (10, 2))
    _set_checked(main, {"s1", "s2", "s3"})
    asked.answer = answer
    main._on_add_to_execution()
    assert asked == ["Restart the running scenarios?"]
    assert _queue(main) == expected
