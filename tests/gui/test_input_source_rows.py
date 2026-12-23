"""Input-source rows that are open in the database editor, or newer than this FlexTool, through the window.

Project ``P`` starts empty; ``newer.sqlite`` and ``tests.sqlite`` (both from ``tests/fixtures/tests.json``, 92
scenarios each; ``newer.sqlite`` stamped data version 999) are then added as new sources.  Sources are numbered in
file-name order: ``newer.sqlite`` 1, ``tests.sqlite`` 2.  Project ``Q`` has no sources.  Expected values by hand:

* ``tests.sqlite`` open in the editor: its 92 Available rows carry the editing tag (not the error tag) and the
  tooltip "tests.sqlite is open in the database editor."; one check after the editor ends clears them, and the
  check runs every 2 s;
* an editor started before the project opened (a restart) is found: the row shows ▶ and F9 asks "Run with
  uncommitted changes?";
* ``newer.sqlite``: red row (error tag), ✗, a tooltip naming version 999 and this FlexTool's; its 92 scenarios are
  listed unchecked and grey, and no click, space, autocheck or saved state checks them, so the run button counts
  92 (the scenarios of ``tests.sqlite``);
* the newer-database box shows once: at the refresh that found it, not again after switching to ``Q`` and back.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_input_source_rows.py
--run-gui -n 1
"""
from __future__ import annotations

import gc
import shutil
import subprocess
import sys
import tkinter as tk
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from flextool.gui import main_window as main_window_module
from flextool.gui.dialogs import message_box
from flextool.gui.execution_manager import ExecutionManager
from flextool.gui.main_window import CHECK_OFF, CHECK_ON
from flextool.gui.platform_utils import SPINE_DB_EDITOR_MODULE
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from tests.db_utils import json_to_db
from tests.gui.test_gui_messages import _set_version

pytestmark = pytest.mark.gui

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "tests.json"
SCENARIOS = 92          # len(tests.json["scenarios"])
NEWER, TESTS = "input_sources/newer.sqlite", "input_sources/tests.sqlite"
NEWER_TITLE = "This database is newer than this FlexTool"


class _Shown(list):
    """The titles of the boxes and questions the window shows; questions get :attr:`answer`."""

    answer: str | None = None

    def tell(self, _parent, title, *_text, **_kw) -> None:
        self.append(title)

    def ask(self, _parent, title, *_text, **_kw) -> str | None:
        self.append(title)
        return self.answer


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> _Shown:
    titles = _Shown()
    monkeypatch.setattr(message_box, "tell", titles.tell)
    monkeypatch.setattr(message_box, "ask", titles.ask)
    return titles


@pytest.fixture
def window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shown) -> Iterator[main_window_module.MainWindow]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEXTOOL_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(main_window_module.MainWindow, "_startup", lambda self: None)
    monkeypatch.setattr(ExecutionManager, "start", lambda self: None)
    monkeypatch.setattr(main_window_module.MainWindow, "_open_or_raise_execution_window", lambda self: None)
    for name in ("P", "Q"):
        (tmp_path / "projects" / name / "input_sources").mkdir(parents=True)
        (tmp_path / "projects" / name / "output_parquet").mkdir()
    sources = tmp_path / "projects" / "P" / "input_sources"
    built = tmp_path / "built.sqlite"
    json_to_db(FIXTURE, built)
    shutil.copy2(built, sources / "tests.sqlite")
    shutil.copy2(built, sources / "newer.sqlite")
    _set_version(sources / "newer.sqlite", 999)
    try:
        main = main_window_module.MainWindow()
    except tk.TclError:
        pytest.skip("No display available")
    try:
        main.update()
        yield main
    finally:
        main.destroy()
        gc.collect()


def _open_with_new_sources(main, tmp_path: Path) -> None:
    """Open ``P`` as if its two files were added: the sources arrive ticked and their scenarios checked."""
    (tmp_path / "projects" / "P" / "settings.yaml").unlink(missing_ok=True)
    main._switch_project("P")
    main.update()
    main._autocheck_new_sources(set())
    main.update()


def _rows(main, source_number: int) -> list[str]:
    tree = main.available_tree
    return [iid for iid in tree.get_children() if str(tree.set(iid, "source_num")) == str(source_number)]


def _event_on(tree, iid: str, column: str = "scenario_name") -> SimpleNamespace:
    tree.see(iid)
    tree.update()
    x, y, width, height = tree.bbox(iid, column)
    return SimpleNamespace(x=x + width // 2, y=y + height // 2, x_root=tree.winfo_rootx() + x,
                           y_root=tree.winfo_rooty() + y)


def _available_tip(main, iid: str) -> str | None:
    main._on_available_motion(_event_on(main.available_tree, iid))
    tip = main._available_row_tip
    text = None if tip is None else str(tip.children["!label"].cget("text"))
    main._hide_available_row_tip()
    return text


def _input_tip(main, iid: str) -> str:
    main._on_input_source_motion(_event_on(main.input_sources_tree, iid, "name"))
    text = str(main._input_status_tip.children["!label"].cget("text"))
    main._hide_input_status_tip()
    return text


class _Editor:
    """Stands in for an editor process FlexTool launched (``poll`` is ``None`` while it runs)."""

    returncode: int | None = None
    pid = -1

    def poll(self) -> int | None:
        return self.returncode


def test_rows_of_a_source_open_in_the_editor_have_their_own_colour_and_say_why(window, tmp_path):
    main = window
    _open_with_new_sources(main, tmp_path)
    editor = _Editor()
    main.db_editor_mgr.record_open(main.input_source_mgr.resolve_path(main._source_for_iid(TESTS)), datetime.now(),
                                   editor)
    main._check_lock_files()
    tree = main.available_tree
    editing = _rows(main, 2)
    assert len(editing) == SCENARIOS
    assert all(tree.item(iid, "tags") == ("editing_source",) for iid in editing)
    assert tree.tag_configure("editing_source", "background") != main.input_sources_tree.tag_configure(
        "error", "background")
    assert main.input_sources_tree.set(TESTS, "status") == "▶"
    assert _available_tip(main, editing[0]) == "tests.sqlite is open in the database editor."
    assert _input_tip(main, TESTS) == "tests.sqlite is open in the database editor."

    editor.returncode = 0
    main._check_lock_files()
    assert all(tree.item(iid, "tags") == "" for iid in editing)
    assert main.input_sources_tree.set(TESTS, "status") == "✓"
    assert _available_tip(main, editing[0]) is None
    assert main_window_module._project.LOCK_CHECK_MS == 2000


def test_an_editor_left_open_over_a_restart_is_found(window, tmp_path, shown):
    main = window
    db = tmp_path / "projects" / "P" / "input_sources" / "tests.sqlite"
    # Started before the project opens, with the command line FlexTool gives the editor (it only sleeps).
    editor = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "-m", SPINE_DB_EDITOR_MODULE, "--", f"sqlite:///{db}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _open_with_new_sources(main, tmp_path)
        assert main.input_sources_tree.set(TESTS, "status") == "▶"
        assert all(main.available_tree.item(iid, "tags") == ("editing_source",) for iid in _rows(main, 2))
        shown.clear()
        main._on_add_to_execution()
        assert shown == ["Run with uncommitted changes?"]
    finally:
        editor.kill()
        editor.wait(timeout=10)
    main._check_lock_files()
    assert main.input_sources_tree.set(TESTS, "status") == "✓"
    assert all(main.available_tree.item(iid, "tags") == "" for iid in _rows(main, 2))


def test_a_newer_database_is_red_and_its_scenarios_cannot_be_checked(window, tmp_path, shown):
    main = window
    _open_with_new_sources(main, tmp_path)
    tree, sources = main.available_tree, main.input_sources_tree
    assert sources.item(NEWER, "tags") == ("error",)
    assert sources.set(NEWER, "status") == "✗"
    assert _input_tip(main, NEWER) == (
        f"newer.sqlite is at FlexTool data version 999, newer than this FlexTool (version {FLEXTOOL_DB_VERSION}). "
        "Update FlexTool (flextool-update, or pip install --upgrade flextool) to run it. "
        "Its scenarios cannot be checked.")

    newer, runnable = _rows(main, 1), _rows(main, 2)
    assert (len(newer), len(runnable)) == (SCENARIOS, SCENARIOS)
    assert {tree.set(iid, "check") for iid in newer} == {CHECK_OFF}
    assert {tree.item(iid, "tags") for iid in newer} == {("newer_source",)}
    assert {tree.set(iid, "check") for iid in runnable} == {CHECK_ON}
    assert _available_tip(main, newer[0]) == _input_tip(main, NEWER)
    assert main.add_to_execution_btn.cget("text") == f"Add {SCENARIOS} checked scenarios to\nthe execution list [F9]"

    # A click in the check column, and space over every row (all the checkable ones are checked: uncheck, then
    # check again), leave the newer database's rows unchecked.
    assert main._available_check_ctrl._on_click(_event_on(tree, newer[0], "check")) == "break"
    assert tree.set(newer[0], "check") == CHECK_OFF
    tree.selection_set(tree.get_children())
    main._available_check_ctrl.toggle_selected()
    assert {tree.set(iid, "check") for iid in tree.get_children()} == {CHECK_OFF}
    main._available_check_ctrl.toggle_selected()
    assert {tree.set(iid, "check") for iid in newer} == {CHECK_OFF}
    assert {tree.set(iid, "check") for iid in runnable} == {CHECK_ON}
    # A checked state saved for one of them is not restored.
    first = tree.set(newer[0], "scenario_name")
    main.project_settings.checked_available_scenarios.append(f"1|{first}")
    main._update_available_scenarios()
    assert {tree.set(iid, "check") for iid in _rows(main, 1)} == {CHECK_OFF}
    assert main.add_to_execution_btn.cget("text") == f"Add {SCENARIOS} checked scenarios to\nthe execution list [F9]"


def test_the_newer_database_box_shows_once_in_a_session(window, tmp_path, shown):
    main = window
    _open_with_new_sources(main, tmp_path)
    assert shown.count(NEWER_TITLE) == 1
    main._switch_project("Q")
    main.update()
    main._switch_project("P")
    main.update()
    main._on_refresh_sources()
    assert shown.count(NEWER_TITLE) == 1
    # The message list has no entry for it: the box is the only notice.
    center = main._messages.center
    assert center is None or not any(msg.subject_label == "newer.sqlite" for msg in center.messages)
