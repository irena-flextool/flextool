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

import contextlib
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from flextool.gui import input_facts
from flextool.gui import main_window as main_window_module
from flextool.gui.data_models import ProjectSettings
from flextool.gui.dialogs import message_box
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.main_window import CHECK_ON
from flextool.gui.platform_utils import SPINE_DB_EDITOR_MODULE
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from tests.db_utils import new_db
from tests.gui.test_gui_messages import _set_version
from tests.gui.window_kit import make_project, press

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
def window(open_window, tmp_path: Path, shown) -> main_window_module.MainWindow:
    make_project(tmp_path, "Q")
    sources = make_project(tmp_path, "P") / "input_sources"
    built = tmp_path / "built.sqlite"
    new_db(built, FIXTURE)
    shutil.copy2(built, sources / "tests.sqlite")
    shutil.copy2(built, sources / "newer.sqlite")
    _set_version(sources / "newer.sqlite", 999)
    return open_window()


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
        press(main.add_to_execution_btn)
        assert shown == ["Run with uncommitted changes?"]
    finally:
        editor.kill()
        editor.wait(timeout=10)
    main._check_lock_files()
    assert main.input_sources_tree.set(TESTS, "status") == "✓"
    assert all(main.available_tree.item(iid, "tags") == "" for iid in _rows(main, 2))


def test_databases_at_another_version_are_red_and_list_no_scenarios(window, tmp_path, shown):
    """newer.sqlite is at version 999; old.sqlite, outside the project, at 90, and its upgrade is cancelled (the box
    answers ``None``).  Only tests.sqlite lists its scenarios.  The ticks and the order saved for the others are kept."""
    main = window
    shutil.copy2(tmp_path / "built.sqlite", tmp_path / "old.sqlite")
    _set_version(tmp_path / "old.sqlite", 90)
    _open_with_new_sources(main, tmp_path)
    main.input_source_mgr.add_external_ref(tmp_path / "old.sqlite")
    main._refresh_input_sources()
    tree, sources = main.available_tree, main.input_sources_tree
    old = main.input_source_mgr._sources[-1]
    assert (old.name, old.status, old.number, old.scenarios) == ("old.sqlite", "old", 3, [])
    sources.set(old.key, "check", CHECK_ON)
    main._update_available_scenarios()
    for iid in (NEWER, old.key):
        assert sources.item(iid, "tags") == ("error",)
        assert sources.set(iid, "status") == "✗"
    assert _input_tip(main, NEWER) == (
        f"newer.sqlite is at FlexTool data version 999, newer than this FlexTool (version {FLEXTOOL_DB_VERSION}). "
        "Update FlexTool (flextool-update, or pip install --upgrade flextool) to run it. "
        "Its scenarios are not listed.")
    assert _input_tip(main, old.key).startswith(
        f"old.sqlite is at FlexTool data version 90; this FlexTool needs version {FLEXTOOL_DB_VERSION}. It was not "
        "upgraded, so its scenarios are not listed. Press Refresh to upgrade it.")

    assert [len(_rows(main, number)) for number in (1, 2, 3)] == [0, SCENARIOS, 0]
    assert {tree.set(iid, "check") for iid in tree.get_children()} == {CHECK_ON}
    assert main.add_to_execution_btn.cget("text") == f"Add {SCENARIOS} checked scenarios to\nthe execution list [F9]"

    settings = main.project_settings
    settings.checked_available_scenarios.append("3|wind")
    settings.scenario_order += ["3|wind", "9|gone"]
    main._save_checked_available_scenarios()
    assert settings.checked_available_scenarios[-1] == "3|wind"
    main._prune_dangling_scenario_state()
    assert settings.checked_available_scenarios[-1] == "3|wind"
    assert "3|wind" in settings.scenario_order and "9|gone" not in settings.scenario_order


def test_a_database_that_another_program_has_locked_shows_as_open_and_stops_nothing(tmp_path, monkeypatch):
    """An exclusive lock, held for the whole refresh: the row is ``editing`` after the time limit, not after Spine's half an
    hour; when the lock is gone the next refresh lists the scenarios."""
    monkeypatch.setattr(input_facts, "LOCK_TIMEOUT_S", 0.1)
    folder = tmp_path / "input_sources"
    folder.mkdir()
    new_db(folder / "a.sqlite", scenarios=[("s", True, "")])
    manager = InputSourceManager(tmp_path, ProjectSettings())
    with contextlib.closing(sqlite3.connect(folder / "a.sqlite", isolation_level=None)) as con:
        con.execute("BEGIN EXCLUSIVE")
        (row,) = manager.refresh()
        assert (row.status, row.scenarios) == ("editing", [])
        con.execute("ROLLBACK")
    (row,) = manager.refresh()
    assert (row.status, row.scenarios) == ("ok", ["s"])


def test_the_newer_database_box_shows_once_in_a_session(window, tmp_path, shown):
    main = window
    _open_with_new_sources(main, tmp_path)
    assert shown.count(NEWER_TITLE) == 1
    main._switch_project("Q")
    main.update()
    main._switch_project("P")
    main.update()
    press(main.refresh_btn)
    assert shown.count(NEWER_TITLE) == 1
    # The message list has no entry for it: the box is the only notice.
    center = main._messages.center
    assert center is None or not any(msg.subject_label == "newer.sqlite" for msg in center.messages)
