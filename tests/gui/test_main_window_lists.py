"""The three lists of the FlexTool window with the mouse and the keys: sorting, ticking, selecting, row notes.

Project ``P``: ``a.sqlite`` (number 2) with the scenarios ``x`` and ``z``, ``b.sqlite`` (number 1) with ``y``.  Runs:
``x`` of source 2 finished 24.12.2026, ``y`` of source 1 25.12.2026, ``z`` of source 2 23.12.2026.  So by hand:

* input sources by name a, b; by number b, a;
* available by scenario x, y, z; by number y, x, z;
* executed by scenario x, y, z; by number y, z, x (one number: earliest run first); by time z, x, y.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_main_window_lists.py
--run-gui -n 1
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from flextool.gui.main_window import CHECK_OFF, CHECK_ON, MainWindow
from tests.gui.assistant.tk_helpers import key, pump, widgets
from tests.gui.window_kit import (
    click_heading, click_row, column, drag_rows, enabled, make_database, make_project, make_result, point_at, press, row,
    selected)

pytestmark = pytest.mark.gui


@pytest.fixture
def main(open_window, tmp_path: Path) -> MainWindow:
    project = make_project(tmp_path, input_source_numbers={"input_sources/a.sqlite": 2, "input_sources/b.sqlite": 1})
    make_database(project / "input_sources" / "a.sqlite", ["x", "z"])
    make_database(project / "input_sources" / "b.sqlite", ["y"])
    for folder, scenario, day in (("x_2", "x", 24), ("y_1", "y", 25), ("z_2", "z", 23)):
        make_result(project, folder, scenario, finished=datetime(2026, 12, day, 12, 0))
    return open_window("P")


def _headings(tree) -> list[str]:
    """The headings that carry the sort mark ▲."""
    return [name for name in tree["columns"] if str(tree.heading(name, "text")).endswith("▲")]


def test_each_heading_sorts_its_list(main):
    sources, available, executed = main.input_sources_tree, main.available_tree, main.executed_tree
    for tree, heading, shown, order in (
            (sources, "number", "name", ["b.sqlite", "a.sqlite"]),
            (sources, "name", "name", ["a.sqlite", "b.sqlite"]),
            (available, "source_num", "scenario_name", ["y", "x", "z"]),
            (available, "scenario_name", "scenario_name", ["x", "y", "z"]),
            (executed, "source_num", "scenario_name", ["y", "z", "x"]),
            (executed, "timestamp", "scenario_name", ["z", "x", "y"]),
            (executed, "scenario_name", "scenario_name", ["x", "y", "z"])):
        click_heading(tree, heading)
        assert (column(tree, shown), _headings(tree)) == (order, [heading]), (heading, order)


def test_a_click_and_space_tick_the_rows_of_each_list(main):
    """The box of one row by the mouse, then both by space with every row selected (all ticked: all unticked).
    An unticked source takes its scenarios from Available scenarios."""
    sources, available, executed = main.input_sources_tree, main.available_tree, main.executed_tree
    click_row(sources, "input_sources/a.sqlite", "check")
    assert column(sources, "check") == [CHECK_OFF, CHECK_ON]
    assert column(available, "scenario_name") == ["y"]
    sources.selection_set(sources.get_children())
    key(sources, "<Key-space>")
    assert column(sources, "check") == [CHECK_ON, CHECK_ON]
    assert column(available, "scenario_name") == ["x", "y", "z"]
    for tree in (available, executed):
        click_row(tree, row(tree, "y"), "check")
        assert column(tree, "check") == [CHECK_OFF, CHECK_ON, CHECK_OFF]
        tree.selection_set(tree.get_children())
        key(tree, "<Key-space>")
        assert column(tree, "check") == [CHECK_ON] * 3
        key(tree, "<Key-space>")
        assert column(tree, "check") == [CHECK_OFF] * 3
    # The run button and the results button follow their list.
    assert not enabled(main.add_to_execution_btn)
    click_row(available, row(available, "x"), "check")
    assert enabled(main.add_to_execution_btn)
    assert str(main.view_results_btn.cget("style")) == "TButton"
    click_row(executed, row(executed, "x"), "check")
    assert str(main.view_results_btn.cget("style")) == "Accent.TButton"


def test_the_check_buttons_under_the_lists(main):
    """"Select all [A]" selects the three available scenarios, "Check/uncheck selected" ticks them, and unticks them at
    the second press.  "Check/uncheck all [E]" ticks the three runs, then unticks them."""
    available, executed = main.available_tree, main.executed_tree
    press(main.select_all_btn)
    assert selected(available) == ["x", "y", "z"]
    for ticks in ([CHECK_ON] * 3, [CHECK_OFF] * 3):
        press(main.check_btn)
        assert column(available, "check") == ticks
    for ticks in ([CHECK_ON] * 3, [CHECK_OFF] * 3):
        press(main.check_executed_btn)
        assert column(executed, "check") == ticks


def test_the_keys_of_the_window(main):
    """From the project list: v and x give the focus to their list (its first row selected), a selects all available
    scenarios, Alt+C ticks them, e ticks all runs.  Ctrl+A in a list selects all its rows."""
    combo, available, executed = main.project_combo, main.available_tree, main.executed_tree
    key(combo, "<Key-v>")
    assert main.focus_lastfor() is available and selected(available) == ["x"]
    key(combo, "<Key-x>")
    assert main.focus_lastfor() is executed and selected(executed) == ["x"]
    key(combo, "<Key-a>")
    assert selected(available) == ["x", "y", "z"]
    key(combo, "<Alt-Key-c>")
    assert column(available, "check") == [CHECK_ON] * 3
    key(combo, "<Key-e>")
    assert column(executed, "check") == [CHECK_ON] * 3
    for tree, shown in ((main.input_sources_tree, "name"), (available, "scenario_name"), (executed, "scenario_name")):
        tree.selection_set(())
        key(tree, "<Control-Key-a>")
        assert selected(tree, shown) == column(tree, shown)


def test_rows_are_selected_by_dragging_and_with_shift(main):
    """From the first row down to the last with the mouse; from the first with Shift+Down and from the last with
    Shift+Up, one row more at each press.  A list that gets the focus clears the selection of the others."""
    for tree, shown in ((main.input_sources_tree, "name"), (main.available_tree, "scenario_name"),
                        (main.executed_tree, "scenario_name")):
        rows, names = tree.get_children(), column(tree, shown)
        others = [t for t in (main.input_sources_tree, main.available_tree, main.executed_tree) if t is not tree]
        for other in others:
            other.selection_set(other.get_children()[0])
        drag_rows(tree, rows[0], rows[1], shown)
        assert selected(tree, shown) == names[:2]
        assert [other.selection() for other in others] == [(), ()]
        for start, press_key, expected in ((0, "<Shift-Down>", names[:2]), (-1, "<Shift-Up>", names[-2:])):
            tree.selection_set(rows[start])
            tree.focus(rows[start])
            key(tree, press_key)
            assert selected(tree, shown) == expected, press_key


def test_the_source_buttons_follow_the_selected_row(main):
    """Nothing selected: Edit, Convert and Delete are off.  One row: on.  Two rows: only Delete."""
    tree = main.input_sources_tree
    three = (main.edit_source_btn, main.convert_source_btn, main.delete_source_btn)
    assert [enabled(b) for b in three] == [False, False, False]
    click_row(tree, "input_sources/a.sqlite", "name")
    assert [enabled(b) for b in three] == [True, True, True]
    drag_rows(tree, "input_sources/a.sqlite", "input_sources/b.sqlite", "name")
    assert [enabled(b) for b in three] == [False, False, True]


def _note(main) -> str | None:
    """The text of the note beside the pointer (a window without a frame), else ``None``."""
    notes = [w for w in main.winfo_children() if w.winfo_class() == "Toplevel" and w.wm_overrideredirect()]
    return str(next(w for w in widgets(notes[0]) if w.winfo_class() == "Label").cget("text")) if notes else None


def test_the_pointer_over_a_row_shows_its_note(main, tmp_path: Path):
    """``b.sqlite`` is open in another program (its lock file) and ``c.sqlite`` has no scenarios; the run of ``y`` failed.
    The note goes when the pointer leaves the list.  A row with nothing to say has none."""
    project = tmp_path / "projects" / "P"
    make_database(project / "input_sources" / "c.sqlite", [])
    make_result(project, "bad_1", "bad", state="failed")
    main._refresh_input_sources()
    main._refresh_executed_scenarios()
    main.input_sources_tree.set("input_sources/b.sqlite", "status", "▶")
    main._update_available_scenario_tags()
    for tree, iid, shown, text in (
            (main.input_sources_tree, "input_sources/c.sqlite", "name", "No scenarios found in this file."),
            (main.available_tree, row(main.available_tree, "y"), "scenario_name",
             "b.sqlite is open in the database editor."),
            (main.executed_tree, row(main.executed_tree, "bad"), "scenario_name", "failed")):
        quiet = tree.get_children()[1 if tree is main.executed_tree else 0]
        point_at(tree, quiet, shown)
        assert _note(main) is None
        point_at(tree, iid, shown)
        assert text in (_note(main) or ""), text
        tree.event_generate("<Leave>")
        pump(main, lambda: _note(main) is None)
