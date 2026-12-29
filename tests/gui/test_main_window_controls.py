"""Each control of the FlexTool window does its work: the test presses it and reads the window.

Project ``P`` has one input source, ``model.sqlite`` (number 1), with the scenarios ``base`` and ``high``, and finished
runs of both (result folders ``base_1`` and ``high_1``, by ``scenario_key.format_subdir``); ``Q`` is empty.  No engine
and no child process starts; where a command would have run, the test writes the file that it writes.  A control that has
an entry in a right-click menu or a key too is pressed each way.  Expected values by hand; each test says them.

Sorting, ticks, keys and the mouse in the lists: ``test_main_window_lists.py``.  The result viewer:
``test_result_viewer_controls.py``.  The project dialog: ``test_project_dialog.py``.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_main_window_controls.py
--run-gui -n 1
"""
from __future__ import annotations

import re
import tkinter as tk
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from tkinter import simpledialog

import pytest

from flextool.gui.db_editor_integration import DbEditorManager
from flextool.gui.dialogs.message_box import MessageBox
from flextool.gui.execution_manager import ExecutionManager
from flextool.gui.main_window import CHECK_OFF, CHECK_ON, MainWindow, _outputs
from flextool.gui.settings_io import load_project_settings
from tests.gui.assistant.tk_helpers import key, pump, widgets
from tests.gui.window_kit import (
    boxes, buttons, choose, choose_entry, click_row, click_at, close_window, column, enabled, entries, in_dialog, make_database, make_project,
    make_result, open_list, posted_menu, press, right_click, row, selected)

pytestmark = pytest.mark.gui

SOURCE = "input_sources/model.sqlite"


@pytest.fixture
def main(open_window, tmp_path: Path) -> MainWindow:
    make_project(tmp_path, "P", sources={"model.sqlite": ["base", "high"]}, results={"base_1": "base", "high_1": "high"})
    make_project(tmp_path, "Q")
    return open_window("P")


def _tick(tree, scenario: str) -> None:
    click_row(tree, row(tree, scenario), "check")


def _type_path(picker, path: Path) -> None:
    """Type *path* in the Location of the file chooser *picker*, then Enter."""
    picker._loc_var.set(str(path))
    key(picker._loc_entry, "<Return>")


# == input sources =====================================================================================================


def test_add_lists_the_file_and_checks_its_scenarios(open_window, tmp_path: Path):
    """Add…, Choose and copy files…, the file's path, Close: the copy is in the list, ticked, its two scenarios are
    checked and the run button counts them."""
    from flextool.gui.dialogs.add_dialog import AddDialog
    from flextool.gui.dialogs.file_picker import FilePickerDialog

    make_project(tmp_path)
    make_database(tmp_path / "model.sqlite", ["base", "high"])
    main = open_window("P")

    def add(dialog: AddDialog) -> None:
        with in_dialog(dialog, FilePickerDialog, lambda picker: _type_path(picker, tmp_path / "model.sqlite")):
            press(buttons(dialog)["Choose and copy files..."])
        press(buttons(dialog)["Close"])

    with in_dialog(main, AddDialog, add):
        press(main.add_source_btn)
    assert column(main.input_sources_tree, "name") == ["model.sqlite"]
    assert column(main.input_sources_tree, "check") == [CHECK_ON]
    assert column(main.available_tree, "scenario_name") == ["base", "high"]
    assert column(main.available_tree, "check") == [CHECK_ON, CHECK_ON]
    assert main.add_to_execution_btn.cget("text") == "Add 2 checked scenarios to\nthe execution list [F9]"


def _edit_button(main) -> None:
    click_row(main.input_sources_tree, SOURCE, "name")
    press(main.edit_source_btn)


@pytest.mark.parametrize("way", [
    _edit_button,
    lambda main: click_row(main.input_sources_tree, SOURCE, "name", times=2),
    lambda main: choose_entry(right_click(main.input_sources_tree, SOURCE, "name"), "Edit"),
], ids=["button", "double click", "menu"])
def test_edit_opens_the_database_editor(main, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, way: Callable):
    """The editor gets the source's file; its row then shows ▶ and Edit is off."""
    opened: list[Path] = []

    class Editor:
        pid, returncode = -1, None

        def poll(self) -> None:
            return None

    def open_database(self, _url, path: Path) -> Editor:
        opened.append(path)
        editor = Editor()
        self.record_open(path, datetime.now(), editor)
        return editor

    monkeypatch.setattr(DbEditorManager, "open_database", open_database)
    way(main)
    assert opened == [(tmp_path / "projects" / "P" / SOURCE).resolve()]
    assert column(main.input_sources_tree, "status") == ["▶"]
    main.input_sources_tree.selection_set(SOURCE)
    main.update()
    assert not enabled(main.edit_source_btn)


def _by_button(name: str) -> Callable:
    def way(main) -> None:
        click_row(main.input_sources_tree, SOURCE, "name")
        press(getattr(main, name))
    return way


def _by_menu(label: str) -> Callable:
    return lambda main: choose_entry(right_click(main.input_sources_tree, SOURCE, "name"), label)


@pytest.mark.parametrize("way", [_by_button("convert_source_btn"), _by_menu("Convert")], ids=["button", "menu"])
def test_convert_makes_a_workbook_of_the_database(main, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, way: Callable):
    """After the question the command writes ``model.xlsx`` (its last argument but one): the workbook is a source of its
    own and the database is in the folder ``converted``; the database's results stay under a retired row."""
    monkeypatch.setattr(ExecutionManager, "stream_child",
                        lambda self, _job, cmd, **_kw: Path(cmd[-2]).write_bytes(b"") or 0)
    with boxes(main, "convert") as texts:
        way(main)
    assert texts[0].startswith("Convert to Excel?")
    pump(main, lambda: sorted(main.input_sources_tree.get_children()) == ["ghost:1", "input_sources/model.xlsx"],
         timeout=20)
    assert (tmp_path / "projects" / "P" / "converted" / "model.sqlite").is_file()


def test_convert_with_only_the_needed_sheets(main, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The check box of the question is off at first; ticked, the command leaves out empty sheets and columns."""
    commands: list[list[str]] = []
    monkeypatch.setattr(ExecutionManager, "stream_child", lambda self, _job, cmd, **_kw: commands.append(cmd) or 1)

    def tick_and_convert(box) -> None:
        option = box.nametowidget(f"{box.body}.option")
        assert str(option.cget("text")) == "Only needed sheets and parameters" and not option.instate(["selected"])
        press(option)
        press(box.nametowidget(f"{box.body}.buttons.convert"))

    with in_dialog(main, MessageBox, tick_and_convert):
        _by_button("convert_source_btn")(main)
    pump(main, lambda: bool(commands), timeout=20)
    assert commands[0][-3:] == ["--units-row", "--omit-empty-sheets", "--omit-empty-columns"]


@pytest.mark.parametrize("way", [_by_button("delete_source_btn"), _by_menu("Delete")], ids=["button", "menu"])
def test_delete_asks_and_removes_the_source(main, tmp_path: Path, way: Callable):
    """Cancel keeps it.  Delete removes the file, and its scenarios from the list; its results stay under a retired row
    (⊘)."""
    file = tmp_path / "projects" / "P" / SOURCE
    with boxes(main, "cancel"):
        way(main)
    assert file.exists() and column(main.input_sources_tree, "status") == ["✓"]
    with boxes(main, "delete") as texts:
        way(main)
    assert texts[0].startswith("Delete this input source?") and "model.sqlite" in texts[0]
    assert not file.exists()
    assert column(main.input_sources_tree, "status") == ["⊘"]
    assert column(main.available_tree, "scenario_name") == []
    assert column(main.executed_tree, "scenario_name") == ["base", "high"]


@pytest.mark.parametrize("way", [lambda main: press(main.refresh_btn), _by_menu("Refresh")], ids=["button", "menu"])
def test_refresh_finds_a_new_file_and_says_when(main, tmp_path: Path, way: Callable):
    make_database(tmp_path / "projects" / "P" / "input_sources" / "added.sqlite", ["more"])
    way(main)
    assert column(main.input_sources_tree, "name") == ["added.sqlite", "model.sqlite"]
    assert main._status_line.winfo_viewable()
    assert re.fullmatch(r"Refreshed \d\d:\d\d:\d\d", main._status_line.cget("text"))


def test_the_other_entries_of_a_database_row(main):
    """The menu of a current database: Properties… and Database extensions… open their windows; Freeze database… asks a
    label and marks the row ❄; Unfreeze database takes the mark away."""
    from flextool.gui.dialogs.extensions_dialog import DatabaseExtensionsDialog
    from flextool.gui.dialogs.source_properties_dialog import SourcePropertiesDialog

    tree = main.input_sources_tree
    menu = right_click(tree, SOURCE, "name")
    assert entries(menu) == ["Edit", "Convert", "Database extensions…", "Freeze database…", "Delete", "Refresh",
                             "Properties…"]
    seen: list[str] = []

    def read(dialog) -> None:
        seen.extend(str(w.cget("text")) for w in widgets(dialog) if w.winfo_class() == "TLabel")
        dialog.destroy()

    with in_dialog(main, SourcePropertiesDialog, read):
        choose_entry(menu, "Properties…")
    assert any("model.sqlite" in text for text in seen)
    seen.clear()
    with in_dialog(main, DatabaseExtensionsDialog, read):
        choose_entry(right_click(tree, SOURCE, "name"), "Database extensions…")
    assert any("model.sqlite" in text for text in seen)

    def label(dialog: simpledialog.Dialog) -> None:
        dialog.entry.insert(0, "Reference 1.0")
        dialog.ok()

    with boxes(main, "close") as texts, in_dialog(main, simpledialog.Dialog, label):
        choose_entry(right_click(tree, SOURCE, "name"), "Freeze database…")
    assert texts[0].startswith("Database frozen") and "Reference 1.0" in texts[0]
    assert column(tree, "status") == ["❄"]
    with boxes(main, "unfreeze"):
        choose_entry(right_click(tree, SOURCE, "name"), "Unfreeze database")
    assert column(tree, "status") == ["✓"]


def test_a_declined_frozen_database_is_asked_about_again(main, tmp_path: Path):
    """``old.sqlite``, frozen and at version 89: the refresh asks; Cancel leaves it unusable (❄✗).  "Migrate frozen
    database…" asks again, and "Upgrade a copy" adds the copy, current (✓), beside the frozen file."""
    from flextool.update_flextool.frozen import freeze
    from tests.update_flextool._rerun import restamp_file

    old = tmp_path / "projects" / "P" / "input_sources" / "old.sqlite"
    make_database(old, ["was"])
    freeze(old, "Reference")
    restamp_file(old, 89)
    tree = main.input_sources_tree
    with boxes(main, "cancel") as texts:
        press(main.refresh_btn)
    assert texts[0].startswith("This frozen database needs an upgrade")
    assert column(tree, "status") == ["✓", "❄✗"]
    with boxes(main, "copy"):
        choose_entry(right_click(tree, "input_sources/old.sqlite", "name"), "Migrate frozen database…")
    names = column(tree, "name")
    assert len(names) == 3 and names[0] == "model.sqlite"
    (copy,) = set(names) - {"model.sqlite", "old.sqlite"}
    assert dict(zip(names, column(tree, "status"))) == {"model.sqlite": "✓", "old.sqlite": "❄✗", copy: "✓"}


def test_an_older_workbook_is_updated_from_its_menu(main, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """``older.xlsx``, written at version 89: its row's menu has "Update to current version…", which asks; Update starts
    the job that rewrites it (its first command fails here, so the file stays; the database that it would read the file
    into, FlexTool's oldest template upgraded to version 89, is left out)."""
    from flextool.process_inputs import workbook_import
    from tests.gui.test_workbook_source_version import _workbook

    older = _workbook(tmp_path / "projects" / "P" / "input_sources" / "older.xlsx", 89)
    monkeypatch.setattr(ExecutionManager, "stream_child", lambda *_a, **_kw: 1)
    monkeypatch.setattr(workbook_import, "prepare_import_database", lambda *_a: None)
    press(main.refresh_btn)

    def ask(answer: str) -> str:
        with boxes(main, answer) as texts:
            choose_entry(right_click(main.input_sources_tree, "input_sources/older.xlsx", "name"),
                         "Update to current version…")
        return texts[0]

    text = ask("cancel")
    assert text.startswith("Update the Excel file?") and "older.xlsx is at FlexTool data version 89" in text
    assert main._progress_queue_label.cget("text") == ""
    ask("update")
    pump(main, lambda: main._progress_failed_label.cget("text") == "1 failed", timeout=20)
    assert older.is_file()


def test_the_results_of_a_deleted_source_are_moved_or_deleted(main, tmp_path: Path):
    """``model.sqlite`` is gone; ``other.sqlite`` gets number 2.  The retired row's menu moves the results to number 2
    (``base_2``, ``high_2``), after which the row is gone.  A source 3 whose file is gone too: "Delete these stale
    results" removes its folder and its row."""
    project = tmp_path / "projects" / "P"
    (project / SOURCE).unlink()
    make_database(project / "input_sources" / "other.sqlite", ["base", "high"])
    make_result(project, "last_3", "last")
    press(main.refresh_btn)
    tree = main.input_sources_tree
    assert sorted(tree.get_children()) == ["ghost:1", "ghost:3", "input_sources/other.sqlite"]
    menu = right_click(tree, "ghost:1", "name")
    assert entries(menu) == ["Re-link these results to…", "Delete these stale results", "Refresh"]
    with boxes(main, "move"):
        choose_entry(menu, "Re-link these results to…", "other.sqlite  (source 2)")
    with boxes(main, "delete"):
        choose_entry(right_click(tree, "ghost:3", "name"), "Delete these stale results")
    assert list(tree.get_children()) == ["input_sources/other.sqlite"]
    assert sorted(p.name for p in (project / "output_parquet").iterdir()) == ["base_2", "high_2"]
    assert column(main.executed_tree, "source_num") == ["2", "2"]


# == messages ==========================================================================================================


def _open_list(main, by: Callable[[], None]):
    """The message list that *by* makes the window open by itself."""
    from flextool.gui.dialogs.message_list_window import MessageListWindow

    by()
    pump(main, lambda: main._messages.window is not None and main._messages.window.winfo_viewable())
    (window,) = [w for w in main.winfo_children() if isinstance(w, MessageListWindow)]
    return window


def _close_list(window) -> None:
    press(buttons(window)["Close dialog"])
    assert not window.winfo_exists()


@pytest.mark.parametrize("way", [
    lambda main, iid: (click_row(main.input_sources_tree, iid, "name"), main.input_sources_tree.focus(iid),
                       key(main.input_sources_tree, "<Return>")),
    lambda main, iid: click_row(main.input_sources_tree, iid, "name", times=2),
], ids=["Enter", "double click"])
def test_a_file_that_cannot_be_used_opens_its_message(main, tmp_path: Path, way: Callable):
    """``broken.sqlite`` is no database: its row has ✗, and Enter or a double click on it opens the message about it (no
    editor)."""
    (tmp_path / "projects" / "P" / "input_sources" / "broken.sqlite").write_bytes(b"not a database")
    _close_list(_open_list(main, lambda: press(main.refresh_btn)))
    assert column(main.input_sources_tree, "status") == ["✗", "✓"]
    window = _open_list(main, lambda: way(main, "input_sources/broken.sqlite"))
    assert "broken.sqlite" in _texts(window)


def _set_default(db: Path, parameter: str, value: float) -> None:
    from spinedb_api import to_database

    from flextool.update_flextool.db_handle import open_database_mapping

    raw, kind = to_database(value)
    with open_database_mapping(f"sqlite:///{db.as_posix()}") as mapping:
        definition = mapping.get_item("parameter_definition", entity_class_name="unit", name=parameter)
        mapping.update_parameter_definition(id=definition["id"], default_value=raw, default_type=kind)
        mapping.commit_session("a default of the user's own")


def _texts(window) -> list[str]:
    return [str(w.cget("text")) for w in widgets(window) if w.winfo_class() == "TLabel" and w.winfo_ismapped()]


def test_a_changed_default_is_said_until_it_is_dismissed(main, tmp_path: Path):
    """``unit.efficiency`` of ``model.sqlite`` is 0.9 (FlexTool ships 1): Refresh opens the message list on it, and so does
    opening the project.  "Copy reset command" puts the command for that file on the clipboard.  Dismissed, it stays away
    at Refresh and when the project is opened again, until another default differs too (``unit.min_load`` 0.3, shipped
    empty)."""
    db = tmp_path / "projects" / "P" / SOURCE
    refresh = lambda: press(main.refresh_btn)  # noqa: E731
    title = "A run of this database stops"
    assert main.messages_btn.cget("text") == "Messages"

    _set_default(db, "efficiency", 0.9)
    window = _open_list(main, refresh)
    assert {title, "model.sqlite", "unit.efficiency: 0.9 (FlexTool: 1)"} <= set(_texts(window))
    assert main.messages_btn.cget("text") == "Messages (1)"
    _close_list(window)

    choose(main.project_combo, "Q")
    assert main.messages_btn.cget("text") == "Messages"
    window = _open_list(main, lambda: choose(main.project_combo, "P"))
    assert title in _texts(window)
    main.clipboard_clear()
    main.clipboard_append("before")
    press(buttons(window)["Copy reset command"])
    command = main.clipboard_get()
    assert "flextool.cli.cmd_reset_defaults" in command and str(db.resolve()) in command
    assert "Copied" in buttons(window)

    press(buttons(window)["Dismiss message"])
    assert "No messages." in _texts(window)
    assert main.messages_btn.cget("text") == "Messages"
    _close_list(window)
    refresh()
    choose(main.project_combo, "Q")
    choose(main.project_combo, "P")
    assert main.messages_btn.cget("text") == "Messages"

    _set_default(db, "min_load", 0.3)
    window = _open_list(main, refresh)
    assert "unit.efficiency: 0.9 (FlexTool: 1)\nunit.min_load: 0.3 (FlexTool: empty)" in _texts(window)


# == running ===========================================================================================================


@pytest.mark.parametrize("way", [
    lambda main: press(main.add_to_execution_btn),
    lambda main: key(main.project_combo, "<F9>"),
], ids=["button", "F9"])
def test_the_run_button_and_f9_queue_the_checked_scenarios(main, way: Callable):
    """Only ``high`` is checked: one run waits, and the Execution jobs window that its button opens lists it."""
    assert not enabled(main.add_to_execution_btn)
    _tick(main.available_tree, "high")
    assert main.add_to_execution_btn.cget("text") == "Add 1 checked scenario to\nthe execution list [F9]"
    way(main)
    assert main._progress_queue_label.cget("text") == "1 to run"
    press(main.execution_menu_btn)
    jobs = main.execution_window._job_tree
    assert ["high" in " ".join(map(str, jobs.item(iid, "values"))) for iid in jobs.get_children()] == [True]


def test_the_entries_of_an_available_scenario(main):
    """Both rows selected, right click on one: "Check/uncheck selected" checks both.  A right click on ``high`` alone
    selects it, and "Add selected to execution jobs" queues it only, checked or not."""
    tree = main.available_tree
    tree.selection_set(tree.get_children())
    menu = right_click(tree, row(tree, "high"), "scenario_name")
    assert entries(menu) == ["Check/uncheck selected", "Add selected to execution jobs"]
    choose_entry(menu, "Check/uncheck selected")
    assert column(tree, "check") == [CHECK_ON, CHECK_ON]
    tree.selection_set(())
    menu = right_click(tree, row(tree, "high"), "scenario_name")
    assert selected(tree) == ["high"]
    choose_entry(menu, "Add selected to execution jobs")
    assert [job.scenario_name for job in main.execution_mgr.get_jobs()] == ["high"]
    assert main._progress_queue_label.cget("text") == "1 to run"


# == results ===========================================================================================================


def _shown(main) -> list[str]:
    """The result folder that the open viewer has selected."""
    listbox = main._result_viewer._scenario_listbox
    return [listbox.get(i) for i in listbox.curselection()]


def _view_entry(main, scenario: str) -> None:
    tree = main.executed_tree
    choose_entry(right_click(tree, row(tree, scenario), "scenario_name"), "View results")


@pytest.mark.parametrize("view", [
    lambda main, scenario: click_row(main.executed_tree, row(main.executed_tree, scenario), "view"),
    _view_entry,
], ids=["arrow", "menu"])
def test_view_shows_the_scenario_of_its_row(main, view: Callable):
    """▶ on ``base`` opens the viewer on ``base_1`` and ticks the row.  ``high`` is ticked while the viewer is open;
    ▶ on ``high`` then selects ``high_1``."""
    view(main, "base")
    assert _shown(main) == ["base_1"]
    assert column(main.executed_tree, "check") == [CHECK_ON, CHECK_OFF]
    _tick(main.executed_tree, "high")
    view(main, "high")
    assert _shown(main) == ["high_1"]


def test_the_results_viewer_button_opens_then_updates_the_viewer(main):
    """With ``base`` ticked the viewer lists ``base_1``; the button then reads "Update view scenarios", and after
    ``high`` is ticked it puts ``high_1`` in the open viewer's list."""
    _tick(main.executed_tree, "base")
    assert main.view_results_btn.cget("text") == "Results viewer…"
    press(main.view_results_btn)
    viewer = main._result_viewer
    assert viewer.winfo_viewable()
    assert viewer._scenario_listbox.get(0, "end") == ("base_1",)
    assert main.view_results_btn.cget("text") == "Update view scenarios"
    _tick(main.executed_tree, "high")
    press(main.view_results_btn)
    assert main._result_viewer is viewer
    assert viewer._scenario_listbox.get(0, "end") == ("base_1", "high_1")
    viewer.close()
    main.update()
    assert main.view_results_btn.cget("text") == "Results viewer…"


@pytest.mark.parametrize("view", [
    lambda main, iid: click_row(main.executed_tree, iid, "view"),
    lambda main, iid: choose_entry(right_click(main.executed_tree, iid, "scenario_name"), "Open run log"),
], ids=["arrow", "menu"])
def test_view_of_a_failed_run_opens_its_log(main, tmp_path: Path, view: Callable):
    from flextool.gui.output_log_window import OutputLogWindow
    from flextool.run_record import RUN_LOG_FILE

    folder = make_result(tmp_path / "projects" / "P", "bad_1", "bad", state="failed")
    (folder / RUN_LOG_FILE).write_text("the solver found no solution\n", encoding="utf-8")
    main._refresh_executed_scenarios()
    texts: list[str] = []

    def read(window: OutputLogWindow) -> None:
        texts.extend(w.get("1.0", "end") for w in widgets(window) if isinstance(w, tk.Text))
        window.destroy()

    with in_dialog(main, OutputLogWindow, read):
        view(main, row(main.executed_tree, "bad"))
    assert "the solver found no solution" in texts[0]
    assert main._result_viewer is None


def _delete_entry(main) -> None:
    choose_entry(right_click(main.executed_tree, row(main.executed_tree, "high"), "scenario_name"), "Delete irrevocably")


def _delete_button(main) -> None:
    click_row(main.executed_tree, row(main.executed_tree, "high"), "scenario_name")
    press(main.delete_results_btn)


@pytest.mark.parametrize("way", [_delete_button, _delete_entry], ids=["button", "menu"])
def test_delete_results_removes_the_selected_run(main, tmp_path: Path, way: Callable):
    with boxes(main, "cancel"):
        way(main)
    assert column(main.executed_tree, "scenario_name") == ["base", "high"]
    with boxes(main, "delete") as texts:
        way(main)
    assert texts[0].startswith("Delete these results?") and "high" in texts[0]
    assert column(main.executed_tree, "scenario_name") == ["base"]
    assert [p.name for p in (tmp_path / "projects" / "P" / "output_parquet").iterdir()] == ["base_1"]


def test_the_menu_of_a_run_checks_it(main):
    tree = main.executed_tree
    menu = right_click(tree, row(tree, "high"), "scenario_name")
    assert entries(menu) == ["Check/uncheck selected", "View results", "Delete irrevocably"]
    choose_entry(menu, "Check/uncheck selected")
    assert column(tree, "check") == [CHECK_OFF, CHECK_ON]


#: Gen. button -> (what its job is called, the file its command writes for ``base``).
GENERATED = {
    "scen_plots": ("Scenario pngs", "output_plots/base_1/plot.png"),
    "scen_excel": ("Scenario Excels", "output_excel/output_base_1.xlsx"),
    "scen_csvs": ("Scenario csvs", "output_csv/base_1/table.csv"),
    "comp_plots": ("Comparison pngs", "output_plot_comparisons/plot.png"),
    "comp_excel": ("Comparison Excel", "compare_1_scens.xlsx"),
}


def test_gen_makes_each_output_and_show_opens_it(main, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """``base`` ticked, nothing made yet: every row reads "↻ –".  Each Gen. starts a job with its name, and reads "↻ ✓"
    once the command has written its file.  Show then opens the output's folder (for the csvs of one scenario, its own),
    Open the comparison workbook."""
    project = tmp_path / "projects" / "P"
    opened: list[str] = []
    for name in ("open_folder", "open_file_in_default_app"):
        monkeypatch.setattr(_outputs, name, lambda path: opened.append(path.relative_to(project).as_posix()))
    _tick(main.executed_tree, "base")
    gen = main.output_status_labels
    assert {name: gen[name].cget("text") for name in GENERATED} == dict.fromkeys(GENERATED, "↻ –")

    ran: list[str] = []
    writes = {title: file for title, file in GENERATED.values()}

    def command(_self, job, _cmd, **_kw) -> int:
        ran.append(job.display_name)
        file = project / writes[job.display_name]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"made")
        return 0

    monkeypatch.setattr(ExecutionManager, "stream_child", command)
    for name, (title, _file) in GENERATED.items():
        press(gen[name])
        pump(main, lambda b=gen[name]: enabled(b) and b.cget("text") == "↻ ✓", timeout=20)
        assert ran[-1:] == [title]
    assert len(ran) == 5
    for name in GENERATED:
        press(main.output_action_btns[name])
    assert opened == ["output_plots", "output_excel", "output_csv/base_1", "output_plot_comparisons",
                      "compare_1_scens.xlsx"]


def test_the_gen_marks_are_the_projects_own(main, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The Scenario pngs of ``base`` fail in ``P`` ("↻ ✗") and its csvs are still being made when ``R``, with a run of its
    own, is opened: there no output has failed ("↻ –") and every Gen. can be pressed, also after the stopped command of
    ``P`` has ended."""
    import threading

    make_project(tmp_path, "R", sources={"r.sqlite": ["s"]}, results={"s_1": "s"}, checked_executed_scenarios=["1|s"])
    main._refresh_project_combo()
    _tick(main.executed_tree, "base")
    gen = main.output_status_labels
    stopped = threading.Event()
    workers: list[threading.Thread] = []

    def command(_self, job, _cmd, **_kw) -> int:
        workers.append(threading.current_thread())
        if job.display_name == "Scenario csvs":
            stopped.wait(20)
        return 1

    monkeypatch.setattr(ExecutionManager, "stream_child", command)
    press(gen["scen_plots"])
    pump(main, lambda: gen["scen_plots"].cget("text") == "↻ ✗", timeout=20)
    press(gen["scen_csvs"])
    assert not enabled(gen["scen_csvs"])
    with boxes(main, "stop"):
        choose(main.project_combo, "R")

    def marks() -> dict[str, tuple[str, bool]]:
        return {name: (gen[name].cget("text"), enabled(gen[name])) for name in GENERATED}

    assert column(main.executed_tree, "check") == [CHECK_ON]
    assert marks() == dict.fromkeys(GENERATED, ("↻ –", True))
    stopped.set()
    for worker in workers:
        worker.join(20)
    pump(main, main._main_thread_queue.empty)       # the window has taken what the workers reported
    assert marks() == dict.fromkeys(GENERATED, ("↻ –", True))


def test_the_comparison_database_is_only_opened(main, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Gen. and Open say that a run writes ``results.sqlite``; once it is there, Open hands it to the database editor."""
    with boxes(main, "close", "close") as texts:
        press(main.output_status_labels["comp_spinedb"])
        press(main.output_action_btns["comp_spinedb"])
    assert [text.splitlines()[0] for text in texts] == ["Run the scenarios again to make the results database"] * 2
    results = tmp_path / "projects" / "P" / "results.sqlite"
    results.write_bytes(b"")
    opened: list[Path] = []

    class Editor:
        def poll(self) -> None:
            return None

    monkeypatch.setattr(DbEditorManager, "open_database", lambda self, _url, path: opened.append(path) or Editor())
    press(main.output_action_btns["comp_spinedb"])
    assert [path.name for path in opened] == ["results.sqlite"]


# == project ===========================================================================================================


def test_the_project_list_opens_the_chosen_project(main):
    choose(main.project_combo, "Q")
    assert main.title() == "FlexTool — Q"
    assert column(main.input_sources_tree, "name") == [] and column(main.executed_tree, "scenario_name") == []
    choose(main.project_combo, "P")
    assert main.title() == "FlexTool — P"
    assert column(main.input_sources_tree, "name") == ["model.sqlite"]


def test_the_project_list_shows_all_projects_that_fit(main, tmp_path: Path):
    """Twenty projects, more than the ten rows that a drop-down list has by itself: all are in sight."""
    for n in range(18):
        (tmp_path / "projects" / f"more{n:02}").mkdir()
    main._refresh_project_combo()
    listbox = open_list(main.project_combo)
    assert main.tk.call(listbox, "size") == 20
    assert main.tk.splitlist(main.tk.call(listbox, "yview")) == (0.0, 1.0)
    main.tk.call("ttk::combobox::Unpost", main.project_combo)


@pytest.mark.parametrize("way", [
    lambda main: key(main.project_combo, "<F2>"), lambda main: click_at(main.project_combo, 5, 5, times=2),
], ids=["F2", "double click"])
def test_the_project_list_renames_the_open_project(main, tmp_path: Path, way: Callable):
    def rename(dialog: simpledialog.Dialog) -> None:
        assert dialog.entry.get() == "P"
        dialog.entry.delete(0, "end")
        dialog.entry.insert(0, "P2")
        dialog.ok()

    with in_dialog(main, simpledialog.Dialog, rename):
        way(main)
    assert main.title() == "FlexTool — P2" and main.project_combo.get() == "P2"
    assert sorted(p.name for p in (tmp_path / "projects").iterdir() if p.is_dir()) == ["P2", "Q"]
    assert column(main.executed_tree, "scenario_name") == ["base", "high"]


def test_the_ticks_beside_the_lists_are_the_projects_own(main, tmp_path: Path):
    """Save memory, Debug and the six Auto-gen boxes: each press is in the project's settings at once.  Pressed in ``P``
    they are the other way there, as they were in ``Q``, and still the other way when ``P`` is opened again."""
    side = main.save_memory_cb.master
    ticks = [main.save_memory_cb, *(w for w in widgets(main.output_frame) if w.winfo_class() == "TCheckbutton")]
    debug = {str(w.cget("text")): w for w in widgets(side) if w.winfo_class() == "TRadiobutton"}
    assert len(ticks) == 7 and list(debug) == ["Off", "Basic", "Full"]

    def state() -> tuple[list[bool], list[str]]:
        main.update()
        return [w.instate(["selected"]) for w in ticks], [t for t, w in debug.items() if w.instate(["selected"])]

    def saved(name: str):
        return getattr(load_project_settings(tmp_path / "projects" / "P"), name)

    before = state()
    assert before[1] == ["Off"]
    for mode in ("Full", "Off", "Basic"):
        press(debug[mode])
        assert (state()[1], saved("debug_level")) == ([mode], mode.lower())
    names = ["save_memory", *(f"auto_generate_{output}" for output in (
        "scen_plots", "scen_excels", "scen_csvs", "comp_plots", "comp_spinedb", "comp_excel"))]
    for tick, name, on in zip(ticks, names, before[0], strict=True):
        press(tick)
        assert saved(name) is not on, name
    changed = ([not on for on in before[0]], ["Basic"])
    assert state() == changed
    choose(main.project_combo, "Q")
    assert state() == before
    choose(main.project_combo, "P")
    assert state() == changed


# == the windows that a button opens ===================================================================================


def test_each_button_opens_its_window(main, monkeypatch: pytest.MonkeyPatch):
    """The title of the window that comes with each press; it is closed by its window button."""
    from flextool.update_flextool import install_info

    monkeypatch.setattr(install_info, "check_for_update", lambda: None)
    _tick(main.available_tree, "base")          # Calibrate needs a checked scenario
    opened: dict[str, str] = {}

    def read(name: str) -> Callable:
        def act(window: tk.Toplevel) -> None:
            opened[name] = window.title()
            close_window(window)
        return act

    expected = {
        "solver_opts_btn": "Solver options", "plot_menu_btn": "Plot settings", "calibrate_btn": "Calibrate investments",
        "execution_menu_btn": "Execution Jobs", "update_btn": "Update FlexTool", "messages_btn": "FlexTool messages: P",
        "project_menu_btn": "Project menu", "view_results_btn": "Result Viewer",
    }
    for name in expected:
        with in_dialog(main, tk.Toplevel, read(name)):
            press(getattr(main, name))
    assert opened == expected


def test_the_assistant_buttons_open_its_windows(main):
    """The first press of "AI assistant…" says how it works; ⚙ opens its settings."""
    titles: list[str] = []

    def read(window: tk.Toplevel) -> None:
        titles.append(window.title())
        close_window(window)

    for button in (main._assistant.chat_button, main._assistant.settings_button):
        with in_dialog(main, tk.Toplevel, read):
            press(button)
    assert titles == ["How the AI assistant works", "AI assistant settings"]


def _settings_menu(main) -> tk.Menu:
    before = set(main.winfo_children())
    press(main.ui_settings_btn)
    return posted_menu(main, before)


def test_the_ui_settings_menu(main, open_window):
    """12 pt: the lists' text is 12 pt; the log text follows it (Auto) until it gets 10 pt of its own.  Custom sizes are
    typed.  Light: a box says that a restart is needed.  "Open the execution window …": F9 opens it.  "Reset window
    layout" asks."""
    from tkinter import font as tkfont

    sizes = lambda: (tkfont.nametofont("TkDefaultFont", main).cget("size"),  # noqa: E731
                     tkfont.nametofont("TkFixedFont", main).cget("size"))

    def typed(value: str) -> Callable:
        def act(dialog: simpledialog.Dialog) -> None:
            dialog.entry.delete(0, "end")
            dialog.entry.insert(0, value)
            dialog.ok()
        return act

    menu = _settings_menu(main)
    assert entries(menu) == ["UI font size", "Code/log font size", "Theme",
                             "Open the execution window when a run starts", "Reset window layout"]
    choose_entry(menu, "UI font size", "12 pt")
    assert sizes() == (12, 12)
    choose_entry(_settings_menu(main), "Code/log font size", "10 pt")
    assert sizes() == (12, 10)
    with in_dialog(main, simpledialog.Dialog, typed("7")):
        choose_entry(_settings_menu(main), "UI font size", "Custom...")
    assert sizes() == (7, 10)
    with in_dialog(main, simpledialog.Dialog, typed("11")):
        choose_entry(_settings_menu(main), "Code/log font size", "Custom...")
    assert sizes() == (7, 11)
    choose_entry(_settings_menu(main), "Code/log font size", "Auto (match UI)")
    assert sizes() == (7, 7)

    with boxes(main, "close") as texts:
        choose_entry(_settings_menu(main), "Theme", "Light")
    assert texts[0].startswith("Restart FlexTool to change the theme")

    choose_entry(_settings_menu(main), "Open the execution window when a run starts")
    _tick(main.available_tree, "base")
    press(main.add_to_execution_btn)
    assert main.execution_window is not None and main.execution_window.winfo_viewable()

    with boxes(main, "reset", "close") as texts:
        choose_entry(_settings_menu(main), "Reset window layout")
    assert texts[0].startswith("Reset the window layout?") and texts[1].startswith("Window layout reset")
    assert main.execution_window is None


def test_the_window_button_closes_flextool_and_keeps_the_ticks(main, open_window):
    """The next start opens the project with the scenario still checked."""
    _tick(main.available_tree, "high")
    close_window(main)
    with pytest.raises(tk.TclError):
        main.winfo_exists()
    again = open_window("P")
    assert column(again.available_tree, "check") == [CHECK_OFF, CHECK_ON]
