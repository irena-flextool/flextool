"""Database extensions in the GUI: the choice for a new database (Add → empty database / Excel) and the extensions
dialog of an input source (right-click → Database extensions…).

Expected schema items follow the tag table of the extensions (``docs/terminal_workflow.md``, Database extensions):
user constraints = the ``constraint`` class; reserves = the ``reserve`` and ``upDown`` classes; transfer physics =
``connection.reactance`` among others; complex investments = ``unit.lifetime_method`` among others; stochastics =
``solve.stochastic_branches`` among others; complex solves = ``solve.decomposition`` among others;
``unit.efficiency`` is core.

Run headless (no Tk on the live display):
    xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_extensions_dialog.py -q --run-gui -n 0
"""
from __future__ import annotations

import logging
import sqlite3
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import pytest

from flextool._resources import package_data_path
from flextool.gui.dialogs import add_dialog, extensions_dialog
from flextool.gui.dialogs.add_dialog import AddDialog
from flextool.gui.dialogs.extensions_dialog import (
    DatabaseExtensionsDialog,
    NewDatabaseExtensionsDialog,
    toggled,
)
from flextool.update_flextool.initialize_database import initialize_database

EVERY = ("complex_investments", "complex_solves", "reserves", "stochastics", "transfer_physics", "user_constraints")
SCHEMA = str(package_data_path("schemas/spinedb_schema.json"))


def _classes(path: Path) -> set[str]:
    con = sqlite3.connect(path)
    try:
        return {name for (name,) in con.execute("SELECT name FROM entity_class")}
    finally:
        con.close()


def _definitions(path: Path) -> set[tuple[str, str]]:
    con = sqlite3.connect(path)
    try:
        return set(con.execute("SELECT c.name, d.name FROM parameter_definition d "
                               "JOIN entity_class c ON c.id = d.entity_class_id"))
    finally:
        con.close()


def _installed(path: Path) -> set[str]:
    con = sqlite3.connect(path)
    try:
        return {name.split(":", 1)[1] for (name,) in
                con.execute("SELECT name FROM metadata WHERE name LIKE 'flextool_extension:%'")}
    finally:
        con.close()


# ── Tk-free: the tick rule and the Add dialog's two paths ─────────────────────


def test_ticking_one_ticks_what_it_needs_and_unticking_one_unticks_what_needs_it():
    deps = {"a": ("b",), "b": (), "c": ()}
    assert toggled({"c"}, "a", True, deps) == {"a", "b", "c"}
    assert toggled({"a", "b", "c"}, "b", False, deps) == {"c"}
    assert toggled({"a", "b"}, "a", False, deps) == {"b"}


def test_every_shipped_extension_is_listed():
    assert extensions_dialog.extension_names() == EVERY


def _adder(tmp_path: Path, name: str) -> SimpleNamespace:
    input_dir = tmp_path / "input_sources"
    input_dir.mkdir()
    var = SimpleNamespace(get=lambda: name)
    return SimpleNamespace(_input_dir=input_dir, _sqlite_name_var=var, _xlsx_name_var=var, result=False,
                           _say=lambda _text: None)


@pytest.fixture()
def quiet_boxes(monkeypatch):
    told: list[str] = []
    monkeypatch.setattr(add_dialog.message_box, "tell", lambda _p, title, *_a, **_k: told.append(title))
    return told


@pytest.mark.parametrize("choice, present, absent, installed", [
    ((), {"unit"}, {"constraint", "reserve", "upDown"}, set()),
    (("reserves",), {"reserve", "upDown"}, {"constraint"}, {"reserves"}),
])
def test_add_empty_database_gets_the_chosen_extensions(tmp_path, monkeypatch, quiet_boxes, choice, present, absent,
                                                       installed):
    asked: list[str] = []
    monkeypatch.setattr(extensions_dialog, "ask_new_database_extensions",
                        lambda _parent, filename: asked.append(filename) or choice)
    adder = _adder(tmp_path, "new")
    AddDialog._on_add_sqlite(adder)
    db = adder._input_dir / "new.sqlite"
    assert asked == ["new.sqlite"] and adder.result is True
    assert present <= _classes(db) and not absent & _classes(db)
    assert ("unit", "efficiency") in _definitions(db)
    assert (("connection", "reactance") in _definitions(db)) is ("transfer_physics" in choice)
    assert (("unit", "lifetime_method") in _definitions(db)) is ("complex_investments" in choice)
    assert (("solve", "stochastic_branches") in _definitions(db)) is ("stochastics" in choice)
    assert (("solve", "decomposition") in _definitions(db)) is ("complex_solves" in choice)
    assert _installed(db) == installed


def test_cancelling_the_choice_creates_no_database(tmp_path, monkeypatch, quiet_boxes):
    monkeypatch.setattr(extensions_dialog, "ask_new_database_extensions", lambda _parent, _filename: None)
    adder = _adder(tmp_path, "new")
    AddDialog._on_add_sqlite(adder)
    assert not (adder._input_dir / "new.sqlite").exists() and adder.result is False and quiet_boxes == []


def _workbook_extension_rows(path: Path) -> set[str]:
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True)
    try:
        return {cell for sheet in book.worksheets for row in sheet.iter_rows(values_only=True) for cell in row
                if isinstance(cell, str) and cell.startswith("flextool_extension:")}
    finally:
        book.close()


@pytest.mark.parametrize("choice, rows", [
    ((), set()),
    (EVERY, {f"flextool_extension:{name}" for name in EVERY}),
])
def test_add_empty_excel_carries_the_chosen_extensions(tmp_path, monkeypatch, quiet_boxes, choice, rows):
    from flextool.gui.dialogs import group_picker

    monkeypatch.setattr(extensions_dialog, "ask_new_database_extensions", lambda _parent, _filename: choice)
    monkeypatch.setattr(group_picker, "GroupPickerDialog", lambda *_a, **_k: SimpleNamespace(result="all"))
    adder = _adder(tmp_path, "new")
    AddDialog._on_add_xlsx(adder)
    assert adder.result is True
    assert _workbook_extension_rows(adder._input_dir / "new.xlsx") == rows


# ── Tk: the two dialogs ───────────────────────────────────────────────────────


@pytest.fixture()
def root():
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("No display available")
    r.withdraw()
    yield r
    r.destroy()


def _ticked(rows) -> set[str]:
    return {name for name, var in rows.vars.items() if var.get()}


def _enabled(rows) -> set[str]:
    return {name for name, box in rows.boxes.items() if not box.instate(["disabled"])}


@pytest.mark.gui
def test_the_new_database_choice_opens_with_every_extension_and_core_only_gives_none(root):
    dialog = NewDatabaseExtensionsDialog(root, "new.sqlite")
    assert _ticked(dialog.rows) == set(EVERY) and _enabled(dialog.rows) == set(EVERY)
    dialog.rows.boxes["reserves"].invoke()                  # untick one
    assert _ticked(dialog.rows) == set(EVERY) - {"reserves"}
    dialog.create()
    assert dialog.result == tuple(name for name in EVERY if name != "reserves")
    dialog = NewDatabaseExtensionsDialog(root, "new.sqlite")
    [b for b in _buttons(dialog) if b.cget("text") == "Core only"][0].invoke()
    dialog.create()
    assert dialog.result == ()
    dialog = NewDatabaseExtensionsDialog(root, "new.sqlite")
    dialog.cancel()
    assert dialog.result is None


def _buttons(widget):
    from tkinter import ttk

    for child in widget.winfo_children():
        if isinstance(child, ttk.Button):
            yield child
        yield from _buttons(child)


@pytest.mark.gui
def test_the_extensions_dialog_adds_the_ticked_extension(root, tmp_path, caplog):
    db = tmp_path / "core.sqlite"
    initialize_database(SCHEMA, str(db), extensions=())
    reported: list[str] = []
    dialog = DatabaseExtensionsDialog(root, db, "core.sqlite", report=reported.append)
    assert _ticked(dialog.rows) == set() and _enabled(dialog.rows) == set(EVERY)
    assert not dialog.add_button.instate(["disabled"])
    dialog.rows.boxes["user_constraints"].invoke()
    with caplog.at_level(logging.INFO, logger=extensions_dialog.logger.name):
        dialog.add()
    assert _installed(db) == {"user_constraints"} and "constraint" in _classes(db)
    assert "reserve" not in _classes(db)
    assert _ticked(dialog.rows) == {"user_constraints"}
    assert _enabled(dialog.rows) == set(EVERY) - {"user_constraints"}
    # The title of the extension (the tag table: user_constraints = "User constraints").
    assert reported == ["Added extensions: User constraints to core.sqlite"]
    assert [r.getMessage() for r in caplog.records] == reported
    dialog.cancel()


@pytest.mark.gui
def test_add_of_two_extensions_writes_one_line_to_the_job_log(root, tmp_path):
    """Reserves and Stochastics ticked on a core-only database (neither needs another): one finished job in the
    Execution window, "Database extensions: core.sqlite", whose log is the one line naming both by title."""
    from flextool.gui.data_models import ProjectSettings
    from flextool.gui.execution_manager import ExecutionManager, JobStatus, JobType

    db = tmp_path / "core.sqlite"
    initialize_database(SCHEMA, str(db), extensions=())
    mgr = ExecutionManager(project_path=tmp_path, settings=ProjectSettings())

    def to_job_log(line: str) -> None:
        mgr.record_finished_job(JobType.MIGRATION, "Database extensions: core.sqlite", f"extensions:{db}", [line],
                                success=True, source_path=db)

    dialog = DatabaseExtensionsDialog(root, db, "core.sqlite", report=to_job_log)
    dialog.rows.boxes["reserves"].invoke()
    dialog.rows.boxes["stochastics"].invoke()
    dialog.add()
    dialog.cancel()
    [job] = mgr.get_jobs()
    assert (job.display_name, job.status) == ("Database extensions: core.sqlite", JobStatus.SUCCESS)
    assert mgr.get_stdout(job.job_id) == ["Added extensions: Reserves, Stochastics to core.sqlite"]


@pytest.mark.gui
def test_the_extensions_dialog_does_not_add_when_the_editor_has_changes(root, tmp_path):
    db = tmp_path / "core.sqlite"
    initialize_database(SCHEMA, str(db), extensions=())
    dialog = DatabaseExtensionsDialog(root, db, "core.sqlite", before_add=lambda: False)
    dialog.rows.boxes["reserves"].invoke()
    dialog.add()
    assert _installed(db) == set() and "reserve" not in _classes(db)
    dialog.cancel()


@pytest.mark.gui
def test_a_full_or_frozen_database_offers_nothing_to_add(root, tmp_path):
    from flextool.update_flextool.frozen import freeze

    full = tmp_path / "full.sqlite"
    initialize_database(SCHEMA, str(full))
    dialog = DatabaseExtensionsDialog(root, full, "full.sqlite")
    assert _ticked(dialog.rows) == set(EVERY) and _enabled(dialog.rows) == set()
    assert dialog.add_button.instate(["disabled"]) and "every extension" in dialog.reason.cget("text")
    dialog.cancel()
    frozen = tmp_path / "frozen.sqlite"
    initialize_database(SCHEMA, str(frozen), extensions=("reserves",))
    freeze(frozen, "Reference")
    dialog = DatabaseExtensionsDialog(root, frozen, "frozen.sqlite")
    assert _ticked(dialog.rows) == {"reserves"} and _enabled(dialog.rows) == set()
    assert dialog.add_button.instate(["disabled"]) and "frozen" in dialog.reason.cget("text")
    dialog.cancel()


def test_the_docs_button_names_a_heading_of_the_gui_page():
    page, _, anchor = extensions_dialog.DOCS.partition("#")
    text = (Path(__file__).resolve().parents[2] / "docs" / page).read_text(encoding="utf-8")
    assert anchor == "database-extensions" and "\n### Database extensions\n" in text


def test_the_window_puts_the_added_line_in_a_finished_job(tmp_path, monkeypatch):
    """Right-click → Database extensions… in the main window: the dialog's report line becomes the log of a finished
    job named after the input source (the window's own wiring; the dialog is replaced by one that reports)."""
    from flextool.gui.data_models import ProjectSettings
    from flextool.gui.execution_manager import ExecutionManager, JobStatus
    from flextool.gui.main_window._source_tree import SourceTreeMixin

    db = tmp_path / "core.sqlite"
    mgr = ExecutionManager(project_path=tmp_path, settings=ProjectSettings())

    class _Reporting:
        def __init__(self, _parent, path, name, before_add=None, report=None):
            report(extensions_dialog.added_line(name, {"reserves"}, {"reserves"}))

        def wait_window(self):
            return None

    monkeypatch.setattr(extensions_dialog, "DatabaseExtensionsDialog", _Reporting)
    window = SimpleNamespace(
        input_source_mgr=SimpleNamespace(resolve_path=lambda _source: db),
        db_editor_mgr=SimpleNamespace(has_uncommitted_changes=lambda _path: False),
        execution_mgr=mgr, _ensure_execution_mgr=lambda: None)
    SourceTreeMixin._on_database_extensions(window, SimpleNamespace(name="core.sqlite"))
    [job] = mgr.get_jobs()
    assert (job.display_name, job.status, job.source_path) == ("Database extensions: core.sqlite", JobStatus.SUCCESS,
                                                               db)
    assert mgr.get_stdout(job.job_id) == ["Added extensions: Reserves to core.sqlite"]


def test_the_added_line_names_the_titles_in_flextool_order_or_says_nothing_was_needed():
    assert (extensions_dialog.added_line("m.sqlite", {"stochastics", "reserves"}, {"stochastics", "reserves"})
            == "Added extensions: Reserves, Stochastics to m.sqlite")
    assert extensions_dialog.added_line("m.sqlite", set(), {"reserves"}) == "m.sqlite already has Reserves"
