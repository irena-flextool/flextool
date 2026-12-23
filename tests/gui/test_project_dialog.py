"""The project dialog and the text fields, through the window: Create opens, Rename…, Verify…, the first start's
tutorial project, Ctrl+A, the chooser's Location, the Add dialog's New name and the solver settings' review line.

Expected values by hand:

* Create with ``new1`` typed: the dialog closes and the window has ``new1`` open (``current_project``).
* Rename… of the open ``P`` to ``P2``: ``projects/P2`` exists, ``projects/P`` does not, the window has ``P2`` open;
  a database of ``P`` warned about as newer (``P/input_sources/newer.sqlite``, version 999) is warned under
  ``P2/input_sources/newer.sqlite`` afterwards and nothing else in the set changes (``Q``'s entry stays).
* Rename to ``../x``: refused with the name rule, ``P`` stays.  With a job waiting, or with a database of ``P`` open
  in the database editor (a live process recorded as its editor): refused before the name is asked, ``P`` stays.
* First start on a workspace with no project, the seeding writing ``templates/examples.sqlite`` (built from
  ``tests/fixtures/tests.json``, 92 scenarios with ``coal`` among them): project ``tutorial`` exists and is open, its
  one input source ``examples.sqlite`` is listed and checked, and of the 92 available scenarios exactly one is
  checked, ``coal``; the Project dialog is not shown.  A second start creates nothing (projects: ``tutorial``) and
  opens ``tutorial`` again.
* Ctrl+A in an entry holding ``old_case``: selection 0..8 (the whole text), the cursor at 8.  In a Text holding
  ``a\\nb``: the selection is ``a\\nb``.
* The chooser: a full path of an existing file typed in Location, then Enter, picks that file.
* The default size of the project dialog shows every button whole: each button's right edge is inside the window.
* Solver settings, On this computer, with ``projects/P/solver_config/highs.opt.review``: the project's folder line
  is followed by "highs.opt.review: Review this file: it came with an imported project. …".

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_project_dialog.py
--run-gui -n 1
"""
from __future__ import annotations

import gc
import shutil
import subprocess
import sys
import time
import tkinter as tk
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from tkinter import ttk

import pytest

from flextool.gui import main_window as main_window_module
from flextool.gui.dialogs import message_box
from flextool.gui.dialogs.project_dialog import PROJECT_EDITOR_OPEN, PROJECT_JOBS_RUNNING, ProjectDialog
from flextool.gui.execution_manager import ExecutionManager, JobType
from flextool.gui.main_window import CHECK_ON
from flextool.gui.project_utils import TUTORIAL_SOURCE, list_projects
from tests.db_utils import json_to_db
from tests.test_project_package_cli import db_template  # noqa: F401  (fixture)

pytestmark = pytest.mark.gui

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "tests.json"
SCENARIOS = 92          # len(tests.json["scenarios"])


def _pump(window: tk.Misc, seconds: float, until=lambda: False) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end and not until():
        window.update()
        time.sleep(0.02)


class _Told(list):
    """The (title, texts) of the boxes shown."""

    def tell(self, _parent, title, *texts, **_kw) -> None:
        self.append((title, texts))


@pytest.fixture
def told(monkeypatch: pytest.MonkeyPatch) -> _Told:
    shown = _Told()
    monkeypatch.setattr(message_box, "tell", shown.tell)
    return shown


@pytest.fixture
def window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, told) -> Iterator[main_window_module.MainWindow]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEXTOOL_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(main_window_module.MainWindow, "_startup", lambda self: None)
    monkeypatch.setattr(ExecutionManager, "start", lambda self: None)
    monkeypatch.setattr(main_window_module.MainWindow, "_open_or_raise_execution_window", lambda self: None)
    for name in ("P", "Q"):
        (tmp_path / "projects" / name / "input_sources").mkdir(parents=True)
        (tmp_path / "projects" / name / "output_parquet").mkdir()
    try:
        main = main_window_module.MainWindow()
    except tk.TclError:
        pytest.skip("No display available")
    try:
        main.update()
        main._switch_project("P")
        main.update()
        yield main
    finally:
        main.destroy()
        gc.collect()


def _with_dialog(main, action) -> None:
    """Open the window's project dialog and run *action(dialog)* once it is up (the dialog waits in its
    constructor)."""
    def drive() -> None:
        dialogs = [w for w in main.winfo_children() if isinstance(w, ProjectDialog)]
        if not dialogs or not dialogs[0].winfo_viewable():
            main.after(50, drive)
            return
        try:
            action(dialogs[0])
        finally:
            if dialogs[0].winfo_exists():
                dialogs[0]._on_cancel()

    main.after(50, drive)
    main._open_project_dialog()
    main.update()


def _select(dialog: ProjectDialog, name: str) -> None:
    names = list(dialog._project_listbox.get(0, "end"))
    dialog._project_listbox.selection_set(names.index(name))
    dialog._update_ok_state()


def _rename(dialog: ProjectDialog, old: str, new: str) -> None:
    """Rename… on *old*, type *new*, Enter."""
    _select(dialog, old)
    dialog._rename_btn.invoke()
    if dialog._rename_entry is None:
        return      # refused before the name is asked
    dialog._rename_entry.delete(0, "end")
    dialog._rename_entry.insert(0, new)
    dialog._finish_inline_rename()


def test_create_opens_the_new_project(window, tmp_path: Path) -> None:
    main = window

    def create(dialog: ProjectDialog) -> None:
        dialog._new_name_var.set("new1")
        dialog._create_btn.invoke()

    _with_dialog(main, create)
    assert (tmp_path / "projects" / "new1").is_dir()
    assert main.current_project == "new1"


def test_rename_moves_the_folder_and_the_window_follows(window, tmp_path: Path) -> None:
    main = window
    projects = (tmp_path / "projects").resolve()
    warned_p = (projects / "P" / "input_sources" / "newer.sqlite", 999)
    warned_q = (projects / "Q" / "input_sources" / "other.sqlite", 998)
    main._newer_warned |= {warned_p, warned_q}

    _with_dialog(main, lambda dialog: _rename(dialog, "P", "P2"))

    assert (tmp_path / "projects" / "P2").is_dir() and not (tmp_path / "projects" / "P").exists()
    assert main.current_project == "P2"
    assert main._newer_warned == {(projects / "P2" / "input_sources" / "newer.sqlite", 999), warned_q}


def test_rename_to_a_path_is_refused(window, tmp_path: Path, told) -> None:
    main = window
    _with_dialog(main, lambda dialog: _rename(dialog, "P", "../x"))
    assert [title for title, _texts in told] == ["Choose another project name"]
    assert (tmp_path / "projects" / "P").is_dir() and not (tmp_path / "x").exists()
    assert main.current_project == "P"


def test_rename_is_refused_while_jobs_wait(window, tmp_path: Path, told) -> None:
    main = window
    main._ensure_execution_mgr()
    main.execution_mgr.add_auxiliary_job(JobType.CONVERSION, "Convert: model.xlsx", "conversion:x", pending=True)
    _with_dialog(main, lambda dialog: _rename(dialog, "P", "P2"))
    assert told == [("Wait for the runs to finish", (PROJECT_JOBS_RUNNING,))]
    assert (tmp_path / "projects" / "P").is_dir() and not (tmp_path / "projects" / "P2").exists()


def test_rename_is_refused_while_a_database_is_open_in_the_editor(window, tmp_path: Path, told,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    main = window
    db = tmp_path / "projects" / "P" / "input_sources" / "model.sqlite"
    db.write_bytes(b"")
    editor = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        main.db_editor_mgr.record_open(db, datetime.now(), editor)
        _with_dialog(main, lambda dialog: _rename(dialog, "P", "P2"))
        assert told == [("Close the database editor first", (PROJECT_EDITOR_OPEN,))]
        # The project list's F2 rename says the same.
        told.clear()
        from flextool.gui.main_window import _project
        asked: list = []
        monkeypatch.setattr(_project.simpledialog, "askstring", lambda *a, **k: asked.append(a) or "P2")
        main._on_combo_rename(None)
        assert told == [("Close the database editor first", (PROJECT_EDITOR_OPEN,))] and asked == []
        assert (tmp_path / "projects" / "P").is_dir() and not (tmp_path / "projects" / "P2").exists()
    finally:
        editor.kill()
        editor.wait()


def test_every_button_of_the_project_dialog_is_whole(window) -> None:
    main = window
    seen: list[tuple[str, int, int]] = []

    def measure(dialog: ProjectDialog) -> None:
        dialog.update_idletasks()
        right = dialog.winfo_rootx() + dialog.winfo_width()
        for button in (dialog._rename_btn, dialog._delete_btn, dialog._export_btn, dialog._verify_btn,
                       dialog._import_btn, dialog._open_btn, dialog._cancel_btn, dialog._create_btn):
            seen.append((button.cget("text"), button.winfo_rootx() + button.winfo_width(), right))
            assert button.winfo_width() >= button.winfo_reqwidth(), button.cget("text")

    _with_dialog(main, measure)
    assert len(seen) == 8
    assert all(edge <= right for _text, edge, right in seen), seen


def test_first_start_opens_the_tutorial_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, told) -> None:
    import flextool.update_flextool as uf

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEXTOOL_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(ExecutionManager, "start", lambda self: None)
    monkeypatch.setattr(main_window_module.MainWindow, "_check_polars_async", lambda self: None)
    dialogs: list[str] = []
    monkeypatch.setattr(main_window_module.MainWindow, "_show_project_dialog_if_needed",
                        lambda self: dialogs.append("project dialog"))
    built = tmp_path / "built.sqlite"
    json_to_db(FIXTURE, built)

    def _seed(progress=None, **_kw) -> None:
        (tmp_path / "templates").mkdir(exist_ok=True)
        if not (tmp_path / "templates" / TUTORIAL_SOURCE).exists():
            shutil.copy2(built, tmp_path / "templates" / TUTORIAL_SOURCE)

    monkeypatch.setattr(uf, "ensure_runtime_files", _seed)

    def start() -> main_window_module.MainWindow:
        try:
            main = main_window_module.MainWindow()
        except tk.TclError:
            pytest.skip("No display available")
        _pump(main, 30, until=lambda: main.current_project is not None and main._runtime_files_done.is_set())
        _pump(main, 0.3)
        return main

    main = start()
    try:
        assert list_projects() == ["tutorial"]
        assert main.current_project == "tutorial"
        assert dialogs == []
        sources = main.input_sources_tree
        rows = [(sources.set(iid, "name"), sources.set(iid, "check")) for iid in sources.get_children()]
        assert rows == [(TUTORIAL_SOURCE, CHECK_ON)]
        available = main.available_tree
        assert len(available.get_children()) == SCENARIOS
        checked = [available.set(iid, "scenario_name") for iid in available.get_children()
                   if available.set(iid, "check") == CHECK_ON]
        assert checked == ["coal"]
    finally:
        main.destroy()
        gc.collect()

    main = start()
    try:
        assert list_projects() == ["tutorial"]
        assert main.current_project == "tutorial"
        assert dialogs == []
    finally:
        main.destroy()
        gc.collect()


def test_ctrl_a_selects_all_in_text_fields(window) -> None:
    main = window
    var = tk.StringVar(master=main, value="old_case")
    entry = ttk.Entry(main, textvariable=var)
    text = tk.Text(main, height=2)
    entry.grid(row=5, column=0)
    text.grid(row=6, column=0)
    text.insert("1.0", "a\nb")
    main.update()
    try:
        entry.focus_force()
        entry.icursor(3)
        main.update()
        entry.event_generate("<Control-Key-a>")
        main.update()
        assert entry.selection_present()
        assert (entry.index("sel.first"), entry.index("sel.last"), entry.index("insert")) == (0, 8, 8)
        text.focus_force()
        main.update()
        text.event_generate("<Control-Key-a>")
        main.update()
        assert text.get("sel.first", "sel.last") == "a\nb"
    finally:
        entry.destroy()
        text.destroy()


def test_a_typed_file_path_in_the_chooser_picks_it(window, tmp_path: Path) -> None:
    from flextool.gui.dialogs.file_picker import FilePickerDialog

    main = window
    target = tmp_path / "elsewhere" / "demand.sqlite"
    target.parent.mkdir()
    target.write_bytes(b"db")
    result: list = []

    def type_path() -> None:
        pickers = [w for w in main.winfo_children() if isinstance(w, FilePickerDialog)]
        if not pickers or not pickers[0].winfo_viewable():
            main.after(50, type_path)
            return
        picker = pickers[0]
        picker._loc_var.set(str(target))
        picker._loc_entry.focus_force()
        picker.update()
        picker._loc_entry.event_generate("<Return>")

    main.after(50, type_path)
    picker = FilePickerDialog(main, initialdir=tmp_path / "projects", multiple=True)
    result.append(picker.result)
    assert result == [[target.resolve()]]


def test_the_new_name_field_is_empty_after_a_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, told) -> None:
    """Copy with ``demand_db`` typed (and answered "update the Excel" for an old workbook): the field is empty
    afterwards, so the next copy does not start from the old name."""
    from types import SimpleNamespace

    from flextool.gui.dialogs import add_dialog

    (tmp_path / "picked").mkdir()
    (tmp_path / "picked" / "seed.sqlite").write_bytes(b"db")
    input_dir = tmp_path / "P" / "input_sources"
    input_dir.mkdir(parents=True)
    monkeypatch.setattr(add_dialog, "FilePickerDialog",
                        lambda *a, **k: SimpleNamespace(result=[str(tmp_path / "picked" / "seed.sqlite")]))
    lines: list[str] = []
    host = SimpleNamespace(_flextool_root=tmp_path, _input_dir=input_dir, result=False, files_to_convert=[],
                           files_to_update_xlsx=[], _say=lines.append)
    typed = {"value": "demand_db"}
    name_var = SimpleNamespace(get=lambda: typed["value"], set=lambda v: typed.update(value=v))
    add_dialog.AddDialog._choose_and_copy(host, tmp_path, name_var)
    assert [p.name for p in input_dir.iterdir()] == ["demand_db.sqlite"]
    assert typed["value"] == ""
    assert lines == ["'demand_db.sqlite' is copied into the project's input sources."]
    assert told == []


def test_solver_settings_name_a_file_waiting_for_review(window, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from flextool.gui.dialogs.local_solver_settings_dialog import HELD_FILE_NOTE, LocalSolverSettingsDialog

    monkeypatch.setenv("FLEXTOOL_USER_HOME", str(tmp_path / "userhome"))
    project = tmp_path / "projects" / "P"
    (project / "solver_config").mkdir()
    (project / "solver_config" / "highs.opt.review").write_text("mip_rel_gap = 0.01\n", encoding="utf-8")
    dialog = LocalSolverSettingsDialog(window, workspace=tmp_path, project=project)
    try:
        lines = dialog.project_folder_label.cget("text").split("\n")
        assert lines[0] == str(project / "solver_config")
        assert lines[1] == "highs.opt.review: " + HELD_FILE_NOTE.split("\n")[0]
        assert "No file there differs" not in dialog.project_folder_label.cget("text")
    finally:
        dialog.cancel()


def test_verify_shows_the_report(window, tmp_path: Path, db_template: Path) -> None:  # noqa: F811
    """Verify… on a package of project P (model.sqlite only): the last line says OK for its files; with one byte of
    model.sqlite flipped a red problem line names it."""
    from flextool import project_package as pp
    from flextool.gui.dialogs.project_package_dialog import ERROR_FG, VerifyDialog
    from tests.test_project_package_cli import _rewrite, _tamper

    main = window
    project = tmp_path / "projects" / "P"
    shutil.copy2(db_template, project / "input_sources" / "model.sqlite")
    good = tmp_path / "out" / "P.flextool.zip"
    manifest = pp.export_project(project, good, [], solver_config_dir=[])
    bad = good.with_name("bad.flextool.zip")
    _rewrite(good, bad, _tamper)

    for path, expected in (
            (good, f"OK: {len(manifest.files)} files match their checksums. {pp.CHECKSUM_NOTE}"),
            (bad, "P/input_sources/model.sqlite: the checksum does not match the manifest (the file is damaged).")):
        dialog = VerifyDialog(main, path)
        try:
            _pump(main, 30, until=lambda d=dialog: d.report is not None)
            assert dialog.label_texts()[-1] == expected
            if path is bad:
                assert str(dialog.status_label.cget("foreground")) == ERROR_FG
        finally:
            dialog.cancel()

