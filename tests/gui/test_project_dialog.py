"""The project dialog and the text fields, through the window: Create opens, Rename…, Verify…, the first start
(no project made), Ctrl+A, the chooser's Location, the Add dialog's New name and the solver settings' review line.

Expected values by hand:

* Create with ``new1`` typed: the dialog closes and the window has ``new1`` open (``current_project``).
* Rename… of the open ``P`` to ``P2``: ``projects/P2`` exists, ``projects/P`` does not, the window has ``P2`` open;
  a database of ``P`` warned about as newer (``P/input_sources/newer.sqlite``, version 999) is warned under
  ``P2/input_sources/newer.sqlite`` afterwards and nothing else in the set changes (``Q``'s entry stays).
* Rename to ``../x``: refused with the name rule, ``P`` stays.  With a job waiting, or with a database of ``P`` open
  in the database editor (a live process recorded as its editor): refused before the name is asked, ``P`` stays.
* First start on a workspace with no project: once the start-up seeding ends, no project is made (creating the
  project and adding the example database are steps of the tutorial), no project is open, and the Project dialog
  is shown once.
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

import shutil
import subprocess
import sys
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import ttk

import pytest

from flextool.gui.dialogs import message_box
from flextool.gui.dialogs.project_dialog import PROJECT_EDITOR_OPEN, PROJECT_JOBS_RUNNING, ProjectDialog
from flextool.gui.execution_manager import JobType
from flextool.gui.main_window import MainWindow
from flextool.gui.project_utils import list_projects
from tests.gui.assistant.tk_helpers import key, pump
from tests.gui.window_kit import boxes, click_at, close_window, enabled, in_dialog, make_project, press
from tests.test_project_package_cli import db_template  # noqa: F401  (fixture)

pytestmark = pytest.mark.gui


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
def window(open_window, tmp_path: Path, told) -> MainWindow:
    for name in ("P", "Q"):
        make_project(tmp_path, name)
    return open_window("P")


def _with_dialog(main, action) -> None:
    """Press Projects…, run *action(dialog)* once the dialog is up, and close it with Cancel if it is still open."""
    def act(dialog: ProjectDialog) -> None:
        action(dialog)
        if dialog.winfo_exists():
            press(dialog._cancel_btn)

    with in_dialog(main, ProjectDialog, act):
        press(main.project_menu_btn)


def _click(dialog: ProjectDialog, name: str, *, times: int = 1) -> None:
    """A click (*times* 2: a double click) on the project *name* in the list."""
    listbox = dialog._project_listbox
    x, y, _width, height = listbox.bbox(list(listbox.get(0, "end")).index(name))
    click_at(listbox, x + 5, y + height // 2, times=times)


def _rename(dialog: ProjectDialog, old: str, new: str) -> None:
    """Rename… on *old*, type *new*, Enter."""
    _click(dialog, old)
    press(dialog._rename_btn)
    _type_name(dialog, new)


def _type_name(dialog: ProjectDialog, new: str) -> None:
    if dialog._rename_entry is None:
        return      # refused before the name is asked
    dialog._rename_entry.delete(0, "end")
    dialog._rename_entry.insert(0, new)
    key(dialog._rename_entry, "<Return>")


def test_create_opens_the_new_project(window, tmp_path: Path) -> None:
    main = window

    def create(dialog: ProjectDialog) -> None:
        dialog._new_name_var.set("new1")
        press(dialog._create_btn)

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


def test_first_start_makes_no_project_and_shows_the_project_dialog(
        open_window, monkeypatch: pytest.MonkeyPatch, told) -> None:
    import flextool.update_flextool as uf

    monkeypatch.setattr(MainWindow, "_check_polars_async", lambda self: None)
    dialogs: list[str] = []
    monkeypatch.setattr(MainWindow, "_show_project_dialog_if_needed",
                        lambda self: dialogs.append("project dialog"))
    seeded: list[bool] = []
    monkeypatch.setattr(uf, "ensure_runtime_files", lambda progress=None, **_kw: seeded.append(True))
    main = open_window(startup=True)
    _pump(main, 30, until=lambda: main._runtime_files_done.is_set() and dialogs)
    _pump(main, 0.3)
    assert seeded == [True]
    assert list_projects() == []
    assert main.current_project is None
    assert dialogs == ["project dialog"]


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
    host = object.__new__(add_dialog.AddDialog)      # a dialog that is never built
    host._flextool_root, host._input_dir, host.result = tmp_path, input_dir, False
    host.files_to_convert, host.files_to_update_xlsx = [], []
    host._say = lines.append
    typed = {"value": "demand_db"}
    name_var = SimpleNamespace(get=lambda: typed["value"], set=lambda v: typed.update(value=v))
    host._choose_and_copy(tmp_path, name_var)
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
    """Verify… on a package of project P (model.sqlite only), chosen in the file chooser: the last line says OK for its
    files; with one byte of model.sqlite flipped a red problem line names it."""
    from flextool import project_package as pp
    from flextool.gui.dialogs.file_picker import FilePickerDialog
    from flextool.gui.dialogs.project_package_dialog import ERROR_FG, VerifyDialog
    from tests.test_project_package_cli import _rewrite, _tamper

    project = tmp_path / "projects" / "P"
    shutil.copy2(db_template, project / "input_sources" / "model.sqlite")
    good = tmp_path / "out" / "P.flextool.zip"
    manifest = pp.export_project(project, good, [], solver_config_dir=[])
    bad = good.with_name("bad.flextool.zip")
    _rewrite(good, bad, _tamper)
    said: list[tuple[str, bool]] = []

    def choose_file(picker: FilePickerDialog, path: Path) -> None:
        picker._loc_var.set(str(path))
        key(picker._loc_entry, "<Return>")

    def read(report: VerifyDialog) -> None:
        pump(report, lambda: report.report is not None, timeout=30)
        said.append((report.label_texts()[-1], str(report.status_label.cget("foreground")) == ERROR_FG))
        close_window(report)

    def verify(dialog: ProjectDialog) -> None:
        for path in (good, bad):
            with (in_dialog(dialog, VerifyDialog, read),
                  in_dialog(dialog, FilePickerDialog, lambda picker, p=path: choose_file(picker, p))):
                press(dialog._verify_btn)

    _with_dialog(window, verify)
    assert said == [
        (f"OK: {len(manifest.files)} files match their checksums. {pp.CHECKSUM_NOTE}", False),
        ("P/input_sources/model.sqlite: the checksum does not match the manifest (the file is damaged).", True)]


def test_open_and_delete_a_project(window, tmp_path: Path) -> None:
    """"Open the selected project" and a double click open the project; Delete asks, removes its folder and takes it
    from the list."""
    main = window

    def open_q(dialog: ProjectDialog) -> None:
        assert not enabled(dialog._open_btn)
        _click(dialog, "Q")
        press(dialog._open_btn)

    _with_dialog(main, open_q)
    assert main.title() == "FlexTool — Q"
    _with_dialog(main, lambda dialog: _click(dialog, "P", times=2))
    assert main.title() == "FlexTool — P"

    def delete_q(dialog: ProjectDialog) -> None:
        _click(dialog, "Q")
        with boxes(dialog, "delete") as texts:
            press(dialog._delete_btn)
        assert texts[0].startswith("Delete this project?")
        assert dialog._project_listbox.get(0, "end") == ("P",)

    _with_dialog(main, delete_q)
    assert not (tmp_path / "projects" / "Q").exists()
    assert main.title() == "FlexTool — P"


def test_f2_renames_and_export_and_import_open_their_windows(window, tmp_path: Path) -> None:
    from flextool.gui.dialogs.project_package_dialog import ExportDialog, ImportDialog

    opened: list[str] = []

    def close(package: tk.Toplevel) -> None:
        opened.append(type(package).__name__)
        close_window(package)

    def act(dialog: ProjectDialog) -> None:
        _click(dialog, "Q")
        key(dialog._project_listbox, "<F2>")
        _type_name(dialog, "Q2")
        assert dialog._project_listbox.get(0, "end") == ("P", "Q2")
        _click(dialog, "Q2")
        with in_dialog(dialog, ExportDialog, close):
            press(dialog._export_btn)
        with in_dialog(dialog, ImportDialog, close):
            press(dialog._import_btn)

    _with_dialog(window, act)
    assert opened == ["ExportDialog", "ImportDialog"]
    assert (tmp_path / "projects" / "Q2").is_dir()
