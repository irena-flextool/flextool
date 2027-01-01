"""The window's Excel conversion jobs end, whatever happens: a failed step of "Update" ends its job as failed, and
an xlsx pre-conversion that a project switch dropped neither crashes nor touches the window that follows.

An update leaves out the empty sheets and columns of a workbook whose navigate sheet says that its export did, and of no
other; "Convert" to Excel does with its check box ticked.

"Update" of ``old.xlsx`` (data version 80) keeps the workbook as it was, as ``old.v80.bak.xlsx``, and replaces
``old.xlsx`` with the export only when the export succeeded: after a failed export ``old.xlsx`` still holds its
bytes and no copy is made; the export's work file never stays behind in ``intermediate/``.

Tk-free: the methods run unbound on stand-in hosts, the child processes are stand-ins and the worker threads run
when the test says.  "Update" runs three children: the import, the migration (``flextool-migrate-database
--new-database``, so the notes of its steps are in the job log) and the export.  Expected values by hand: a step that
exits 1 → the job finished once, as failed, and the input list refreshed once; before, the job stayed RUNNING (no
finish) and nothing was posted.
"""
from __future__ import annotations

import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import openpyxl
import pytest

import flextool.process_inputs as process_inputs
import flextool.process_inputs.workbook_import as workbook_import
from flextool.gui.main_window import _conversion
from flextool.gui.main_window._conversion import ConversionMixin


class _Manager:
    """The parts of ExecutionManager the conversion jobs use."""

    def __init__(self, returncodes: list[int] = ()) -> None:
        self._lock = threading.Lock()
        self._converted_xlsx: set[Path] = set()
        self.finished: list[tuple[int, bool]] = []
        self.lines: list[str] = []
        self.cmds: list[list[str]] = []
        self._codes = iter(returncodes)

    def stream_child(self, job, cmd, **_kwargs) -> int:
        """Each started child prints one line and exits with the next code of *returncodes*."""
        self.cmds.append(list(cmd))
        self.append_stdout(job.job_id, "a line")
        return next(self._codes)

    def add_auxiliary_job(self, _type, _label, _key, **_kwargs):
        return SimpleNamespace(job_id=7, process=None)

    def append_stdout(self, _job_id: int, line: str) -> None:
        self.lines.append(line)

    def finish_job(self, job_id: int, ok: bool) -> None:
        self.finished.append((job_id, ok))


class _Thread:
    """Keeps the worker; ``run_now`` runs it (``start`` does, unless *deferred*)."""

    started: list["_Thread"] = []
    deferred = False

    def __init__(self, target, daemon: bool = False) -> None:
        self._target = target

    def start(self) -> None:
        _Thread.started.append(self)
        if not _Thread.deferred:
            self._target()

    def run_now(self) -> None:
        self._target()


@pytest.fixture(autouse=True)
def _threads(monkeypatch: pytest.MonkeyPatch):
    _Thread.started = []
    _Thread.deferred = False
    monkeypatch.setattr(_conversion.threading, "Thread", _Thread)


@pytest.mark.parametrize("returncodes", [[1], [0, 1], [0, 0, 1]],
                         ids=["import fails", "migration fails", "export fails"])
def test_a_failed_update_step_ends_the_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncodes) -> None:
    project = tmp_path / "projects" / "P"
    (project / "input_sources").mkdir(parents=True)
    (project / "input_sources" / "old.xlsx").write_bytes(b"xlsx")
    monkeypatch.setattr(_conversion, "get_projects_dir", lambda: tmp_path / "projects")
    monkeypatch.setattr(process_inputs, "detect_excel_format",
                        lambda _p: process_inputs.ExcelFormatInfo(process_inputs.ExcelFormat.SELF_DESCRIBING))
    plan = SimpleNamespace(module="importer", import_args=lambda *_a: [], migrate_after=True)
    monkeypatch.setattr(workbook_import, "plan_workbook_import", lambda *_a: plan)
    monkeypatch.setattr(workbook_import, "prepare_import_database", lambda *_a: None)

    manager = _Manager(returncodes)
    posted: list = []
    host = SimpleNamespace(
        current_project="P", execution_mgr=manager, execution_window=None,
        _ensure_execution_mgr=lambda: None, _show_job=lambda *_a: None,
        _refresh_input_sources=lambda: None, post_to_main=lambda fn, *args: posted.append(fn),
    )
    ConversionMixin._update_xlsx_version(host, "old.xlsx")

    assert manager.finished == [(7, False)]
    assert posted == [host._refresh_input_sources]


class _ExportingManager(_Manager):
    """The export child (the command with ``--units-row``) writes its target, the path before that flag."""

    def stream_child(self, job, cmd, **kwargs) -> int:
        code = super().stream_child(job, cmd, **kwargs)
        if "--units-row" in cmd and code == 0:
            Path(cmd[cmd.index("--units-row") - 1]).write_bytes(b"updated")
        return code


@pytest.mark.parametrize("returncodes", [[0, 0, 0], [0, 0, 1]], ids=["export succeeds", "export fails"])
def test_an_update_keeps_the_old_workbook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncodes) -> None:
    project = tmp_path / "projects" / "P"
    (project / "input_sources").mkdir(parents=True)
    workbook = project / "input_sources" / "old.xlsx"
    workbook.write_bytes(b"version 80")
    monkeypatch.setattr(_conversion, "get_projects_dir", lambda: tmp_path / "projects")
    monkeypatch.setattr(process_inputs, "detect_excel_format",
                        lambda _p: process_inputs.ExcelFormatInfo(process_inputs.ExcelFormat.SELF_DESCRIBING, 80))
    plan = SimpleNamespace(module="importer", import_args=lambda *_a: [], migrate_after=True)
    monkeypatch.setattr(workbook_import, "plan_workbook_import", lambda *_a: plan)
    monkeypatch.setattr(workbook_import, "prepare_import_database", lambda *_a: None)

    manager = _ExportingManager(returncodes)
    host = SimpleNamespace(
        current_project="P", execution_mgr=manager, execution_window=None,
        _ensure_execution_mgr=lambda: None, _show_job=lambda *_a: None,
        _refresh_input_sources=lambda: None, post_to_main=lambda fn, *args: None,
    )
    ConversionMixin._update_xlsx_version(host, "old.xlsx")

    kept = project / "input_sources" / "old.v80.bak.xlsx"
    migrate = manager.cmds[1]
    assert migrate[-3] == "flextool.cli.cmd_migrate_database" and migrate[-1] == "--new-database"
    assert Path(migrate[-2]).name == "temp_import.sqlite"
    if returncodes == [0, 0, 0]:
        assert manager.finished == [(7, True)]
        assert workbook.read_bytes() == b"updated"
        assert kept.read_bytes() == b"version 80"
    else:
        assert manager.finished == [(7, False)]
        assert workbook.read_bytes() == b"version 80"
        assert not kept.exists()
    assert list((project / "intermediate").iterdir()) == []


def _workbook(path: Path, rows: list[tuple[str, str]]) -> None:
    """A self-describing workbook of data version 80 with only its navigate sheet, *rows* below the version."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "navigate"
    for row, (name, value) in enumerate([("FlexTool DB version:", 80), *rows], start=15):
        sheet.cell(row=row, column=6, value=name)
        sheet.cell(row=row, column=7, value=value)
    book.save(path)


@pytest.mark.parametrize(("rows", "flags"), [
    ([], []),
    ([("flextool_behaviour_change:v77", "77")], []),
    ([("flextool_export:omit_empty_sheets", "yes")], ["--omit-empty-sheets"]),
    ([("flextool_export:omit_empty_columns", "yes")], ["--omit-empty-columns"]),
    ([("flextool_behaviour_change:v77", "77"), ("flextool_export:omit_empty_sheets", "yes"),
      ("flextool_export:omit_empty_columns", "yes")], ["--omit-empty-sheets", "--omit-empty-columns"]),
    ([("flextool_export:another", "yes")], []),     # only the flags FlexTool knows reach the command
], ids=["no rows", "a marker", "sheets", "columns", "both", "unknown"])
def test_an_update_keeps_the_form_of_the_workbook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows, flags) -> None:
    """The navigate sheet of the old workbook names the omit flags of its export; the export of the update gets them."""
    project = tmp_path / "projects" / "P"
    (project / "input_sources").mkdir(parents=True)
    _workbook(project / "input_sources" / "old.xlsx", rows)
    monkeypatch.setattr(_conversion, "get_projects_dir", lambda: tmp_path / "projects")
    monkeypatch.setattr(workbook_import, "prepare_import_database", lambda *_a: None)
    manager = _ExportingManager([0, 0, 0])
    host = SimpleNamespace(
        current_project="P", execution_mgr=manager, execution_window=None,
        _ensure_execution_mgr=lambda: None, _show_job=lambda *_a: None,
        _refresh_input_sources=lambda: None, post_to_main=lambda fn, *args: None,
    )
    ConversionMixin._update_xlsx_version(host, "old.xlsx")

    assert manager.finished == [(7, True)]
    export = manager.cmds[2]
    assert "flextool.cli.cmd_export_to_tabular" in export
    assert export[export.index("--units-row"):] == ["--units-row", *flags]


@pytest.mark.parametrize(("ticked", "flags"), [(False, []), (True, ["--omit-empty-sheets", "--omit-empty-columns"])])
def test_convert_to_excel_leaves_out_what_is_not_needed_when_asked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ticked: bool, flags: list[str]) -> None:
    project = tmp_path / "projects" / "P"
    (project / "input_sources").mkdir(parents=True)
    (project / "input_sources" / "model.sqlite").write_bytes(b"")
    monkeypatch.setattr(_conversion, "get_projects_dir", lambda: tmp_path / "projects")
    options: list[str] = []
    monkeypatch.setattr(_conversion.message_box, "ask_with_option",
                        lambda *_a, option, **_k: options.append(option) or ("convert", ticked))
    commands: list[list[str]] = []
    host = SimpleNamespace(current_project="P", _resolve_file_conflict=lambda _p: True,
                           _run_conversion_subprocess=lambda cmd, *_a, **_k: commands.append(cmd))
    ConversionMixin._convert_sqlite_to_xlsx(host, "model.sqlite")
    assert options == ["Only needed sheets and parameters"]
    [cmd] = commands
    assert cmd[-2 - len(flags):] == [str(project / "intermediate" / "model.convert.xlsx"), "--units-row", *flags]


@pytest.mark.parametrize("returncode", [0, 1], ids=["exported", "refused"])
def test_the_workbook_to_replace_stays_until_the_export_is_complete(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int) -> None:
    """The user answers "Replace it"; an export that is refused (changed defaults, say) leaves the old workbook."""
    project = tmp_path / "projects" / "P"
    (project / "input_sources").mkdir(parents=True)
    database, workbook = (project / "input_sources" / name for name in ("model.sqlite", "model.xlsx"))
    database.write_bytes(b"")
    workbook.write_bytes(b"old")
    monkeypatch.setattr(_conversion, "get_projects_dir", lambda: tmp_path / "projects")
    monkeypatch.setattr(_conversion.message_box, "ask_with_option", lambda *_a, **_k: ("convert", False))

    class Exporting(_Manager):
        def stream_child(self, job, cmd, **kwargs):
            assert workbook.read_bytes() == b"old"
            if returncode == 0:
                Path(cmd[cmd.index("--units-row") - 1]).write_bytes(b"new")
            return super().stream_child(job, cmd, **kwargs)

    manager = Exporting([returncode])
    host = SimpleNamespace(current_project="P", execution_mgr=manager, execution_window=None,
                           _ask_file_conflict=lambda _p: "overwrite", _ensure_execution_mgr=lambda: None,
                           _show_job=lambda *_a: None, _refresh_input_sources=lambda: None,
                           post_to_main=lambda fn, *args: fn(*args))
    for name in ("_resolve_file_conflict", "_run_conversion_subprocess", "_conversion_finished", "_move_to_converted"):
        setattr(host, name, getattr(ConversionMixin, name).__get__(host))
    ConversionMixin._convert_sqlite_to_xlsx(host, "model.sqlite")

    assert workbook.read_bytes() == (b"old" if returncode else b"new")
    assert database.exists() == bool(returncode)
    assert not list((project / "intermediate").iterdir())


def test_a_workbook_that_is_open_elsewhere_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows refuses to replace a file that Excel has open: the message names the workbook, and speaks of no database."""
    project = tmp_path / "projects" / "P"
    (project / "input_sources").mkdir(parents=True)
    (project / "input_sources" / "model.sqlite").write_bytes(b"")
    workbook = project / "input_sources" / "model.xlsx"
    workbook.write_bytes(b"old")
    monkeypatch.setattr(_conversion, "get_projects_dir", lambda: tmp_path / "projects")
    monkeypatch.setattr(_conversion.message_box, "ask_with_option", lambda *_a, **_k: ("convert", False))

    def in_use(_from, _to):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(_conversion.os, "replace", in_use)
    manager = _Manager([0])
    host = SimpleNamespace(current_project="P", execution_mgr=manager, execution_window=None,
                           _ask_file_conflict=lambda _p: "overwrite", _ensure_execution_mgr=lambda: None,
                           _show_job=lambda *_a: None, _refresh_input_sources=lambda: None,
                           post_to_main=lambda fn, *args: fn(*args))
    for name in ("_resolve_file_conflict", "_run_conversion_subprocess", "_conversion_finished", "_move_to_converted"):
        setattr(host, name, getattr(ConversionMixin, name).__get__(host))
    ConversionMixin._convert_sqlite_to_xlsx(host, "model.sqlite")
    assert manager.lines[-1] == (
        "\nmodel.xlsx could not be replaced and is as it was: close the programs that use it and convert again.")
    assert manager.finished == [(7, False)] and workbook.read_bytes() == b"old"
    assert not any("database" in line.lower() for line in manager.lines[-2:])


def test_a_dropped_preconversion_ends_on_its_own_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A conversion of ``model.xlsx`` runs; "Stop and switch" drops the window's manager (``execution_mgr = None``)
    before the killed importer's output ends.  The worker finishes the job on the manager it started with (before:
    ``AttributeError`` on ``None``, the completion never posted), and the posted completion is ignored by the
    window that now has no (or another) manager: the next conversion does not start and nothing fails."""
    project = tmp_path / "projects" / "P"
    xlsx = project / "input_sources" / "model.xlsx"
    xlsx.parent.mkdir(parents=True)
    xlsx.write_bytes(b"xlsx")
    monkeypatch.setattr(_conversion, "get_projects_dir", lambda: tmp_path / "projects")
    plan = SimpleNamespace(module="importer", import_args=lambda *_a: [], migrate_after=False)
    monkeypatch.setattr(workbook_import, "plan_workbook_import", lambda *_a: plan)
    monkeypatch.setattr(workbook_import, "prepare_import_database", lambda *_a: None)
    _Thread.deferred = True

    manager = _Manager([-9])
    posted: list = []
    started_next: list = []
    host = SimpleNamespace(
        current_project="P", execution_mgr=manager, execution_window=None,
        _xlsx_conversion_queue=[("model.xlsx", xlsx)], _show_job=lambda *_a: None,
        post_to_main=lambda fn, *args: posted.append((fn, args)),
        _xlsx_convert_next=lambda: started_next.append(1),
        _xlsx_preconversion_done=lambda success: started_next.append(success),
        _xlsx_converting_sources={xlsx},
    )
    host._xlsx_one_source_finished = lambda *args: ConversionMixin._xlsx_one_source_finished(host, *args)
    ConversionMixin._xlsx_convert_next(host)

    host.execution_mgr = None                   # "Stop and switch"
    _Thread.started[0].run_now()

    assert manager.finished == [(7, False)]
    [(fn, args)] = posted
    fn(*args)
    assert started_next == []


_REFUSED = ["Reading Excel: book.xlsx", "The database refuses 2 items of the workbook:", "  - sheet 'node_c', cell C6: first", "  - sheet 'node_c', cell D7: second",
            "The rest that can be written: 3 values, 3 entities, 1 alternative and 0 scenarios.", "Nothing was written."]


def test_the_dialog_names_what_goes_with_the_refused_items_and_ends_a_very_long_list(monkeypatch):
    """The list of the import between its first and its last line, 200 lines at most; the log of the job has the whole one."""
    boxes = []
    monkeypatch.setattr(_conversion.message_box, "ask", lambda _window, _title, *paragraphs, **_options: boxes.append(paragraphs))
    left_out = ["Left out with them, because it needs something that is refused: 1 item:", "  - sheet 'unit_c', cell D4: unit 'west': needs it"]
    long = [f"  - item {at}" for at in range(250)]
    for lines in ([*_REFUSED[1:4], *left_out, _REFUSED[4]], [_REFUSED[1], *long, _REFUSED[4]]):
        _conversion._ask_about_refused(None, "book.xlsx", lines, queue.Queue())
    (_said, short, rest, _yet), (_said, shortened, _rest, _yet) = boxes
    assert short.splitlines() == ["sheet 'node_c', cell C6: first", "sheet 'node_c', cell D7: second", left_out[0], left_out[1][4:]]
    assert rest == _REFUSED[4]
    assert shortened.splitlines()[199:] == ["item 199", "... and 50 more lines", "The log of the job has the whole list."]
    cells = "sheet 'x', cells " + ", ".join(f"D{row}" for row in range(4, 2004, 2)) + ": a fault (1000 items)"
    line, where = _conversion._refused_for_dialog([f"  - {cells}"])
    assert (line[:21], line[-20:], len(line), where) == ("sheet 'x', cells D4, ", "a fault (1000 items)", 405, "The log of the job has the whole list.")


@pytest.mark.parametrize(("lines", "code", "answer", "asked", "ends", "runs"), [
    (_REFUSED, 3, "rest", True, 0, [["import"], ["import", "--skip-refused"]]),
    (_REFUSED, 3, None, True, 3, [["import"]]),
    (["Import complete!"], 0, "rest", False, 0, [["import"]]),
    (["Traceback"], 1, "rest", False, 1, [["import"]]),
    ([_REFUSED[1], _REFUSED[2]], 3, "rest", False, 3, [["import"]]),            # nothing would be left
], ids=["yes", "no", "nothing refused", "another failure", "no rest"])
def test_the_user_is_asked_about_refused_items(monkeypatch, lines, code, answer, asked, ends, runs):
    """The dialog has the list of the import, and only a yes runs the import once more, without the refused items."""
    boxes, cmds, codes = [], [], iter([code, 0])

    def child(_job, cmd, *, cwd, on_line=lambda _line: None):
        cmds.append(cmd)
        for line in lines:
            on_line(line)
        return next(codes)

    def ask(_window, title, *paragraphs, buttons, **_options):
        boxes.append((title, paragraphs))
        assert dict(buttons) == {"Write the rest": "rest", "Cancel": None}
        return answer

    monkeypatch.setattr(_conversion.message_box, "ask", ask)
    window = SimpleNamespace(post_to_main=lambda function, *args: function(*args))
    manager = SimpleNamespace(stream_child=child, append_stdout=lambda *_line: None)
    assert _conversion.import_asking(window, manager, SimpleNamespace(job_id=7), ["import"], "book.xlsx", Path()) == ends
    assert cmds == runs
    assert len(boxes) == asked
    if asked:
        (title, (said, items, rest, nothing_yet)), = boxes
        assert isinstance(items, _conversion.message_box.NameList)          # (the box scrolls a long one)
        assert (title, said) == ("Write the rest of the workbook?", "The database refuses some items of 'book.xlsx':")
        assert items == "sheet 'node_c', cell C6: first\nsheet 'node_c', cell D7: second"
        assert rest.splitlines()[0] == _REFUSED[4]
        assert nothing_yet.startswith("Until you answer, nothing is written.")
