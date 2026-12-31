"""What an executed row says about its run, and what the window keeps about runs their folder cannot tell.

* Input changed after the run: ``run_record.input_change`` (one check for the window, the package and the
  assistant) and the italic row with its tooltip.
* The orange row: only warnings that change what the model did (``WarningSpec.changes_model``) count; with a
  changed input too the row is orange and italic and its tooltip says both.
* A failed run that never made its result folder stays a red row that says why; a run whose final record could not
  be written is failed with that reason, never "may still be running elsewhere".
* A job stopped from the window ends its log with the reason.

The engine of the manager tests is ``tests/run_record/_stub_engine.py`` (as in ``test_run_record_gui.py``); the
Tk tests bind ``MainWindow`` methods to a bare Tk root (run them under ``xvfb-run -a``).  Expected texts are written
from the records the tests write.
"""
from __future__ import annotations

import errno
import os
import socket
import sys
import tkinter as tk
import tkinter.font as tkfont
from datetime import datetime
from pathlib import Path
from tkinter import ttk
from types import MethodType

import pytest

from flextool import run_record
from flextool.gui import execution_manager as em
from flextool.gui import main_window as mw
from flextool.gui.data_models import ProjectSettings, SourceRecord
from flextool.gui.execution_manager import ExecutionJob, ExecutionManager, JobStatus, JobType, _outcomes
from flextool.gui.execution_manager import _commands
from flextool.gui.scenario_lists import ExecutedScenarioManager, executed_row_state
from flextool.project_package import _runs as package_runs
from flextool.run_record import write_status_atomic
from flextool.run_record._status import _host_key
from tests.db_utils import new_db

STUB = Path(__file__).resolve().parents[1] / "run_record" / "_stub_engine.py"
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "tests.json"


def _iso(*args: int) -> str:
    return datetime(*args).astimezone().isoformat(timespec="seconds")


def _stamp(*args: int) -> float:
    return datetime(*args).timestamp()


# ---------------------------------------------------------------------------
# Input changed after the run
# ---------------------------------------------------------------------------

def test_input_change_compares_the_file_the_run_read(tmp_path):
    sqlite = tmp_path / "input.sqlite"
    sqlite.write_bytes(b"db")
    os.utime(sqlite, (_stamp(2026, 11, 5, 10, 40), _stamp(2026, 11, 5, 10, 40)))
    record = {"started_at": _iso(2026, 11, 5, 10, 40), "input": {"db_mtime": _iso(2026, 11, 5, 10, 40)}}

    same = run_record.input_change(record, sqlite)
    assert same is not None and not same.changed
    os.utime(sqlite, (_stamp(2026, 11, 5, 10, 52), _stamp(2026, 11, 5, 10, 52)))
    assert run_record.input_change(record, sqlite).changed
    # A run of a spreadsheet recorded the spreadsheet's time: the database it read does not count.
    book = tmp_path / "input.xlsx"
    book.write_bytes(b"xlsx")
    os.utime(book, (_stamp(2026, 11, 5, 10, 30), _stamp(2026, 11, 5, 10, 30)))
    sheet_record = {"input": {"source_file": str(book), "source_file_mtime": _iso(2026, 11, 5, 10, 30),
                              "db_mtime": _iso(2026, 11, 5, 9, 0)}}
    assert not run_record.input_change(sheet_record, book, sqlite).changed
    # Cannot be told: no record, no input part, no source file, a file that is gone.
    assert run_record.input_change(None, sqlite) is None
    assert run_record.input_change({"state": "succeeded"}, sqlite) is None
    assert run_record.input_change(record, None) is None
    assert run_record.input_change(record, tmp_path / "gone.sqlite") is None


@pytest.fixture
def project(tmp_path) -> tuple[Path, ProjectSettings]:
    """A project with the fixture database as source 1 (saved at 10:40) and a run of its ``coal`` scenario that
    read it then: the folder ``output_parquet/coal`` (the bare name source 1 owns)."""
    sources = tmp_path / "input_sources"
    sources.mkdir()
    db = sources / "tests.sqlite"
    new_db(db, FIXTURE)
    os.utime(db, (_stamp(2026, 11, 5, 10, 40), _stamp(2026, 11, 5, 10, 40)))
    settings = ProjectSettings()
    settings.input_source_numbers = {"input_sources/tests.sqlite": 1}
    settings.source_registry = {"1": SourceRecord(name="tests.sqlite", path="input_sources/tests.sqlite")}
    settings.bare_output_owners = {"coal": 1}
    folder = tmp_path / "output_parquet" / "coal"
    folder.mkdir(parents=True)
    (folder / "unit_flow.parquet").write_bytes(b"PAR1")
    write_status_atomic(folder, {
        "run_id": "run-coal", "state": "succeeded",
        "started_at": _iso(2026, 11, 5, 10, 40), "finished_at": _iso(2026, 11, 5, 10, 41),
        "input": {"db_url": f"sqlite:///{db}", "db_path": str(db), "db_mtime": _iso(2026, 11, 5, 10, 40),
                  "scenario": "coal", "source_file": None, "source_file_mtime": None},
        "outputs": {"parquet_state": "written", "results_format": run_record.RESULTS_FORMAT},
        "warnings": [],
    })
    return tmp_path, settings


def _row(project_dir: Path, settings: ProjectSettings):
    (info,) = ExecutedScenarioManager(project_dir, settings).scan_executed()
    return info


def test_a_run_whose_input_file_changed_is_italic_and_says_when(project):
    project_dir, settings = project
    info = _row(project_dir, settings)
    state = executed_row_state(info)
    # Unchanged: no tag, no tooltip.
    assert (state.tags, state.tooltip) == ((), None)
    unchanged = package_runs._run_is_stale(
        project_dir, "coal", {"input_source_numbers": settings.input_source_numbers, "bare_output_owners": {"coal": 1}})
    assert unchanged is False

    db = project_dir / "input_sources" / "tests.sqlite"
    os.utime(db, (_stamp(2026, 11, 5, 10, 52), _stamp(2026, 11, 5, 10, 52)))
    state = executed_row_state(_row(project_dir, settings))
    assert state.tags == ("input_changed",)
    assert state.tooltip == ("The input file changed after this run (run 10:40, file 10:52); FlexTool cannot tell "
                             "which scenarios the change affects.")
    # The package export reads the same check (its source registry as settings.yaml holds it).
    assert package_runs._run_is_stale(
        project_dir, "coal",
        {"source_registry": {"1": {"name": "tests.sqlite", "path": "input_sources/tests.sqlite"}},
         "bare_output_owners": {"coal": 1}}) is True


def test_only_warnings_that_change_the_model_count(project):
    project_dir, settings = project
    folder = project_dir / "output_parquet" / "coal"
    record = run_record.read_status_file(folder)
    record["warnings"] = [
        {"level": "WARNING", "logger": "flextool.warnings", "code": "W-0303", "cases": 1, "lines": 1,
         "message": "Warning: node's units and connections only bring energy into it ('west') [W-0303]"},
        # Only the dispatch plot is affected (the model is not): not counted.
        {"level": "WARNING", "logger": "flextool.warnings", "code": "W-0003", "cases": 2, "lines": 1,
         "message": "Warning: flow is in several dispatch-plot flowGroups (counted twice) (2 cases, e.g. 'a') "
                    "[W-0003]"},
        {"level": "WARNING", "logger": "root", "message": "an uncoded warning"},
    ]
    write_status_atomic(folder, record)

    state = executed_row_state(_row(project_dir, settings))
    assert state.tags == ("warned",)
    assert state.tooltip == ("1 warning that changes what the model did:\n"
                             "  W-0303 node's units and connections only bring energy into it ('west')")

    # Its input file changed after the run as well: orange and italic, the tooltip says both.
    db = project_dir / "input_sources" / "tests.sqlite"
    os.utime(db, (_stamp(2026, 11, 5, 10, 52), _stamp(2026, 11, 5, 10, 52)))
    state = executed_row_state(_row(project_dir, settings))
    assert state.tags == ("warned", "input_changed")
    assert state.tooltip == ("1 warning that changes what the model did:\n"
                             "  W-0303 node's units and connections only bring energy into it ('west')\n"
                             "The input file changed after this run (run 10:40, file 10:52); FlexTool cannot tell "
                             "which scenarios the change affects.")


def test_the_warning_outcomes_follow_the_principles():
    """The outcomes of ``specs`` "warning principles" that the registry carries: shown warnings (CHANGES_MODEL),
    log warnings, and codes retired because they became errors or no warning."""
    from flextool.run_warnings.registry import CHANGES_MODEL, RETIRED, WARNINGS

    shown = {"W-0206", "W-0210", "W-0228", "W-0530", "W-0584",           # moved in
             "W-0101", "W-0103", "W-0109", "W-0231", "W-0214", "W-0536", "W-0580", "W-0660"}
    log = {"W-0500", "W-0504", "W-0506", "W-0508", "W-0523", "W-0524", "W-0525",
           "W-0535", "W-0587", "W-0593", "W-0112"}
    retired = {"W-0200", "W-0201", "W-0202", "W-0207", "W-0308", "W-0589", "W-0590", "W-0591",   # no warning
               "W-0110", "W-0306", "W-0491",                                                    # a default applies
               "W-0309", "W-0311", "W-0312", "W-0400", "W-0402", "W-0102"}                                         # errors
    assert shown <= set(CHANGES_MODEL) and all(WARNINGS[code].changes_model for code in shown)
    assert not log & set(CHANGES_MODEL) and log <= set(WARNINGS)
    assert retired <= RETIRED and not retired & set(WARNINGS) and not retired & set(CHANGES_MODEL)
    assert WARNINGS["W-0214"].message == "min_share_of_min_load below 1 does not lower the minimum load"


# ---------------------------------------------------------------------------
# Runs the folder cannot tell about, and stopped jobs
# ---------------------------------------------------------------------------

@pytest.fixture
def manager(tmp_path, monkeypatch) -> ExecutionManager:
    monkeypatch.setattr(em, "scope_command", list)
    monkeypatch.setattr(_commands, "scope_command", list)
    (tmp_path / "output_parquet").mkdir()
    return ExecutionManager(project_path=tmp_path, settings=ProjectSettings())


def _stub_job(manager: ExecutionManager, subdir: str, mode: str) -> ExecutionJob:
    folder = manager.project_path / "output_parquet" / subdir
    job = ExecutionJob(job_id=0, job_type=JobType.SCENARIO, scenario_name=subdir, source_number=1,
                       output_subdir=subdir, status=JobStatus.RUNNING)
    manager._jobs = [job]
    manager._running_count = 1
    manager._build_run_command = lambda job, work_folder: [sys.executable, str(STUB), str(folder), mode]
    return job


def _denied(*_args, **_kwargs):
    raise PermissionError(errno.EACCES, "Permission denied")


def test_a_run_that_could_not_make_its_folder_stays_a_failed_run(manager, monkeypatch):
    monkeypatch.setattr(_outcomes.tempfile, "TemporaryFile", _denied)
    job = _stub_job(manager, "wind", "norecord-exit1")

    manager._run_job(job)

    assert job.status is JobStatus.FAILED
    (run,) = manager.failed_runs()
    assert (run.source_number, run.scenario_name) == (1, "wind")
    assert run.reason == "could not write the results: permission denied on output_parquet"
    assert "early error" in run.log_lines
    # A new run of the scenario forgets it.
    job = _stub_job(manager, "wind", "exit0")
    manager._run_job(job)
    assert manager.failed_runs() == []


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="POSIX permissions (root ignores them)")
def test_a_read_only_output_folder_gives_a_failed_run(manager):
    parquet = manager.project_path / "output_parquet"
    parquet.chmod(0o500)
    try:
        job = _stub_job(manager, "wind", "norecord-exit1")
        manager._run_job(job)
    finally:
        parquet.chmod(0o700)
    (run,) = manager.failed_runs()
    assert run.reason == "could not write the results: permission denied on output_parquet"


def test_a_run_whose_record_could_not_be_written_has_failed(manager, monkeypatch):
    def full(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    # The engine (the stub) wrote "running" and exited 0; the window's write of the final record finds the disk
    # full.
    monkeypatch.setattr(run_record._owner, "write_status_atomic", full)
    job = _stub_job(manager, "base", "exit0")

    manager._run_job(job)

    assert job.status is JobStatus.FAILED
    reason = "results may be incomplete: the run record could not be written (no space left on the disk)"
    assert job.stdout_lines[-1] == reason[0].upper() + reason[1:] + "."
    folder = manager.project_path / "output_parquet" / "base"
    record = run_record.read_status_file(folder)
    assert record["state"] == "running"
    assert manager.unwritten_record(folder, record["run_id"]) == reason
    assert manager.unwritten_record(folder, "another-run") is None


def test_a_record_left_running_by_an_ended_process_here_is_not_elsewhere(tmp_path):
    host, plat = _host_key()
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    record = {"run_id": "r", "state": "running", "started_at": now, "heartbeat_at": now,
              "process": {"pid": 2 ** 22 + 12345, "host": host, "platform": plat},
              "outputs": {"parquet_state": "written", "results_format": run_record.RESULTS_FORMAT}}
    assert run_record.effective_state(record) == "unknown"
    assert run_record.describe_unusable(record) == "latest run ended without finishing its record"
    elsewhere = dict(record, process={"pid": 1, "host": socket.gethostname() + "-other", "platform": plat})
    assert run_record.describe_unusable(elsewhere) == (
        "latest run did not finish its record and may still be running elsewhere")


def test_a_job_stopped_from_the_window_ends_its_log_with_the_reason(manager):
    job = ExecutionJob(job_id=99, job_type=JobType.SCENARIO, scenario_name="s", status=JobStatus.RUNNING)
    manager._jobs = [job]
    job.stdout_lines.append("solving")
    manager._stop_job_locked(job, em.KILL_REASON_WINDOW)
    manager._finish_run_record(job, None, None)
    manager._finish_run_record(job, None, None)  # once only
    assert job.stdout_lines == ["solving", "Stopped from the FlexTool window."]
    aux = manager.add_auxiliary_job(JobType.OUTPUT_ACTION, "Scenario pngs", "scen_plots")
    with manager._lock:
        manager._stop_job_locked(aux, em.KILL_REASON_WINDOW)
    manager.finish_job(aux.job_id, False)
    assert aux.stdout_lines[-1] == "Stopped from the FlexTool window."


# ---------------------------------------------------------------------------
# The executed list draws the states
# ---------------------------------------------------------------------------

@pytest.fixture
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("No display available")
    root.withdraw()
    yield root
    root.destroy()


def _host(tk_root, project_dir: Path, settings: ProjectSettings, execution_mgr):
    host = tk_root
    host.executed_tree = ttk.Treeview(
        tk_root, columns=("check", "source_num", "scenario_name", "view", "timestamp"), show="headings")
    host.project_settings = settings
    host.exec_scenario_mgr = ExecutedScenarioManager(project_dir, settings)
    host.execution_mgr = execution_mgr
    host._executed_sort_mode = "timestamp"
    host._executed_row_info = {}
    host._unreadable_rescan_id = None
    host._unreadable_rescans_left = mw.UNREADABLE_RESCANS
    host._update_output_status = lambda: None
    for name in ("_sort_tree_items", "_executed_row_checkable", "_refresh_executed_scenarios",
                 "_rescan_unreadable_rows", "_with_window_outcomes"):
        setattr(host, name, MethodType(getattr(mw.MainWindow, name), host))
    host._save_checked_executed_scenarios = MethodType(mw.MainWindow._collect_checked_executed_scenarios, host)
    return host


@pytest.mark.gui
def test_the_executed_list_shows_window_outcomes_as_failed_rows(tk_root, manager, monkeypatch):
    def full(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(_outcomes.tempfile, "TemporaryFile", _denied)
        manager._run_job(_stub_job(manager, "wind", "norecord-exit1"))
    with monkeypatch.context() as patch:
        patch.setattr(run_record._owner, "write_status_atomic", full)
        manager._run_job(_stub_job(manager, "base", "exit0"))
    settings = ProjectSettings()
    settings.bare_output_owners = {"base": 1}
    host = _host(tk_root, manager.project_path, settings, manager)

    mw.MainWindow._refresh_executed_scenarios(host)

    tree = host.executed_tree
    rows = {tree.set(iid, "scenario_name"): iid for iid in tree.get_children()}
    assert set(rows) == {"wind", "base"}
    for name in rows:
        assert tree.set(rows[name], "check") == "✗" and "run_failed" in tree.item(rows[name], "tags")
    tips = {name: executed_row_state(host._executed_row_info[iid]).tooltip for name, iid in rows.items()}
    assert tips["wind"].startswith(
        "latest run failed: could not write the results: permission denied on output_parquet; it has no result "
        "folder output_parquet/wind.\n")
    assert tips["base"].startswith(
        "results may be incomplete: the run record could not be written (no space left on the disk).\n")
    assert "elsewhere" not in tips["base"]


@pytest.mark.gui
def test_the_executed_list_has_no_run_column_and_draws_a_changed_input_in_italic(tk_root, project):
    from flextool.gui.row_colours import configure_row_tags

    project_dir, settings = project
    db = project_dir / "input_sources" / "tests.sqlite"
    os.utime(db, (_stamp(2026, 11, 5, 10, 52), _stamp(2026, 11, 5, 10, 52)))
    host = _host(tk_root, project_dir, settings, None)
    configure_row_tags(host.executed_tree, ("warned", "input_changed"))

    mw.MainWindow._refresh_executed_scenarios(host)

    (iid,) = host.executed_tree.get_children()
    assert host.executed_tree.item(iid, "values")[2] == "coal"
    assert len(host.executed_tree.item(iid, "values")) == 5
    assert tuple(host.executed_tree.item(iid, "tags")) == ("input_changed",)
    font = str(host.executed_tree.tag_configure("input_changed", "font"))
    assert tkfont.nametofont(font, root=tk_root).actual("slant") == "italic"
    assert str(host.executed_tree.tag_configure("input_changed", "foreground")) == ""


@pytest.mark.gui
def test_the_viewer_says_when_the_shown_results_input_changed(tk_root, project):
    from types import SimpleNamespace

    from flextool.gui.result_viewer import ResultViewer

    project_dir, settings = project
    note = ttk.Label(tk_root)
    note.grid()
    viewer = SimpleNamespace(_project_path=project_dir, _settings=settings, _run_note=note)

    ResultViewer._update_run_note(viewer, ["coal"])
    assert note.cget("text") == "" and not note.winfo_manager()

    db = project_dir / "input_sources" / "tests.sqlite"
    os.utime(db, (_stamp(2026, 11, 5, 10, 52), _stamp(2026, 11, 5, 10, 52)))
    ResultViewer._update_run_note(viewer, ["coal"])
    assert note.cget("text") == ("The input file changed after this run (run 10:40, file 10:52); FlexTool cannot "
                                 "tell which scenarios the change affects.")
    assert note.winfo_manager() == "grid"


def test_a_comparison_made_before_a_members_run_is_older(project):
    from types import SimpleNamespace

    from flextool import project_paths
    from flextool.gui.main_window._outputs import OutputsMixin

    project_dir, settings = project
    manager = ExecutedScenarioManager(project_dir, settings)
    (info,) = manager.scan_executed()          # its run finished at 10:41
    host = SimpleNamespace(_executed_row_info={"row": info}, exec_scenario_mgr=manager)
    png = project_paths.plot_comparisons_dir(project_dir) / "unit_flow.png"
    png.parent.mkdir(parents=True)
    png.write_bytes(b"png")
    os.utime(png, (_stamp(2026, 11, 5, 10, 30), _stamp(2026, 11, 5, 10, 30)))
    made = {"comp_plots": True, "comp_excel": False}

    assert OutputsMixin._comparisons_older_than_runs(host, ["1|coal"], made) == {"comp_plots"}
    os.utime(png, (_stamp(2026, 11, 5, 10, 45), _stamp(2026, 11, 5, 10, 45)))
    assert OutputsMixin._comparisons_older_than_runs(host, ["1|coal"], made) == set()
    # A member that is not checked does not count.
    os.utime(png, (_stamp(2026, 11, 5, 10, 30), _stamp(2026, 11, 5, 10, 30)))
    assert OutputsMixin._comparisons_older_than_runs(host, ["1|wind"], made) == set()
