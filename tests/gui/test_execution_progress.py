"""The progress of the execution list beside the run button, and the Execution window that opens only on request.

The project has one source, ``four.sqlite``, with scenarios ``s1`` … ``s4`` (number 1).  F9 queues the four; the
engine is not started (the test moves the jobs through their states by hand).  Expected values by hand:

* after F9: "4 to run" on the first line, nothing on the second; the Execution window did not open;
* s1 running: "3 to run · 1 running";
* s1 done, s2 running: "2 to run · 1 running" / "1 done";
* s2 done, s3 running: "1 to run · 1 running" / "2 done";
* s3 failed: "1 to run" / "2 done · " and "1 failed" in red; s4 still waits;
* the setting "Open the execution window when a run starts" on: F9 opens the window.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_execution_progress.py
--run-gui -n 1
"""
from __future__ import annotations

import gc
import tkinter as tk
from collections.abc import Iterator
from pathlib import Path

import pytest

from flextool.gui import main_window as main_window_module
from flextool.gui.data_models import ProjectSettings
from flextool.gui.execution_manager import ExecutionJob, ExecutionManager, JobStatus, JobType
from flextool.gui.execution_window import ExecutionWindow, _format_status_text, _limit_status_color, progress_parts
from flextool.gui.main_window import CHECK_ON
from tests.gui.test_check_marks_and_queueing import _database

pytestmark = pytest.mark.gui

SCENARIOS = ["s1", "s2", "s3", "s4"]
RED = "#d9534f"


@pytest.fixture
def window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[main_window_module.MainWindow]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEXTOOL_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(main_window_module.MainWindow, "_startup", lambda self: None)
    monkeypatch.setattr(ExecutionManager, "start", lambda self: None)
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
        old_sources = set(main.input_sources_tree.get_children())
        _database(project / "input_sources" / "four.sqlite", SCENARIOS)
        main._refresh_input_sources()
        main._autocheck_new_sources(old_sources)
        main.update()
        yield main
    finally:
        main.destroy()
        gc.collect()


def _progress(main) -> tuple[str, str, str]:
    return (main._progress_queue_label.cget("text"), main._progress_ends_label.cget("text"),
            main._progress_failed_label.cget("text"))


def _job(main, name: str) -> ExecutionJob:
    return next(j for j in main.execution_mgr.get_jobs() if j.scenario_name == name)


def _move(main, name: str, status: JobStatus) -> None:
    _job(main, name).status = status
    main._update_progress()


def test_the_counts_follow_the_jobs_and_the_window_stays_closed(window):
    main = window
    assert main.global_settings.open_execution_window_on_run is False
    assert _progress(main) == ("", "", "")
    assert [main.available_tree.set(i, "check") for i in main.available_tree.get_children()] == [CHECK_ON] * 4

    main._on_add_to_execution()
    main.update()
    assert main.execution_window is None
    assert _progress(main) == ("4 to run", "", "")

    _move(main, "s1", JobStatus.RUNNING)
    assert _progress(main) == ("3 to run · 1 running", "", "")
    _move(main, "s1", JobStatus.SUCCESS)
    _move(main, "s2", JobStatus.RUNNING)
    assert _progress(main) == ("2 to run · 1 running", "1 done", "")
    _move(main, "s2", JobStatus.SUCCESS)
    _move(main, "s3", JobStatus.RUNNING)
    assert _progress(main) == ("1 to run · 1 running", "2 done", "")
    _move(main, "s3", JobStatus.FAILED)
    assert _progress(main) == ("1 to run", "2 done · ", "1 failed")
    assert str(main._progress_failed_label.cget("foreground")) == RED
    assert main.execution_window is None

    # A click on the counts opens the window, on the job whose log moves (none runs: the last one).
    main._progress_queue_label.event_generate("<Button-1>")
    main.update()
    exec_window = main.execution_window
    assert exec_window is not None and exec_window.winfo_exists()
    assert exec_window._job_tree.selection() == (str(_job(main, "s4").job_id),)


def test_the_setting_opens_the_window_when_a_run_starts(window):
    main = window
    main.global_settings.open_execution_window_on_run = True
    main._on_add_to_execution()
    main.update()
    assert main.execution_window is not None and main.execution_window.winfo_exists()


def test_the_counts_fit_beside_the_run_button(window):
    """The longest counts ("4 to run · 2 running" / "3 done · 1 stopped · 1 failed") leave every button of the
    bottom row whole, and "Project:" stays whole beside its drop-down: the window is as wide as its widgets ask, at 9 pt and after the font goes to 12 pt (the
    window grows with it), unless the screen is narrower: then it fills the work area (less the frame, two text
    lines high and a quarter of that wide: ``fit_to_screen``)."""
    from flextool.gui.ui_metrics import get_metrics, work_area

    main = window
    main._ensure_execution_mgr()
    mgr = main.execution_mgr
    states = ([JobStatus.PENDING] * 4 + [JobStatus.RUNNING] * 2 + [JobStatus.SUCCESS] * 3 + [JobStatus.KILLED]
              + [JobStatus.FAILED])
    mgr._jobs = [ExecutionJob(job_id=i, scenario_name=f"j{i}", status=s) for i, s in enumerate(states)]
    main._update_progress()
    assert _progress(main) == ("4 to run \u00b7 2 running", "3 done \u00b7 1 stopped \u00b7 ", "1 failed")
    for size in (9, 12):
        main._set_font_size(size)
        main.update()
        label = main._project_label     # the project drop-down starts after "Project:" at each size
        assert main.project_combo.winfo_x() >= label.winfo_x() + label.winfo_reqwidth(), size
        room = work_area(main)[2] - max(2, get_metrics(main).lh * 2 // 4)
        assert main.winfo_width() >= min(main.winfo_reqwidth(), room), size
        if main.winfo_reqwidth() <= room:
            right = main.delete_results_btn
            assert right.winfo_rootx() + right.winfo_width() <= main.winfo_rootx() + main.winfo_width(), size


def test_progress_parts_by_hand():
    """Two succeeded, one failed, one stopped from the window, one stopped by the memory guard (a failure), one
    running, one waiting."""
    jobs = [ExecutionJob(job_id=0, status=JobStatus.SUCCESS), ExecutionJob(job_id=1, status=JobStatus.SUCCESS),
            ExecutionJob(job_id=2, status=JobStatus.FAILED), ExecutionJob(job_id=3, status=JobStatus.KILLED),
            ExecutionJob(job_id=4, status=JobStatus.KILLED, killed_for_memory=True),
            ExecutionJob(job_id=5, status=JobStatus.RUNNING), ExecutionJob(job_id=6, status=JobStatus.PENDING)]
    assert progress_parts(jobs) == [("1 to run", False), ("1 running", False), ("2 done", False),
                                    ("1 stopped", False), ("2 failed", True)]
    assert progress_parts([]) == []


def test_a_queue_waiting_for_a_thread_is_not_red_a_memory_limit_is():
    jobs = [ExecutionJob(job_id=0, status=JobStatus.RUNNING)] + [
        ExecutionJob(job_id=i, status=JobStatus.PENDING) for i in (1, 2, 3)]
    status = {"running": 1, "max_threads": 1, "pending": 3, "used_gb": 4.0, "total_gb": 16.0,
              "thread_limited": True, "memory_limited": False, "memory_guard": True}
    assert _format_status_text(status, jobs) == "3 to run · 1 running | 1/1 threads | 4.0/16.0 GB"
    assert _limit_status_color(status, "dark") is None
    memory = dict(status, thread_limited=False, memory_limited=True, max_threads=4)
    assert _format_status_text(memory, jobs) == ("3 to run · 1 running | 1/4 threads | 4.0/16.0 GB"
                                                 " | Memory limited")
    assert _limit_status_color(memory, "dark") == "#ff6b6b"


def test_the_window_opens_on_the_running_job_and_close_leaves_the_jobs_running(sv_ttk_root, tmp_path: Path):
    mgr = ExecutionManager(project_path=tmp_path, settings=ProjectSettings())
    mgr._jobs = [ExecutionJob(job_id=0, scenario_name="a", status=JobStatus.SUCCESS),
                 ExecutionJob(job_id=1, scenario_name="b", status=JobStatus.RUNNING),
                 ExecutionJob(job_id=2, scenario_name="c", status=JobStatus.PENDING)]
    mgr._next_id = 3
    mgr.append_stdout(1, "b is solving")
    window = ExecutionWindow(sv_ttk_root, mgr)
    try:
        window.update()
        assert window._job_tree.selection() == ("1",)
        assert window._viewed_job_id == 1
        assert "b is solving" in window._output_text.get("1.0", "end")
        assert window._job_tree.set("2", "status") == "…"     # waiting: not a check box
        assert str(window._close_btn.cget("state")) == "normal"
        window._close_btn.invoke()
        assert not window.winfo_exists()
        assert [j.status for j in mgr.get_jobs()] == [JobStatus.SUCCESS, JobStatus.RUNNING, JobStatus.PENDING]
    finally:
        if window.winfo_exists():
            window.destroy()
        mgr.cleanup()


def test_the_memory_budget_takes_only_a_number(sv_ttk_root, tmp_path: Path):
    from flextool.gui.text_fields import number_text_ok

    assert number_text_ok("2.5", decimals=True) and number_text_ok("", decimals=True)
    assert not number_text_ok("1.2.3", decimals=True) and not number_text_ok("-1", decimals=True)
    assert number_text_ok("12") and not number_text_ok("1.5") and not number_text_ok("a")
    mgr = ExecutionManager(project_path=tmp_path, settings=ProjectSettings())
    window = ExecutionWindow(sv_ttk_root, mgr)
    try:
        spin = window._mem_cap_spin
        spin.delete(0, "end")
        spin.insert(0, "2.5")
        spin.insert("end", "a")
        assert spin.get() == "2.5"
        workers = window._max_workers_spin
        before = workers.get()
        workers.insert("end", "x")
        assert workers.get() == before
    finally:
        window.destroy()
        mgr.cleanup()


def test_an_open_dialog_stays_above_the_execution_window_its_job_opened(window):
    """The Add input sources dialog is modal; its Update Excel job opens the Execution window (setting on): the
    dialog is lifted back above it once the window is mapped."""
    from flextool.gui.dialogs import _modal_base

    main = window
    main.global_settings.open_execution_window_on_run = True
    dialog = tk.Toplevel(main)
    grab = _modal_base.ModalGrab(dialog)
    grab.start()
    lifted: list[str] = []
    original = dialog.lift
    dialog.lift = lambda *a: (lifted.append("lift"), original(*a))[1]
    try:
        main.update()
        main._ensure_execution_mgr()
        job = main.execution_mgr.add_auxiliary_job(JobType.CONVERSION, "Update: model.xlsx", "convert:model")
        main._show_job(job.job_id)
        main.update()
        assert main.execution_window is not None and main.execution_window.winfo_ismapped()
        assert lifted, "the dialog was not put back on top"
        assert main.execution_window._job_tree.selection() == (str(job.job_id),)
    finally:
        grab.release()
        dialog.destroy()


def test_gen_on_comparison_pngs_opens_no_image_viewer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import threading

    from flextool.gui import platform_utils
    from flextool.gui.output_actions import OutputActionManager

    opened: list[Path] = []
    monkeypatch.setattr(platform_utils, "open_file_in_default_app", opened.append)
    from flextool import project_paths

    comparisons = project_paths.plot_comparisons_dir(tmp_path)
    comparisons.mkdir(parents=True)
    (comparisons / "Capacity units_p.png").write_bytes(b"png")
    done = threading.Event()
    mgr = ExecutionManager(project_path=tmp_path, settings=ProjectSettings())
    actions = OutputActionManager(tmp_path, ProjectSettings(), mgr, on_complete=lambda *_a: done.set())
    monkeypatch.setattr(actions, "_run_comparison", lambda *a, **k: True)
    try:
        actions.run_comparison_plots([(1, "s1"), (1, "s2")])
        assert done.wait(10)
        assert opened == []
    finally:
        mgr.cleanup()


def test_the_setting_is_saved_and_read_back(window, tmp_path: Path):
    """UI settings → "Open the execution window when a run starts": ticked, it is saved in projects.yaml and read
    back on the next start; a projects.yaml without it reads off."""
    from flextool.gui.settings_io import load_global_settings

    main = window
    assert load_global_settings(tmp_path / "projects").open_execution_window_on_run is False
    main._open_exec_on_run_var = tk.BooleanVar(master=main, value=True)
    main._on_open_exec_on_run_toggled()
    assert main.global_settings.open_execution_window_on_run is True
    assert load_global_settings(tmp_path / "projects").open_execution_window_on_run is True
