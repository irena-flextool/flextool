"""What the FlexTool window drops when it leaves a project (switch, delete, layout reset) and what it refuses while the
project's jobs run.

The real window with its start-up stubbed opens project ``P`` (one empty input folder); ``Q`` is another project.
Expected values by hand:

* switch P → Q with a job waiting and an xlsx pre-conversion under way, answered "Stop and switch": the old
  manager is stopped (``_stopped``) and its watchdog's stop event set, the three pre-conversion fields are empty,
  the Calibrate dialog of P closed (through its close, P exists), the viewer closed and freed;
* delete of the open P (folder removed first, as the Project dialog does): the three lists empty, the managers
  ``None``, the lock-check timer cancelled, the message list without a project, the Calibrate dialog destroyed
  without its close (which would write into P), and no ``P`` folder recreated by a viewer close;
* with a job waiting: F2 rename and the Project dialog's rename and delete are refused, saying why;
* with no project open (at start, after the open project is deleted) each of the three lists is covered by a
  placeholder (the input-source one says to open a project) and Add and Refresh are disabled; an open project shows
  the lists and enables both;
* layout reset: the viewer closes before the saved sizes are cleared, so its size is not written back;
* a manager the window dropped is freed once its jobs are done (``atexit`` holds only a weak reference).

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_project_switch_state.py
--run-gui -n 1
"""
from __future__ import annotations

import gc
import tkinter as tk
import types
import weakref
from collections.abc import Iterator
from pathlib import Path

import pytest

from flextool.gui import main_window as main_window_module
from flextool.gui.data_models import ProjectSettings, ScenarioInfo
from flextool.gui.dialogs import message_box
from flextool.gui.dialogs.project_dialog import PROJECT_JOBS_RUNNING, ProjectDialog
from flextool.gui.execution_manager import ExecutionManager, JobStatus, JobType
from flextool.gui.execution_manager._memory_guard import MemoryWatchdog
from flextool.gui.main_window import _project
from flextool.gui.settings_io import load_project_settings

pytestmark = pytest.mark.gui


@pytest.fixture
def window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[main_window_module.MainWindow]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEXTOOL_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(main_window_module.MainWindow, "_startup", lambda self: None)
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
        main._close_result_viewer()
        main.destroy()
        gc.collect()


class _CalibrateDialog:
    """What the window uses of the Calibrate dialog."""

    def __init__(self) -> None:
        self.ended: list[str] = []

    def winfo_exists(self) -> bool:
        return not self.ended

    def _on_close(self) -> None:
        self.ended.append("close")

    def destroy(self) -> None:
        self.ended.append("destroy")


def _waiting_job(main) -> None:
    main._ensure_execution_mgr()
    main.execution_mgr.add_auxiliary_job(JobType.CONVERSION, "Convert: model.xlsx", "conversion:x", pending=True)


def _open_viewer(main) -> weakref.ref:
    main._open_result_viewer_no_rebuild()
    main.update()
    return weakref.ref(main._result_viewer)


def _freed(ref: weakref.ref, main) -> bool:
    for _ in range(20):
        main.update()
    gc.collect()
    return ref() is None


def test_a_switch_stops_and_drops_the_old_project(window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main = window
    _waiting_job(main)
    old = main.execution_mgr
    old._watchdog = MemoryWatchdog(old)
    xlsx = tmp_path / "projects" / "P" / "input_sources" / "model.xlsx"
    main._xlsx_converting_sources = {xlsx}
    main._xlsx_conversion_queue = [("model.xlsx", xlsx)]
    main._xlsx_pending_scenarios = [ScenarioInfo("base", 1, "model.xlsx", xlsx)]
    dialog = _CalibrateDialog()
    main._calibrate_dialog = dialog
    viewer = _open_viewer(main)
    monkeypatch.setattr(_project.message_box, "ask", lambda *_a, **_k: "stop")

    main._switch_project("Q")

    assert main.current_project == "Q"
    assert old._stopped and old._watchdog._stop.is_set()
    assert [j.status for j in old.get_jobs()] == [JobStatus.KILLED]
    assert main.execution_mgr is None
    assert (main._xlsx_converting_sources, main._xlsx_conversion_queue, main._xlsx_pending_scenarios) == (
        set(), [], [])
    assert dialog.ended == ["close"] and main._calibrate_dialog is None
    assert main._result_viewer is None and _freed(viewer, main)
    # The old conversion's late completion is ignored by the window of Q.
    main._xlsx_one_source_finished(old, xlsx, True)
    assert main._xlsx_converting_sources == set()


def test_deleting_the_open_project_clears_the_window(window, tmp_path: Path) -> None:
    import shutil

    main = window
    _waiting_job(main)
    dialog = _CalibrateDialog()
    main._calibrate_dialog = dialog
    _open_viewer(main)
    main.input_sources_tree.insert("", "end", iid="row", values=("", "", "", ""))
    assert main._lock_check_timer_id is not None
    project = tmp_path / "projects" / "P"
    shutil.rmtree(project)

    main._reset_to_no_project()

    assert main.current_project is None
    assert [main.input_sources_tree.get_children(), main.available_tree.get_children(),
            main.executed_tree.get_children()] == [(), (), ()]
    assert (main.execution_mgr, main.output_action_mgr, main.input_source_mgr, main.avail_scenario_mgr,
            main.exec_scenario_mgr) == (None, None, None, None, None)
    assert main._lock_check_timer_id is None
    assert main._messages.project == "" and main._messages.center is None
    assert dialog.ended == ["destroy"]
    assert main._result_viewer is None
    assert not project.exists()


def _covered(main: main_window_module.MainWindow) -> list[bool]:
    return [bool(cover.winfo_manager()) for cover in main._list_covers]


def test_the_lists_are_covered_while_no_project_is_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEXTOOL_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(main_window_module.MainWindow, "_startup", lambda self: None)
    project = tmp_path / "projects" / "P"
    (project / "input_sources").mkdir(parents=True)
    (project / "output_parquet").mkdir()
    try:
        main = main_window_module.MainWindow()
    except tk.TclError:
        pytest.skip("No display available")
    try:
        main.update()
        assert _covered(main) == [True, True, True]
        assert "No project is open" in main._list_covers[0].cget("text")
        assert main.add_source_btn.instate(["disabled"]) and main.refresh_btn.instate(["disabled"])

        main._switch_project("P")
        main.update()
        assert _covered(main) == [False, False, False]
        assert not main.add_source_btn.instate(["disabled"]) and not main.refresh_btn.instate(["disabled"])

        shutil.rmtree(project)
        main._reset_to_no_project()
        main.update()
        assert _covered(main) == [True, True, True]
        assert main.add_source_btn.instate(["disabled"]) and main.refresh_btn.instate(["disabled"])
    finally:
        main.destroy()
        gc.collect()


def test_rename_and_delete_are_refused_while_jobs_wait(window, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    main = window
    _waiting_job(main)
    told: list[str] = []
    monkeypatch.setattr(message_box, "tell", lambda _parent, _title, *texts, **_k: told.extend(texts))
    asked: list = []
    monkeypatch.setattr(_project.simpledialog, "askstring", lambda *a, **k: asked.append(a) or "R")

    main._on_combo_rename(None)
    assert told == [PROJECT_JOBS_RUNNING] and asked == []
    assert (tmp_path / "projects" / "P").is_dir() and not (tmp_path / "projects" / "R").exists()

    # The Project dialog: delete is refused before its confirmation, rename before the name is typed.
    told.clear()
    confirmed: list[str] = []
    dialog = types.SimpleNamespace(_jobs_running=main._project_jobs_running, _selected_project=lambda: "P",
                                   _confirm_delete=lambda name: confirmed.append(name))
    dialog._jobs_refuse = types.MethodType(ProjectDialog._jobs_refuse, dialog)
    ProjectDialog._on_delete_clicked(dialog)
    assert told == [PROJECT_JOBS_RUNNING] and confirmed == []
    assert (tmp_path / "projects" / "P").is_dir()
    # Another project has no jobs of this window: not refused.
    assert not dialog._jobs_refuse("Q")


def test_layout_reset_does_not_write_the_viewer_size_back(window, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    main = window
    _open_viewer(main)
    monkeypatch.setattr(_project.message_box, "ask", lambda *_a, **_k: "reset")
    monkeypatch.setattr(_project.message_box, "tell", lambda *_a, **_k: None)

    main._on_reset_window_layout()

    assert main._result_viewer is None
    assert main.project_settings.viewer_settings.window_geometry == {}
    assert load_project_settings(tmp_path / "projects" / "P").viewer_settings.window_geometry == {}


def test_a_dropped_manager_is_freed(tmp_path: Path) -> None:
    """``retire`` stops the jobs and the watchdog; with no worker left nothing keeps the manager (before, ``atexit``
    held every manager of the session, with each its watchdog thread polling every 5 s)."""
    manager = ExecutionManager(project_path=tmp_path, settings=ProjectSettings())
    manager._watchdog = MemoryWatchdog(manager)
    manager._watchdog.start()
    thread = manager._watchdog._thread
    manager.retire("project switched")
    thread.join(2.0)
    assert not thread.is_alive()
    ref = weakref.ref(manager)
    del manager, thread
    gc.collect()
    assert ref() is None
