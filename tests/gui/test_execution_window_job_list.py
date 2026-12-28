"""The Execution window's job list keeps the keyboard focus row and is rewritten only where a job changed.

By hand: three jobs a, b, c; the focus on b (Down would move to c).  A refresh with nothing changed inserts,
moves and deletes no row and keeps the focus on b (before: every 500 ms poll deleted and re-inserted all rows, the
focus became '' and Up/Down did nothing).  b finishing changes its row's icon in place; the focus stays on b.  c
removed: two rows, focus still b.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_execution_window_job_list.py
--run-gui -n 1
"""
from __future__ import annotations

from pathlib import Path

import pytest

from flextool.gui.data_models import ProjectSettings
from flextool.gui.execution_manager import ExecutionManager, JobType
from flextool.gui.execution_window import ExecutionWindow

pytestmark = pytest.mark.gui


def test_the_job_list_keeps_its_focus_row(sv_ttk_root, tmp_path: Path):
    mgr = ExecutionManager(project_path=tmp_path, settings=ProjectSettings())
    jobs = [mgr.add_auxiliary_job(JobType.CONVERSION, name, f"key-{name}", pending=True) for name in "abc"]
    window = ExecutionWindow(sv_ttk_root, mgr)
    try:
        window.update()
        tree = window._job_tree
        ids = [str(job.job_id) for job in jobs]
        assert list(tree.get_children()) == ids
        tree.focus(ids[1])

        calls: list[str] = []
        for name in ("insert", "move", "delete"):
            original = getattr(tree, name)
            setattr(tree, name, lambda *a, _n=name, _o=original, **k: (calls.append(_n), _o(*a, **k))[1])
        window._refresh_job_list()
        assert calls == []
        assert tree.focus() == ids[1]

        before = tree.item(ids[1], "values")
        mgr.start_auxiliary_job(jobs[1])
        mgr.finish_job(jobs[1].job_id, True)
        window._refresh_job_list()
        assert tree.item(ids[1], "values") != before
        assert "insert" not in calls and "delete" not in calls
        assert tree.focus() == ids[1]

        mgr.remove_job(jobs[2].job_id)
        window._refresh_job_list()
        assert list(tree.get_children()) == ids[:2]
        assert tree.focus() == ids[1]
    finally:
        window.destroy()
        mgr.cleanup()


def test_a_run_with_model_changing_warnings_is_orange_and_a_failed_row_stays_red_when_selected(
        sv_ttk_root, tmp_path: Path):
    """A succeeded scenario job with one warning that changes what the model did shows "✓" in the orange row
    ("warned", the dark theme's #ff9f43); a clean one "✓" without a tag.  Selecting a failed job gives it the
    selected red tag (the jobs style maps no selected text colour, so the tag decides it); a selected clean row is
    white; unselected, each row has its own tag again."""
    from flextool.gui.execution_manager import ExecutionJob, JobStatus

    mgr = ExecutionManager(project_path=tmp_path, settings=ProjectSettings())
    warned = ExecutionJob(job_id=0, scenario_name="coal", source_number=1, status=JobStatus.SUCCESS,
                          model_warnings=("W-0303 node's units and connections only bring energy into it ('west')",))
    clean = ExecutionJob(job_id=1, scenario_name="wind", source_number=1, status=JobStatus.SUCCESS)
    failed = ExecutionJob(job_id=2, scenario_name="base", source_number=1, status=JobStatus.FAILED)
    mgr._jobs = [warned, clean, failed]
    mgr._next_id = 3
    window = ExecutionWindow(sv_ttk_root, mgr)
    try:
        window.update()
        tree = window._job_tree
        assert tree.set("0", "status") == "✓" and tree.item("0", "tags") == ("warned",)
        assert str(tree.tag_configure("warned", "foreground")) == "#ff9f43"
        assert tree.set("1", "status") == "✓" and tree.item("1", "tags") == ""
        # The window opens on the last job (none runs): the failed one, selected.
        assert tree.selection() == ("2",) and tree.item("2", "tags") == ("failed_sel",)
        tree.selection_set(())
        window.update()
        assert tree.item("2", "tags") == ("failed",)

        tree.selection_set(("1", "2"))
        window.update()
        assert tree.item("2", "tags") == ("failed_sel",)
        assert tree.item("1", "tags") == ("sel",)
        assert str(tree.tag_configure("failed_sel", "foreground")) == "#ffb3b3"

        tree.selection_set(("0",))
        window.update()
        assert tree.item("2", "tags") == ("failed",) and tree.item("1", "tags") == ""
        assert tree.item("0", "tags") == ("warned_sel",)
    finally:
        window.destroy()
        mgr.cleanup()
