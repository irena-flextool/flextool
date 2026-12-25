"""The result viewer shows what the user clicked: ▶ of an executed row selects that row's folder (checked or not,
viewer open or closed, the folder listed or new since the list was read); a folder it cannot show leaves no other
scenario selected; Dispatch of a scenario without a node group clears the figure; messages wrap; Enter in Duration
or Start hands the keys back to the Plots list; a variant letter has its plot's tooltip.

The main-window side is ``MainWindow`` methods bound to a bare Tk root.  Expected values by hand (each test says
how).  Run headless:
env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_result_viewer_shows_the_clicked_folder.py \
    --run-gui -n 1
"""
from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from types import MethodType

import pytest
from matplotlib.figure import Figure

from flextool import project_paths
from flextool.gui import main_window as mw
from flextool.gui.data_models import ProjectSettings
from flextool.gui.main_window import _outputs, _trees
from flextool.gui.plot_canvas import PlotCanvas
from flextool.gui.result_viewer import ResultViewer
from flextool.gui.result_viewer._helpers import NO_DISPATCH_GROUP
from flextool.gui.scenario_lists import ExecutedScenarioManager
from flextool.run_record import write_status_atomic

pytestmark = pytest.mark.gui


@pytest.fixture()
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No display available: {exc}")
    root.withdraw()
    yield root
    root.destroy()


def _pump(root: tk.Misc, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        root.update()
        time.sleep(0.01)


def _result_folder(project: Path, scenario: str, *, state: str = "succeeded") -> None:
    """The result folder ``<scenario>_1`` of a run of *scenario* from source 1."""
    folder = project_paths.parquet_dir(project) / f"{scenario}_1"
    folder.mkdir(parents=True)
    (folder / "unit_flow.parquet").write_bytes(b"PAR1")
    stamp = "2026-12-23T10:00:00+00:00"
    write_status_atomic(folder, {
        "run_id": f"run-{scenario}", "state": state, "started_at": stamp, "finished_at": stamp,
        "input": {"scenario": scenario},
        "error": {"type": "FlexToolSolveError", "message": "solve for y2030 is infeasible"}
        if state == "failed" else None,
        "outputs": {"parquet_state": "written" if state == "succeeded" else "previous_run", "results_format": 2},
    })


def _main_window(tk_root, project: Path, monkeypatch) -> tk.Tk:
    """A bare Tk root with the ``MainWindow`` methods ▶ goes through, its executed list read from *project*."""
    for module in (_outputs, _trees):
        monkeypatch.setattr(module, "get_projects_dir", lambda: project.parent)
    host = tk_root
    settings = ProjectSettings()
    host.current_project = project.name
    host.project_settings = settings
    host.executed_tree = ttk.Treeview(
        tk_root, columns=("check", "source_num", "scenario_name", "view", "timestamp", "run"), show="headings")
    host.view_results_btn = ttk.Button(tk_root)
    host.exec_scenario_mgr = ExecutedScenarioManager(project, settings)
    host.execution_mgr = None
    host.input_source_mgr = None
    host._result_viewer = None
    host._executed_sort_mode = "timestamp"
    host._executed_row_info = {}
    host._unreadable_rescan_id = None
    host._unreadable_rescans_left = mw.UNREADABLE_RESCANS
    host._update_output_status = lambda: None
    host._open_run_log = lambda item: pytest.fail("▶ opened a run log for a row with results")
    for name in ("_sort_tree_items", "_collect_checked_executed_scenarios", "_save_checked_executed_scenarios",
                 "_executed_row_checkable", "_refresh_executed_scenarios", "_rescan_unreadable_rows",
                 "_view_scenario_plots", "_open_or_raise_result_viewer", "_main_window_checked_executed_subdirs",
                 "_update_view_results_btn", "_get_scenario_db_map", "_with_window_outcomes"):
        setattr(host, name, MethodType(getattr(mw.MainWindow, name), host))
    return host


def _check_rows(host, *scenarios: str) -> None:
    """Draw the rows of *scenarios* checked (and only those), as clicks on their boxes do."""
    tree = host.executed_tree
    for iid in tree.get_children():
        tree.set(iid, "check", mw.CHECK_ON if tree.set(iid, "scenario_name") in scenarios else mw.CHECK_OFF)
    host._save_checked_executed_scenarios()


def _selected(host) -> list[str]:
    _pump(host, 0.3)
    viewer = host._result_viewer
    return [viewer._scenario_listbox.get(i) for i in viewer._scenario_listbox.curselection()]


@pytest.fixture()
def clicked(tk_root, tmp_path, monkeypatch):
    """Folders a_1, b_1, c_1 (all succeeded); rows a and b checked."""
    project = tmp_path / "P"
    for scenario in "abc":
        _result_folder(project, scenario)
    host = _main_window(tk_root, project, monkeypatch)
    host._refresh_executed_scenarios()
    _check_rows(host, "a", "b")
    yield host, project
    if host._result_viewer is not None and host._result_viewer.winfo_exists():
        host._result_viewer.destroy()


@pytest.mark.parametrize("scenario", ["b", "c"])
def test_view_with_the_viewer_closed_selects_the_clicked_folder(clicked, scenario):
    """▶ on b (checked) or c (unchecked) with no viewer open: the viewer opens on b_1 / c_1, the only selection."""
    host, _project = clicked
    host._view_scenario_plots(1, scenario)
    assert _selected(host) == [f"{scenario}_1"]
    assert host._result_viewer._mode.get() == "single"


def test_view_with_the_viewer_open_selects_a_checked_folder_made_since(clicked):
    """The viewer is open on [a_1, b_1] with a_1 selected.  Then d is run (folder d_1) and its row is checked; the
    viewer has not read the list again.  ▶ on d selects d_1 (before, the viewer kept its earlier list, did not
    find d_1 and left a_1 selected)."""
    host, project = clicked
    host._view_scenario_plots(1, "a")
    assert _selected(host) == ["a_1"]
    _result_folder(project, "d")
    host._refresh_executed_scenarios()
    _check_rows(host, "a", "b", "d")

    host._view_scenario_plots(1, "d")

    assert _selected(host) == ["d_1"]
    assert list(host._result_viewer._scenario_listbox.get(0, "end")) == ["a_1", "b_1", "d_1"]


def test_view_with_the_viewer_open_selects_an_unchecked_folder(clicked):
    """Viewer open on a_1; ▶ on the unchecked c: c_1 is listed and selected (its row is checked on the way)."""
    host, _project = clicked
    host._view_scenario_plots(1, "a")
    _pump(host, 0.2)
    host._result_viewer._mode.set("dispatch")
    host._result_viewer._on_mode_changed()

    host._view_scenario_plots(1, "c")

    assert _selected(host) == ["c_1"]
    assert host._result_viewer._mode.get() == "single"
    assert "1|c" in host.project_settings.checked_executed_scenarios


def test_a_folder_the_viewer_cannot_show_leaves_nothing_selected_and_says_why(clicked):
    """The viewer is on a_1.  It is asked for z_1, which does not exist: nothing is selected (not a_1) and the plot
    area says "The results of z_1 cannot be shown: it has no result folder"."""
    host, _project = clicked
    host._view_scenario_plots(1, "a")
    _pump(host, 0.2)
    viewer = host._result_viewer

    viewer.show_folder("z_1")

    assert _selected(host) == []
    texts = [t.get_text() for ax in viewer._plot_canvas._figure.get_axes() for t in ax.texts]
    assert texts == ["The results of z_1 cannot be shown: it has no result folder"]


# ── Dispatch of a scenario without a node group ──────────────────────────────────────────────────────────────


def test_dispatch_of_a_scenario_without_a_node_group_clears_the_figure(tk_root, tmp_path):
    """Dispatch mode, the canvas showing another scenario's figure (one line) on file 1 of 2.  Selecting a_1, which
    has no nodeGroupDispatch.parquet, leaves no line on the canvas, the message of the brief, File 1/1 and both
    file buttons disabled."""
    project = tmp_path / "P"
    for scenario in "ab":
        _result_folder(project, scenario)
    viewer = ResultViewer(tk_root, project, ProjectSettings())
    try:
        _pump(tk_root, 0.2)
        viewer._mode.set("dispatch")
        viewer._on_mode_changed()
        earlier = Figure()
        earlier.add_subplot(111).plot([0, 1], [2, 3])
        viewer._plot_canvas.display_figure(earlier)
        viewer._file_index, viewer._file_count = 0, 2
        viewer._update_file_nav()

        viewer._scenario_listbox.selection_clear(0, "end")
        viewer._scenario_listbox.selection_set(0)
        viewer._on_scenario_selected()
        _pump(tk_root, 0.2)

        axes = viewer._plot_canvas._figure.get_axes()
        assert [line for ax in axes for line in ax.get_lines()] == []
        assert [t.get_text() for ax in axes for t in ax.texts] == [NO_DISPATCH_GROUP]
        assert viewer._file_label.cget("text") == "File 1/1"
        assert str(viewer._prev_file_btn.cget("state")) == "disabled"
        assert str(viewer._next_file_btn.cget("state")) == "disabled"
    finally:
        viewer.destroy()


# ── Messages wrap ────────────────────────────────────────────────────────────────────────────────────────────


def test_a_long_message_wraps_to_the_plot_area(tk_root):
    """A 600 px wide plot area and a 190-character sentence at 14 pt (about 8 px a character: some 1500 px in one
    line): drawn, it takes more than one line, and the figure is no wider than the area."""
    top = tk.Toplevel(tk_root)
    top.geometry("600x400")
    canvas = PlotCanvas(top)
    canvas.pack(fill="both", expand=True)
    try:
        _pump(tk_root, 0.3)
        sentence = ("No node has a location: the network view places the nodes by the node parameters latitude and "
                    "longitude (or lat and lon), which FlexTool's input data does not define for nodes west, east")
        canvas.show_message(sentence)
        _pump(tk_root, 0.2)
        (ax,) = canvas._figure.get_axes()
        (text,) = ax.texts
        assert text.get_text() == sentence
        assert text.get_wrap()
        assert text._get_wrapped_text().count("\n") >= 1
        width_px = canvas._figure.get_size_inches()[0] * canvas._figure.get_dpi()
        assert width_px <= 600
    finally:
        top.destroy()


# ── Enter in Duration or Start; the variant letters' tooltip ─────────────────────────────────────────────────


@pytest.mark.parametrize("widget", ["_duration_spin", "_start_scale"])
@pytest.mark.parametrize("key", ["<Return>", "<KP_Enter>"])
def test_enter_in_duration_or_start_hands_the_focus_to_the_plots_list(tk_root, tmp_path, widget, key):
    project = tmp_path / "P"
    (project / "output_parquet").mkdir(parents=True)
    viewer = ResultViewer(tk_root, project, ProjectSettings())
    try:
        _pump(tk_root, 0.3)
        source = getattr(viewer, widget)
        source.focus_force()
        _pump(tk_root, 0.1)
        assert viewer.focus_get() is source
        source.event_generate(key)
        _pump(tk_root, 0.1)
        assert viewer.focus_get() is viewer._plot_tree
    finally:
        viewer.destroy()


def test_hovering_a_variant_letter_shows_the_plot_names_tooltip(tk_root, tmp_path):
    """The first plot entry visible in the Plots list: the pointer over its row of the variant grid shows the
    tooltip of the plot name (``_entry_tooltip_text`` of that entry); leaving the grid hides it."""
    project = tmp_path / "P"
    (project / "output_parquet").mkdir(parents=True)
    viewer = ResultViewer(tk_root, project, ProjectSettings())
    try:
        _pump(tk_root, 0.3)
        tree = viewer._plot_tree
        for group in tree.get_children():
            tree.item(group, open=True)
        _pump(tk_root, 0.2)
        iid = next(i for i in viewer._tree_entry_map if tree.bbox(i))
        _x, y, _w, h = tree.bbox(iid)

        viewer._variant_canvas.event_generate("<Motion>", x=2, y=y + h // 2)
        _pump(tk_root, 0.1)

        assert viewer._tooltip is not None
        assert viewer._tooltip_label.cget("text") == viewer._entry_tooltip_text(viewer._tree_entry_map[iid])
        viewer._variant_canvas.event_generate("<Leave>")
        _pump(tk_root, 0.1)
        assert viewer._tooltip is None
    finally:
        viewer.destroy()
