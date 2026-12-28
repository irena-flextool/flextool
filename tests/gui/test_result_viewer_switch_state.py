"""The result viewer across closes and switches: a closed viewer is freed, the dispatch y-axis is each scenario's
own, a slow build never replaces a later display, a scenario switch keeps the variant and the dispatch item, the
saved order keeps folders not listed now.

Expected values by hand (each test says how).  Run headless:
env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_result_viewer_switch_state.py --run-gui -n 1
"""
from __future__ import annotations

import gc
import time
import tkinter as tk
import types
import weakref
from pathlib import Path

import pandas as pd
import pytest

from flextool import project_paths
from flextool.gui.data_models import ProjectSettings
from flextool.gui.plot_config_reader import PlotEntry, PlotVariant
from flextool.gui.result_viewer import ResultViewer
from flextool.gui.result_viewer._helpers import merge_order
from flextool.run_record import write_status_atomic
from tests._support.result_frames import frame, table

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
    """Run the event loop for *seconds* (the viewer's start-up ``after`` calls fire, then nothing is pending)."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        root.update()
        time.sleep(0.01)


# ── A closed viewer is freed ──────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("how", ["close", "destroy"])
def test_a_closed_viewer_is_freed(tk_root, tmp_path: Path, how: str) -> None:
    """Closing the viewer (its window button: ``close``) or destroying it leaves nothing of it in Tcl: the ``all``
    bindings of the page keys are gone, and once the garbage collector ran no reference keeps the viewer (before,
    the ``bind_all`` and trace commands kept every viewer ever opened, with its loaded results)."""
    project = tmp_path / "P"
    (project / "output_parquet").mkdir(parents=True)
    viewer = ResultViewer(tk_root, project, ProjectSettings())
    _pump(tk_root, 0.2)
    assert tk_root.tk.call("bind", "all", "<Left>")             # bound while open
    getattr(viewer, how)()
    _pump(tk_root, 0.2)
    ref = weakref.ref(viewer)
    del viewer
    gc.collect()
    assert ref() is None
    for sequence in ("<Prior>", "<Next>", "<Left>", "<Right>"):
        assert tk_root.tk.call("bind", "all", sequence) == ""


def test_the_plot_wheel_binding_keeps_one_set_of_commands(tk_root, tmp_path: Path) -> None:
    """Each time the pointer enters the plot, the wheel is bound to ``all``: three commands (``<MouseWheel>``,
    ``<Button-4>``, ``<Button-5>``).  Entering three times leaves three commands, not nine; leaving deletes them."""
    project = tmp_path / "P"
    (project / "output_parquet").mkdir(parents=True)
    viewer = ResultViewer(tk_root, project, ProjectSettings())
    try:
        canvas = viewer._plot_canvas
        earlier: list[str] = []
        for _ in range(3):
            canvas._bind_mousewheel()
            earlier += [funcid for _seq, funcid in canvas._wheel_bindings]
        commands = set(tk_root.tk.call("info", "commands"))
        current = {funcid for _seq, funcid in canvas._wheel_bindings}
        assert len(current) == 3 and current <= commands
        assert not (set(earlier) - current) & commands
        canvas._unbind_mousewheel()
        assert not current & set(tk_root.tk.call("info", "commands"))
        assert tk_root.tk.call("bind", "all", "<Button-4>") == ""
    finally:
        viewer.close()


# ── The dispatch y-axis is each scenario's own ────────────────────────────────────────────────────────────────


def test_dispatch_axis_is_per_scenario_and_the_columns_are_unioned() -> None:
    """``big``: coal 1000 and 400 MW → range (0, 1000), 5 % margin 50 → (−50, 1050).  ``small`` afterwards:
    pv 1 and 0.5 → its own (0, 1) → (−0.05, 1.05), not big's; its columns are the union [coal, pv] with coal zero.
    ``small`` again over the second step only (pv 0.5): the range seen of it stays (0, 1).  ``big`` again: its own."""
    stub = types.SimpleNamespace(_dispatch_ylims={}, _dispatch_columns={})

    def axes(scenario, key, df, demand, timeline) -> tuple:
        flows = table(df.rename_axis(columns="flow"))
        flows, ylim = ResultViewer._stable_dispatch_axes(stub, scenario, key, flows, demand, timeline)
        return frame(flows), ylim

    big = pd.DataFrame({"coal": [1000.0, 400.0]})
    small = pd.DataFrame({"pv": [1.0, 0.5]})

    _df, ylim = axes("big", "G", big, None, (0, 2))
    assert ylim == pytest.approx((-50.0, 1050.0))
    df, ylim = axes("small", "G", small, None, (0, 2))
    assert ylim == pytest.approx((-0.05, 1.05))
    assert list(df.columns) == ["coal", "pv"] and df["coal"].tolist() == [0.0, 0.0]
    _df, ylim = axes("small", "G", small, None, (1, 2))
    assert ylim == pytest.approx((-0.05, 1.05))
    _df, ylim = axes("big", "G", big, None, (0, 2))
    assert ylim == pytest.approx((-50.0, 1050.0))


# ── A slow build never replaces a later display ───────────────────────────────────────────────────────────────


class _Canvas:
    def __init__(self) -> None:
        self.shown: list[tuple[str, object]] = []

    def display_figure(self, fig) -> None:
        self.shown.append(("figure", fig))

    def show_message(self, text: str) -> None:
        self.shown.append(("message", text))


def _render_stub(**extra) -> types.SimpleNamespace:
    stub = types.SimpleNamespace(_render_gen=1, _placeholder_after_id=None, _plot_canvas=_Canvas(), **extra)
    stub._cancel_placeholder = types.MethodType(ResultViewer._cancel_placeholder, stub)
    stub._supersede_render = types.MethodType(ResultViewer._supersede_render, stub)
    return stub


def test_a_slow_single_mode_build_does_not_replace_the_dispatch_figure() -> None:
    """A bar plot is being built with generation 1; the user switches to Dispatch and a nodeGroup is drawn
    (``_display_dispatch_iid``).  The bar plot arriving later is dropped: the canvas shows only the dispatch."""
    stub = _render_stub(
        _last_dispatch_iid=None, _dispatch_node_iids={}, _file_index=0, _file_count=1,
        _update_file_nav=lambda: None, _offer_dispatch_views=lambda *_a: "Dispatch",
    )
    stub._display_dispatch = lambda scenario, group: stub._plot_canvas.display_figure(f"dispatch {group}")
    ResultViewer._display_dispatch_iid(stub, "S", "dispatch_G")
    ResultViewer._on_plan_figure_ready(stub, 1, "bar plot", PlotVariant("a", "k", "default", "Bars"))
    ResultViewer._on_figure_error(stub, 1, "late error")
    assert stub._plot_canvas.shown == [("figure", "dispatch G")]


def test_every_replot_supersedes_a_pending_build() -> None:
    """``_trigger_replot`` with no plot selected shows "No plot selected"; a build of the earlier generation
    finishing after it is dropped."""
    class _Tree:
        def selection(self):
            return ()

    stub = _render_stub(_fit_state=None, _get_selected_scenarios=lambda: ["S"],
                        _mode=types.SimpleNamespace(get=lambda: "single"), _plot_tree=_Tree())
    ResultViewer._trigger_replot(stub)
    ResultViewer._on_plan_figure_ready(stub, 1, "bar plot", PlotVariant("a", "k", "default", "Bars"))
    assert stub._plot_canvas.shown == [("message", "No plot selected")]


# ── A scenario switch keeps the variant and the dispatch item ────────────────────────────────────────────────


def test_a_scenario_switch_moves_an_unavailable_variant() -> None:
    """Variant ``b`` is active; the new scenario has only variant ``a`` of the entry (its availability set holds
    ``(ka, default)``).  The replot after the switch draws ``a`` (before, it asked for ``b`` and said "No data")."""
    entry = PlotEntry("1.1", "E", "Entry", [PlotVariant("a", "ka", "default", "A"),
                                             PlotVariant("b", "kb", "default", "B")])
    drawn: list[str] = []

    class _Tree:
        def selection(self):
            return ("entry_1.1",)

    stub = types.SimpleNamespace(
        _viewer_settings=types.SimpleNamespace(last_scenario=""),
        _mode=types.SimpleNamespace(get=lambda: "single"),
        _get_selected_scenarios=lambda: ["S2"],
        _update_run_note=lambda _folders: None,
        _update_tree_availability=lambda: None,
        _plot_tree=_Tree(),
        _is_entry_disabled=lambda _iid: False,
        _tree_entry_map={"entry_1.1": entry},
        _current_availability={("ka", "default")},
        _active_variant="b",
        _all_variant_letters=["a", "b"],
        _redraw_variant_grid=lambda: None,
    )
    stub._find_nearest_available = types.MethodType(ResultViewer._find_nearest_available, stub)
    stub._populate_variant_panel = types.MethodType(ResultViewer._populate_variant_panel, stub)
    stub._get_active_variant = types.MethodType(ResultViewer._get_active_variant, stub)
    stub._trigger_replot = lambda: drawn.append(stub._get_active_variant(entry).letter)
    ResultViewer._on_scenario_selected(stub)
    assert drawn == ["a"]


# ── The saved order keeps folders not listed now ─────────────────────────────────────────────────────────────


def test_merge_order() -> None:
    """Saved [a, b, c, d]; the listed b and d reordered to [d, b] take b's and d's places → [a, d, c, b]; a new
    listed e goes last; c gone from disk is dropped."""
    assert merge_order(["a", "b", "c", "d"], ["d", "b"], {"a", "b", "c", "d"}) == ["a", "d", "c", "b"]
    assert merge_order(["a", "b", "c", "d"], ["d", "b", "e"], {"a", "b", "c", "d", "e"}) == [
        "a", "d", "c", "b", "e"]
    assert merge_order(["a", "b", "c", "d"], ["d", "b"], {"a", "b", "d"}) == ["a", "d", "b"]


def _result_folder(project: Path, folder: str, scenario: str) -> None:
    path = project_paths.parquet_dir(project) / folder
    path.mkdir(parents=True)
    (path / "unit_flow.parquet").write_bytes(b"PAR1")
    stamp = "2026-12-23T10:00:00+00:00"
    write_status_atomic(path, {
        "run_id": f"run-{folder}", "state": "succeeded", "started_at": stamp, "finished_at": stamp,
        "input": {"scenario": scenario}, "outputs": {"parquet_state": "written", "results_format": 2},
    })


def _order_stub(project: Path, settings: ProjectSettings) -> types.SimpleNamespace:
    stub = types.SimpleNamespace(_project_path=project, _settings=settings, _shown_folders=set(), saves=[],
                                 replots=[])
    for name in ("_scan_scenarios", "_folder_keys", "_key_folders", "_on_comp_tree_reordered"):
        setattr(stub, name, types.MethodType(getattr(ResultViewer, name), stub))
    stub._schedule_settings_save = lambda: stub.saves.append(1)
    stub._clear_live_plan = lambda: None
    stub._trigger_replot = lambda: stub.replots.append(1)
    return stub


def test_an_unticked_folder_keeps_its_place_in_the_saved_order(tmp_path: Path) -> None:
    """Folders a_1, b_1, c_1 (runs of a, b, c of source 1), saved order [1|a, 1|b, 1|c]; only a and c are ticked in
    the main window.  The viewer lists [a_1, c_1] and the saved order stays [1|a, 1|b, 1|c] (before, it became
    [1|a, 1|c] and b came back last).  A reorder in the comparison tree to [c_1, a_1] gives [1|c, 1|b, 1|a]."""
    project = tmp_path / "P"
    for scenario in ("a", "b", "c"):
        _result_folder(project, f"{scenario}_1", scenario)
    settings = ProjectSettings()
    settings.executed_scenario_order = ["1|a", "1|b", "1|c"]
    settings.checked_executed_scenarios = ["1|a", "1|c"]
    stub = _order_stub(project, settings)

    assert stub._scan_scenarios() == ["a_1", "c_1"]
    assert settings.executed_scenario_order == ["1|a", "1|b", "1|c"]

    stub._on_comp_tree_reordered(["c_1", "a_1"])
    assert settings.executed_scenario_order == ["1|c", "1|b", "1|a"]
    assert stub.replots == [1]


# ── Left / Right in a text box ────────────────────────────────────────────────────────────────────────────────


def test_left_and_right_in_the_duration_box_move_its_cursor_not_the_file(tk_root, tmp_path: Path) -> None:
    """← / → page the plot's files from a button or the plot, but in the Duration box (a spin box, a text field)
    they are the box's own: the handler leaves them to it (returns ``None``) and the file stays.  By hand: three
    files, on the second (index 1); → from the Duration box keeps index 1, → from the window itself goes to 2."""
    project = tmp_path / "P"
    (project / "output_parquet").mkdir(parents=True)
    viewer = ResultViewer(tk_root, project, ProjectSettings())
    try:
        _pump(tk_root, 0.2)
        viewer._file_count, viewer._file_index = 3, 1
        viewer._trigger_replot = lambda: None
        for widget in (viewer._duration_spin,):
            assert viewer._on_next_file_event(types.SimpleNamespace(widget=widget, keysym="Right")) is None
            assert viewer._on_prev_file_event(types.SimpleNamespace(widget=widget, keysym="Left")) is None
            assert viewer._file_index == 1
        assert viewer._on_next_file_event(types.SimpleNamespace(widget=viewer, keysym="Right")) == "break"
        assert viewer._file_index == 2
    finally:
        viewer.destroy()
