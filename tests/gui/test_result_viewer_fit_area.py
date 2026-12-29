"""The result viewer fits a plan figure to the plot area: a file whose subplot rows do not fit is shown as pages, and
a resize that changes the paging or the fit replots, keeping the first subplot of the page on screen.

Fixture: a line plot of three nodes (one subplot each, titled), ``subplots_per_row`` 1, ``base_length`` (subplot
height) 4 in, no x-label.  Heights (plot_lines.py: TITLE_PAD 0.3, BOTTOM_PAD 0.6, SUBPLOT_VPAD 0.25, INTER_ROW_GAP
0.5): height(r, h) = 0.9 + r (h + 0.25) + 0.5 (r - 1).  Three rows need 3 · 2 + 2.65 = 8.65 in at the 2-in
minimum: an 8-in area holds two rows (2.75 r + 0.4 <= 8), so pages [node0, node1] and [node2]; a 20-in area holds
the three rows at the full 4 in (14.65 in).  No Tk window is opened.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flextool.gui.result_viewer import ResultViewer  # noqa: E402
from flextool.plot_outputs.config import PlotConfig  # noqa: E402
from tests._support.plot_figures import live_plan  # noqa: E402
from tests._support.result_frames import table  # noqa: E402


class _Var:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


class _Canvas:
    def __init__(self, size):
        self.size = size

    def available_size_in(self):
        return self.size


class _Viewer:
    """What ``_fit_plan`` / ``_on_plot_size_changed`` touch."""

    def __init__(self, plan, size):
        self._plot_canvas = _Canvas(size)
        self._mode = _Var("single")
        self._live_plan = plan
        self._file_index = 0
        self._file_count = 1
        self._fit_state = None
        self.replots = 0

    def _fit_plan(self, plan):
        return ResultViewer._fit_plan(self, plan)

    def _on_plot_size_changed(self):
        return ResultViewer._on_plot_size_changed(self)

    def _trigger_replot(self):
        self.replots += 1
        self._fit_plan(self._live_plan)


def _plan():
    times = [f"t{i:02d}" for i in range(24)]
    cols = pd.MultiIndex.from_tuples([(f"node{k}",) for k in range(3)], names=["node"])
    df = pd.DataFrame(np.arange(72.0).reshape(24, 3), index=pd.Index(times, name="time"), columns=cols)
    cfg = PlotConfig(map_dimensions_for_plots=["t_e", "t_u"], subplots_per_row=1, base_length=4.0)
    return live_plan(df, cfg, "Flows")


def test_rows_that_do_not_fit_are_pages_and_a_resize_keeps_the_subplot_on_screen():
    plan = _plan()
    assert plan.file_batches == [[0, 1, 2]]
    viewer = _Viewer(plan, (20.0, 8.0))
    paged, area = viewer._fit_plan(plan)
    assert area == (20.0, 8.0)
    assert paged.file_batches == [[0, 1], [2]] and viewer._file_count == 2
    assert viewer._fit_state[3].height == 3.0                       # 2h + 1.9 <= 8 -> 3.05 -> 3.0

    viewer._file_index = 1                                          # the user pages to node2
    viewer._fit_plan(plan)
    viewer._plot_canvas.size = (20.0, 20.0)                         # the window grows: one page at 4 in
    viewer._on_plot_size_changed()
    assert viewer.replots == 1
    assert viewer._file_count == 1 and viewer._file_index == 0      # the page that holds node2
    assert viewer._fit_state[3].height is None

    viewer._plot_canvas.size = (20.0, 19.0)                         # still holds 14.65 in: nothing to redraw
    viewer._on_plot_size_changed()
    assert viewer.replots == 1


class _StepViewer(_Viewer):
    """A dispatch-mode viewer whose figure was drawn by ``_show_step_figure`` / the ramp frequency view."""

    def __init__(self, size):
        super().__init__(None, size)
        self._mode = _Var("dispatch")
        self.shown = None
        self._plot_canvas.display_figure = lambda fig: setattr(self, "shown", fig)

    def _update_file_nav(self):
        pass

    def _trigger_replot(self):
        self.replots += 1


def test_a_resize_refits_a_dispatch_figure_only_when_its_width_or_height_fit_changes():
    # Dispatch with labels a, b, Demand: 11.8 in wide, 2.644 in fixed; 4 in tall, 1.2 in fixed.
    from flextool.scenario_comparison.dispatch_plots import _build_dispatch_figure

    viewer = _StepViewer((8.0, 10.0))
    area = viewer._plot_canvas.available_size_in()
    flows = pd.DataFrame({"a": np.arange(48.0), "b": -np.arange(48.0) / 2})
    fig = _build_dispatch_figure(table(flows), table(pd.Series(np.arange(48.0))), "d", timeline=(0, 48), area=area)
    ResultViewer._show_step_figure(viewer, fig, area)
    assert viewer.shown is fig and viewer._fit_state[0] == "step"
    viewer._plot_canvas.size = (8.04, 12.0)            # drawing 5.396 -> still 5.3, height still 4: no redraw
    viewer._on_plot_size_changed()
    assert viewer.replots == 0
    viewer._plot_canvas.size = (9.0, 12.0)             # 6.356 -> 6.3
    viewer._on_plot_size_changed()
    assert viewer.replots == 1
    viewer._plot_canvas.size = (8.0, 3.5)              # height 3.5 -> drawing 2.3
    viewer._on_plot_size_changed()
    assert viewer.replots == 2


def test_a_resize_repages_a_ramp_frequency_figure_keeping_its_period_on_screen():
    # Three periods: 4.5 in tall holds one per page (2 rows at 2 in: 6.8 in); 9 in holds two (pages [0, 1], [2]).
    from flextool.scenario_comparison.ramp_plots import ramp_histogram_pages, ramp_histogram_size

    viewer = _StepViewer((8.0, 4.5))
    pages = ramp_histogram_pages(3, 4.5)
    viewer._file_index = 2                              # the user is on the third period
    viewer._fit_state = ("histogram", 3, pages, 2, ramp_histogram_size(1, (8.0, 4.5)))
    viewer._plot_canvas.size = (8.0, 4.6)               # still one period a page, same size
    viewer._on_plot_size_changed()
    assert viewer.replots == 0
    viewer._plot_canvas.size = (8.0, 9.0)
    viewer._on_plot_size_changed()
    assert viewer.replots == 1 and viewer._file_index == 1      # page [2] of [[0, 1], [2]]


def test_the_time_window_keeps_the_ramp_frequency_page():
    """Start / Duration do not change the ramp frequency view (every period): a change keeps its page; elsewhere
    it starts from the first file."""
    import types

    from flextool.gui.result_viewer._helpers import _DISPATCH_VIEWS

    for mode, view, page in (("dispatch", _DISPATCH_VIEWS[2], 2), ("dispatch", _DISPATCH_VIEWS[1], 0),
                             ("single", _DISPATCH_VIEWS[2], 0)):
        stub = types.SimpleNamespace(
            _updating_time_range=False, _suppress_duration_save=True, _file_index=2, replots=0,
            _mode=_Var(mode), _dispatch_view_name=lambda view=view: view, _start_var=_Var(0), _duration_var=_Var(168))
        stub._trigger_replot = lambda stub=stub: setattr(stub, "replots", stub.replots + 1)
        ResultViewer._on_time_range_changed(stub)
        assert (stub._file_index, stub.replots) == (page, 1)


def test_an_unreadable_time_window_does_not_replot():
    """While the Duration (or Start) box holds no number, e.g. emptied to type a new value, the plot stays as it was:
    no replot (before, the plot was replaced by "Plot error: expected floating-point number")."""
    import tkinter as tk
    import types

    class _Empty:
        def get(self):
            raise tk.TclError('expected floating-point number but got ""')

    for start, duration in ((_Var(0), _Empty()), (_Empty(), _Var(168)), (_Var(0), _Var(0))):
        stub = types.SimpleNamespace(
            _updating_time_range=False, _suppress_duration_save=True, _file_index=2, replots=0,
            _mode=_Var("single"), _dispatch_view_name=lambda: "", _start_var=start, _duration_var=duration)
        stub._trigger_replot = lambda stub=stub: setattr(stub, "replots", stub.replots + 1)
        ResultViewer._on_time_range_changed(stub)
        assert (stub._file_index, stub.replots) == (2, 0)
