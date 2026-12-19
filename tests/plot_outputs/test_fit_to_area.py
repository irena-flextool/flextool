"""On screen the configured sizes are maximums: a figure drops subplot columns, then narrows its drawing area (down to
3 in), until it fits the plot area's width; the free vertical lengths (line / stack subplot height, the value axis of
vertical bars) shrink, down to 2 in, until it fits the height, then a file is shown as pages of fewer subplot rows
(``fit_area.fit_to_area`` / ``fit_area.page_to_area``), unless the plot has ``fixed_layout``: then it keeps its
columns and rows and scrolls.

Hand-derived widths.  Line / stack (plot_lines.py: LEFT_PAD 0.1, YLABEL_WIDTH 0.4, INTER_COL_GAP 0.2, RIGHT_PAD
0.2, LEGEND_GAP 0.15), value labels 0.5 in, drawing area d (6 in), a 1-in legend on the right and a y-label:
width(n, d) = 0.1 + 0.4 + (0.5 + d) n + 0.2 (n - 1) + 0.2 + 1.15, so 8.35 / 15.05 / 21.75 in for 1 / 2 / 3 columns
at d = 6, and 2.35 + d for one column.
Horizontal bars (plot_bars.py: LEFT_PAD 0.25, RIGHT_PAD 0.35, INTER_COL_GAP 0.4, YLABEL_WIDTH 0.4, LEGEND_GAP 0.15),
category labels 1 in, bar length b (4 in), a 1-in legend on the right and a y-label:
width(n, b) = (b + 1) n + 0.4 (n - 1) + 0.65 + 0.35 + 1.15, so 7.15 in for one subplot and 12.55 in for two columns.

Hand-derived heights.  Line / stack (plot_lines.py: TITLE_PAD 0.3, BOTTOM_PAD 0.6, SUBPLOT_VPAD 0.25 when the
subplots have titles, INTER_ROW_GAP 0.5), no x-label, subplot height h:
height(r, h) = 0.3 + r (h + 0.25) + 0.5 (r - 1) + 0.6, so 3h + 2.65 for three rows and 2h + 1.9 for two.
Vertical bars (plot_bars.py: TITLE_PAD 0.3, BOTTOM_PAD 0.35, XLABEL_HEIGHT 0.2, SUBPLOT_VPAD 0.3, INTER_ROW_GAP 0.6),
rotated category labels 1 in, a 1-in legend, an x-label, value axis b:
height(r, b) = 0.85 + r (b + 1.3) + 0.6 (r - 1), so b + 2.15 for one row and 2b + 4.05 for two.
"""
from __future__ import annotations

import types

import pytest

from flextool.plot_outputs.fit_area import MIN_FREE_LENGTH_IN, fit_to_area, fitted_length, page_to_area
from flextool.plot_outputs.plot_bars import _horizontal_bar_figure_width, _vertical_bar_figure_height
from flextool.plot_outputs.plot_lines import _line_figure_height, _line_figure_widths
from flextool.plot_outputs.subplot_helpers import BarLayoutParams, LineLayoutParams

LINE = {"value_label_width": 0.5, "legend_width": 1.0, "base_width": 6.0, "subplot_height": 3.0}
BAR = {"bar_label_width": 1.0, "total_label_width": 1.0, "legend_width": 1.0, "legend_height": 1.0,
       "base_bar_length": 4.0, "value_axis_width": 0.5}


def _plan(chart_type: str = "lines", spr: int = 3, n_subs: int = 4, orientation: str = "horizontal",
          layout: dict | None = None, xlabel: str | None = None, titles: bool = True):
    bar = chart_type == "bar"
    return types.SimpleNamespace(
        subplots_per_row=spr, chart_type=chart_type, layout_type="bar" if bar else "line",
        file_batches=[list(range(n_subs))], total_file_count=1,
        effective_plot_specs=[(f"s{i}" if titles else None, []) for i in range(n_subs)],
        layout_params=layout or (BAR if bar else LINE),
        batch_xlabels=None, batch_ylabels=None, xlabel=xlabel, ylabel="MW", legend_position="right",
        bar_orientation=orientation, page_offsets=None,
    )


def test_minimum_free_length():
    assert MIN_FREE_LENGTH_IN == 2.0


@pytest.mark.parametrize(
    ("preferred", "limit", "fitted"),
    [
        (6.0, 9.0, None),       # the preferred length fits: unchanged
        (6.0, 7.0, 4.8),        # 7 - 2.15 = 4.85 -> 4.8 (whole tenths, down)
        (6.0, 4.0, 2.0),        # 4 - 2.15 = 1.85: never below the minimum
        (2.0, 1.0, None),       # not longer than the minimum: as configured, never grown
    ],
)
def test_fitted_length(preferred, limit, fitted):
    assert fitted_length(preferred, MIN_FREE_LENGTH_IN, lambda b: b + 2.15, limit) == fitted


# ── Widths ──────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("n_cols, width", [(1, 8.35), (2, 15.05), (3, 21.75)])
def test_line_figure_width(n_cols, width):
    assert _line_figure_widths(LineLayoutParams(**LINE), n_cols, "right", True)[2] == pytest.approx(width)


@pytest.mark.parametrize("n_cols, width", [(1, 7.15), (2, 12.55)])
def test_horizontal_bar_figure_width(n_cols, width):
    assert _horizontal_bar_figure_width(BarLayoutParams(**BAR), n_cols, "right", True) == pytest.approx(width)


@pytest.mark.parametrize(
    ("max_width_in", "fit"),
    [
        (None, (3, None, None)),       # written to a file: as configured
        (30.0, (3, None, None)),
        (21.75, (3, None, None)),      # exactly fits
        (21.7, (2, None, None)),
        (15.05, (2, None, None)),
        (15.0, (1, None, None)),
        (8.35, (1, None, None)),
        (8.0, (1, 5.6, None)),         # 6 - 0.35 = 5.65 -> 5.6 (whole tenths, down)
        (5.35, (1, 3.0, None)),        # 2.35 + 3
        (4.0, (1, 3.0, None)),         # never below 3 in: the plot area scrolls
    ],
)
@pytest.mark.parametrize("chart_type", ["lines", "stack"])
def test_line_figure_drops_columns_then_narrows(chart_type, max_width_in, fit):
    assert fit_to_area(_plan(chart_type), 0, max_width_in, None) == fit


def test_fewer_subplots_than_columns():
    # Two subplots with subplots_per_row 3: at most two columns (as _calculate_grid_layout), still fitted.
    assert fit_to_area(_plan(n_subs=2), 0, 30.0, None) == (2, None, None)
    assert fit_to_area(_plan(n_subs=2), 0, 15.0, None) == (1, None, None)


@pytest.mark.parametrize(
    ("n_subs", "max_width_in", "fit"),
    [
        (2, 20.0, (2, None, None)),
        (2, 12.0, (2, 3.7, None)),     # 2 columns kept; excess 0.55 over 2 columns: 4 - 0.275 = 3.725 -> 3.7
        (2, 10.55, (2, 3.0, None)),    # excess 2 over 2 columns: 3.0
        (1, 6.65, (2, 3.5, None)),     # one subplot: 7.15 - 6.65 = 0.5 -> 3.5 (columns as configured)
    ],
)
def test_horizontal_bars_keep_their_columns_and_narrow(n_subs, max_width_in, fit):
    assert fit_to_area(_plan("bar", spr=2, n_subs=n_subs), 0, max_width_in, None) == fit


def test_horizontal_bars_keep_their_height():
    # The height of a horizontal-bar figure is bars x slot (text-sized): a short plot area scrolls, no paging.
    plan = _plan("bar", spr=1, n_subs=3)
    assert fit_to_area(plan, 0, None, 2.0) == (1, None, None)
    assert page_to_area(plan, None, 2.0) is plan


def test_vertical_bars_keep_their_width():
    # Their width comes from the number of bars.
    assert fit_to_area(_plan("bar", spr=2, orientation="vertical"), 0, 3.0, None) == (2, None, None)


# ── Heights ─────────────────────────────────────────────────────────────────────────────────────────────────────

VBAR = dict(BAR, base_bar_length=6.0)


def _vbar(n_subs: int = 1, spr: int = 1):
    return _plan("bar", spr=spr, n_subs=n_subs, orientation="vertical", layout=VBAR, xlabel="M CUR")


@pytest.mark.parametrize(("n_rows", "b", "height"), [(1, 6.0, 8.15), (2, 3.9, 11.85), (1, 0.5, 3.15)])
def test_vertical_bar_figure_height(n_rows, b, height):
    # (1, 0.5): the 1-in legend is taller than the value axis: 0.5 in of it hangs below the axis.
    layout = BarLayoutParams(**dict(VBAR, base_bar_length=b))
    assert _vertical_bar_figure_height(layout, n_rows, True) == pytest.approx(height)


@pytest.mark.parametrize(
    ("max_height_in", "fit"),
    [
        (None, (1, None, None)),
        (20.0, (1, None, None)),
        (8.15, (1, None, None)),       # exactly fits
        (7.0, (1, None, 4.8)),         # 7 - 2.15 = 4.85 -> 4.8
        (5.0, (1, None, 2.8)),
        (4.0, (1, None, 2.0)),         # 1.85: never below 2 in, the plot area scrolls
    ],
)
def test_vertical_bar_value_axis_fits_the_height(max_height_in, fit):
    assert fit_to_area(_vbar(), 0, None, max_height_in) == fit


def test_two_rows_of_vertical_bars_share_the_height():
    plan = _vbar(n_subs=2)
    assert page_to_area(plan, None, 12.0) is plan
    assert fit_to_area(plan, 0, None, 12.0) == (1, None, 3.9)     # (12 - 4.05) / 2 = 3.975 -> 3.9


def test_vertical_bar_rows_that_do_not_fit_go_to_pages():
    # 9 in: 2b + 4.05 <= 9 at b = 2.475 -> 2.4, not below 2 in: one page.
    assert page_to_area(_vbar(n_subs=2), None, 9.0).file_batches == [[0, 1]]
    assert fit_to_area(_vbar(n_subs=2), 0, None, 9.0) == (1, None, 2.4)
    # 8 in: 2b + 4.05 <= 8 needs b <= 1.975, below 2: one row per page, each 8 - 2.15 = 5.85 -> 5.8.
    paged = page_to_area(_vbar(n_subs=2), None, 8.0)
    assert paged.file_batches == [[0], [1]]
    assert paged.total_file_count == 2
    assert paged.page_offsets == [0, 1]
    assert fit_to_area(paged, 1, None, 8.0) == (1, None, 5.8)


@pytest.mark.parametrize(("n_rows", "h", "titles", "xlabel", "height"),
                         [(3, 4.0, True, None, 14.65), (2, 3.0, True, None, 7.9), (1, 4.0, False, "h", 5.15)])
def test_line_figure_height(n_rows, h, titles, xlabel, height):
    # (1, no titles, x-label): 0.3 + 4 + 0.6 + 0.25.
    layout = LineLayoutParams(**dict(LINE, subplot_height=h))
    assert _line_figure_height(layout, n_rows, titles, bool(xlabel)) == pytest.approx(height)


@pytest.mark.parametrize("chart_type", ["lines", "stack"])
def test_line_subplot_height_fits_the_height(chart_type):
    plan = _plan(chart_type, spr=1, n_subs=3, layout=dict(LINE, subplot_height=4.0))
    assert page_to_area(plan, None, 12.0) is plan
    assert fit_to_area(plan, 0, None, 12.0) == (1, None, 3.1)     # (12 - 2.65) / 3 = 3.117 -> 3.1
    assert fit_to_area(plan, 0, None, 20.0) == (1, None, None)


@pytest.mark.parametrize("chart_type", ["lines", "stack"])
def test_line_rows_that_do_not_fit_go_to_pages(chart_type):
    # Three rows at 2 in: 3 * 2 + 2.65 = 8.65 > 8.  Rows at 2 in: 2.75 r + 0.4 <= 8 -> 2 rows per page.
    plan = _plan(chart_type, spr=1, n_subs=3, layout=dict(LINE, subplot_height=4.0))
    paged = page_to_area(plan, None, 8.0)
    assert paged.file_batches == [[0, 1], [2]]
    assert paged.page_offsets == [0, 2]
    assert fit_to_area(paged, 0, None, 8.0) == (1, None, 3.0)      # 2h + 1.9 <= 8 -> 3.05 -> 3.0
    assert fit_to_area(paged, 1, None, 8.0) == (1, None, None)


def test_dropped_columns_add_rows_before_the_height_is_fitted():
    # Width 9 fits one column of the 3-column line plan (8.35): four rows of h, 4h + 0.9 + 1.0 + 1.5 = 4h + 3.4.
    plan = _plan("lines", spr=3, n_subs=4, layout=dict(LINE, subplot_height=4.0))
    assert fit_to_area(plan, 0, 9.0, 16.0) == (1, None, 3.1)       # (16 - 3.4) / 4 = 3.15 -> 3.1
    paged = page_to_area(plan, 9.0, 11.0)                           # 4 rows: 11.4 > 11; 2.75 r + 0.4 -> 3 rows
    assert paged.file_batches == [[0, 1, 2], [3]]


def test_fixed_layout_keeps_columns_and_rows_and_scrolls():
    # Eight subplots in two columns (four rows), drawing width 6, subplot height 4 (a NodeGroup indicators page).
    # Width: 0.1 + 0.4 + (0.5 + d) 2 + 0.2 + 0.2 + 1.15 = 3.05 + 2d; height: 4h + 3.4 (as above).
    plan = _plan("lines", spr=2, n_subs=8, layout=dict(LINE, base_width=6.0, subplot_height=4.0))
    plan.fixed_layout = True
    # 10 x 9 in: two columns kept, d = 3.475 -> 3.4; h = 1.4 -> 2 (the minimum); all four rows on one page.
    assert fit_to_area(plan, 0, 10.0, 9.0) == (2, 3.4, 2.0)
    assert page_to_area(plan, 10.0, 9.0) is plan
    # 17 x 12.6 in (a 4K screen): d = 6 fits (15.05), h = (12.6 - 3.4) / 4 = 2.3.
    assert fit_to_area(plan, 0, 17.0, 12.6) == (2, None, 2.3)
    # Without it: one column (8.35 in fits 10), eight rows, three per page (2.75 r + 0.4 <= 9).
    plan.fixed_layout = False
    assert fit_to_area(plan, 0, 10.0, 9.0).columns == 1
    assert page_to_area(plan, 10.0, 9.0).file_batches == [[0, 1, 2], [3, 4, 5], [6, 7]]

@pytest.mark.parametrize("builder_name", ["_build_lines_figure", "_build_stack_figure"])
@pytest.mark.parametrize(("spr", "max_width_in", "max_height_in"),
                         [(2, 30.0, None), (2, 9.0, None), (2, 6.0, None), (1, 3.0, None), (1, 30.0, 8.0),
                          (2, 30.0, 4.0)])
def test_built_line_figure_is_the_size_of_the_fit(builder_name, spr, max_width_in, max_height_in):
    """The builders draw what fit_to_area measured: a figure built with the fitted columns, drawing width and
    subplot height is exactly _line_figure_widths wide and _line_figure_height tall, and no larger than the plot
    area unless a length hit its minimum."""
    from dataclasses import replace

    import numpy as np
    import pandas as pd

    from flextool.plot_outputs import plot_lines
    from flextool.plot_outputs.plot_lines import _compute_line_layout

    times = [f"t{i}" for i in range(24)]
    frames = [(f"node{k}", pd.DataFrame({"u1": np.arange(24.0) + k, "u2": np.arange(24.0)}, index=times))
              for k in range(3)]
    layout = _compute_line_layout(frames, [], "right", spr, 6.0, 3.0, "1,.0f")
    plan = types.SimpleNamespace(
        subplots_per_row=spr, chart_type="lines" if "lines" in builder_name else "stack", layout_type="line",
        file_batches=[[0, 1, 2]], total_file_count=1, effective_plot_specs=[(t, []) for t, _ in frames],
        layout_params=vars(layout), batch_xlabels=None, batch_ylabels=None, xlabel=None, ylabel="MW",
        legend_position="right", page_offsets=None,
    )
    cols, drawing, height = fit_to_area(plan, 0, max_width_in, max_height_in)
    if drawing is not None:
        layout = replace(layout, base_width=drawing)
    if height is not None:
        layout = replace(layout, subplot_height=height)
    fig = getattr(plot_lines, builder_name)(
        frames, "test", [], [], pd.Index(times),
        subplots_per_row=cols, legend_position="right", xlabel=None, ylabel="MW",
        axis_bounds=None, axis_tick_format="1,.0f", always_include_zero_in_axis=True,
        layout=layout, shared_color_map=None, period_labels=None,
    )
    width, fig_height = fig.get_size_inches()
    n_cols = min(cols, 3)
    assert width == pytest.approx(_line_figure_widths(layout, n_cols, "right", True)[2])
    assert fig_height == pytest.approx(_line_figure_height(layout, -(-3 // n_cols), True, False))
    assert width <= max_width_in + 1e-9 or layout.base_width == pytest.approx(3.0)
    if max_height_in is not None:
        assert fig_height <= max_height_in + 1e-9 or layout.subplot_height == pytest.approx(2.0)


def _vertical_bar_plan(n_periods: int, base_length: float = 6.0):
    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd

    from flextool.plot_outputs.config import PlotConfig
    from flextool.plot_outputs.plan import compute_live_plan

    index = pd.MultiIndex.from_tuples([(u, f"p{k}") for u in ("A", "B", "C") for k in range(n_periods)],
                                      names=["unit", "period"])
    df = pd.DataFrame({"cost": [float(i + 1) for i in range(len(index))]}, index=index)
    df.columns.name = "parameter"
    cfg = PlotConfig(map_dimensions_for_plots=["ed_p", "bu_s"], bar_orientation="vertical",
                     base_length=base_length, subplots_per_row=1, xlabel="M CUR")
    return compute_live_plan(df, cfg, "Costs")


@pytest.mark.parametrize(("n_periods", "max_height_in"), [(1, None), (1, 7.0), (1, 4.0), (2, 12.0), (2, 9.0), (2, 7.0)])
def test_built_vertical_bar_figure_is_the_height_of_the_fit(n_periods, max_height_in):
    """A real vertical-bar plan (one subplot per period) drawn in a plot area *max_height_in* tall: the value axis
    is the fitted length and the figure is _vertical_bar_figure_height tall."""
    from flextool.plot_outputs.plan import build_figure_from_plan

    plan = page_to_area(_vertical_bar_plan(n_periods), None, max_height_in)
    layout = BarLayoutParams(**plan.layout_params)
    for page in range(plan.total_file_count):
        _, _, b = fit_to_area(plan, page, None, max_height_in)
        b = layout.base_bar_length if b is None else b
        fig = build_figure_from_plan(plan, page, area=(None, max_height_in))
        n_rows = len(plan.file_batches[page])
        expected = _vertical_bar_figure_height(BarLayoutParams(**dict(plan.layout_params, base_bar_length=b)),
                                               n_rows, True)
        assert fig.get_size_inches()[1] == pytest.approx(expected)
        assert fig.axes[0].get_position().height * fig.get_size_inches()[1] == pytest.approx(b)
        if max_height_in is not None:
            assert expected <= max_height_in + 1e-9 or b == pytest.approx(2.0)


# ── Dispatch and ramp envelope ──────────────────────────────────────────────────────────────────────────────────
# A 2.8-in drawing area with 0.8 in below (step labels) and 0.4 in above (title): 4 in in all.

@pytest.mark.parametrize(("max_height_in", "fig_height", "drawing"),
                         [(None, 4.0, 2.8), (10.0, 4.0, 2.8), (4.0, 4.0, 2.8), (3.9, 3.9, 2.7), (3.5, 3.5, 2.3),
                          (3.0, 3.2, 2.0)])
def test_dispatch_and_ramp_envelope_drawing_height_fits(max_height_in, fig_height, drawing):
    import numpy as np
    import pandas as pd

    from flextool.scenario_comparison.dispatch_plots import _build_dispatch_figure
    from flextool.scenario_comparison.ramp_plots import DOWN_BANDS, UP_BANDS, build_ramp_envelope_figure

    flows = pd.DataFrame({"a": np.arange(48.0), "b": -np.arange(48.0) / 2})
    envelope = pd.DataFrame({c: np.ones(24) for c in [*UP_BANDS, *DOWN_BANDS, "ramp_net_load", "ramp_demand"]})
    for fig in (_build_dispatch_figure(flows, pd.Series(np.arange(48.0)), "d", timeline=(0, 48),
                                       max_height_in=max_height_in),
                build_ramp_envelope_figure(envelope, "r", timeline=(0, 24), max_height_in=max_height_in)):
        height = fig.get_size_inches()[1]
        assert height == pytest.approx(fig_height)
        position = fig.axes[0].get_position()
        assert position.height * height == pytest.approx(drawing)
        assert position.y0 * height == pytest.approx(0.8)
