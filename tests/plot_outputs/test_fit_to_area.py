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

from flextool.plot_outputs.plan import Subplot
from flextool.plot_outputs.fit_area import MIN_FREE_LENGTH_IN, fit_to_area, fitted_length, page_to_area
from flextool.plot_outputs.plot_bars import (
    _horizontal_bar_figure_height, _horizontal_bar_figure_width, _vertical_bar_figure_height,
    _vertical_bar_figure_width,
)
from flextool.plot_outputs.plot_lines import _line_figure_height, _line_figure_widths
from flextool.plot_outputs.subplot_helpers import BarLayoutParams, LineLayoutParams
from tests._support.result_frames import table

LINE = {"value_label_width": 0.5, "legend_width": 1.0, "base_width": 6.0, "subplot_height": 3.0}
BAR = {"bar_label_width": 1.0, "total_label_width": 1.0, "legend_width": 1.0, "legend_height": 1.0,
       "base_bar_length": 4.0, "value_axis_width": 0.5}


def _plan(chart_type: str = "lines", spr: int = 3, n_subs: int = 4, orientation: str = "horizontal",
          layout: dict | None = None, xlabel: str | None = None, titles: bool = True):
    bar = chart_type == "bar"
    return types.SimpleNamespace(
        subplots_per_row=spr, chart_type=chart_type, layout_type="bar" if bar else "line",
        file_batches=[list(range(n_subs))], total_file_count=1,
        subplots=[Subplot(f"s{i}" if titles else None, [], []) for i in range(n_subs)],
        layout_params=layout or (BAR if bar else LINE),
        batch_xlabels=None, batch_ylabels=None, xlabel=xlabel, ylabel="MW", legend_position="right",
        bar_orientation=orientation, page_offsets=None, legend_entries=[("the same",)] * n_subs,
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
    ("n_subs", "max_width_in", "fixed", "fit"),
    [
        (2, 20.0, False, (2, None, None)),
        (2, 12.0, False, (1, None, None)),     # 2 columns 12.55 > 12: one column, 7.15 fits
        (2, 6.65, False, (1, 3.5, None)),      # one column, then 7.15 - 6.65 = 0.5 -> 3.5
        (1, 6.65, False, (1, 3.5, None)),
        (2, 12.0, True, (2, 3.7, None)),       # fixed_layout keeps 2 columns: 4 - 0.55 / 2 = 3.725 -> 3.7
    ],
)
def test_horizontal_bars_drop_columns_then_narrow(n_subs, max_width_in, fixed, fit):
    plan = _plan("bar", spr=2, n_subs=n_subs)
    plan.fixed_layout = fixed
    assert fit_to_area(plan, 0, max_width_in, None) == fit


# Horizontal-bar heights (plot_bars.py: TITLE_PAD 0.3, BOTTOM_PAD 0.35, SUBPLOT_VPAD 0.3, INTER_ROW_GAP 0.6), no
# x-label, subplots whose bars take e in (10 simple bars: 10 x 0.168 = 1.68): a row is its tallest subplot e + 0.3,
# and the 1-in legend adds max(0, 1 - (smallest e + 0.3) + 0.3).
# Subplots e = 1.68, 0.5, 3.0, 0.5 (sizes 1.98, 0.8, 3.3, 0.8), one column:
#   [0, 1] 1.98 + 0.8 + 0.6 + 0.65 + 0.5 = 4.53; [2] 3.3 + 0.65 = 3.95; [2, 3] 3.3 + 0.8 + 0.6 + 0.65 + 0.5 = 5.85;
#   all four 1.98 + 0.8 + 3.3 + 0.8 + 3 x 0.6 + 0.65 + 0.5 = 9.83.
UNEVEN = {0: 1.68, 1: 0.5, 2: 3.0, 3: 0.5}


@pytest.mark.parametrize(("spr", "max_width_in", "max_height_in", "pages"),
                         [(1, None, 20.0, None), (1, None, 6.0, [[0, 1], [2, 3]]),
                          (1, None, 5.0, [[0, 1], [2], [3]]),
                          # two columns, rows 1.98 and 3.3: 1.98 + 3.3 + 0.6 + 0.65 + 0.5 = 7.03 > 6
                          (2, None, 6.0, [[0, 1], [2, 3]]), (2, None, 8.0, None),
                          # 12 in wide holds one column: the rows of the one-column layout are paged
                          (2, 12.0, 5.0, [[0, 1], [2], [3]]),
                          (1, None, 2.0, [[0], [1], [2], [3]])])     # a row taller than the area: its own page
def test_horizontal_bar_rows_that_do_not_fit_go_to_pages(spr, max_width_in, max_height_in, pages):
    plan = _plan("bar", spr=spr, n_subs=4)
    plan.bar_extents = dict(UNEVEN)
    paged = page_to_area(plan, max_width_in, max_height_in)
    if pages is None:
        assert paged is plan
    else:
        assert paged.file_batches == pages
        assert paged.page_offsets == [page[0] for page in pages]


def test_horizontal_bar_figure_height():
    layout = BarLayoutParams(**BAR)
    assert _horizontal_bar_figure_height(layout, [1.68, 0.5], 1, False) == pytest.approx(4.53)
    assert _horizontal_bar_figure_height(layout, [3.0, 0.5], 1, True) == pytest.approx(6.05)   # + 0.2 x-label
    assert _horizontal_bar_figure_height(layout, [3.0, 0.5], 2, False) == pytest.approx(4.45)  # one row


# Vertical-bar widths (plot_bars.py: LEFT_PAD 0.25, YLABEL_WIDTH 0.4, RIGHT_PAD 0.35, INTER_COL_GAP 0.4,
# LEGEND_GAP 0.15): value-axis labels 0.5 in, a subplot's bars e, a 1-in legend on the right once per row:
# width = 0.65 + sum(0.5 + e + 0.35) + 0.4 (columns - 1) + 1.15; two subplots of 2 in: 7.9 in 2 columns, 4.65 in 1.

@pytest.mark.parametrize(("max_width_in", "columns"), [(None, 2), (8.0, 2), (7.9, 2), (7.0, 1), (3.0, 1)])
def test_vertical_bars_drop_columns(max_width_in, columns):
    plan = _plan("bar", spr=2, n_subs=2, orientation="vertical")
    plan.bar_extents = {0: 2.0, 1: 2.0}
    assert _vertical_bar_figure_width(BarLayoutParams(**BAR), [2.0, 2.0], 2, "right", True) == pytest.approx(7.9)
    assert fit_to_area(plan, 0, max_width_in, None if max_width_in else 30.0).columns == columns


def test_dropped_vertical_bar_columns_add_rows_before_the_height_is_fitted():
    # 7 in wide: one column, two rows: 2b + 4.05 <= 12 -> 3.975 -> 3.9.
    plan = _plan("bar", spr=2, n_subs=2, orientation="vertical", layout=dict(BAR, base_bar_length=6.0),
                 xlabel="M CUR")
    plan.bar_extents = {0: 2.0, 1: 2.0}
    assert fit_to_area(plan, 0, 7.0, 12.0) == (1, None, 3.9)
    assert fit_to_area(plan, 0, 30.0, 12.0) == (2, None, None)     # two columns, one row: 6 + 2.15 fits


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

    from flextool.plot_outputs import plot_lines
    from flextool.plot_outputs.plot_lines import SubplotData, _compute_line_layout

    subplots = [SubplotData(f"node{k}", [("u1",), ("u2",)], np.column_stack([np.arange(24.0) + k, np.arange(24.0)]))
                for k in range(3)]
    layout = _compute_line_layout(subplots, "right", 6.0, 3.0, "1,.0f")
    plan = types.SimpleNamespace(
        subplots_per_row=spr, chart_type="lines" if "lines" in builder_name else "stack", layout_type="line",
        file_batches=[[0, 1, 2]], total_file_count=1, subplots=subplots,
        layout_params=vars(layout), batch_xlabels=None, batch_ylabels=None, xlabel=None, ylabel="MW",
        legend_position="right", page_offsets=None, legend_entries=[sub.legend_entries() for sub in subplots],
    )
    cols, drawing, height = fit_to_area(plan, 0, max_width_in, max_height_in)
    if drawing is not None:
        layout = replace(layout, base_width=drawing)
    if height is not None:
        layout = replace(layout, subplot_height=height)
    fig = getattr(plot_lines, builder_name)(
        subplots, "test", [f"t{i}" for i in range(24)],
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
    from tests._support.plot_figures import live_plan

    index = pd.MultiIndex.from_tuples([(u, f"p{k}") for u in ("A", "B", "C") for k in range(n_periods)],
                                      names=["unit", "period"])
    df = pd.DataFrame({"cost": [float(i + 1) for i in range(len(index))]}, index=index)
    df.columns.name = "parameter"
    cfg = PlotConfig(map_dimensions_for_plots=["ed_p", "bu_s"], bar_orientation="vertical",
                     base_length=base_length, subplots_per_row=1, xlabel="M CUR")
    return live_plan(df, cfg, "Costs")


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


def _horizontal_bar_plan(n_periods: int = 4, n_units: int = 10):
    """A real horizontal-bar plan: one subplot per period, *n_units* simple bars each (bars 10 x 0.168 = 1.68 in),
    two subplot columns."""
    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd

    from flextool.plot_outputs.config import PlotConfig
    from tests._support.plot_figures import live_plan

    index = pd.MultiIndex.from_tuples([(f"unit{u:02d}", f"p{k}") for u in range(n_units) for k in range(n_periods)],
                                      names=["unit", "period"])
    df = pd.DataFrame({"capacity": [float(i + 1) for i in range(len(index))]}, index=index)
    df.columns.name = "parameter"
    cfg = PlotConfig(map_dimensions_for_plots=["ed_p", "bu_s"], bar_orientation="horizontal", base_length=4.0,
                     subplots_per_row=2, ylabel="unit")
    return live_plan(df, cfg, "Capacity")


@pytest.mark.parametrize(("max_width_in", "max_height_in"), [(None, None), (30.0, 30.0), (10.0, 6.0), (6.0, 3.0)])
def test_built_horizontal_bar_figure_is_the_size_of_the_fit(max_width_in, max_height_in):
    """A real horizontal-bar plan drawn in a plot area: each page is drawn in the fitted columns and bar length,
    _horizontal_bar_figure_width wide and _horizontal_bar_figure_height tall, and within the area unless the bars
    hit 3 in or a single row is taller than the area."""
    from dataclasses import replace

    from flextool.plot_outputs.fit_area import _bar_extents
    from flextool.plot_outputs.plan import build_figure_from_plan

    plan = page_to_area(_horizontal_bar_plan(), max_width_in, max_height_in)
    layout = BarLayoutParams(**plan.layout_params)
    for page in range(plan.total_file_count):
        cols, b, _ = fit_to_area(plan, page, max_width_in, max_height_in)
        b = layout.base_bar_length if b is None else b
        extents = _bar_extents(plan, page)
        n_cols = min(cols, len(extents))
        fig = build_figure_from_plan(plan, page, area=(max_width_in, max_height_in))
        width, height = fig.get_size_inches()
        assert width == pytest.approx(_horizontal_bar_figure_width(replace(layout, base_bar_length=b), n_cols,
                                                                   "right", True))
        assert height == pytest.approx(_horizontal_bar_figure_height(layout, extents, n_cols, False))
        if max_width_in is not None:
            assert width <= max_width_in + 1e-9 or b == pytest.approx(3.0)
            assert height <= max_height_in + 1e-9 or len(extents) <= n_cols
    if max_width_in is None:
        assert plan.total_file_count == 1 and fit_to_area(plan, 0, None, None).columns == 2


def test_horizontal_bars_in_a_narrow_area_are_one_column_on_pages():
    # Two columns at 4 in: 2 (4 + 0.486) + 0.4 + 0.25 + 0.4 + 0.35 + 2.3 + 0.15 = 12.822 > 10; one column: 7.936.
    # Rows of 1.68 + 0.3 = 1.98: 1.98 r + 0.6 (r - 1) + 0.65 <= 6 -> two rows per page.
    plan = page_to_area(_horizontal_bar_plan(), 10.0, 6.0)
    assert plan.file_batches == [[0, 1], [2, 3]]
    assert fit_to_area(plan, 0, 10.0, 6.0) == (1, None, None)


def test_single_vertical_bar_figure_shows_its_y_label():
    """The y-label of a one-subplot vertical-bar figure lies inside the figure (it had no left pad)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from flextool.plot_outputs.plan import build_figure_from_plan

    plan = _vertical_bar_plan(1)
    plan.ylabel = "M CUR"
    fig = build_figure_from_plan(plan, 0)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()                      # places the axis label
    renderer = canvas.get_renderer()
    label = fig.axes[0].yaxis.label
    assert label.get_text() == "M CUR"
    assert label.get_window_extent(renderer).x0 >= 0
    layout = BarLayoutParams(**plan.layout_params)
    # 0.25 + 0.4 (y-label) + value axis + bars + 0.35 + legend
    assert fig.get_size_inches()[0] == pytest.approx(_vertical_bar_figure_width(
        layout, [fig.axes[0].get_position().width * fig.get_size_inches()[0]], 1, plan.legend_position, True))
    assert fig.axes[0].get_position().x0 * fig.get_size_inches()[0] == pytest.approx(0.65 + layout.value_axis_width)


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
    for fig in (_build_dispatch_figure(table(flows), table(pd.Series(np.arange(48.0))), "d", timeline=(0, 48),
                                       area=(None, max_height_in)),
                build_ramp_envelope_figure(table(envelope), "r", timeline=(0, 24), area=(None, max_height_in))):
        height = fig.get_size_inches()[1]
        assert height == pytest.approx(fig_height)
        position = fig.axes[0].get_position()
        assert position.height * height == pytest.approx(drawing)
        assert position.y0 * height == pytest.approx(0.8)


# Widths.  Dispatch with the labels a, b and Demand: legend L = max(1.5, 6 x 0.08 + 0.6) = 1.5, figure 10 + L + 0.3
# = 11.8 in, axes from 0.08 of it (0.944 in) to 1.7 in (L + 0.2) from the right: drawing 9.156 in, 2.644 in fixed.
# Ramp envelope: 12 in, axes from 0.08 (0.96 in) over 0.74 (8.88 in): 3.12 in fixed.

@pytest.mark.parametrize(("max_width_in", "dispatch", "envelope"),
                         [(None, None, None), (20.0, None, None),
                          (8.0, 5.3, 4.8),        # 8 - 2.644 = 5.356 -> 5.3; 8 - 3.12 = 4.88 -> 4.8
                          (5.0, 3.0, 3.0)])       # never below 3 in: the plot area scrolls
def test_dispatch_and_ramp_envelope_drawing_width_fits(max_width_in, dispatch, envelope):
    import numpy as np
    import pandas as pd

    from flextool.scenario_comparison.dispatch_plots import _build_dispatch_figure
    from flextool.scenario_comparison.ramp_plots import DOWN_BANDS, UP_BANDS, build_ramp_envelope_figure

    flows = pd.DataFrame({"a": np.arange(48.0), "b": -np.arange(48.0) / 2})
    envelope_df = pd.DataFrame({c: np.ones(24) for c in [*UP_BANDS, *DOWN_BANDS, "ramp_net_load", "ramp_demand"]})
    figures = ((_build_dispatch_figure(table(flows), table(pd.Series(np.arange(48.0))), "d", timeline=(0, 48),
                                       area=(max_width_in, None)), 11.8, 0.944, 9.156, dispatch),
               (build_ramp_envelope_figure(table(envelope_df), "r", timeline=(0, 24), area=(max_width_in, None)),
                12.0, 0.96, 8.88, envelope))
    for fig, width, left, preferred, drawing in figures:
        fig_width = fig.get_size_inches()[0]
        position = fig.axes[0].get_position()
        assert position.x0 * fig_width == pytest.approx(left)
        assert position.width * fig_width == pytest.approx(preferred if drawing is None else drawing)
        assert fig_width == pytest.approx(width if drawing is None else width - preferred + drawing)
        assert fig.get_size_inches()[1] == pytest.approx(4.0)


# ── Ramp frequency ──────────────────────────────────────────────────────────────────────────────────────────────
# Per period a drawing area d (2.2 in) and 1 in of text, plus 0.8 in: height(r, d) = r (d + 1) + 0.8 (10.4 in for
# three periods at 2.2).  10 in wide, of which 1 in is text: drawing 9 in, at least 3.

@pytest.mark.parametrize(("n_periods", "max_height_in", "pages"),
                         [(3, None, [[0, 1, 2]]), (3, 12.0, [[0, 1, 2]]),
                          (3, 9.8, [[0, 1, 2]]),          # 3 (2 + 1) + 0.8 = 9.8 fits at the 2-in minimum
                          (3, 9.0, [[0, 1], [2]]),        # 2 rows: 6.8 <= 9
                          (3, 4.5, [[0], [1], [2]]),      # 2 rows at 2 in: 6.8 > 4.5
                          (1, 2.0, [[0]])])
def test_ramp_frequency_pages(n_periods, max_height_in, pages):
    from flextool.scenario_comparison.ramp_plots import ramp_histogram_pages

    assert ramp_histogram_pages(n_periods, max_height_in) == pages


@pytest.mark.parametrize(("n_rows", "area", "size"),
                         [(3, None, (10.0, 10.4)), (3, (20.0, 20.0), (10.0, 10.4)),
                          (3, (8.0, 9.8), (8.0, 9.8)),        # 7 in drawing; 3 (d + 1) + 0.8 <= 9.8 -> d = 2.0
                          (2, (8.55, 9.0), (8.5, 7.2)),       # 7.55 -> 7.5; 2 (d + 1) + 0.8 <= 9 -> 3.1 > 2.2: as is
                          (1, (3.0, 4.5), (4.0, 4.0)),        # 3-in minimum (scrolls); 4.0 fits 4.5
                          (1, (6.0, 3.5), (6.0, 3.8))])       # 3.5 - 1.8 = 1.7: not below 2 in (scrolls)
def test_ramp_frequency_size(n_rows, area, size):
    from flextool.scenario_comparison.ramp_plots import ramp_histogram_size

    assert ramp_histogram_size(n_rows, area) == pytest.approx(size)


def test_ramp_frequency_figure_draws_a_page_in_the_fitted_size():
    import numpy as np
    import pandas as pd

    from flextool.scenario_comparison.ramp_plots import (
        DOWN_BANDS, UP_BANDS, build_ramp_histogram_figure, histogram_data)

    index = pd.MultiIndex.from_tuples([(p, f"t{t:02d}") for p in ("p2030", "p2040", "p2050") for t in range(24)],
                                      names=["period", "time"])
    envelope = pd.DataFrame({c: np.tile(np.arange(24.0), 3) for c in [*UP_BANDS, *DOWN_BANDS]}, index=index)
    envelope["ramp_net_load"] = np.tile(np.sin(np.arange(24.0)), 3)
    envelope["ramp_demand"] = np.tile(np.cos(np.arange(24.0)), 3)
    data = histogram_data({"s": table(envelope)}, {"s": table(pd.Series(1.0, index=index))}, {"s": table(pd.Series(10.0, index=index))})
    whole = build_ramp_histogram_figure(data, "h")
    assert tuple(whole.get_size_inches()) == pytest.approx((10.0, 10.4))
    page = build_ramp_histogram_figure(data, "h", area=(8.0, 4.5), periods=[1])
    assert tuple(page.get_size_inches()) == pytest.approx((8.0, 4.0))
    assert [ax.get_title() for ax in page.axes] == ["h — p2040"]

