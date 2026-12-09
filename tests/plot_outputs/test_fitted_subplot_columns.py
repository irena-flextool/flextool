"""On screen ``subplots_per_row`` and the drawing width are maximums: a figure drops subplot columns, then narrows its
drawing area (down to 3 in), until it fits the plot area (``plan.fit_to_width``).

Hand-derived widths.  Line / stack (plot_lines.py: LEFT_PAD 0.1, YLABEL_WIDTH 0.4, INTER_COL_GAP 0.2, RIGHT_PAD
0.2, LEGEND_GAP 0.15), value labels 0.5 in, drawing area d (6 in), a 1-in legend on the right and a y-label:
width(n, d) = 0.1 + 0.4 + (0.5 + d) n + 0.2 (n - 1) + 0.2 + 1.15, so 8.35 / 15.05 / 21.75 in for 1 / 2 / 3 columns
at d = 6, and 2.35 + d for one column.
Horizontal bars (plot_bars.py: LEFT_PAD 0.25, RIGHT_PAD 0.35, INTER_COL_GAP 0.4, YLABEL_WIDTH 0.4, LEGEND_GAP 0.15),
category labels 1 in, bar length b (4 in), a 1-in legend on the right and a y-label:
width(n, b) = (b + 1) n + 0.4 (n - 1) + 0.65 + 0.35 + 1.15, so 7.15 in for one subplot and 12.55 in for two columns.
"""
from __future__ import annotations

import types

import pytest

from flextool.plot_outputs.plan import fit_to_width
from flextool.plot_outputs.plot_bars import _horizontal_bar_figure_width
from flextool.plot_outputs.plot_lines import _line_figure_widths
from flextool.plot_outputs.subplot_helpers import BarLayoutParams, LineLayoutParams

LINE = {"value_label_width": 0.5, "legend_width": 1.0, "base_width": 6.0, "subplot_height": 3.0}
BAR = {"bar_label_width": 1.0, "total_label_width": 1.0, "legend_width": 1.0, "legend_height": 1.0,
       "base_bar_length": 4.0, "value_axis_width": 0.5}


def _plan(chart_type: str = "lines", spr: int = 3, n_subs: int = 4, orientation: str = "horizontal"):
    bar = chart_type == "bar"
    return types.SimpleNamespace(
        subplots_per_row=spr, chart_type=chart_type, layout_type="bar" if bar else "line",
        file_batches=[list(range(n_subs))], layout_params=BAR if bar else LINE,
        batch_ylabels=None, ylabel="MW", legend_position="right", bar_orientation=orientation,
    )


@pytest.mark.parametrize("n_cols, width", [(1, 8.35), (2, 15.05), (3, 21.75)])
def test_line_figure_width(n_cols, width):
    assert _line_figure_widths(LineLayoutParams(**LINE), n_cols, "right", True)[2] == pytest.approx(width)


@pytest.mark.parametrize("n_cols, width", [(1, 7.15), (2, 12.55)])
def test_horizontal_bar_figure_width(n_cols, width):
    assert _horizontal_bar_figure_width(BarLayoutParams(**BAR), n_cols, "right", True) == pytest.approx(width)


@pytest.mark.parametrize(
    ("max_width_in", "fit"),
    [
        (None, (3, None)),       # written to a file: as configured
        (30.0, (3, None)),
        (21.75, (3, None)),      # exactly fits
        (21.7, (2, None)),
        (15.05, (2, None)),
        (15.0, (1, None)),
        (8.35, (1, None)),
        (8.0, (1, 5.6)),         # 6 - 0.35 = 5.65 -> 5.6 (whole tenths, down)
        (5.35, (1, 3.0)),        # 2.35 + 3
        (4.0, (1, 3.0)),         # never below 3 in: the plot area scrolls
    ],
)
@pytest.mark.parametrize("chart_type", ["lines", "stack"])
def test_line_figure_drops_columns_then_narrows(chart_type, max_width_in, fit):
    assert fit_to_width(_plan(chart_type), 0, max_width_in) == fit


def test_fewer_subplots_than_columns():
    # Two subplots with subplots_per_row 3: at most two columns (as _calculate_grid_layout), still fitted.
    assert fit_to_width(_plan(n_subs=2), 0, 30.0) == (2, None)
    assert fit_to_width(_plan(n_subs=2), 0, 15.0) == (1, None)


@pytest.mark.parametrize(
    ("n_subs", "max_width_in", "fit"),
    [
        (2, 20.0, (2, None)),
        (2, 12.0, (2, 3.7)),     # 2 columns kept; excess 0.55 over 2 columns: 4 - 0.275 = 3.725 -> 3.7
        (2, 10.55, (2, 3.0)),    # excess 2 over 2 columns: 3.0
        (1, 6.65, (2, 3.5)),     # one subplot: 7.15 - 6.65 = 0.5 -> 3.5 (columns as configured)
    ],
)
def test_horizontal_bars_keep_their_columns_and_narrow(n_subs, max_width_in, fit):
    assert fit_to_width(_plan("bar", spr=2, n_subs=n_subs), 0, max_width_in) == fit


def test_vertical_bars_are_unchanged():
    # Their width comes from the number of bars.
    assert fit_to_width(_plan("bar", spr=2, orientation="vertical"), 0, 3.0) == (2, None)
