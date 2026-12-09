"""``subplots_per_row`` is a maximum on screen: a line or stack figure drops columns until it fits the plot area.

Hand-derived widths (plot_lines.py constants: LEFT_PAD 0.1, YLABEL_WIDTH 0.4, INTER_COL_GAP 0.2, RIGHT_PAD 0.2,
LEGEND_GAP 0.15) for value labels 0.5 in, drawing area 6 in, a 1-in legend on the right and a y-label:
width(n) = 0.1 + 0.4 + 6.5 n + 0.2 (n - 1) + 0.2 + 1.15 = 1.65 + 6.7 n, so 8.35 / 15.05 / 21.75 in for 1 / 2 / 3.
"""
from __future__ import annotations

import types

import pytest

from flextool.plot_outputs.plan import fitted_subplots_per_row
from flextool.plot_outputs.plot_lines import _line_figure_widths
from flextool.plot_outputs.subplot_helpers import LineLayoutParams

LAYOUT = {"value_label_width": 0.5, "legend_width": 1.0, "base_width": 6.0, "subplot_height": 3.0}


def _plan(chart_type: str = "lines", spr: int = 3, n_subs: int = 4, layout_type: str = "line"):
    return types.SimpleNamespace(
        subplots_per_row=spr, chart_type=chart_type, layout_type=layout_type,
        file_batches=[list(range(n_subs))], layout_params=LAYOUT,
        batch_ylabels=None, ylabel="MW", legend_position="right",
    )


@pytest.mark.parametrize("n_cols, width", [(1, 8.35), (2, 15.05), (3, 21.75)])
def test_line_figure_width(n_cols, width):
    assert _line_figure_widths(LineLayoutParams(**LAYOUT), n_cols, "right", True)[2] == pytest.approx(width)


@pytest.mark.parametrize(
    ("max_width_in", "cols"),
    [
        (None, 3),       # written to a file: as configured
        (30.0, 3),
        (21.75, 3),      # exactly fits
        (21.7, 2),
        (15.05, 2),
        (15.0, 1),
        (5.0, 1),        # never below one column (the figure then scrolls)
    ],
)
@pytest.mark.parametrize("chart_type", ["lines", "stack"])
def test_columns_drop_until_the_figure_fits(chart_type, max_width_in, cols):
    assert fitted_subplots_per_row(_plan(chart_type), 0, max_width_in) == cols


def test_fewer_subplots_than_columns():
    # Two subplots with subplots_per_row 3: at most two columns (as _calculate_grid_layout), still fitted.
    assert fitted_subplots_per_row(_plan(n_subs=2), 0, 30.0) == 2
    assert fitted_subplots_per_row(_plan(n_subs=2), 0, 15.0) == 1


def test_bar_plans_keep_the_configured_columns():
    # Bar files are batched for the configured column count at plan time.
    assert fitted_subplots_per_row(_plan("bar", layout_type="bar"), 0, 5.0) == 3
