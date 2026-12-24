"""The grid of the subplots of a figure, the layout measurements of the figures, and the split of bar subplots into
files."""

from dataclasses import dataclass


@dataclass
class BarLayoutParams:
    """Pre-computed horizontal layout measurements for bar charts (inches).

    Attributes:
        bar_label_width:    Width for the longest bar tick label (the
                            expand-axis group is folded into this label).
        total_label_width:  Total horizontal width reserved for category labels.
        legend_width:       Width reserved for the legend column (0 if not needed).
        legend_height:      Height needed for the legend (0 if not needed).
        base_bar_length:    The drawing-area width (value axis extent).
        value_axis_width:   Width for value-axis tick labels (vertical bar plots).
    """

    bar_label_width: float
    total_label_width: float
    legend_width: float
    legend_height: float
    base_bar_length: float
    value_axis_width: float


@dataclass
class LineLayoutParams:
    """Pre-computed layout measurements for line/area charts (inches).

    Attributes:
        value_label_width: Width for the longest y-axis value tick label.
        legend_width:      Width reserved for the legend column (0 if not needed).
        base_width:        The drawing-area width.
        subplot_height:    The drawing-area height.
        legend_height:     Height of the tallest legend (0 if there is none).
        shared_legend:     The legend is one for the figure, not one beside a subplot.
    """
    value_label_width: float
    legend_width: float
    base_width: float
    subplot_height: float
    legend_height: float = 0.0
    shared_legend: bool = False


def _calculate_grid_layout(n_subs: int, subplots_per_row: int) -> tuple[int, int]:
    """Return (n_rows, n_cols) for a grid of n_subs subplots.

    Args:
        n_subs: Total number of subplots.
        subplots_per_row: Maximum columns per row.

    Returns:
        (n_rows, n_cols) as integers.
    """
    n_cols = min(subplots_per_row, n_subs)
    n_rows = (n_subs + n_cols - 1) // n_cols  # Ceiling division
    return n_rows, n_cols


def batch_bar_subplots(
    visual_items: list[int], subplots_per_row: int, max_per_file: int, col_limit: int,
) -> list[list[int]]:
    """Positions of the bar subplots (with *visual_items* bars each) in each file: whole grid rows of
    *subplots_per_row*, a new file when a row would exceed *max_per_file* subplots or put more than *col_limit*
    bars (falsy: no limit) in a grid column of the file."""
    spr = max(subplots_per_row, 1)
    batches: list[list[int]] = []
    current: list[int] = []
    col_counts = [0] * spr
    for start in range(0, len(visual_items), spr):
        row = list(range(start, min(start + spr, len(visual_items))))
        exceeds = len(current) + len(row) > max_per_file or (
            col_limit and current and any(col_counts[j] + visual_items[i] > col_limit for j, i in enumerate(row)))
        if exceeds and current:
            batches.append(current)
            current = []
            col_counts = [0] * spr
        current.extend(row)
        for j, i in enumerate(row):
            col_counts[j] += visual_items[i]
    if current:
        batches.append(current)
    return batches
