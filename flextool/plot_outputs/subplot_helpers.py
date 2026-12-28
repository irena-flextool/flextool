"""The grid of the subplots of a figure, the layout measurements of the figures, and the split of bar subplots into
files."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from matplotlib.figure import Figure
from matplotlib.legend import Legend

from flextool.plot_outputs.legend_helpers import text_width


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


#: The height in inches of the line under the title that names the scenarios left out (:func:`add_left_out_note`).
NOTE_HEIGHT = 0.2
_NOTE_FONT_SIZE = 8


def left_out_text(left_out: Sequence[Sequence], width: float) -> str:
    """What the plot says of the compared scenarios that are not in it, *left_out* as ``(why, scenarios)``, in at most *width*
    inches: as many of them by name as fit, and the number of the others."""
    def text(shown: int) -> str:
        parts = []
        for why, names in left_out:
            more = len(names) - shown
            who = ", ".join(names[:shown]) + (f" and {more} more" if more > 0 else "") if shown else f"{len(names)} scenarios"
            parts.append(f"without {who} ({why})")
        return "; ".join(parts)

    longest = max(len(names) for _, names in left_out)
    return next((text(n) for n in range(longest, 0, -1) if text_width(text(n), _NOTE_FONT_SIZE) <= width), text(0))


def _resize(fig: Figure, wider: float = 0.0, higher: float = 0.0) -> None:
    """Make *fig* larger by so many inches at the right and at the top; what it shows keeps its size and its distance from the
    left and the bottom (the title: from the top)."""
    width, height = fig.get_size_inches()
    new_width, new_height = width + wider, height + higher
    fig.set_size_inches(new_width, new_height)
    for ax in fig.axes:
        x0, y0, w, h = ax.get_position(original=True).bounds
        ax.set_position([x0 * width / new_width, y0 * height / new_height, w * width / new_width, h * height / new_height])
    if fig._suptitle is not None:
        fig._suptitle.set_y(1 - (1 - fig._suptitle.get_position()[1]) * height / new_height)


def clear_tick_labels(fig: Figure, legend: Legend, height: float) -> None:
    """Move *legend*, about *height* inches high, to the right when it covers the end of a value or time label: that of the
    last tick of a horizontal axis stands half beyond it, beside a legend that reaches below the subplot.  The figure
    becomes wider when it has no room."""
    ax, dpi = legend.axes, fig.dpi
    if height <= ax.get_window_extent().height / dpi:
        return
    box, gap = legend.get_window_extent(), 0.05 * dpi
    shift = 0.0
    for other in fig.axes:
        frame = other.get_window_extent()
        if other.get_visible() and frame.x1 <= box.x0 + 1 and box.y0 < frame.y0 < box.y1:
            lo, hi = other.get_xlim()           # there can be ticks beyond the ends of the axis, which are not drawn
            drawn = [label for at, label in zip(other.get_xticks(), other.get_xticklabels()) if lo <= at <= hi]
            ends = [label.get_window_extent() for label in drawn[-2:] if label.get_text()]
            shift = max([shift, *(end.x1 + gap - box.x0 for end in ends if end.y1 > box.y0)])
    if shift <= 0:
        return
    width = ax.get_window_extent().width
    x = legend.get_bbox_to_anchor().transformed(ax.transAxes.inverted()).x0
    legend.set_bbox_to_anchor((x + shift / width, 1), transform=ax.transAxes)
    beyond = box.x1 + shift + gap - fig.bbox.width
    if beyond > 0:
        _resize(fig, wider=beyond / dpi)


def add_left_out_note(fig: Figure, left_out: Sequence[Sequence]) -> None:
    """Make *fig* higher by :data:`NOTE_HEIGHT` for a line under its title that names the scenarios *left_out*."""
    _resize(fig, higher=NOTE_HEIGHT)
    width, height = fig.get_size_inches()
    fig.text(0.5, fig._suptitle.get_position()[1] - 0.2 / height, left_out_text(left_out, width - 0.2), ha="center", va="top",
             fontsize=_NOTE_FONT_SIZE)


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
