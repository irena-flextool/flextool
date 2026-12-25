"""Line and stacked-area figures of the time charts: the layout and the drawing.

A figure is drawn from its subplots as plain data (:class:`SubplotData`): the items (lines or stack parts) of each and a
matrix of their values, one row per step.  The plans (``plan/_time_plan.py``) say what the subplots are."""
from collections.abc import Collection, Sequence
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from flextool.plot_outputs.axis_helpers import (
    _apply_subplot_label,
    _estimate_value_nbins,
    _subplot_axis_bounds,
    set_smart_xticks,
)
from flextool.plot_outputs.color_template import composite_display_label, is_composite_category
from flextool.plot_outputs.format_helpers import _get_value_formatter
from flextool.plot_outputs.legend_helpers import (
    _format_legend_labels,
    LEGEND_BOTTOM_GAP,
    estimate_legend_width,
    legend_room,
    legends_shown,
    stack_legend_order,
)
from flextool.plot_outputs.long_table import distinct
from flextool.plot_outputs.subplot_helpers import LineLayoutParams, _calculate_grid_layout, clear_tick_labels


# ── Layout constants (inches) ──
CHAR_WIDTH = 0.081           # Approximate width per character at font-size 9 (labels)
TICK_CHAR_WIDTH = 0.075      # Approximate width per digit character at tick font size
LEFT_PAD = 0.1              # Left edge padding
RIGHT_PAD = 0.2              # Right edge padding
SUBPLOT_VPAD = 0.25          # Space above axes for subplot title
INTER_COL_GAP = 0.2          # Horizontal gap between subplot columns
INTER_ROW_GAP = 0.5           # Vertical gap between rows (room for time + period tick labels)
YLABEL_WIDTH = 0.4           # Space reserved for y-axis label text
XLABEL_HEIGHT = 0.25         # Space reserved for x-axis label text
LEGEND_GAP = 0.15            # Gap between drawing area and legend box
TITLE_PAD = 0.3              # Top margin for figure title
BOTTOM_PAD = 0.6             # Bottom margin (room for time + period tick labels)
LEGEND_FONT_SIZE = 8.33      # Of the legend labels ('small'), in points
LEGEND_ENTRY_HEIGHT = 0.19   # Height of a legend entry at that size
LEGEND_PADDING = 0.04        # Height of a legend beyond its entries
MIN_VALUE_LABEL_WIDTH = 0.35 # Minimum space for y-axis value tick labels


class SubplotData(NamedTuple):
    """One subplot of a time chart: its title, its items (a label tuple each: a line or a stack part; the empty tuple for
    the one line of a plot without a line level) and their values, ``values[step, item]`` (NaN = empty)."""

    title: str | None
    items: list[tuple[str, ...]]
    values: np.ndarray

    def legend_entries(self) -> frozenset:
        """What the legend of the subplot says (:func:`~flextool.plot_outputs.legend_helpers.legends_shown`)."""
        return frozenset(filter(None, self.items))


def item_label(item: Sequence[str]) -> str:
    """The name of an item in the legend and in the colour map: its label, or the text of the label tuple."""
    return item[0] if len(item) == 1 else str(tuple(item)) if item else ''


# ---------------------------------------------------------------------------
#  Layout computation
# ---------------------------------------------------------------------------

def _estimate_value_label_width(subplots: list[SubplotData], axis_tick_format, axis_bounds=None) -> float:
    """Estimate width needed for y-axis value tick labels across all subplots, whose configured value axes are
    *axis_bounds*."""
    finite = [part for sub in subplots if (part := sub.values[np.isfinite(sub.values)]).size]
    finite += [np.asarray(bounds, dtype=float) for bounds in axis_bounds or () if bounds and None not in bounds]
    if not finite:
        return MIN_VALUE_LABEL_WIDTH
    lowest, highest = min(part.min() for part in finite), max(part.max() for part in finite)

    # Sample values at extremes and midpoint
    sample_values = [lowest, highest, 0]
    mid = (lowest + highest) / 2
    if mid != lowest and mid != highest:
        sample_values.append(mid)

    # Check a representative set of formatters (first and last subplot)
    max_chars = 0
    for idx in {0, len(subplots) - 1}:
        fmt = _get_value_formatter(axis_tick_format, idx)
        for v in sample_values:
            try:
                chars = len(fmt(v, 0))
            except (ValueError, TypeError):
                chars = len(str(v))
            max_chars = max(max_chars, chars)

    width = max_chars * TICK_CHAR_WIDTH + 0.1  # padding for tick marks
    return max(MIN_VALUE_LABEL_WIDTH, width)


def _compute_line_layout(
    subplots: list[SubplotData],
    legend_position: str,
    base_width: float,
    subplot_height: float,
    axis_tick_format,
    axis_bounds=None,
) -> LineLayoutParams:
    """Layout parameters shared by every file of a plot: they come from ALL its *subplots*, so that every file uses
    identical margins."""
    legend_width = legend_height = 0.0
    if any(item for sub in subplots for item in sub.items):
        # 'shared': the union of the labels of all subplots; otherwise the widest legend of a subplot
        legends = ([distinct(item for sub in subplots for item in sub.items)] if legend_position == 'shared'
                   else [sub.items for sub in subplots])
        legend_width = max(estimate_legend_width(_format_legend_labels(items), base_width=0.6, font_size=LEGEND_FONT_SIZE)
                           for items in legends)
        legend_height = max(map(len, legends)) * LEGEND_ENTRY_HEIGHT + LEGEND_PADDING
    return LineLayoutParams(
        value_label_width=_estimate_value_label_width(subplots, axis_tick_format, axis_bounds),
        legend_width=legend_width,
        base_width=base_width,
        subplot_height=subplot_height,
        legend_height=legend_height,
        shared_legend=legend_position == 'shared',
    )


def _line_figure_widths(
    layout: LineLayoutParams, n_cols: int, legend_position, has_ylabel: bool,
) -> tuple[float, float, float]:
    """``(cell_width, left_edge, total_width)`` in inches of a line or stack figure with *n_cols* subplot columns:
    each cell is the value labels plus the drawing area (plus the legend when every subplot has one), the figure
    adds the y-label, the gaps between columns, the right pad and a single legend column."""
    cell_width = layout.value_label_width + layout.base_width
    if layout.legend_width > 0 and legend_position == 'all' and n_cols > 1:
        cell_width += layout.legend_width + LEGEND_GAP

    left_edge = LEFT_PAD + (YLABEL_WIDTH if has_ylabel else 0)
    total_width = left_edge + cell_width * n_cols + INTER_COL_GAP * max(0, n_cols - 1) + RIGHT_PAD
    # For 'right' legend (or single column), add legend space once
    if layout.legend_width > 0 and not (legend_position == 'all' and n_cols > 1):
        total_width += layout.legend_width + LEGEND_GAP
    return cell_width, left_edge, total_width


def _line_row_pitch(layout: LineLayoutParams, has_titles: bool) -> float:
    """The height in inches from the top of a subplot row to that of the next: the title and drawing area with the gap (time
    and period tick labels), or a legend that is taller."""
    title = SUBPLOT_VPAD if has_titles else 0
    pitch = layout.subplot_height + title + INTER_ROW_GAP
    return pitch if layout.shared_legend else max(pitch, title + layout.legend_height + LEGEND_BOTTOM_GAP)


def _line_figure_height(layout: LineLayoutParams, n_rows: int, has_titles: bool, has_xlabel: bool) -> float:
    """Height in inches of a line or stack figure with *n_rows* subplot rows: the figure title, each row's subplot
    title (when the subplots have titles) and drawing area, the gaps between rows (time and period tick labels) and
    the bottom pad (tick labels, the x-label); more when a legend would reach over the edge."""
    title = SUBPLOT_VPAD if has_titles else 0
    above = _line_row_pitch(layout, has_titles) * (n_rows - 1)      # the last row
    last = layout.subplot_height + title + BOTTOM_PAD + (XLABEL_HEIGHT if has_xlabel else 0)
    legend = title + layout.legend_height + LEGEND_BOTTOM_GAP
    return TITLE_PAD + (max(above + last, legend) if layout.shared_legend else above + max(last, legend))


# ---------------------------------------------------------------------------
#  What line and stack figures share
# ---------------------------------------------------------------------------

def _figure_axes(subplots: list[SubplotData], layout: LineLayoutParams, subplots_per_row: int, legend_position: str,
                 xlabel, ylabel) -> tuple[Figure, list, int, int]:
    """``(figure, one axes per subplot, rows, columns)`` with the axes placed on the grid of the layout."""
    n_subs = len(subplots)
    n_rows, n_cols = _calculate_grid_layout(n_subs, subplots_per_row)

    # Only reserve space for subplot titles when at least one exists
    has_titles = any(sub.title is not None for sub in subplots)
    cell_width, left_edge, total_width = _line_figure_widths(layout, n_cols, legend_position, bool(ylabel))
    cell_height = layout.subplot_height + (SUBPLOT_VPAD if has_titles else 0)
    total_height = _line_figure_height(layout, n_rows, has_titles, bool(xlabel))

    fig = Figure(figsize=(total_width, total_height))
    axes = []
    y_cursor = total_height - TITLE_PAD
    for idx in range(n_subs):
        col = idx % n_cols
        if idx and col == 0:
            y_cursor -= _line_row_pitch(layout, has_titles)
        x_left = (left_edge + col * (cell_width + INTER_COL_GAP) + layout.value_label_width) / total_width
        axes.append(fig.add_axes([x_left, (y_cursor - cell_height) / total_height, layout.base_width / total_width,
                                  layout.subplot_height / total_height]))
    return fig, axes, n_rows, n_cols


def _in_legend_order(sub: SubplotData, shared_color_map: dict[str, tuple] | None) -> list[int]:
    """The positions of the items of *sub* in drawing (and legend) order: the order of the shared colour map (the plot
    settings' file order, then the others); an item missing from the map keeps its place after the mapped ones."""
    place = {label: i for i, label in enumerate(shared_color_map or {})}
    return sorted(range(len(sub.items)), key=lambda i: place.get(item_label(sub.items[i]), len(place)))


def _legends(subplots: list[SubplotData], subplots_per_row: int, legend_position: str, room: str | None,
             ) -> tuple[list[bool], str]:
    """Which of the *subplots* of a figure have a legend beside them, and the legend position its layout makes room for
    (*room*, that of all files of the plot, when known).  An item has the same colour in two subplots with the same
    items."""
    entries = [sub.legend_entries() for sub in subplots]
    n_cols = _calculate_grid_layout(len(subplots), subplots_per_row)[1]
    return legends_shown(entries, legend_position, n_cols), room or legend_room([entries], legend_position, n_cols)


def _draw_legend(ax, handles: list, labels: list[str], layout: LineLayoutParams) -> None:
    ax.legend(handles, labels, bbox_to_anchor=(1 + LEGEND_GAP / layout.base_width, 1), loc='upper left',
              fontsize='small', borderaxespad=0)


def _finish_axes(ax, idx: int, n_rows: int, n_cols: int, layout: LineLayoutParams, xlabel, ylabel, axis_bounds,
                 axis_tick_format, always_include_zero_in_axis: bool, time_index: Sequence[str],
                 period_labels: list[str] | None) -> None:
    """The grid, the value axis (scale, ticks, labels) and the time axis of subplot *idx*."""
    ax.grid(True, alpha=0.3)
    if always_include_zero_in_axis:
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0), max(hi, 0))
    scale = _subplot_axis_bounds(axis_bounds, idx)
    if scale and scale[0] != scale[1]:
        ax.set_ylim(scale[0], scale[1])
    formatter = _get_value_formatter(axis_tick_format, idx)
    lo, hi = ax.get_ylim()
    nbins = _estimate_value_nbins(lo, hi, layout.subplot_height, formatter, is_horizontal_axis=False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins, prune='upper'))
    ax.yaxis.set_major_formatter(formatter)
    _apply_subplot_label(ax, xlabel, ylabel, idx, idx // n_cols, idx % n_cols, n_rows)
    set_smart_xticks(ax, time_index, layout.base_width, period_labels=period_labels)
    set_time_xlim(ax, len(time_index))


def _figure_title(fig: Figure, title: str) -> None:
    """The title of *fig*, whose subplots and legends are complete."""
    for ax in fig.axes:
        if (legend := ax.get_legend()) is not None:
            clear_tick_labels(fig, legend, len(legend.get_texts()) * LEGEND_ENTRY_HEIGHT + LEGEND_PADDING)
    fig.suptitle(title, y=1 - 0.14 / fig.get_size_inches()[1], va='top')


# ---------------------------------------------------------------------------
#  Lines
# ---------------------------------------------------------------------------

def _build_lines_figure(
    subplots: list[SubplotData], plot_name: str, time_index: Sequence[str],
    subplots_per_row: int, legend_position: str,
    xlabel, ylabel,
    axis_bounds, axis_tick_format, always_include_zero_in_axis: bool,
    layout: LineLayoutParams,
    shared_color_map: dict[str, tuple] | None = None,
    period_labels: list[str] | None = None,
    room: str | None = None,
) -> Figure:
    """Build a line-plot Figure and return it (without saving or closing).

    The time axis spans the rows of *time_index* (the step of each row of the values), whatever window was asked for.
    *room*: the legend position to make room for (:func:`~flextool.plot_outputs.legend_helpers.legend_room`), default: that of
    these subplots.
    """
    has_legend, room = _legends(subplots, subplots_per_row, legend_position, room)
    fig, axes, n_rows, n_cols = _figure_axes(subplots, layout, subplots_per_row, room, xlabel, ylabel)

    # Integer x positions, so the empty rows at a timeline break take real horizontal space; set_smart_xticks labels them.
    x_positions = np.arange(len(time_index))
    for idx, (ax, sub) in enumerate(zip(axes, subplots, strict=True)):
        for i in _in_legend_order(sub, shared_color_map):
            label = item_label(sub.items[i])
            plot_line(ax, x_positions, sub.values[:, i], label=label, color=(shared_color_map or {}).get(label))
        if sub.title is not None:
            ax.set_title(sub.title, pad=2)
        if any(sub.items) and has_legend[idx]:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                _draw_legend(ax, handles, labels, layout)
        _finish_axes(ax, idx, n_rows, n_cols, layout, xlabel, ylabel, axis_bounds, axis_tick_format,
                     always_include_zero_in_axis, time_index, period_labels)

    # One legend per file, at the top-right subplot
    if legend_position == 'shared' and shared_color_map:
        from matplotlib.lines import Line2D
        _draw_legend(axes[min(n_cols, len(axes)) - 1], [Line2D([0], [0], color=c) for c in shared_color_map.values()],
                     list(shared_color_map), layout)
    _figure_title(fig, plot_name)
    return fig


#: Size of the marker drawn on an isolated point of a line (points), comparable to the line width.
ISOLATED_POINT_MARKERSIZE = 4


def isolated_points(y) -> np.ndarray:
    """Positions of the values in *y* whose neighbours on both sides are empty (NaN) or absent.

    A line draws no segment at such a point, so it would not be seen without a marker: a time block of one step,
    or of one chunk in a chunk-averaged (weekly) plot, between timeline gaps.
    """
    y = np.asarray(y, dtype=float)
    have = ~np.isnan(y)
    prev = np.concatenate(([False], have[:-1]))
    nxt = np.concatenate((have[1:], [False]))
    return np.flatnonzero(have & ~prev & ~nxt)


def plot_line(ax, x, y, **kwargs):
    """``ax.plot(x, y, **kwargs)`` with a marker, in the line's colour, on each isolated point
    (:func:`isolated_points`) so that it shows; the other points stay unmarked."""
    alone = isolated_points(y)
    if len(alone):
        kwargs.setdefault('marker', 'o')
        kwargs.setdefault('markersize', ISOLATED_POINT_MARKERSIZE)
        kwargs['markevery'] = alone.tolist()
    return ax.plot(x, y, **kwargs)


# ---------------------------------------------------------------------------
#  Stacked area
# ---------------------------------------------------------------------------

def set_time_xlim(ax, n_rows: int) -> None:
    """Fit a time axis to its *n_rows* rows at x = 0 .. n_rows - 1, with half a step of room on either side (a
    bar of width 1 then fills its step exactly)."""
    if n_rows > 0:
        ax.set_xlim(-0.5, n_rows - 0.5)


def draw_stacked_area(ax, labels: Sequence[str], values: np.ndarray, colors, bars: bool = False) -> None:
    """Draw the columns of *values* (one per label) as stacked areas at x = 0, 1, ...: positive columns upward from zero,
    negative ones downward, in column order.

    With *bars*, each row is a stacked bar one step wide and without edge lines instead, so the bars of
    consecutive rows touch and a gap row leaves a gap: the chunk-averaged (weekly) plots, whose blocks of one
    chunk would be areas of no width.

    A row whose cells are all empty (an empty result row or a timeline-gap row) is a gap: nothing is drawn there.
    An empty cell in a row that has other values adds nothing to the stack there.  Each column must be all >= 0 or all
    <= 0 (the caller splits mixed columns); a column with both signs raises ``ValueError``.  Used by the stack plots and
    by the scenario comparison's dispatch plots.
    """
    n = len(values)
    x = np.arange(n)
    drawn = ~np.isnan(values).all(axis=1)
    pos = np.zeros(n)
    neg = np.zeros(n)
    for label, y, color in zip(labels, np.where(np.isnan(values), 0.0, values).T, colors):
        if (y > 0).any() and (y < 0).any():
            raise ValueError(f"stacked area column {label!r} has both positive and negative values; split it into "
                             "a positive and a negative column")
        if (y >= 0).all():
            base, pos = pos, pos + y
            top = pos
        else:
            base, neg = neg, neg + y
            top = neg
        if bars:
            ax.bar(x[drawn], (top - base)[drawn], width=1.0, bottom=base[drawn], color=color, linewidth=0,
                   label=str(label))
        else:
            ax.fill_between(x, base, top, where=drawn, color=color, alpha=1.0, linewidth=0, label=str(label))
    if n:
        # Keep the whole time axis (and zero) in view also when the first or last rows are gaps.
        ax.update_datalim(np.column_stack([x, np.zeros(n)]))
        ax.autoscale_view()


class _StackPart(NamedTuple):
    """An area of a stack: the item's label, the area's own name (an item with both signs has two areas), values, side."""

    label: str
    name: str
    values: np.ndarray
    negative: bool


def _stack_parts(sub: SubplotData, order: list[int]) -> list[_StackPart]:
    """The areas of the items of *sub* in *order*: an item with both positive and negative values is split into two."""
    parts = []
    for i in order:
        label, y = item_label(sub.items[i]), sub.values[:, i]
        if (y > 0).any() and (y < 0).any():
            parts.append(_StackPart(label, f'{label}_pos', np.clip(y, 0, None), False))
            parts.append(_StackPart(label, f'{label}_neg', np.clip(y, None, 0), True))
        else:
            parts.append(_StackPart(label, label, y, not (y > 0).any()))
    return parts


def _build_stack_figure(
    subplots: list[SubplotData], plot_name: str, time_index: Sequence[str],
    subplots_per_row: int, legend_position: str,
    xlabel, ylabel,
    axis_bounds, axis_tick_format, always_include_zero_in_axis: bool,
    layout: LineLayoutParams,
    shared_color_map: dict[str, tuple] | None = None,
    period_labels: list[str] | None = None,
    bars: bool = False,
    category: str | None = None,
    positive_items: Collection[str] = (),
    room: str | None = None,
) -> Figure:
    """Build a stacked-area Figure and return it (without saving or closing).

    With *bars*, each row is a stacked bar instead (see :func:`draw_stacked_area`).  The time axis spans the
    rows of *time_index*.  The legend of a composite color *category* (``nodegroup_flows``) shows readable
    names (:func:`~flextool.plot_outputs.color_template.composite_display_label`).  *positive_items*: the labels of the
    items that a shared legend lists on the positive side (those with a positive value somewhere in the plot).  *room* as in
    :func:`_build_lines_figure`.
    """
    def text(label: str, negative: bool) -> str:
        return composite_display_label(label, negative=negative) if is_composite_category(category) else label

    has_legend, room = _legends(subplots, subplots_per_row, legend_position, room)
    fig, axes, n_rows, n_cols = _figure_axes(subplots, layout, subplots_per_row, room, xlabel, ylabel)

    for idx, (ax, sub) in enumerate(zip(axes, subplots, strict=True)):
        parts = _stack_parts(sub, _in_legend_order(sub, shared_color_map))
        if shared_color_map:
            # The first area drawn is the one nearest zero, on either side.  Drawing the legend order backwards puts the
            # first listed item at the top of the positive stack and at the bottom of the negative one.
            parts.reverse()
            colors = [shared_color_map.get(part.label, (0.5, 0.5, 0.5)) for part in parts]
        else:
            # Both areas of an item with positive and negative values have the colour that the legend shows.
            palette = plt.colormaps['tab10' if len(sub.items) <= 10 else 'tab20'].colors
            place = {label: i for i, label in enumerate(distinct(part.label for part in parts))}
            colors = [palette[place[part.label] % len(palette)] for part in parts]
        if parts:
            draw_stacked_area(ax, [part.name for part in parts], np.column_stack([part.values for part in parts]),
                              colors, bars=bars)
        if sub.title is not None:
            ax.set_title(sub.title, pad=2)
        if has_legend[idx]:
            by_name = {part.name: part for part in parts}
            handles = {}
            for handle, name in zip(*ax.get_legend_handles_labels(), strict=True):
                handles[by_name[name].label, by_name[name].negative] = handle
            entries = stack_legend_order(handles)
            if entries:
                _draw_legend(ax, [handles[entry] for entry in entries], [text(*entry) for entry in entries], layout)
        _finish_axes(ax, idx, n_rows, n_cols, layout, xlabel, ylabel, axis_bounds, axis_tick_format,
                     always_include_zero_in_axis, time_index, period_labels)

    # One legend per file, at the top-right subplot, in the order of a stack of all items.
    if legend_position == 'shared' and shared_color_map:
        from matplotlib.patches import Patch
        entries = stack_legend_order((label, label not in positive_items) for label in reversed(shared_color_map))
        _draw_legend(axes[min(n_cols, len(axes)) - 1], [Patch(facecolor=shared_color_map[label]) for label, _ in entries],
                     [text(*entry) for entry in entries], layout)
    _figure_title(fig, plot_name)
    return fig
