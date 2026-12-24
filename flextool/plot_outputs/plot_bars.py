"""Bar figures: the layout and the drawing.

A figure is drawn from its subplots as plain data (:class:`BarSubplot`): the bar labels, the outer labels, the items (stack
parts, or bars side by side) and their values.  The plans (``plan/_bar_plan.py``) say what the subplots are."""
from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator

from flextool.plot_outputs.axis_helpers import (
    _apply_subplot_label, _estimate_value_nbins, _subplot_axis_bounds, _ylabel_axes_x,
)
from flextool.plot_outputs.color_template import composite_display_label, is_composite_category
from flextool.plot_outputs.format_helpers import _get_value_formatter, value_label_text
from flextool.plot_outputs.legend_helpers import (
    LEGEND_BOTTOM_GAP, _format_legend_labels, estimate_legend_height, estimate_legend_width, legend_room, legends_shown,
    stacked_bar_legend_order,
)
from flextool.plot_outputs.long_table import distinct
from flextool.plot_outputs.plot_bars_detail import (
    BAR_GAP, BAR_HEIGHT, DEFAULT_SIMPLE_BAR_COLOR, GROUP_GAP, REFERENCE_BAR_THICKNESS, SOLO_BAR_THICKNESS,
    _plot_grouped_bars, _plot_simple_bars, _plot_stacked_bars, label_length, labels_wider_than, mark_zeroes,
)
from flextool.plot_outputs.subplot_helpers import BarLayoutParams, _calculate_grid_layout, clear_tick_labels

# ── Layout constants (inches) ──
CHAR_WIDTH = 0.081          # Approximate width per character at font-size 9
LEFT_PAD = 0.25             # Left edge padding
RIGHT_PAD = 0.35            # Right margin for value-axis tick labels
# The bar geometry (BAR_HEIGHT, the bar thickness and the gaps) is defined in plot_bars_detail.
# When value labels are drawn on GROUPED bars (several bars — and several
# labels — share one slot), the thin reference bar thickness leaves the
# numeric labels too close together (center-to-center pitch ~0.44x the label
# font line height, so labels overlap). Thicken the grouped bars — and grow
# their slot to match — by this factor so each bar's label gains a font line
# of pitch. Single-bar-per-label plots do NOT need this: there is one label
# per slot, so the slot height alone separates the labels (see
# VALUE_LABEL_SLOT_FLOOR); fattening the lone bar would just bloat it.
VALUE_LABEL_BAR_THICKNESS_MULT = 2.5
# Minimum slot height when value labels are drawn, so a single bar's label
# (placed at the bar tip) just clears its neighbours' labels. Sits a hair above
# one value-label font line (~0.167" at 10pt) — only ~0.01" more than the
# unlabelled horizontal floor (0.70*BAR_HEIGHT=0.168"), so labelled bars space
# almost like unlabelled ones. The bar itself stays thin; only the slot grows.
VALUE_LABEL_SLOT_FLOOR = 0.18
# Per-category slot floor as a fraction of BAR_HEIGHT, by orientation. The
# 0.24" baseline reserves room for a *horizontal* tick label beside each bar,
# so for horizontal bars most of it is needed. Vertical bars rotate their tick
# labels 90° and need far less lateral room, so their floor drops close to the
# bar thickness itself — max(floor, needed) then falls back to the bar
# thickness and pulls the bars tightly together (gap shrinks ~70%). Horizontal
# bars trim ~30% of the baseline, the most their labels can spare.
VERTICAL_SLOT_FLOOR_MULT = 0.625    # vertical bars: slot ≈ bar thickness + thin gap
HORIZONTAL_SLOT_FLOOR_MULT = 0.70   # horizontal bars: ~30% tighter than baseline
SUBPLOT_VPAD = 0.3          # Space above axes for subplot title
INTER_COL_GAP = 0.4         # Horizontal gap between subplot columns
INTER_ROW_GAP = 0.6         # Vertical gap between subplot rows
YLABEL_WIDTH = 0.4          # Space reserved for y-axis label text
XLABEL_HEIGHT = 0.2         # Space reserved for x-axis label text
LEGEND_GAP = 0.15           # Gap between drawing area and legend box
TITLE_PAD = 0.3             # Top margin for subplot title above axes
BOTTOM_PAD = 0.35           # Bottom margin for x-axis ticks/labels below axes

# Category (bar) tick labels are middle-ellipsised to at most this many
# characters PER index/group component. A single pathological name (e.g.
# "EGNGSC_Shoubra_El-Kheima_Steam_Turbines") would otherwise set the left
# margin for every subplot in the grid, squeezing all the bars. Middle
# truncation keeps both the head and the tail so the name stays
# recognisable; the GUI shows the full text on hover.
BAR_LABEL_MAX_CHARS = 24
_ELLIPSIS = "…"


class BarSubplot(NamedTuple):
    """One subplot of a bar chart: ``values[bar, group, item]`` (NaN = empty).

    A bar label is one of *bars* (a label tuple) under one of *groups*, the outer labels (``[()]`` without an outer level).
    The *items* are what is drawn at a label: stack parts or bars side by side (``[()]``: one bar).  *color_label*: the
    label that colours the whole subplot, when the colour level is no part of the bar labels."""

    title: str | None
    bars: list[tuple[str, ...]]
    groups: list[tuple[str, ...]]
    items: list[tuple[str, ...]]
    values: np.ndarray
    color_label: str | None = None

    @classmethod
    def of(cls, title: str | None, bars: list[tuple[str, ...]], series: Sequence[tuple[tuple[str, ...], tuple[str, ...]]],
           item_order: Sequence[tuple[str, ...]], values: np.ndarray, color_label: str | None = None) -> BarSubplot:
        """The subplot of the columns of *values* (one row per bar), each a ``(group, item)`` of *series*, whose groups come
        in the order they are drawn in.  *item_order*: the items of the plot in that order."""
        own = {item for _, item in series}
        groups, items = distinct(group for group, _ in series), [item for item in item_order if item in own]
        cells = np.full((len(bars), len(groups), len(items)), np.nan)
        cells[:, [groups.index(group) for group, _ in series], [items.index(item) for _, item in series]] = values
        return cls(title, bars, groups, items, cells, color_label)

    def without_zeroes(self) -> BarSubplot:
        """This subplot without the bars, groups and items that are zero or empty throughout."""
        filled = np.abs(self.values) > 0
        bars, groups, items = (np.flatnonzero(filled.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1)))
        return self._replace(bars=[self.bars[i] for i in bars], groups=[self.groups[i] for i in groups],
                             items=[self.items[i] for i in items], values=self.values[np.ix_(bars, groups, items)])

    def legend_entries(self, stacked: bool, skip_zeroes: bool, own_colors: bool) -> tuple:
        """What the legend of the subplot says (:func:`~flextool.plot_outputs.legend_helpers.legends_shown`): the items it
        lists, those with a value when they are *stacked*; with *own_colors* (by the place among the items of the subplot)
        also these items.  Empty without a legend."""
        filled = {item for i, item in enumerate(self.items) if (np.abs(self.values[:, :, i]) > 0).any()}
        items = tuple(item for item in self.items if item in filled or not skip_zeroes)
        listed = tuple(item for item in items if item in filled) if stacked else items
        return (listed, items if own_colors else ()) if any(listed) else ()

    def slots(self, skip_zeroes: bool, reverse: bool = False) -> list[tuple[int, int]]:
        """The ``(group, bar)`` positions of the bar labels that are drawn, group after group; with *skip_zeroes* only those
        with a value other than zero.  *reverse*: from the last to the first."""
        step = -1 if reverse else 1
        filled = (np.abs(self.values) > 0).any(axis=2)
        return [(g, b) for g in range(len(self.groups))[::step] for b in range(len(self.bars))[::step]
                if not skip_zeroes or filled[b, g]]


def _truncate_middle(text: str, cap: int = BAR_LABEL_MAX_CHARS) -> str:
    """Shorten *text* to *cap* chars keeping head and tail, ellipsis in between."""
    if len(text) <= cap:
        return text
    if cap <= 1:
        return text[:cap]
    keep = cap - 1  # one char spent on the ellipsis
    head = (keep + 1) // 2
    tail = keep - head
    return text[:head] + _ELLIPSIS + (text[-tail:] if tail else "")


def _format_bar_label(bar: Sequence[str], group: Sequence[str] = (), *, truncate: bool = True) -> str:
    """The label of a bar, outer labels first: ``group | ... | bar`` (e.g. ``node | unit``).  A part without a text, which a
    total over all labels of the table's levels has, names nothing: the total of a node is ``node``.

    With *truncate* each part is middle-ellipsised to ``BAR_LABEL_MAX_CHARS``; the full label is for the GUI's tooltip."""
    return " | ".join(_truncate_middle(part) if truncate else part for part in (*group, *bar) if part)


def _bar_label_width_inches(subplots: list[BarSubplot]) -> float:
    """The width in inches of the bar labels of *subplots*: the longest group with the longest bar of a subplot, as drawn.
    Given the subplots of all files, every file has the same margin and the plot area stays put when paging."""
    longest = 0
    for sub in subplots:
        bar = max((_format_bar_label(bar) for bar in sub.bars), key=len, default='')
        group = max((_format_bar_label((), group) for group in sub.groups), key=len, default='')
        longest = max(longest, len(' | '.join(filter(None, (group, bar)))))
    return longest * CHAR_WIDTH


def _compute_bar_layout(
    subplots: list[BarSubplot], item_levels: Sequence[str], stacked: bool, legend_position: str, base_bar_length: float,
    axis_bounds=None,
) -> BarLayoutParams:
    """Layout parameters shared by every file of a plot: they come from ALL its *subplots*, so that every file uses
    identical margins.  *item_levels*: the levels of the items (none: one bar per label), *stacked* or side by side."""
    bar_label_width = _bar_label_width_inches(subplots)
    legend_width = legend_height = 0.0
    if item_levels:
        if legend_position == 'shared':
            legends = [distinct(item for sub in subplots for item in sub.items)]
        elif stacked and len(item_levels) == 1:
            # The legend of a stack lists the items that are drawn (all of them when none is).
            legends = [[item for i, item in enumerate(sub.items) if (np.abs(sub.values[:, :, i]) > 0).any()] or sub.items
                       for sub in subplots]
        else:
            legends = [sub.items for sub in subplots]
        title = ' | '.join(item_levels)
        legend_width = max(estimate_legend_width(_format_legend_labels(items), title) for items in legends)
        legend_height = estimate_legend_height(max(map(len, legends)), True)

    # The width of the tick labels on the value axis of vertical bars, from the extreme values of all subplots.
    # An empty cell counts as zero.  With the ends of the configured value axes (axis_bounds).
    extremes = [f(np.nan_to_num(sub.values)) for sub in subplots if sub.values.size for f in (np.min, np.max)]
    extremes += [float(end) for bounds in axis_bounds or () for end in bounds or () if end is not None]
    max_val_chars = max((len(f'{value:,.6g}') for value in extremes), default=1)
    return BarLayoutParams(
        bar_label_width=bar_label_width,
        # The outer label is a part of the bar label, so the category labels take no more than that.
        total_label_width=bar_label_width,
        legend_width=legend_width,
        legend_height=legend_height,
        base_bar_length=base_bar_length,
        value_axis_width=max(0.5, max_val_chars * CHAR_WIDTH + 0.15),
    )


def _horizontal_bar_cell_width(layout: BarLayoutParams, n_cols: int, legend_position) -> float:
    """Width in inches of one subplot cell of a horizontal-bar figure: category labels and bars, plus the legend
    when every subplot has one."""
    cell_width = layout.base_bar_length + layout.total_label_width
    if layout.legend_width > 0 and legend_position == 'all' and n_cols > 1:
        cell_width += layout.legend_width + LEGEND_GAP
    return cell_width


def _horizontal_bar_figure_width(
    layout: BarLayoutParams, n_cols: int, legend_position, has_ylabel: bool,
) -> float:
    """Width in inches of a horizontal-bar figure with *n_cols* subplot columns (one column: a single subplot)."""
    left_edge_pad = LEFT_PAD + (YLABEL_WIDTH if has_ylabel else 0)
    total_width = (_horizontal_bar_cell_width(layout, n_cols, legend_position) * n_cols
                   + INTER_COL_GAP * max(0, n_cols - 1) + left_edge_pad + RIGHT_PAD)
    # For 'right' legend (or single column), add legend space once
    if layout.legend_width > 0 and not (legend_position == 'all' and n_cols > 1):
        total_width += layout.legend_width + LEGEND_GAP
    return total_width


def bar_legend_heights(entries: Sequence[tuple], legend_position: str, n_cols: int) -> list[float]:
    """The height in inches of the legend beside each subplot of a figure of *n_cols* columns, 0 without one.  *entries*:
    :meth:`BarSubplot.legend_entries` of each."""
    return [estimate_legend_height(len(entry[0])) if shown and entry else 0.0
            for entry, shown in zip(entries, legends_shown(entries, legend_position, n_cols), strict=True)]


def _horizontal_bar_row_pitches(extents: list[float], n_cols: int, legends: Sequence[float]) -> list[float]:
    """The height in inches from the top of each subplot row of a horizontal-bar figure to that of the next: the tallest
    subplot with its title and the gap, or a legend that is taller (:func:`bar_legend_heights`)."""
    legends = legends or [0.0] * len(extents)
    return [max(max(extents[i:i + n_cols]) + SUBPLOT_VPAD + INTER_ROW_GAP,
                max(legends[i:i + n_cols]) + SUBPLOT_VPAD + LEGEND_BOTTOM_GAP) for i in range(0, len(extents), n_cols)]


def _horizontal_bar_figure_height(layout: BarLayoutParams, extents: list[float], n_cols: int,
                                  has_xlabel: bool, legends: Sequence[float] = ()) -> float:
    """Height in inches of a horizontal-bar figure whose subplots' bars take *extents* (:func:`bar_subplot_extents`)
    in rows of *n_cols*: per row the tallest subplot with its title, the gaps between rows, the figure title, the
    bottom pad (and x-label), and the part of the legend that is taller than the shortest subplot.  A row whose
    *legends* are taller than itself is as high as they are (:func:`_horizontal_bar_row_pitches`)."""
    sizes = [extent + SUBPLOT_VPAD for extent in extents]
    row_heights = [max(sizes[i:i + n_cols]) for i in range(0, len(sizes), n_cols)]
    pitches = _horizontal_bar_row_pitches(extents, n_cols, legends)
    content_height = sum(row_heights) + INTER_ROW_GAP * (len(row_heights) - 1) + sum(
        max(0, pitch - height - INTER_ROW_GAP - 1e-9) for pitch, height in zip(pitches[:-1], row_heights))
    bottom_pad = BOTTOM_PAD + (XLABEL_HEIGHT if has_xlabel else 0)
    total_height = content_height + TITLE_PAD + bottom_pad
    if layout.legend_height > 0:
        total_height += max(0, layout.legend_height - min(sizes) + SUBPLOT_VPAD)
    return total_height


def _vertical_bar_row_widths(layout: BarLayoutParams, extents: list[float], n_cols: int,
                             legend_position) -> list[float]:
    """Width in inches of each subplot row of a vertical-bar figure (without the left edge pad): per subplot the
    value-axis labels, its bars (*extents*) and the right pad, the gaps between columns and the legend(s)."""
    widths = []
    for start in range(0, len(extents), n_cols):
        stack = extents[start:start + n_cols]
        w = sum(layout.value_axis_width + extent + RIGHT_PAD for extent in stack) + INTER_COL_GAP * (len(stack) - 1)
        if layout.legend_width > 0 and legend_position == 'all' and len(stack) > 1:
            w += (layout.legend_width + LEGEND_GAP) * len(stack)
        elif layout.legend_width > 0:
            w += layout.legend_width + LEGEND_GAP
        widths.append(w)
    return widths


def _vertical_bar_figure_width(layout: BarLayoutParams, extents: list[float], n_cols: int, legend_position,
                               has_ylabel: bool) -> float:
    """Width in inches of a vertical-bar figure whose subplots' bars take *extents* (:func:`bar_subplot_extents`)
    in rows of *n_cols*: the widest row and the left edge pad (with the y-label)."""
    return max(_vertical_bar_row_widths(layout, extents, n_cols, legend_position)) + LEFT_PAD + (
        YLABEL_WIDTH if has_ylabel else 0)


def _vertical_bar_row_pitch(layout: BarLayoutParams) -> float:
    """The height in inches from the top of a subplot row of a vertical-bar figure to that of the next: the subplot title, the
    value axis, the category labels and the gap, or a legend that is taller."""
    return max(layout.base_bar_length + layout.total_label_width + SUBPLOT_VPAD + INTER_ROW_GAP,
               layout.legend_height + SUBPLOT_VPAD + LEGEND_BOTTOM_GAP)


def _vertical_bar_figure_height(layout: BarLayoutParams, n_rows: int, has_xlabel: bool) -> float:
    """Height in inches of a vertical-bar figure with *n_rows* subplot rows: per row the subplot title, the value
    axis (``base_bar_length``) and the rotated category labels, the gaps between rows, the figure title, the bottom
    pad (and x-label), and the part of the legend that is taller than a value axis."""
    cell_height = layout.base_bar_length + layout.total_label_width + SUBPLOT_VPAD
    content_height = cell_height + _vertical_bar_row_pitch(layout) * (n_rows - 1)
    bottom_pad = BOTTOM_PAD + (XLABEL_HEIGHT if has_xlabel else 0)
    total_height = content_height + TITLE_PAD + bottom_pad
    if layout.legend_height > 0:
        total_height += max(0, layout.legend_height - layout.base_bar_length)
    return total_height


def _bar_slot_floor(bar_orientation: str, value_fmt) -> float:
    """The smallest slot of one bar label.

    Per-position bar height: when grouped bars exceed 3, scale up the slot so each individual bar stays at least
    1/3 of font height (~10pt).  The slot stays at the BAR_HEIGHT baseline whenever the bars + gaps fit; grows once
    they don't.  Value labels sit at the bar tip; with one bar per label they are separated from their neighbours
    by the slot height, not by bar thickness: the floor is raised to fit one label line so the labels clear each
    other, while the bar stays thin (see :func:`_slot_height`'s n == 1 branch and _plot_simple_bars).  Grouped bars
    (many labels per slot) instead rely on the thickness multiplier applied to their bar thickness.
    """
    slot_floor = BAR_HEIGHT * (
        VERTICAL_SLOT_FLOOR_MULT if bar_orientation == 'vertical'
        else HORIZONTAL_SLOT_FLOOR_MULT
    )
    if value_fmt:
        slot_floor = max(slot_floor, VALUE_LABEL_SLOT_FLOOR)
    return slot_floor


def _bar_thickness_mult(value_fmt) -> float:
    """When value labels are on, thicken GROUPED bars (and grow their slot to match) so each bar's label gains
    separation — only grouped bars pack several labels into one slot.  Single bars per label keep the thin
    thickness and get their label room from VALUE_LABEL_SLOT_FLOOR instead (fattening a lone bar would just bloat
    it)."""
    return VALUE_LABEL_BAR_THICKNESS_MULT if value_fmt else 1.0


def _slot_height(n: int, slot_floor: float, thickness_mult: float) -> float:
    """Bar slot height for n grouped bars at one label."""
    if n <= 0:
        return slot_floor
    if n == 1:
        # One bar per label: keep the bar thin even when value labels are
        # on. Their room comes from the (value-label-aware) slot_floor, not
        # from fattening the bar.  At least the gap between groups to its neighbours.
        return max(slot_floor, SOLO_BAR_THICKNESS + GROUP_GAP)
    # The group's bars with their gaps, and the (larger) gap between groups.
    bar_t = REFERENCE_BAR_THICKNESS * thickness_mult
    needed = n * bar_t + (n - 1) * BAR_GAP + GROUP_GAP
    return max(slot_floor, needed)


def bar_subplot_extents(
    subplots: list[BarSubplot], bar_orientation: str, value_fmt, grouped: bool, skip_data_with_only_zeroes: bool,
) -> list[float]:
    """The length in inches the bars of each of *subplots* take along the category axis (a horizontal-bar subplot's height,
    a vertical-bar subplot's width): a slot per bar label that is drawn, each with room for all the bars side by side of
    the subplot (*grouped*)."""
    slot_floor, thickness_mult = _bar_slot_floor(bar_orientation, value_fmt), _bar_thickness_mult(value_fmt)
    extents = []
    for sub in subplots:
        if skip_data_with_only_zeroes:
            sub = sub.without_zeroes()
        slot = _slot_height(len(sub.items) if grouped else 1, slot_floor, thickness_mult)
        extents.append(max(len(sub.slots(skip_data_with_only_zeroes)) * slot, BAR_HEIGHT))
    return extents


def _horizontal_axes(layout: BarLayoutParams, extents: list[float], n_cols: int, legend_position: str, xlabel,
                     ylabel, legends: Sequence[float]) -> tuple[Figure, list]:
    """The figure of several horizontal-bar subplots with their axes: the heights follow the bars (and the *legends* beside
    them), the rows are aligned at their tops."""
    total_height = _horizontal_bar_figure_height(layout, extents, n_cols, bool(xlabel), legends)
    total_width = _horizontal_bar_figure_width(layout, n_cols, legend_position, bool(ylabel))
    cell_width = _horizontal_bar_cell_width(layout, n_cols, legend_position)
    left_edge_pad = LEFT_PAD + (YLABEL_WIDTH if ylabel else 0)
    fig = Figure(figsize=(total_width, total_height))
    axes = []
    sizes = [extent + SUBPLOT_VPAD for extent in extents]
    y_cursor = total_height - TITLE_PAD
    for start, pitch in zip(range(0, len(sizes), n_cols), _horizontal_bar_row_pitches(extents, n_cols, legends), strict=True):
        row = sizes[start:start + n_cols]
        for col, size in enumerate(row):
            x_left = (col * (cell_width + INTER_COL_GAP) + layout.total_label_width + left_edge_pad) / total_width
            axes.append(fig.add_axes([x_left, (y_cursor - size) / total_height, layout.base_bar_length / total_width,
                                      (size - SUBPLOT_VPAD) / total_height]))
        y_cursor -= pitch
    return fig, axes


def _vertical_axes(layout: BarLayoutParams, extents: list[float], n_rows: int, n_cols: int, legend_position: str, xlabel,
                   ylabel) -> tuple[Figure, list]:
    """The figure of several vertical-bar subplots with their axes: the widths follow the bars, the heights are equal."""
    total_width = _vertical_bar_figure_width(layout, extents, n_cols, legend_position, bool(ylabel))
    total_height = _vertical_bar_figure_height(layout, n_rows, bool(xlabel))
    cell_height = layout.base_bar_length + layout.total_label_width + SUBPLOT_VPAD
    fig = Figure(figsize=(total_width, total_height))
    axes = []
    widths = [layout.value_axis_width + extent + RIGHT_PAD for extent in extents]
    for r, start in enumerate(range(0, len(widths), n_cols)):
        row = widths[start:start + n_cols]
        y_top = total_height - TITLE_PAD - r * _vertical_bar_row_pitch(layout)
        y_bottom = (y_top - cell_height + layout.total_label_width) / total_height
        x_cursor = LEFT_PAD + (YLABEL_WIDTH if ylabel else 0)
        for width in row:
            axes.append(fig.add_axes([(x_cursor + layout.value_axis_width) / total_width, y_bottom,
                                      (width - layout.value_axis_width - RIGHT_PAD) / total_width,
                                      layout.base_bar_length / total_height]))
            x_cursor += width + INTER_COL_GAP
            if layout.legend_width > 0 and legend_position == 'all' and len(row) > 1:
                x_cursor += layout.legend_width + LEGEND_GAP
    return fig, axes


def _single_axes(layout: BarLayoutParams, extent: float, horizontal: bool, legend_position: str, xlabel,
                 ylabel) -> tuple[Figure, list]:
    """The figure of one subplot whose bars take *extent*, with its axes."""
    bottom_pad = BOTTOM_PAD + (XLABEL_HEIGHT if xlabel else 0)
    left_edge_pad = LEFT_PAD + (YLABEL_WIDTH if ylabel else 0)
    if horizontal:
        width = _horizontal_bar_figure_width(layout, 1, legend_position, bool(ylabel))
        legend_excess = max(0.0, layout.legend_height - extent) if layout.legend_height > 0 else 0.0
        height = extent + SUBPLOT_VPAD + TITLE_PAD + bottom_pad + legend_excess
        place = [(layout.total_label_width + left_edge_pad) / width, (bottom_pad + legend_excess) / height,
                 layout.base_bar_length / width, extent / height]
    else:
        width = _vertical_bar_figure_width(layout, [extent], 1, legend_position, bool(ylabel))
        height = _vertical_bar_figure_height(layout, 1, bool(xlabel))
        legend_excess = max(0.0, layout.legend_height - layout.base_bar_length)
        place = [(left_edge_pad + layout.value_axis_width) / width,
                 (bottom_pad + layout.total_label_width + legend_excess) / height,
                 extent / width, layout.base_bar_length / height]
    fig = Figure(figsize=(width, height))
    return fig, [fig.add_axes(place)]


def _bar_colors(sub: BarSubplot, slots: list[tuple[int, int]], bar_levels: Sequence[str], group_levels: Sequence[str],
                color_level: str | None, colors: dict[str, tuple] | None):
    """The colour of each simple bar at *slots*: that of its label on the *color_level*, one of the levels of its label or
    the *color_label* of the subplot; the default colour without a colour level, or for a label without a colour."""
    if not colors or not color_level:
        return DEFAULT_SIMPLE_BAR_COLOR
    if color_level in group_levels:
        at = list(group_levels).index(color_level)
        labels = [sub.groups[g][at] for g, _ in slots]
    elif color_level in bar_levels:
        at = list(bar_levels).index(color_level)
        labels = [sub.bars[b][at] for _, b in slots]
    else:
        labels = [sub.color_label] * len(slots)
    return [colors.get(label, DEFAULT_SIMPLE_BAR_COLOR) for label in labels]


def _make_room_for_value_labels(ax, horizontal: bool, bar_length: float, value_fmt: str, upright: bool,
                                values: np.ndarray) -> None:
    """Widen the value axis so that the labels at the tips of the bars fit in the plot area: by 13 %, and where the labels
    run along the axis (on horizontal bars, or *upright*) at least by the width of the label text, which is about constant
    in inches (a share of the range would be too little for large numbers).  *values*: those of the labelled bars, since the
    longest label need not be that of the longest bar."""
    get_lim, set_lim = (ax.get_xlim, ax.set_xlim) if horizontal else (ax.get_ylim, ax.set_ylim)
    lo, hi = get_lim()
    new_lo, new_hi = lo * 1.13 if lo < 0 else lo, hi * 1.13 if hi > 0 else hi
    char_width, pad = 0.095, 3 / 72     # inches: a character of the 10 pt label (generous), the padding of bar_label

    def room(value: float) -> tuple[float, float]:
        inches = len(value_label_text(value, value_fmt)) * char_width + pad
        return inches / bar_length, min(0.9, inches / bar_length)
    if bar_length > 0 and (horizontal or upright):
        if hi > 0:
            share, capped = room(hi)
            new_hi = max(new_hi, (hi - share * min(lo, 0)) / (1 - capped))
        if lo < 0:
            share, capped = room(lo)
            new_lo = min(new_lo, (lo - share * max(hi, 0)) / (1 - capped))
        # The other labels: by the size of their text
        shares = [(value, min(0.9, label_length(value, value_fmt) / bar_length))
                  for value in values[(values >= lo) & (values <= hi) & (values != 0)].tolist()]
        for _ in range(2):          # room on one side moves the bars of the other
            new_hi = max([new_hi, *(new_lo + (value - new_lo) / (1 - share) for value, share in shares if value > 0)])
            new_lo = min([new_lo, *(new_hi - (new_hi - value) / (1 - share) for value, share in shares if value < 0)])
    set_lim(new_lo, new_hi)


def _finish_value_axis(ax, idx: int, horizontal: bool, layout: BarLayoutParams, axis_bounds, axis_tick_format,
                       always_include_zero_in_axis: bool, value_fmt, upright: bool, labelled: np.ndarray) -> None:
    """The scale and the ticks of the value axis of subplot *idx*.  *labelled*: the values that have a label."""
    get_lim, set_lim = (ax.get_xlim, ax.set_xlim) if horizontal else (ax.get_ylim, ax.set_ylim)
    if always_include_zero_in_axis:
        lo, hi = get_lim()
        set_lim(min(lo, 0), max(hi, 0))
    scale = _subplot_axis_bounds(axis_bounds, idx)
    if scale and scale[0] != scale[1]:
        set_lim(scale[0], scale[1])
    formatter = _get_value_formatter(axis_tick_format, idx)
    lo, hi = get_lim()
    nbins = _estimate_value_nbins(lo, hi, layout.base_bar_length, formatter, is_horizontal_axis=horizontal)
    value_axis = ax.xaxis if horizontal else ax.yaxis
    # Without the outermost tick on the side away from zero, whose label would reach over the edge.
    value_axis.set_major_locator(MaxNLocator(nbins=nbins, prune='upper' if abs(hi) >= abs(lo) else 'lower'))
    value_axis.set_major_formatter(formatter)
    if value_fmt:
        _make_room_for_value_labels(ax, horizontal, layout.base_bar_length, value_fmt, upright, labelled)


def _finish_category_axis(ax, sub: BarSubplot, slots: list[tuple[int, int]], positions: list[float], slot: float,
                          extent: float, horizontal: bool) -> None:
    """The bar labels, and thin lines between the groups of bars."""
    labels = [_format_bar_label(sub.bars[b], sub.groups[g]) for g, b in slots]
    # For the GUI's tooltip, which shows the full text of a shortened label.
    ax._flextool_bar_labels = labels
    ax._flextool_bar_labels_full = [_format_bar_label(sub.bars[b], sub.groups[g], truncate=False) for g, b in slots]
    ax._flextool_bar_positions = list(positions)
    ax._flextool_bar_orientation = 'horizontal' if horizontal else 'vertical'

    # A fixed locator makes its ticks when the figure is drawn, and only those in view (set_yticks makes one per bar now).
    axis = ax.yaxis if horizontal else ax.xaxis
    axis.set_major_locator(FixedLocator(positions))
    axis.set_major_formatter(FixedFormatter(labels))
    ax.tick_params('y' if horizontal else 'x', length=0)
    (ax.set_ylim if horizontal else ax.set_xlim)(0, extent)
    ax.tick_params(labelsize=10)
    if not horizontal:
        plt.setp(ax.get_xticklabels(), rotation=90, ha='center')
    for i in range(1, len(slots)):
        if slots[i][0] != slots[i - 1][0]:
            (ax.axhline if horizontal else ax.axvline)(positions[i - 1] + slot / 2, color="grey", linewidth=0.8,
                                                       linestyle="-")


def _build_bar_figure(
    subplots: list[BarSubplot], plot_name: str,
    subplots_per_row: int, legend_position: str,
    xlabel, ylabel,
    axis_bounds, axis_tick_format, always_include_zero_in_axis: bool,
    layout: BarLayoutParams,
    shared_color_map: dict[str, tuple] | None = None,
    *,
    bar_levels: Sequence[str] = (),
    group_levels: Sequence[str] = (),
    item_levels: Sequence[str] = (),
    stacked: bool = False,
    bar_orientation: str = 'horizontal',
    value_fmt: str | None = None,
    skip_data_with_only_zeroes: bool = False,
    color_bar_level: str | None = None,
    category: str | None = None,
    positive_items: Collection[str] = (),
    room: str | None = None,
) -> Figure | None:
    """Build a bar-chart Figure and return it (without saving or closing); ``None`` when its one subplot has no bars.

    *bar_levels*, *group_levels* and *item_levels* are the levels of the bar labels, the outer labels and the items; the items
    are *stacked* or side by side, and without item levels a label has one bar, coloured by its label on
    *color_bar_level*.  The legend of a composite color *category* (``nodegroup_flows``) shows readable names without a
    title (:func:`~flextool.plot_outputs.color_template.composite_display_label`).  *positive_items*: the labels of the
    stack parts that a shared legend lists on the positive side (those with a positive value somewhere in the plot).  *room*:
    the legend position to make room for (:func:`~flextool.plot_outputs.legend_helpers.legend_room`), default: that of these
    subplots.
    """
    composite = is_composite_category(category)
    horizontal = bar_orientation == 'horizontal'
    grouped = bool(item_levels) and not stacked
    n_subs = len(subplots)
    n_rows, n_cols = _calculate_grid_layout(n_subs, subplots_per_row)
    legend_title = None if composite else ' | '.join(item_levels)

    if skip_data_with_only_zeroes:
        subplots = [sub.without_zeroes() for sub in subplots]
    slot_floor, thickness_mult = _bar_slot_floor(bar_orientation, value_fmt), _bar_thickness_mult(value_fmt)
    extents = bar_subplot_extents(subplots, bar_orientation, value_fmt, grouped, skip_data_with_only_zeroes)
    # The first bar is at the top of a horizontal chart (y = 0 is at the bottom) and at the left of a vertical one.
    slots_of = [sub.slots(skip_data_with_only_zeroes, reverse=horizontal) for sub in subplots]
    entries = [sub.legend_entries(stacked, skip_data_with_only_zeroes, not shared_color_map) for sub in subplots]
    has_legend = legends_shown(entries, legend_position, n_cols)
    room = room or legend_room([entries], legend_position, n_cols)
    if n_subs > 1:
        fig, axes = (_horizontal_axes(layout, extents, n_cols, room, xlabel, ylabel,
                                      bar_legend_heights(entries, legend_position, n_cols)) if horizontal else
                     _vertical_axes(layout, extents, n_rows, n_cols, room, xlabel, ylabel))
    elif slots_of[0]:
        slot = _slot_height(len(subplots[0].items) if grouped else 1, slot_floor, thickness_mult)
        extents = [_slot_positions(len(slots_of[0]), slot)[1]]
        fig, axes = _single_axes(layout, extents[0], horizontal, legend_position, xlabel, ylabel)
    else:
        return None

    legends: list[Legend] = []
    for idx, (ax, sub, slots) in enumerate(zip(axes, subplots, slots_of, strict=True)):
        if not slots:
            ax.set_visible(False)
            continue
        slot = _slot_height(len(sub.items) if grouped else 1, slot_floor, thickness_mult)
        positions, extent = _slot_positions(len(slots), slot)
        # A fixed value axis is set before drawing: what is too small to be seen depends on it.
        bounds = _subplot_axis_bounds(axis_bounds, idx)
        value_axis_lim = (float(bounds[0]), float(bounds[1])) if bounds and bounds[0] != bounds[1] else None
        values = sub.values[[b for _, b in slots], [g for g, _ in slots]]
        labels = _format_legend_labels(sub.items)
        # From one bar to the next.  Wider value labels of vertical bars stand upright, so that none lies on its neighbour's.
        lane = REFERENCE_BAR_THICKNESS * thickness_mult + BAR_GAP if grouped and len(sub.items) > 1 else slot
        labelled = value_fmt is not None and (grouped or not item_levels)
        upright = labelled and not horizontal and labels_wider_than(lane, values, value_fmt)
        if grouped:
            zeroes = _plot_grouped_bars(ax, labels, values, positions, bar_orientation, value_fmt, shared_color_map,
                                        value_axis_lim, thickness_mult, upright)
        elif item_levels:
            zeroes = _plot_stacked_bars(ax, labels, values, positions, bar_orientation, shared_color_map, value_axis_lim)
        else:
            zeroes = _plot_simple_bars(ax, values[:, 0], positions, bar_orientation, value_fmt,
                                       _bar_colors(sub, slots, bar_levels, group_levels, color_bar_level, shared_color_map),
                                       value_axis_lim, upright)
        _finish_category_axis(ax, sub, slots, positions, slot, extent, horizontal)
        if sub.title is not None:
            ax.set_title(sub.title, pad=2)
        if item_levels and has_legend[idx]:
            handles, texts = ax.get_legend_handles_labels()
            if composite:
                positive = {label for i, label in enumerate(labels) if (sub.values[:, :, i] > 0).any()}
                texts = [composite_display_label(text, negative=stacked and text not in positive) for text in texts]
            legends.append(_draw_bar_legend(ax, handles, texts, legend_title,
                                            layout.base_bar_length if horizontal else extent))
        _finish_value_axis(ax, idx, horizontal, layout, axis_bounds, axis_tick_format, always_include_zero_in_axis,
                           value_fmt, upright, values if labelled else values[:0])
        mark_zeroes(ax, zeroes, lane, layout.base_bar_length, horizontal, value_fmt, upright)
        row, col = divmod(idx, n_cols)
        if horizontal:
            # The y-label stands left of the bar labels, but never over the edge of the figure.
            left_margin = layout.total_label_width + (YLABEL_WIDTH if ylabel else 0)
            _apply_subplot_label(ax, xlabel, ylabel, idx, row, col, n_rows, ylabel_axes_x=_ylabel_axes_x(
                layout.bar_label_width, layout.base_bar_length, left_margin_in=left_margin))
            ax.axvline(0, color='black', linewidth=0.5, linestyle=':')
        else:
            _apply_subplot_label(ax, xlabel, ylabel, idx, row, col, n_rows,
                                 expand_label_pad=0.15 * 72 if group_levels else 18)
            ax.axhline(0, color='black', linewidth=0.5, linestyle=':')

    # One legend per file, at the top-right subplot
    if legend_position == 'shared' and shared_color_map and item_levels:
        from matplotlib.patches import Patch
        entries = [(label, False) for label in shared_color_map]
        if stacked:
            # The order of a stack of all items: the colour map lists them from left to right, or from the top down.
            upward = entries if horizontal else entries[::-1]
            entries = stacked_bar_legend_order(
                [(label, False) for label, _ in upward if label in positive_items]
                + [(label, True) for label, _ in reversed(upward) if label not in positive_items], horizontal)
        texts = [composite_display_label(label, negative=negative) if composite else label for label, negative in entries]
        at = min(n_cols, n_subs) - 1
        legends.append(_draw_bar_legend(axes[at], [Patch(facecolor=shared_color_map[label]) for label, _ in entries], texts,
                                        legend_title,
                                        layout.base_bar_length if horizontal else extents[at]))
    if horizontal:              # the bar labels of a vertical chart end with their bars
        for legend in legends:
            clear_tick_labels(fig, legend, estimate_legend_height(len(legend.get_texts())))
    fig.suptitle(plot_name, y=1 - 0.14 / fig.get_size_inches()[1], va='top')
    return fig


def _slot_positions(n: int, slot: float) -> tuple[list[float], float]:
    """``(the centres of n slots, their length together)`` along the category axis."""
    edges = np.cumsum([0.0] + [slot] * n)
    return (edges[:-1] + slot / 2).tolist(), float(edges[-1])


def _draw_bar_legend(ax, handles: list, labels: list[str], title: str | None, axes_width: float) -> Legend:
    return ax.legend(handles, labels, title=title, bbox_to_anchor=(1 + LEGEND_GAP / axes_width, 1), loc='upper left',
                     borderaxespad=0)
