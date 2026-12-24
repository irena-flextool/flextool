"""The bars of one subplot, for each kind of bar chart (side by side, stacked, simple); called by ``plot_bars``."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.textpath import TextPath

from flextool.plot_outputs.format_helpers import value_label_text
from flextool.plot_outputs.legend_helpers import stacked_bar_legend_order

# Bar geometry (inches), the single source for this module and plot_bars.py (which imports the drawing functions
# from here, so the constants live here).
BAR_HEIGHT = 0.24           # Minimum row slot height (font-driven baseline)
# Bar thickness is fixed per row regardless of how many bars share the row; more bars grow the slot.
REFERENCE_BAR_THICKNESS = 0.24 / 4.3   # ≈ 0.0558 in
SOLO_BAR_THICKNESS_MULT = 2.0      # one-bar-per-row case (no grouping → no legend needed for groups)
SOLO_BAR_THICKNESS = REFERENCE_BAR_THICKNESS * SOLO_BAR_THICKNESS_MULT  # ≈ 0.1116 in
BAR_GAP = 0.02      # inches between the bars of one group
GROUP_GAP = 0.04    # inches between the bar groups of two categories: a slot holds its group and half this each side

# The value labels and the marks of the zeros (points)
LABEL_FONT_SIZE = 10    # matplotlib's default, which the value labels have
LABEL_PADDING = 3       # from the tip of the bar, or from the zero line
MIN_MARK_GAP = 0.4      # between the marks of two thin bars side by side

# Default fill for simple bars when the plot doesn't opt into entity coloring
# (no color_entity_class), and the fallback for an unresolved entity value.
DEFAULT_SIMPLE_BAR_COLOR = 'steelblue'


def _min_visible_data_width(ax, axis: str) -> float:
    """Smallest data-axis width that still renders at >= 1 display pixel.

    Returns the data extent that maps to one pixel along *axis* in the
    current axes layout: ``(xlim[1] - xlim[0]) / ax.bbox.width`` for the
    x-axis, ``(ylim[1] - ylim[0]) / ax.bbox.height`` for y.

    Bars whose width (or height, for vertical bars) is strictly less than
    this value cannot light up a pixel and can be skipped from drawing
    without changing the visible output. If a zoom changes xlim/ylim
    later, callers can re-evaluate the threshold and re-render.
    """
    if axis == 'x':
        lo, hi = ax.get_xlim()
        px = ax.bbox.width
    elif axis == 'y':
        lo, hi = ax.get_ylim()
        px = ax.bbox.height
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    if px <= 0:
        return 0.0
    return abs(hi - lo) / float(px)


def _autoscale_value_range(values: np.ndarray) -> tuple[float, float]:
    """Reproduce matplotlib's auto-xlim for a bar() / barh() value array.

    Matplotlib expands the axis to include 0 (bars baseline) plus the data
    extent, then adds a small margin. We mirror that here so callers can
    set xlim before drawing and read a threshold from ax.bbox. The exact
    margin matches rcParams['axes.xmargin'] (default 0.05).
    """
    if values.size == 0:
        return 0.0, 1.0
    vmin = np.nanmin(values)
    vmax = np.nanmax(values)
    if not (np.isfinite(vmin) and np.isfinite(vmax)):
        return 0.0, 1.0
    lo = float(min(0.0, vmin))
    hi = float(max(0.0, vmax))
    if lo == hi:
        return lo - 0.5, hi + 0.5
    margin = 0.05 * (hi - lo)
    return lo - margin, hi + margin


def _item_colors(labels: list[str], shared_color_map: dict[str, tuple] | None) -> list[tuple]:
    """The colour of each item: from the plot's colour map, or without one from the palette by position."""
    if shared_color_map:
        return [shared_color_map.get(label, (0.5, 0.5, 0.5)) for label in labels]
    palette = plt.colormaps['tab10' if len(labels) <= 10 else 'tab20'].colors
    return [palette[i % len(palette)] for i in range(len(labels))]


def _in_map_order(labels: list[str], values: np.ndarray, shared_color_map: dict[str, tuple] | None,
                  ) -> tuple[list[str], np.ndarray]:
    """*labels* and the columns of *values* in the order of the colour map (the legend's order); an item missing from the
    map keeps its place after the mapped ones."""
    place = {label: i for i, label in enumerate(shared_color_map or {})}
    order = sorted(range(len(labels)), key=lambda i: place.get(labels[i], len(place)))
    return [labels[i] for i in order], values[:, order]


def _set_value_lim(ax, horizontal: bool, lim: tuple[float, float]) -> None:
    (ax.set_xlim if horizontal else ax.set_ylim)(*lim)


def _draw_bars(ax, horizontal: bool, positions, values, thickness: float, start=None, **kwargs):
    """Bars at *positions* on the category axis from *start* (default 0) over *values* on the value axis."""
    if horizontal:
        return ax.barh(positions, values, height=thickness, left=start, **kwargs)
    return ax.bar(positions, values, width=thickness, bottom=start, **kwargs)


def _label_values(ax, container, value_fmt: str | None, upright: bool) -> None:
    """Write the value at the tip of each bar; *upright*: turned to read from the bottom up."""
    if value_fmt:
        ax.bar_label(container, padding=LABEL_PADDING, fmt=lambda value: value_label_text(value, value_fmt),
                     rotation=90 if upright else 0)


def _text_size(text: str) -> tuple[float, float]:
    """``(width, height)`` in points of the ink of *text* at 10 points."""
    box = TextPath((0, 0), text, size=LABEL_FONT_SIZE).get_extents()
    return box.x1, box.y1


def label_length(value: float, value_fmt: str) -> float:
    """How far the label of a bar that ends at *value* reaches beyond the bar, in inches along the label."""
    return (_text_size(value_label_text(value, value_fmt))[0] + LABEL_PADDING + 2) / 72      # 2 points to the edge


def labels_wider_than(lane: float, values: np.ndarray, value_fmt: str) -> bool:
    """Whether the label of one of *values* (NaN = empty) is wider than *lane* inches."""
    texts = {value_label_text(value, value_fmt) for value in values[~np.isnan(values)].tolist()}
    return max((_text_size(text)[0] for text in texts), default=0) > lane * 72


def mark_zeroes(ax, places: np.ndarray, lane: float, bar_length: float, horizontal: bool, value_fmt: str | None,
                upright: bool) -> None:
    """Write "0" (in the format of the value labels, if the chart has them) at each of *places* on the category axis, where
    the value is a true zero; an empty slot stays blank.  For an *ax* whose value axis, *bar_length* inches long, has its
    final scale.

    A mark keeps to the *lane* of its bar, the inches from bar to bar, so that it meets no neighbour: its font is smaller
    than that of the value labels where they would be too high (or, on vertical bars, too wide) for the lane.  It stands on
    the positive side of the zero line, or on the negative side when the axis has no room there."""
    if not len(places):
        return
    text = value_label_text(0.0, value_fmt) if value_fmt else '0'
    width, height = _text_size(text)
    across, along = (height, width) if horizontal or upright else (width, height)
    scale = min(1.0, (lane * 72 - MIN_MARK_GAP) / across)
    lo, hi = ax.get_xlim() if horizontal else ax.get_ylim()
    zero = min(max(0.0, lo), hi)        # an axis that does not reach zero: its end next to it
    room = (hi - zero) / (hi - lo) * bar_length * 72
    side = 1 if room >= LABEL_PADDING + along * scale else -1
    # The baseline puts the ink of the text, which has no descenders, exactly at its place.
    if horizontal:
        style = {'xytext': (side * LABEL_PADDING, -height * scale / 2), 'ha': 'left' if side > 0 else 'right',
                 'va': 'baseline'}
    elif upright:
        style = {'xytext': (height * scale / 2, side * LABEL_PADDING), 'ha': 'right', 'va': 'bottom' if side > 0 else 'top',
                 'rotation': 90}
    else:
        style = {'xytext': (0, LABEL_PADDING if side > 0 else -LABEL_PADDING - height * scale), 'ha': 'center',
                 'va': 'baseline'}
    for place in places.tolist():
        ax.annotate(text, (zero, place) if horizontal else (place, zero), textcoords='offset points',
                    fontsize=LABEL_FONT_SIZE * scale, **style)


def _plot_grouped_bars(
    ax,
    labels: list[str],
    values: np.ndarray,
    positions: list[float],
    bar_orientation: str,
    value_fmt: str | None,
    shared_color_map: dict[str, tuple] | None = None,
    value_axis_lim: tuple[float, float] | None = None,
    thickness_mult: float = 1.0,
    upright: bool = False,
) -> np.ndarray:
    """Draw bars side by side onto *ax*: at each of *positions* one bar per item of *labels*, of ``values[slot, item]`` (NaN
    = empty), in the order of the colour map.  Returns the places of the zeros on the category axis.

    A bar that is zero or empty is not drawn, but every item is in the legend.  A bar too thin to be seen is drawn, so
    that its value label shows that there is a value.
    """
    horizontal = bar_orientation == 'horizontal'
    labels, values = _in_map_order(labels, values, shared_color_map)
    colors = _item_colors(labels, shared_color_map)
    n_items = len(labels)
    # One bar per slot is as thick as a simple bar: thickness_mult makes room for the value labels of several bars in
    # one slot (as _slot_height reserves it), and one thickened bar would overflow its slot.
    thickness = SOLO_BAR_THICKNESS if n_items == 1 else REFERENCE_BAR_THICKNESS * thickness_mult
    total = thickness * n_items + BAR_GAP * max(0, n_items - 1)
    centres = np.asarray(positions, dtype=float)
    drawn = (values != 0) & ~np.isnan(values)
    _set_value_lim(ax, horizontal, value_axis_lim or _autoscale_value_range(values[drawn]))
    zeroes = []
    for i in range(n_items):
        # From the top down in a horizontal chart, from left to right in a vertical one
        offset = (total / 2 - thickness / 2 - i * (thickness + BAR_GAP) if horizontal else
                  -total / 2 + thickness / 2 + i * (thickness + BAR_GAP))
        zeroes.append((centres + offset)[values[:, i] == 0])
        if not drawn[:, i].any():           # an invisible bar for the legend
            _draw_bars(ax, horizontal, 0, 0, 0.01, 0, label=labels[i], color=colors[i])
            continue
        container = _draw_bars(ax, horizontal, (centres + offset)[drawn[:, i]], values[drawn[:, i], i], thickness,
                               label=labels[i], color=colors[i])
        _label_values(ax, container, value_fmt, upright)
    return np.concatenate(zeroes)


def _plot_stacked_bars(
    ax,
    labels: list[str],
    values: np.ndarray,
    positions: list[float],
    bar_orientation: str,
    shared_color_map: dict[str, tuple] | None = None,
    value_axis_lim: tuple[float, float] | None = None,
) -> np.ndarray:
    """Draw stacked bars onto *ax*: at each of *positions* a bar of the parts *labels*, ``values[slot, part]`` (NaN =
    empty), the positive values away from zero on one side and the negative ones on the other.

    The parts are in the order of the colour map along the bar: from left to right in a horizontal chart, from the top down
    in a vertical one, on both sides of zero.  A part too small to be seen is left out; the next one keeps its place.

    Returns the places on the category axis of the stacks that are zero: they have values, all of them zero.
    """
    horizontal = bar_orientation == 'horizontal'
    labels, values = _in_map_order(labels, values, shared_color_map)
    if shared_color_map and not horizontal:
        labels, values = labels[::-1], values[:, ::-1]
    colors = _item_colors(labels, shared_color_map)
    centres = np.asarray(positions, dtype=float)
    n_items = len(labels)
    # Along the positive direction of the value axis: the first part is nearest zero on the positive side and farthest
    # from it on the negative side.
    pos, neg = np.where(values > 0, values, 0.0), np.where(values < 0, values, 0.0)
    zero = np.zeros((len(values), 1))
    pos_start = np.hstack([zero, np.cumsum(pos, axis=1)[:, :-1]])
    neg_start = np.hstack([np.cumsum(neg[:, ::-1], axis=1)[:, ::-1][:, 1:], zero])
    _set_value_lim(ax, horizontal, value_axis_lim or _autoscale_value_range(
        np.array([neg.sum(axis=1).min(), pos.sum(axis=1).max()])))
    threshold = _min_visible_data_width(ax, 'x' if horizontal else 'y')
    for side, start, order in ((pos, pos_start, range(n_items)), (-neg, neg_start, reversed(range(n_items)))):
        for i in order:
            seen = side[:, i] >= threshold
            if seen.any():
                part = side if side is pos else neg
                _draw_bars(ax, horizontal, centres[seen], part[seen, i], SOLO_BAR_THICKNESS, start[seen, i],
                           color=colors[i])

    # Legend entries (invisible bars) in the order of the parts along the bar
    outward = [(labels[i], False) for i in range(n_items) if pos[:, i].any()]
    outward += [(labels[i], True) for i in reversed(range(n_items)) if neg[:, i].any()]
    color_of = dict(zip(labels, colors, strict=True))
    for label, _ in stacked_bar_legend_order(outward, horizontal):
        ax.bar(0, 0, color=color_of[label], label=label)
    return centres[(values == 0).any(axis=1) & ~(np.abs(values) > 0).any(axis=1)]


def _plot_simple_bars(
    ax,
    values: np.ndarray,
    positions: list[float],
    bar_orientation: str,
    value_fmt: str | None,
    color=DEFAULT_SIMPLE_BAR_COLOR,
    value_axis_lim: tuple[float, float] | None = None,
    upright: bool = False,
) -> np.ndarray:
    """Draw one bar of ``values[slot]`` (NaN = empty) at each of *positions* onto *ax*, in *color* (one for all, or a list
    with one per slot).  Returns the places of the zeros on the category axis.

    A bar that is zero or empty is not drawn.  A bar too thin to be seen is, so that its value label shows that there is a
    value.
    """
    horizontal = bar_orientation == 'horizontal'
    _set_value_lim(ax, horizontal, value_axis_lim or _autoscale_value_range(np.nan_to_num(values)))
    drawn = (values != 0) & ~np.isnan(values)
    if isinstance(color, list):
        color = [c for c, keep in zip(color, drawn, strict=True) if keep]
    centres = np.asarray(positions, dtype=float)
    container = _draw_bars(ax, horizontal, centres[drawn], values[drawn], SOLO_BAR_THICKNESS, color=color)
    _label_values(ax, container, value_fmt, upright)
    return centres[values == 0]
