"""The bars of one subplot, for each kind of bar chart (side by side, stacked, simple); called by ``plot_bars``."""
import numpy as np
import matplotlib.pyplot as plt
from flextool.plot_outputs.format_helpers import format_value_label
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


def _label_values(ax, container, value_fmt: str | None) -> None:
    """Write the value at the tip of each bar."""
    if value_fmt:
        ax.bar_label(container, padding=3, fmt=format_value_label if value_fmt == 'dynamic' else (
            lambda x: format(x, value_fmt)))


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
) -> None:
    """Draw bars side by side onto *ax*: at each of *positions* one bar per item of *labels*, of ``values[slot, item]`` (NaN
    = empty), in the order of the colour map.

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
    for i in range(n_items):
        if not drawn[:, i].any():           # an invisible bar for the legend
            _draw_bars(ax, horizontal, 0, 0, 0.01, 0, label=labels[i], color=colors[i])
            continue
        # From the top down in a horizontal chart, from left to right in a vertical one
        offset = (total / 2 - thickness / 2 - i * (thickness + BAR_GAP) if horizontal else
                  -total / 2 + thickness / 2 + i * (thickness + BAR_GAP))
        container = _draw_bars(ax, horizontal, (centres + offset)[drawn[:, i]], values[drawn[:, i], i], thickness,
                               label=labels[i], color=colors[i])
        _label_values(ax, container, value_fmt)


def _plot_stacked_bars(
    ax,
    labels: list[str],
    values: np.ndarray,
    positions: list[float],
    bar_orientation: str,
    shared_color_map: dict[str, tuple] | None = None,
    value_axis_lim: tuple[float, float] | None = None,
) -> None:
    """Draw stacked bars onto *ax*: at each of *positions* a bar of the parts *labels*, ``values[slot, part]`` (NaN =
    empty), the positive values away from zero on one side and the negative ones on the other.

    The parts are in the order of the colour map along the bar: from left to right in a horizontal chart, from the top down
    in a vertical one, on both sides of zero.  A part too small to be seen is left out; the next one keeps its place.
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


def _plot_simple_bars(
    ax,
    values: np.ndarray,
    positions: list[float],
    bar_orientation: str,
    value_fmt: str | None,
    color=DEFAULT_SIMPLE_BAR_COLOR,
    value_axis_lim: tuple[float, float] | None = None,
) -> None:
    """Draw one bar of ``values[slot]`` (NaN = empty) at each of *positions* onto *ax*, in *color* (one for all, or a list
    with one per slot).

    A bar that is zero or empty is not drawn.  A bar too thin to be seen is, so that its value label shows that there is a
    value.
    """
    horizontal = bar_orientation == 'horizontal'
    _set_value_lim(ax, horizontal, value_axis_lim or _autoscale_value_range(np.nan_to_num(values)))
    drawn = (values != 0) & ~np.isnan(values)
    if isinstance(color, list):
        color = [c for c, keep in zip(color, drawn, strict=True) if keep]
    container = _draw_bars(ax, horizontal, np.asarray(positions, dtype=float)[drawn], values[drawn], SOLO_BAR_THICKNESS,
                           color=color)
    _label_values(ax, container, value_fmt)
