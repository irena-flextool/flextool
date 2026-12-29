"""Legend sizing, positioning, and label formatting utilities."""
from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from functools import lru_cache

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import text_to_path

from flextool.plot_outputs.long_table import distinct
from flextool.plot_outputs.ordering import SCENARIO_LEVEL, ordered_keys


#: Between a legend and what is below it: the legend of the next row of subplots, or the edge of the picture (inches).
LEGEND_BOTTOM_GAP = 0.05


@lru_cache(maxsize=None)
def _char_width(char: str) -> float:
    """The width in inches of *char* at 10 points."""
    return text_to_path.get_text_width_height_descent(char, FontProperties(size=10), False)[0] / 72


def text_width(text: str, font_size: float = 10) -> float:
    """The width in inches of *text* at *font_size* points."""
    return sum(map(_char_width, text)) * font_size / 10


def estimate_legend_width(labels, title: str = '', base_width: float = 1.5, font_size: float = 10) -> float:
    """The width in inches to reserve for a legend.

    Args:
        labels: List of label strings
        title: Legend title string
        base_width: Minimum width in inches (default: 1.5)
        font_size: Of the labels, in points (the title has 10)
    """
    if not labels:
        return base_width

    max_label_len = max(len(str(label)) for label in labels)
    title_len = len(str(title)) if title else 0

    # A usual character with some room, and the colour key with the padding
    char_width = 0.07
    label_width = max_label_len * char_width
    title_width = title_len * char_width
    estimated_width = max(label_width, title_width, base_width) + 0.8
    # Wide characters (capitals) need more.  The key and the padding are 3.6 times the font size, of the title 0.8 times.
    widest = max(text_width(str(label), font_size) for label in labels) + 3.6 * font_size / 72
    return max(estimated_width, widest, text_width(str(title or '')) + 0.8 * 10 / 72)


def estimate_legend_height(n_entries: int, has_title: bool = True) -> float:
    """Estimate the height in inches needed for a legend.

    Args:
        n_entries: Number of legend entries
        has_title: Whether the legend has a title

    Returns:
        Estimated height in inches
    """
    entry_height = 0.22  # approximate height per entry at 10pt font
    title_height = 0.25 if has_title else 0.0
    padding = 0.15  # top + bottom padding
    return n_entries * entry_height + title_height + padding


def _format_legend_labels(items: list) -> list[str]:
    """Convert legend items (possibly tuples/lists) to display strings.

    Tuples and lists are joined with ' | '; all other items are str()-converted.
    """
    result = []
    for item in items:
        if isinstance(item, (tuple, list)):
            result.append(' | '.join(str(v) for v in item))
        else:
            result.append(str(item))
    return result


def legends_shown(entries: Sequence[Collection], legend_position: str, n_cols: int) -> list[bool]:
    """Which subplots of a figure of *n_cols* columns have a legend beside them.  *entries*: what the legend of each subplot
    says; two that are equal say the same.

    'all'    → every subplot.
    'right'  → the last subplot of each row, and every other one whose legend would differ from that of the subplot to its
    right, so that no line or bar stands without a legend or beside that of others.
    'shared' → none (the caller draws one figure-level legend separately).
    """
    if legend_position != 'right':
        return [legend_position == 'all'] * len(entries)
    return [bool(entry) and (_last_in_row(i, n_cols, len(entries)) or entry != entries[i + 1])
            for i, entry in enumerate(entries)]


def _last_in_row(idx: int, n_cols: int, n_subs: int) -> bool:
    return idx % n_cols == n_cols - 1 or idx == n_subs - 1


def legend_room(files: Iterable[Sequence[Collection]], legend_position: str, n_cols: int) -> str:
    """The legend position that the layout makes room for in every file of a plot, so that the files have the same margins:
    'all' (beside every column) when a subplot left of another has a legend, else *legend_position*.  *files*: the entries
    of the subplots of each file (:func:`legends_shown`)."""
    if legend_position == 'right':
        for entries in files:
            cols = max(min(n_cols, len(entries)), 1)
            if any(shown and not _last_in_row(i, cols, len(entries))
                   for i, shown in enumerate(legends_shown(entries, legend_position, cols))):
                return 'all'
    return legend_position


def stack_legend_order(outward: Iterable[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """The legend entries ``(label, negative)`` of a stack in the order they appear on it: the positive items from the top
    down, then the negative ones from zero down.

    *outward*: ``(label, negative)`` of the parts of the stack in drawing order, the one nearest zero first on either side.
    An item with a part on both sides has one entry, on the positive side."""
    parts = list(outward)
    entries: dict[str, bool] = {}
    for label, negative in [*reversed([p for p in parts if not p[1]]), *(p for p in parts if p[1])]:
        entries.setdefault(label, negative)
    return list(entries.items())


def stacked_bar_legend_order(outward: Iterable[tuple[str, bool]], horizontal: bool) -> list[tuple[str, bool]]:
    """:func:`stack_legend_order` of stacked bars, read as the bars are: a vertical bar from the top down, a *horizontal*
    one from left to right, so from the outermost negative item to zero and on to the outermost positive one."""
    entries = stack_legend_order(outward)
    return entries[::-1] if horizontal else entries


def build_shared_color_map(
    labels: list[str],
    *,
    color_template: dict | None = None,
    category: str | None = None,
    entity_class: str | None = None,
    scenario: bool = False,
) -> dict[str, tuple]:
    """Assign consistent colors to a list of labels.

    Template-matched labels (via ``color_template`` + ``category`` /
    ``entity_class``) get their explicit color and do **not** consume a
    palette slot.  Remaining labels get tab10/tab20 colors assigned in
    input order, so e.g. the first un-templated label always gets
    ``tab10[0]`` regardless of how many template matches preceded it.

    With no template (the default), this is byte-identical to the
    previous palette-only behaviour: the palette is picked based on the
    total label count — tab10 when ≤10, tab20 otherwise — and labels are
    assigned in input order, cycling if the palette is exhausted.

    A composite category (``nodegroup_flows``) instead gives every flow a color clearly different from the others
    in the plot (:func:`assign_distinct_colors`): the map spans all subplots of the plot, so a flow has one color
    in every subplot.
    """
    from flextool.plot_outputs.color_template import (
        composite_color_keys, is_composite_category, resolve_label_color,
    )

    if not entity_class and not scenario and is_composite_category(category):
        # Labels from several entity classes and the group's own terms share one plot: each class's colors were
        # picked on their own, so they repeat across classes.  Every flow gets a color of its own.
        keyed = composite_color_keys(labels, color_template or {}, category)
        by_key = assign_distinct_colors(keyed)
        return {label: by_key[key] for label, (key, _, _) in zip(labels, keyed)}

    n = len(labels)

    # First pass: resolve template colors for each label.  None means
    # "fall back to palette".
    template_colors: list[tuple | None] = [None] * n
    palette_needed = n
    if color_template and (category or entity_class or scenario):
        for i, label in enumerate(labels):
            c = resolve_label_color(
                label, color_template, category=category,
                entity_class=entity_class, scenario=scenario,
            )
            if c is not None:
                template_colors[i] = c
                palette_needed -= 1

    # Pick the palette based on how many palette slots we actually need.
    # For the zero-template case, palette_needed == n, so the behaviour
    # matches the pre-refactor code exactly.
    if palette_needed <= 10:
        cmap_colors = plt.colormaps['tab10'].colors
    else:
        cmap_colors = plt.colormaps['tab20'].colors

    result: dict[str, tuple] = {}
    palette_idx = 0
    for i, label in enumerate(labels):
        tc = template_colors[i]
        if tc is not None:
            result[label] = tc
            continue
        result[label] = cmap_colors[palette_idx % len(cmap_colors)]
        palette_idx += 1
    return result


#: The first member of the levels grouped with a scenario: the scenario's colour times this (darker).
SCENARIO_SHADE_DARK = 0.7
#: The last member: the scenario's colour this far towards white (lighter).
SCENARIO_SHADE_LIGHT = 0.6


def _scenario_shades(base: tuple, n: int) -> list[tuple]:
    """*n* shades of *base*, linearly from dark (``base`` × :data:`SCENARIO_SHADE_DARK`) to light (``base`` +
    (1 − ``base``) × :data:`SCENARIO_SHADE_LIGHT`); one member keeps *base*."""
    if n <= 1:
        return [tuple(base)]
    dark = [c * SCENARIO_SHADE_DARK for c in base]
    light = [c + (1 - c) * SCENARIO_SHADE_LIGHT for c in base]
    return [tuple(d + (lt - d) * i / (n - 1) for d, lt in zip(dark, light)) for i in range(n)]


def item_color_map(labels: list[str], item_levels: Sequence[str], category: str | None, entity_class: str | None,
                   template: dict) -> dict[str, tuple]:
    """The colour of each of *labels*, the names of the lines, stack parts or bars over *item_levels* (in the order of the
    ordering rule), in legend order: those that the *category* or *entity_class* of the plot lists, then the others.
    Items that are the scenarios take the scenarios' colours."""
    from flextool.plot_outputs.color_template import order_labels_by_template

    scenario = list(item_levels) == [SCENARIO_LEVEL]
    hints = {'category': None if scenario else category, 'entity_class': None if scenario else entity_class,
             'scenario': scenario}
    return build_shared_color_map(order_labels_by_template(labels, template, **hints), color_template=template, **hints)


def bar_legend_color_map(
    items: Iterable[tuple[str, ...]], item_levels: list[str], orders: Mapping[str, Sequence[str]], legend_position: str, *,
    color_template: dict, category: str | None, entity_class: str | None,
) -> dict[str, tuple] | None:
    """The colour of each of *items* (label tuples over *item_levels*) of a grouped- or stacked-bar chart in legend order,
    or ``None`` when the plot colours each subplot on its own (no shared legend, colour category, entity class or
    scenario in the legend; or no items).  *orders*: the labels of each level in the order of the ordering rule.

    The scenario with other levels (e.g. ``scenario | period``): each scenario its colour, the members of the other levels
    (over all scenarios) shaded from dark (first) to light (last) (:func:`_scenario_shades`): a period has the same shade
    in every scenario.  Otherwise as :func:`item_color_map`.
    """
    from flextool.plot_outputs.color_template import order_labels_by_template

    if not item_levels or not (legend_position == 'shared' or category or entity_class or SCENARIO_LEVEL in item_levels):
        return None
    items = ordered_keys(items, item_levels, orders)
    if SCENARIO_LEVEL not in item_levels or len(item_levels) == 1:
        return item_color_map(_format_legend_labels(items), item_levels, category, entity_class, color_template)
    k = item_levels.index(SCENARIO_LEVEL)

    def rest(item: tuple) -> tuple:
        return item[:k] + item[k + 1:]

    others = ordered_keys(map(rest, items), item_levels[:k] + item_levels[k + 1:], orders)
    shade_of = {other: i for i, other in enumerate(others)}
    scenarios = order_labels_by_template(distinct(item[k] for item in items), color_template, scenario=True)
    base = build_shared_color_map(scenarios, color_template=color_template, scenario=True)
    result = {}
    for scenario in scenarios:
        shades = _scenario_shades(base[scenario], len(others))
        for item in items:
            if item[k] == scenario:
                result[_format_legend_labels([item])[0]] = shades[shade_of[rest(item)]]
    return result


# Two colors closer than this (CIE76 colour difference in CIELAB) read as one in a stacked plot.  tab20's closest
# pair is 16.6 apart; a light green inflow (#7dd87a) and tab20's light green (#98df8a) are 9 apart.
MIN_COLOR_DIFFERENCE = 12.0


def distinct_palette() -> list[tuple]:
    """The candidate colors of :func:`assign_distinct_colors`, in the order they are tried: tab10 (tab20's strong
    half), tab20's light half, tab20b, tab20c."""
    tab20 = list(plt.colormaps['tab20'].colors)
    return (tab20[0::2] + tab20[1::2] + list(plt.colormaps['tab20b'].colors)
            + list(plt.colormaps['tab20c'].colors))


def _lab(rgb) -> tuple[float, float, float]:
    """CIELAB (D65) of an sRGB color given in 0..1."""
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(float(c)) for c in rgb[:3])
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t: float) -> float:
        return t ** (1 / 3) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def color_difference(a, b) -> float:
    """CIE76 difference of two colors (anything ``matplotlib.colors.to_rgb`` reads)."""
    from matplotlib.colors import to_rgb

    return _lab_difference(_lab(to_rgb(a)), _lab(to_rgb(b)))


def _lab_difference(la: tuple[float, float, float], lb: tuple[float, float, float]) -> float:
    """:func:`color_difference` of two colors in CIELAB."""
    return sum((p - q) ** 2 for p, q in zip(la, lb)) ** 0.5


def assign_distinct_colors(keyed: list[tuple[object, object, bool]]) -> dict[object, tuple]:
    """One color per key, no two keys within :data:`MIN_COLOR_DIFFERENCE` of each other while the palette lasts.

    *keyed* lists ``(key, preferred color or None, fixed)`` in priority order (a key listed again adds nothing).
    Preferred colors are kept in two passes — the *fixed* ones, then the others, each in list order — unless
    too close to a color already kept; every remaining key takes the first color of :func:`distinct_palette` that is far enough
    from all colors given so far (when none is, the one farthest from them).  The result depends only on *keyed*,
    so the same keys in the same order always get the same colors.
    """
    from matplotlib.colors import to_rgb

    order: list[object] = []
    preferred: dict[object, object] = {}
    fixed: dict[object, bool] = {}
    for key, color, is_fixed in keyed:
        if key in preferred:
            continue
        order.append(key)
        preferred[key] = color
        fixed[key] = is_fixed

    result: dict[object, tuple] = {}
    taken: list[tuple] = []             # the colors given so far, in CIELAB

    for want_fixed in (True, False):
        for key in order:
            color = preferred[key]
            if key in result or color is None or fixed[key] != want_fixed:
                continue
            rgb = tuple(to_rgb(color))
            lab = _lab(rgb)
            if all(_lab_difference(lab, t) >= MIN_COLOR_DIFFERENCE for t in taken):
                result[key] = rgb
                taken.append(lab)
    palette = {tuple(color): _lab(color) for color in distinct_palette()}
    # The difference of each palette color to the nearest color given so far.
    nearest = {color: min((_lab_difference(lab, t) for t in taken), default=math.inf) for color, lab in palette.items()}
    for key in order:
        if key in result:
            continue
        pick = next((color for color in palette if nearest[color] >= MIN_COLOR_DIFFERENCE), None)
        if pick is None:
            pick = max(palette, key=nearest.__getitem__)
        result[key] = pick
        for color, lab in palette.items():
            nearest[color] = min(nearest[color], _lab_difference(lab, palette[pick]))
    return result
