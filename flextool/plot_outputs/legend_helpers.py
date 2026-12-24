"""Legend sizing, positioning, and label formatting utilities."""
from __future__ import annotations

from collections.abc import Iterable

import matplotlib.pyplot as plt
import pandas as pd


def estimate_legend_width(labels, title: str = '', base_width: float = 1.5) -> float:
    """Estimate the width in inches needed for a legend based on label content.

    Args:
        labels: List of label strings
        title: Legend title string
        base_width: Minimum width in inches (default: 1.5)

    Returns:
        Estimated width in inches
    """
    if not labels:
        return base_width

    max_label_len = max(len(str(label)) for label in labels)
    title_len = len(str(title)) if title else 0

    # ~0.09 inches per character + base padding (accounts for typical 8-10pt font)
    char_width = 0.07
    label_width = max_label_len * char_width
    title_width = title_len * char_width

    estimated_width = max(label_width, title_width, base_width) + 0.8
    return estimated_width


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


def _should_show_legend(
    legend_position: str,
    idx: int,
    n_cols: int,
    n_subs: int,
) -> bool:
    """Return True if the legend should be shown on subplot idx.

    'all'    → show on every subplot.
    'right'  → show only on the rightmost column or the last subplot.
    'shared' → never (the caller renders one figure-level legend separately).
    """
    if legend_position == 'shared':
        return False
    if legend_position == 'all':
        return True
    if legend_position == 'right':
        col = idx % n_cols
        if col == n_cols - 1 or idx == n_subs - 1:
            return True
    return False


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


def bar_legend_color_map(
    effective_plots, grouped_bar_level_names: list, stack_level_names: list, legend_position: str, *,
    color_template: dict | None, category: str | None, entity_class: str | None, columns: pd.Index | None = None,
) -> dict | None:
    """The colour of each legend item of a grouped- or stacked-bar plot over all its subplots (*effective_plots*,
    ``(title, frame)``), or ``None`` when the plot colours each subplot on its own (no shared legend, colour category,
    entity class or scenario in the legend; or neither grouped nor stacked bars).  The grouped levels are coloured
    when there are any, else the stacked levels.

    * The scenario as the only coloured level: the ``scenarios`` colours of the plot settings.
    * The scenario with other grouped levels (e.g. ``scenario | period``): each scenario its colour, the members of
      the other levels (over all scenarios, in the order of the levels of *columns*, the plot's whole frame) shaded
      from dark (first) to light (last) (:func:`_scenario_shades`): a period has the same shade in every scenario.
    * Otherwise the colour category / entity class, then the palette (:func:`build_shared_color_map`).
    """
    from flextool.plot_outputs.color_template import order_labels_by_template

    names = list(grouped_bar_level_names or stack_level_names or [])
    with_scenario = 'scenario' in [str(n) for n in names]
    if not names or not (legend_position == 'shared' or category or entity_class or with_scenario):
        return None
    items: list = []
    for _, df_sub in effective_plots:
        multi = isinstance(df_sub.columns, pd.MultiIndex)
        if len(names) == 1:
            values = (df_sub.columns.get_level_values(names[0]) if multi else df_sub.columns).unique().tolist()
        else:
            values = [tuple(row) for row in df_sub.columns.to_frame()[names].drop_duplicates().values]
        items.extend(v for v in values if v not in items)
    template = color_template or {}
    if with_scenario and len(names) > 1:
        k = [str(n) for n in names].index('scenario')
        scenarios = order_labels_by_template(sorted({str(item[k]) for item in items}), template,
                                             scenario=True)
        base = build_shared_color_map(scenarios, color_template=template, scenario=True)
        # A level's order is that of the frame's index level, which keeps the values of the columns left out
        # (all-zero columns of one scenario): a period keeps its shade whatever columns that scenario has.
        rank: list[dict] = []
        for name in names:
            values: list = []
            if isinstance(columns, pd.MultiIndex) and name in columns.names:
                values = list(columns.levels[list(columns.names).index(name)])
            rank.append({v: i for i, v in enumerate(values)})
        # The members of the other levels over all scenarios, in order: a member has one shade in every scenario.
        def rest(item):
            return tuple(v for i, v in enumerate(item) if i != k)
        rest_rank = [r for i, r in enumerate(rank) if i != k]
        others = sorted(dict.fromkeys(rest(item) for item in items),
                        key=lambda o: tuple(r.get(v, len(r)) for r, v in zip(rest_rank, o)))
        shade_of = {o: i for i, o in enumerate(others)}
        result: dict = {}
        for scen in scenarios:
            shades = _scenario_shades(base[scen], len(others))
            for item in sorted((item for item in items if str(item[k]) == scen), key=lambda item: shade_of[rest(item)]):
                result[_format_legend_labels([item])[0]] = shades[shade_of[rest(item)]]
        return result
    cat = None if with_scenario else category
    ent = None if with_scenario else entity_class
    # Listed labels first in file order; unlisted appended alphabetically.
    labels = order_labels_by_template(sorted(set(_format_legend_labels(items))), template,
                                      category=cat, entity_class=ent, scenario=with_scenario)
    return build_shared_color_map(labels, color_template=template, category=cat, entity_class=ent,
                                  scenario=with_scenario)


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

    la, lb = _lab(to_rgb(a)), _lab(to_rgb(b))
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
    taken: list[tuple] = []

    def far_enough(color) -> bool:
        return all(color_difference(color, t) >= MIN_COLOR_DIFFERENCE for t in taken)

    for want_fixed in (True, False):
        for key in order:
            color = preferred[key]
            if key in result or color is None or fixed[key] != want_fixed:
                continue
            rgb = tuple(to_rgb(color))
            if far_enough(rgb):
                result[key] = rgb
                taken.append(rgb)
    palette = distinct_palette()
    for key in order:
        if key in result:
            continue
        pick = next((c for c in palette if far_enough(c)), None)
        if pick is None:
            pick = max(palette, key=lambda c: min(color_difference(c, t) for t in taken))
        result[key] = tuple(pick)
        taken.append(tuple(pick))
    return result
