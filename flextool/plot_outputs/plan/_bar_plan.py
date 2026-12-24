"""The plan of a bar chart: :func:`_bar_plan`, with the colour level of simple bars (:func:`resolve_color_bar_level`,
:func:`simple_bar_colors`)."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from flextool.plot_outputs.color_template import order_labels_by_template
from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.dimension_rules import RuledTable
from flextool.plot_outputs.legend_helpers import _format_legend_labels, bar_legend_color_map, build_shared_color_map
from flextool.plot_outputs.long_table import distinct
from flextool.plot_outputs.plan._model import (
    DEFAULT_MAX_ITEMS, LevelOrder, PlotPlan, Subplot, _chunks, _plan_axis_labels, _plan_frame,
)
from flextool.plot_outputs.plot_bars import BarSubplot, _compute_bar_layout
from flextool.plot_outputs.subplot_helpers import batch_bar_subplots
from flextool.plot_outputs.unit_labels import AxisLabeler


# Engine-internal map from a column/index level NAME (set by the output
# processing, see ``flextool/process_outputs/*.py`` ``.columns.names = [...]``)
# to the entity class(es) that level can carry. Some levels are *mixed*: a
# ``process`` is a unit or a connection, and a ``group`` is a nodeGroup or a
# flowGroup (the entity-class split keyed them apart). This is the inverse of
# the masking the engine already owns, so a plot author writes the class hint
# (``color_entity_class: unit`` / ``group``) and never an internal level name.
# A hint that is itself a mixed key (``process`` / ``group``) resolves each
# value against both constituent classes.
_LEVEL_NAME_TO_CLASSES: dict[str, tuple[str, ...]] = {
    'process': ('unit', 'connection'),
    'unit': ('unit',),
    'connection': ('connection',),
    'node': ('node',),
    'source': ('node',),
    'sink': ('node',),
    'group': ('nodeGroup', 'flowGroup'),
    'node_group': ('nodeGroup',),
    'flow_group': ('flowGroup',),
    'nodeGroup': ('nodeGroup',),
    'flowGroup': ('flowGroup',),
    'commodity': ('commodity',),
}


def resolve_color_bar_level(
    level_names: list, entity_class: str | None
) -> str | None:
    """Pick the column/index level that carries ``entity_class`` for a bar.

    Lines / stacked / grouped charts designate their colored level via a
    role char (``l`` / ``s`` / ``g``); a simple bar has none, so given
    ``color_entity_class: unit`` the engine must *find* the level holding
    units. A level matches when its class-set and the hint's class-set
    overlap — so ``unit`` matches the mixed ``process`` level, ``group``
    (= nodeGroup+flowGroup) matches a ``group`` or ``node_group`` level, and
    a literal name match always wins. Returns the first match
    (``process__source__sink`` never reaches plotting, so first-match is a
    safe tiebreak), or ``None`` when nothing matches / no class is set.
    """
    if not entity_class:
        return None
    want = set(_LEVEL_NAME_TO_CLASSES.get(entity_class, (entity_class,)))
    for name in level_names:
        have = set(_LEVEL_NAME_TO_CLASSES.get(name, (name,)))
        if name == entity_class or (want & have):
            return name
    return None


def _multiclass_color_map(
    labels: list, color_template: dict | None, classes: tuple,
) -> dict:
    """Color map for labels that resolve against more than one entity class.

    For a mixed level like ``process`` (each value is *either* a unit or a
    connection), resolve every label against ``classes`` in order — first
    section that lists it wins — and give the rest tab10/tab20 palette
    colors in input order (mirroring ``build_shared_color_map``'s fallback).
    """
    import matplotlib.pyplot as plt
    from flextool.plot_outputs.color_template import resolve_label_color

    template = color_template or {}
    resolved: dict = {}
    palette_needed = 0
    for lbl in labels:
        col = None
        for cls in classes:
            col = resolve_label_color(lbl, template, category=None, entity_class=cls)
            if col is not None:
                break
        resolved[lbl] = col
        if col is None:
            palette_needed += 1
    cmap_colors = (
        plt.colormaps['tab10'].colors if palette_needed <= 10
        else plt.colormaps['tab20'].colors
    )
    out: dict = {}
    pi = 0
    for lbl in labels:
        if resolved[lbl] is not None:
            out[lbl] = resolved[lbl]
        else:
            out[lbl] = cmap_colors[pi % len(cmap_colors)]
            pi += 1
    return out


def simple_bar_colors(labels: list[str], entity_class: str, template: dict) -> dict[str, tuple]:
    """The colour of each of *labels* (in the order of the ordering rule) on the colour level of a simple bar chart, neither
    stacked nor with bars side by side; those that the plot settings list come first.

    *entity_class* may name a mixed level: a ``process`` is a unit or a connection, so each label is looked up as the one,
    then as the other."""
    classes = _LEVEL_NAME_TO_CLASSES.get(entity_class, (entity_class,))
    if len(classes) > 1:
        return _multiclass_color_map(labels, template, classes)
    hints = {'category': None, 'entity_class': classes[0]}
    return build_shared_color_map(order_labels_by_template(labels, template, **hints), color_template=template,
                                  **hints)


def _item_positions(ruled: RuledTable) -> list[int]:
    """The series levels of the bars side by side, or without them of the stack parts."""
    return ruled.levels_with('g') or ruled.levels_with('s')


def bar_colors(ruled: RuledTable, cfg: PlotConfig, template: dict) -> tuple[str | None, dict[str, tuple] | None]:
    """``(colour level, colours)`` of the bar chart *cfg* over all the files of the plot: the colour of each stack part or
    bar side by side in legend order; for simple bars those of the labels on the level that carries the entity class of
    the plot.  ``None`` when each subplot colours its bars on its own, or the bars have one colour."""
    at_item, at_file = _item_positions(ruled), ruled.levels_with('f')
    if at_item:
        return None, bar_legend_color_map(
            ruled.ordered_keys(at_item), [ruled.series_levels[i] for i in at_item], ruled.orders, cfg.legend,
            color_template=template, category=cfg.color_category, entity_class=cfg.color_entity_class)
    in_file = [ruled.series_levels[i] for i in at_file]
    level = resolve_color_bar_level(
        [*ruled.rows.columns, *(level for level in ruled.series_levels if level not in in_file), *in_file],
        cfg.color_entity_class)
    if level is None:
        return None, None
    present = set(_labels_on(ruled, level))
    return level, simple_bar_colors([label for label in ruled.orders[level] if label in present], cfg.color_entity_class,
                                    template)


def _labels_on(ruled: RuledTable, level: str) -> list[str]:
    """The labels of *ruled* on *level*, a level of the bar labels or of the series."""
    if level in ruled.rows.columns:
        return ruled.rows.get_column(level).to_list()
    at = ruled.series_levels.index(level)
    return [key[at] for key in ruled.series]


def _summed_columns(values: np.ndarray) -> np.ndarray:
    """The sum of the columns of *values* per row, empty where every cell is empty."""
    if values.shape[1] == 1:
        return values[:, 0]
    return np.where(np.isnan(values).all(axis=1), np.nan, np.nansum(values, axis=1))


def _bar_parts(title: str | None, rows: list[int], groups: list[tuple], max_items: int, n_groups: int, n_items: int,
               ) -> list[tuple[str | None, list[int], list[tuple]]]:
    """``(title, rows, groups)`` of the subplots that show the bar labels *rows* under each of the outer labels *groups*
    with *n_items* bars side by side at a label: at most *max_items* bars in each (0: no limit).

    A subplot over the limit (counted with the *n_groups* outer labels of the whole file member) is split by the outer
    labels first (titles ``title_1``), then by rows (``title_1``, within a part of the outer labels ``title_1.1``); the bars
    at a label stay together.  The parts of a subplot without a title are ``1/2``, ``2/2``."""
    if not max_items or len(rows) * n_groups * n_items <= max_items:
        return [(title, rows, groups)]
    row_parts = _chunks(rows, max(1, max_items // n_items))
    if n_groups == 1 and len(row_parts) == 1:
        return [(title, rows, groups)]
    parts: list[tuple[str, list[int], list[tuple]]] = []
    group_parts = [groups]
    if n_groups > 1:
        outer_parts = _chunks(distinct(group[0] for group in groups), max(1, max_items // (len(rows) * n_items)))
        group_parts = [[group for group in groups if group[0] in outer] for outer in outer_parts]
    for g, own in enumerate(group_parts, start=1):
        for r, part in enumerate(row_parts, start=1):
            number = str(r) if n_groups == 1 else f'{g}.{r}' if len(row_parts) > 1 else str(g)
            parts.append((number, part, own))
    return [(f'{title}_{number}' if title else f'{n}/{len(parts)}' if len(parts) > 1 else None, part, own)
            for n, (number, part, own) in enumerate(parts, start=1)]


def _bar_plan(ruled: RuledTable, title: str, cfg: PlotConfig, axis_bounds, color_level: str | None,
              colors: dict[str, tuple] | None, axis_units: AxisLabeler | None) -> PlotPlan:
    """The plan of *ruled* (the series of one file member of a bar chart).  *color_level* and *colors* as
    :func:`bar_colors` gives them for the whole plot; the plan has the colours of its own labels.  *axis_units* fills the unit
    tokens of the labels per subplot; without it they are filled for MWh nodes."""
    at_sub, at_group, at_item = ruled.levels_with('u'), ruled.levels_with('e'), _item_positions(ruled)
    stacked = not ruled.levels_with('g')        # also without items: one bar per label
    level_names = ruled.series_levels
    in_file = [level_names[i] for i in ruled.levels_with('f')]
    subplot_levels, group_levels, item_levels = ([level_names[i] for i in at] for at in (at_sub, at_group, at_item))
    max_items = cfg.max_items_per_plot if cfg.max_items_per_plot is not None else DEFAULT_MAX_ITEMS

    # The series that are drawn, {(subplot, outer label, item): its columns in ruled}; the columns of a series differ in
    # levels nothing is drawn by
    columns: dict[tuple[tuple, tuple, tuple], list[int]] = {}
    for i, key in enumerate(zip(ruled.keys(at_sub), ruled.keys(at_group), ruled.keys(at_item), strict=True)):
        columns.setdefault(key, []).append(i)
    subs = ruled.ordered_keys(at_sub, cfg.subplot_order or ())
    groups, items = ruled.ordered_keys(at_group), ruled.ordered_keys(at_item)
    place = [{key: i for i, key in enumerate(keys)} for keys in (subs, groups, items)]
    drawn = sorted(columns, key=lambda key: tuple(rank[part] for rank, part in zip(place, key, strict=True)))
    values = np.column_stack([_summed_columns(ruled.values[:, columns[key]]) for key in drawn])
    at_color = level_names.index(color_level) if color_level in level_names and color_level not in group_levels else None

    subplots: list[Subplot] = []
    drawings: list[BarSubplot] = []
    held_columns: list[list[int]] = []
    row_labels = ruled.rows.rows()
    for sub in subs:
        own = [i for i, key in enumerate(drawn) if key[0] == sub]
        rows = np.flatnonzero(ruled.slots[:, [c for i in own for c in columns[drawn[i]]]].any(axis=1)).tolist()
        if not rows:
            continue
        color_label = None if at_color is None else ruled.series[min(c for i in own for c in columns[drawn[i]])][at_color]
        for name, part, outer in _bar_parts(' | '.join(sub) if at_sub else None, rows, distinct(drawn[i][1] for i in own),
                                            max_items, len(groups), 1 if stacked else len({drawn[i][2] for i in own})):
            series = [i for i in own if drawn[i][1] in outer]
            subplots.append(Subplot(name, list(sub), series, part, color_label))
            drawings.append(BarSubplot.of(name, [row_labels[r] for r in part], [drawn[i][1:] for i in series], items,
                                          values[np.ix_(part, series)], color_label))
            held_columns.append([c for i in series for c in columns[drawn[i]]])

    if colors is not None:
        own_labels = set(_format_legend_labels(items) if color_level is None else _labels_on(ruled, color_level))
        colors = {label: color for label, color in colors.items() if label in own_labels}
    layout = _compute_bar_layout(drawings, item_levels, stacked, cfg.legend, cfg.base_length, axis_bounds)
    file_batches = batch_bar_subplots(
        [len(sub.bars) * len(sub.groups) * (1 if stacked else len(sub.items)) for sub in drawings],
        cfg.subplots_per_row, cfg.max_subplots_per_file or len(drawings),
        cfg.max_items_per_subplot_column if cfg.bar_orientation == 'horizontal' else 0)

    def held(i: int) -> dict[str, list[str]]:
        labels = {level: distinct(ruled.series[c][k] for c in held_columns[i])
                  for k, level in enumerate(level_names) if k not in at_sub}
        return labels | {level: distinct(ruled.rows.get_column(level).gather(subplots[i].rows)) for level in ruled.rows.columns}

    return PlotPlan(
        chart_type='bar',
        plot_name=title,
        total_file_count=len(file_batches),
        file_batches=file_batches,
        frame=_plan_frame(ruled.rows, list(values.T)),
        row_levels=ruled.rows.columns,
        series=[[*group, *item] for _, group, item in drawn],
        subplot_levels=subplot_levels,
        subplots=subplots,
        shared_color_map=colors,
        level_orders={level: LevelOrder(ruled.kinds[level], ruled.orders[level])
                      for level in distinct([*in_file, *ruled.rows.columns, *subplot_levels, *group_levels, *item_levels,
                                             *([color_level] if color_level else [])]) if level in ruled.orders},
        color_category=cfg.color_category,
        color_entity_class=cfg.color_entity_class,
        color_bar_level=color_level,
        axis_bounds=axis_bounds,
        layout_type='bar',
        layout_params=asdict(layout),
        item_level_names=[*group_levels, *item_levels],
        subplots_per_row=cfg.subplots_per_row,
        legend_position=cfg.legend,
        **_plan_axis_labels(cfg, axis_units, held, [dict(zip(subplot_levels, sub.values)) for sub in subplots],
                            file_batches),
        bar_orientation=cfg.bar_orientation,
        axis_tick_format=cfg.axis_tick_format,
        always_include_zero_in_axis=cfg.always_include_zero_in_axis,
        value_label=cfg.value_label,
        base_bar_length=cfg.base_length,
        skip_data_with_only_zeroes=cfg.skip_data_with_only_zeroes,
        fixed_layout=cfg.fixed_layout,
        stack_level_names=item_levels if stacked else [],
        expand_axis_level_names=group_levels,
        grouped_bar_level_names=[] if stacked else item_levels,
    )
