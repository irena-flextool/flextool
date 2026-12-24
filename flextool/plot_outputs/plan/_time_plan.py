"""The plans of a time chart (lines or stack): :func:`time_member_plans`, one :class:`PlotPlan` per file member."""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl

from flextool.plot_outputs.axis_helpers import _normalize_axis_bounds
from flextool.plot_outputs.color_template import load_color_template, order_labels_by_template
from flextool.plot_outputs.config import PlotConfig, default_axis_label_for
from flextool.plot_outputs.dimension_rules import RuledTable, apply_dimension_rules, file_period, with_timeline_gaps
from flextool.plot_outputs.legend_helpers import build_shared_color_map
from flextool.plot_outputs.long_table import LongTable, distinct
from flextool.plot_outputs.ordering import SCENARIO_LEVEL, ordered_keys
from flextool.plot_outputs.plan._model import LevelOrder, PlotPlan, Subplot, _add_y_buffer, _plan_axis_labels
from flextool.plot_outputs.plot_lines import SubplotData, _compute_line_layout, item_label
from flextool.plot_outputs.unit_labels import AxisLabeler

#: The width of the drawing area of a time chart, in inches.
_DRAWING_WIDTH = 6
_DEFAULT_MAX_ITEMS = 10


def time_chunked(cfg: PlotConfig) -> bool:
    """True when the plot averages its time rows ('i') over chunks of ``time_average_duration`` steps (the
    weekly 'w' variants).  Their stacks are drawn as bars, one per chunk (an area over a block of one chunk would
    have no width)."""
    dims = cfg.map_dimensions_for_plots
    return bool(cfg.time_average_duration) and len(dims) >= 2 and 'i' in (dims[1] or '')


def timeline_gap_rows(cfg: PlotConfig) -> int:
    """The number of empty rows put before each timeline break of the plot (:func:`with_timeline_gaps`).

    A chunk-averaged plot (:func:`time_chunked`) gets one: its chunks restart at every break, so one empty row
    keeps a line from joining two time blocks and leaves one bar's width between their bars.  Other time plots
    get three.
    """
    return 1 if time_chunked(cfg) else 3


def plot_title(name: str, summed: Collection[str], averaged: Collection[str]) -> str:
    """The title of the plot *name* whose rules summed and averaged these levels."""
    for levels, what in ((summed, 'summed'), (averaged, 'averaged')):
        if levels:
            name = f"""{name} ('{"', '".join(str(d) for d in levels)}' {what})"""
    return name


def time_member_plans(
    table: LongTable, cfg: PlotConfig, plot_name: str, *, breaks: Collection[tuple[str, str]] = (),
    period_weights: pl.DataFrame | None = None, color_path: Path | None = None, result_key: str | None = None,
    unit_ctx=None,
) -> list[tuple[str | None, PlotPlan]] | None:
    """``(file member name, plan)`` of every file member of the time chart *cfg* of the result *table* ('f' rule; one
    ``(None, plan)`` without it), over the full timeline.  Members without data have no plan; ``None`` when the result
    has nothing to plot with *cfg*.  Without a ``ylabel`` the value axis shows the unit of the result table.

    *breaks* and *period_weights* as in :func:`~flextool.plot_outputs.dimension_rules.apply_dimension_rules`; *result_key*
    and *unit_ctx* fill the unit tokens of the axis labels per subplot.
    """
    template = load_color_template(color_path)
    ruled = apply_dimension_rules(table, cfg, period_weights, breaks, template)
    if ruled is not None and cfg.skip_data_with_only_zeroes:
        ruled = _with_values(ruled)
        if not ruled.series:
            return None
    if ruled is None:
        return None
    if cfg.ylabel is None and result_key:
        cfg = replace(cfg, ylabel=default_axis_label_for(result_key))
    if cfg.multiply_by is not None:
        ruled = replace(ruled, values=ruled.values * cfg.multiply_by)
    title = plot_title(plot_name, ruled.summed, ruled.averaged)
    labeler = AxisLabeler.build(result_key, unit_ctx, lambda: table.labels, cfg)
    bounds = _shared_bounds(ruled, _normalize_axis_bounds(cfg.axis_bounds), cfg.always_include_zero_in_axis)

    # An item has one colour in the whole plot, so also in all its files.
    at_item = _item_positions(ruled)
    item_levels = [ruled.series_levels[i] for i in at_item]
    colors = (legend_colors(ruled.ordered_keys(at_item), item_levels, cfg.color_category, cfg.color_entity_class, template)
              if _has_legend_colors(cfg, item_levels) else None)

    at_file = ruled.levels_with('f')
    members = ruled.keys(at_file)
    plans = []
    for member in ruled.ordered_keys(at_file) if at_file else [()]:
        part = ruled.taking([i for i, m in enumerate(members) if m == member]) if at_file else ruled
        if not part.series:
            continue
        part = with_timeline_gaps(part, breaks, timeline_gap_rows(cfg), file_period(ruled, at_file, member))
        name = '_'.join(member) if at_file else None
        own_labeler = labeler and labeler.for_file_member(member, [ruled.series_levels[i] for i in at_file])
        plans.append((name, _time_plan(part, f'{title} \u2014 {name}' if at_file else title, cfg, bounds, colors,
                                       own_labeler)))
    return plans


def _item_positions(ruled: RuledTable) -> list[int]:
    """The series levels the items are drawn by: the stack parts, or without them the lines."""
    return ruled.levels_with('s') or ruled.levels_with('l')


def _with_values(ruled: RuledTable) -> RuledTable:
    """*ruled* without the series that are zero or empty at every step (solver noise is exactly 0 in the results)."""
    return ruled.taking(np.flatnonzero((np.abs(ruled.values) > 0).any(axis=0)).tolist())


def _stacked(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(the top of the positive stack, the bottom of the negative one)`` of the columns of *values*, per row."""
    return np.nansum(np.clip(values, 0, None), axis=1), np.nansum(np.clip(values, None, 0), axis=1)


def _shared_bounds(ruled: RuledTable, axis_bounds, include_zero: bool):
    """*axis_bounds* with 'shared' resolved to the one range that holds every subplot: of the series, or of the stacks (the
    series that differ only in their stack part)."""
    if axis_bounds != 'shared':
        return axis_bounds
    if not ruled.values.size or np.isnan(ruled.values).all():
        return None
    if at_stack := ruled.levels_with('s'):
        others = [i for i in range(len(ruled.series_levels)) if i not in at_stack]
        keys = ruled.keys(others)
        sides = [_stacked(ruled.values[:, [i for i, k in enumerate(keys) if k == key]]) for key in distinct(keys)]
        lo, hi = min(float(neg.min()) for _, neg in sides), max(float(pos.max()) for pos, _ in sides)
    else:
        lo, hi = float(np.nanmin(ruled.values)), float(np.nanmax(ruled.values))
    return [(min(lo, 0.0), max(hi, 0.0)) if include_zero else (lo, hi)]


# ---------------------------------------------------------------------------
#  The plan of one file member
# ---------------------------------------------------------------------------

def _magnitude_label(magnitude: int | None) -> str:
    """The name of a magnitude bucket: ``10–100`` for 1, ``0–1`` for ``None`` (every value below 1)."""
    if magnitude is None:
        return '0\u20131'
    return f'{10 ** magnitude:,.0f}\u2013{10 ** (magnitude + 1):,.0f}'


def _by_magnitude(items: list[tuple], largest: dict[tuple, float]) -> dict[int | None, list[tuple]]:
    """*items* grouped by the order of magnitude of their largest absolute value, the smallest magnitude first."""
    buckets: dict[int | None, list[tuple]] = {}
    for item in items:
        size = largest[item]
        magnitude = math.floor(math.log10(size)) if math.isfinite(size) and size >= 1.0 else None
        buckets.setdefault(magnitude, []).append(item)
    return dict(sorted(buckets.items(), key=lambda b: -1 if b[0] is None else b[0]))


def _subplot_parts(title: str | None, items: list[tuple], max_items: int, largest: dict[tuple, float] | None,
                   ) -> list[tuple[str | None, list[tuple]]]:
    """``(title, items)`` of the subplots that show *items*: at most *max_items* in each, and with *largest* (the largest
    absolute value of each item) one magnitude per subplot.  The parts of a subplot *title* are ``title_1``, ``title_2``; of
    one without a title ``1/2``, ``2/2``."""
    out = []
    if largest is not None:
        for magnitude, members in _by_magnitude(items, largest).items():
            name = _magnitude_label(magnitude)
            chunks = _chunks(members, max_items)
            for n, chunk in enumerate(chunks, start=1):
                text = f'({name}, {n}/{len(chunks)})' if len(chunks) > 1 else f'({name})'
                out.append((f'{title} {text}' if title else text, chunk))
        return out
    chunks = _chunks(items, max_items)
    if len(chunks) == 1:
        return [(title, items)]
    return [(f'{title}_{n}' if title else f'{n}/{len(chunks)}', chunk) for n, chunk in enumerate(chunks, start=1)]


def _chunks(items: list, size: int) -> list[list]:
    """*items* in lists of at most *size* (0: no limit)."""
    return [items[i:i + size] for i in range(0, len(items), size)] if size and items else [items]


def _summed_columns(values: np.ndarray) -> np.ndarray:
    """The sum of the columns of *values* per row, empty where every cell is empty."""
    if values.shape[1] == 1:
        return values[:, 0]
    return np.where(np.isnan(values).all(axis=1), np.nan, np.nansum(values, axis=1))


def _y_range(values: np.ndarray, stacked: bool, include_zero: bool) -> tuple[float, float]:
    """The value axis range of a subplot over the whole timeline: its values, or its stacks (positive values add up
    upward, negative ones downward)."""
    lo, hi = 0.0, 0.0
    if values.size and not np.isnan(values).all():
        if stacked:
            pos, neg = _stacked(values)
            lo, hi = float(neg.min()), float(pos.max())
        else:
            lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    return _add_y_buffer(min(lo, 0.0), max(hi, 0.0)) if include_zero else _add_y_buffer(lo, hi)


def _has_legend_colors(cfg: PlotConfig, item_levels: list[str]) -> bool:
    """Whether an item has one colour in the whole plot; without it each subplot colours its items on its own."""
    return bool(item_levels) and bool(cfg.legend == 'shared' or cfg.color_category or cfg.color_entity_class
                                      or item_levels == [SCENARIO_LEVEL])


def legend_colors(items: list[tuple], item_levels: list[str], category: str | None, entity_class: str | None,
                  template: dict) -> dict[str, tuple]:
    """The colour of each of *items* (over *item_levels*, in the order of the ordering rule) in legend order: the labels
    that the *category* or *entity_class* of the plot lists, then the others.  Lines or stack parts that are the scenarios
    take the scenarios' colours."""
    scenario = item_levels == [SCENARIO_LEVEL]
    hints = {'category': None if scenario else category, 'entity_class': None if scenario else entity_class,
             'scenario': scenario}
    labels = order_labels_by_template([item_label(item) for item in items], template, **hints)
    return build_shared_color_map(labels, color_template=template, **hints)


def items_in_order(plan: PlotPlan) -> list[tuple]:
    """The items (lines or stack parts) of all subplots of the time chart *plan* in the order of the ordering rule."""
    return ordered_keys(map(tuple, plan.series), plan.item_level_names,
                        {level: order.labels for level, order in plan.level_orders.items()})


def _time_plan(ruled: RuledTable, title: str, cfg: PlotConfig, axis_bounds, colors: dict | None,
               axis_units: AxisLabeler | None) -> PlotPlan:
    """The plan of *ruled* (the series of one file member).  *colors*: the colours of all items of the plot in legend order;
    the plan's legend has those of its own items.  *axis_units* fills the unit tokens of the labels per subplot;
    without it they are filled for MWh nodes."""
    at_sub, at_stack, at_item = ruled.levels_with('u'), ruled.levels_with('s'), _item_positions(ruled)
    subplot_levels = [ruled.series_levels[i] for i in at_sub]
    item_levels = [ruled.series_levels[i] for i in at_item]
    max_items = cfg.max_items_per_plot if cfg.max_items_per_plot is not None else _DEFAULT_MAX_ITEMS

    # (title, subplot value, {item: its columns in ruled}); the columns of an item differ in levels nothing is drawn by
    parts: list[tuple[str | None, tuple, dict[tuple, list[int]]]] = []
    columns: dict[tuple, dict[tuple, list[int]]] = {}
    for i, (sub, item) in enumerate(zip(ruled.keys(at_sub), ruled.keys(at_item), strict=True)):
        columns.setdefault(sub, {}).setdefault(item, []).append(i)
    all_items = ruled.ordered_keys(at_item)
    own_labels = {item_label(item) for item in all_items}
    for sub in ruled.ordered_keys(at_sub, cfg.subplot_order or ()):
        of_item = {item: columns[sub][item] for item in all_items if item in columns[sub]}
        largest = None
        if cfg.subplots_by_magnitudes and not at_stack:
            largest = {item: float(np.nanmax(np.abs(ruled.values[:, at]))) for item, at in of_item.items()}
        for name, items in _subplot_parts(' | '.join(sub) if at_sub else None, list(of_item), max_items, largest):
            parts.append((name, sub, {item: of_item[item] for item in items}))

    # What is drawn: an item is the sum of its columns.
    drawn = [SubplotData(name, list(of_item), np.column_stack([_summed_columns(ruled.values[:, at])
                                                               for at in of_item.values()]))
             for name, _, of_item in parts]
    held_columns = [[c for at in of_item.values() for c in at] for _, _, of_item in parts]
    layout = _compute_line_layout(drawn, cfg.legend, _DRAWING_WIDTH, cfg.base_length, cfg.axis_tick_format)
    y_ranges = [_y_range(sub.values, bool(at_stack), cfg.always_include_zero_in_axis) for sub in drawn]

    frame, series, subplots = _plan_data(ruled.rows, drawn, [sub for _, sub, _ in parts])
    file_batches = _chunks(list(range(len(subplots))), cfg.max_subplots_per_file)

    def held(i: int) -> dict[str, list[str]]:
        labels = {level: distinct(ruled.series[c][k] for c in held_columns[i])
                  for k, level in enumerate(ruled.series_levels) if k not in at_sub}
        return labels | {level: distinct(ruled.rows.get_column(level)) for level in ruled.rows.columns}

    return PlotPlan(
        chart_type='stack' if at_stack else 'lines',
        plot_name=title,
        total_file_count=len(file_batches),
        file_batches=file_batches,
        frame=frame,
        row_levels=ruled.rows.columns,
        series=series,
        subplot_levels=subplot_levels,
        subplots=subplots,
        shared_color_map=colors and {label: color for label, color in colors.items() if label in own_labels},
        level_orders={level: LevelOrder(ruled.kinds[level], ruled.orders[level])
                      for level in [*subplot_levels, *item_levels]},
        color_category=cfg.color_category,
        color_entity_class=cfg.color_entity_class,
        axis_bounds=axis_bounds,
        layout_type='line',
        layout_params=asdict(layout),
        item_level_names=item_levels,
        subplots_per_row=cfg.subplots_per_row,
        legend_position=cfg.legend,
        **_plan_axis_labels(cfg, axis_units, held, [dict(zip(subplot_levels, sub.values)) for sub in subplots],
                            file_batches),
        axis_tick_format=cfg.axis_tick_format,
        always_include_zero_in_axis=cfg.always_include_zero_in_axis,
        subplot_y_ranges=y_ranges,
        time_bars=bool(at_stack) and time_chunked(cfg),
        fixed_layout=cfg.fixed_layout,
    )


def _plan_data(rows: pl.DataFrame, drawn: list[SubplotData], values: list[tuple[str, ...]],
               ) -> tuple[pl.DataFrame, list[list[str]], list[Subplot]]:
    """The ``frame``, ``series`` and ``subplots`` of a plan with the row labels *rows* and the subplots *drawn*, whose labels
    on the subplot levels are *values*: one series per item of each subplot, subplot after subplot."""
    frame = [column.alias(f'r{i}') for i, column in enumerate(rows.iter_columns())]
    series: list[list[str]] = []
    subplots = []
    for sub, value in zip(drawn, values, strict=True):
        subplots.append(Subplot(sub.title, list(value), list(range(len(series), len(series) + len(sub.items)))))
        for item, column in zip(sub.items, sub.values.T, strict=True):
            frame.append(pl.Series(f's{len(series)}', column, dtype=pl.Float64))
            series.append(list(item))
    return pl.DataFrame(frame).with_columns(pl.col(pl.Float64).fill_nan(None)), series, subplots
