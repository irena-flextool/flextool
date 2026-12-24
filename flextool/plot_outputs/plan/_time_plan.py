"""The plan of a time chart (lines or stack): :func:`_time_plan`."""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
import polars as pl

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.dimension_rules import RuledTable
from flextool.plot_outputs.legend_helpers import item_color_map
from flextool.plot_outputs.long_table import distinct
from flextool.plot_outputs.ordering import SCENARIO_LEVEL, ordered_keys
from flextool.plot_outputs.plan._model import (
    DEFAULT_MAX_ITEMS, LevelOrder, PlotPlan, Subplot, _add_y_buffer, _chunks, _plan_axis_labels, _plan_frame,
    _summed_columns,
)
from flextool.plot_outputs.plot_lines import SubplotData, _compute_line_layout, item_label
from flextool.plot_outputs.unit_labels import AxisLabeler

#: The width of the drawing area of a time chart, in inches.
_DRAWING_WIDTH = 6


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


def _item_positions(ruled: RuledTable) -> list[int]:
    """The series levels the items are drawn by: the stack parts, or without them the lines."""
    return ruled.levels_with('s') or ruled.levels_with('l')


def _stacked(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(the top of the positive stack, the bottom of the negative one)`` of the columns of *values*, per row."""
    return np.nansum(np.clip(values, 0, None), axis=1), np.nansum(np.clip(values, None, 0), axis=1)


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
    """The colour of each of *items* (over *item_levels*, in the order of the ordering rule) in legend order
    (:func:`~flextool.plot_outputs.legend_helpers.item_color_map`)."""
    return item_color_map([item_label(item) for item in items], item_levels, category, entity_class, template)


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
    in_file = [ruled.series_levels[i] for i in ruled.levels_with('f')]
    subplot_levels = [ruled.series_levels[i] for i in at_sub]
    item_levels = [ruled.series_levels[i] for i in at_item]
    max_items = cfg.max_items_per_plot if cfg.max_items_per_plot is not None else DEFAULT_MAX_ITEMS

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
                      for level in [*in_file, *subplot_levels, *item_levels]},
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
    columns: list[np.ndarray] = []
    series: list[list[str]] = []
    subplots = []
    for sub, value in zip(drawn, values, strict=True):
        subplots.append(Subplot(sub.title, list(value), list(range(len(series), len(series) + len(sub.items)))))
        for item, column in zip(sub.items, sub.values.T, strict=True):
            columns.append(column)
            series.append(list(item))
    return _plan_frame(rows, columns), series, subplots
