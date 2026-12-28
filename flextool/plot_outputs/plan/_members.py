"""The plans of one result table with one plot configuration: :func:`member_plans`, one :class:`PlotPlan` per file member.

What time and bar charts share: the dimension rules, the title, the shared value axis, the colours, the split into files."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from flextool.plot_outputs.axis_helpers import _normalize_axis_bounds
from flextool.plot_outputs.color_template import load_color_template
from flextool.plot_outputs.config import PlotConfig, drawn_axis_label_for
from flextool.plot_outputs.dimension_rules import (
    RuledTable, apply_dimension_rules, file_period, is_time_chart, level_letters, with_timeline_gaps,
)
from flextool.plot_outputs.long_table import LongTable, distinct
from flextool.plot_outputs.plan._bar_plan import _bar_plan, bar_colors
from flextool.plot_outputs.plan._model import PlotPlan
from flextool.plot_outputs.plan._time_plan import (
    _has_legend_colors, _item_positions, _stacked, _time_plan, legend_colors, timeline_gap_rows,
)
from flextool.plot_outputs.unit_labels import AxisLabeler


def plot_title(name: str, summed: Collection[str], averaged: Collection[str]) -> str:
    """The title of the plot *name* whose rules summed and averaged these levels."""
    for levels, what in ((summed, 'summed'), (averaged, 'averaged')):
        if levels:
            name = f"""{name} ('{"', '".join(str(d) for d in levels)}' {what})"""
    return name


def member_plans(
    table: LongTable, cfg: PlotConfig, plot_name: str, *, breaks: Collection[tuple[str, str]] = (),
    weights: pl.DataFrame | None = None, color_path: Path | None = None, result_key: str | None = None,
    unit_ctx=None, config_name: str | None = None,
) -> list[tuple[str | None, PlotPlan]] | None:
    """``(file member name, plan)`` of every file member of the plot *cfg* of the result *table* ('f' rule; one
    ``(None, plan)`` without it); a time chart over the full timeline.  Members without data have no plan; ``None`` when the result
    has nothing to plot with *cfg*.  Without a label, the value axis shows the unit of the result table when it is
    that of the drawn values (:func:`~flextool.plot_outputs.config.drawn_axis_label_for`).

    *breaks* and *weights* as in :func:`~flextool.plot_outputs.dimension_rules.apply_dimension_rules`; *result_key*
    and *unit_ctx* fill the unit tokens of the axis labels per subplot; *result_key* and *config_name* name the plot in
    warnings.
    """
    template = load_color_template(color_path)
    where = [part for part in (result_key, config_name and f"configuration '{config_name}'") if part]
    plot = f"'{plot_name}'" + (f" ({', '.join(where)})" if where else "")
    time_chart = is_time_chart(cfg)
    ruled = apply_dimension_rules(table, cfg, weights, breaks, template, plot)
    if ruled is not None and cfg.skip_data_with_only_zeroes:
        ruled = _with_values(ruled, rows=not time_chart)
        if not ruled.series:
            return None
    if ruled is None:
        return None
    value_axis = 'ylabel' if time_chart or cfg.bar_orientation == 'vertical' else 'xlabel'
    if getattr(cfg, value_axis) is None and result_key and cfg.multiply_by is None:
        _, rules = level_letters(cfg, table.row_levels, table.column_levels)
        cfg = replace(cfg, **{value_axis: drawn_axis_label_for(result_key, dict(zip(table.labels.levels, rules)))})
    if cfg.multiply_by is not None:
        ruled = replace(ruled, values=ruled.values * cfg.multiply_by)
    title = plot_title(plot_name, ruled.summed, ruled.averaged)
    labeler = AxisLabeler.build(result_key, unit_ctx, lambda: table.labels, cfg)
    bounds = _shared_bounds(ruled, _normalize_axis_bounds(cfg.axis_bounds), cfg.always_include_zero_in_axis)

    # An item has one colour in the whole plot, so also in all its files.
    colors = None
    if time_chart:
        at_item = _item_positions(ruled)
        item_levels = [ruled.series_levels[i] for i in at_item]
        if _has_legend_colors(cfg, item_levels):
            colors = legend_colors(ruled.ordered_keys(at_item), item_levels, cfg.color_category, cfg.color_entity_class,
                                   template)
    else:
        color_level, colors = bar_colors(ruled, cfg, template)

    at_file = ruled.levels_with('f')
    members = ruled.keys(at_file)
    plans = []
    for member in ruled.ordered_keys(at_file) if at_file else [()]:
        part = ruled.taking([i for i, m in enumerate(members) if m == member]) if at_file else ruled
        if not part.series:
            continue
        if cfg.skip_data_with_only_zeroes and not time_chart:
            part = _with_values(part, rows=True)
        name = '_'.join(member) if at_file else None
        own_title = f'{title} \u2014 {name}' if at_file else title
        own_labeler = labeler and labeler.for_file_member(member, [ruled.series_levels[i] for i in at_file])
        if time_chart:
            part = with_timeline_gaps(part, breaks, timeline_gap_rows(cfg), file_period(ruled, at_file, member))
            plan = _time_plan(part, own_title, cfg, bounds, colors, own_labeler)
        else:
            plan = _bar_plan(part, own_title, cfg, bounds, color_level, colors, own_labeler)
        plan.left_out = [[why, list(scenarios)] for why, scenarios in table.left_out]
        plans.append((name, plan))
    return plans


def _with_values(ruled: RuledTable, *, rows: bool) -> RuledTable:
    """*ruled* without the series that are zero or empty throughout (solver noise is exactly 0 in the results), and with
    *rows* also without such rows."""
    filled = np.abs(ruled.values) > 0
    ruled = ruled.taking(np.flatnonzero(filled.any(axis=0)).tolist())
    return ruled.with_rows(filled.any(axis=1)) if rows else ruled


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
