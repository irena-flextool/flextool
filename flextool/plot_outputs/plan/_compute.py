"""Plan computation per result: the file members of a config, ``compute_plot_plans_for_result`` (saved),
``compute_live_plan`` (in memory) and ``rebuild_plan_color_map`` (recolour in place)."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from flextool.plot_outputs.color_template import load_color_template, order_labels_by_template
from flextool.plot_outputs.dimension_rules import is_time_chart
from flextool.plot_outputs.format_helpers import break_pairs
from flextool.plot_outputs.long_table import LongTable
from flextool.plot_outputs.ordering import ordered_labels, settings_labels
from flextool.plot_outputs.plan._bar_plan import _compute_bar_plan
from flextool.plot_outputs.plan._model import PlotPlan, logger, save_plot_plan
from flextool.plot_outputs.plan._time_plan import (
    items_in_order, legend_colors, plot_title as rules_title, time_member_plans,
)
from flextool.plot_outputs.unit_labels import AxisLabeler

if TYPE_CHECKING:
    import pandas as pd

    from flextool.plot_outputs.config import PlotConfig


def _long_form(df: pd.DataFrame, result_key: str | None) -> Callable[[], LongTable]:
    """The long form of *df*, made on the first call (several configurations plot one result)."""
    from flextool.process_outputs._plot_frames import long_table

    return cache(lambda: long_table(df, result_key or "a result"))


def _member_plans(
    df: pd.DataFrame, long: Callable[[], LongTable], cfg: 'PlotConfig', plot_name: str, break_times, period_weights,
    color_path: Path | None, result_key: str | None, unit_ctx,
) -> list[tuple[str | None, PlotPlan]] | None:
    """``(file member name, plan)`` of every file member of *cfg* for the result *df*, ``None`` when there is nothing to
    plot (see :func:`~flextool.plot_outputs.plan._time_plan.time_member_plans`).  A time chart is planned on the result's
    long form *long*, a bar chart on the pandas frame *df*."""
    if not is_time_chart(cfg):
        return _bar_member_plans(df, cfg, plot_name, period_weights, color_path, result_key, unit_ctx)
    from flextool.process_outputs._plot_frames import period_weights as long_weights

    return time_member_plans(
        long(), cfg, plot_name, breaks=break_pairs(break_times), period_weights=long_weights(period_weights), color_path=color_path,
        result_key=result_key, unit_ctx=unit_ctx)


def _bar_member_plans(
    df: pd.DataFrame, cfg: 'PlotConfig', plot_name: str, period_weights, color_path: Path | None,
    result_key: str | None, unit_ctx,
) -> list[tuple[str | None, PlotPlan]] | None:
    """:func:`_member_plans` of a bar chart."""
    from flextool.plot_outputs.axis_helpers import _normalize_axis_bounds
    from flextool.plot_outputs.orchestrator import (
        _apply_dimension_rules, _process_file_member, _resolve_shared_axis_bounds, reattach_file_level_for_color,
    )
    from flextool.process_outputs._plot_frames import table_labels

    dim_result = _apply_dimension_rules(df, cfg, period_weights=period_weights)
    if dim_result is None:
        return None
    df_processed, rules, summed_dims, averaged_dims = dim_result
    if cfg.skip_data_with_only_zeroes and not (df_processed.select_dtypes(include='number').abs() > 0).any(axis=None):
        return None
    plans: list[tuple[str | None, PlotPlan]] = []
    labeler = AxisLabeler.build(result_key, unit_ctx, lambda: table_labels(df), cfg)

    # Identify level roles
    col_rules = rules[df_processed.index.nlevels:]
    grouped_bar_levels = [i for i, c in enumerate(col_rules) if c == 'g']
    stack_levels = [i for i, c in enumerate(col_rules) if c == 's']
    expand_axis_levels = [i for i, c in enumerate(col_rules) if c == 'e']
    subplot_levels = [i for i, c in enumerate(col_rules) if c == 'u']
    file_levels = [i for i, c in enumerate(col_rules) if c == 'f']

    plot_title = rules_title(plot_name, summed_dims, averaged_dims)

    # File members
    if file_levels:
        if len(file_levels) == 1:
            all_file_members = (
                df_processed.columns.get_level_values(file_levels[0]).unique().tolist()
            )
        else:
            fm_df = (
                df_processed.columns.to_frame().iloc[:, file_levels].drop_duplicates()
            )
            all_file_members = [tuple(row) for row in fm_df.values]
    else:
        all_file_members = [None]

    # Resolve shared axis bounds
    axis_bounds = _normalize_axis_bounds(cfg.axis_bounds)
    axis_bounds = _resolve_shared_axis_bounds(
        df_processed, axis_bounds, stack_levels, subplot_levels,
        cfg.always_include_zero_in_axis,
    )

    # Process each file member
    for file_member in all_file_members:
        result = _process_file_member(
            df_processed, file_member, file_levels, plot_title,
            grouped_bar_levels, stack_levels, expand_axis_levels, subplot_levels,
        )
        if result is None:
            continue
        (df_fm, effective_plot_name, member_str,
         fm_grouped_bar_levels, fm_stack_levels, fm_expand_axis_levels, fm_subplot_levels) = result

        # Simple bar colored by the file-split entity: restore the file
        # member's value so the whole file gets that group's color.
        if cfg.color_entity_class:
            file_level_names = [df_processed.columns.names[i] for i in file_levels]
            df_fm = reattach_file_level_for_color(
                df_fm, file_member, file_level_names, cfg.color_entity_class)

        if cfg.skip_data_with_only_zeroes:
            df_fm = df_fm.loc[:, (df_fm.abs() > 0).any()]
            df_fm = df_fm.loc[(df_fm.abs() > 0).any(axis=1)]
            if df_fm.empty:
                continue

        if cfg.multiply_by is not None:
            df_fm = df_fm * cfg.multiply_by

        fm_labeler = (labeler.for_file_member(
            file_member, [df_processed.columns.names[i] for i in file_levels])
            if labeler is not None else None)
        plan = _compute_bar_plan(
            df_fm, effective_plot_name, cfg,
            fm_stack_levels, fm_expand_axis_levels,
            fm_subplot_levels, fm_grouped_bar_levels,
            axis_bounds,
            color_path=color_path,
            axis_units=fm_labeler,
        )
        if plan is not None:
            plans.append((member_str, plan))
    return plans


# ---------------------------------------------------------------------------
#  compute_plot_plans_for_result
# ---------------------------------------------------------------------------

def compute_plot_plans_for_result(
    df: pd.DataFrame,
    result_key: str,
    plot_settings: dict,
    output_dir: Path,
    plot_rows: tuple[int, int] = (0, 167),
    break_times: pd.MultiIndex | None = None,
    active_settings: list[str] | None = None,
    period_weights=None,
    manifest_accumulator=None,
    manifest_scenario_name: str | None = None,
    color_path: Path | None = None,
    unit_ctx=None,
) -> list[tuple[str, str]]:
    """Compute and save PlotPlans for all configs of a result_key.

    *unit_ctx* (the run's :class:`~flextool.process_outputs._output_meta.UnitContext`, or one per compared
    scenario) fills the unit tokens of the axis labels per subplot when some node is not MWh.

    Called after scenario runs to pre-compute plans.
    Returns list of (result_key, sub_config) pairs that produced valid plans.
    The *active_settings* parameter is accepted for backward compatibility
    but ignored — all configs in the YAML entry are processed so that the
    viewer can build a complete availability manifest.

    When *manifest_accumulator* is provided (a
    :class:`~flextool.plot_outputs.shared_manifest.ManifestAccumulator`),
    each generated plan is also folded into a cross-scenario axis-bounds
    manifest under *manifest_scenario_name*.  The caller is responsible
    for invoking ``accumulator.write()`` once the batch is done.
    """
    from flextool.plot_outputs.config import PlotConfig, PLOT_FIELD_NAMES, _is_single_config

    entry = plot_settings.get(result_key)
    if not isinstance(entry, dict):
        return []

    succeeded: list[tuple[str, str]] = []
    long = _long_form(df, result_key)

    # Collect all configs (not just active ones)
    chosen: list[tuple[str, dict]] = []
    if _is_single_config(entry):
        chosen.append(('default', entry))
    else:
        for name, sub in entry.items():
            if isinstance(sub, dict):
                chosen.append((name, sub))

    for sub_config, raw_setting in chosen:
        # Parse into PlotConfig
        filtered = {k: v for k, v in raw_setting.items() if k in PLOT_FIELD_NAMES}
        if 'axis_scale_min_max' in filtered and 'axis_bounds' not in filtered:
            filtered['axis_bounds'] = filtered.pop('axis_scale_min_max')
        elif 'axis_scale_min_max' in filtered:
            del filtered['axis_scale_min_max']
        filtered.pop('variant', None)
        try:
            cfg = PlotConfig(**filtered)
        except TypeError:
            continue

        if not cfg.map_dimensions_for_plots or len(cfg.map_dimensions_for_plots) < 2:
            continue

        # Title: explicit plot_name > settings-group entry name > result key.
        # Mirrors the live-render path in orchestrator.py so disk plans don't
        # fall back to the raw parquet file name (result_key) as the title.
        plot_name = cfg.plot_name or raw_setting.get('_entry_name') or result_key

        # The plans cover the full timeline, so that they can be drawn at any start / duration; a variant is
        # available when there is a value anywhere on it, whatever window is shown first.
        plans = _member_plans(df, long, cfg, plot_name, break_times, period_weights, color_path, result_key, unit_ctx)
        if plans is None:
            continue
        # Record availability regardless of whether a file member has a plan
        succeeded.append((result_key, sub_config))
        for member_str, plan in plans:
            # Determine sub_config name for file member variants
            save_sub = sub_config
            if member_str:
                save_sub = f"{sub_config}__{member_str}"

            save_plot_plan(plan, output_dir, result_key, save_sub)
            if manifest_accumulator is not None and manifest_scenario_name:
                try:
                    manifest_accumulator.add_plan(
                        result_key, save_sub, plan, manifest_scenario_name,
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to accumulate axis bounds for %s/%s: %s",
                        result_key, save_sub, exc,
                    )
            # Record file-member-specific availability if different from base
            if save_sub != sub_config:
                succeeded.append((result_key, save_sub))

    return succeeded


def compute_live_plan(
    df: pd.DataFrame,
    cfg: 'PlotConfig',
    plot_name: str,
    break_times: pd.MultiIndex | None = None,
    period_weights=None,
    color_path: Path | None = None,
    result_key: str | None = None,
    unit_ctx=None,
) -> PlotPlan | None:
    """Compute a PlotPlan in memory without disk I/O.

    Uses the full data range so time-series plans can be rendered at any
    start/duration via :func:`build_figure_from_plan` with *plot_rows*.
    *result_key* and *unit_ctx* fill the unit tokens of the axis labels
    (see :func:`compute_plot_plans_for_result`).  The file members of an 'f' rule are the files (pages) of one
    joined plan (:func:`~flextool.plot_outputs.plan_join.join_member_plans`).
    """
    from flextool.plot_outputs.plan_join import join_member_plans

    plans = compute_member_plans(df, cfg, plot_name, break_times, period_weights, color_path, result_key, unit_ctx)
    if not plans:
        return None
    if len(plans) == 1:
        return plans[0]
    plan = join_member_plans(plans)
    if plan.chart_type != 'bar' and plan.shared_color_map:
        # One legend order for all pages; the colours are those of the members, which are given over the whole plot.
        plan.shared_color_map = _time_legend_colors(plan, load_color_template(color_path))
    return plan


def _time_legend_colors(plan: PlotPlan, template: dict) -> dict[str, tuple]:
    return legend_colors(items_in_order(plan), plan.item_level_names, plan.color_category, plan.color_entity_class,
                         template)


def plan_order_is_current(plan: PlotPlan, color_path: Path | None = None) -> bool:
    """Whether the plot settings still give the labels of the time chart *plan* the order it shows them in.  When not,
    the plan has to be computed again: the order decides the subplots, and the lines of a split subplot."""
    template = load_color_template(color_path)
    return all(ordered_labels(order.labels, order.kind, settings_labels(template, level)) == order.labels
               for level, order in plan.level_orders.items())


def compute_member_plans(
    df: pd.DataFrame, cfg: 'PlotConfig', plot_name: str, break_times=None, period_weights=None,
    color_path: Path | None = None, result_key: str | None = None, unit_ctx=None,
) -> list[PlotPlan]:
    """The plans of :func:`compute_live_plan`, one per file member and not joined, as the image files are drawn."""
    plans = _member_plans(df, _long_form(df, result_key), cfg, plot_name, break_times, period_weights, color_path, result_key,
                          unit_ctx)
    return [plan for _, plan in plans or []]


def rebuild_plan_color_map(
    plan: PlotPlan,
    color_path: Path | None = None,
) -> dict[str, tuple] | None:
    """Recompute *plan*'s ``shared_color_map`` from the current template.

    This is the in-place recolor/reorder path used by the result viewer
    when the user edits the project's ``plot_settings.yaml``.  It rebuilds
    ONLY the color map (new colors AND new file order) from the freshly
    loaded template, reusing the plan's stored ``color_category`` /
    ``color_entity_class`` hints and its existing color-map label keys —
    without touching dimension rules, layout, or the processed DataFrame.

    A time chart's legend is made again from its series and their order, as the planner makes it; the caller has checked
    with :func:`plan_order_is_current` that the settings do not change that order.  A simple-bar plan takes its labels
    from the current map, which has one entry per label.

    A grouped- or stacked-bar plan is recoloured from its subplots as the compute path colours it
    (:func:`~flextool.plot_outputs.legend_helpers.bar_legend_color_map`: scenario colours, the
    ``scenario | period`` shades).

    Returns the new ordered ``shared_color_map`` (and assigns it to
    ``plan.shared_color_map``).  Returns ``None`` and leaves the plan
    unchanged when the plan has no ``shared_color_map`` to rebuild (e.g. a
    non-shared legend) — the caller falls back gracefully.
    """
    from flextool.plot_outputs.legend_helpers import bar_legend_color_map, build_shared_color_map
    from flextool.plot_outputs.plan._render import subplot_frames

    if not plan.shared_color_map:
        return None

    template = load_color_template(color_path)
    if plan.chart_type != 'bar':
        plan.shared_color_map = _time_legend_colors(plan, template)
        return plan.shared_color_map
    if plan.grouped_bar_levels or plan.stack_levels:
        new_map = bar_legend_color_map(
            subplot_frames(plan, list(range(len(plan.effective_plot_specs)))),
            plan.grouped_bar_level_names if plan.grouped_bar_levels else [], plan.stack_level_names,
            plan.legend_position, color_template=template, category=plan.color_category,
            entity_class=plan.color_entity_class, columns=plan.processed_df.columns,
        )
        if new_map is not None:
            plan.shared_color_map = new_map
            return new_map
    ordered = order_labels_by_template(
        sorted(plan.shared_color_map),
        template,
        category=plan.color_category,
        entity_class=plan.color_entity_class,
    )
    new_map = build_shared_color_map(
        ordered,
        color_template=template,
        category=plan.color_category,
        entity_class=plan.color_entity_class,
    )
    plan.shared_color_map = new_map
    return new_map
