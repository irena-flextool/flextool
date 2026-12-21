"""Plan computation per result: the file members of a config, ``compute_plot_plans_for_result`` (saved),
``compute_live_plan`` (in memory) and ``rebuild_plan_color_map`` (recolour in place)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from flextool.plot_outputs.unit_labels import AxisLabeler
from flextool.plot_outputs.plan._model import PlotPlan, logger, save_plot_plan
from flextool.plot_outputs.plan._time_plan import _compute_time_plan
from flextool.plot_outputs.plan._bar_plan import _compute_bar_plan
import pandas as pd

if TYPE_CHECKING:
    from flextool.plot_outputs.config import PlotConfig


def _file_member_plans(
    df: pd.DataFrame, cfg: 'PlotConfig', plot_name: str, dim_result, plot_rows: tuple[int, int],
    break_times, color_path: Path | None, result_key: str | None, unit_ctx,
) -> list[tuple[str | None, PlotPlan]]:
    """``(file member name, plan)`` of every file member of *cfg* ('f' rule; one ``(None, plan)`` without it), from
    the dimension-rule result *dim_result* of *df*.  Members without data have no plan."""
    from flextool.plot_outputs.orchestrator import (
        _resolve_shared_axis_bounds, _process_file_member, timeline_gap_rows, reattach_file_level_for_color,
    )
    from flextool.plot_outputs.axis_helpers import _normalize_axis_bounds
    from flextool.plot_outputs.format_helpers import (
        file_member_period, has_timeline_breaks, insert_timeline_breaks)

    plans: list[tuple[str | None, PlotPlan]] = []
    df_processed, rules, chart_type, summed_dims, averaged_dims = dim_result
    labeler = AxisLabeler.build(result_key, unit_ctx, df, cfg)

    # Identify level roles
    col_rules = rules[df_processed.index.nlevels:]
    grouped_bar_levels = [i for i, c in enumerate(col_rules) if c == 'g']
    stack_levels = [i for i, c in enumerate(col_rules) if c == 's']
    expand_axis_levels = [i for i, c in enumerate(col_rules) if c == 'e']
    subplot_levels = [i for i, c in enumerate(col_rules) if c == 'u']
    line_levels = [i for i, c in enumerate(col_rules) if c == 'l']
    file_levels = [i for i, c in enumerate(col_rules) if c == 'f']

    # Build plot title
    plot_title = plot_name
    if summed_dims:
        dim_str = "', '".join(str(d) for d in summed_dims)
        plot_title = f"{plot_title} ('{dim_str}' summed)"
    if averaged_dims:
        dim_str = "', '".join(str(d) for d in averaged_dims)
        plot_title = f"{plot_title} ('{dim_str}' averaged)"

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
            grouped_bar_levels, stack_levels, expand_axis_levels,
            subplot_levels, line_levels,
        )
        if result is None:
            continue
        (df_fm, effective_plot_name, member_str,
         fm_grouped_bar_levels, fm_stack_levels, fm_expand_axis_levels,
         fm_subplot_levels, fm_line_levels) = result

        # Simple bar colored by the file-split entity: restore the file
        # member's value so the whole file gets that group's color.
        if chart_type == 'bar' and cfg.color_entity_class:
            file_level_names = [df_processed.columns.names[i] for i in file_levels]
            df_fm = reattach_file_level_for_color(
                df_fm, file_member, file_level_names, cfg.color_entity_class)

        # Apply skip_zeroes, multiply_by, timeline breaks
        if cfg.skip_data_with_only_zeroes:
            df_fm = df_fm.loc[:, (df_fm.abs() > 0).any()]
            if chart_type == 'bar':
                df_fm = df_fm.loc[(df_fm.abs() > 0).any(axis=1)]
            if df_fm.empty:
                continue

        if cfg.multiply_by is not None:
            df_fm = df_fm * cfg.multiply_by

        if chart_type == 'time' and has_timeline_breaks(break_times):
            file_level_names = [df_processed.columns.names[i] for i in file_levels]
            df_fm = insert_timeline_breaks(
                df_fm, break_times, gap_rows=timeline_gap_rows(cfg), period=file_member_period(file_member, file_level_names))

        fm_labeler = (labeler.for_file_member(
            file_member, [df_processed.columns.names[i] for i in file_levels])
            if labeler is not None else None)
        # Compute plan based on chart type
        if chart_type == 'bar':
            plan = _compute_bar_plan(
                df_fm, effective_plot_name, cfg,
                fm_stack_levels, fm_expand_axis_levels,
                fm_subplot_levels, fm_grouped_bar_levels,
                axis_bounds,
                color_path=color_path,
                axis_units=fm_labeler,
            )
        elif chart_type == 'time':
            plan = _compute_time_plan(
                df_fm, effective_plot_name, cfg,
                fm_stack_levels, fm_subplot_levels, fm_line_levels,
                axis_bounds, plot_rows,
                color_path=color_path,
                axis_units=fm_labeler,
            )
        else:
            continue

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
    from flextool.plot_outputs.orchestrator import _apply_dimension_rules

    entry = plot_settings.get(result_key)
    if not isinstance(entry, dict):
        return []

    succeeded: list[tuple[str, str]] = []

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

        # Check availability using the FULL data range — a variant is
        # "available" if there's any non-zero data anywhere in the time
        # series, even if the current plot_rows window is all zeros.
        # This prevents hourly variants from being marked unavailable when
        # spikes happen outside the displayed window.
        full_range = (0, len(df))
        avail_result = _apply_dimension_rules(df, cfg, full_range, period_weights=period_weights,
                                              break_times=break_times)
        if avail_result is None:
            continue
        df_avail = avail_result[0]
        has_data = True
        if cfg.skip_data_with_only_zeroes:
            numeric = df_avail.select_dtypes(include='number')
            has_data = not numeric.empty and (numeric.abs() > 0).any().any()
        if not has_data:
            continue
        # Record availability regardless of whether plan generation succeeds
        succeeded.append((result_key, sub_config))

        # Apply dimension rules.  For time-series plans, use the full data
        # range so the plan can be rendered at any start/duration without
        # recomputing.  For bar charts, plot_rows is irrelevant.
        dim_result = _apply_dimension_rules(df, cfg, full_range, period_weights=period_weights,
                                            break_times=break_times)
        if dim_result is None:
            continue
        for member_str, plan in _file_member_plans(df, cfg, plot_name, dim_result, plot_rows, break_times,
                                                   color_path, result_key, unit_ctx):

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
    from flextool.plot_outputs.orchestrator import _apply_dimension_rules
    from flextool.plot_outputs.plan_join import join_member_plans

    full_range = (0, len(df))
    dim_result = _apply_dimension_rules(df, cfg, full_range, period_weights=period_weights,
                                        break_times=break_times)
    if dim_result is None:
        return None
    plans = _file_member_plans(df, cfg, plot_name, dim_result, full_range, break_times, color_path, result_key,
                               unit_ctx)
    if not plans:
        return None
    return plans[0][1] if len(plans) == 1 else join_member_plans([plan for _, plan in plans])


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

    The label set is taken from the plan's current ``shared_color_map``
    keys: ``build_shared_color_map`` returns exactly one entry per input
    label, so those keys are precisely the label set the compute path
    produced.  Running them back through ``order_labels_by_template`` +
    ``build_shared_color_map`` with the same ``category`` / ``entity_class``
    arguments yields a result identical to a full ``compute_live_plan``
    recompute for a color/order-only template change.

    A grouped- or stacked-bar plan is recoloured from its subplots as the compute path colours it
    (:func:`~flextool.plot_outputs.legend_helpers.bar_legend_color_map`: scenario colours, the
    ``scenario | period`` shades).

    Returns the new ordered ``shared_color_map`` (and assigns it to
    ``plan.shared_color_map``).  Returns ``None`` and leaves the plan
    unchanged when the plan has no ``shared_color_map`` to rebuild (e.g. a
    non-shared legend) — the caller falls back gracefully.
    """
    from flextool.plot_outputs.color_template import (
        load_color_template,
        order_labels_by_template,
    )
    from flextool.plot_outputs.legend_helpers import bar_legend_color_map, build_shared_color_map
    from flextool.plot_outputs.plan._render import subplot_frames

    if not plan.shared_color_map:
        return None

    labels = list(plan.shared_color_map.keys())
    template = load_color_template(color_path)
    if plan.chart_type == 'bar' and (plan.grouped_bar_levels or plan.stack_levels):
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
        labels,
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
