"""Plan computation per result: the file members of a config, ``compute_plot_plans_for_result`` (saved),
``compute_live_plan`` (in memory) and ``rebuild_plan_color_map`` (recolour in place)."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from flextool.plot_outputs.color_template import load_color_template
from flextool.plot_outputs.format_helpers import break_pairs
from flextool.plot_outputs.long_table import LongTable
from flextool.plot_outputs.ordering import ordered_labels, settings_labels
from flextool.plot_outputs.legend_helpers import bar_legend_color_map
from flextool.plot_outputs.plan._bar_plan import simple_bar_colors
from flextool.plot_outputs.plan._members import member_plans
from flextool.plot_outputs.plan._model import PlotPlan, logger, save_plot_plan
from flextool.plot_outputs.plan._render import bar_items_in_order
from flextool.plot_outputs.plan._time_plan import items_in_order, legend_colors

if TYPE_CHECKING:
    import pandas as pd

    from flextool.plot_outputs.config import PlotConfig


def _long_form(df: pd.DataFrame, result_key: str | None) -> Callable[[], LongTable]:
    """The long form of *df*, made on the first call (several configurations plot one result)."""
    from flextool.process_outputs._plot_frames import long_table

    return cache(lambda: long_table(df, result_key or "a result"))


def _member_plans(
    long: Callable[[], LongTable], cfg: 'PlotConfig', plot_name: str, break_times, period_weights,
    color_path: Path | None, result_key: str | None, unit_ctx,
) -> list[tuple[str | None, PlotPlan]] | None:
    """:func:`~flextool.plot_outputs.plan._members.member_plans` of the result with the long form *long*."""
    from flextool.process_outputs._plot_frames import period_weights as long_weights

    return member_plans(
        long(), cfg, plot_name, breaks=break_pairs(break_times), period_weights=long_weights(period_weights),
        color_path=color_path, result_key=result_key, unit_ctx=unit_ctx)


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
        plans = _member_plans(long, cfg, plot_name, break_times, period_weights, color_path, result_key, unit_ctx)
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
    """Whether the plot settings still give the labels of *plan* the order it shows them in.  When not, the plan has to be
    computed again: the order decides the subplots, the bar labels, and the items of a split subplot."""
    template = load_color_template(color_path)
    return all(ordered_labels(order.labels, order.kind, settings_labels(template, level)) == order.labels
               for level, order in plan.level_orders.items())


def compute_member_plans(
    df: pd.DataFrame, cfg: 'PlotConfig', plot_name: str, break_times=None, period_weights=None,
    color_path: Path | None = None, result_key: str | None = None, unit_ctx=None,
) -> list[PlotPlan]:
    """The plans of :func:`compute_live_plan`, one per file member and not joined, as the image files are drawn."""
    plans = _member_plans(_long_form(df, result_key), cfg, plot_name, break_times, period_weights, color_path, result_key,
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

    The legend is made again from the plan's items and their order, as the planner makes it; the caller has checked with
    :func:`plan_order_is_current` that the settings do not change that order.

    Returns the new ordered ``shared_color_map`` (and assigns it to
    ``plan.shared_color_map``).  Returns ``None`` and leaves the plan
    unchanged when the plan has no ``shared_color_map`` to rebuild (e.g. a
    non-shared legend) — the caller falls back gracefully.
    """
    if not plan.shared_color_map:
        return None

    template = load_color_template(color_path)
    if plan.chart_type != 'bar':
        plan.shared_color_map = _time_legend_colors(plan, template)
    elif plan.color_bar_level:
        labels = plan.level_orders[plan.color_bar_level].labels
        plan.shared_color_map = simple_bar_colors([label for label in labels if label in plan.shared_color_map],
                                                  plan.color_entity_class, template)
    else:
        n_outer = len(plan.expand_axis_level_names)
        plan.shared_color_map = bar_legend_color_map(
            bar_items_in_order(plan), plan.item_level_names[n_outer:],
            {level: order.labels for level, order in plan.level_orders.items()}, plan.legend_position,
            color_template=template, category=plan.color_category, entity_class=plan.color_entity_class)
    return plan.shared_color_map
