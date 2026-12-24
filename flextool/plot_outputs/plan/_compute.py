"""The plans of one result: ``result_plans`` (of its configurations) and ``save_result_plans``, ``compute_live_plan`` (one plot,
for the viewer) and ``rebuild_plan_color_map`` (recolour in place)."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from flextool.plot_outputs.color_template import load_color_template
from flextool.plot_outputs.config import PlotConfig, _is_single_config, plot_config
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
    from flextool.plot_outputs.shared_manifest import ManifestAccumulator


def result_plans(
    table: LongTable, result_key: str, entry: dict, *, configs: Collection[str] | None = None,
    break_times: Iterable[tuple] | None = None, period_weights: pl.DataFrame | None = None, color_path: Path | None = None,
    unit_ctx=None,
) -> Iterator[tuple[str, list[tuple[str | None, PlotPlan]]]]:
    """``(configuration name, [(file member, plan)])`` for each plot configuration in *entry*, the plot settings of the result
    *result_key* with the table *table*; only those named in *configs* when given.  A configuration that has nothing to plot
    is left out.  The plans cover the full timeline, so that they can be drawn at any start / duration.

    *unit_ctx* (the run's :class:`~flextool.process_outputs._output_meta.UnitContext`, or one per compared
    scenario) fills the unit tokens of the axis labels per subplot when some node is not MWh."""
    settings = {'default': entry} if _is_single_config(entry) else entry
    for name, setting in settings.items():
        if not isinstance(setting, dict) or (configs is not None and name not in configs):
            continue
        cfg = plot_config(setting)
        if not cfg.map_dimensions_for_plots or len(cfg.map_dimensions_for_plots) < 2:
            continue
        # Title: explicit plot_name > settings-group entry name > result key.
        title = cfg.plot_name or setting.get('_entry_name') or result_key
        plans = member_plans(table, cfg, title, breaks=break_pairs(break_times), weights=period_weights,
                             color_path=color_path, result_key=result_key, unit_ctx=unit_ctx)
        if plans is not None:
            yield name, plans


def save_result_plans(plans: list[tuple[str | None, PlotPlan]], output_dir: Path, result_key: str, config_name: str,
                      manifest: ManifestAccumulator | None = None, scenario: str | None = None) -> list[tuple[str, str]]:
    """Save the *plans* of one plot (:func:`result_plans`) in *output_dir*, one per file member, and return the ``(result key,
    name)`` pairs the viewer finds them by: the configuration's own, also when no file member has a plan, and one per file
    member.  The value ranges go into the cross-scenario *manifest* under *scenario*; the caller writes it."""
    names = [config_name]
    for member, plan in plans:
        name = f"{config_name}__{member}" if member else config_name
        save_plot_plan(plan, output_dir, result_key, name)
        if manifest is not None:
            try:
                manifest.add_plan(result_key, name, plan, scenario)
            except Exception as exc:
                logger.warning("Failed to accumulate axis bounds for %s/%s: %s", result_key, name, exc)
        if name != config_name:
            names.append(name)
    return [(result_key, name) for name in names]


def compute_live_plan(
    table: LongTable,
    cfg: PlotConfig,
    plot_name: str,
    break_times: Iterable[tuple] | None = None,
    period_weights: pl.DataFrame | None = None,
    color_path: Path | None = None,
    result_key: str | None = None,
    unit_ctx=None,
) -> PlotPlan | None:
    """The plan of the plot *cfg* of the result *table*, computed in memory.

    Uses the full data range so time-series plans can be rendered at any
    start/duration via :func:`build_figure_from_plan` with *plot_rows*.
    *result_key* and *unit_ctx* fill the unit tokens of the axis labels
    (see :func:`result_plans`).  The file members of an 'f' rule are the files (pages) of one
    joined plan (:func:`~flextool.plot_outputs.plan_join.join_member_plans`).
    """
    from flextool.plot_outputs.plan_join import join_member_plans

    plans = [plan for _, plan in member_plans(
        table, cfg, plot_name, breaks=break_pairs(break_times), weights=period_weights, color_path=color_path,
        result_key=result_key, unit_ctx=unit_ctx) or []]
    if not plans:
        return None
    if len(plans) == 1:
        return plans[0]
    plan = join_member_plans(plans)
    if plan.shared_color_map:
        # One legend order for all pages; the colours are those of the members, which are given over the whole plot.
        rebuild_plan_color_map(plan, color_path)
    return plan


def plan_order_is_current(plan: PlotPlan, color_path: Path | None = None) -> bool:
    """Whether the plot settings still give the labels of *plan* the order it shows them in.  When not, the plan has to be
    computed again: the order decides the subplots, the bar labels, and the items of a split subplot."""
    template = load_color_template(color_path)
    return all(ordered_labels(order.labels, order.kind, settings_labels(template, level)) == order.labels
               for level, order in plan.level_orders.items())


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
        plan.shared_color_map = legend_colors(items_in_order(plan), plan.item_level_names, plan.color_category,
                                              plan.color_entity_class, template)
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
