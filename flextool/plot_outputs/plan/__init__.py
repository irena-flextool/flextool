"""PlotPlan -- pre-computed plot plans for instant rendering.

A PlotPlan captures everything needed to render any file page of a plot
without re-running dimension rules, layout computation, or color mapping.
Plans are saved alongside parquet files and loaded by the viewer.

File format:
  {result_key}__{sub_config}_plan.json  -- metadata, layout, colors, batch structure
  {result_key}__{sub_config}_plan.parquet -- the data after the dimension rules

Modules: ``_model`` (the dataclass, save / load), ``_render`` (``build_figure_from_plan``), ``_members`` (the plans of
a result, one per file member), ``_time_plan`` / ``_bar_plan`` (the planners), ``_compute`` (saved and live plans,
recolour).
"""

from flextool.plot_outputs.plan._model import (
    PLAN_SCHEMA_VERSION,
    PlotPlan,
    Subplot,
    load_plot_plan,
    save_plot_plan,
)
from flextool.plot_outputs.plan._render import build_figure_from_plan
from flextool.plot_outputs.plan._compute import (
    compute_live_plan,
    compute_member_plans,
    compute_plot_plans_for_result,
    plan_order_is_current,
    rebuild_plan_color_map,
)

__all__ = [
    'PLAN_SCHEMA_VERSION',
    'PlotPlan',
    'Subplot',
    'build_figure_from_plan',
    'compute_live_plan',
    'compute_member_plans',
    'compute_plot_plans_for_result',
    'load_plot_plan',
    'plan_order_is_current',
    'rebuild_plan_color_map',
    'save_plot_plan',
]
