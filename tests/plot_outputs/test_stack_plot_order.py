"""Stacked plots: the PNG writer orders the stack as the plot plans (the result viewer) do, a shared value axis fits
the stacks, and a project's plot settings file without a colour section takes the bundled one.

Fixture: node ``n``, two steps, the node balance categories (MWh/h): From units [10, 20], From storages [5, 5],
To units [-8, -6], To storages [-2, -4].  By hand: the up stack tops at [15, 25], the down stack bottoms at
[-10, -10]; ``categories.node_flows`` lists From units before From storages and To units before To storages, so the
legend reads From units, From storages (the positive stack top-down: the first listed outermost) and then
To storages, To units (the negative stack top-down: the last listed nearest zero) — not alphabetically.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

FLOWS = {"From units": [10.0, 20.0], "From storages": [5.0, 5.0], "To units": [-8.0, -6.0],
         "To storages": [-2.0, -4.0]}


def _frame() -> pd.DataFrame:
    columns = pd.MultiIndex.from_tuples([("n", flow) for flow in FLOWS], names=["node", "flow"])
    index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    return pd.DataFrame(np.array(list(FLOWS.values())).T, index=index, columns=columns)


def _legend(fig) -> list[str]:
    return [t.get_text() for t in fig.axes[0].get_legend().get_texts()]


def test_png_and_plan_order_the_stack_alike() -> None:
    from flextool.plot_outputs.color_template import load_color_template
    from flextool.plot_outputs.config import PlotConfig
    from flextool.plot_outputs.plan import build_figure_from_plan, compute_live_plan
    from flextool.plot_outputs.plot_lines import build_stack_figures

    expected = ["From units", "From storages", "To storages", "To units"]
    figs, _ = build_stack_figures(_frame(), "Node", "", [1], [0], rows=(0, 2), color_template=load_color_template(),
                                  category="node_flows")
    assert _legend(figs[0][1]) == expected
    cfg = PlotConfig(map_dimensions_for_plots=["dt_ep", "tt_us"], color_category="node_flows", legend="all")
    assert _legend(build_figure_from_plan(compute_live_plan(_frame(), cfg, "Node"), 0, (0, 2))) == expected


def test_shared_axis_bounds_sum_the_stack_of_each_subplot() -> None:
    from flextool.plot_outputs.orchestrator import _resolve_shared_axis_bounds

    assert _resolve_shared_axis_bounds(_frame(), "shared", [1], [0], True) == [(-10.0, 25.0)]


def test_a_project_file_without_the_section_takes_the_bundled_one() -> None:
    from flextool.plot_outputs.color_template import category_section, load_color_template, resolve_label_color

    bundled = load_color_template()["categories"]["storage_flows"]
    project = {"categories": {"node_flows": {"Inflow": "#7dd87a"}}}
    assert category_section(project, "storage_flows") == bundled
    assert resolve_label_color("charge", project, category="storage_flows") == pytest.approx(
        (0x1f / 255, 0x77 / 255, 0xb4 / 255))
    own_empty = {"categories": {"storage_flows": {}}}
    assert resolve_label_color("charge", own_empty, category="storage_flows") is None
    assert category_section({}, "storage_flows") == {}
