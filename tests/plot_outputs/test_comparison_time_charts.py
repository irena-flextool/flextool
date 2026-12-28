"""The shipped time charts of stacks and lines in a comparison of two scenarios: each scenario is drawn on its own and named.

Period p1, steps t1 and t2.  Expected values are read off the tables below."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from flextool._resources import package_data_path  # noqa: E402
from flextool._yaml_file import load_yaml_file  # noqa: E402
from flextool.plot_outputs.config import PLOT_FIELD_NAMES, PlotConfig, flatten_new_format  # noqa: E402
from flextool.plot_outputs.plan import build_figure_from_plan  # noqa: E402
from tests._support.plot_figures import live_plan  # noqa: E402
from flextool.scenario_comparison.plan_union import derive_comparison_config  # noqa: E402


def _comparison_figure(table: str, variant: str, columns: dict[tuple, list[float]], levels: list[str]):
    raw = flatten_new_format(load_yaml_file(package_data_path("schemas/default_plots.yaml"))["plots"])[table][variant]
    cfg = derive_comparison_config(PlotConfig(**{k: v for k, v in raw.items() if k in PLOT_FIELD_NAMES and k != "variant"}))
    df = pd.DataFrame(columns, index=pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"]))
    df.columns = pd.MultiIndex.from_tuples(columns, names=["scenario", *levels])
    return build_figure_from_plan(live_plan(df, cfg, "test", result_key=table))


def _tops(ax) -> float:
    """The top of the stack at the first step: of its bars, or of its areas."""
    if ax.patches:
        first = min(p.get_x() for p in ax.patches)
        return max(p.get_y() + p.get_height() for p in ax.patches if p.get_x() == first)
    return max(y for area in ax.collections for x, y in area.get_paths()[0].vertices if x == 0)


def _lines(ax) -> dict[str, list[float]]:
    return {line.get_label(): list(line.get_ydata()) for line in ax.lines}


@pytest.mark.parametrize("variant", ["default", "chunks"])
def test_the_inertia_of_each_scenario_is_a_stack_of_its_own(variant) -> None:
    """Group g: A has coal 10, 30 and gas 5, 5; B coal 20, 40.  The stacks of t1 are 15 and 20 (never 35); the week's means are
    20 + 5 = 25 and 30."""
    fig = _comparison_figure("nodeGroup_unit_node_inertia_dt_gee", variant, {
        ("A", "g", "coal", "n"): [10, 30], ("A", "g", "gas", "n"): [5, 5], ("B", "g", "coal", "n"): [20, 40]},
        ["group", "process", "node"])
    assert {ax.get_title(): _tops(ax) for ax in fig.axes} == (
        {"A | g": 15, "B | g": 20} if variant == "default" else {"A | g": 25, "B | g": 30})


def test_the_reserve_of_each_scenario_is_a_stack_of_its_own() -> None:
    """Unit u at node n: A holds 3 up and 4 down, B 6 up.  Stacks of 7 and 6."""
    fig = _comparison_figure("process_reserve_upDown_node_dt_eppe", "reserve", {
        ("A", "u", "primary", "up", "n"): [3, 3], ("A", "u", "primary", "down", "n"): [4, 4],
        ("B", "u", "primary", "up", "n"): [6, 6]}, ["process", "reserve", "updown", "node"])
    assert {ax.get_title(): _tops(ax) for ax in fig.axes} == {"A | u | n": 7, "B | u | n": 6}


def test_the_weekly_reserve_has_a_line_per_scenario() -> None:
    """The mean of the week (both steps): A 3 up, B (6 + 8) / 2 = 7 up."""
    fig = _comparison_figure("process_reserve_upDown_node_dt_eppe", "chunks", {
        ("A", "u", "primary", "up", "n"): [3, 3], ("B", "u", "primary", "up", "n"): [6, 8]},
        ["process", "reserve", "updown", "node"])
    ax, = fig.axes
    assert ax.get_title() == "u | n"
    assert _lines(ax) == {"('A', 'primary', 'up')": [3], "('B', 'primary', 'up')": [7]}
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["('A', 'primary', 'up')", "('B', 'primary', 'up')"]


def test_the_weekly_vre_potential_has_a_line_per_scenario() -> None:
    """Wind at n: A (10 + 20) / 2 = 15, B (30 + 50) / 2 = 40, not 55."""
    fig = _comparison_figure("unit_VRE_potential_outputNode_dt_ee", "chunks", {
        ("A", "wind", "n"): [10, 20], ("B", "wind", "n"): [30, 50]}, ["unit", "sink"])
    assert _lines(fig.axes[0]) == {"('A', 'wind', 'n')": [15], "('B', 'wind', 'n')": [40]}
