"""A plot split into files by a dimension ('f' rule) is one plan in the result viewer: each member's files are its
pages, titled with the member (``plan_join.join_member_plans``).

Fixture: indicators of two node groups gA and gB, one period, 24 steps, eight indicators ``k. ind k``; the value of
indicator k (1..8) at step i of group g is 1000 g + 10 k + i (gA: g = 1, gB: g = 2).  Rules ``ftt_u``: the group
to files, the indicators to subplots, two per row and eight per file: two pages of eight subplots.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from flextool.plot_outputs.config import PlotConfig  # noqa: E402
from flextool.plot_outputs.plan import build_figure_from_plan, compute_live_plan  # noqa: E402

GROUPS = {"gA": 1, "gB": 2}
INDICATORS = [f"{k}. ind{k}" for k in range(1, 9)]
STEPS = [f"t{i:02d}" for i in range(24)]


def _frame(scenarios: list[str] | None = None) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product([list(GROUPS), ["p1"], STEPS], names=["group", "period", "time"])
    values = {
        (k + 1): [1000.0 * GROUPS[g] + 10 * (k + 1) + STEPS.index(t) for g, _, t in idx] for k in range(8)
    }
    df = pd.DataFrame({INDICATORS[k - 1]: v for k, v in values.items()}, index=idx)
    df.columns.name = "parameter"
    if scenarios:
        df = pd.concat([df * (1 + s) for s in range(len(scenarios))], axis=1, keys=scenarios, names=["scenario"])
    return df


def _cfg(**kw) -> PlotConfig:
    return PlotConfig(map_dimensions_for_plots=["gdt_p", "ftt_u"], subplots_per_row=2, max_subplots_per_file=8,
                      fixed_layout=True, **kw)


def test_each_group_is_a_page_titled_with_the_group():
    plan = compute_live_plan(_frame(), _cfg(), "NodeGroup indicators")
    assert plan.total_file_count == 2
    assert plan.file_batches == [list(range(8)), list(range(8, 16))]
    for page, (group, g) in enumerate(GROUPS.items()):
        fig = build_figure_from_plan(plan, page, (0, 24), area=(17.0, 12.6))
        assert fig._suptitle.get_text() == f"NodeGroup indicators — {group}"
        assert len(fig.axes) == 8
        for k, ax in enumerate(fig.axes, start=1):
            assert ax.get_title() == INDICATORS[k - 1]
            # One line per subplot, the group's own values, and no legend (the group is in the title).
            assert len(ax.lines) == 1
            assert ax.lines[0].get_ydata()[:3].tolist() == pytest.approx([1000 * g + 10 * k + i for i in range(3)])
            assert ax.get_legend() is None
        # Two columns of four rows (fixed_layout keeps them on a 17-in wide area).
        assert len({round(ax.get_position().x0, 6) for ax in fig.axes}) == 2


def test_comparison_keeps_a_legend_of_the_scenarios():
    from flextool.scenario_comparison.plan_union import derive_comparison_config

    cfg = derive_comparison_config(_cfg(scenario_rule="l"))
    plan = compute_live_plan(_frame(["s1", "s2"]), cfg, "NodeGroup indicators")
    assert plan.total_file_count == 2
    fig = build_figure_from_plan(plan, 1, (0, 24))
    assert fig._suptitle.get_text() == "NodeGroup indicators — gB"
    ax = fig.axes[1]                                     # the subplot with the legend (right column)
    assert [line.get_label() for line in ax.lines] == ["s1", "s2"]
    # s2 is s1 times 2: indicator 2 of gB at step 0 is 2020 and 4040.
    assert [line.get_ydata()[0] for line in ax.lines] == pytest.approx([2020.0, 4040.0])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["s1", "s2"]


def test_one_member_plan_is_unchanged():
    df = _frame().loc[["gA"]]
    plan = compute_live_plan(df, _cfg(), "NodeGroup indicators")
    assert not plan.joined_members and plan.batch_titles is None
    assert plan.plot_name == "NodeGroup indicators — gA"
    assert len(plan.series) == 8 and plan.frame.null_count().sum_horizontal().item() == 0


def test_bar_members_are_pages_with_their_own_bars():
    # Shares of two groups over periods p1, p2 (bars), two indicators (subplots): value 10 g + period number.
    idx = pd.MultiIndex.from_product([list(GROUPS), ["p1", "p2"]], names=["group", "period"])
    df = pd.DataFrame({"a share": [10.0 * GROUPS[g] + int(p[1]) for g, p in idx],
                       "b share": [100.0 * GROUPS[g] + int(p[1]) for g, p in idx]}, index=idx)
    df.columns.name = "parameter"
    cfg = PlotConfig(map_dimensions_for_plots=["gd_p", "fb_u"], subplots_per_row=2)
    plan = compute_live_plan(df, cfg, "Shares")
    assert plan.total_file_count == 2
    for page, (group, g) in enumerate(GROUPS.items()):
        fig = build_figure_from_plan(plan, page)
        assert fig._suptitle.get_text().startswith(f"Shares — {group}")
        widths = sorted(p.get_width() for p in fig.axes[0].patches if p.get_width())
        assert widths == pytest.approx([10.0 * g + 1, 10.0 * g + 2])


def test_joined_pages_keep_the_timeline_break_gap():
    # A timeline break at t12 (a new time block starts there): every page's lines have a gap (NaN rows) between
    # t11 and t12, so the line does not run straight across the break.
    breaks = pd.MultiIndex.from_tuples([("p1", "t12")], names=["period", "time"])
    plan = compute_live_plan(_frame(), _cfg(), "NodeGroup indicators", breaks)
    assert plan.joined_members
    times = [str(t) for t in plan.time_index_values]
    before, after = times.index("t11"), times.index("t12")
    assert after > before + 1                              # gap rows between the blocks
    for page in range(plan.total_file_count):
        fig = build_figure_from_plan(plan, page, (0, len(times)), area=(17.0, 12.6))
        for ax in fig.axes:
            y = ax.lines[0].get_ydata()
            assert np.isnan(y[before + 1:after]).all() and np.isfinite(y[before]) and np.isfinite(y[after])


def test_an_item_has_one_colour_on_every_page_and_png():
    """Scenarios as lines, a file per group: gA has A and B, gB has B and C, none in the plot settings.  In the order A, B,
    C they take the first three palette colours, tab10 blue, orange and green, on the viewer's pages and in the PNGs."""
    import matplotlib.pyplot as plt

    from flextool.plot_outputs.orchestrator import prepare_plot_data
    from flextool.scenario_comparison.plan_union import derive_comparison_config

    idx = pd.MultiIndex.from_product([["gA", "gB"], ["p1"], ["t1", "t2"]], names=["group", "period", "time"])
    nan = np.nan
    df = pd.DataFrame({("A", "k"): [1.0, 2, nan, nan], ("B", "k"): [3.0, 4, 5, 6], ("C", "k"): [nan, nan, 7.0, 8]},
                      index=idx).rename_axis(columns=["scenario", "parameter"])
    cfg = derive_comparison_config(_cfg(scenario_rule="l", legend="shared"))
    blue, orange, green = plt.colormaps["tab10"].colors[:3]
    plan = compute_live_plan(df, cfg, "NodeGroup indicators")
    assert plan.shared_color_map == {"A": blue, "B": orange, "C": green}
    pages = [build_figure_from_plan(plan, i) for i in range(2)]
    written = [fig for _, fig in prepare_plot_data(df, cfg, "NodeGroup indicators")[0]]
    for figures in (pages, written):
        drawn = [{line.get_label(): line.get_color() for line in fig.axes[0].lines} for fig in figures]
        assert drawn == [{"A": blue, "B": orange}, {"B": orange, "C": green}]
