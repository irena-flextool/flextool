"""Every line, area and bar has its name in a legend beside its own subplot, inside the picture and off the others.

With ``legend: right`` one legend at the end of a row stands for all subplots of the row that say the same; a subplot with
other items has its own.  Without a colour for the whole plot the colours start again in each subplot."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.fit_area import page_to_area
from flextool.plot_outputs.legend_helpers import legend_room, legends_shown
from flextool.plot_outputs.plan import build_figure_from_plan
from tests._support.plot_figures import live_plan

#: The image file, and two plot areas of the viewer (inches).
AREAS = [None, (9.0, 5.0), (16.0, 6.0)]


def _table(columns: list[tuple], names: list[str], negative: bool = False, steps: int = 30) -> pd.DataFrame:
    """Values 1 .. steps times the number of the column; with *negative* also below zero."""
    index = pd.MultiIndex.from_tuples([("p1", f"t{i:02d}") for i in range(steps)], names=["period", "time"])
    values = np.outer(np.arange(1, steps + 1) - (10 if negative else 0), np.arange(1, len(columns) + 1)).astype(float)
    return pd.DataFrame(values, index=index, columns=pd.MultiIndex.from_tuples(columns, names=names))


def _periods(columns: list[tuple], names: list[str]) -> pd.DataFrame:
    return _table(columns, names, steps=2).droplevel("period")


def _figures(df: pd.DataFrame, area=None, **cfg) -> list:
    plan = live_plan(df, PlotConfig(**cfg), "plot")
    plan = page_to_area(plan, *area) if area else plan
    return [build_figure_from_plan(plan, f, None, area) for f in range(plan.total_file_count)]


def _legend(ax) -> list[str]:
    return [t.get_text() for t in ax.get_legend().get_texts()] if ax.get_legend() else []


def _assert_in_place(fig) -> None:
    """The legends of *fig* lie in the picture, and on no other legend or drawing area."""
    fig.draw_without_rendering()
    legends = [(ax, ax.get_legend().get_window_extent()) for ax in fig.axes if ax.get_legend()]
    assert legends
    for i, (ax, box) in enumerate(legends):
        assert box.x1 <= fig.bbox.width + 1 and box.y0 >= -1, "a legend reaches over the edge"
        for other in [b for _, b in legends[:i]] + [a.get_window_extent() for a in fig.axes if a is not ax]:
            assert min(box.x1, other.x1) - max(box.x0, other.x0) <= 1 or min(box.y1, other.y1) - max(box.y0, other.y0) <= 1


def test_which_subplots_have_a_legend():
    """Rows of two: (a, a), (a, b), (nothing, b), (b)."""
    a, b, nothing = {"a"}, {"b"}, set()
    assert legends_shown([a, a, a, b, nothing, b, b], "right", 2) == [False, True, True, True, False, True, True]
    assert legends_shown([a, b], "all", 2) == [True, True] and legends_shown([a, b], "shared", 2) == [False, False]
    # Room beside every column only when the left one needs it, then in all files.
    assert legend_room([[a, a], [b, b]], "right", 2) == "right" and legend_room([[a, a], [a, b]], "right", 2) == "all"
    assert legend_room([[a, b]], "right", 1) == "right"


@pytest.mark.parametrize("area", AREAS)
def test_the_parts_of_a_split_line_chart_name_their_own_lines(area):
    """Loss of load of 12 nodes, five lines a part: n00-n04, n05-n09, n10-n11."""
    nodes = [f"n{i:02d}" for i in range(12)]
    figs = _figures(_table([(n,) for n in nodes], ["node"]), area, map_dimensions_for_plots=["dt_e", "tt_l"], max_items_per_plot=5)
    axes = [ax for fig in figs for ax in fig.axes]
    assert [_legend(ax) for ax in axes] == [nodes[:5], nodes[5:10], nodes[10:]]
    for ax in axes:
        assert [line.get_color() for line in ax.get_lines()] == [line.get_color() for line in ax.get_legend().get_lines()]
    for fig in figs:
        _assert_in_place(fig)


def test_subplots_with_the_same_lines_share_the_legend_at_the_end_of_the_row():
    df = _table([(u, n) for n in "ab" for u in ("u1", "u2")], ["unit", "node"])
    fig, = _figures(df, map_dimensions_for_plots=["dt_ee", "tt_lu"])
    assert [_legend(ax) for ax in fig.axes] == [[], ["u1", "u2"]]


BARS = [(f"unit_{i}", n) for i in range(9) for n in "abcde" if (i + ord(n)) % 3]      # six units at a node, not the same


@pytest.mark.parametrize("area", AREAS)
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
@pytest.mark.parametrize("rules, max_items", [("b_su", 10), ("b_gu", 0)])
def test_bars_with_other_items_in_each_subplot(area, orientation, rules, max_items):
    figs = _figures(_periods(BARS, ["unit", "node"]), area, map_dimensions_for_plots=["t_ee", rules], subplots_per_row=2,
                    max_items_per_plot=max_items, bar_orientation=orientation, base_length=2)
    axes = [ax for fig in figs for ax in fig.axes]
    assert [sorted(_legend(ax)) for ax in axes] == [[u for u, at in BARS if at == n] for n in "abcde"]
    for fig in figs:
        _assert_in_place(fig)


def test_a_stack_part_without_a_value_in_a_subplot_still_needs_a_legend_where_it_has_one():
    """u2 is zero at node b, so the legend of b does not name it: a has its own."""
    df = _periods([("u1", "a"), ("u2", "a"), ("u1", "b"), ("u2", "b")], ["unit", "node"])
    df[("u2", "b")] = 0.0
    fig, = _figures(df, map_dimensions_for_plots=["t_ee", "b_su"])
    assert [_legend(ax) for ax in fig.axes] == [["u1", "u2"], ["u1"]]


def test_both_areas_of_an_item_with_both_signs_have_the_colour_of_its_legend_entry():
    fig, = _figures(_table([("u1",), ("u2",), ("u3",)], ["unit"], negative=True), map_dimensions_for_plots=["dt_e", "tt_s"])
    ax, = fig.axes
    assert len(ax.collections) == 6
    drawn = {tuple(c.get_facecolor()[0]) for c in ax.collections}
    assert drawn == {tuple(patch.get_facecolor()) for patch in ax.get_legend().get_patches()} and len(drawn) == 3


@pytest.mark.parametrize("legend", ["shared", "right"])
@pytest.mark.parametrize("area", AREAS)
def test_a_long_legend_in_capitals_is_inside_the_picture(area, legend):
    df = _table([(f"UNIT_NAME_IN_CAPITALS_{i}", n) for i in range(40) for n in "abc"], ["unit", "node"])
    for fig in _figures(df, area, map_dimensions_for_plots=["dt_ee", "tt_lu"], legend=legend, max_items_per_plot=0):
        assert max(len(_legend(ax)) for ax in fig.axes) == 40
        _assert_in_place(fig)


def test_a_shared_legend_taller_than_the_area_does_not_split_the_pages():
    """Forty entries are 7.6 inches, more than the area whatever the pages: both subplots stay on one."""
    df = _table([(f"u{i}", n) for i in range(40) for n in "ab"], ["unit", "node"])
    assert len(_figures(df, (9.0, 5.0), map_dimensions_for_plots=["dt_ee", "tt_lu"], legend="shared", max_items_per_plot=0)) == 1


def _tick_labels(ax) -> list:
    """The labels that are drawn: matplotlib also has ticks beyond the ends of the axis."""
    lo, hi = ax.get_xlim()
    return [t.get_window_extent() for at, t in zip(ax.get_xticks(), ax.get_xticklabels()) if t.get_text() and lo <= at <= hi]


def test_a_tall_legend_stays_in_its_place_when_no_label_reaches_it():
    """Values up to 9.6 million: the last tick drawn is 8,000,000, well inside, and 16,000,000 is one beyond the axis."""
    df = _periods([(f"c{i}", n) for i in range(4) for n in "ab"], ["item", "node"]).iloc[:1] * 0 + 2.4e6
    df.iloc[:, ::2] *= -1
    fig, = _figures(df, map_dimensions_for_plots=["t_ee", "b_su"], axis_bounds=[-10_600_000, 10_500_000])
    for ax in fig.axes:
        if ax.get_legend():
            gap = ax.get_legend().get_window_extent().x0 - ax.get_window_extent().x1
            assert gap == pytest.approx(0.15 * fig.dpi, abs=1)


@pytest.mark.parametrize("area", AREAS)
@pytest.mark.parametrize("legend", ["right", "all", "shared"])
@pytest.mark.parametrize("chart", ["bars", "lines"])
def test_a_tall_legend_does_not_cover_the_labels_of_the_last_tick(area, legend, chart):
    """The last tick of a horizontal axis is at its end (6,000,000; the date of the last step), its label stands half beyond
    it.  The legend of the 30 lines, or of the 3 bars of a flat subplot, reaches below the axis."""
    if chart == "bars":
        df = _periods([(u, n) for n in "abcd" for u in ("u1", "u2", "u3")], ["unit", "node"]).iloc[:1] * 0 + 5_000_000.0
        cfg = dict(map_dimensions_for_plots=["t_ee", "b_gu"], axis_bounds=[0, 6_040_000], xlabel="MWh")
    else:
        df = _table([(f"u{i}", n) for i in range(30) for n in "abcd"], ["unit", "node"], steps=9)
        df.index = pd.MultiIndex.from_tuples([("p1", f"2030-01-0{i}T00:00:00") for i in range(1, 10)], names=df.index.names)
        cfg = dict(map_dimensions_for_plots=["dt_ee", "tt_lu"], max_items_per_plot=0, base_length=2)
    for fig in _figures(df, area, legend=legend, **cfg):
        _assert_in_place(fig)
        boxes = [ax.get_legend().get_window_extent() for ax in fig.axes if ax.get_legend()]
        labels = [label for ax in fig.axes for label in _tick_labels(ax)]
        assert any(label.x1 > ax.get_window_extent().x1 for ax in fig.axes for label in _tick_labels(ax))
        for box in boxes:
            for label in labels:
                assert min(box.x1, label.x1) - max(box.x0, label.x0) <= 1 or min(box.y1, label.y1) - max(box.y0, label.y0) <= 1


# ---------------------------------------------------------------------------
#  What is too small to be seen is blank in the drawing, but it has its name
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("legend", ["right", "all", "shared"])
@pytest.mark.parametrize("colours", [{}, {"color_entity_class": "unit"}])
@pytest.mark.parametrize("chart", ["horizontal", "vertical", "areas", "weekly"])
def test_a_stack_part_too_small_to_be_seen_is_in_the_legend(chart, colours, legend):
    """u2 has 1e-6 beside the 1000 of u1 at node a, and at node b, whose whole stack is 1e-6 and 2e-6, it is not alone.  Blank
    is the drawing of bars; the legend names both units at both nodes, and the bar labels stay."""
    df = _periods([("u1", "a"), ("u2", "a"), ("u1", "b"), ("u2", "b")], ["unit", "node"])
    df[:] = [[1000.0, 1e-6, 1e-6, 2e-6]] * 2
    settings = dict(legend=legend, axis_bounds="shared", skip_data_with_only_zeroes=True, **colours)
    if chart in ("horizontal", "vertical"):
        fig, = _figures(df, map_dimensions_for_plots=["t_ee", "b_su"], bar_orientation=chart, **settings)
        bars = [[p for p in ax.patches if p.get_width() * p.get_height()] for ax in fig.axes]
        assert [len(drawn) for drawn in bars] == [2, 0]                 # u1 at a in both steps
        ticks = [ax.get_yticklabels() if chart == "horizontal" else ax.get_xticklabels() for ax in fig.axes]
        assert [sorted(t.get_text() for t in labels) for labels in ticks] == [["t00", "t01"]] * 2
    else:
        df.index = pd.MultiIndex.from_tuples([("p1", "t00"), ("p1", "t01")], names=["period", "time"])
        more = {"time_average_duration": 1} if chart == "weekly" else {}
        fig, = _figures(df, map_dimensions_for_plots=["dt_ee", "ti_su" if more else "tt_su"], **more, **settings)
    shown = [sorted(_legend(ax)) for ax in fig.axes]
    assert shown == {"right": [[], ["u1", "u2"]], "all": [["u1", "u2"]] * 2, "shared": [[], ["u1", "u2"]]}[legend]


def test_the_shipped_loss_of_load_plots_name_a_node_whose_bar_cannot_be_seen():
    """The values of ev_battery and east in one of the test models: 11,458 MWh a period beside 8.7 million.  The bars of one scenario
    stack the periods at the name of the node; those of a comparison name the scenarios."""
    from pathlib import Path

    import flextool
    from flextool._yaml_file import load_yaml_file
    from flextool.plot_outputs.config import plot_config
    from flextool.scenario_comparison.plan_union import derive_comparison_config

    plots = load_yaml_file(Path(flextool.__file__).parent / "schemas" / "default_plots.yaml")["plots"]
    config = plot_config(plots["Loss of load (upward slack)"]["node_slack_up_d_e"]["default"])
    index = pd.Index([f"p{y}" for y in (2020, 2025, 2030, 2035)], name="period")
    values = pd.DataFrame({"east": 8.7e6, "ev_battery": 11458.0}, index=index)
    fig = build_figure_from_plan(live_plan(values.rename_axis(columns="node"), config, "Loss of load"))
    ax, = fig.axes
    assert sorted(t.get_text() for t in ax.get_yticklabels()) == ["east", "ev_battery"]
    assert _legend(ax) == list(index) and len([p for p in ax.patches if p.get_width() * p.get_height()]) == 4
    both = pd.concat({"S1": values, "S2": values * [1, 0]}, axis=1, names=["scenario", "node"])
    fig = build_figure_from_plan(live_plan(both, derive_comparison_config(config), "Loss of load"))
    ax, = fig.axes
    assert {t.get_text().split(" | ")[0] for t in ax.get_yticklabels()} == {"east", "ev_battery"}
    assert _legend(ax) == ["S1", "S2"]
