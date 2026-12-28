"""A value axis set with ``axis_bounds`` is the one that is drawn: in the image files and in the viewer, in time charts and
bars, whatever the row window, the page, and the ranges of the other ticked scenarios.  Without it, a time chart has the range
of its whole timeline (5 % of room on either side), which the ticked scenarios widen."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flextool.plot_outputs.config import plot_config
from flextool.plot_outputs.fit_area import page_to_area
from flextool.plot_outputs.plan import build_figure_from_plan
from flextool.plot_outputs.shared_manifest import ManifestAccumulator, apply_manifest_to_plan
from tests._support.plot_figures import live_plan, result_figures

#: Nodes a, b, c with units u1 and u2: from 0 to 10, 20, 40 (u1) and 1 (u2) over 20 steps.
TOPS = {"a": 10.0, "b": 20.0, "c": 40.0}
RULES = {"lines": ["dt_ee", "tt_lu"], "stack": ["dt_ee", "tt_su"], "weekly": ["dt_ee", "ti_lu"], "bars": ["dt_ee", "bb_gu"]}


def _table(factor: float = 1.0) -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples([("p1", f"t{i:02d}") for i in range(20)], names=["period", "time"])
    columns = {(u, n): np.linspace(0, top if u == "u1" else 1.0, 20) * factor for n, top in TOPS.items() for u in ("u1", "u2")}
    return pd.DataFrame(columns, index=index).rename_axis(columns=["unit", "node"])


def _config(chart: str, **settings):
    return plot_config({"map_dimensions_for_plots": RULES[chart], "max_items_per_plot": 0, "max_items_per_subplot_column": 0,
                        **({"time_average_duration": 1} if chart == "weekly" else {}), **settings})


def _axes(chart: str, how: str, **settings) -> list:
    """The subplots drawn into the image files (first 8 steps), or by the viewer on a small plot area (a subplot per page)
    with a second scenario ticked whose values are three times as large."""
    cfg = _config(chart, **settings)
    if how == "png":
        return [ax for _, fig in result_figures(_table(), cfg, plot_rows=(0, 8)) for ax in fig.axes]
    plan, manifest = live_plan(_table(), cfg, "plot"), ManifestAccumulator("unused")
    manifest.add_plan("k", "s", live_plan(_table(3.0), cfg, "plot"), "other")
    apply_manifest_to_plan(plan, manifest.data, "k", "s", scenarios={"other"})
    paged = page_to_area(plan, 8.0, 4.0)
    assert paged.total_file_count == 3
    return [ax for i in range(3) for ax in build_figure_from_plan(paged, i, (0, 8), (8.0, 4.0)).axes]


def _ranges(chart: str, how: str, **settings) -> list[tuple]:
    return [pytest.approx(ax.get_xlim() if chart == "bars" else ax.get_ylim()) for ax in _axes(chart, how, **settings)]


@pytest.mark.parametrize("how", ["png", "viewer"])
@pytest.mark.parametrize("chart", RULES)
@pytest.mark.parametrize("bounds, expected", [
    ([0, 500], [(0, 500)] * 3),
    ([[-5, 20]], [(-5, 20)] * 3),
    ([[0, 100], [-3, 7], [0, 200]], [(0, 100), (-3, 7), (0, 200)]),
])
def test_a_configured_axis_is_drawn_as_it_is_set(chart, how, bounds, expected):
    assert _ranges(chart, how, axis_bounds=bounds) == expected
    assert _ranges(chart, how, axis_scale_min_max=bounds) == expected


@pytest.mark.parametrize("how", ["png", "viewer"])
@pytest.mark.parametrize("chart, top", [("lines", 40), ("stack", 41), ("weekly", 40), ("bars", 40)])
def test_shared_is_one_axis_over_the_subplots_of_the_plot_shown(chart, how, top):
    """0 to the largest value (of a stack 40 + 1), over the whole timeline, not only the 8 steps drawn, and not that of the
    other ticked scenario."""
    assert _ranges(chart, how, axis_bounds="shared") == [(0, top)] * 3


@pytest.mark.parametrize("bounds", [None, "independent", [], [[], [], []], [[3, 3]]])
def test_without_a_bound_the_axis_is_that_of_the_whole_timeline(bounds):
    """5 % of room: a 0..10 -> -0.5..10.5; with the other scenario ticked, three times that."""
    own = [(-top / 20, top * 1.05) for top in TOPS.values()]
    assert _ranges("lines", "png", axis_bounds=bounds) == own
    assert _ranges("lines", "viewer", axis_bounds=bounds) == [(3 * lo, 3 * hi) for lo, hi in own]


@pytest.mark.parametrize("how", ["png", "viewer"])
def test_a_subplot_without_a_bound_beside_others_with_one(how):
    factor = 1 if how == "png" else 3
    assert _ranges("lines", how, axis_bounds=[[0, 100], [], [0, 200]]) == [(0, 100), (-1 * factor, 21 * factor), (0, 200)]
    assert _ranges("lines", how, axis_bounds=[[0, 100], [0, 200]])[2] == (-2 * factor, 42 * factor)


@pytest.mark.parametrize("how", ["png", "viewer"])
@pytest.mark.parametrize("chart", ["lines", "bars"])
def test_labels_and_tick_formats_per_subplot_stay_with_their_subplot(chart, how):
    axes = _axes(chart, how, ylabel=["A", "B", "C"], xlabel=["X", "Y", "Z"], axis_tick_format=[".0%", ".1f", ".3f"])
    assert [ax.get_ylabel() for ax in axes] == ["A", "B", "C"] and [ax.get_xlabel() for ax in axes] == ["X", "Y", "Z"]
    for ax in axes:
        ax.figure.draw_without_rendering()
    ends = [[t.get_text() for t in (ax.get_xticklabels() if chart == "bars" else ax.get_yticklabels())][-1] for ax in axes]
    assert ends[0].endswith("%") and [len(end.split(".")[1]) for end in ends[1:]] == [1, 3]


def test_the_labels_of_a_wide_configured_axis_leave_room_for_the_unit():
    for chart in ("lines", "stack"):
        for ax in _axes(chart, "png", axis_bounds=[0, 5_000_000], ylabel="MWh/h", subplots_per_row=1):
            ax.figure.draw_without_rendering()
            assert ax.yaxis.label.get_window_extent().x0 >= 0
