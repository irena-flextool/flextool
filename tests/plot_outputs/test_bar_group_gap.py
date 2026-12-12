"""Horizontal grouped bars: the gap between the groups of two categories is twice the gap between the bars of a
group (plot_bars_detail.GROUP_GAP_FRACTION = 2 × BAR_GAP_FRACTION), also where the groups fill their slots.

Fixture: units A and B, capacity columns existing and total, value labels on (bars 2.5 × 0.24 / 4.3 = 0.1395 in
thick — the reference bar fits four to the 0.24 in baseline slot with three 10 % gaps — gap 0.1 of that).  Two bars
and their gap, 0.1395 · 2.1 = 0.293 in, exceed the slot floor, so each slot holds the group and the group gap: the
bars of a group 0.01395 in apart, the groups 0.0279 in apart.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from flextool.plot_outputs.config import PlotConfig  # noqa: E402
from flextool.plot_outputs.plan import build_figure_from_plan, compute_live_plan  # noqa: E402


def _bar_edges(fig) -> list[tuple[float, float]]:
    """(bottom, top) of every drawn bar, bottom up, in the axes' data units (inches of the slots)."""
    ax = fig.axes[0]
    edges = [(p.get_y(), p.get_y() + p.get_height()) for p in ax.patches if p.get_width() != 0]
    return sorted(edges)


def test_the_gap_between_groups_is_twice_the_gap_within_one() -> None:
    index = pd.MultiIndex.from_tuples([("A", "p1"), ("B", "p1")], names=["unit", "period"])
    df = pd.DataFrame({"existing": [100.0, 50.0], "total": [120.0, 60.0]}, index=index)
    df.columns.name = "parameter"
    cfg = PlotConfig(map_dimensions_for_plots=["ed_p", "bu_g"], value_label="dynamic")
    fig = build_figure_from_plan(compute_live_plan(df, cfg, "Capacity"), 0)
    edges = _bar_edges(fig)
    assert len(edges) == 4
    gaps = [edges[i + 1][0] - edges[i][1] for i in range(3)]
    bar = 2.5 * 0.24 / 4.3
    within, between = 0.1 * bar, 0.2 * bar
    # Bottom up: a group's two bars, the gap to the next group, the next group's two bars.
    assert gaps[0] == pytest.approx(within, rel=1e-3) and gaps[2] == pytest.approx(within, rel=1e-3)
    assert gaps[1] == pytest.approx(between, rel=1e-3)
    # The tick label of each category sits at the centre of its group.
    ax = fig.axes[0]
    centres = [(edges[0][0] + edges[1][1]) / 2, (edges[2][0] + edges[3][1]) / 2]
    assert sorted(ax.get_yticks()) == pytest.approx(centres, rel=1e-6)
