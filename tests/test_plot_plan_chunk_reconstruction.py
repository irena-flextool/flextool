"""The parts of a subplot with more bars, or lines, than ``max_items_per_plot``: each shows its own items only."""

from __future__ import annotations

import pandas as pd

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.plan import build_figure_from_plan
from tests._support.plot_figures import live_plan


class TestBarChunks:
    """Bar labels r0 .. r4 (rows) under the outer labels g1, g2 in the subplots A, B; one stack part.  The value at row i of
    group j of subplot k is 100 k + 10 j + i."""

    @staticmethod
    def _plan(max_items: int, subplots=("A", "B"), dims=("d_eee", "b_ues")):
        columns = pd.MultiIndex.from_product([subplots, ["g1", "g2"], ["x"]], names=["sub", "outer", "part"])
        df = pd.DataFrame([[100.0 * k + 10 * j + i for k in range(len(subplots)) for j in (1, 2)] for i in range(5)],
                          index=pd.Index([f"r{i}" for i in range(5)], name="bar"), columns=columns)
        return live_plan(df, PlotConfig(map_dimensions_for_plots=list(dims), max_items_per_plot=max_items,
                                                subplots_per_row=1, max_subplots_per_file=1), "test")

    def test_split_by_outer_labels_then_by_rows(self):
        """10 bars in a subplot: with at most 5, a part per outer label; with at most 2, those in rows of 2, 2, 1."""
        assert [sub.title for sub in self._plan(10).subplots] == ["A", "B"]
        assert [sub.title for sub in self._plan(5).subplots] == ["A_1", "A_2", "B_1", "B_2"]
        plan = self._plan(2)
        assert [sub.title for sub in plan.subplots][:6] == ["A_1.1", "A_1.2", "A_1.3", "A_2.1", "A_2.2", "A_2.3"]
        assert plan.total_file_count == 12

    def test_each_part_draws_its_own_bars(self):
        plan = self._plan(2)
        drawn = []
        for file in range(plan.total_file_count):
            ax = build_figure_from_plan(plan, file).axes[0]
            labels = [t.get_text() for t in ax.get_yticklabels()]
            bars = [p for p in ax.patches if p.get_width() and p.get_height()]      # not the legend entries
            drawn.append(dict(zip(labels, [p.get_width() for p in bars], strict=True)))
        assert drawn[:4] == [{"g1 | r1": 11, "g1 | r0": 10}, {"g1 | r3": 13, "g1 | r2": 12}, {"g1 | r4": 14},
                             {"g2 | r1": 21, "g2 | r0": 20}]
        assert drawn[-1] == {"g2 | r4": 124}

    def test_a_subplot_without_a_title_is_split_too(self):
        """Without a subplot level, the 5 bars of each outer label g1, g2 (over A and B) are a part each, numbered."""
        plan = self._plan(5, dims=("d_eee", "b_mes"))
        assert [(sub.title, len(sub.rows), len(sub.series)) for sub in plan.subplots] == [("1/2", 5, 1), ("2/2", 5, 1)]

    def test_subplots_are_ordered_without_case(self):
        assert [sub.title for sub in self._plan(10, ("zeta", "alpha", "Beta")).subplots] == ["alpha", "Beta", "zeta"]


class TestTimeChunks:
    """A time chart's plan: two nodes with six units each, the value of unit k of node j at step i is 100 j + 10 k + i;
    at most three lines per subplot, so each node has two subplots."""

    @staticmethod
    def _plan(nodes):
        columns = pd.MultiIndex.from_product([nodes, [f"u{k}" for k in range(6)]], names=["node", "unit"])
        index = pd.MultiIndex.from_product([["p1"], [f"t{i}" for i in range(4)]], names=["period", "time"])
        df = pd.DataFrame([[100.0 * j + 10 * k + i for j in range(len(nodes)) for k in range(6)] for i in range(4)],
                          index=index, columns=columns)
        cfg = PlotConfig(map_dimensions_for_plots=["dt_ee", "tt_ul"], max_items_per_plot=3, max_subplots_per_file=10)
        return live_plan(df, cfg, "test")

    def test_each_part_has_only_its_lines(self):
        plan = self._plan(["A", "B"])
        assert [(sub.title, sub.values) for sub in plan.subplots] == [
            ("A_1", ["A"]), ("A_2", ["A"]), ("B_1", ["B"]), ("B_2", ["B"])]
        fig = build_figure_from_plan(plan)
        first = [{line.get_label(): line.get_ydata()[0] for line in ax.lines} for ax in fig.axes]
        assert first == [{"u0": 0, "u1": 10, "u2": 20}, {"u3": 30, "u4": 40, "u5": 50},
                         {"u0": 100, "u1": 110, "u2": 120}, {"u3": 130, "u4": 140, "u5": 150}]

    def test_subplots_are_ordered_without_case(self):
        plan = self._plan(["zeta", "alpha", "Beta"])
        assert [sub.title for sub in plan.subplots[::2]] == ["alpha_1", "Beta_1", "zeta_1"]
