"""Simple (non-stacked, non-grouped) bar charts colored by entity class.

Covers the ``color_entity_class`` → simple-bar coloring path: the resolver
that maps an entity class to the column/index level carrying it, the map
build, the per-bar color lookup, and an end-to-end render where the bars
take their entity colors instead of the default steelblue.
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.orchestrator import prepare_plot_data
from flextool.plot_outputs.plan._bar_plan import resolve_color_bar_level, simple_bar_colors
from flextool.plot_outputs.plot_bars import BarSubplot, _bar_colors
from flextool.plot_outputs.plot_bars_detail import DEFAULT_SIMPLE_BAR_COLOR

RED = "#ff0000"
GREEN = "#00ff00"
STEELBLUE_RGB = to_rgb(DEFAULT_SIMPLE_BAR_COLOR)


# ---------------------------------------------------------------------------
# resolve_color_bar_level — engine-owned level-name → class map
# ---------------------------------------------------------------------------

class TestResolveColorBarLevel:
    def test_process_resolves_for_unit(self):
        assert resolve_color_bar_level(["process", "node"], "unit") == "process"

    def test_process_resolves_for_connection(self):
        # 'process' masks both unit and connection.
        assert resolve_color_bar_level(["process", "node"], "connection") == "process"

    def test_node_resolves_for_node(self):
        assert resolve_color_bar_level(["process", "node"], "node") == "node"

    def test_source_and_sink_count_as_node(self):
        assert resolve_color_bar_level(["source"], "node") == "source"
        assert resolve_color_bar_level(["sink"], "node") == "sink"

    def test_first_match_wins_on_tie(self):
        # Two node-bearing levels — first in order wins (simple tiebreak).
        assert resolve_color_bar_level(["source", "sink"], "node") == "source"

    def test_no_match_returns_none(self):
        assert resolve_color_bar_level(["node"], "unit") is None

    def test_no_class_returns_none(self):
        assert resolve_color_bar_level(["process"], None) is None

    def test_group_meta_matches_group_and_node_group_levels(self):
        # 'group' is a mixed hint (nodeGroup + flowGroup) — it matches a
        # 'group' level and the reserve plot's 'node_group' level.
        assert resolve_color_bar_level(["reserve", "updown", "group"], "group") == "group"
        assert resolve_color_bar_level(
            ["reserve", "updown", "node_group"], "group") == "node_group"

    def test_node_group_level_does_not_match_unit(self):
        assert resolve_color_bar_level(["reserve", "node_group"], "unit") is None


# ---------------------------------------------------------------------------
# simple_bar_colors — the labels of the colour level against the plot settings
# ---------------------------------------------------------------------------

class TestSimpleBarColors:
    def test_listed_labels_first_in_their_colors(self):
        colors = simple_bar_colors(["u1", "u2", "u3"], "unit", {"entities": {"unit": {"u2": GREEN, "u1": RED}}})
        assert list(colors) == ["u2", "u1", "u3"]
        assert colors["u1"] == pytest.approx(to_rgb(RED))
        assert colors["u2"] == pytest.approx(to_rgb(GREEN))

    def test_process_is_a_unit_or_a_connection(self):
        tpl = {"entities": {"unit": {"u1": RED}, "connection": {"c1": GREEN}}}
        colors = simple_bar_colors(["u1", "c1"], "process", tpl)
        assert colors["u1"] == pytest.approx(to_rgb(RED))
        assert colors["c1"] == pytest.approx(to_rgb(GREEN))

    def test_group_is_a_node_group_or_a_flow_group(self):
        tpl = {"entities": {"nodeGroup": {"ng1": RED}, "flowGroup": {"fg1": GREEN}}}
        colors = simple_bar_colors(["ng1", "fg1"], "group", tpl)
        assert colors["ng1"] == pytest.approx(to_rgb(RED))
        assert colors["fg1"] == pytest.approx(to_rgb(GREEN))


# ---------------------------------------------------------------------------
# _bar_colors — per-bar colour from the right place
# ---------------------------------------------------------------------------

class TestBarColors:
    """Bars r1, r2 under the outer label (n1, u1): the slots are (group 0, bar 0) and (group 0, bar 1)."""

    @staticmethod
    def _colors(level, color_label=None):
        sub = BarSubplot(None, [("r1",), ("r2",)], [("n1", "u1")], [()], np.ones((2, 1, 1)), color_label)
        colors = {"u1": (1.0, 0.0, 0.0), "r2": (0.0, 1.0, 0.0)}
        return _bar_colors(sub, [(0, 0), (0, 1)], ["row"], ["node", "process"], level, colors)

    def test_outer_label(self):
        assert self._colors("process") == [(1.0, 0.0, 0.0)] * 2

    def test_bar_label_and_the_default_for_one_without_a_color(self):
        assert self._colors("row") == [DEFAULT_SIMPLE_BAR_COLOR, (0.0, 1.0, 0.0)]

    def test_the_label_of_the_whole_subplot(self):
        assert self._colors("sub", "u1") == [(1.0, 0.0, 0.0)] * 2

    def test_no_color_level(self):
        assert self._colors(None) == DEFAULT_SIMPLE_BAR_COLOR


# ---------------------------------------------------------------------------
# End-to-end render: bars take entity colors, not steelblue
# ---------------------------------------------------------------------------

def _flow_df():
    """unit→node flow shape: period index, [process, node] columns."""
    cols = pd.MultiIndex.from_tuples(
        [("u1", "n1"), ("u2", "n1")], names=["process", "node"]
    )
    index = pd.Index(["2020", "2021"], name="period")
    return pd.DataFrame(
        np.array([[10.0, 20.0], [12.0, 22.0]]), index=index, columns=cols
    )


def _write_template(tmp_path):
    p = tmp_path / "plot_settings.yaml"
    p.write_text(
        "entities:\n  unit:\n    u1: '%s'\n    u2: '%s'\n" % (RED, GREEN)
    )
    return p


def _bar_facecolors(figures):
    colors = set()
    for _name, fig in figures:
        for ax in fig.axes:
            for patch in ax.patches:
                if isinstance(patch, Rectangle):
                    w, h = patch.get_width(), patch.get_height()
                    if w and h:  # a real bar, not a spine artifact
                        colors.add(tuple(round(c, 3) for c in patch.get_facecolor()[:3]))
    return colors


class TestEndToEndColoring:
    def test_period_variant_colors_bars_by_unit(self, tmp_path):
        # 'p' variant: unit is the expand level → per-bar color.
        df = _flow_df()
        cfg = PlotConfig(
            plot_name="unit to node",
            map_dimensions_for_plots=["d_ee", "b_eu"],
            color_entity_class="unit",
        )
        figures, total = prepare_plot_data(
            df, cfg, plot_name="unit to node", color_path=_write_template(tmp_path)
        )
        assert total >= 1
        colors = _bar_facecolors(figures)
        assert tuple(round(c, 3) for c in to_rgb(RED)) in colors
        assert tuple(round(c, 3) for c in to_rgb(GREEN)) in colors
        assert tuple(round(c, 3) for c in STEELBLUE_RGB) not in colors

    def test_total_variant_colors_bars_by_unit(self, tmp_path):
        # 'a' variant: period summed, unit becomes the bar (row index).
        df = _flow_df()
        cfg = PlotConfig(
            plot_name="unit to node total",
            map_dimensions_for_plots=["d_ee", "y_be"],
            color_entity_class="unit",
        )
        figures, total = prepare_plot_data(
            df, cfg, plot_name="unit to node total",
            color_path=_write_template(tmp_path),
        )
        assert total >= 1
        colors = _bar_facecolors(figures)
        assert tuple(round(c, 3) for c in to_rgb(RED)) in colors
        assert tuple(round(c, 3) for c in to_rgb(GREEN)) in colors
        assert tuple(round(c, 3) for c in STEELBLUE_RGB) not in colors

    def test_without_color_entity_class_bars_stay_default(self, tmp_path):
        df = _flow_df()
        cfg = PlotConfig(
            plot_name="unit to node",
            map_dimensions_for_plots=["d_ee", "b_eu"],
        )
        figures, _ = prepare_plot_data(
            df, cfg, plot_name="unit to node", color_path=_write_template(tmp_path)
        )
        colors = _bar_facecolors(figures)
        assert tuple(round(c, 3) for c in STEELBLUE_RGB) in colors
        assert tuple(round(c, 3) for c in to_rgb(RED)) not in colors

    def test_subplot_level_colors_each_subplot(self, tmp_path):
        # Reserve-slack shape: bars are (reserve, updown), the node group is
        # the SUBPLOT — color each subplot's bars by its group. Exercises the
        # live path's re-attach of the dropped subplot level.
        cols = pd.MultiIndex.from_tuples(
            [("primary", "up", "g1"), ("primary", "up", "g2"),
             ("primary", "down", "g1"), ("primary", "down", "g2")],
            names=["reserve", "updown", "group"],
        )
        df = pd.DataFrame(
            np.array([[5.0, 7.0, 3.0, 2.0], [6.0, 8.0, 4.0, 2.5]]),
            index=pd.Index(["2020", "2021"], name="period"), columns=cols,
        )
        p = tmp_path / "plot_settings.yaml"
        p.write_text("entities:\n  nodeGroup:\n    g1: '%s'\n    g2: '%s'\n" % (RED, GREEN))
        cfg = PlotConfig(
            plot_name="reserve", map_dimensions_for_plots=["d_eeg", "y_bbu"],
            color_entity_class="group",
        )
        figures, total = prepare_plot_data(df, cfg, plot_name="reserve", color_path=p)
        assert total >= 1
        colors = _bar_facecolors(figures)
        assert tuple(round(c, 3) for c in to_rgb(RED)) in colors
        assert tuple(round(c, 3) for c in to_rgb(GREEN)) in colors
        assert tuple(round(c, 3) for c in STEELBLUE_RGB) not in colors

    def test_file_level_colors_each_file(self, tmp_path):
        # NodeGroup-indicators shape: the node group is the FILE-split dim
        # (one file per group), parameter is the subplot, period is the bar.
        # Each file's bars take that group's color.
        idx = pd.MultiIndex.from_tuples(
            [("g1", "2020"), ("g1", "2021"), ("g2", "2020"), ("g2", "2021")],
            names=["group", "period"],
        )
        df = pd.DataFrame(
            np.array([[0.3, 10.0], [0.4, 11.0], [0.5, 12.0], [0.6, 13.0]]),
            index=idx, columns=pd.Index(["VRE_share", "inflow"], name="param"),
        )
        p = tmp_path / "plot_settings.yaml"
        p.write_text("entities:\n  nodeGroup:\n    g1: '%s'\n    g2: '%s'\n" % (RED, GREEN))
        cfg = PlotConfig(
            plot_name="indicators", map_dimensions_for_plots=["gd_p", "fb_u"],
            color_entity_class="group",
        )
        figures, total = prepare_plot_data(df, cfg, plot_name="indicators", color_path=p)
        assert total == 2  # one file per group
        colors = _bar_facecolors(figures)
        assert tuple(round(c, 3) for c in to_rgb(RED)) in colors
        assert tuple(round(c, 3) for c in to_rgb(GREEN)) in colors
        assert tuple(round(c, 3) for c in STEELBLUE_RGB) not in colors

    def test_process_variant_colors_units_and_connections(self, tmp_path):
        # process_co2 shape: a 'process' bar level mixing a unit and a
        # connection; color_entity_class: process resolves each against its
        # own class section.
        cols = pd.MultiIndex.from_tuples(
            [("unit", "u1", "co2", "n1"), ("connection", "c1", "co2", "n1")],
            names=["type", "process", "commodity", "node"],
        )
        df = pd.DataFrame(
            np.array([[10.0, 20.0], [12.0, 22.0]]),
            index=pd.Index(["2020", "2021"], name="period"), columns=cols,
        )
        p = tmp_path / "plot_settings.yaml"
        p.write_text(
            "entities:\n  unit:\n    u1: '%s'\n  connection:\n    c1: '%s'\n"
            % (RED, GREEN)
        )
        cfg = PlotConfig(
            plot_name="process co2",
            map_dimensions_for_plots=["d_eeee", "b_xbxx"],
            color_entity_class="process",
        )
        figures, total = prepare_plot_data(
            df, cfg, plot_name="process co2", color_path=p
        )
        assert total >= 1
        colors = _bar_facecolors(figures)
        assert tuple(round(c, 3) for c in to_rgb(RED)) in colors      # unit u1
        assert tuple(round(c, 3) for c in to_rgb(GREEN)) in colors    # connection c1
        assert tuple(round(c, 3) for c in STEELBLUE_RGB) not in colors
