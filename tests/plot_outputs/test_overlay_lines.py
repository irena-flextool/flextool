"""Stacked time charts with overlay lines (plot setting ``overlay_lines``) and the ramp envelope plots built on them.

Fixture: one node ``n``, two steps, the ramp envelope bands of the table (MW): units_up [10, 20], storage_up [5, 5],
units_down [-8, -6], storage_down [-2, -4], ramp_net_load [3, -1], ramp_demand [2, 1].  By hand: the up stack tops at
units + storage = [15, 25], the down stack bottoms at [-10, -10]; units nearest zero, storage outermost (the order of
``categories.ramp_envelope_bands``: connections_up, vre_up, storage_up, units_up, ramp_demand, ramp_net_load,
connections_down, vre_down, storage_down, units_down); the two ramps are lines (demand solid, net load dotted), not stacked; the legend reads
storage_up, units_up, ramp_demand, ramp_net_load, units_down, storage_down.
"""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402

from flextool._resources import package_data_path  # noqa: E402
from flextool.plot_outputs.config import PlotConfig  # noqa: E402

BANDS = {"units_up": [10.0, 20.0], "storage_up": [5.0, 5.0], "units_down": [-8.0, -6.0],
         "storage_down": [-2.0, -4.0], "ramp_net_load": [3.0, -1.0], "ramp_demand": [2.0, 1.0]}
LEGEND = ["storage_up", "units_up", "ramp_demand", "ramp_net_load", "units_down", "storage_down"]
OVERLAY = {"ramp_demand": "solid", "ramp_net_load": "dotted"}


def _frame() -> pd.DataFrame:
    columns = pd.MultiIndex.from_tuples([("n", band) for band in BANDS], names=["node", "band"])
    index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    return pd.DataFrame(np.array(list(BANDS.values())).T, index=index, columns=columns)


def _cfg(**extra) -> PlotConfig:
    return PlotConfig(map_dimensions_for_plots=["dt_ep", "tt_us"], color_category="ramp_envelope_bands",
                      overlay_lines=dict(OVERLAY), legend="all", **extra)


def _check_figure(fig) -> None:
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == LEGEND
    lines = {ln.get_label(): ln for ln in ax.get_lines()}
    assert set(lines) == {"ramp_demand", "ramp_net_load"}
    assert lines["ramp_net_load"].get_linestyle() == ":" and lines["ramp_demand"].get_linestyle() == "-"
    assert list(lines["ramp_net_load"].get_ydata()) == [3.0, -1.0]
    assert list(lines["ramp_demand"].get_ydata()) == [2.0, 1.0]
    # The outermost areas reach the cumulative room: storage_up tops at [15, 25], storage_down at [-10, -10].
    areas = {c.get_label(): c for c in ax.collections}
    up = areas["storage_up"].get_paths()[0].vertices[:, 1]
    down = areas["storage_down"].get_paths()[0].vertices[:, 1]
    assert up.max() == 25.0 and set(np.round(up, 9)) == {10.0, 15.0, 20.0, 25.0}   # from the units' top
    assert down.min() == -10.0 and set(np.round(down, 9)) == {-8.0, -6.0, -10.0}   # from the units' bottom


def test_plan_stacks_the_bands_and_draws_the_ramps_dotted(tmp_path) -> None:
    from flextool.plot_outputs.plan import _add_y_buffer, build_figure_from_plan, compute_live_plan, \
        load_plot_plan, save_plot_plan

    plan = compute_live_plan(_frame(), _cfg(), "Ramp envelope")
    assert plan.chart_type == "stack" and plan.overlay_lines == OVERLAY
    # The y range: the stacks (−10 … 25), not the sum of every series.
    assert plan.subplot_y_ranges == [_add_y_buffer(-10.0, 25.0)]
    _check_figure(build_figure_from_plan(plan, 0, (0, 2)))
    save_plot_plan(plan, tmp_path, "node_ramp_envelope_dt_ep", "debug")
    loaded = load_plot_plan(tmp_path, "node_ramp_envelope_dt_ep", "debug")
    assert loaded.overlay_lines == OVERLAY
    _check_figure(build_figure_from_plan(loaded, 0, (0, 2)))


def test_a_plan_without_overlay_lines_does_not_carry_the_key(tmp_path) -> None:
    from flextool.plot_outputs.plan import compute_live_plan, save_plot_plan

    cfg = PlotConfig(map_dimensions_for_plots=["dt_ep", "tt_us"], color_category="ramp_envelope_bands")
    save_plot_plan(compute_live_plan(_frame(), cfg, "Plain stack"), tmp_path, "k", "default")
    assert "overlay_lines" not in (tmp_path / "k__default_plan.json").read_text(encoding="utf-8")


def test_png_path_draws_the_same(tmp_path) -> None:
    """The PNG writer orders the stack by the plot settings (as the plan does), not alphabetically."""
    from flextool.plot_outputs.color_template import load_color_template
    from flextool.plot_outputs.plot_lines import build_stack_figures

    figs, count = build_stack_figures(_frame(), "Ramp envelope", "", [1], [0], rows=(0, 2),
                                      color_template=load_color_template(), category="ramp_envelope_bands",
                                      overlay_lines=dict(OVERLAY))
    assert count == 1
    _check_figure(figs[0][1])


def test_shared_axis_bounds_leave_the_lines_out_of_the_stack() -> None:
    """Shared bounds of a stack with a subplot per node: the stacks (up 25, down −10) and the line above them
    (30); without overlay lines the ramps are parts of the stacks: up 10 + 5 + 30 + 2 = 47 at t1, down
    −6 − 4 − 1 = −11 at t2."""
    from flextool.plot_outputs.orchestrator import _resolve_shared_axis_bounds

    df = _frame()
    df[("n", "ramp_net_load")] = [30.0, -1.0]   # a line above the stack widens the range by itself
    assert _resolve_shared_axis_bounds(df, "shared", [1], [0], True, OVERLAY) == [(-10.0, 30.0)]
    assert _resolve_shared_axis_bounds(df, "shared", [1], [0], True) == [(-11.0, 47.0)]


def test_unknown_line_style_is_ignored_with_a_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        cfg = PlotConfig(overlay_lines={"ramp_net_load": "wavy", "ramp_demand": "dotted"})
    assert cfg.overlay_lines == {"ramp_demand": "dotted"}
    assert "wavy" in caplog.text
    assert PlotConfig(overlay_lines=["ramp_net_load"]).overlay_lines is None


def test_a_project_file_without_the_section_takes_the_bundled_one() -> None:
    from flextool.plot_outputs.color_template import category_section, resolve_label_color

    project = {"categories": {"node_flows": {"Inflow": "#7dd87a"}}}
    assert resolve_label_color("units_up", project, category="ramp_envelope_bands") == pytest.approx(
        (0x8c / 255, 0x56 / 255, 0x4b / 255))
    own_empty = {"categories": {"ramp_envelope_bands": {}}}
    assert resolve_label_color("units_up", own_empty, category="ramp_envelope_bands") is None
    assert category_section({}, "ramp_envelope_bands") == {}


def test_the_shipped_ramp_envelope_plots_use_it() -> None:
    plots = yaml.safe_load(package_data_path("schemas/default_plots.yaml").read_text(encoding="utf-8"))["plots"]
    for entry, key in (("NodeGroup ramp envelope", "nodeGroup_ramp_envelope_dt_gp"),
                       ("Node ramp envelope", "node_ramp_envelope_dt_ep")):
        setting = plots[entry][key]["debug"]
        assert setting["map_dimensions_for_plots"][1].endswith("s")
        assert setting["overlay_lines"] == OVERLAY and setting["color_category"] == "ramp_envelope_bands"
    settings = yaml.safe_load(package_data_path("schemas/default_plot_settings.yaml").read_text(encoding="utf-8"))
    assert list(settings["categories"]["ramp_envelope_bands"]) == [
        "connections_up", "vre_up", "storage_up", "units_up", "ramp_demand", "ramp_net_load",
        "connections_down", "vre_down", "storage_down", "units_down"]
