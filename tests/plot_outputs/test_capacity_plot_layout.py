"""Capacity plots: the capacity kind as subplots (in ``subplot_order``), the periods as grouped bars, the units as
rows that flow on to the next subplot when the subplot's bars exceed ``max_items_per_plot``; in comparison the
scenario × period groups take the scenario's colour, the periods shaded dark → light.

Expected values are derived by hand from the frames below and the shipped ``default_plots.yaml``."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.colors import to_rgb

import flextool
from flextool.plot_outputs.config import PLOT_FIELD_NAMES, PlotConfig, flatten_new_format
from flextool.plot_outputs.orchestrator import prepare_plot_data
from flextool.plot_outputs.plan._render import build_figure_from_plan, subplot_frames
from flextool.plot_outputs.plan._compute import compute_live_plan
from flextool.plot_outputs.subplot_helpers import _sort_subs
from flextool.scenario_comparison.plan_union import derive_comparison_config

CAPACITY_KEYS = ["unit_capacity_ed_p", "connection_capacity_ed_p", "storage_capacity_ed_p",
                 "storage_flow_capacity_ed_p"]
KIND_ORDER = ["existing", "invested", "in_construction", "divested", "total"]
TAB10 = plt.colormaps["tab10"].colors


def _shipped(key: str) -> dict:
    path = flextool.__path__[0] + "/schemas/default_plots.yaml"
    with open(path, encoding="utf-8") as fh:
        return flatten_new_format(yaml.safe_load(fh)["plots"])[key]["default"]


def _cfg(raw: dict, **over) -> PlotConfig:
    fields = {k: v for k, v in raw.items() if k in PLOT_FIELD_NAMES and k != "variant"}
    fields.update(over)
    return PlotConfig(**fields)


def _capacity_frame(rows: dict[tuple[str, str], dict[str, float]]) -> pd.DataFrame:
    """Rows (unit, period), columns parameter (a capacity table as the output writer gives it)."""
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index = pd.MultiIndex.from_tuples(df.index, names=["unit", "period"])
    df.columns.name = "parameter"
    return df


def _plan_titles(plan) -> list:
    return [title for title, _ in plan.effective_plot_specs]


def _figure_titles(df, cfg) -> list[str]:
    figs, _ = prepare_plot_data(df, cfg, "Capacity units")
    titles = [ax.get_title() for _, fig in figs for ax in fig.axes if ax.get_title()]
    for _, fig in figs:
        plt.close(fig)
    return titles


def test_shipped_capacity_configs():
    for key in CAPACITY_KEYS:
        raw = _shipped(key)
        assert raw["map_dimensions_for_plots"] == ["ed_p", "bg_u"], key
        assert raw["subplot_order"] == KIND_ORDER, key
        assert derive_comparison_config(raw)["map_dimensions_for_plots"] == ["ed_sp", "bg_gu"], key


def test_kind_subplots_period_groups():
    # a 10 / b 20 / c 30 existing in p1 and p2; b invests 5 in p2.
    df = _capacity_frame({
        ("a", "p1"): {"existing": 10, "invested": 0, "total": 10},
        ("a", "p2"): {"existing": 10, "invested": 0, "total": 10},
        ("b", "p1"): {"existing": 20, "invested": 0, "total": 20},
        ("b", "p2"): {"existing": 20, "invested": 5, "total": 25},
        ("c", "p1"): {"existing": 30, "invested": 0, "total": 30},
        ("c", "p2"): {"existing": 30, "invested": 0, "total": 30},
    })
    cfg = _cfg(_shipped("unit_capacity_ed_p"))
    plan = compute_live_plan(df, cfg, "Capacity units")
    assert _plan_titles(plan) == ["existing", "invested", "total"]
    frames = dict(subplot_frames(plan, list(range(len(plan.effective_plot_specs)))))
    assert list(frames["existing"].index) == ["a", "b", "c"]
    assert list(frames["existing"].columns.get_level_values("period")) == ["p1", "p2"]
    # The invested subplot draws b's p2 bar only (the zero rows and the all-zero p1 column are left out).
    assert list(frames["invested"].columns.get_level_values("period")) == ["p2"]
    fig = build_figure_from_plan(plan, 0)
    invested = next(ax for ax in fig.axes if ax.get_title() == "invested")
    assert [t.get_text() for t in invested.get_yticklabels()] == ["b"]
    plt.close(fig)
    # One colour per period in every subplot (the periods are not in categories.capacity: the palette).
    assert plan.shared_color_map["p1"] == pytest.approx(TAB10[0])
    assert plan.shared_color_map["p2"] == pytest.approx(TAB10[1])
    assert _figure_titles(df, cfg) == ["existing", "invested", "total"]


def test_subplot_order():
    df = _capacity_frame({
        ("a", "p1"): {"divested": 4, "existing": 10, "total": 6},
        ("a", "p2"): {"divested": 0, "existing": 10, "total": 6},
    })
    raw = _shipped("storage_capacity_ed_p")
    plan = compute_live_plan(df, _cfg(raw), "Storage capacity")
    assert _plan_titles(plan) == ["existing", "divested", "total"]
    assert _figure_titles(df, _cfg(raw)) == ["existing", "divested", "total"]
    plan = compute_live_plan(df, _cfg(raw, subplot_order=None), "Storage capacity")
    assert _plan_titles(plan) == ["divested", "existing", "total"]


def test_sort_subs_order_per_level():
    # Listed values first in the listed order, the rest alphabetically after; tuples level by level.
    assert _sort_subs(["total", "b_other", "existing", "a_other"], ["existing", "total"]) == \
        ["existing", "total", "a_other", "b_other"]
    assert _sort_subs([("x", "total"), ("x", "existing"), ("a", "total")], ["existing", "total"]) == \
        [("a", "total"), ("x", "existing"), ("x", "total")]


def test_line_plot_subplot_order():
    # The setting is generic: a line plot's subplots follow it too.
    idx = pd.MultiIndex.from_product([["p1"], ["t1", "t2", "t3"]], names=["period", "time"])
    cols = pd.Index(["n_b", "n_a", "n_c"], name="node")
    df = pd.DataFrame(np.arange(9.0).reshape(3, 3), index=idx, columns=cols)
    plan = compute_live_plan(df, PlotConfig(map_dimensions_for_plots=["dt_e", "xt_u"], subplot_order=["n_c"]),
                             "lines")
    assert [sub.title for sub in plan.subplots] == ["n_c", "n_a", "n_b"]


def test_units_flow_to_next_subplot():
    # 12 units × 4 periods, existing only: 4 bars per unit; 40 bars per subplot → 10 units, then 2.
    units = [f"u{i:02d}" for i in range(12)]
    df = _capacity_frame({(u, p): {"existing": 1 + i} for i, u in enumerate(units)
                          for p in ("p1", "p2", "p3", "p4")})
    cfg = _cfg(_shipped("unit_capacity_ed_p"), max_items_per_plot=40)
    plan = compute_live_plan(df, cfg, "Capacity units")
    assert _plan_titles(plan) == ["existing_1", "existing_2"]
    frames = subplot_frames(plan, [0, 1])
    assert [len(f) for _, f in frames] == [10, 2]
    assert _figure_titles(df, cfg) == ["existing_1", "existing_2"]
    # Column batching counts bars too: one column, at most 40 bars in it → a file per subplot.
    cfg = _cfg(_shipped("unit_capacity_ed_p"), max_items_per_plot=40, subplots_per_row=1,
               max_items_per_subplot_column=40)
    plan = compute_live_plan(df, cfg, "Capacity units")
    assert plan.file_batches == [[0], [1]]
    figs, count = prepare_plot_data(df, cfg, "Capacity units")
    for _, fig in figs:
        plt.close(fig)
    assert count == 2


def _comparison_frame(periods: list[str]) -> pd.DataFrame:
    pieces = {}
    for s, base in (("s1", 10.0), ("s2", 20.0)):
        pieces[s] = _capacity_frame({("a", p): {"existing": base + i, "total": base + i}
                                     for i, p in enumerate(periods)})
    return pd.concat(pieces, axis=1, names=["scenario"])


def test_comparison_scenario_period_groups(tmp_path):
    tpl = tmp_path / "plot_settings.yaml"
    tpl.write_text("scenarios:\n  s1: '#ff0000'\n  s2: '#0000ff'\n", encoding="utf-8")
    cfg = _cfg(derive_comparison_config(_shipped("unit_capacity_ed_p")))
    plan = compute_live_plan(_comparison_frame(["p1", "p2"]), cfg, "Capacity units", color_path=tpl)
    cmap = plan.shared_color_map
    assert list(cmap) == ["s1 | p1", "s1 | p2", "s2 | p1", "s2 | p2"]
    # First period: the colour × 0.7; last: colour + (1 − colour) × 0.6.
    assert cmap["s1 | p1"] == pytest.approx((0.7, 0.0, 0.0))
    assert cmap["s1 | p2"] == pytest.approx((1.0, 0.6, 0.6))
    assert cmap["s2 | p1"] == pytest.approx((0.0, 0.0, 0.7))
    assert cmap["s2 | p2"] == pytest.approx((0.6, 0.6, 1.0))
    plan = compute_live_plan(_comparison_frame(["p1", "p2", "p3"]), cfg, "Capacity units", color_path=tpl)
    assert plan.shared_color_map["s1 | p2"] == pytest.approx((0.85, 0.3, 0.3))
    # The PNG path colours the bars the same way.
    figs, _ = prepare_plot_data(_comparison_frame(["p1", "p2"]), cfg, "Capacity units", color_path=tpl)
    fig = figs[0][1]
    legend_colors = {t.get_text(): to_rgb(h.get_facecolor())
                     for lg in [*fig.legends, *(ax.get_legend() for ax in fig.axes if ax.get_legend())]
                     for t, h in zip(lg.get_texts(), lg.legend_handles)}
    plt.close(fig)
    assert legend_colors["s1 | p1"] == pytest.approx((0.7, 0.0, 0.0))
    assert legend_colors["s2 | p2"] == pytest.approx((0.6, 0.6, 1.0))


def test_comparison_shades_follow_period_order(tmp_path):
    # s1 has no existing capacity in p1 (that column is all zero and left out) but invests in p1: s1's members
    # still shade in period order, p1 dark, p2 light.
    tpl = tmp_path / "plot_settings.yaml"
    tpl.write_text("scenarios:\n  s1: '#ff0000'\n  s2: '#0000ff'\n", encoding="utf-8")
    df = pd.concat({
        "s1": _capacity_frame({("a", "p1"): {"existing": 0.0, "invested": 5.0},
                               ("a", "p2"): {"existing": 10.0, "invested": 0.0}}),
        "s2": _capacity_frame({("a", "p1"): {"existing": 3.0, "invested": 0.0},
                               ("a", "p2"): {"existing": 3.0, "invested": 0.0}}),
    }, axis=1, names=["scenario"])
    cfg = _cfg(derive_comparison_config(_shipped("unit_capacity_ed_p")))
    plan = compute_live_plan(df, cfg, "Capacity units", color_path=tpl)
    assert plan.shared_color_map["s1 | p1"] == pytest.approx((0.7, 0.0, 0.0))
    assert plan.shared_color_map["s1 | p2"] == pytest.approx((1.0, 0.6, 0.6))
    assert list(plan.shared_color_map)[:2] == ["s1 | p1", "s1 | p2"]


def test_recolour_keeps_scenario_shades(tmp_path):
    # The viewer's in-place recolour (plot_settings.yaml edited) colours a bar plan as the compute path does.
    from flextool.plot_outputs.plan._compute import rebuild_plan_color_map
    tpl = tmp_path / "plot_settings.yaml"
    tpl.write_text("scenarios:\n  s1: '#ff0000'\n  s2: '#0000ff'\n", encoding="utf-8")
    cfg = _cfg(derive_comparison_config(_shipped("unit_capacity_ed_p")))
    plan = compute_live_plan(_comparison_frame(["p1", "p2"]), cfg, "Capacity units", color_path=tpl)
    tpl.write_text("scenarios:\n  s1: '#00ff00'\n  s2: '#0000ff'\n", encoding="utf-8")
    cmap = rebuild_plan_color_map(plan, tpl)
    assert cmap["s1 | p1"] == pytest.approx((0.0, 0.7, 0.0))
    assert cmap["s1 | p2"] == pytest.approx((0.6, 1.0, 0.6))
    assert cmap["s2 | p1"] == pytest.approx((0.0, 0.0, 0.7))


def test_comparison_period_has_one_shade_in_every_scenario(tmp_path):
    # s1 has nothing in p1: its p2 bar keeps p2's shade (the last of two: light), as in s2.
    tpl = tmp_path / "plot_settings.yaml"
    tpl.write_text("scenarios:\n  s1: '#ff0000'\n  s2: '#0000ff'\n", encoding="utf-8")
    df = pd.concat({
        "s1": _capacity_frame({("a", "p1"): {"existing": 0.0}, ("a", "p2"): {"existing": 10.0}}),
        "s2": _capacity_frame({("a", "p1"): {"existing": 3.0}, ("a", "p2"): {"existing": 3.0}}),
    }, axis=1, names=["scenario"])
    cfg = _cfg(derive_comparison_config(_shipped("unit_capacity_ed_p")))
    cmap = compute_live_plan(df, cfg, "Capacity units", color_path=tpl).shared_color_map
    assert "s1 | p1" not in cmap
    assert cmap["s1 | p2"] == pytest.approx((1.0, 0.6, 0.6))
    assert cmap["s2 | p1"] == pytest.approx((0.0, 0.0, 0.7))
