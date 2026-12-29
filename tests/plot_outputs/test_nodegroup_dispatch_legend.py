"""NodeGroup dispatch plots (``nodeGroup_flows_*``, color category ``nodegroup_flows``): readable legend names and
one clearly different color per flow in a panel, the same color for a flow in every panel; and the dispatch view's
colors (``dispatch_column_colors``).

Fixture: groups ``g1`` and ``g2``, two steps, MWh per step (``(type, item)`` columns as ``out_group`` writes them):
g1: from_unitGroup PV [10, 20], from_connection c1 [3, 0], from_storage b1 [2, 1], from_storage b2 [1, 1],
to_storage b1 [-4, -3], to_connection c1 [0, -2], to_unitGroup desal [-1, -1], inflow g1 [-9, -15],
internal_losses connections [-1, -1], slack upward [1, 0]; g2: from_unitGroup PV [5, 5], from_storage b1 [1, 1],
inflow g2 [-6, -6].

Plot settings as a project seeds them, each entity class colored from the start of the palette on its own:
flowGroup PV, connection c1 and storage b1 all ``#aec7e8``, storage b2 ``#98df8a``; the group's own terms keep the
bundled ``categories.nodegroup_flows`` (inflow ``#7dd87a``, connection losses ``#9e9e9e``, upward slack
``#d62728``).

By hand (``assign_distinct_colors``, CIE76 difference >= 12; the palette tried in the order tab10, tab20's light
half, tab20b, tab20c):
* the group's own terms keep their colors first: inflow ``#7dd87a``, losses ``#9e9e9e``, slack ``#d62728``;
* entity colors next, in the stacking order (from_unitGroup, from_connection, from_storage, ...): PV keeps
  ``#aec7e8``; c1 and b1 repeat it; b2 ``#98df8a`` is 9 from the inflow green (tab20's light green vs ``#7dd87a``);
  desal has none;
* the rest take the palette in the same order: c1 ``#1f77b4`` (tab10 blue), b1 ``#ff7f0e`` (orange), b2
  ``#2ca02c`` (green, 25 from the inflow), desal ``#9467bd`` (tab10 purple: tab10 red is the slack's own
  ``#d62728``).
A storage's charge and discharge (and a connection's import and export) are one flow on the two sides of zero: one
color.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

G1 = {("from_unitGroup", "PV"): [10.0, 20.0], ("from_connection", "c1"): [3.0, 0.0],
      ("from_storage", "b1"): [2.0, 1.0], ("from_storage", "b2"): [1.0, 1.0], ("to_storage", "b1"): [-4.0, -3.0],
      ("to_connection", "c1"): [0.0, -2.0], ("to_unitGroup", "desal"): [-1.0, -1.0],
      ("inflow", "g1"): [-9.0, -15.0], ("internal_losses", "connections"): [-1.0, -1.0],
      ("slack", "upward"): [1.0, 0.0]}
G2 = {("from_unitGroup", "PV"): [5.0, 5.0], ("from_storage", "b1"): [1.0, 1.0], ("inflow", "g2"): [-6.0, -6.0]}

TEMPLATE = {
    "entities": {"flowGroup": {"PV": "#aec7e8"}, "connection": {"c1": "#aec7e8"},
                 "storage": {"b1": "#aec7e8", "b2": "#98df8a"}},
}

EXPECTED_G1 = {
    "PV": "#aec7e8", "c1 import": "#1f77b4", "b1 discharge": "#ff7f0e", "b2 discharge": "#2ca02c",
    "b1 charge": "#ff7f0e", "c1 export": "#1f77b4", "desal consumption": "#9467bd", "Demand": "#7dd87a",
    "Internal losses, connections": "#9e9e9e", "Loss of load": "#d62728",
}


def _frame() -> pd.DataFrame:
    cols = [("g1", *k) for k in G1] + [("g2", *k) for k in G2]
    data = np.array(list(G1.values()) + list(G2.values())).T
    index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    return pd.DataFrame(data, index=index, columns=pd.MultiIndex.from_tuples(cols, names=["group", "type", "item"]))


def _template() -> dict:
    from flextool.plot_outputs.color_template import load_color_template

    return {**load_color_template(), **TEMPLATE}


def _legend_colors(ax) -> dict[str, tuple]:
    legend = ax.get_legend()
    return {t.get_text(): tuple(h.get_facecolor()[:3]) for t, h in zip(legend.get_texts(), legend.legend_handles)}


def _assert_colors(got: dict[str, tuple], expected: dict[str, str]) -> None:
    assert set(got) == set(expected)
    for name, color in expected.items():
        assert got[name] == pytest.approx(to_rgb(color)), name


@pytest.mark.parametrize("label, negative, text", [
    ("('from_unitGroup', 'PV')", False, "PV"),
    ("('from_unit', 'coal_1')", False, "coal_1"),
    ("('to_unitGroup', 'desal')", True, "desal consumption"),
    ("('to_unit', 'heat_pump')", True, "heat_pump consumption"),
    ("('from_connection', 'c1')", False, "c1 import"),
    ("('from_connectionGroup', 'links')", False, "links import"),
    ("('to_connection', 'c1')", True, "c1 export"),
    ("('to_connectionGroup', 'links')", True, "links export"),
    ("('from_storage', 'battery_2h')", False, "battery_2h discharge"),
    ("('to_storage', 'battery_2h')", True, "battery_2h charge"),
    ("('inflow', 'g1')", True, "Demand"),
    ("('inflow', 'g1')", False, "Inflow"),
    ("('internal_losses', 'connections')", True, "Internal losses, connections"),
    ("('internal_losses', 'storages')", True, "Internal losses, storages"),
    ("('slack', 'upward')", False, "Loss of load"),
    ("('slack', 'downward')", True, "Excess load"),
    ("from_storage | battery_2h", False, "battery_2h discharge"),
    ("plain label", False, "plain label"),
])
def test_each_group_flow_kind_reads_as_a_name(label, negative, text) -> None:
    from flextool.plot_outputs.color_template import composite_display_label

    assert composite_display_label(label, negative=negative) == text


def _settings(tmp_path):
    import yaml

    path = tmp_path / "plot_settings.yaml"
    path.write_text(yaml.safe_dump(_template(), sort_keys=False), encoding="utf-8")
    return path


def _cfg():
    from flextool.plot_outputs.config import PlotConfig

    return PlotConfig(map_dimensions_for_plots=["dt_gpe", "tt_uss"], color_category="nodegroup_flows", legend="all")


def test_png_legend_names_and_colors_are_distinct_in_a_panel_and_alike_across_panels(tmp_path) -> None:
    from tests._support.plot_figures import result_figures

    figs = result_figures(_frame(), _cfg(), "NodeGroup dispatch", color_path=_settings(tmp_path))
    ax1, ax2 = figs[0][1].axes[:2]
    _assert_colors(_legend_colors(ax1), EXPECTED_G1)
    _assert_colors(_legend_colors(ax2), {k: EXPECTED_G1[k] for k in ("PV", "b1 discharge", "Demand")})


def test_result_viewer_plan_draws_the_same_legend(tmp_path) -> None:
    from flextool.plot_outputs.plan import build_figure_from_plan
    from tests._support.plot_figures import live_plan

    plan = live_plan(_frame(), _cfg(), "NodeGroup dispatch", color_path=_settings(tmp_path))
    _assert_colors(_legend_colors(build_figure_from_plan(plan, 0, (0, 2)).axes[0]), EXPECTED_G1)


def test_period_bars_use_the_names_and_colors(tmp_path) -> None:
    from flextool.plot_outputs.config import PlotConfig
    from flextool.plot_outputs.plan import build_figure_from_plan
    from tests._support.plot_figures import live_plan

    cfg = PlotConfig(map_dimensions_for_plots=["d_gpe", "b_uss"], color_category="nodegroup_flows", legend="all",
                     bar_orientation="vertical")
    plan = live_plan(_frame().groupby(level="period").sum(), cfg, "NodeGroup dispatch",
                             color_path=_settings(tmp_path))
    ax = build_figure_from_plan(plan).axes[0]
    assert ax.get_legend().get_title().get_text() == ""
    _assert_colors(_legend_colors(ax), EXPECTED_G1)


def test_dispatch_view_colors_each_flow_apart() -> None:
    """The dispatch view (result viewer and comparison ``dispatch_*`` plots) of g1 with the settings above: the
    columns as ``prepare_dispatch_data`` names them, in stacking order (bottom up).  PV, at the top of the stack,
    keeps ``#aec7e8``; connection c1 (both sides one entity) repeats it and takes tab10 blue; the special
    ``LossOfLoad`` keeps crimson."""
    from flextool.plot_outputs.color_template import resolve_dispatch_colors_and_order
    from flextool.scenario_comparison.dispatch_plots import dispatch_column_colors

    columns = ["c1 export", "desal", "c1 import", "PV", "LossOfLoad"]
    colors, _ = resolve_dispatch_colors_and_order({**_template(), "entities": {
        "flowGroup": {"PV": "#aec7e8"}, "connection": {"c1": "#aec7e8"}}}, columns)
    got = dict(zip(columns, dispatch_column_colors(columns, colors)))
    assert got["PV"] == pytest.approx(to_rgb("#aec7e8"))
    assert got["c1 import"] == got["c1 export"] == pytest.approx(to_rgb("#1f77b4"))
    assert got["LossOfLoad"] == pytest.approx(to_rgb("crimson"))
    assert got["desal"] == pytest.approx(to_rgb("#ff7f0e"))


def test_many_flows_take_the_first_color_far_from_those_before_or_the_farthest() -> None:
    """200 flows, two with colors of their own, against the rule written out with ``color_difference``: the first palette color
    at least 12 from every color given so far, and when there is none, the one whose nearest given color is farthest."""
    from flextool.plot_outputs.legend_helpers import assign_distinct_colors, color_difference, distinct_palette

    given = [to_rgb("#7dd87a"), to_rgb("#1f77b4")]
    expected = list(given)
    for _ in range(198):
        nearest = [min(color_difference(color, other) for other in expected) for color in distinct_palette()]
        free = [color for color, distance in zip(distinct_palette(), nearest) if distance >= 12]
        expected.append(free[0] if free else distinct_palette()[nearest.index(max(nearest))])
    keyed = [("own 1", "#7dd87a", True), ("own 2", "#1f77b4", False), *((i, None, False) for i in range(198))]
    assert list(assign_distinct_colors(keyed).values()) == expected
    assert expected[2] == to_rgb("#ff7f0e")     # orange: tab10's blue is taken
