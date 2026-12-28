"""Bar charts of hand-made result tables: their plans and the figures drawn from them.

Expected values are derived by hand from the tables below."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from flextool.plot_outputs.config import PlotConfig  # noqa: E402
from flextool.plot_outputs.plan import build_figure_from_plan  # noqa: E402
from tests._support.plot_figures import live_plan  # noqa: E402

EMPTY = float("nan")
ORIENTATIONS = ["horizontal", "vertical"]


def _table(columns: dict[tuple | str, list[float]], levels: list[str], periods=("p2", "p10")) -> pd.DataFrame:
    """A result table with a row per period and the *columns* over the column *levels*."""
    keys = [key if isinstance(key, tuple) else (key,) for key in columns]
    index = pd.MultiIndex.from_tuples(keys, names=levels) if len(levels) > 1 else pd.Index([k for k, in keys], name=levels[0])
    return pd.DataFrame(np.array(list(columns.values()), dtype=float).T, index=pd.Index(list(periods), name="period"),
                        columns=index)


def _plan(df: pd.DataFrame, dimensions: str, rules: str, settings=None, **cfg):
    return live_plan(df, PlotConfig(map_dimensions_for_plots=[dimensions, rules], **cfg), "test",
                             color_path=settings)


def _bar_labels(ax, orientation: str) -> list[str]:
    """The bar labels in reading order: from the top down, or from left to right."""
    axis = ax.yaxis if orientation == "horizontal" else ax.xaxis
    labels = dict(zip(axis.get_majorticklocs(), [t.get_text() for t in axis.get_ticklabels()], strict=True))
    return [labels[at] for at in sorted(labels, reverse=orientation == "horizontal")]


def _legend(ax) -> list[str]:
    return [t.get_text() for t in ax.get_legend().get_texts()]


def _settings(tmp_path, text: str):
    path = tmp_path / "plot_settings.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
#  The order of the labels
# ---------------------------------------------------------------------------

UNITS = {("U3", "n1"): [1, 2], ("u10", "n1"): [3, 4], ("u2", "n1"): [5, 6]}


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_periods_in_table_order_under_the_units_in_natural_order(orientation) -> None:
    """The table has p2 before p10 and the units U3, u10, u2: case does not count and 2 < 3 < 10."""
    plan = _plan(_table(UNITS, ["unit", "node"]), "d_ee", "b_eu", bar_orientation=orientation)
    ax = build_figure_from_plan(plan).axes[0]
    assert _bar_labels(ax, orientation) == ["u2 | p2", "u2 | p10", "U3 | p2", "U3 | p10", "u10 | p2", "u10 | p10"]


def test_units_as_bar_labels_and_periods_side_by_side() -> None:
    plan = _plan(_table(UNITS, ["unit", "node"]), "d_ee", "g_bu")
    ax = build_figure_from_plan(plan).axes[0]
    assert _bar_labels(ax, "horizontal") == ["u2", "U3", "u10"]
    assert _legend(ax) == ["p2", "p10"]
    assert plan.frame.rows() == [("u2", 5.0, 6.0), ("U3", 1.0, 2.0), ("u10", 3.0, 4.0)]


def test_labels_listed_in_the_plot_settings_come_first(tmp_path) -> None:
    settings = _settings(tmp_path, "entities:\n  unit:\n    u10: '#ff0000'\n")
    plan = _plan(_table(UNITS, ["unit", "node"]), "d_ee", "y_bu", settings)
    assert plan.frame["r0"].to_list() == ["u10", "u2", "U3"]


def test_flextools_own_categories_keep_the_order_of_the_table() -> None:
    df = _table({"starts": [1, 1], "fuel": [2, 2], "CO2": [3, 3]}, ["category"])
    assert _plan(df, "d_p", "b_s", legend="shared").series == [["starts"], ["fuel"], ["CO2"]]
    assert list(_plan(df, "d_p", "b_s", legend="shared").shared_color_map) == ["starts", "fuel", "CO2"]


def test_subplot_order_goes_first_on_every_level() -> None:
    """``total`` is listed; the other kinds and the nodes follow in natural order, level by level."""
    df = _table({(node, kind): [1, 1] for node in ("n10", "n2") for kind in ("b", "total", "a")}, ["node", "kind"])
    plan = _plan(df, "d_ee", "b_uu", subplot_order=["total"])
    assert [sub.title for sub in plan.subplots] == ["n2 | total", "n2 | a", "n2 | b", "n10 | total", "n10 | a", "n10 | b"]


def test_an_item_without_values_keeps_its_place_in_the_legend() -> None:
    """Unit b has only zeroes in subplot n1: no bar, but the legend stays a, b, c."""
    df = _table({("a", "n1"): [1, 1], ("b", "n1"): [0, 0], ("c", "n1"): [2, 2]}, ["unit", "node"])
    assert _legend(build_figure_from_plan(_plan(df, "d_ee", "b_gu")).axes[0]) == ["a", "b", "c"]


# ---------------------------------------------------------------------------
#  Stacks
# ---------------------------------------------------------------------------

#: One period with the parts a = 1 and b = 2 above zero, m = 4 in subplot n1 and -4 in n2, c = -3 and d = -5 below.
STACK = {("n1", "a"): [1.0], ("n1", "b"): [2.0], ("n1", "m"): [4.0], ("n1", "c"): [-3.0], ("n1", "d"): [-5.0],
         ("n2", "m"): [-4.0], ("n2", "a"): [1.0]}


def _parts(ax, orientation: str) -> list[tuple[float, float]]:
    """``(from, to)`` of the drawn parts along the value axis, in reading order (from the left, or from the top down)."""
    drawn = [p for p in ax.patches if p.get_width() and p.get_height()]         # not the legend entries
    if orientation == "horizontal":
        parts = [(p.get_x(), p.get_x() + p.get_width()) for p in drawn]
    else:
        parts = [(p.get_y(), p.get_y() + p.get_height()) for p in drawn]
    parts = [(min(p), max(p)) for p in parts]
    return sorted(parts, reverse=orientation == "vertical")


@pytest.mark.parametrize("legend", ["all", "shared"])
def test_the_legend_of_a_vertical_stack_reads_from_the_top_down(legend) -> None:
    """The table order is a, b, m, c, d: a on top (6..7), then b (4..6), m (0..4); below zero c (-3..0), then d."""
    plan = _plan(_table(STACK, ["node", "part"], ["p1"]), "d_ep", "b_us", legend=legend, bar_orientation="vertical")
    first, second = build_figure_from_plan(plan).axes
    if legend == "all":
        # With a palette per subplot the first part is the one nearest zero: m, b, a from the top down.
        assert _legend(first) == ["m", "b", "a", "d", "c"]
        assert _legend(second) == ["a", "m"]
    else:
        assert _parts(first, "vertical") == [(6, 7), (4, 6), (0, 4), (-3, 0), (-8, -3)]
        assert _legend(second) == ["a", "b", "m", "c", "d"]     # m is positive in one subplot


@pytest.mark.parametrize("legend", ["all", "shared"])
def test_the_legend_of_a_horizontal_stack_reads_from_left_to_right(legend) -> None:
    """From the left: c (-8..-5), d (-5..0); then a (0..1), b (1..3), m (3..7)."""
    plan = _plan(_table(STACK, ["node", "part"], ["p1"]), "d_ep", "b_us", legend=legend)
    first, second = build_figure_from_plan(plan).axes
    assert _parts(first, "horizontal") == [(-8, -5), (-5, 0), (0, 1), (1, 3), (3, 7)]
    if legend == "all":
        assert _legend(first) == ["c", "d", "a", "b", "m"]
        assert _legend(second) == ["m", "a"]
    else:
        assert _legend(second) == ["c", "d", "a", "b", "m"]


def test_a_shared_legend_stands_beside_the_subplot_at_its_place() -> None:
    """Three vertical subplots in two columns: the legend stands 0.15 inch right of the second (two periods, two slots of
    0.1516 inch), whatever the width of the last one (one
    period)."""
    df = _table({("n1", "a"): [1, 1], ("n2", "a"): [1, 1], ("n3", "a"): [1, EMPTY]}, ["node", "part"])
    fig = build_figure_from_plan(_plan(df, "d_ep", "b_us", legend="shared", bar_orientation="vertical"))
    ax = fig.axes[1]
    fig.canvas.draw()
    legend = ax.get_legend().get_window_extent().x0 - ax.get_window_extent().x1
    assert legend / fig.dpi == pytest.approx(0.15, abs=0.01)


# ---------------------------------------------------------------------------
#  Slots without a value
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_an_empty_slot_stays_and_is_not_a_zero(orientation) -> None:
    """Unit a has 5 in p2 and nothing in p10; b 0 and 3.  All four labels are drawn, value labels at 5, 3 and the 0."""
    plan = _plan(_table({"a": [5, EMPTY], "b": [0, 3]}, ["unit"]), "d_e", "b_e", bar_orientation=orientation,
                 value_label="dynamic")
    ax = build_figure_from_plan(plan).axes[0]
    assert _bar_labels(ax, orientation) == ["a | p2", "a | p10", "b | p2", "b | p10"]
    assert sorted(t.get_text() for t in ax.texts) == ["0", "3.0", "5.0"]
    assert plan.frame.rows() == [("p2", 5.0, 0.0), ("p10", None, 3.0)]


def test_the_sum_of_empty_cells_is_an_empty_slot() -> None:
    """Over the periods a = 5, b = 0 + 0 and c has no value at all: the slots of b and c stay, c empty."""
    df = _table({"a": [5, EMPTY], "b": [0, 0], "c": [EMPTY, EMPTY]}, ["unit"])
    plan = _plan(df, "d_e", "y_b")
    assert plan.frame.rows() == [("a", 5.0), ("b", 0.0), ("c", None)]
    assert _bar_labels(build_figure_from_plan(plan).axes[0], "horizontal") == ["a", "b", "c"]


def test_only_slots_with_a_value_when_zeroes_are_skipped() -> None:
    df = _table({"a": [5, EMPTY], "b": [0, 0], "c": [EMPTY, EMPTY]}, ["unit"])
    assert _plan(df, "d_e", "y_b", skip_data_with_only_zeroes=True).frame.rows() == [("a", 5.0)]


def test_a_label_pair_that_the_table_does_not_have_gets_no_row_of_its_own() -> None:
    """The table has (a, n1) and (b, n2): node n1 lists unit a only, n2 unit b only."""
    df = _table({("a", "n1"): [1, 2], ("b", "n2"): [EMPTY, EMPTY]}, ["unit", "node"])
    plan = _plan(df, "d_ee", "y_bu")
    assert [(sub.title, [plan.frame["r0"][r] for r in sub.rows]) for sub in plan.subplots] == [("n1", ["a"]), ("n2", ["b"])]


def test_the_plot_data_csv_tells_empty_from_zero() -> None:
    from flextool.plot_outputs.format_helpers import plot_data_rows
    from flextool.plot_outputs.plan._render import subplot_tables

    plan = _plan(_table({"a": [5, EMPTY], "b": [0, 3]}, ["unit"]), "d_e", "b_e")
    assert plot_data_rows(subplot_tables(plan, [0])) == [["period", "a", "b"], ["p2", "5", "0"], ["p10", "", "3"]]


# ---------------------------------------------------------------------------
#  Colours over the files of a plot
# ---------------------------------------------------------------------------

TAB10 = matplotlib.colormaps["tab10"].colors


def _files(df: pd.DataFrame, dimensions: str, rules: str, **cfg) -> list:
    from tests._support.plot_figures import file_member_plans

    return file_member_plans(df, PlotConfig(map_dimensions_for_plots=[dimensions, rules], **cfg), "test")


def test_an_item_has_one_colour_in_all_files() -> None:
    """File n1 has the units a and c, n2 the units b and c: a, b, c take the palette's first three colours."""
    df = _table({("a", "n1"): [1, 1], ("c", "n1"): [1, 1], ("b", "n2"): [1, 1], ("c", "n2"): [1, 1]}, ["unit", "node"])
    n1, n2 = _files(df, "d_ee", "b_sf", legend="shared")
    assert n1.shared_color_map == {"a": TAB10[0], "c": TAB10[2]}
    assert n2.shared_color_map == {"b": TAB10[1], "c": TAB10[2]}
    joined = _plan(df, "d_ee", "b_sf", legend="shared")
    assert joined.shared_color_map == {"a": TAB10[0], "b": TAB10[1], "c": TAB10[2]}


def test_bars_coloured_by_the_entity_of_their_file() -> None:
    """One file per group, each group in its own colour, also in the viewer's one plan with a page per group."""
    df = _table({"g1": [1, 1], "g2": [2, 2]}, ["group"])
    plans = _files(df, "d_g", "b_f", color_entity_class="group")
    drawn = [{p.get_facecolor()[:3] for p in build_figure_from_plan(plan).axes[0].patches} for plan in plans]
    assert drawn == [{TAB10[0]}, {TAB10[1]}]
    joined = _plan(df, "d_g", "b_f", color_entity_class="group")
    assert [{p.get_facecolor()[:3] for p in build_figure_from_plan(joined, i).axes[0].patches} for i in (0, 1)] == drawn


# ---------------------------------------------------------------------------
#  The unit on the value axis
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("orientation", "value_axis"), [("horizontal", "xlabel"), ("vertical", "ylabel")])
@pytest.mark.parametrize(("rules", "unit"), [("b_eu", "MWh/a"), ("y_eu", "MWh")])
def test_the_value_axis_shows_the_unit_of_the_table(orientation, value_axis, rules, unit) -> None:
    """The flows of units per period are annual amounts; their sum over the represented years is not per year."""
    cfg = PlotConfig(map_dimensions_for_plots=["d_ee", rules], bar_orientation=orientation)
    plan = live_plan(_table(UNITS, ["unit", "node"]), cfg, "test", result_key="unit_outputNode_d_ee")
    assert getattr(plan, value_axis) == unit
    assert getattr(plan, "ylabel" if value_axis == "xlabel" else "xlabel") is None
    kept = live_plan(_table(UNITS, ["unit", "node"]), PlotConfig(
        map_dimensions_for_plots=["d_ee", rules], bar_orientation=orientation, **{value_axis: "own"}), "test",
        result_key="unit_outputNode_d_ee")
    assert getattr(kept, value_axis) == "own"


# ---------------------------------------------------------------------------
#  Bars side by side under outer labels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_bars_side_by_side_under_outer_labels(orientation) -> None:
    """Scenarios A and B side by side at each period under each unit: a is 1, 2 in A and 3, 4 in B; b is 5, 6 in A only.
    At a label A comes first (above, or left of, B), and b's place for B stays free."""
    df = _table({("B", "a"): [3, 4], ("A", "a"): [1, 2], ("A", "b"): [5, 6]}, ["scenario", "unit"])
    plan = _plan(df, "d_se", "b_ge", bar_orientation=orientation, value_label=".0f")
    fig = build_figure_from_plan(plan)
    ax = fig.axes[0]
    assert _bar_labels(ax, orientation) == ["a | p2", "a | p10", "b | p2", "b | p10"]
    assert _legend(ax) == ["A", "B"]
    horizontal = orientation == "horizontal"
    bars = {(p.get_y() + p.get_height() / 2, p.get_width()) if horizontal else (p.get_x() + p.get_width() / 2, p.get_height())
            for p in ax.patches}
    assert [size for _, size in sorted(bars, reverse=horizontal)] == [1, 3, 2, 4, 5, 6]
    ticks = (ax.yaxis if horizontal else ax.xaxis).get_majorticklocs()
    at_b = sorted(at for at, size in bars if size in (5, 6))
    side = 1 if horizontal else -1
    assert all((at - tick) * side > 0 for at, tick in zip(at_b, sorted(ticks)[:2] if horizontal else sorted(ticks)[2:],
                                                         strict=True))
    assert sorted(t.get_text() for t in ax.texts) == ["1", "2", "3", "4", "5", "6"]


# ---------------------------------------------------------------------------
#  Levels that bars draw nothing for
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rules", ["b_le", "b_gs"])
def test_a_level_that_bars_do_not_show_is_no_silent_sum(rules, caplog) -> None:
    """Scenarios A = 1 and B = 3 as lines, or stack parts beside bars side by side: no bar of 4, no plot, and a warning."""
    df = _table({("A", "u"): [1, 1], ("B", "u"): [3, 3], ("A", "v"): [1, 1], ("B", "v"): [3, 3]}, ["scenario", "unit"])
    with caplog.at_level("WARNING", logger="flextool.plot_outputs"):
        assert _plan(df, "d_se", rules) is None
    assert ("scenario" if rules == "b_le" else "unit") in caplog.text


@pytest.mark.parametrize(("rules", "hidden"), [("tt_gl", "'scenario' ('g')"), ("tt_el", "'scenario' ('e')"),
                                               ("tt_ls", "'scenario' ('l')"), ("tt_sl", "'unit' ('l')")])
def test_a_level_that_a_time_chart_does_not_show_is_no_silent_sum(rules, hidden, caplog) -> None:
    df = _table({("A", "u"): [1, 1], ("B", "u"): [3, 3], ("A", "v"): [1, 1], ("B", "v"): [3, 3]}, ["scenario", "unit"])
    df.index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    with caplog.at_level("WARNING", logger="flextool.plot_outputs"):
        assert _plan(df, "dt_se", rules) is None
    assert hidden in caplog.text
    # One scenario needs no role, and 'm' sums them on purpose.
    assert _plan(df[["A"]], "dt_se", "tt_gl").frame["s0"].to_list() == [1.0, 1.0]
    assert _plan(df, "dt_se", "tt_ml").frame["s0"].to_list() == [4.0, 4.0]


def test_a_level_with_one_label_needs_no_role() -> None:
    df = _table({("A", "u"): [1, 2]}, ["scenario", "unit"])
    assert _plan(df, "d_se", "b_le").frame.rows() == [("p2", 1.0), ("p10", 2.0)]


def test_x_adds_up_on_purpose() -> None:
    df = _table({("A", "u"): [1, 2], ("B", "u"): [3, 4]}, ["kind", "unit"])
    assert _plan(df, "d_pe", "b_xe").frame.rows() == [("p2", 4.0), ("p10", 6.0)]


# ---------------------------------------------------------------------------
#  An edit of the plot settings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rules", ["b_f", "tt_f"], ids=["bars", "time chart"])
def test_an_edit_that_reorders_the_files_makes_a_plan_stale(tmp_path, rules) -> None:
    """One file per node, n1 before n2; the plot settings then list n2: the pages are n2, n1, so the plan is out of date."""
    from flextool.plot_outputs.plan import plan_order_is_current

    df = _table({"n1": [1, 1], "n2": [2, 2]}, ["node"])
    if rules != "b_f":
        df.index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    dims = "d_e" if rules == "b_f" else "dt_e"
    settings = _settings(tmp_path, "entities:\n  node:\n    n1: '#ff0000'\n")
    plan = _plan(df, dims, rules, settings)
    assert plan.batch_titles == ["test \u2014 n1", "test \u2014 n2"] and plan_order_is_current(plan, settings)
    settings = _settings(tmp_path, "entities:\n  node:\n    n2: '#00ff00'\n    n1: '#ff0000'\n")
    assert not plan_order_is_current(plan, settings)
    assert _plan(df, dims, rules, settings).batch_titles == ["test \u2014 n2", "test \u2014 n1"]


@pytest.mark.parametrize(("table", "dims", "rules", "more", "unit"), [
    # Annual amounts (MWh/a): times the years and summed a total, averaged still per year; a plain sum is neither.
    ("unit_outputNode_d_ee", "d_ee", "y_bu", {}, "MWh"),
    ("unit_outputNode_d_ee", "d_ee", "z_bu", {}, "MWh/a"),
    ("unit_outputNode_d_ee", "d_ee", "a_bu", {}, "MWh/a"),
    ("unit_outputNode_d_ee", "d_ee", "m_bu", {}, None),
    # Summed over the nodes they are per year still.
    ("unit_outputNode_d_ee", "d_ee", "b_em", {}, "MWh/a"),
    # Discounted costs (M CUR) add up over the periods, and are no amounts per year to weight.
    ("costs_discounted_d_p", "d_p", "m_b", {}, "M CUR"),
    ("costs_discounted_d_p", "d_p", "y_b", {}, None),
    # Power (MW) does not add up over periods, prices add up over nothing.
    ("unit_online_average_d_e", "d_e", "m_b", {}, None),
    ("node_prices_d_e", "d_e", "b_m", {}, None),
    # The columns have different units.
    ("nodeGroup_gd_p", "d_p", "b_u", {}, None),
    # The numbers are scaled, the unit would not be.
    ("unit_outputNode_d_ee", "d_ee", "b_eu", {"multiply_by": 0.001}, None),
    # The user's own label on the other axis changes nothing.
    ("unit_outputNode_d_ee", "d_ee", "b_eu", {"ylabel": "MWh (annualized)"}, "MWh/a"),
])
def test_a_unit_is_shown_only_when_it_is_that_of_the_bars(table, dims, rules, more, unit) -> None:
    df = _table(UNITS, ["unit", "node"]) if dims == "d_ee" else _table({"a": [1, 2], "b": [3, 4]}, ["item"])
    cfg = PlotConfig(map_dimensions_for_plots=[dims, rules], **more)
    assert live_plan(df, cfg, "test", result_key=table).xlabel == unit


def test_a_time_chart_shows_the_unit_of_its_steps_only() -> None:
    """MW per step: summed over the periods, or scaled, it is no longer MW; a line per period and step is."""
    index = pd.MultiIndex.from_tuples([(p, t) for p in ("p1", "p2") for t in ("t1", "t2")], names=["period", "time"])
    df = pd.DataFrame({("u", "n"): [1.0, 2, 3, 4]}, index=index).rename_axis(columns=["unit", "node"])

    def label(rules: str, **more) -> str | None:
        cfg = PlotConfig(map_dimensions_for_plots=["dt_ee", rules], **more)
        return live_plan(df, cfg, "test", result_key="unit_outputNode_dt_ee").ylabel
    assert label("tt_lu") == "MW"
    assert label("at_lu") == "MW"
    assert label("mt_lu") is None
    assert label("yt_lu") is None
    assert label("tt_lu", multiply_by=0.001) is None


# ---------------------------------------------------------------------------
#  Titles of parts, and labels of totals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("rules", "titles"), [
    ("b_e", ["1/3", "2/3", "3/3"]),             # 3 units x 2 periods, 2 bars at most: a part per unit
    ("g_b", ["1/3", "2/3", "3/3"]),             # 3 units with 2 bars side by side: a part per unit
])
def test_the_parts_of_an_untitled_split_bar_chart_are_numbered(rules, titles) -> None:
    df = _table({"a": [1, 1], "b": [1, 1], "c": [1, 1]}, ["unit"])
    assert [sub.title for sub in _plan(df, "d_e", rules, max_items_per_plot=2).subplots] == titles


def test_parts_of_outer_labels_and_rows_are_numbered_through() -> None:
    """2 units x 2 periods with one bar at most: 4 parts.  With a subplot level the titles keep their numbers."""
    df = _table({("a", "n"): [1, 1], ("b", "n"): [1, 1]}, ["unit", "node"])
    assert [sub.title for sub in _plan(df, "d_ee", "b_em", max_items_per_plot=1).subplots] == ["1/4", "2/4", "3/4", "4/4"]
    assert [sub.title for sub in _plan(df, "d_ee", "b_eu", max_items_per_plot=1).subplots] == [
        "n_1.1", "n_1.2", "n_2.1", "n_2.2"]
    assert [sub.title for sub in _plan(df, "d_ee", "b_em").subplots] == [None]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_a_total_under_outer_labels_is_named_by_them_alone(orientation) -> None:
    """The periods are summed and the nodes are the outer labels: east, west."""
    df = _table({("east", "in"): [1, 1], ("west", "in"): [2, 2]}, ["node", "flow"])
    ax = build_figure_from_plan(_plan(df, "d_ep", "y_es", bar_orientation=orientation)).axes[0]
    assert _bar_labels(ax, orientation) == ["east", "west"]
    assert ax._flextool_bar_labels_full == (["west", "east"] if orientation == "horizontal" else ["east", "west"])


def _categories(column) -> pd.DataFrame:
    return pd.DataFrame({column: [1.0, 2.0]}, index=pd.Index(["fuel", "CO2"], name="category"))


def test_the_total_bar_of_a_table_without_a_column_level_has_no_label() -> None:
    """costs_discounted_p_ of one scenario: categories in rows, one unnamed column called 0."""
    plan = _plan(_categories(0), "p_s", "s_b")
    assert _bar_labels(build_figure_from_plan(plan).axes[0], "horizontal") == [""]
    assert plan.series == [["fuel"], ["CO2"]]


def test_an_entity_called_0_keeps_its_name() -> None:
    for name in (0, "0"):
        plan = _plan(_categories(name).rename_axis(columns="scenario"), "p_s", "s_b")
        assert _bar_labels(build_figure_from_plan(plan).axes[0], "horizontal") == ["0"]
    df = _table({("0", "n"): [1, 1], ("b", "n"): [1, 1]}, ["unit", "node"])
    ax = build_figure_from_plan(_plan(df, "d_ee", "y_eb")).axes[0]
    assert _bar_labels(ax, "horizontal") == ["0 | n", "b | n"]
