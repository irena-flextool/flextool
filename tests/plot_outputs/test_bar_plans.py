"""Bar charts of hand-made result tables: their plans and the figures drawn from them.

Expected values are derived by hand from the tables below."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from flextool.plot_outputs.config import PlotConfig  # noqa: E402
from flextool.plot_outputs.plan import build_figure_from_plan, compute_live_plan  # noqa: E402

EMPTY = float("nan")
ORIENTATIONS = ["horizontal", "vertical"]


def _table(columns: dict[tuple | str, list[float]], levels: list[str], periods=("p2", "p10")) -> pd.DataFrame:
    """A result table with a row per period and the *columns* over the column *levels*."""
    keys = [key if isinstance(key, tuple) else (key,) for key in columns]
    index = pd.MultiIndex.from_tuples(keys, names=levels) if len(levels) > 1 else pd.Index([k for k, in keys], name=levels[0])
    return pd.DataFrame(np.array(list(columns.values()), dtype=float).T, index=pd.Index(list(periods), name="period"),
                        columns=index)


def _plan(df: pd.DataFrame, dimensions: str, rules: str, settings=None, **cfg):
    return compute_live_plan(df, PlotConfig(map_dimensions_for_plots=[dimensions, rules], **cfg), "test",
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
