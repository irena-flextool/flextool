"""The dimension rules of time charts on hand-made tables (``plot_outputs.dimension_rules``), and the stack drawn from them.

The table: periods p1 and p2 with three steps each, 6 rows; unit ``a`` is 1, 2, 3 in p1 and 4, 5, 6 in p2; unit ``b`` is
10 at (p1, t1) and empty everywhere else.  A time block starts at (p2, t1).
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.dimension_rules import apply_dimension_rules, period_weights, with_timeline_gaps
from flextool.plot_outputs.format_helpers import break_pairs
from flextool.plot_outputs.plan import build_figure_from_plan
from tests._support.plot_figures import live_plan, year_weights
from tests._support.result_frames import plot_table

ROWS = [("p1", "t1"), ("p1", "t2"), ("p1", "t3"), ("p2", "t1"), ("p2", "t2"), ("p2", "t3")]
BREAKS = pd.MultiIndex.from_tuples([("p2", "t1")], names=["period", "time"])
EMPTY = float("nan")


def _table() -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples(ROWS, names=["period", "time"])
    return pd.DataFrame({"a": [1.0, 2, 3, 4, 5, 6], "b": [10.0] + [EMPTY] * 5}, index=index).rename_axis(columns="unit")


def _ruled(rules: str, df: pd.DataFrame | None = None, weights=None, dims: str = "dt_e", **cfg):
    config = PlotConfig(map_dimensions_for_plots=[dims, rules], **cfg)
    return apply_dimension_rules(plot_table(_table() if df is None else df), config, year_weights(weights),
                                 break_pairs(BREAKS))


def _series(ruled) -> dict:
    return {s if len(s) > 1 else s[0]: ruled.values[:, i].tolist() for i, s in enumerate(ruled.series)}


def _same(got: dict, expected: dict) -> None:
    assert got.keys() == expected.keys()
    for name, values in expected.items():
        assert got[name] == pytest.approx(values, nan_ok=True), name


def test_y_sums_the_periods_with_their_years() -> None:
    """p1 stands for 2 years, p2 for 3: a = 1*2 + 4*3 = 14, 2*2 + 5*3 = 19, 3*2 + 6*3 = 24.  b has a value at (p1, t1)
    only: 10*2 = 20, and nothing at t2 and t3 (empty, not 0)."""
    ruled = _ruled("yt_l", weights=pd.Series({"p1": 2.0, "p2": 3.0}))
    assert ruled.rows.columns == ["time"] and ruled.rows["time"].to_list() == ["t1", "t2", "t3"]
    _same(_series(ruled), {"a": [14, 19, 24], "b": [20, EMPTY, EMPTY]})
    assert ruled.summed == ("period",)


def test_z_divides_by_the_years_of_all_periods() -> None:
    """The sums of the 'y' rule over 2 + 3 = 5 years; b also, although p2 is empty: 20 / 5 = 4."""
    _same(_series(_ruled("zt_l", weights=pd.Series({"p1": 2.0, "p2": 3.0}))),
          {"a": [14 / 5, 19 / 5, 24 / 5], "b": [4, EMPTY, EMPTY]})


def test_without_years_a_period_is_one_year() -> None:
    """'y' is the plain sum 1 + 4, 2 + 5, 3 + 6 and 'z' the plain mean of the two periods."""
    _same(_series(_ruled("yt_l")), {"a": [5, 7, 9], "b": [10, EMPTY, EMPTY]})
    _same(_series(_ruled("zt_l")), {"a": [2.5, 3.5, 4.5], "b": [5, EMPTY, EMPTY]})


def test_each_scenario_has_its_own_years() -> None:
    """Scenarios S (2 and 3 years) and T (1 and 1), both with the table's unit a.  'z': S as above; T (1 + 4) / 2 = 2.5,
    3.5, 4.5.  Summing the scenarios after that ('m') adds the two means: 2.8 + 2.5 = 5.3, 7.3, 9.3."""
    df = pd.concat({"S": _table()[["a"]], "T": _table()[["a"]]}, axis=1, names=["scenario"])
    weights = pd.DataFrame({"S": [2.0, 3.0], "T": [1.0, 1.0]}, index=["p1", "p2"])
    _same(_series(_ruled("zt_lm", df, weights, dims="dt_se")), {"S": [2.8, 3.8, 4.8], "T": [2.5, 3.5, 4.5]})
    _same(_series(_ruled("zt_ml", df, weights, dims="dt_se")), {"a": [5.3, 7.3, 9.3]})


def test_i_averages_chunks_that_restart_at_a_break() -> None:
    """Chunks of 2 steps: p1 has (t1, t2) = 1.5 and the rest (t3) = 3; p2 starts again: 4.5 and 6.  b: the mean of its one
    value in (t1, t2) is 10; the others are empty.  A chunk is named by its first step."""
    ruled = _ruled("ti_l", time_average_duration="2")
    assert ruled.rows.rows() == [("p1", "t1"), ("p1", "t3"), ("p2", "t1"), ("p2", "t3")]
    _same(_series(ruled), {"a": [1.5, 3, 4.5, 6], "b": [10, EMPTY, EMPTY, EMPTY]})
    # one empty row before the break, named as the row before it
    gapped = with_timeline_gaps(ruled, break_pairs(BREAKS), 1)
    assert gapped.rows.rows() == [("p1", "t1"), ("p1", "t3"), ("p1", "t3"), ("p2", "t1"), ("p2", "t3")]
    _same(_series(gapped), {"a": [1.5, 3, EMPTY, 4.5, 6], "b": [10] + [EMPTY] * 4})


def test_i_restarts_at_a_break_within_a_period() -> None:
    """One period of 6 steps 1..6 with a break before the fourth, chunks of 2: (1, 2), (3) | (4, 5), (6)."""
    df = pd.DataFrame({"a": [1.0, 2, 3, 4, 5, 6]}, index=pd.MultiIndex.from_tuples(
        [("p2", t) for t in ("t8", "t9", "t10", "t1", "t2", "t3")], names=["period", "time"])).rename_axis(columns="unit")
    ruled = _ruled("ti_l", df, time_average_duration="2")
    assert ruled.rows["time"].to_list() == ["t8", "t10", "t1", "t3"]
    _same(_series(ruled), {"a": [1.5, 3, 4.5, 6]})


def test_a_period_of_no_years_leaves_an_infinite_sum_empty() -> None:
    """p1 stands for no years, p2 for 5, and u1 is infinite in p1: infinity times 0 is no number, so the sum of u1 is empty,
    not 1 * 5 = 5.  u2 is 3 * 0 + 2 * 5 = 10, and u3, empty in p1, 4 * 5 = 20."""
    df = pd.DataFrame({"u1": [math.inf, 1], "u2": [3.0, 2], "u3": [EMPTY, 4]},
                      index=pd.Index(["p1", "p2"], name="period")).rename_axis(columns="unit")
    got = _series(_ruled("y_g", df, pd.Series({"p1": 0.0, "p2": 5.0}), dims="d_e"))
    _same(got, {"u1": [EMPTY], "u2": [10], "u3": [20]})


def test_years_with_two_columns_for_a_scenario_are_refused() -> None:
    df = pd.DataFrame({"a": [1.0, 2], "b": [3.0, 4]}, index=pd.Index(["p1", "p2"], name="period")).rename_axis(columns="unit")
    with pytest.raises(ValueError, match="one column per scenario, not 2"):
        period_weights(plot_table(df))


def test_a_period_moved_to_the_series_keeps_the_steps() -> None:
    """'u' on the period: one series per (unit, period), over the steps; the empty series (b, p2) is dropped."""
    ruled = _ruled("ut_l")
    assert ruled.series_levels == ("unit", "period") and ruled.roles == "lu"
    _same(_series(ruled), {("a", "p1"): [1, 2, 3], ("a", "p2"): [4, 5, 6], ("b", "p1"): [10, EMPTY, EMPTY]})


def test_a_square_table_turned_around() -> None:
    """Two periods x two units, u1 = 1, 3 and u2 = 2, 4, with the units as bars and the periods side by side: at u1 the
    bars 1 and 3, at u2 2 and 4 (a table of the same shape, but not the same)."""
    df = pd.DataFrame({"u1": [1.0, 3], "u2": [2.0, 4]}, index=pd.Index(["p1", "p2"], name="period")).rename_axis(columns="unit")
    ruled = _ruled("g_b", df, dims="d_e")
    assert ruled.rows.rows() == [("u1",), ("u2",)] and ruled.series == (("p1",), ("p2",))
    assert ruled.values.tolist() == [[1, 3], [2, 4]]


def test_a_level_split_between_axis_and_series_keeps_empty_places() -> None:
    """The period to the series, unit and step on the axis of bars: b has a value at (p1, t1) only, so its other labels
    have no bar, and a none beside b's."""
    ruled = _ruled("gb_b")
    assert ruled.rows.columns == ["time", "unit"] and ruled.series == (("p1",), ("p2",))
    assert dict(zip(ruled.rows.rows(), ruled.values.tolist())) == {
        ("t1", "a"): [1, 4], ("t1", "b"): [10, pytest.approx(EMPTY, nan_ok=True)], ("t2", "a"): [2, 5], ("t3", "a"): [3, 6]}


def test_labels_of_the_axis_at_one_step_keep_their_order() -> None:
    """The stage (a column level) stands on the time axis beside the step.  p1 has the even steps of 60, p2 all of them, so the
    steps are met as 2, 4, ..., 1, 3, ... and put in the order 1 ... 60; at each step the stages keep the table's order B, A, C.
    The value of step n is n, 100 + n and 200 + n, summed over the periods: twice that for an even n."""
    steps = [("p1", f"t{n}") for n in range(2, 61, 2)] + [("p2", f"t{n}") for n in range(1, 61)]
    df = pd.DataFrame({stage: [add + int(t[1:]) for _, t in steps] for stage, add in (("B", 0.0), ("A", 100.0), ("C", 200.0))},
                      index=pd.MultiIndex.from_tuples(steps, names=["period", "time"])).rename_axis(columns="stage")
    ruled = _ruled("mt_t", df)
    assert ruled.rows.rows() == [(f"t{n}", stage) for n in range(1, 61) for stage in "BAC"]
    assert ruled.values[:, 0].tolist() == [(add + n) * (2 - n % 2) for n in range(1, 61) for add in (0, 100, 200)]


#: Prints the sums and means of a table of 3 periods, 1000 steps, 2 scenarios, 20 units and 2 nodes: its values, exactly.
_SUMS = """
import numpy as np, polars as pl
from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.dimension_rules import apply_dimension_rules, period_weights
from flextool.plot_outputs.long_table import plot_table
from flextool.result_table import ResultTable

def table(rows, columns, values):
    return plot_table(ResultTable.of_matrix(rows, columns, values))

random = np.random.default_rng(5)
rows = pl.DataFrame([(f"p{p}", f"t{t}") for p in range(3) for t in range(1000)], schema=["period", "time"], orient="row")
columns = pl.DataFrame([(s, f"u{u}", n) for s in "ST" for u in range(20) for n in "ab"], schema=["scenario", "unit", "node"], orient="row")
values = random.normal(size=(80, 3000)) * 10.0 ** random.integers(-4, 6, size=(80, 3000))
years = period_weights(table(pl.DataFrame({"period": ["p0", "p1", "p2"]}), pl.DataFrame({"scenario": ["S", "T"]}),
                             np.array([[5, 7.3, 2.1], [1, 2, 3.3]])))
print("threads", pl.thread_pool_size())
for rules in ("ya_gbm", "za_gbm", "aa_gba"):
    print(rules, apply_dimension_rules(table(rows, columns, values), PlotConfig(map_dimensions_for_plots=["dt_see", rules]),
                                       years).values.tolist())
"""


def test_the_sums_do_not_depend_on_the_threads() -> None:
    """The same plan to the last digit with 1 and with 8 threads (the number is fixed when polars is loaded)."""
    def printed(threads: int) -> list[str]:
        env = os.environ | {"POLARS_MAX_THREADS": str(threads), "PYTHONPATH": str(Path(__file__).parents[2])}
        lines = subprocess.run([sys.executable, "-c", _SUMS], env=env, capture_output=True, encoding="utf-8",
                               check=True).stdout.splitlines()
        assert lines[0] == f"threads {threads}" and len(lines) == 4
        return lines[1:]

    assert printed(1) == printed(8)


def test_a_sum_or_mean_of_empty_cells_is_empty() -> None:
    """Steps of u1: 1, then three empty; u2: empty, 2, empty, empty.  Chunks of 2: u1 = 1 (the mean of its one value), u2 = 2,
    then empty.  Summed over the units: 1, 2, then empty, not 0."""
    index = pd.MultiIndex.from_tuples([("p1", t) for t in ("t1", "t2", "t3", "t4")], names=["period", "time"])
    df = pd.DataFrame({"u1": [1.0, EMPTY, EMPTY, EMPTY], "u2": [EMPTY, 2, EMPTY, EMPTY]}, index=index).rename_axis(columns="unit")
    _same(_series(_ruled("ti_l", df, time_average_duration="2")), {"u1": [1, EMPTY], "u2": [2, EMPTY]})
    assert _ruled("tt_m", df).values[:, 0].tolist() == pytest.approx([1, 2, EMPTY, EMPTY], nan_ok=True)


def test_a_average_ignores_empty_cells() -> None:
    """The mean of the units: (1 + 10) / 2 at the first step, a alone after it."""
    ruled = _ruled("tt_a")
    assert ruled.series == ((),) and ruled.averaged == ("unit",)
    assert ruled.values[:, 0].tolist() == [5.5, 2, 3, 4, 5, 6]


def test_an_empty_step_stays_a_row() -> None:
    df = _table()
    df.iloc[1] = EMPTY
    ruled = _ruled("tt_l", df)
    assert len(ruled.rows) == 6 and np.isnan(ruled.values[1]).all()


# ---------------------------------------------------------------------------
#  Stacks
# ---------------------------------------------------------------------------

def _stack_figure(bars: bool):
    """Items p = 3, 1 (positive), n = -2, -2 (negative) and m = 4, -1 (both signs), listed in this order in the plot
    settings' legend order (a shared colour map); with *bars* one stacked bar per chunk of one step."""
    index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    df = pd.DataFrame({"m": [4.0, -1.0], "n": [-2.0, -2.0], "p": [3.0, 1.0]}, index=index).rename_axis(columns="unit")
    cfg = PlotConfig(map_dimensions_for_plots=["dt_e", "tis" if bars else "tts"], legend="all",
                     time_average_duration="1" if bars else None)
    plan = live_plan(df, cfg, "stack")
    plan.shared_color_map = {"p": (1.0, 0.0, 0.0), "n": (0.0, 1.0, 0.0), "m": (0.0, 0.0, 1.0)}
    return plan, build_figure_from_plan(plan)


@pytest.mark.parametrize("bars", [False, True])
def test_stack_of_positive_negative_and_mixed_items(bars: bool) -> None:
    """By hand: on either side of zero the item listed last is the nearest to it and the one listed first the outermost.

    * above zero m first (4, 0), then p on it (4..7 and 0..1): the stack tops are 7 and 1;
    * below zero m first (0, -1), then n under it (0..-2 and -1..-3): the bottoms are -2 and -3.

    The legend reads the stack from the top: p, m (positive, downward), then n (negative; m has its entry already)."""
    plan, fig = _stack_figure(bars)
    ax = fig.axes[0]
    spans = {}
    if bars:
        for container in ax.containers:
            spans[container.get_label()] = [tuple(sorted((r.get_y(), r.get_y() + r.get_height())))
                                            for r in container.patches]
    else:
        for area in ax.collections:
            points = np.concatenate([path.vertices for path in area.get_paths()])
            spans[area.get_label()] = [(points[points[:, 0] == x][:, 1].min(), points[points[:, 0] == x][:, 1].max())
                                       for x in (0, 1)]
    assert spans == {"m_pos": [(0, 4), (0, 0)], "p": [(4, 7), (0, 1)], "m_neg": [(0, 0), (-1, 0)],
                     "n": [(-2, 0), (-3, -1)]}
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["p", "m", "n"]
    # 5 % of the height 7 - (-3) = 10 on either side, over the whole timeline
    lo, hi = plan.subplot_y_ranges[0]
    assert math.isclose(lo, -3.5) and math.isclose(hi, 7.5)


def test_the_axis_fits_the_sums_that_are_drawn() -> None:
    """The scenarios are summed ('m'), so a line is: 1 + 2 = 3 and 4 + 6 = 10 at the top.  The
    axis goes from 0 to 10 with 5 % on either side (-0.5 to 10.5), not to the largest single value 6."""
    index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    columns = pd.MultiIndex.from_tuples([("S", "u"), ("T", "u")], names=["scenario", "unit"])
    df = pd.DataFrame([[1.0, 2.0], [4.0, 6.0]], index=index, columns=columns)
    plan = live_plan(df, PlotConfig(map_dimensions_for_plots=["dt_se", "tt_ml"]), "x")
    assert plan.frame["s0"].to_list() == [3, 10]
    assert plan.subplot_y_ranges == [pytest.approx((-0.5, 10.5))]


#: Four items over two steps, in legend order p1, n1, n2, p2; m is added with both signs.
_ITEMS = {"p1": [3.0, 3], "n1": [-1.0, -1], "n2": [-2.0, -2], "p2": [4.0, 4], "m": [1.0, -1]}


@pytest.mark.parametrize("legend", ["all", "shared"])
def test_a_shared_legend_reads_the_stack_like_that_of_a_subplot(legend) -> None:
    """Listed p1, n1, n2, p2, m: above zero m is nearest zero, then p2, p1 on top; below zero m, n2, then n1 at the bottom.
    From the top: p1, p2, m; from zero down (m has its entry): n2, n1."""
    index = pd.MultiIndex.from_tuples([("p", "t1"), ("p", "t2")], names=["period", "time"])
    df = pd.DataFrame(_ITEMS, index=index).rename_axis(columns="parameter")        # a category: in table order
    plan = live_plan(df, PlotConfig(map_dimensions_for_plots=["dt_p", "tt_s"], legend=legend), "x")
    plan.shared_color_map = dict.fromkeys(_ITEMS, (0.0, 0.0, 1.0))
    texts = [t.get_text() for t in build_figure_from_plan(plan).axes[0].get_legend().get_texts()]
    assert texts == ["p1", "p2", "m", "n2", "n1"]


def test_a_shared_legend_takes_the_side_of_an_item_from_the_whole_plot() -> None:
    """x is negative in node n1 and positive at the last step of n2: on the positive side, also in the file of n1 and
    when the window ends before that step.  y is negative everywhere."""
    index = pd.MultiIndex.from_tuples([("p", "t1"), ("p", "t2")], names=["period", "time"])
    df = pd.DataFrame({("n1", "y"): [-1.0, -1], ("n1", "x"): [-1.0, -1], ("n2", "x"): [0.0, 2]}, index=index)
    df.columns.names = ["node", "parameter"]
    cfg = PlotConfig(map_dimensions_for_plots=["dt_ep", "tt_us"], legend="shared", max_subplots_per_file=1)
    fig = build_figure_from_plan(live_plan(df, cfg, "x"), 0, (0, 1))
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == ["x", "y"]


# ---------------------------------------------------------------------------
#  Repeated row labels
# ---------------------------------------------------------------------------

def test_a_repeated_row_keeps_the_last_value(caplog) -> None:
    """Two solve windows overlap at t2 and t3: a is 2 then 20 at t2, and 3 then empty at t3 (the 3 stays); b is empty then
    7 at t2.  The sum over the units counts a step once (t2: 20 + 7).  One log line, naming the table."""
    index = pd.MultiIndex.from_tuples([("p", t) for t in ("t1", "t2", "t3", "t2", "t3", "t4")], names=["period", "time"])
    df = pd.DataFrame({"a": [1.0, 2, 3, 20, EMPTY, 4], "b": [EMPTY, EMPTY, EMPTY, 7, EMPTY, EMPTY]}, index=index)
    table = plot_table(df.rename_axis(columns="unit"), "flow_dt_e")
    lines = apply_dimension_rules(table, PlotConfig(map_dimensions_for_plots=["dt_e", "tt_l"]))
    assert lines.rows["time"].to_list() == ["t1", "t2", "t3", "t4"]
    _same(_series(lines), {"a": [1, 20, 3, 4], "b": [EMPTY, 7, EMPTY, EMPTY]})
    total = apply_dimension_rules(table, PlotConfig(map_dimensions_for_plots=["dt_e", "tt_m"]))
    assert total.values[:, 0].tolist() == [1, 27, 3, 4]
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1 and "flow_dt_e: 2 row labels" in messages[0] and "p | t2" in messages[0]


def test_an_average_counts_every_cell_once() -> None:
    """'a' over two levels is one mean of the filled cells, not a mean of means: node n1 has units 1 and 3, n2 one unit 8,
    so (1 + 3 + 8) / 3 = 4 (the mean of the node means 2 and 8 would be 5)."""
    index = pd.MultiIndex.from_tuples([("p", "t1")], names=["period", "time"])
    columns = pd.MultiIndex.from_tuples([("n1", "u1"), ("n1", "u2"), ("n2", "u1")], names=["node", "unit"])
    df = pd.DataFrame([[1.0, 3.0, 8.0]], index=index, columns=columns)
    assert _ruled("tt_aa", df, dims="dt_ee").values.tolist() == [[4.0]]
    # 'a' on one of the two levels keeps the other: the mean of each node
    _same(_series(_ruled("tt_la", df, dims="dt_ee")), {"n1": [2], "n2": [8]})
