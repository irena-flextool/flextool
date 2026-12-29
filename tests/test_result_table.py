"""``flextool/result_table.py`` by hand: the table that every result is, its calculations, what a missing partner means, and a
text table; and the same tables through parquet and CSV files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from flextool.lean_parquet import read_lean_parquet, write_result_table
from flextool.process_outputs._csv_tables import write_table_csv
from flextool.process_outputs.solve_order import with_solves
from flextool.result_table import MissingLabels, ResultTable, TextTable, labels_of_both, one_per, places_of

# Three steps of 2 h: p10 comes before p5 in the run.  u1 and u2 give to the node n, u3 (without any value) to m.
STEPS = pl.DataFrame({"period": ["p10", "p10", "p5"], "time": ["t1", "t2", "t1"]})
UNITS = pl.DataFrame({"unit": ["u1", "u2", "u3"], "node": ["n", "n", "m"]})
FLOW = ResultTable(STEPS, UNITS, pl.DataFrame({"a": [2.0, None, 4.0], "b": [-0.0, 0.0, 1.0], "c": pl.Series([None] * 3, dtype=pl.Float64)}), "flow")
DURATION = ResultTable.total(STEPS, pl.Series([2.0, 2.0, 2.0]), "duration")


def cells(table: ResultTable) -> dict:
    """``{column label: its values}``."""
    return dict(zip(table.column_labels, [table.values[c].to_list() for c in table.values.columns], strict=True))


def prices(rows: pl.DataFrame, **by_node) -> ResultTable:
    return ResultTable(rows, pl.DataFrame({"node": list(by_node)}), pl.DataFrame({k: pl.Series(v, dtype=pl.Float64) for k, v in by_node.items()}), "price")


def test_sums_skip_empty_cells_and_keep_the_order_of_the_run():
    by_node = FLOW.sum_columns(["node"])
    # n: 2 + -0; empty + 0; 4 + 1.  m has empty cells only: 0.
    assert cells(by_node) == {"n": [2.0, 0.0, 5.0], "m": [0.0, 0.0, 0.0]}
    assert list(FLOW.sum_columns(["node"], sort=True).column_labels) == ["m", "n"]

    def sorted_tiers(*tiers: str) -> list[str]:
        table = ResultTable(STEPS[:1], pl.DataFrame({"tier": tiers}), pl.DataFrame([pl.Series(f"c{i}", [1.0]) for i in range(len(tiers))]))
        return list(table.sum_columns(["tier"], sort=True).column_labels)

    assert sorted_tiers("10", "2", "1", "-3") == ["-3", "1", "2", "10"]      # whole numbers by number
    assert sorted_tiers("10", "2", "all") == ["10", "2", "all"]               # with another label, and "01": all as text
    assert sorted_tiers("10", "2", "01") == ["01", "10", "2"]
    energy = FLOW.times(DURATION).sum_rows(["period"])
    # p10 first, as in the run, not p10 < p5 by name alone: the reversed run gives p5 first
    assert energy.rows["period"].to_list() == ["p10", "p5"]
    assert cells(energy) == {("u1", "n"): [4.0, 8.0], ("u2", "n"): [0.0, 2.0], ("u3", "m"): [0.0, 0.0]}
    assert FLOW.at_rows([2, 0, 1]).sum_rows(["period"]).rows["period"].to_list() == ["p5", "p10"]


def test_tables_without_columns_and_a_sum_over_all():
    nothing = ResultTable(STEPS, UNITS[:0], pl.DataFrame(), "nothing")
    assert (nothing.beside(nothing).columns.height, nothing.beside(nothing).rows.height) == (0, 3)
    assert nothing.beside(FLOW).columns.equals(UNITS)
    total = FLOW.sum_columns([])
    assert total.is_total and cells(total) == {"": [2.0, 0.0, 5.0]}
    assert cells(nothing.sum_columns([])) == {"": [0.0, 0.0, 0.0]}
    with pytest.raises(ValueError, match="'flow': a sum over all rows"):
        FLOW.sum_rows([])


def test_a_missing_partner_means_what_the_caller_says():
    price = prices(STEPS[:2], n=[10.0, 20.0], m=[1.0, 1.0])
    with pytest.raises(MissingLabels, match="'price' has no row period 'p5', time 't1'"):
        FLOW.times(price)
    assert cells(FLOW.times(price, missing=0))[("u1", "n")] == [20.0, None, 0.0]
    assert cells(FLOW.times(price, missing="empty"))[("u1", "n")] == [20.0, None, None]
    only_m = prices(STEPS, m=[1.0, 1.0, 1.0])
    with pytest.raises(MissingLabels, match="'price' has no column node 'n'"):
        FLOW.times(only_m)
    assert cells(FLOW.times(only_m, missing=0))[("u2", "n")] == [0.0, 0.0, 0.0]
    assert cells(FLOW.times(only_m, missing="empty"))[("u2", "n")] == [None, None, None]
    # an empty cell of a price that is there is no missing price
    assert cells(FLOW.times(prices(STEPS, n=[None, 1.0, 2.0], m=[0.0] * 3), missing=0))[("u1", "n")] == [None, None, 8.0]


def test_partners_are_found_by_the_levels_they_have():
    by_period = prices(pl.DataFrame({"period": ["p5", "p10"]}), m=[7.0, 7.0], n=[100.0, 10.0])
    assert cells(FLOW.times(by_period))[("u1", "n")] == [20.0, None, 400.0]
    size = pl.DataFrame({"unit": ["u3", "u2", "u1"], "value": [3.0, 5.0, 0.5]})
    assert cells(FLOW.times_column(size)) == {("u1", "n"): [1.0, None, 2.0], ("u2", "n"): [0.0, 0.0, 5.0], ("u3", "m"): [None] * 3}
    with pytest.raises(MissingLabels, match="the factors has no column unit 'u3'"):
        FLOW.times_column(size[1:])
    with pytest.raises(ValueError, match="unit 'u1' more than once"):
        FLOW.times_column(pl.concat([size, size[2:]]))


def test_a_share_of_nothing_is_empty():
    whole = FLOW.sum_columns(["node"])
    # u1 / n = 2/2, -, 4/5; u2 / n = 0/2, 0/0, 1/5; u3 / m: empty cells
    assert cells(FLOW.ratio(whole)) == {("u1", "n"): [1.0, None, 0.8], ("u2", "n"): [0.0, None, 0.2], ("u3", "m"): [None] * 3}


def test_a_ratio_to_nothing_is_empty_or_0():
    """u1 = 2, empty, 4 and u2 = 0, 0, 1 of 0, 0, 2: no ratio to 0, whatever is above the line; as a share it is 0, also where that is empty."""
    whole = ResultTable.total(STEPS, pl.Series([0.0, 0.0, 2.0]))
    assert cells(FLOW.ratio(whole)) == {("u1", "n"): [None, None, 2.0], ("u2", "n"): [None, None, 0.5], ("u3", "m"): [None] * 3}
    assert cells(FLOW.ratio(whole, by_zero=0)) == {("u1", "n"): [0.0, 0.0, 2.0], ("u2", "n"): [0.0, 0.0, 0.5], ("u3", "m"): [0.0, 0.0, None]}
    with pytest.raises(ValueError, match="by_zero=1: it is one of 'empty', 0"):
        FLOW.ratio(whole, by_zero=1)


def test_an_average_counts_the_cells_with_a_value():
    """Weights 1, 3 in p10 and 0 in p5.  u1 has 2 and an empty cell in p10: 2, not (2 + 0) / 4.  u2: 0.  In p5 no weight: empty."""
    weight = ResultTable.total(STEPS, pl.Series([1.0, 3.0, 0.0]))
    assert cells(FLOW.average_rows(["period"], weight)) == {("u1", "n"): [2.0, None], ("u2", "n"): [0.0, None], ("u3", "m"): [None, None]}
    # 1·1 + 3·5 over 4 = 4
    assert cells(prices(STEPS[:2], n=[1.0, 5.0]).average_rows(["period"], weight.at_rows([0, 1]))) == {"n": [4.0]}
    with pytest.raises(ValueError, match="one number for each of its rows"):
        FLOW.average_rows(["period"], weight.at_rows([0, 1]))


def test_a_column_level_to_the_rows():
    """a: x 1, 2, y 3, 4; b: only y 5, 6: a cell without a column is empty."""
    steps = STEPS[:2]
    table = ResultTable(steps, pl.DataFrame({"group": ["a", "b", "a"], "line": ["y", "y", "x"]}), pl.DataFrame({"a": [3.0, 4.0], "b": [5.0, 6.0], "c": [1.0, 2.0]}))
    first = table.stacked("group", first=True)
    assert first.rows.rows() == [("a", "p10", "t1"), ("a", "p10", "t2"), ("b", "p10", "t1"), ("b", "p10", "t2")]
    assert first.rows.columns == ["group", "period", "time"]
    assert cells(first) == {"y": [3.0, 4.0, 5.0, 6.0], "x": [1.0, 2.0, None, None]}
    last = table.stacked("group")
    assert last.rows.rows() == [("p10", "t1", "a"), ("p10", "t1", "b"), ("p10", "t2", "a"), ("p10", "t2", "b")]
    assert cells(last) == {"y": [3.0, 5.0, 4.0, 6.0], "x": [1.0, None, 2.0, None]}
    whole = prices(steps, n=[1.0, 2.0], m=[3.0, 4.0]).stacked("node")
    assert whole.is_total and cells(whole) == {"": [1.0, 3.0, 2.0, 4.0]}
    nothing = ResultTable(steps, UNITS[:0], pl.DataFrame()).stacked("unit", first=True)
    assert nothing.rows.columns == ["unit", "period", "time"] and nothing.rows.height == 0


def test_levels_and_the_order_of_columns():
    named = FLOW.with_levels(node="node", process="unit", kind=pl.lit("flow"))
    assert named.columns.rows() == [("n", "u1", "flow"), ("n", "u2", "flow"), ("m", "u3", "flow")]
    assert named.columns.columns == ["node", "process", "kind"] and named.values.equals(FLOW.values)
    assert ResultTable(STEPS, UNITS[:0], pl.DataFrame()).with_levels(kind=pl.lit("flow")).columns.height == 0
    # by node, the units in their order
    assert list(FLOW.column_order("node").column_labels) == [("u3", "m"), ("u1", "n"), ("u2", "n")]
    assert list(FLOW.column_order(pl.col("unit") == "u1", "unit").column_labels) == [("u2", "n"), ("u3", "m"), ("u1", "n")]


def test_cells_by_themselves():
    table = prices(STEPS, n=[-3.0, None, 0.5], m=[0.0, -0.0, 0.0], z=[None, 0.0, 0.0])
    assert cells(table.clipped(lower=0.0)) == {"n": [0.0, None, 0.5], "m": [0.0] * 3, "z": [None, 0.0, 0.0]}
    assert cells(table.absolute())["n"] == [3.0, None, 0.5] and cells(table.scaled(-2.0))["n"] == [6.0, None, -1.0]
    assert cells(table.filled(7.0))["n"] == [-3.0, 7.0, 0.5]
    assert list(table.without_zero_columns().column_labels) == ["n", "z"]      # an empty cell is no 0
    # |-3| > 2, |0.5| <= 0.5; an empty floor is 0
    assert cells(table.zero_within(prices(STEPS, n=[2.0, 1.0, 0.5], m=[None] * 3, z=[1.0] * 3)))["n"] == [-3.0, None, 0.0]
    with pytest.raises(MissingLabels):
        table.zero_within(prices(STEPS, n=[2.0, 1.0, 0.5]))
    sizes = ResultTable.total(pl.DataFrame({"entity": ["n", "m", "z"]}), pl.Series([2.0, 1.0, 1.0]))
    assert cells(table.times_column(sizes.factors(node="entity")))["n"] == [-6.0, None, 1.0]
    with pytest.raises(ValueError, match="more than one number per row"):
        table.factors()


def test_plus_and_minus():
    draw = ResultTable(STEPS, pl.DataFrame({"node": ["n", "z"], "unit": ["u1", "u9"]}),
                       pl.DataFrame({"a": [1.0, 1.0, None], "b": [None, 3.0, 0.0]}), "draw")
    with pytest.raises(MissingLabels, match="'draw' has no column unit 'u2', node 'n'"):
        FLOW.plus(draw)
    assert cells(FLOW.plus(draw, missing=0)) == {
        ("u1", "n"): [3.0, 1.0, 4.0], ("u2", "n"): [0.0, 0.0, 1.0], ("u3", "m"): [None] * 3, ("u9", "z"): [None, 3.0, 0.0]}
    assert cells(FLOW.minus(draw, missing=0))[("u9", "z")] == [None, -3.0, 0.0]
    assert cells(FLOW.minus(draw, missing="empty")) == {
        ("u1", "n"): [1.0, None, None], ("u2", "n"): [None] * 3, ("u3", "m"): [None] * 3, ("u9", "z"): [None] * 3}
    with pytest.raises(ValueError, match="do not have the same rows"):
        FLOW.plus(FLOW.at_rows([0, 1]))
    with_group = ResultTable(STEPS, UNITS.with_columns(group=pl.lit("g")), FLOW.values, "by_group")
    for one, other in ((FLOW, with_group), (with_group, FLOW)):
        for calculate in (one.plus, one.minus):
            with pytest.raises(ValueError, match="do not have the same column levels"):
                calculate(other, missing=0)


def test_pick_takes_a_column_once_per_label_and_adds_levels():
    groups = pl.DataFrame({"group": ["g2", "g1", "g2"], "node": ["m", "n", "n"]})
    picked = FLOW.pick(groups)
    assert picked.columns.columns == ["unit", "node", "group"]
    assert picked.columns.rows() == [("u3", "m", "g2"), ("u1", "n", "g1"), ("u2", "n", "g1"), ("u1", "n", "g2"), ("u2", "n", "g2")]
    assert cells(picked.sum_columns(["group"])) == {"g2": [2.0, 0.0, 5.0], "g1": [2.0, 0.0, 5.0]}
    more = pl.concat([groups, pl.DataFrame({"group": ["g1"], "node": ["x"]})])
    with pytest.raises(MissingLabels, match="'flow' has no column node 'x'"):
        FLOW.pick(more)
    assert FLOW.pick(more, missing="skip").columns.equals(picked.columns)
    # n twice in g1 would count twice in the sum of g1
    twice = pl.concat([groups, groups[1:2]])
    with pytest.raises(ValueError, match="the choice from the table 'flow' has the label unit 'u1', node 'n', group 'g1' more than once"):
        FLOW.pick(twice)
    assert cells(FLOW.pick(twice, repeated=True).sum_columns(["group"]))["g1"] == [4.0, 0.0, 10.0]
    whole = pl.DataFrame({"unit": ["u9", "u1"], "node": ["n", "n"]})
    assert cells(FLOW.pick(whole, missing=0)) == {("u9", "n"): [0.0] * 3, ("u1", "n"): [2.0, None, 4.0]}
    assert cells(FLOW.pick(whole[:1], missing="empty")) == {("u9", "n"): [None] * 3}


def test_other_rows_and_choices():
    rows = pl.DataFrame({"period": ["p5", "p7"], "time": ["t1", "t1"]})
    with pytest.raises(MissingLabels, match="'flow' has no row period 'p7', time 't1'"):
        FLOW.on_rows(rows)
    assert cells(FLOW.on_rows(rows, missing="empty"))[("u1", "n")] == [4.0, None]
    assert cells(FLOW.on_rows(rows, missing=0)) == {("u1", "n"): [4.0, 0.0], ("u2", "n"): [1.0, 0.0], ("u3", "m"): [None, 0.0]}
    some = FLOW.where(rows=pl.col("time") == "t1", columns=pl.col("unit") != "u2")
    assert some.rows.rows() == [("p10", "t1"), ("p5", "t1")]
    assert cells(some) == {("u1", "n"): [2.0, 4.0], ("u3", "m"): [None, None]}
    # a condition that says neither yes nor no keeps nothing, whether or not another row is left out
    assert FLOW.where(rows=pl.lit(None, dtype=pl.Boolean)).rows.height == 0
    assert FLOW.where(columns=pl.when(pl.col("unit") == "u1").then(True)).columns["unit"].to_list() == ["u1"]
    assert cells(some.emptied(pl.Series([None, True])))[("u1", "n")] == [2.0, None]
    beside = some.beside(some.where(columns=pl.col("unit") == "u1"))
    assert beside.columns["unit"].to_list() == ["u1", "u3", "u1"]


def test_numbers_at_the_places_of_labels():
    """u1 = 2, empty, 4 and u2 = 0, 0, 1 at the steps (p5, t1), one that the table lacks, one without a label, (p10, t2)."""
    wanted = pl.DataFrame({"period": ["p5", "p7", None, "p10"], "time": ["t1", "t1", "t1", "t2"]})
    rows = places_of(wanted, STEPS)
    assert rows.to_list() == [2, None, None, 1]
    columns = places_of(pl.DataFrame({"unit": ["u2", "u9", "u1"], "node": ["n", "n", "n"]}), UNITS)
    nan = float("nan")
    np.testing.assert_array_equal(FLOW.numbers(rows, columns), [[1, nan, 4], [nan] * 3, [nan] * 3, [0, nan, nan]])
    assert FLOW.numbers().shape == (3, 3) and FLOW.numbers(columns=columns[:0]).shape == (3, 0) and FLOW.numbers(rows[:0]).shape == (0, 3)
    with pytest.raises(ValueError, match="unit 'u1' is there more than once"):
        places_of(UNITS.select("unit"), pl.DataFrame({"unit": ["u1", "u1"]}))


def test_the_labels_of_two_frames():
    def both(first: list, second: list) -> list:
        return labels_of_both(*(pl.DataFrame({"node": labels}, schema={"node": pl.String}) for labels in (first, second)))["node"].to_list()

    assert both(["c", "a"], []) == both([], ["c", "a"]) == both(["c", "a"], ["c", "a"]) == ["c", "a"]
    assert both(["c", "a"], ["b", "c"]) == ["a", "b", "c"]


def test_a_sum_that_an_empty_cell_makes_empty():
    assert cells(FLOW.sum_columns(["node"], spread=True)) == {"n": [2.0, None, 5.0], "m": [None] * 3}
    assert cells(ResultTable(STEPS, UNITS[:0], pl.DataFrame()).sum_columns([], spread=True)) == {"": [0.0] * 3}
    assert cells(FLOW.sum_rows(["period"], spread=True)) == {("u1", "n"): [None, 4.0], ("u2", "n"): [0.0, 1.0], ("u3", "m"): [None, None]}


def test_rows_under_other_labels_and_the_long_form():
    """The step before each: none for the first of the run."""
    before = FLOW.at_rows(pl.Series([None, 0, 1], dtype=pl.UInt32), STEPS)
    assert before.rows.equals(STEPS) and cells(before) == {("u1", "n"): [None, 2.0, None], ("u2", "n"): [None, 0.0, 0.0], ("u3", "m"): [None] * 3}
    assert ResultTable(STEPS[:0], UNITS, FLOW.values[:0]).at_rows(pl.Series([None], dtype=pl.UInt32), STEPS[:1]).values.rows() == [(None,) * 3]
    long = FLOW.long()
    assert long.columns == ["period", "time", "unit", "node", "value"]
    assert long.rows() == [("p10", "t1", "u1", "n", 2.0), ("p5", "t1", "u1", "n", 4.0), ("p10", "t1", "u2", "n", 0.0), ("p10", "t2", "u2", "n", 0.0),
                           ("p5", "t1", "u2", "n", 1.0)]
    back = ResultTable.from_long(long, rows=["period", "time"], columns=["unit", "node"], all_rows=STEPS, all_columns=UNITS)
    assert cells(back) == cells(FLOW)
    assert ResultTable(STEPS, UNITS[:0], pl.DataFrame()).long().shape == (0, 5)
    assert cells(FLOW.min_columns(["node"])) == {"n": [0.0, 0.0, 1.0], "m": [None] * 3}


def test_a_sum_that_cancels_is_0():
    """0.1 + 0.2 - 0.3 leaves 5.6e-17 in floating point: 0.  1e-9 beside 1 and -1 is a value, and so are small terms of one sign."""
    one_period = STEPS.with_columns(period=pl.lit("p"))
    labels = pl.DataFrame({"unit": ["cancels", "small", "tiny"], "node": ["n", "n", "m"]})
    table = ResultTable(one_period, labels, pl.DataFrame({"a": [0.1, 0.2, -0.3], "b": [1.0, 1e-9, -1.0], "c": [1e-300, 1e-300, 0.0]}))
    for sums in (table.sum_rows(["period"]), table.sum_rows(["period"], spread=True), table.sum_rows(["period"], nothing="empty")):
        assert sums.values.row(0) == (0.0, pytest.approx(1e-9, rel=1e-6), 2e-300)
    assert table.column_sums().values["c0"].to_list() == [0.0, pytest.approx(1e-9, rel=1e-6), 2e-300]
    of_steps = table.average_rows(["period"], ResultTable.total(one_period, pl.Series([2.0] * 3)))
    assert of_steps.values.row(0)[:2] == (0.0, pytest.approx(1e-9 / 3, rel=1e-6))
    # The same terms side by side, three in one group and one alone, which stays as it is.
    across = ResultTable(STEPS, pl.DataFrame({"unit": ["a", "b", "c", "d"], "node": ["n", "n", "n", "m"]}), pl.DataFrame({
        "a": [0.1, 1.0, None], "b": [0.2, 1e-9, None], "c": [-0.3, -1.0, None], "d": [-5e-17, 5e-17, 1.0]}))
    small = pytest.approx(1e-9, rel=1e-6)
    assert cells(across.sum_columns(["node"])) == {"n": [0.0, small, 0.0], "m": [-5e-17, 5e-17, 1.0]}
    assert cells(across.sum_columns(["node"], sort=True)) == {"m": [-5e-17, 5e-17, 1.0], "n": [0.0, small, 0.0]}
    assert cells(across.sum_columns(["node"], nothing="empty"))["n"] == [0.0, small, None]
    assert cells(across.pick(across.columns[:3]).sum_columns([])) == {"": [0.0, small, 0.0]}


def test_a_small_real_value_beside_large_terms_stays():
    """1e6 - 1e6 + 1e-6: the rounding of 3 terms of that size is at most 11 x 2.2e-16 x 2e6 = 4.9e-9.  With 0.1 + 0.2 - 0.3 in the same row group the
    limit is 1.5e-15.  The same table in other units (x 1e-9, x 1e9) has the same cells 0."""
    one_period = STEPS.with_columns(period=pl.lit("p"))
    labels = pl.DataFrame({"unit": ["cancels", "large"], "node": ["n", "m"]})
    across = pl.DataFrame({"unit": ["a", "b", "c"], "node": ["n", "n", "n"]})
    for unit in (1.0, 1e-9, 1e9):
        down = ResultTable(one_period, labels, pl.DataFrame({"a": [0.1, 0.2, -0.3], "b": [1e6, -1e6, 1e-6]})).scaled(unit)
        assert down.sum_rows(["period"]).values.row(0) == (0.0, pytest.approx(1e-6 * unit, rel=1e-3))
        beside = ResultTable(STEPS, across, pl.DataFrame({"a": [0.1, 1e6, 1.0], "b": [0.2, -1e6, 1.0], "c": [-0.3, 1e-6, 1.0]})).scaled(unit)
        assert cells(beside.sum_columns(["node"]))["n"] == [0.0, pytest.approx(1e-6 * unit, rel=1e-3), pytest.approx(3 * unit)]


def test_the_limit_of_rounding_counts_the_terms_of_the_sum():
    """48 terms: 56 x 2^-52 = 1.2e-14 of their size.  A rest of 1e-13 of it is a value, one of 1e-15 is rounding; many terms never have more than 1e-12.
    The other period has 1,000 steps: its terms do not count for this one."""
    n, size = 48, 48.0
    rows = pl.DataFrame({"period": ["p"] * n + ["q"] * 1000, "time": [f"t{i}" for i in range(n + 1000)]})

    def rest(value: float) -> float:
        terms = [1.0, -1.0] * (n // 2 - 1) + [1.0, -1.0 + value] + [1.0] * 1000
        return ResultTable(rows, pl.DataFrame({"unit": ["u"]}), pl.DataFrame({"a": terms})).sum_rows(["period"]).values["c0"][0]

    assert rest(size * 1e-13) == pytest.approx(size * 1e-13, rel=1e-3)
    assert rest(size * 1e-15) == 0.0
    long = pl.DataFrame({"a": [1.0, -1.0] * 5000 + [1e-7, 0.0]})
    steps = pl.DataFrame({"period": ["p"] * 10002})
    assert ResultTable(steps, pl.DataFrame({"unit": ["u"]}), long).sum_rows(["period"]).values["c0"][0] == pytest.approx(1e-7, rel=1e-3)
    infinite = ResultTable(STEPS, pl.DataFrame({"unit": ["u"]}), pl.DataFrame({"a": [float("inf"), -1.0, 1.0]}))
    assert infinite.sum_rows(["period"]).values["c0"].to_list() == [float("inf"), 1.0]


def test_from_long_keeps_the_order_and_leaves_missing_cells_empty():
    report = pl.DataFrame({"time": ["t2", "t2", "t1"], "line": ["b", "a", "b"], "parameter": ["loading"] * 3, "value": [0.5, float("nan"), 1.5]})
    table = ResultTable.from_long(report, rows=["time"], columns=["line", "parameter"], name="loading")
    assert table.rows["time"].to_list() == ["t2", "t1"]
    assert cells(table) == {("b", "loading"): [0.5, 1.5], ("a", "loading"): [None, None]}
    # given rows and columns: their order, also those without a value; line a is not among them
    given = {"all_rows": pl.DataFrame({"time": ["t1", "t2", "t3"]}), "all_columns": pl.DataFrame({"line": ["c", "b"]})}
    table = ResultTable.from_long(report, rows=["time"], columns=["line"], outside="skip", **given)
    assert table.rows["time"].to_list() == ["t1", "t2", "t3"]
    assert cells(table) == {"c": [None] * 3, "b": [1.5, 0.5, None]}
    with pytest.raises(ValueError, match="'loading' has two values for one cell: time 't2', parameter 'loading'"):
        ResultTable.from_long(report, rows=["time"], columns=["parameter"], name="loading")
    with pytest.raises(MissingLabels, match="'loading' has a value outside its rows and columns: time 't2', line 'a'"):
        ResultTable.from_long(report, rows=["time"], columns=["line"], name="loading", **given)
    nothing = ResultTable.from_long(report[:0], rows=["time"], columns=["line"])
    assert (nothing.rows.height, nothing.columns.height, nothing.is_empty, nothing.is_set) == (0, 0, True, False)


def test_a_missing_label_is_refused_not_lost():
    """Of a frame joined from the left, a row can have a value and no outage: its 120 must not vanish."""
    report = pl.DataFrame({"time": ["t1", "t2", None], "outage": ["lineA", None, "lineA"], "value": [90.0, 120.0, 80.0]})
    with pytest.raises(ValueError, match=r"'loading' has a missing label \(null\) of the level 'outage', in row 1"):
        ResultTable.from_long(report[:2], rows=["time"], columns=["outage"], name="loading")
    with pytest.raises(ValueError, match="'loading' has a missing label .* of the level 'time', in row 2"):
        ResultTable.from_long(report, rows=["time"], columns=["outage"], name="loading")
    with pytest.raises(ValueError, match="missing label .* of the level 'node'"):
        ResultTable(STEPS, pl.DataFrame({"node": ["n", None]}), FLOW.values.select("c0", "c1"))
    with pytest.raises(ValueError, match="missing label .* of the level 'node'"):
        FLOW.pick(pl.DataFrame({"node": ["n", None]}))


def test_the_first_or_the_last_of_the_rows_with_the_same_labels():
    """p5 has rows of a and b, p10 of b only: the first is a's and b's, the last b's and b's, in the order of the frame.  The first value
    of p5 that is not empty: 2 of a in u1, 4 of b in u2."""
    rows = pl.DataFrame({"solve": ["a", "b", "b"], "period": ["p5", "p10", "p5"]})
    assert one_per(rows, ["period"], keep="first").rows() == [("a", "p5"), ("b", "p10")]
    assert one_per(rows, ["period"], keep="last").rows() == [("b", "p10"), ("b", "p5")]
    table = ResultTable(rows, pl.DataFrame({"unit": ["u1", "u2"]}), pl.DataFrame({"c0": [2.0, 1.0, 3.0], "c1": [None, None, 4.0]}))
    assert table.at_rows([]).rows.columns == ["solve", "period"] and table.at_rows([]).rows.height == 0
    first = table.first_rows(["period"])
    assert first.rows.rows() == [("p5",), ("p10",)] and first.values.rows() == [(2.0, 4.0), (1.0, None)]


def test_labels_and_values_of_other_types():
    """Labels become text as Python writes them; categories are text; a table has numbers or text, nothing else."""
    kinds = pl.Enum(["zz", "lineB", "lineA"])
    report = pl.DataFrame({"t": [2, 1], "size": [1e-05, 1e-05], "outage": pl.Series(["lineA", "lineB"], dtype=kinds), "n": [3, 4]})
    table = ResultTable.from_long(report, rows=["t"], columns=["size"], value="outage")
    assert table.rows["t"].to_list() == ["2", "1"] and cells(table) == {"1e-05": ["lineA", "lineB"]}
    assert cells(ResultTable.from_long(report, rows=["outage"], columns=["size"], value="n")) == {"1e-05": [3.0, 4.0]}
    with pytest.raises(ValueError, match="neither numbers nor text: Date"):
        ResultTable.from_long(report.with_columns(day=pl.date(2020, 1, 1)), rows=["t"], columns=["size"], value="day")


@pytest.mark.parametrize("wrong", ["zero", "skip", None, False, True, 0.0, 1])
def test_missing_takes_its_three_values_only(wrong):
    """Also where nothing is missing."""
    size = pl.DataFrame({"unit": ["u1", "u2", "u3"], "value": [1.0, 1.0, 1.0]})
    for calculate in (lambda: FLOW.times(DURATION, missing=wrong), lambda: FLOW.ratio(DURATION, missing=wrong), lambda: FLOW.plus(FLOW, missing=wrong),
                      lambda: FLOW.minus(FLOW, missing=wrong), lambda: FLOW.on_rows(STEPS[:1], missing=wrong), lambda: FLOW.times_column(size, missing=wrong)):
        with pytest.raises(ValueError, match="missing=.*it is one of 'error', 'empty', 0"):
            calculate()
    if wrong != "skip":
        with pytest.raises(ValueError, match="missing="):
            FLOW.pick(UNITS, missing=wrong)


def test_nan_never_stays():
    nan, inf = float("nan"), float("inf")
    one = pl.DataFrame({"unit": ["u"]})
    table = ResultTable(STEPS, one, pl.DataFrame({"a": [nan, inf, 1.0]}))
    assert cells(table) == {"u": [None, inf, 1.0]}
    assert cells(table.sum_rows(["period"])) == {"u": [inf, 1.0]}
    assert cells(table.minus(table)) == {"u": [None, None, 0.0]}
    assert cells(table.times(ResultTable.total(STEPS, pl.Series([1.0, 0.0, nan])))) == {"u": [None, None, None]}
    assert cells(table.times_column(pl.DataFrame({"unit": ["u"], "value": [nan]}))) == {"u": [None] * 3}
    both = ResultTable(STEPS, pl.DataFrame({"unit": ["u", "v"]}), pl.DataFrame({"a": [inf] * 3, "b": [-inf, inf, 1.0]}))
    assert cells(both.sum_columns([]))[""] == [None, inf, inf]


WORST = ResultTable.from_long(
    pl.DataFrame({"period": ["p10", "p10", "p5"], "time": ["t2", "t1", "t1"], "group": ["south", "north", "north"], "outage": ["line, 1", None, 'the "big" unit']}),
    rows=["period", "time"], columns=["group"], value="outage", all_rows=STEPS, name="worst_outage")


def test_a_text_table_holds_text_and_refuses_calculation():
    assert WORST.is_text
    assert cells(WORST) == {"south": [None, "line, 1", None], "north": [None, None, 'the "big" unit']}
    calculations = {
        "times": lambda t: t.times(DURATION), "factor": lambda t: DURATION.times(t, missing=0), "ratio": lambda t: t.ratio(DURATION),
        "times_column": lambda t: t.times_column(pl.DataFrame({"group": ["south", "north"], "value": [1.0, 1.0]})),
        "plus": lambda t: t.plus(t), "minus": lambda t: t.minus(t), "sum_columns": lambda t: t.sum_columns(["group"]),
        "sum_rows": lambda t: t.sum_rows(["period"]), "average": lambda t: t.average_rows(["period"], DURATION), "stacked": lambda t: t.stacked("group"),
        "scaled": lambda t: t.scaled(2.0), "clipped": lambda t: t.clipped(lower=0.0), "absolute": lambda t: t.absolute(), "filled": lambda t: t.filled(),
        "zero_within": lambda t: t.zero_within(DURATION), "without_zero_columns": lambda t: t.without_zero_columns(), "zeros": lambda t: t.on_rows(pl.DataFrame({"period": ["x"], "time": ["y"]}), missing=0)}
    for what, calculate in calculations.items():
        with pytest.raises(TextTable, match="'worst_outage' has text values"):
            calculate(WORST)
            pytest.fail(what)
    # choosing rows and columns is no calculation
    assert cells(WORST.where(rows=pl.col("time") == "t2", columns=pl.col("group") == "south")) == {"south": ["line, 1"]}
    assert cells(WORST.on_rows(STEPS[2:]))["north"] == ['the "big" unit']
    with pytest.raises(ValueError, match="neither all numbers"):
        ResultTable(STEPS, pl.DataFrame({"g": ["a", "b"]}), pl.DataFrame({"a": [1.0] * 3, "b": ["x"] * 3}))


# ---------------------------------------------------------------------------
# through files

NO_COLUMNS = ResultTable(STEPS, UNITS[:0], pl.DataFrame(), "no_columns")
NO_ROWS = ResultTable(STEPS[:0], UNITS, FLOW.values[:0], "no_rows")
MEMBERS = ResultTable.set_of(pl.DataFrame({"group": ["g2", "g1"], "node": ["n", "m"]}), "members")
COSTS = ResultTable.total(pl.DataFrame({"category": ["starts", "co2"]}), pl.Series([1.5, 0.0]), "costs")


@pytest.mark.parametrize("table", [FLOW, WORST, NO_COLUMNS, NO_ROWS, MEMBERS, COSTS], ids=lambda t: t.name)
def test_a_table_comes_back_from_parquet_as_it_was(tmp_path: Path, table: ResultTable):
    path = tmp_path / f"{table.name}.parquet"
    write_result_table(table.under("scenario", "S1"), path)
    back = read_lean_parquet(path).without_first_level()
    assert back.name == table.name
    assert back.rows.equals(table.rows) and back.rows.schema == table.rows.schema
    assert back.columns.equals(table.columns) and back.values.equals(table.values)
    assert (back.is_set, back.is_total, back.is_text) == (table.is_set, table.is_total, table.is_text)


def test_a_script_reads_the_file_with_pandas(tmp_path: Path):
    """A column per column, named by the text of its label with the scenario first, then the row levels as last columns."""
    write_result_table(FLOW.under("scenario", "S1"), tmp_path / "flow.parquet")
    frame = pd.read_parquet(tmp_path / "flow.parquet")
    assert list(frame.columns) == ["('S1', 'u1', 'n')", "('S1', 'u2', 'n')", "('S1', 'u3', 'm')", "period", "time"]
    assert frame["period"].tolist() == ["p10", "p10", "p5"]
    assert frame["('S1', 'u1', 'n')"].tolist() == pytest.approx([2.0, float("nan"), 4.0], nan_ok=True)
    write_result_table(COSTS.under("scenario", "S1"), tmp_path / "costs.parquet")
    assert list(pd.read_parquet(tmp_path / "costs.parquet").columns) == ["S1", "category"]


def _csv(tmp_path: Path, table: ResultTable) -> list[str]:
    write_table_csv(table, str(tmp_path / "t.csv"))
    return (tmp_path / "t.csv").read_text(encoding="utf-8").splitlines()


def test_csv_files(tmp_path: Path):
    solves = pl.DataFrame({"period": ["p10", "p10"], "time": ["t1", "t2"], "solve": ["roll_0", "roll_1"]})
    # a header row per level; the solve in front of the period, none for (p5, t1); -0 as 0, an empty cell as nothing
    assert _csv(tmp_path, with_solves(FLOW.without_negative_zero(), solves, {})) == [
        "solve,period,time,u1,u2,u3", ",,,n,n,m", "roll_0,p10,t1,2,0,", "roll_1,p10,t2,,0,", ",p5,t1,4,1,"]
    # text with a separator or a quotation mark is quoted
    assert _csv(tmp_path, WORST) == ["period,time,south,north", "p10,t1,,", 'p10,t2,"line, 1",', 'p5,t1,,"the ""big"" unit"']
    assert _csv(tmp_path, NO_COLUMNS) == ["period,time", ",", "p10,t1", "p10,t2", "p5,t1"]
    assert _csv(tmp_path, with_solves(MEMBERS, solves, {})) == ["group,node", "g2,n", "g1,m"]
    assert _csv(tmp_path, COSTS) == ["category,value", "starts,1.5", "co2,0"]
    per_period = FLOW.times(DURATION).sum_rows(["period"])
    assert _csv(tmp_path, with_solves(per_period, solves, {"p10": "invest"}))[2:] == ["invest,p10,4,0,0", ",p5,8,2,0"]


def test_csv_numbers_have_eight_digits(tmp_path: Path):
    """As ``%.8g`` writes them: from 1e8 and below 1e-4 with an exponent; no point in a whole number."""
    given = [632.686463, 0.0, 1234567.0, 12345678.9, 1 / 3, 1.5e-05, 0.00012345678, 123456789.0, 1e15, -2.0, -0.25, 99999999.6, float("inf")]
    texts = ["632.68646", "0", "1234567", "12345679", "0.33333333", "1.5e-05", "0.00012345678", "1.2345679e+08", "1e+15", "-2", "-0.25",
             "1e+08", "inf"]
    rows = pl.DataFrame({"n": [str(i) for i in range(len(given))]})
    table = ResultTable(rows, pl.DataFrame({"x": ["a"]}), pl.DataFrame({"a": given}))
    assert [line.split(",")[1] for line in _csv(tmp_path, table)[1:]] == texts
