"""``flextool/result_table.py`` by hand: the table that every result is, its calculations, what a missing partner means, and a
text table; and the same tables through parquet and CSV files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from flextool.lean_parquet import read_result_table, write_result_table
from flextool.process_outputs._csv_tables import with_solves, write_table_csv
from flextool.result_table import MissingLabels, ResultTable, TextTable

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
    energy = FLOW.times(DURATION).sum_rows(["period"])
    # p10 first, as in the run, not p10 < p5 by name alone: the reversed run gives p5 first
    assert energy.rows["period"].to_list() == ["p10", "p5"]
    assert cells(energy) == {("u1", "n"): [4.0, 8.0], ("u2", "n"): [0.0, 2.0], ("u3", "m"): [0.0, 0.0]}
    assert FLOW.at_rows([2, 0, 1]).sum_rows(["period"]).rows["period"].to_list() == ["p5", "p10"]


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
    beside = some.beside(some.where(columns=pl.col("unit") == "u1"))
    assert beside.columns["unit"].to_list() == ["u1", "u3", "u1"]


def test_from_long_keeps_the_order_and_leaves_missing_cells_empty():
    report = pl.DataFrame({"time": ["t2", "t2", "t1"], "line": ["b", "a", "b"], "parameter": ["loading"] * 3, "value": [0.5, float("nan"), 1.5]})
    table = ResultTable.from_long(report, rows=["time"], columns=["line", "parameter"], name="loading")
    assert table.rows["time"].to_list() == ["t2", "t1"]
    assert cells(table) == {("b", "loading"): [0.5, 1.5], ("a", "loading"): [None, None]}
    # given rows and columns: their order, also those without a value; line a is not among them
    table = ResultTable.from_long(report, rows=["time"], columns=["line"], all_rows=pl.DataFrame({"time": ["t1", "t2", "t3"]}),
                                  all_columns=pl.DataFrame({"line": ["c", "b"]}))
    assert table.rows["time"].to_list() == ["t1", "t2", "t3"]
    assert cells(table) == {"c": [None] * 3, "b": [1.5, 0.5, None]}
    with pytest.raises(ValueError, match="'loading' has two values for one cell: time 't2', parameter 'loading'"):
        ResultTable.from_long(report, rows=["time"], columns=["parameter"], name="loading")
    nothing = ResultTable.from_long(report[:0], rows=["time"], columns=["line"])
    assert (nothing.rows.height, nothing.columns.height, nothing.is_empty, nothing.is_set) == (0, 0, True, False)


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
        "sum_rows": lambda t: t.sum_rows(["period"]), "zeros": lambda t: t.on_rows(pl.DataFrame({"period": ["x"], "time": ["y"]}), missing=0)}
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
    back = read_result_table(path).without_first_level()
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
