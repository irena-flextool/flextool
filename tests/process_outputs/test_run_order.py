"""The rows of the result tables in the order of the run (``process_outputs._run_order``): the names of periods and steps are
free, so ``p10`` can come before ``p5`` and ``t9`` before ``t10``."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import polars as pl

from flextool.process_outputs._run_order import RunOrder
from flextool.result_table import ResultTable
from tests._support.result_frames import given

#: The run realizes p10 (t9, t10), then p5 (t10, t9: another timeset); p7 is an investment period only, solved between them.
ORDER = RunOrder(given(SimpleNamespace(
    d_realize_dispatch_or_invest=pd.Index(["p10", "p7", "p5"], name="period"),
    dt_realize_dispatch=pd.MultiIndex.from_tuples([("p10", "t9"), ("p10", "t10"), ("p5", "t10"), ("p5", "t9")], names=["period", "time"]))))


def _table(levels: list[str], rows: list[tuple]) -> ResultTable:
    """A table with the place of each row as its value."""
    labels = pl.DataFrame(rows, schema=dict.fromkeys(levels, pl.String), orient="row")
    return ResultTable(labels, pl.DataFrame({"x": ["a"]}), pl.DataFrame({"a": pl.arange(len(rows), eager=True, dtype=pl.Int64).cast(pl.Float64)}))


def _order(levels: list[str], rows: list[tuple]) -> list[int]:
    """The places of *rows* in the ordered table; labels and values move together."""
    out = ORDER.sorted(_table(levels, rows))
    places = [int(v) for v in out.values["c0"]]
    assert out.rows.rows() == [rows[p] for p in places]
    return places


def test_periods_and_steps_are_in_the_order_of_the_run():
    assert _order(["period"], [("p5",), ("p10",), ("p7",)]) == [1, 2, 0]
    # a period that the run does not have comes last, by name
    assert _order(["period"], [("x2",), ("p5",), ("x1",), ("p10",)]) == [3, 1, 2, 0]
    assert _order(["period", "time"], [("p5", "t9"), ("p5", "t10"), ("p10", "t10"), ("p10", "t9")]) == [3, 2, 1, 0]
    # one step is not realized: the steps keep the order they have
    assert _order(["period", "time"], [("p5", "t9"), ("p5", "t10"), ("p10", "t1")]) == [2, 0, 1]


def test_rows_move_only_among_equal_labels_before_the_period():
    rows = [("u2", "p5", "x"), ("u2", "p10", "x"), ("u1", "p5", "x"), ("u1", "p10", "y"), ("u1", "p10", "x"), ("u2", "p5", "z")]
    assert _order(["unit", "period", "limit"], rows) == [1, 0, 3, 4, 2, 5]


def test_a_table_in_order_or_without_periods_stays_itself():
    for table in (_table(["period"], [("p10",), ("p5",)]), _table(["unit"], [("u2",), ("u1",)]), _table(["period"], [])):
        assert ORDER.sorted(table) is table
    assert ORDER.periods(["x", "p5", "p7", "p5"]) == ["p7", "p5", "x"]
