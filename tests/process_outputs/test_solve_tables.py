"""The parameters of a solve as tables (``flextool/process_outputs/_solve_tables.py``): which rows and columns they get, over
the whole solve and over the steps it realizes.  Expected cells written by hand.

The fixture's labels sort differently as text and in time (periods ``p2, p10``, steps ``t9, t10``): the rows follow the
solve's time order, as the results do; two frames in different orders cannot meet in ``level=`` arithmetic.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
from polar_high import Param

from flextool.process_outputs._solve_parameters import _variable_cost
from flextool.process_outputs._solve_tables import PERIOD, STEP, Cells, SolveTable, cells_of, result_table
from flextool.process_outputs.roll_store import RollStore
from tests._support.result_frames import Rolls, with_types

# The solve's time order: p2 before p10, t9 before t10 (as text: p10 < p2, t10 < t9).
DT = pl.DataFrame({"d": ["p2", "p2", "p10"], "t": ["t9", "t10", "t9"]})
UNIT = (("p", "process"),)


def _long(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["d", "t", "p", "value"], orient="row")


def to_pandas(table: SolveTable, cells: Cells, solve: str) -> "pd.DataFrame | pd.Series":
    return with_types(result_table(table, cells, solve), cells.kinds)


def _wide(table: SolveTable, kept: "pl.DataFrame | None" = None) -> "pd.DataFrame | pd.Series":
    cells = cells_of([table], DT, None if kept is None else {table.name: kept})
    return to_pandas(table, cells[table.name], "s")


def test_the_rows_follow_the_steps_of_the_solve():
    # Stored in text order, as a reader could give them.  (p10, t10) is not a step of the solve: after the others.
    frame = _long([("p10", "t10", "u", 4.0), ("p10", "t9", "u", 3.0), ("p2", "t10", "u", 2.0), ("p2", "t9", "u", 1.0)])
    out = _wide(SolveTable("x", frame, STEP, UNIT))
    assert list(out.index) == [("s", "p2", "t9"), ("s", "p2", "t10"), ("s", "p10", "t9"), ("s", "p10", "t10")]
    assert out["u"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert list(out.index.names) == ["solve", "period", "time"] and out.columns.name == "process"


def test_the_periods_follow_the_solve():
    out = _wide(SolveTable("x", pl.DataFrame({"d": ["p10", "p2"], "p": ["u", "u"], "value": [20.0, 10.0]}), PERIOD, UNIT))
    assert out["u"].to_dict() == {("s", "p2"): 10.0, ("s", "p10"): 20.0} and list(out.index) == [("s", "p2"), ("s", "p10")]


def test_tables_placed_together_keep_their_own_rows_and_columns():
    """a has no cell at (p2, t10): no row for it.  b has one there and an empty cell elsewhere.  One column level is sorted
    by name; several levels keep the order of the frame."""
    a = SolveTable("a", _long([("p2", "t9", "v", 1.0), ("p2", "t9", "u", 2.0), ("p10", "t9", "u", 3.0)]), STEP, UNIT)
    b = SolveTable("b", _long([("p2", "t10", "v", 4.0), ("p2", "t9", "u", 5.0)]).with_columns(n=pl.lit(7)), STEP,
                   (*UNIT, ("n", "tier")))
    cells = cells_of([a, b], DT)
    wide_a, wide_b = to_pandas(a, cells["a"], "s"), to_pandas(b, cells["b"], "s")
    assert list(wide_a.columns) == ["u", "v"] and list(wide_a.index) == [("s", "p2", "t9"), ("s", "p10", "t9")]
    assert wide_a["u"].tolist() == [2.0, 3.0] and wide_a["v"].iloc[0] == 1.0 and math.isnan(wide_a["v"].iloc[1])
    assert list(wide_b.columns) == [("v", 7), ("u", 7)] and list(wide_b.index) == [("s", "p2", "t9"), ("s", "p2", "t10")]
    assert wide_b[("u", 7)].iloc[0] == 5.0 and wide_b[("v", 7)].iloc[1] == 4.0


def test_the_first_columns_are_there_also_without_a_cell():
    """z (no cell) and v come first, then u; z is 0, the cell that v lacks is empty."""
    table = SolveTable("x", _long([("p2", "t9", "u", 1.0), ("p2", "t10", "v", 2.0)]), STEP, UNIT, first_columns=[("z",), ("v",)])
    out = _wide(table)
    assert list(out.columns) == ["z", "v", "u"] and out["z"].tolist() == [0.0, 0.0]
    assert math.isnan(out["v"].iloc[0]) and out["v"].iloc[1] == 2.0


def test_a_table_without_a_cell():
    """With *empty_rows* it has the solve's rows, else none; its first columns are 0."""
    out = _wide(SolveTable("x", None, STEP, UNIT, empty_rows=DT))
    assert out.shape == (3, 0) and list(out.index) == [("s", "p2", "t9"), ("s", "p2", "t10"), ("s", "p10", "t9")]
    out = _wide(SolveTable("x", None, PERIOD, UNIT, first_columns=[("z",)], empty_rows=DT.select("d").unique(maintain_order=True)))
    assert out["z"].tolist() == [0.0, 0.0]
    assert _wide(SolveTable("x", None, STEP, UNIT)).shape == (0, 0)
    assert len(_wide(SolveTable("x", None, STEP))) == 0


def test_the_realized_part_has_the_columns_of_the_whole_solve(tmp_path):
    """The solve realizes (p2, t10) and (p2, t9) only; v has a cell in the look-ahead only: an empty column.  The block of
    the solve gives back the same table."""
    kept = pl.DataFrame({"d": ["p2", "p2"], "t": ["t10", "t9"]})
    tables = [SolveTable("x", _long([("p10", "t9", "v", 9.0), ("p2", "t10", "u", 2.0), ("p2", "t9", "u", 1.0)]), STEP, UNIT),
              SolveTable("hours", pl.DataFrame({"d": DT["d"], "t": DT["t"], "value": [1.0, 2.0, 3.0]}), STEP),
              SolveTable("none", None, STEP, UNIT, empty_rows=DT)]
    cells = cells_of(tables, DT, dict.fromkeys(("x", "hours", "none"), kept))
    store = RollStore(tmp_path)
    block = store.begin("s")
    for table in tables:
        block.parameter(table, cells[table.name])
    store.finish(block)
    rolls = Rolls(tmp_path)
    steps = [("s", "p2", "t9"), ("s", "p2", "t10")]
    for out in (to_pandas(tables[0], cells["x"], "s"), rolls.table("x")):
        assert list(out.index) == steps and list(out.columns) == ["u", "v"]
        assert out["u"].tolist() == [1.0, 2.0] and out["v"].isna().all()
    assert rolls.table("hours").to_dict() == {steps[0]: 1.0, steps[1]: 2.0}
    none = rolls.table("none")
    assert none.shape == (2, 0) and list(none.index) == steps


def test_two_values_for_one_cell_are_an_error():
    with pytest.raises(ValueError, match="two values for one cell"):
        _wide(SolveTable("x", _long([("p2", "t9", "u", 1.0), ("p2", "t9", "u", 2.0)]), STEP, UNIT))


def test_the_variable_cost_of_an_arc():
    """Unit u (direct, a → b) has the halves (u, a, u) and (u, u, b); connection c already has its process as an end.
    Costs: 2 on u's input a; on u's output b 3 in p2; on the process u 10 at step t9 (every period), on the arcs into or
    from a node of the process: (u, u, b).  c pays 5 on its arc into y only (``connection_cost_sink``), not into x.
    Unit w has no cost: no arc."""
    fd = SimpleNamespace(
        process_source_sink=pl.DataFrame({"p": ["u", "c", "c", "w"], "source": ["a", "c", "c", "a"], "sink": ["b", "x", "y", "b"]}),
        process_source_canonical=pl.DataFrame({"p": ["u", "w"], "source": ["a", "a"]}),
        process_sink_canonical=pl.DataFrame({"p": ["u", "w", "c", "c"], "sink": ["b", "b", "x", "y"]}),
        connection_cost_sink=pl.DataFrame({"p": ["c"], "n": ["y"]}),
        p_pdt_varCost_source=Param(("p", "source"), pl.DataFrame({"p": ["u"], "source": ["a"], "value": [2.0]})),
        p_pdt_varCost_sink=Param(("p", "sink", "d"), pl.DataFrame({"p": ["u"], "sink": ["b"], "d": ["p2"], "value": [3.0]})),
        p_pdt_varCost_process=Param(("p", "t"), pl.DataFrame({"p": ["u", "c", "c"], "t": ["t9", "t9", "t10"],
                                                              "value": [10.0, 5.0, 5.0]})))
    out = _wide(SolveTable("x", _variable_cost(fd, DT), STEP, (("p", "process"), ("source", "source"), ("sink", "sink"))))
    assert list(out.columns) == [("u", "a", "u"), ("u", "u", "b"), ("c", "c", "y")]
    #                (p2, t9)  (p2, t10)  (p10, t9)
    np.testing.assert_array_equal(out.to_numpy().T, [[2.0, 2.0, 2.0], [13.0, 3.0, 10.0], [5.0, 5.0, 5.0]])


@pytest.mark.parametrize("files", [False, True], ids=["one_file", "csv_dump"])
def test_a_series_without_a_value_in_any_solve_is_empty(tmp_path, files):
    """Two solves that realize a period but have no value of the parameter: a series without a row, not an error."""
    store = RollStore(tmp_path, files=files)
    table = SolveTable("x", None, PERIOD)
    for solve in ("r1", "r2"):
        block = store.begin(solve)
        block.parameter(table, cells_of([table], DT, {"x": DT.select("d")})["x"])
        store.finish(block)
    out = Rolls(tmp_path, written_by=store).table("x")
    assert isinstance(out, pd.Series) and out.empty and out.name == "value" and list(out.index.names) == ["solve", "period"]


def test_a_table_of_few_rows_takes_no_room_for_the_rows_of_another():
    """400 units with a value in the first of 2,000 steps, placed beside a unit with a value in every step: 400 + 2,000 cells
    (one matrix for both had 401 * 2,000, 6.4 MB)."""
    import tracemalloc

    dt = pl.DataFrame({"d": ["p"] * 2000, "t": [f"t{i}" for i in range(2000)]})
    few = dt.head(1).join(pl.DataFrame({"p": [f"u{i:03d}" for i in range(400)]}), how="cross").with_columns(value=pl.lit(1.0))
    tables = [SolveTable("few", few, STEP, UNIT),
              SolveTable("all", dt.with_columns(p=pl.lit("u"), value=pl.int_range(2000).cast(pl.Float64)), STEP, UNIT)]
    tracemalloc.start()
    cells = cells_of(tables, dt)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert cells["few"].values.shape == (400, 1) and cells["few"].rows == [["p"], ["t0"]] and (cells["few"].values == 1.0).all()
    assert cells["all"].values.tolist() == [[float(i) for i in range(2000)]]
    assert peak < 3_000_000
