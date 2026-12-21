"""The parameter pivots of the output processing keep the solve's time order (``rows_in_dt_order``).

A pandas pivot sorts its rows as text; the frames built from the solve's ``(d, t)`` (an empty parameter's rows, the
results) follow the time order, and two frames in different orders cannot meet in ``level=`` arithmetic.  The
fixture's labels sort differently as text and in time: periods ``p2, p10``, steps ``t9, t10``.
"""
from __future__ import annotations

import polars as pl

from flextool.process_outputs._inmemory_helpers import wide_multi_col, wide_per_entity

# The solve's time order: p2 before p10, t9 before t10 (as text: p10 < p2, t10 < t9).
DT = pl.DataFrame({"d": ["p2", "p2", "p10"], "t": ["t9", "t10", "t9"]})


def _long(rows: list[tuple[str, str, str, float]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["d", "t", "p", "value"], orient="row").with_columns(pl.lit("s").alias("solve"))


def test_period_and_time_rows_follow_dt():
    # Stored in text order, as a reader could give them; the pivot alone gives (p10,t9), (p2,t10), (p2,t9).
    frame = _long([("p10", "t9", "u", 3.0), ("p2", "t10", "u", 2.0), ("p2", "t9", "u", 1.0)])
    out = wide_per_entity(frame, row_dims=("solve", "d", "t"), col_dim="p", dt=DT)
    assert list(out.index) == [("s", "p2", "t9"), ("s", "p2", "t10"), ("s", "p10", "t9")]
    assert out["u"].tolist() == [1.0, 2.0, 3.0]  # each value stays with its row


def test_period_rows_follow_dt():
    frame = pl.DataFrame({"solve": ["s", "s"], "d": ["p10", "p2"], "p": ["u", "u"], "value": [20.0, 10.0]})
    out = wide_per_entity(frame, row_dims=("solve", "d"), col_dim="p", dt=DT)
    assert list(out.index) == [("s", "p2"), ("s", "p10")]
    assert out["u"].tolist() == [10.0, 20.0]


def test_a_sparse_parameter_gets_no_rows_and_a_row_outside_dt_comes_last():
    # (p2, t10) is not given: no row for it.  (p10, t10) is not a step of the solve: after the others.
    frame = _long([("p10", "t10", "u", 4.0), ("p10", "t9", "u", 3.0), ("p2", "t9", "u", 1.0)])
    out = wide_per_entity(frame, row_dims=("solve", "d", "t"), col_dim="p", dt=DT)
    assert list(out.index) == [("s", "p2", "t9"), ("s", "p10", "t9"), ("s", "p10", "t10")]


def test_multi_column_rows_follow_dt():
    frame = _long([("p10", "t9", "u", 3.0), ("p2", "t10", "u", 2.0), ("p2", "t9", "u", 1.0)]).with_columns(
        pl.lit("n").alias("n"))
    out = wide_multi_col(frame, row_dims=("solve", "d", "t"), col_dims=("p", "n"), dt=DT)
    assert list(out.index) == [("s", "p2", "t9"), ("s", "p2", "t10"), ("s", "p10", "t9")]
    assert out[("u", "n")].tolist() == [1.0, 2.0, 3.0]
