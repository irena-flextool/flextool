"""Where a connection has capacity, or can get it: the one place that goes through every route of capacity in service.

The DC power-flow network (:mod:`._dc_network`), the N-1 factors (:mod:`._n_1_security`) and the choice of the N-1 rows
(``model/_n_1_security``) all read it, so that they agree about a line.  The capacity in service of a process in a period is
(``model/_capacity``)::

    existing (what earlier solves built and retired included; an automatic replacement continues it)
      + invested in this solve
      + extended beyond its end of life in this solve
      − retired in this solve, of the existing capacity or of what the model built
"""
from __future__ import annotations

import polars as pl

from flextool.engine.input._axis_enums import frame_of
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.params._cohorts import in_service

#: Capacity below this [MW] is the rounding of a capacity of 0 (an earlier solve that retired all of it).
NO_CAPACITY = 1e-6


def _cells(frame: "pl.DataFrame | None", entity: str, flag: str) -> pl.DataFrame:
    """``(p, d, flag)``: the (entity, period) of *frame*, True in the column *flag*."""
    if frame is None:
        return pl.DataFrame(schema={"p": pl.Utf8, "d": pl.Utf8, flag: pl.Boolean})
    return (frame.select(pl.col(entity).cast(pl.Utf8).alias("p"), pl.col("d").cast(pl.Utf8)).unique()
            .with_columns(pl.lit(True).alias(flag)))


def line_capacity(flex_data: FlexData, procs: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, mw, built, extended, shrinks)`` (Utf8 keys): each process of *procs* ``(p)`` in each period of the solve.

    ``mw`` is the existing capacity (0 below :data:`NO_CAPACITY`), ``built`` / ``extended`` whether an investment / a life
    extension of this solve can add to it in the period, ``shrinks`` whether a retirement of this solve can take from it."""
    d = flex_data
    grid = (procs.select(pl.col("p").cast(pl.Utf8)).unique()
            .join(d.dt.select(pl.col("d").cast(pl.Utf8)).unique(), how="cross"))
    size = frame_of(d.p_unitsize).select(pl.col("p").cast(pl.Utf8), pl.col("value").alias("__size"))
    count = frame_of(d.p_process_existing_count)
    if count is None:
        grid = grid.with_columns(mw=pl.lit(0.0))
    else:
        count = count.select(pl.col("p").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), pl.col("value").alias("__n"))
        grid = (grid.join(count, on=["p", "d"], how="left").join(size, on="p", how="left")
                .select("p", "d", mw=(pl.col("__n") * pl.col("__size")).fill_null(0.0)))
    frames = in_service(d)
    retired = pl.concat([_cells(frames.retired_p, "p", "shrinks"), _cells(d.cdd_divest_built, "e", "shrinks")]).unique()
    for part in (_cells(frames.alive, "e", "built"), _cells(d.cdd_extend, "e", "extended"), retired):
        grid = grid.join(part, on=["p", "d"], how="left")
    return grid.with_columns(
        pl.when(pl.col("mw").abs() < NO_CAPACITY).then(0.0).otherwise(pl.col("mw")).alias("mw"),
        *(pl.col(flag).fill_null(False) for flag in ("built", "extended", "shrinks"))).sort("p", "d")


def in_network() -> pl.Expr:
    """Over :func:`line_capacity`: the line has capacity in the period, or this solve can give it some."""
    return (pl.col("mw") > 0.0) | pl.col("built") | pl.col("extended")


def from_zero() -> pl.Expr:
    """Over :func:`line_capacity`: only an investment of this solve can give the line capacity in the period (a new line)."""
    return (pl.col("mw") <= 0.0) & pl.col("built") & ~pl.col("extended")


__all__ = ["NO_CAPACITY", "from_zero", "in_network", "line_capacity"]
