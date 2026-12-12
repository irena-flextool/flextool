"""Solver-precision noise in the results: values the LP cannot tell from zero are written as exactly zero.

Two rules, one per kind of value:

* A value read straight from the solution (a flow) below :data:`FLOW_RESIDUAL_TOLERANCE` in absolute terms is
  zero (:func:`clip_flow_residuals`).  HiGHS's primal feasibility tolerance is 1e-8, so a flow below 1e-9 is below
  solver precision.
* A result computed as the difference ``a − b`` of two model quantities (curtailment = potential − output, the
  losses of a storage = drawn − delivered, ...) is zero where ``|a − b| ≤ DIFFERENCE_RTOL · max(|a|, |b|)``
  (:func:`snap_difference`): the solver meets a bound only to its tolerance relative to the size of the
  quantities, so a difference of 1e-6 MW between a 14 571 MW potential and the output at that potential is noise,
  while 1e-3 − 0.5e-3 is a real difference of small quantities.  A result derived from the difference (a share of
  it, its period sum) is computed from the snapped value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

#: Flows read from the solution below this (absolute) are zero.
FLOW_RESIDUAL_TOLERANCE: float = 1e-9
#: A difference of two model quantities within this share of the larger one is zero.
DIFFERENCE_RTOL: float = 1e-6


def clip_flow_residuals(df: pd.DataFrame) -> pd.DataFrame:
    """*df* with every cell ``|x| < FLOW_RESIDUAL_TOLERANCE`` replaced by ``0.0`` (empty frames unchanged).

    Apply to the wide output frames of flows read from the solution, not to ``r.flow_dt`` itself: curtailment
    derives from it by :func:`snap_difference`, which judges a difference by the size of its operands.
    """
    if df.empty:
        return df
    return df.mask(df.abs() < FLOW_RESIDUAL_TOLERANCE, 0.0)


def snap_difference(a, b, fill_value: float | None = None):
    """``a − b`` with every cell where ``|a − b| ≤ DIFFERENCE_RTOL · max(|a|, |b|)`` set to exactly ``0.0``.

    Pandas operands align as ``a.sub(b, fill_value=fill_value)`` does (a cell missing on one side counts as
    *fill_value*; without it a cell empty in either operand stays empty).  Scalars and arrays give an array.
    """
    if isinstance(a, (pd.DataFrame, pd.Series)):
        diff = a.sub(b, fill_value=fill_value) if fill_value is not None else a - b
        size_a, size_b = abs(a), abs(b)
        if isinstance(b, (pd.DataFrame, pd.Series)):
            size_a, size_b = size_a.align(size_b, fill_value=fill_value)
        return diff.mask(diff.abs() <= DIFFERENCE_RTOL * np.maximum(size_a, size_b), 0.0)
    diff = np.asarray(a - b, dtype=float)
    scale = np.maximum(np.abs(a), np.abs(b))
    return np.where(np.abs(diff) <= DIFFERENCE_RTOL * scale, 0.0, diff)


def snap_difference_expr(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """The polars form of :func:`snap_difference`: ``a − b``, exactly 0 within ``DIFFERENCE_RTOL · max(|a|, |b|)``
    (a null operand gives null)."""
    diff = a - b
    return pl.when(diff.abs() <= DIFFERENCE_RTOL * pl.max_horizontal(a.abs(), b.abs())).then(0.0).otherwise(diff)
