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

A slack read from the solution (loss of load, a reserve shortfall, ...) is the amount by which a constraint is
relaxed, so it is judged by the size of that constraint: zero where ``|slack| ≤ DIFFERENCE_RTOL · scale``, and below
the absolute :data:`FLOW_RESIDUAL_TOLERANCE` where it has no scale (:func:`snap_slack`).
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


def snap_difference(a, b, fill_value: float | None = None, scale=None):
    """``a − b`` with every cell where ``|a − b| ≤ DIFFERENCE_RTOL · max(|a|, |b|, |scale|)`` set to exactly ``0.0``.

    *scale* is the size the solver works at besides the operands, e.g. the capacity of the entity whose potential
    and flow are differenced (the solver's tolerance follows the size of the variable, so a flow of 0.05 MW of a
    1000 MW unit carries the noise of 1000 MW); without it the operands alone set the size.  Pandas operands align
    as ``a.sub(b, fill_value=fill_value)`` does (a cell missing on one side counts as *fill_value*; without it a
    cell empty in either operand stays empty), and a pandas *scale* aligns to the difference (a missing cell adds
    nothing).  Scalars and arrays give an array.
    """
    if isinstance(a, (pd.DataFrame, pd.Series)):
        diff = a.sub(b, fill_value=fill_value) if fill_value is not None else a - b
        size_a, size_b = abs(a), abs(b)
        if isinstance(b, (pd.DataFrame, pd.Series)):
            size_a, size_b = size_a.align(size_b, fill_value=fill_value)
        size = np.maximum(size_a, size_b)
        if scale is not None:
            extra = abs(scale)
            if isinstance(extra, (pd.DataFrame, pd.Series)):
                extra = extra.reindex_like(size).fillna(0.0)
            size = np.maximum(size, extra)
        return diff.mask(diff.abs() <= DIFFERENCE_RTOL * size, 0.0)
    diff = np.asarray(a - b, dtype=float)
    size = np.maximum(np.abs(a), np.abs(b))
    if scale is not None:
        size = np.maximum(size, np.nan_to_num(np.abs(np.asarray(scale, dtype=float))))
    return np.where(np.abs(diff) <= DIFFERENCE_RTOL * size, 0.0, diff)


def snap_slack(slack: pd.DataFrame, scale: pd.DataFrame | None) -> pd.DataFrame:
    """*slack* (read from the solution) with every cell ``|slack| ≤ DIFFERENCE_RTOL · |scale|`` or
    ``|slack| < FLOW_RESIDUAL_TOLERANCE`` set to exactly ``0.0``; empty cells stay empty.

    *scale* is the size of the constraint the slack relaxes (a node's demand and flows, a reserve requirement, ...),
    aligned to *slack* as in :func:`snap_difference` (a missing or empty cell has no scale and keeps the absolute
    rule alone).
    """
    if slack.empty:
        return slack
    return clip_flow_residuals(snap_difference(slack, 0.0, scale=scale))


def capacity_by_step(capacity: pd.DataFrame, index: pd.MultiIndex, processes) -> pd.DataFrame:
    """The capacity of *processes* (``r.entity_all_capacity``: period × process) on the ``(period, time)`` rows of
    *index*, as the *scale* of :func:`snap_difference`; a process without a capacity is 0 (no extra scale)."""
    cap = capacity.reindex(columns=pd.Index(processes)).reindex(index.get_level_values("period"))
    return pd.DataFrame(cap.to_numpy(dtype=float), index=index, columns=pd.Index(processes)).fillna(0.0)


def snap_difference_expr(a: pl.Expr, b: pl.Expr, scale: pl.Expr | None = None) -> pl.Expr:
    """The polars form of :func:`snap_difference`: ``a − b``, exactly 0 within
    ``DIFFERENCE_RTOL · max(|a|, |b|, |scale|)`` (a null operand gives null)."""
    diff = a - b
    sizes = [a.abs(), b.abs()] + ([scale.abs().fill_null(0.0)] if scale is not None else [])
    return pl.when(diff.abs() <= DIFFERENCE_RTOL * pl.max_horizontal(*sizes)).then(0.0).otherwise(diff)


def snap_slack_expr(slack: pl.Expr, scale: pl.Expr | None) -> pl.Expr:
    """The polars form of :func:`snap_slack` (a null scale keeps the absolute rule alone)."""
    snapped = snap_difference_expr(slack, pl.lit(0.0), scale)
    return pl.when(snapped.abs() < FLOW_RESIDUAL_TOLERANCE).then(0.0).otherwise(snapped)
