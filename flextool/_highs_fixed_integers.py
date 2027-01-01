"""The second solve of a problem with integers, in the HiGHS model that has just solved it: every integer fixed at its value, for the prices.

Both routes call it, a HiGHS in the process of the run (``engine.solve._orchestration._fixed_integers``, which says why each step is there) and the one of ``--save-memory``
(``cli.cmd_solve_mps``).  That child is kept small, so this module imports nothing but numpy and highspy."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def solve_with_integers_fixed(h: Any, integers: np.ndarray, values: np.ndarray, also_fixed: np.ndarray, rows: np.ndarray) -> None:
    """Fix the columns *integers* of the solved model *h* at their *values*, rounded, and run it again.  Of the *rows* those are made free in which every column is one of
    *integers* or of *also_fixed*, the columns that other rows give a fixed value.  Raises where HiGHS refuses a change; how the solve ended is for the caller to read."""
    import highspy

    infinity = highspy.kHighsInf
    order = np.argsort(integers)
    ids, count = np.asarray(integers, dtype=np.int32)[order], len(integers)
    status, _count, _cost, lower, upper, _entries = h.getCols(count, ids)
    _done(status, "the integer columns")
    # The scaling leaves integer columns as they are, so a value is a number of units.
    values = np.clip(np.round(np.asarray(values, dtype=np.float64)[order]), lower, upper)
    _done(h.changeColsIntegrality(count, ids, np.full(count, highspy.HighsVarType.kContinuous)), "the integer columns")
    _done(h.changeColsBounds(count, ids, values, values), "the bounds of the integer columns")
    free = _rows_within(h, np.asarray(rows, dtype=np.int32), np.concatenate([ids, np.asarray(also_fixed, dtype=np.int32)]))
    if len(free):
        _done(h.changeRowsBounds(len(free), free, np.full(len(free), -infinity), np.full(len(free), infinity)), "the rows that say nothing")
    # For the search: an LP would end at them without an optimum.
    _done(h.setOptionValue("objective_bound", infinity), "objective_bound")
    _done(h.setOptionValue("objective_target", -infinity), "objective_target")
    limit = float(h.getOptionValue("time_limit")[1])
    if math.isfinite(limit):
        _done(h.setOptionValue("time_limit", h.getRunTime() + limit), "time_limit")
    _done(h.clearSolver(), "the state of the solver")
    h.run()


def _rows_within(h: Any, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Those of *rows* that have no column outside *columns*."""
    if not len(rows):
        return rows
    status, starts, entries, _values = h.getRowsEntries(len(rows), rows)
    _done(status, "the rows that say nothing")
    row_of = np.repeat(np.arange(len(rows)), np.diff(np.append(starts, len(entries))))
    return np.delete(rows, row_of[~np.isin(entries, columns)])


def _done(status: Any, what: str) -> None:
    if status.name == "kError":
        raise RuntimeError(f"HiGHS refused to change {what}")


__all__ = ["solve_with_integers_fixed"]
