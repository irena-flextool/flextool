"""The second solve of a problem with integers, in the HiGHS model that has just solved it: every integer fixed at its value, for the prices.

Both routes call it, a HiGHS in the process of the run (``engine.solve._orchestration._fixed_integers``, which says why each step is there) and the one of ``--save-memory``
(``cli.cmd_solve_mps``).  That child is kept small, so this module imports nothing but numpy and highspy."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def why_not_whole(h: Any, values: np.ndarray) -> str:
    """Why the *values* of the integer columns in the solution of *h* are no solution with integers, which a second solve could take; empty where they are one.  The user can ask HiGHS for the relaxation."""
    if h.getOptionValue("solve_relaxation")[1]:
        return "the HiGHS option solve_relaxation leaves the integers out"
    # HiGHS takes a value within this of a whole number for that number; the rest is for the rounding of the difference.
    tolerance = float(h.getOptionValue("mip_feasibility_tolerance")[1]) + 1e-9
    return "HiGHS gave values that are not whole numbers" if np.any(np.abs(values - np.round(values)) > tolerance) else ""


def solve_with_integers_fixed(h: Any, integers: np.ndarray, values: np.ndarray, also_fixed: np.ndarray, rows: np.ndarray) -> None:
    """Fix the columns *integers* of the solved model *h* at their *values*, rounded, and run it again.  Of the *rows* those are made free in which every column is one of
    *integers* or of *also_fixed*, the columns that other rows give a fixed value.  The search takes a solution that is up to 1e-6 outside a row, an LP only 1e-7,
    so the integers can be just outside a limit (2.9999994 units are there and 3 are online).  Where they leave no solution it runs once more, with the values as they are in *values* and the tolerance of the
    search.  Raises where HiGHS refuses a change; how the solve ended is for the caller to read."""
    import highspy

    infinity = highspy.kHighsInf
    order = np.argsort(integers)
    ids, count = np.asarray(integers, dtype=np.int32)[order], len(integers)
    status, _count, _cost, lower, upper, _entries = h.getCols(count, ids)
    _done(status, "the integer columns")
    # The scaling leaves integer columns as they are, so a value is a number of units.
    found = np.clip(np.asarray(values, dtype=np.float64)[order], lower, upper)
    values = np.clip(np.round(found), lower, upper)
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
    if h.getModelStatus() in (highspy.HighsModelStatus.kInfeasible, highspy.HighsModelStatus.kUnboundedOrInfeasible):
        _done(h.setOptionValue("primal_feasibility_tolerance", max(float(h.getOptionValue(name)[1]) for name in ("primal_feasibility_tolerance", "mip_feasibility_tolerance"))), "primal_feasibility_tolerance")
        _done(h.changeColsBounds(count, ids, found, found), "the bounds of the integer columns")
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


__all__ = ["solve_with_integers_fixed", "why_not_whole"]
