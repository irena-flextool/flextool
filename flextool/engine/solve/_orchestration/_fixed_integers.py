"""The prices of a problem with integers: once HiGHS has solved it, every integer is fixed at its value and the problem that is left, an LP, is solved in the same HiGHS model.

Its solution is the result.  A price in it is the cost of one more MWh with the units online and the whole lines as they are; their start-up cost is not in it.  It costs no more than the
integer solution, which is a solution of this LP too, within the tolerances of the solver.  Its flows can be others.

* **The same model**: no LP is built again and there is never a second one in memory.  It must run before the solution is unscaled, which writes unscaled values into the model, and the
  model is of no use for another problem after it.
* **A clean start**: the basis that the search leaves behind keeps presolve out, and is far from the optimum of this LP.
* **The rows of a line in service** (:data:`FREED`) have only fixed columns where the capacity of the line is decided in whole units, so they say nothing here.  They are made free: one
  place, the dual of ``wholeInvest_p``, then has the value of more capacity of the line.  Those of a line of any size stay: they still limit it.
* **The time limit** of the user holds once more.  HiGHS counts the time of all runs of a model together."""
from __future__ import annotations

import copy
import math
import time
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import numpy as np
import polars as pl

from flextool.engine.model._whole_units import FAMILIES
from flextool.engine.solve._solver_dispatch import problem_is_mip
from flextool.engine.solve._solver_outcome import snapshot_highs_outcome

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.solve._acceptance import Acceptance

#: The rows of a line ``p`` that hold only columns that are fixed here when its capacity is decided in whole units.
FREED = ("line_in_service_min", "line_in_service_max")


class FixedSolve(NamedTuple):
    """The LP with the integers fixed: its solution, None without one that can be used; the verdict on it or what went wrong; how long it took, in seconds."""

    solution: "Solution | None"
    acceptance: "Acceptance | None"
    problem: str
    #: The same in a few words: the status of the solver.
    status: str
    seconds: float


def can_solve_again(sol: "Solution") -> bool:
    """A problem with integers whose HiGHS model is in this process."""
    return problem_is_mip(sol._vars) and hasattr(getattr(sol, "highs", None), "changeColsBounds")


def solve_with_fixed_integers(sol: "Solution", judge: "Callable[[Solution], Acceptance]") -> FixedSolve:
    """Solve the LP that is left of the accepted integer solution *sol*, not yet unscaled; *judge* is the rule for an LP.  *sol* stays what it was, but for the model behind it
    (``Solution.highs``): what is read from that later is noted here first.  Whatever goes wrong is told, never raised."""
    begun = time.perf_counter()
    sol.solve_diagnostics()         # kept in the solution
    sol.pre_unscale_highs_outcome = snapshot_highs_outcome(sol.highs)
    try:
        fixed = _solve(sol)
        acceptance = judge(fixed)
        problem, status = "" if acceptance.accepted else acceptance.message, acceptance.model_status or "no status"
        if not problem and not sol.highs.getSolution().dual_valid:
            problem = status = "no valid duals"
    except Exception as failed:  # noqa: BLE001 — the integer solution stands, whatever happens here
        fixed, acceptance, problem, status = None, None, f"{type(failed).__name__}: {failed}", "an error of the solver"
    return FixedSolve(None if problem else fixed, acceptance, problem, status, time.perf_counter() - begun)


def _solve(sol: "Solution") -> "Solution":
    import highspy

    h, infinity = sol.highs, highspy.kHighsInf
    integers = {name: v for name, v in sol._vars.items() if v.integer and v.frame.height > 0}
    ids = np.concatenate([v.frame["col_id"].to_numpy() for v in integers.values()]).astype(np.int32)
    # The scaling leaves integer columns as they are, so a value is a number of units.
    lower, upper = (np.concatenate([np.broadcast_to(np.asarray(bound(v), dtype=np.float64), v.frame.height) for v in integers.values()])
                    for bound in (lambda v: v.col_lower(), lambda v: v.col_upper()))
    values = np.clip(np.round(sol.col_value[ids]), lower, upper)
    order = np.argsort(ids)
    ids, values = ids[order], values[order].astype(np.float64)
    _done(h.changeColsIntegrality(len(ids), ids, np.full(len(ids), highspy.HighsVarType.kContinuous)), "the integer columns")
    _done(h.changeColsBounds(len(ids), ids, values, values), "the bounds of the integer columns")
    rows = _freed_rows(sol)
    if len(rows):
        _done(h.changeRowsBounds(len(rows), rows, np.full(len(rows), -infinity), np.full(len(rows), infinity)), "the rows of the lines in service")
    # For the search: an LP would end at them without an optimum.
    _done(h.setOptionValue("objective_bound", infinity), "objective_bound")
    _done(h.setOptionValue("objective_target", -infinity), "objective_target")
    limit = float(h.getOptionValue("time_limit")[1])
    if math.isfinite(limit):
        _done(h.setOptionValue("time_limit", h.getRunTime() + limit), "time_limit")
    _done(h.clearSolver(), "the state of the solver")
    h.run()
    got = h.getSolution()
    fixed = copy.copy(sol)
    fixed.optimal = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    fixed.obj = h.getObjectiveValue() + sol.obj_offset
    fixed.col_value, fixed.row_dual, fixed.col_dual = (np.array(x, dtype=np.float64) for x in (got.col_value, got.row_dual, got.col_dual))
    fixed._col_dual_stand_in = None
    fixed._solve_diagnostics_cache = None
    fixed.pre_unscale_highs_outcome = None
    fixed._vars = {name: _continuous(v) if name in integers else v for name, v in sol._vars.items()}
    #: The variables that were integer (``_solver_dispatch.integer_variables``).
    fixed.fixed_integers = frozenset(integers)
    return fixed


def _continuous(v: Any) -> Any:
    v = copy.copy(v)
    v.integer = False
    return v


def _freed_rows(sol: "Solution") -> np.ndarray:
    lines = {str(p) for whole, _row in FAMILIES.values() if whole in sol._vars for p in sol._vars[whole].frame["p"].cast(pl.String).unique()}
    parts = [first + np.flatnonzero(over["p"].cast(pl.String).is_in(list(lines)).to_numpy())
             for name, (first, over) in (sol._cstr_rows or {}).items() if name in FREED and lines]
    return np.concatenate(parts).astype(np.int32) if parts else np.empty(0, dtype=np.int32)


def _done(status: Any, what: str) -> None:
    if status.name == "kError":
        raise RuntimeError(f"HiGHS refused to change {what}")


__all__ = ["FREED", "FixedSolve", "can_solve_again", "solve_with_fixed_integers"]
