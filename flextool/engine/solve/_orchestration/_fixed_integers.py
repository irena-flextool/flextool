"""The prices of a problem with integers: once HiGHS has solved it, every integer is fixed at its value and the problem that is left, an LP, is solved in the same HiGHS model.

Its solution is the result.  A price in it is the cost of one more MWh with the units online and the whole lines as they are; their start-up cost is not in it.  It costs no more than the
integer solution, which is a solution of this LP too, within the tolerances of the solver.  Its flows can be others.

* **The same model**: no LP is built again and there is never a second one in memory.  It must run before the solution is unscaled, which writes unscaled values into the model, and the
  model is of no use for another problem after it.
* **A clean start**: the basis that the search leaves behind keeps presolve out, and is far from the optimum of this LP.
* **The rows of capacity decisions that have only fixed columns** (:data:`FREED`), because their lines are decided in whole units, say nothing here.  They are made free, so that the solver cannot
  put a part of the value of more capacity on them: one place, the dual of ``wholeInvest_p``, has it.  ``invest_marginal`` counts the dual of some of them in another period (a limit on the capacity
  in service), of others not at all (a line in service, the retirement of what was built).  Rows with other columns stay: they still limit those.
* **The time limit** of the user holds once more.  HiGHS counts the time of all runs of a model together."""
from __future__ import annotations

import copy
import math
import time
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import numpy as np

from flextool.engine.model._period_rows import INVEST, PERIOD_ROW_KINDS
from flextool.engine.model._whole_units import FAMILIES
from flextool.engine.solve._solver_dispatch import problem_is_mip
from flextool.engine.solve._solver_outcome import snapshot_highs_outcome

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.solve._acceptance import Acceptance

#: The sums of decisions of a family of :data:`FAMILIES`, each with the row that defines it.
SUMS = {"v_divest_built_p": ("v_divested_built_p", "divestedBuilt_p"), "v_extend_p": ("v_extended_p", "extendedCapacity_p")}
#: The rows of capacity decisions, but for those that give a decision or a sum its fixed value.
FREED = frozenset(name for name, kind in PERIOD_ROW_KINDS.items() if kind == INVEST) - {row for _family, row in (*FAMILIES.values(), *SUMS.values())}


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
    rows = _freed_rows(sol, ids)
    if len(rows):
        _done(h.changeRowsBounds(len(rows), rows, np.full(len(rows), -infinity), np.full(len(rows), infinity)), "the rows that say nothing")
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


def _freed_rows(sol: "Solution", integers: np.ndarray) -> np.ndarray:
    """The rows of :data:`FREED` in which every column is one of *integers*, a decision that a row makes equal to one of them, or a sum of such decisions."""
    whole = []
    for decision, (family, _row) in FAMILIES.items():
        if family in sol._vars:
            units = sol._vars[family].frame
            whole.append((sol._vars[decision].frame, units.drop("col_id")))
            if decision in SUMS and SUMS[decision][0] in sol._vars:
                whole.append((sol._vars[SUMS[decision][0]].frame, units.select("p").unique()))      # every decision of such a line is in whole units
    parts = [np.arange(first, first + over.height) for name, (first, over) in (sol._cstr_rows or {}).items() if name in FREED and over.height] if whole else []
    if not parts:
        return np.empty(0, dtype=np.int32)
    rows = np.concatenate(parts).astype(np.int32)
    fixed = [integers, *(columns.join(lines, on=lines.columns, how="semi")["col_id"].to_numpy() for columns, lines in whole)]
    status, starts, columns, _values = sol.highs.getRowsEntries(len(rows), rows)
    _done(status, "the rows that say nothing")
    row_of = np.repeat(np.arange(len(rows)), np.diff(np.append(starts, len(columns))))
    return np.delete(rows, row_of[~np.isin(columns, np.concatenate(fixed))])


def _done(status: Any, what: str) -> None:
    if status.name == "kError":
        raise RuntimeError(f"HiGHS refused to change {what}")


__all__ = ["FREED", "FixedSolve", "can_solve_again", "solve_with_fixed_integers"]
