"""The prices of a problem with integers: once HiGHS has solved it, every integer is fixed at its value and the problem that is left, an LP, is solved in the same HiGHS model.

Its solution is the result.  A price in it is the cost of one more MWh with the units online and the whole lines as they are; their start-up cost is not in it.  It costs no more than the
integer solution, which is a solution of this LP too, within the tolerances of the solver.  Its flows can be others.  A second solution that costs more is not used.

* **Only after a solution in whole numbers** (:func:`why_not_again`): a user can have HiGHS solve the relaxation (``solve_relaxation``), and that result stays as it is, without prices.

* **The same model**: no LP is built again and there is never a second one in memory.  It must run before the solution is unscaled, which writes unscaled values into the model, and the
  model is of no use for another problem after it.
* **A clean start**: the basis that the search leaves behind keeps presolve out, and is far from the optimum of this LP.
* **The rows of capacity decisions that have only fixed columns** (:data:`FREED`), because their lines are decided in whole units, say nothing here.  They are made free, so that the solver cannot
  put a part of the value of more capacity on them: one place, the dual of ``wholeInvest_p``, has it.  ``invest_marginal`` counts the dual of some of them in another period (a limit on the capacity
  in service), of others not at all (a line in service, the retirement of what was built).  Rows with other columns stay: they still limit those.
* **The time limit** of the user holds once more.  HiGHS counts the time of all runs of a model together.
* **With ``--save-memory``** (and every other solve in a process of its own) the same happens there, in its one model: this process gives it the columns and rows with the LP (:func:`for_the_child`) and
  reads a second solution.  One function makes the changes and decides which rows are free in both routes, :func:`flextool._highs_fixed_integers.solve_with_integers_fixed`."""
from __future__ import annotations

import copy
import time
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, NamedTuple

import numpy as np

from flextool._highs_fixed_integers import solve_with_integers_fixed, why_not_whole
from flextool.engine.model._period_rows import INVEST, PERIOD_ROW_KINDS
from flextool.engine.model._whole_units import FAMILIES
from flextool.engine.solve._objective_options import HIGHS_ABSOLUTE_GAP
from flextool.engine.solve._solver_dispatch import problem_is_mip
from flextool.engine.solve._solver_outcome import snapshot_highs_outcome

if TYPE_CHECKING:
    import polars as pl
    from polar_high import Solution

    from flextool.engine.solve._acceptance import Acceptance

#: The sums of decisions of a family of :data:`FAMILIES`, each with the row that defines it.
SUMS = {"v_divest_built_p": ("v_divested_built_p", "divestedBuilt_p"), "v_extend_p": ("v_extended_p", "extendedCapacity_p")}
#: The rows of capacity decisions, but for those that give a decision or a sum its fixed value.
FREED = frozenset(name for name, kind in PERIOD_ROW_KINDS.items() if kind == INVEST) - {row for _family, row in (*FAMILIES.values(), *SUMS.values())}


#: The second solution may cost this much more, as a share of the cost: rounding moves each integer by up to 1e-6, and what that takes away can be replaced by something a few times dearer.
DEARER = 1e-5


class FixedSolve(NamedTuple):
    """The LP with the integers fixed: its solution, None without one that can be used; the verdict on it or what went wrong; how long it took, in seconds."""

    solution: "Solution | None"
    acceptance: "Acceptance | None"
    problem: str
    #: The same in a few words: the status of the solver.
    status: str
    seconds: float


def solved_in_child(sol: "Solution") -> bool:
    """The process of ``--save-memory`` has solved it again, or tried to (:func:`for_the_child`)."""
    return getattr(sol, "second_solve", None) is not None


def can_solve_again(sol: "Solution") -> bool:
    """A problem with integers whose HiGHS model is in this process, or was solved again in the other one."""
    return problem_is_mip(sol._vars) and (solved_in_child(sol) or hasattr(getattr(sol, "highs", None), "changeColsBounds"))


def why_not_again(sol: "Solution") -> str:
    """Why the accepted solution *sol* of a problem with integers (:func:`can_solve_again`) is not solved again: its integers are not whole numbers, and with them rounded it would be another plan.  Empty
    where it is.  Noted in the solution, for the log of the results (``process_outputs._no_duals``)."""
    if solved_in_child(sol):
        why = sol.second_solve.why_not
    else:
        why = why_not_whole(sol.highs, sol.col_value[_columns_and_rows(sol._vars, {})[0]])
    if why:
        sol.second_solve, sol.why_no_prices = None, why
    return why


def _dearer(fixed: "Solution", sol: "Solution") -> str:
    """What is wrong where *fixed* costs more than *sol*, beyond the tolerances."""
    cost, before = fixed.obj - fixed.obj_offset, sol.obj - sol.obj_offset
    return f"it costs {cost:.9g} and the integer solution {before:.9g}" if cost - before > DEARER * abs(before) + HIGHS_ABSOLUTE_GAP else ""


def solve_with_fixed_integers(sol: "Solution", judge: "Callable[[Solution], Acceptance]") -> FixedSolve:
    """Solve the LP that is left of the accepted integer solution *sol*, not yet unscaled; *judge* is the rule for an LP.  Of a solve in the process of ``--save-memory`` that LP is solved already:
    its solution is judged here.  *sol* stays what it was, but for the model behind it (``Solution.highs``): what is read from that later is noted here first.  Whatever goes wrong is told, never raised."""
    begun = time.perf_counter()
    child, sol.second_solve = getattr(sol, "second_solve", None), None
    if child is None:
        sol.solve_diagnostics()         # kept in the solution
        sol.pre_unscale_highs_outcome = snapshot_highs_outcome(sol.highs)
    elif child.solution is None:
        return FixedSolve(None, None, child.problem, child.status, child.seconds)
    try:
        fixed = _solve(sol) if child is None else _without_integers(child.solution)
        acceptance = judge(fixed)
        problem, status = "" if acceptance.accepted else acceptance.message, acceptance.model_status or "no status"
        if not problem and not fixed.highs.getSolution().dual_valid:
            problem = status = "no valid duals"
        if not problem and (problem := _dearer(fixed, sol)):
            status = "it costs more than the integer solution"
    except Exception as failed:  # noqa: BLE001 — the integer solution stands, whatever happens here
        fixed, acceptance, problem, status = None, None, f"{type(failed).__name__}: {failed}", "an error of the solver"
    return FixedSolve(None if problem else fixed, acceptance, problem, status, time.perf_counter() - begun + (0.0 if child is None else child.seconds))


def _solve(sol: "Solution") -> "Solution":
    import highspy

    h, (integers, also_fixed, rows) = sol.highs, _columns_and_rows(sol._vars, sol._cstr_rows or {})
    solve_with_integers_fixed(h, integers, sol.col_value[integers], also_fixed, rows)
    got = h.getSolution()
    fixed = copy.copy(sol)
    fixed.optimal = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    fixed.obj = h.getObjectiveValue() + sol.obj_offset
    fixed.col_value, fixed.row_dual, fixed.col_dual = (np.array(x, dtype=np.float64) for x in (got.col_value, got.row_dual, got.col_dual))
    fixed._col_dual_stand_in = None
    fixed._solve_diagnostics_cache = None
    fixed.pre_unscale_highs_outcome = None
    return _without_integers(fixed)


def _without_integers(fixed: "Solution") -> "Solution":
    """The solution *fixed* of the LP, whose variables still have the integer flag, without it."""
    #: The variables that were integer (``_solver_dispatch.integer_variables``).
    fixed.fixed_integers = frozenset(_integers(fixed._vars))
    fixed._vars = {name: _continuous(v) if name in fixed.fixed_integers else v for name, v in fixed._vars.items()}
    return fixed


def _integers(variables: "Mapping[str, Any]") -> dict[str, Any]:
    return {name: v for name, v in variables.items() if v.integer and v.frame.height > 0}


def _continuous(v: Any) -> Any:
    v = copy.copy(v)
    v.integer = False
    return v


def for_the_child(line: str, only_after_optimal: bool, variables: "Mapping[str, Any]", constraints: "Iterable[tuple[str, pl.DataFrame | None]]") -> dict[str, Any]:
    """What the process of ``--save-memory`` needs for the second solve (``cmd_solve_mps.second_solve``): the line that it prints before it, whether it follows an optimal integer solve only, and the
    columns and rows.  *constraints*: ``Problem.cstr_index()``, taken before its rows are released; the variables survive that."""
    first, rows = 0, {}
    for name, over in constraints:
        rows[name] = (first, over)
        first += 1 if over is None else over.height
    integers, also_fixed, candidates = _columns_and_rows(variables, rows)
    return {"line": line, "only_after_optimal": only_after_optimal, "integers": integers.tolist(), "also_fixed": also_fixed.tolist(), "rows": candidates.tolist()}


def _columns_and_rows(variables: "Mapping[str, Any]", cstr_rows: "Mapping[str, tuple[int, pl.DataFrame | None]]") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For :func:`solve_with_integers_fixed`: the integer columns; those that have a fixed value with them, a decision that a row makes equal to one of them or a sum of such decisions; and the rows of
    :data:`FREED`.  Only a model with decisions in whole units has the last two."""
    integers = np.concatenate([v.frame["col_id"].to_numpy() for v in _integers(variables).values()]).astype(np.int32)
    whole = []
    for decision, (family, _row) in FAMILIES.items():
        if family in variables:
            units = variables[family].frame
            whole.append((variables[decision].frame, units.drop("col_id")))
            if decision in SUMS and SUMS[decision][0] in variables:
                whole.append((variables[SUMS[decision][0]].frame, units.select("p").unique()))      # every decision of such a line is in whole units
    parts = [np.arange(first, first + over.height) for name, (first, over) in cstr_rows.items() if name in FREED and over.height] if whole else []
    nothing = np.empty(0, dtype=np.int32)
    return (integers, np.concatenate([nothing, *(columns.join(lines, on=lines.columns, how="semi")["col_id"].to_numpy() for columns, lines in whole)]).astype(np.int32),
            np.concatenate([nothing, *parts]).astype(np.int32))


__all__ = ["FREED", "FixedSolve", "can_solve_again", "for_the_child", "solve_with_fixed_integers", "solved_in_child", "why_not_again"]
