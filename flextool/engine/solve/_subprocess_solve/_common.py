"""What both subprocess paths share: the removal of an earlier run's result files, the objective constant,
the real column / row names rebuilt from the Problem and the generic MPS names they map to, the solve
outcome errors, the duck-typed ``highspy.Highs`` stand-in (:class:`_SolHighsShim`) and the last check of
a solver's command lines.

Part of :mod:`flextool.engine.solve._subprocess_solve` (see the package docstring)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import numpy as np

if TYPE_CHECKING:
    from polar_high import Problem, Solution


def _remove_old_results(paths: Iterable[Path | None]) -> None:
    """Remove result files an earlier run may have left, just before a solver starts.

    The work folder (``<work>/solve_data/subprocess``) persists across runs and
    same-named solves.  A solver that ends without writing its result (killed,
    crashed, infeasible with no file, a wrapper that exits 0) must not have an
    earlier run's file read as this solve's.  A file that cannot be removed
    stops the solve: reading it afterwards would be exactly that mistake.
    """
    for path in paths:
        if path is None:
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"could not remove the result file {path} left by an earlier "
                f"run ({exc}); remove it, or close the program holding it, "
                f"and start the run again"
            ) from exc


def _set_objective_constant(sol: "Solution", obj_offset: float) -> None:
    """Record on *sol* the objective constant its ``obj`` includes and its
    ``highs`` shim's ``getObjectiveValue()`` leaves out (the MPS file has
    none), as polar-high's own ``Solution.obj_offset`` does."""
    sol.obj_offset = float(obj_offset)


# ---------------------------------------------------------------------------
# HiGHS .sol direct parser + lightweight Highs-shim
# ---------------------------------------------------------------------------
#
# The cold (``--save-memory``) path used to re-load the *entire* MPS via
# ``highspy.Highs.readModel`` in the parent process — purely to satisfy
# downstream writers that call ``h.allVariableNames()`` / ``h.getSolution()``
# / ``h.getLp().row_names_``.  On large LPs (DES: ~10 M rows, 7 M cols)
# that ``readModel`` accounts for the +33 GB RSS spike at the per-solve
# ``Solver`` checkpoint — and immediately gets thrown away after the
# writers finish.  We sidestep it: parse the HiGHS style=0 .sol file
# directly (it carries primal + dual values under the generic ``C…`` /
# ``R…`` names of the MPS), place them by generic-name index into dense
# arrays, take the real names from the Problem, and wrap the arrays in a
# duck-typed shim that exposes exactly the API surface the writers use.
# No 33 GB sidecar Highs instance.

def _col_names_from_vars(problem: "Problem") -> list[str]:
    """Rebuild the dense, ``col_id``-indexed column-name list from a
    (possibly released) :class:`polar_high.Problem`.

    ``Problem.write_mps(release=True)`` keeps ``self._vars`` alive
    precisely so an external solver's solution can be mapped back to
    user-space names.  This helper reproduces the *exact* naming
    polar-high itself emits for ``Solution.col_names`` —
    ``"<family>[<d0>,<d1>,…]"`` for dimensioned variables, the bare
    family name for scalar ones — from those surviving
    ``Var.frame['col_id']`` columns (mirrors the canonical-matrix name
    pass in ``polar_high.engine.Problem._canonicalise``).

    Preferred over re-reading the MPS through
    ``highspy.Highs.readModel`` on the commercial-solver path: the result
    is **complete** (columns the MPS COLUMNS section elides because they
    carry no objective / matrix entry are still present here),
    ``col_id``-aligned by construction, and immune to the free-format-MPS
    whitespace fragility a text round-trip suffers when an entity name
    contains a space.
    """
    import polars as pl

    vars_map = getattr(problem, "_vars", {}) or {}
    # Every column is created by exactly one ``add_var`` and lands in that
    # variable's frame, so the max ``col_id`` across all frames + 1 is the
    # exact dense column count — no dependence on the internal counter
    # (which differs between ``Problem`` and ``WarmProblem``).
    max_cid = -1
    for v in vars_map.values():
        ids = v.frame["col_id"].to_numpy()
        if ids.size:
            max_cid = max(max_cid, int(ids.max()))
    n_cols = max_cid + 1

    col_names: list[str] = [""] * n_cols
    for v in vars_map.values():
        ids = v.frame["col_id"].to_numpy()
        if v.dims:
            tagged = v.frame.select(
                pl.format(
                    "{}[{}]",
                    pl.lit(v.name),
                    pl.concat_str(
                        [pl.col(d).cast(pl.String) for d in v.dims],
                        separator=",",
                    ),
                ).alias("__name")
            )["__name"].to_list()
            for cid, nm in zip(ids.tolist(), tagged):
                col_names[cid] = nm
        elif ids.size:
            col_names[int(ids[0])] = v.name
    return col_names


def _row_names_from_cstrs(problem: "Problem") -> list[str]:
    """Rebuild the ``row_id``-ordered constraint-name list from a Problem's
    ``_cstrs`` families — the row analogue of :func:`_col_names_from_vars`.

    Same ``"<family>[<d0>,<d1>,…]"`` format polar-high emits for
    ``Solution.row_names`` (bare family name for a scalar constraint),
    walking ``_cstrs`` in declaration order — which is the exact order the
    canonical matrix assigns row ids (mirrors
    ``polar_high.engine.Problem._canonicalise``'s row-name pass).

    Unlike ``_vars``, ``_cstrs`` is **dropped** by
    ``write_mps(release=True)``, so callers that need the real constraint
    names (to map a solver's ``.sol`` duals back by name) must call this
    *before* releasing.  Only the dual-returning commercial parsers
    (:data:`_DUAL_CAPABLE_SOLVERS`) need it; Gurobi / COPT / Xpress ``.sol``
    files carry no duals, so their path skips this entirely.
    """
    import polars as pl

    names: list[str] = []
    for cname, _proto, over in getattr(problem, "_cstrs", []) or []:
        if over is None:
            names.append(cname)
            continue
        axis_cols = list(over.columns)
        names.extend(
            over.select(
                pl.format(
                    "{}[{}]",
                    pl.lit(cname),
                    pl.concat_str(
                        [pl.col(d).cast(pl.String) for d in axis_cols],
                        separator=",",
                    ),
                ).alias("__rn")
            )["__rn"].to_list()
        )
    return names


# polar-high's ``write_mps(emit_names=False)`` emits generic, whitespace-safe
# column / row names in strict id order: column ``col_id=j`` → ``f"C{j+1:07d}"``
# and constraint ``row_id=i`` → ``f"R{i+2:07d}"`` (the objective row is the
# reserved name ``cost`` and never appears in a solver ``.sol``'s variable or
# dual list).  These regexes recover the id from such a name; the ``0*`` +
# open ``[0-9]+`` tolerates the field widening past 7 digits on >10 M-col LPs.
_GENERIC_COL_RE = re.compile(r"^C0*([0-9]+)$")
_GENERIC_ROW_RE = re.compile(r"^R0*([0-9]+)$")


def _generic_col_id(name: str) -> int | None:
    """``"C0000001"`` → ``0``; ``None`` when *name* isn't a generic col id."""
    m = _GENERIC_COL_RE.match(name)
    return int(m.group(1)) - 1 if m else None


def _generic_row_id(name: str) -> int | None:
    """``"R0000002"`` → ``0``; ``None`` when *name* isn't a generic row id."""
    m = _GENERIC_ROW_RE.match(name)
    return int(m.group(1)) - 2 if m else None


# Commercial ``.sol`` parsers that can return constraint duals.  Only these
# pay the cost of rebuilding real row names before ``write_mps`` releases;
# Gurobi / COPT / Xpress ResultFiles carry primal values only.
_DUAL_CAPABLE_SOLVERS = frozenset({"cplex"})


class SolveOutcomeError(RuntimeError):
    """The solver ran and ended without a usable solution: it reported a status without one (infeasible,
    unbounded, a limit), it went past its time limit and FlexTool stopped it, or its process was stopped or
    crashed without a solution file (out of memory, killed).

    A solve *outcome*, as opposed to a configuration, licence or internal error (a missing binary, an option
    the solver refuses, a file that does not line up with the LP: those stay plain ``RuntimeError`` /
    ``FlexToolUserError``).  The final solve of a Benders solve turns only these into W-0572 and goes on
    (``_run_one`` in ``_orchestration._cascade``).
    """


class SubprocessSolutionMismatch(RuntimeError):
    """The solver's ``.sol`` does not line up with the LP that was written.

    Raised when a HiGHS ``.sol`` read back on the subprocess path names a
    column or row that is not the generic name expected at that position,
    or has a different number of columns / rows than the LP.  Mapping such
    a file by position would put solution values on the wrong variables,
    so the solve stops instead.
    """


class _SolHighsShim:
    """Duck-typed stand-in for ``highspy.Highs`` for the cold-path writers.

    The flextool writers under ``process_outputs/`` consume the solver
    instance via a small, stable surface:

    * ``allVariableNames()`` — list[str] of column names.
    * ``getSolution()`` — object with ``col_value`` / ``col_dual``
      / ``row_dual`` attributes (numpy arrays).
    * ``getLp().row_names_`` — list[str] of constraint names.
    * ``passColName(cid, name)`` — in-place rename of a column.

    This shim wraps the arrays parsed from the subprocess ``.sol`` file
    and exposes exactly those four entry points.  Sidesteps the parent-
    side ``highspy.Highs.readModel`` whose +33 GB RSS bump used to spike
    at the per-solve ``Solver`` checkpoint on large LPs.

    Memory cost: O(n_cols + n_rows) Python strings + the four numpy
    arrays — typically a few hundred MB on a 10 M-cell LP vs the tens
    of GB the full Highs sidecar took.
    """

    __slots__ = ("_col_names", "_row_names", "_solution", "_lp", "_obj")

    class _SolutionView:
        __slots__ = ("col_value", "col_dual", "row_dual")

        def __init__(
            self,
            col_value: np.ndarray,
            col_dual: np.ndarray,
            row_dual: np.ndarray,
        ):
            self.col_value = col_value
            self.col_dual = col_dual
            self.row_dual = row_dual

    class _LpView:
        __slots__ = ("row_names_",)

        def __init__(self, row_names: list[str]):
            self.row_names_ = row_names

    def __init__(
        self,
        *,
        col_names: list[str],
        row_names: list[str],
        col_value: np.ndarray,
        col_dual: np.ndarray,
        row_dual: np.ndarray,
        objective: float = 0.0,
    ):
        self._col_names = col_names
        self._row_names = row_names
        self._solution = self._SolutionView(col_value, col_dual, row_dual)
        self._lp = self._LpView(row_names)
        self._obj = objective

    # --- writer-facing API ------------------------------------------------

    def allVariableNames(self) -> list[str]:
        return self._col_names

    def getSolution(self) -> "_SolHighsShim._SolutionView":
        return self._solution

    def getLp(self) -> "_SolHighsShim._LpView":
        return self._lp

    def passColName(self, col_id: int, new_name: str) -> None:
        # Mirror highspy's in-place rename onto the shim's name array.
        self._col_names[col_id] = new_name

    def getNumCol(self) -> int:
        return len(self._col_names)

    def getNumRow(self) -> int:
        return len(self._row_names)

    def getObjectiveValue(self) -> float:
        # Used by ``write_v_obj`` (scaled value, the writer un-scales).
        # Backed by the value we parsed from the ``Objective`` line in
        # the .sol file: the MPS objective, without the objective constant
        # (``Solution.obj_offset``), as a live polar-high HiGHS handle.
        return self._obj

    # Silence / status helpers a few code paths invoke defensively.
    def silent(self) -> None:  # pragma: no cover - trivial
        return None


#: Characters that end a line for a console or for :meth:`str.splitlines`.
_LINE_BREAKS = frozenset("\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")


def _check_command_lines(solver: str, kind: str, lines: list[str], expected: int) -> None:
    """Last check before a solver starts (item 236 A4): *lines* (the command script's lines, or Gurobi's
    arguments) are one per parameter plus the fixed ones, and none holds a line break or ends with a backslash
    (a Tcl console joins such a line with the next).  The options were
    checked when they were read (``_solver_dispatch.validate_solver_option``), so a failure here is an
    internal error; the solver is not started."""
    from flextool.engine.solve._solver_dispatch import FlexToolUserError

    bad = next((line for line in lines if _LINE_BREAKS.intersection(line) or line.endswith("\\")), None)
    if bad is None and len(lines) == expected:
        return
    detail = (
        f"the {kind} {bad[:80]!r} holds a line break or ends with a backslash" if bad is not None
        else f"it has {len(lines)} {kind}s, not {expected}"
    )
    raise FlexToolUserError(
        f"FlexTool did not start {solver}: {detail}. This is an internal check on the solver options; "
        "please report it with the solve's solver options."
    )
