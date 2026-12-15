"""Solver noise in a solution: values the solve cannot tell from 0 (or from their bound) become exactly that.

Applied once per solve, where the solution is read (:func:`snap_solution`, called right after the autoscale
unscale), so every reader — the result writers, the handoffs to the next solve, the engine reports — sees the same
values.  The rule (``docs/dev/scaling.md``, "Solver noise"):

* **Floor** of column j, in its model units: ``floor_j = tol_p · 2^(−ubs) / cf_j``.  ``tol_p`` is the primal
  feasibility tolerance the solve used, ``ubs`` its Layer-3 ``user_bound_scale`` (HiGHS multiplies the continuous
  columns by ``2^ubs``; 0 for a commercial solve) and ``cf_j`` its Layer-2 column factor (``x_LP = cf · x``).  A
  move of the column by its floor is a move the solver itself accepts as feasible.
* **Vertex solution** (simplex, interior point with crossover, MIP): ``|x| ≤ floor → 0`` (k = :data:`VERTEX_K`).
* **Interior solution** (interior point or PDLP without crossover): the column is at the bound its reduced cost
  points at when ``|x_LP − b_LP| < |z_LP|`` (in the LP the solver reports: Layer 2 applied, Layer 3 removed) and
  then takes that bound, else ``|x| ≤ 100 · floor → 0`` (k = :data:`INTERIOR_K`).
* **Integer columns**: the nearest integer when within the integrality tolerance.
* **Unknown tolerance** (a commercial solve whose option set does not name it): :data:`UNKNOWN_TOLERANCE`.

``k · floor`` per variable family (one column factor per family) is the family's *threshold*; the outputs carry it
to the derived results (:mod:`flextool.process_outputs._solver_noise`).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_logger = logging.getLogger(__name__)

#: Multiple of the floor below which a value of a vertex solution is 0.
VERTEX_K = 1.0
#: Multiple of the floor below which a value of an interior solution is 0.
INTERIOR_K = 100.0
#: Primal feasibility tolerance when the solve's is not known: the default of Gurobi (FeasibilityTol), CPLEX
#: (simplex tolerances feasibility), Xpress (FEASTOL) and COPT (FeasTol), the largest common default.
UNKNOWN_TOLERANCE = 1e-6

#: Integrality tolerance per solver: the option and its default.
INTEGRALITY_TOLERANCE: dict[str, tuple[str, float]] = {
    "highs": ("mip_feasibility_tolerance", 1e-6),
    "gurobi": ("IntFeasTol", 1e-5),
    "cplex": ("mip tolerances integrality", 1e-5),
    "xpress": ("MIPTOL", 5e-6),
    "copt": ("IntTol", 1e-6),
}
#: Commercial options that switch crossover off after a barrier solve: ``(option, values meaning "off")``.
CROSSOVER_OFF: dict[str, tuple[tuple[str, frozenset[str]], ...]] = {
    "gurobi": (("Crossover", frozenset({"0"})),),
    "cplex": (("barrier crossover", frozenset({"-1"})), ("solutiontype", frozenset({"2"}))),
    "xpress": (("CROSSOVER", frozenset({"0"})),),
    "copt": (("Crossover", frozenset({"0"})),),
}
#: HiGHS solvers that end in an interior point unless crossover runs.
_HIGHS_INTERIOR_SOLVERS = frozenset({"ipm", "ipx", "hipo", "pdlp"})


@dataclass(frozen=True)
class NoiseFloors:
    """How one solve's solution was snapped."""

    #: True for an interior solution (no crossover), False for a vertex (simplex, crossover, MIP).
    interior: bool
    #: Primal feasibility tolerance the solve used (or :data:`UNKNOWN_TOLERANCE`).
    tolerance: float
    #: Layer-3 ``user_bound_scale`` of the solve (0 without).
    bound_scale: int
    #: :data:`VERTEX_K` or :data:`INTERIOR_K`.
    k: float
    #: Integrality tolerance of the integer columns.
    integrality: float
    #: Per variable family: the threshold ``k · floor`` (model units; the integrality tolerance of an integer
    #: family).
    family: dict[str, float] = field(default_factory=dict)
    #: Columns set to 0 / to a bound / to an integer.
    snapped: int = 0

    def threshold(self, name: str) -> float:
        """The threshold of variable family *name* (0 for a family the solve does not have)."""
        return self.family.get(name, 0.0)


def _option_text(value: Any) -> str:
    text = str(value).strip().lower()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number == int(number) else text


def _commercial_value(solver: str, options: Any, name: str) -> str | None:
    """The value text of commercial option *name* in *options* (``CommercialOption`` list), else ``None``."""
    from flextool.engine.solve._solver_catalogue import commercial_option_key

    key = commercial_option_key(solver, name)
    found = None
    for opt in options or ():
        if commercial_option_key(solver, opt.name) == key:
            found = opt.value
    return None if found is None else _option_text(found)


def _highs_option(problem: Any, name: str) -> Any:
    from polar_high.autoscale import get_explicit_option

    return get_explicit_option(problem, name) if problem is not None else None


def solve_method(sol: Any, problem: Any) -> tuple[str, bool, float, int, float]:
    """``(solver, interior, tolerance, bound_scale, integrality)`` of the solve that gave *sol*.

    HiGHS in process: interior when the solve facts (``_solver_outcome.outcome_facts``) show no valid basis;
    ``--save-memory`` HiGHS: from the basis section of the solution file (``sol.shim_basis_valid``); without
    either, from the options (``solver`` pdlp, or ipm / ipx / hipo with ``run_crossover`` off).  A commercial
    solve: interior when an option of :data:`CROSSOVER_OFF` switches crossover off.  A MIP is a vertex."""
    from flextool.engine.solve._solver_dispatch import problem_is_mip

    solver = str(getattr(sol, "shim_solver", None) or "highs").lower()
    is_mip = problem_is_mip(getattr(sol, "_vars", None))
    if solver == "highs":
        from polar_high.autoscale import resolve_feasibility_tolerances

        from flextool.engine.solve._solver_outcome import outcome_facts

        # A non-default kkt_tolerance replaces HiGHS's feasibility tolerances (HighsSolution.cpp; as
        # _solver_outcome._tolerances reads them).
        tolerance = (resolve_feasibility_tolerances(problem, kkt_override=True)[0] if problem is not None
                     else UNKNOWN_TOLERANCE)
        facts = outcome_facts(sol) or {}
        bound_scale = facts.get("user_bound_scale")
        if bound_scale is None:
            bound_scale = _highs_option(problem, "user_bound_scale")
        basis_valid = None
        if "basis_validity" in facts:
            basis_valid = facts["basis_validity"] == 1
        elif getattr(sol, "shim_basis_valid", None) is not None:
            basis_valid = bool(sol.shim_basis_valid)
        if basis_valid is None:
            method = _option_text(_highs_option(problem, "solver") or "choose")
            crossover = _option_text(_highs_option(problem, "run_crossover") or "on")
            # ``choose`` may run crossover: unknown, so the vertex rule (it rounds less).
            interior = method == "pdlp" or (method in _HIGHS_INTERIOR_SOLVERS and crossover == "off")
        else:
            interior = not basis_valid
        int_name, int_default = INTEGRALITY_TOLERANCE["highs"]
        integrality = float(_highs_option(problem, int_name) or int_default)
        return solver, interior and not is_mip, float(tolerance), int(bound_scale or 0), integrality
    from flextool.engine.autoscale._guard import commercial_tolerances

    options = getattr(sol, "flextool_commercial_options", None)
    tolerance = commercial_tolerances(solver, options)[0] if options is not None else UNKNOWN_TOLERANCE
    interior = any(_commercial_value(solver, options, name) in off for name, off in CROSSOVER_OFF.get(solver, ()))
    int_name, int_default = INTEGRALITY_TOLERANCE.get(solver, ("", UNKNOWN_TOLERANCE))
    int_text = _commercial_value(solver, options, int_name) if int_name else None
    integrality = float(int_text) if int_text is not None else int_default
    return solver, interior and not is_mip, float(tolerance), 0, integrality


def _column_arrays(sol: Any, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(lower, upper, integer)`` per column, bounds in the LP's own space (Layer 2 applied, as the Var bounds
    are after ``autoscale._layer2``); a column of no family is free and continuous."""
    lower = np.full(n, -np.inf)
    upper = np.full(n, np.inf)
    integer = np.zeros(n, dtype=bool)
    for var in getattr(sol, "_vars", {}).values():
        frame = var.frame
        if frame.height == 0:
            continue
        ids = frame["col_id"].to_numpy()
        lower[ids] = var.col_lower()
        upper[ids] = var.col_upper()
        if var.integer:
            integer[ids] = True
    return lower, upper, integer


def snapped_values(sol: Any, problem: Any) -> tuple[np.ndarray, NoiseFloors] | None:
    """``(the primal values of *sol* snapped (module docstring), the NoiseFloors)``; *sol* is not changed.  ``None``
    without a primal solution."""
    if sol is None or getattr(sol, "col_value", None) is None:
        return None
    x = np.array(sol.col_value, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return None
    solver, interior, tolerance, bound_scale, integrality = solve_method(sol, problem)
    k = INTERIOR_K if interior else VERTEX_K
    factors = getattr(sol, "layer2_col_factors", None)
    cf = np.ones(n) if factors is None or len(factors) != n else np.asarray(factors, dtype=np.float64)
    threshold = k * tolerance * 2.0 ** (-bound_scale) / cf
    lower, upper, integer = _column_arrays(sol, n)
    before = x.copy()
    continuous = ~integer
    if interior:
        dual = getattr(sol, "col_dual", None)
        z = np.asarray(dual if dual is not None else np.zeros(n), dtype=np.float64)
        if z.shape[0] == n:
            # The bound the reduced cost points at (minimisation: z > 0 lower, z < 0 upper), compared in the LP
            # the solver reports: x_LP = cf · x, z_LP = z / cf, bounds already in that space.
            bound = np.where(z > 0, lower, np.where(z < 0, upper, np.nan))
            with np.errstate(invalid="ignore"):
                at_bound = continuous & np.isfinite(bound) & (np.abs(cf * x - bound) < np.abs(z / cf))
            x[at_bound] = bound[at_bound] / cf[at_bound]
    zero_allowed = (lower <= 0.0) & (upper >= 0.0)
    x[continuous & zero_allowed & (np.abs(x) <= threshold)] = 0.0
    if integer.any():
        nearest = np.round(x)
        whole = integer & (np.abs(x - nearest) <= integrality)
        x[whole] = nearest[whole]
    x += 0.0  # -0.0 → 0.0
    family: dict[str, float] = {}
    for name, var in getattr(sol, "_vars", {}).items():
        if var.frame.height == 0:
            continue
        family[name] = integrality if var.integer else float(threshold[int(var.frame["col_id"][0])])
    floors = NoiseFloors(interior=interior, tolerance=tolerance, bound_scale=bound_scale, k=k,
                         integrality=integrality, family=family, snapped=int(np.count_nonzero(x != before)))
    return x, floors


def snap_solution(sol: Any, problem: Any, *, solve_name: str = "", logger: logging.Logger | None = None,
                  ) -> NoiseFloors | None:
    """Snap *sol*'s primal values (:func:`snapped_values`): replaces ``sol.col_value`` and records the
    :class:`NoiseFloors` on ``sol.flextool_noise_floors``.  ``None`` (nothing done) without a primal solution."""
    got = snapped_values(sol, problem)
    if got is None:
        return None
    x, floors = got
    sol.col_value = x
    sol.flextool_noise_floors = floors
    log = logger or _logger
    if floors.interior:
        log.info("%s: interior-point solution without crossover; %d of %d values within the solver's noise "
                 "(at a bound by their reduced cost, or within %g × the primal feasibility tolerance %g) set to "
                 "exactly 0 or their bound", solve_name or "solve", floors.snapped, x.shape[0], floors.k,
                 floors.tolerance)
    else:
        log.debug("%s: %d of %d values within the solver's noise (primal feasibility tolerance %g, "
                  "user_bound_scale %d) set to exactly 0", solve_name or "solve", floors.snapped, x.shape[0],
                  floors.tolerance, floors.bound_scale)
    return floors


def snap_frames(frames: "dict[str, Any]", floors: NoiseFloors, *, values: "np.ndarray | None" = None,
                variables: "dict[str, Any] | None" = None) -> "dict[str, Any]":
    """*frames* (``{variable family: polars frame (*dims, value)}``, ``Solution.value`` form) with the solution's
    noise snapped.  With the snapped ``values`` of the solution (:func:`snapped_values`) and its ``variables``: each
    frame takes them (by its family's ``col_id``, in the frame's row order), so every rule applies; else (or for a
    frame of another length) the threshold rule alone: a ``value`` within its family's threshold is 0."""
    import polars as pl

    out = {}
    for name, frame in frames.items():
        var = (variables or {}).get(name)
        if values is not None and var is not None and var.frame.height == frame.height:
            out[name] = frame.with_columns(pl.Series("value", values[var.frame["col_id"].to_numpy()],
                                                     dtype=pl.Float64))
        else:
            out[name] = frame.with_columns(pl.when(pl.col("value").abs() <= floors.threshold(name)).then(0.0)
                                           .otherwise(pl.col("value")).alias("value"))
    return out


def family_threshold(sol: Any, name: str) -> float:
    """The threshold of variable family *name* in *sol* (:attr:`NoiseFloors.family`; 0 before
    :func:`snap_solution` or for a family the solve does not have)."""
    floors = getattr(sol, "flextool_noise_floors", None)
    return floors.threshold(name) if floors is not None else 0.0


__all__ = [
    "INTERIOR_K",
    "NoiseFloors",
    "UNKNOWN_TOLERANCE",
    "VERTEX_K",
    "family_threshold",
    "snap_frames",
    "snap_solution",
    "snapped_values",
    "solve_method",
]
