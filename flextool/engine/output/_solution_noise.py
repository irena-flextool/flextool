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
* **Capacity decided in whole units** (``model/_whole_units.py``; a continuous column equal to an integer one): the value
  of its integer column, when within :data:`WHOLE_TOLERANCE`; so the next solve is handed whole units.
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

#: Distance (units) up to which a capacity decision in whole units, or a sum of them, is that whole number: the integrality
#: tolerance and the feasibility tolerance of its row, with a margin for the scaling of the row.
WHOLE_TOLERANCE = 1e-4
#: ``{sum of decisions: a decision it sums}``: the capacity retired and extended so far.
_WHOLE_SUMS = {"v_divested_built_p": "v_divest_built_p", "v_extended_p": "v_extend_p"}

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
    are after ``autoscale._layer2``); a column of no family is free and continuous.  Integer is also one that was fixed for the prices."""
    from flextool.engine.solve._solver_dispatch import integer_variables

    whole = integer_variables(sol)
    lower = np.full(n, -np.inf)
    upper = np.full(n, np.inf)
    integer = np.zeros(n, dtype=bool)
    for name, var in getattr(sol, "_vars", {}).items():
        frame = var.frame
        if frame.height == 0:
            continue
        ids = frame["col_id"].to_numpy()
        lower[ids] = var.col_lower()
        upper[ids] = var.col_upper()
        if name in whole:
            integer[ids] = True
    return lower, upper, integer


def _whole_decisions(sol: Any, x: np.ndarray) -> None:
    """In place on *x*: the whole number of each capacity decision in whole units, and of the sums of them."""
    from flextool.engine.model._whole_units import FAMILIES
    from flextool.engine.solve._solver_dispatch import integer_variables

    integers = integer_variables(sol)
    variables = getattr(sol, "_vars", None) or {}
    for decision, (integer_family, _row) in FAMILIES.items():
        whole = variables.get(integer_family)
        if whole is None or integer_family not in integers or decision not in variables:
            continue
        keys = list(whole.dims)
        pairs = variables[decision].frame.select(*keys, "col_id").join(
            whole.frame.select(*keys, whole_id="col_id"), on=keys, how="inner")
        ids, target = pairs["col_id"].to_numpy(), x[pairs["whole_id"].to_numpy()]
        close = np.abs(x[ids] - target) <= WHOLE_TOLERANCE
        x[ids[close]] = target[close]
        for total in (name for name, of in _WHOLE_SUMS.items() if of == decision and name in variables):
            frame = variables[total].frame.join(whole.frame.select("p").unique(), on="p", how="semi")
            ids = frame["col_id"].to_numpy()
            nearest = np.round(x[ids])
            close = np.abs(x[ids] - nearest) <= WHOLE_TOLERANCE
            x[ids[close]] = nearest[close]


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
    _whole_decisions(sol, x)
    x += 0.0  # -0.0 → 0.0
    from flextool.engine.solve._solver_dispatch import integer_variables

    integers = integer_variables(sol)
    family: dict[str, float] = {}
    for name, var in getattr(sol, "_vars", {}).items():
        if var.frame.height == 0:
            continue
        family[name] = integrality if name in integers else float(threshold[int(var.frame["col_id"][0])])
    floors = NoiseFloors(interior=interior, tolerance=tolerance, bound_scale=bound_scale, k=k,
                         integrality=integrality, family=family, snapped=int(np.count_nonzero(x != before)))
    return x, floors


def merge_floors(floors: "list[NoiseFloors | None]") -> "NoiseFloors | None":
    """One :class:`NoiseFloors` for values gathered from several solves (the master and the subproblems of a
    Benders solve): per family the largest threshold of the solves that have it, the largest tolerance and
    integrality tolerance, interior when any solve was.  A result built from these values is then 0 within the
    floor of whichever solve gave each operand.  ``None`` when no solve has floors."""
    have = [f for f in floors if f is not None]
    if not have:
        return None
    family: dict[str, float] = {}
    for f in have:
        for name, value in f.family.items():
            family[name] = max(family.get(name, 0.0), value)
    interior = any(f.interior for f in have)
    return NoiseFloors(interior=interior, tolerance=max(f.tolerance for f in have),
                       bound_scale=min(f.bound_scale for f in have), k=INTERIOR_K if interior else VERTEX_K,
                       integrality=max(f.integrality for f in have), family=family,
                       snapped=sum(f.snapped for f in have))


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


#: The per-step variable families of a process that its capacity bounds (``flow ≤ capacity``, units online ≤ the
#: units that exist): 0 in a period where the process has no capacity (:func:`zero_capacity_operation`).
OPERATION_FAMILIES = ("v_flow", "v_flow_back", "v_ramp_up", "v_ramp_down", "v_reserve", "v_online_linear",
                      "v_online_integer", "v_startup_linear", "v_startup_integer", "v_shutdown_linear",
                      "v_shutdown_integer")


def _zero_capacity_cells(sol: Any, flex_data: Any) -> "Any":
    """``[p, d]`` (Utf8): the processes without capacity in a period of the solve of *sol*.  The capacity
    (``process_outputs.read_parameters.entity_capacity_long``: existing + invested − retired + extended) is 0 within
    its floor: |unit size| × the thresholds of the process's investment and retirement decisions
    (``_solver_noise.CAPACITY_FAMILIES``) summed over the solve's periods up to that period (the capacity in
    service sums them), as the results' ``capacity_floor`` builds it."""
    import polars as pl

    from flextool.process_outputs._solver_noise import CAPACITY_FAMILIES
    from flextool.process_outputs.read_parameters import entity_capacity_long

    capacity = entity_capacity_long(flex_data, sol)
    if capacity.height == 0:
        return capacity.select(p="e", d="d").clear()
    decisions = sum(family_threshold(sol, name) for name in CAPACITY_FAMILIES["process"])
    if decisions > 0.0:
        unitsize = getattr(flex_data, "p_unitsize", None)
        sizes = (unitsize.frame.select(e=pl.col("p").cast(pl.Utf8), size=pl.col("value").abs())
                 if unitsize is not None else pl.DataFrame(schema={"e": pl.Utf8, "size": pl.Float64}))
        periods = flex_data.p_period_share.frame["d"].cast(pl.Utf8).to_list()
        rank = pl.DataFrame({"d": periods, "rank": list(range(1, len(periods) + 1))},
                            schema={"d": pl.Utf8, "rank": pl.Float64})
        # An entity without a unit size (a storage node) or outside the solve's periods keeps floor 0.
        capacity = (capacity.join(sizes, on="e", how="left").join(rank, on="d", how="left")
                    .with_columns(floor=(pl.col("size") * pl.col("rank") * decisions).fill_null(0.0)))
    else:
        capacity = capacity.with_columns(floor=pl.lit(0.0))
    return capacity.filter(pl.col("total").abs() <= pl.col("floor")).select(p="e", d="d")


def zero_capacity_operation(sol: Any, flex_data: Any, *, solve_name: str = "",
                            logger: logging.Logger | None = None) -> int:
    """In place on ``sol.col_value`` (snapped by :func:`snap_solution`): the :data:`OPERATION_FAMILIES` columns
    of a process are 0 in a period where its capacity is 0 (:func:`_zero_capacity_cells`).  ``flow ≤ capacity``
    leaves them nothing but solver noise there, which an interior-point solution without crossover can hold above
    its noise floor (dual-degenerate columns, reduced cost ≈ 0).  Applied with the snap, so the results, the
    values handed to the next solve (units online, start-ups, the ramp's last flow) and the engine reports agree.
    Returns the number of columns set to 0."""
    import polars as pl

    if sol is None or flex_data is None or getattr(sol, "col_value", None) is None:
        return 0
    families = [name for name in OPERATION_FAMILIES
                if name in getattr(sol, "_vars", {}) and sol._vars[name].frame.height > 0]
    if not families or getattr(flex_data, "p_period_share", None) is None:
        return 0
    cells = _zero_capacity_cells(sol, flex_data)
    if cells.height == 0:
        return 0
    x = np.asarray(sol.col_value, dtype=np.float64)
    changed = 0
    for name in families:
        var = sol._vars[name]
        frame = var.frame
        rows = (frame.select(pl.col("p").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), "col_id")
                .with_row_index("__row")
                .join(cells, on=["p", "d"], how="semi"))
        if rows.height == 0:
            continue
        index = rows["__row"].to_numpy()
        ids = rows["col_id"].to_numpy()
        # Only where 0 is within the column's bounds (it always is for a column of a process without capacity).
        lower = np.broadcast_to(np.asarray(var.col_lower(), dtype=np.float64), (frame.height,))[index]
        upper = np.broadcast_to(np.asarray(var.col_upper(), dtype=np.float64), (frame.height,))[index]
        ids = ids[(lower <= 0.0) & (upper >= 0.0) & (x[ids] != 0.0)]
        x[ids] = 0.0
        changed += int(ids.shape[0])
    if changed:
        sol.col_value = x
        (logger or _logger).debug("%s: %d values of processes without capacity in their period set to exactly 0",
                                  solve_name or "solve", changed)
    return changed


def restore_fixed_shares(sol: Any, flex_data: Any) -> None:
    """In place on ``sol.col_value`` (snapped by :func:`snap_solution`): the flows and reserves of a unit at the nodes of a ``fixed_flow_share`` are their share of what it gives at
    the node with the largest one, as the rows ``fixed_flow_share`` and ``fixed_reserve_share`` say.  At a node with a small share they can be within the noise and 0; many such
    nodes together would then miss in a sum over the nodes, such as the reserve requirement."""
    import polars as pl

    from flextool.engine.model._fixed_shares import link_shares, node_shares

    if sol is None or flex_data is None or getattr(sol, "col_value", None) is None or (arcs := node_shares(flex_data)) is None:
        return
    x = np.array(sol.col_value, dtype=np.float64)
    for name, keys, shares, group in (("v_flow", ["p", "source", "sink"], arcs.drop("n"), ["p", "out"]), ("v_reserve", ["p", "n"], link_shares(flex_data), ["p", "out", "r", "ud"])):
        var = getattr(sol, "_vars", {}).get(name)
        if var is None or var.frame.height == 0:
            continue
        labels = [c for c in var.frame.columns if c != "col_id"]
        rows = var.frame.select(*(pl.col(c).cast(pl.Utf8) for c in labels), "col_id").join(shares, on=keys, how="inner").sort("share", "col_id", descending=[True, False])
        rows = rows.with_columns(pl.col("share", "col_id").first().over(*group, "d", "t").name.suffix("_most")).filter(pl.col("share_most") > 0.0)
        x[rows["col_id"].to_numpy()] = x[rows["col_id_most"].to_numpy()] * (rows["share"] / rows["share_most"]).to_numpy()
    sol.col_value = x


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
    "OPERATION_FAMILIES",
    "UNKNOWN_TOLERANCE",
    "VERTEX_K",
    "family_threshold",
    "merge_floors",
    "snap_frames",
    "snap_solution",
    "snapped_values",
    "solve_method",
    "zero_capacity_operation",
]
