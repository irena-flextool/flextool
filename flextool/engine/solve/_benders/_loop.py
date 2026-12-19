""":func:`solve_benders`: the driver, the Benders loop around the polar-high coordinator
(:func:`_solve_benders_inner`), the go/no-go pin diagnostic and :class:`BendersResult`.

Part of :mod:`flextool.engine.solve._benders` (see the package docstring)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np
import polars as pl

from polar_high import Problem, WarmProblem
from polar_high.benders import (
    BendersBoundInvalid,
    BendersLoopOptions,
    BendersStalled,
    SubproblemHandle,
    SubproblemNotOptimal,
    SubproblemResult,
    evaluate_at_point,
    solve_benders_loop,
)
import polar_high.decomposition as _ph_decomposition

if TYPE_CHECKING:
    from flextool.engine.output._solution_noise import NoiseFloors

from flextool.engine.solve import _region_filter
from flextool.run_options import RunOptions
from flextool.engine import build_flextool as _build_flextool
from flextool.engine.input._axis_enums import (
    get_global_axis_enums,
    reset_global_axis_enums,
    set_global_axis_enums,
)
from flextool.engine.autoscale import Layer2Plan, ScalingConfig, resolve_scaling_config, unscale_solution
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.solve import _objective_options
from flextool.engine.preprocess._stochastic_detect import (
    is_genuinely_stochastic as _is_genuinely_stochastic,
)
from flextool.engine.preprocess.flex_data import FlexData
from flextool.engine.solve._benders._options import (
    _BENDERS_TRUST_REGION_RADIUS_ENV,
    _logger,
    _resolve_benders_cut_compact_at,
    _resolve_benders_cut_policy,
    _resolve_benders_cut_window,
    _resolve_benders_in_out_weight,
    _resolve_benders_max_stall,
    _resolve_benders_region_duals,
    _resolve_benders_trust_region_radius,
    _resolve_benders_workers,
    _silence_if_quiet,
)
from flextool.engine.solve._benders._coupling import _ArcMaster, _build_arcs, _reverse_cols
from flextool.engine.solve._benders._diagnostics import (
    _assert_finite_boundary_penalties,
    _benders_failure_message,
    _raise_bound_invalid,
    _raise_stalled,
)
from flextool.engine.solve._benders._regions import _Region, _apply_region_autoscale, _assemble_benders_invest_vars
from flextool.engine.solve._benders._master import _BendersMaster, _master_autarky_cost


# polar-high >= 3.10.0 re-pins HiGHS' process-global scheduler before a warm re-solve with a thread count, so
# the Benders master can keep the user's threads while the region pass runs single-threaded in parallel.
_WARM_REPINS_SCHEDULER = hasattr(WarmProblem, "_repin_scheduler")
# polar-high >= 3.10.0 scores the in-out upper bound at one consistent point; older versions can report an
# upper bound below the optimum with in-out stabilisation (FlexTool item 114).
_IN_OUT_UB_FIXED = hasattr(_ph_decomposition, "consistent_separation_points")


# Relative band that separates benign numerical noise from a GENUINE invalid-
# bound bug on the lower-bound self-checks (LB monotonicity, LB ≤ best-UB
# sandwich).  A drop/overshoot smaller than this (and smaller than the
# convergence tolerance — a difference below ``tol`` cannot change the answer
# beyond tolerance) is recovered fail-safe: the loop keeps its best feasible
# incumbent instead of aborting the whole run.  A larger anomaly hard-fails,
# since that is the Lagrangian-style invalid-lower-bound pathology this scheme
# exists to catch.
_LB_GROSS_SLACK = 1e-3


# A large-NEGATIVE finite floor on each recourse var ``η_r``.  A truly free
# (lower=-inf) η leaves the cut-less master UNBOUNDED; an unbounded HiGHS solve
# then corrupts the warm basis so the first appended cut row triggers a
# kSolveError.  The floor must be a PROVABLY valid global under-estimate so it
# never cuts off the optimum (the spec's point-2 warning: FlexTool region costs
# can be negative via commodity-sell / storage-revenue, so a blind 0 is unsafe).
#
# The floor is derived per-run from the bootstrap (autarkic, f̄=0) region costs:
# ``eta_floor = -_ETA_FLOOR_MULT · max_r |cost_r^autarky|`` (sized by the
# coordinator's bootstrap pass — ``BendersLoopOptions.eta_floor_mult`` carries
# this constant), computed in the SAME (scaled) space the master objective
# lives in.  Validity: at the optimum ``η_r = cost_r(f̄*)``, the
# region's recourse cost at the optimal trade schedule.  ``cost_r^autarky``
# (zero import) is the no-trade reference; trade only relaxes a region's balance
# (a free injection it may ignore within finite slack), so the minimum
# achievable ``cost_r`` is bounded below by ``-(region sell-revenue capacity)``,
# a finite quantity no larger in magnitude than a small multiple of the autarkic
# cost for these models.  ``-1.1·max|cost^autarky|`` therefore sits BELOW any
# achievable ``cost_r`` (with margin) and can never cut off the optimum, while
# being ~90× tighter than the old ``-100·max|cost|``: that narrows the
# floor/cut-coef dynamic range (the over-wide range, e.g. 1e11 vs O(1e9) cut
# coefs, is what drove the Phase-3c "Optimal→Unknown" warning on the warm
# post-append re-solve).  The runtime ``LB ≤ best_UB`` sandwich guard is the
# safety net confirming the floor never produced an invalid bound.
_ETA_FLOOR_MULT = 1.1


@dataclass
class BendersResult:
    """Outcome of :func:`solve_benders`."""

    converged: bool
    iterations: int
    total_objective: float  # best (min) UB = the recovered optimum
    lower_bound: float
    upper_bound: float
    gap: float
    region_costs: dict[str, float]  # cost_r at the incumbent f̄
    # Recovered master decisions at the incumbent.
    invest: dict[str, float]  # connection -> normalised invested capacity C
    # arc-key -> polars frame (p, source, sink, d, t, value) of the trade flow.
    trade_flow: dict[tuple, pl.DataFrame] = field(default_factory=dict)
    # Whole-system, owner-de-duplicated invest/divest decision frames for the
    # TIER-1 invest->dispatch handoff.  Keys are a subset of
    # ``_INVEST_VAR_NAMES``; each value is a long-form frame whose columns
    # match ``polar_high.Solution.value(name)`` exactly (the Var's dims, e.g.
    # ``(entity_col, "d")`` or ``(entity_col, "cohort", "d")``, then
    # ``"value"``), so a downstream ``SnapshotSolution`` can expose them to
    # ``build_handoff_from_solution``.  UNION of region in-region invest +
    # master trade-connection invest.  Empty dict when the model has no
    # investment.
    invest_solution_vars: dict[str, pl.DataFrame] = field(default_factory=dict)
    # The noise floors of the solves that gave ``invest_solution_vars`` at the incumbent (master and regions,
    # ``output._solution_noise.merge_floors``): the investment-only results (``--benders-final-solve off``) snap
    # their derived capacities within them.  ``None`` without an incumbent.
    invest_noise_floors: "NoiseFloors | None" = None
    # Convergence contract, carried so callers (the CLI exit-code scan) can
    # report a NON-convergence — a feasible incumbent whose ``gap`` never fell
    # to ``tol`` within ``max_iters`` — as a loud warning distinct from a
    # genuine infeasible / unbounded LP.  ``tol`` is the relative-gap target;
    # ``max_iters`` the iteration cap that was in force.
    tol: float = 0.0
    max_iters: int = 0


# ---------------------------------------------------------------------------
# Driver.
# ---------------------------------------------------------------------------


def solve_benders(
    data: FlexData,
    regions: list[str],
    *,
    max_iters: int = 20,
    tol: float = 1e-4,
    monolith_objective: float | None = None,
    build_problem=None,
    master: str = "flextool",
    scale_the_objective: float = 1.0,
    in_out_weight: float = 0.0,
    progress_callback: Callable[[dict], None] | None = None,
    subsolve_callback: Callable[[dict], None] | None = None,
    workers: int | None = None,
    run_options: RunOptions | None = None,
    solver_options: dict | None = None,
    scaling_config: ScalingConfig | None = None,
    solve_name: str | None = None,
) -> BendersResult:
    """Run the multi-cut Benders loop on the regional decomposition of
    ``data``.

    Parameters
    ----------
    data
        The undecomposed :class:`FlexData`.
    regions
        Region names (the group entities the splitter partitions on).
    max_iters
        Iteration cap.
    tol
        Relative gap tolerance ``(best_UB − LB)/|best_UB|`` for convergence.
    monolith_objective
        If given (not ``None``), the loop asserts ``LB ≤ M·(1+1e-9)`` every
        iteration (an OPTIONAL test-time valid-lower-bound check against a
        known monolith optimum).  Pass ``None`` (the at-scale driver does) to
        skip it when no trustworthy/up-to-date M is available — the ALWAYS-ON
        ``LB ≤ best_UB`` sandwich guard is the monolith-free invalid-bound
        detector and needs no M.  ``M`` is interpreted in REAL units (same as
        the returned ``total_objective``/bounds), regardless of
        ``scale_the_objective``.
    build_problem
        Region builder.  Defaults to :func:`build_flextool` with the loop's
        ``scale_the_objective`` applied (so the regions build at the SAME
        scale as the master).  A custom builder is used as-is.
    master
        Master construction path: ``"flextool"`` (default, Phase 3a) builds
        the trade layer via ``build_flextool`` over the network-only reduced
        FlexData; ``"hand"`` (Phase 2) hand-builds it.  See
        :class:`_BendersMaster`.
    scale_the_objective
        Objective scale ``s`` applied to BOTH the master and the region
        subproblems (the solve's ``scale_the_objective``; ``s=1e-6`` for the
        real H2_trade solve, ``s=1.0`` for the small fixtures).  Because the
        cut coefficients are region OBJECTIVE duals, scaling both objectives by
        the same ``s`` scales the cuts consistently — an exact monotone
        re-expression that preserves cut validity and conditions the master LP
        (curing the at-scale warm-resolve kUnknown).  The loop's internal LB/UB
        arithmetic runs in scaled space; the returned ``total_objective``,
        ``lower_bound`` and ``upper_bound`` are UNSCALED back to real units
        (``÷s``).  ``s=1.0`` ⇒ byte-identical to the un-scaled path.
    in_out_weight
        The per-solve DB value of ``solve.benders_in_out_weight`` (the
        in-out separation weight ``λ``; default ``0.0`` = OFF = exact
        Benders, byte-identical).  Passed through to
        :func:`_resolve_benders_in_out_weight`, where the machine-local
        ``FLEXTOOL_BENDERS_IN_OUT_WEIGHT`` (from *run_options*) — when set and
        valid — overrides it.
    progress_callback
        Optional ``Callable[[dict], None]`` invoked ONCE per outer Benders
        iteration (after that iteration's master + region solves), so a
        caller (e.g. the orchestrator) can stream live per-iter lines.  The
        dict carries at least ``iter`` (1-based), ``lower_bound``,
        ``upper_bound`` (this iter's UB), ``best_upper_bound``, ``gap``,
        ``converged`` (bool), and ``region_costs`` — all bounds/costs in
        REAL units (÷s), matching the returned :class:`BendersResult`.
        No-op when ``None``; the loop behaviour is byte-identical when
        omitted.
    workers
        Worker-thread count for the per-iteration region recourse pass (the
        N independent region subproblem solves).  ``None`` (default)
        auto-resolves to ``min(n_regions, cpu_count - 1)``; ``<= 1`` (or a
        single region) keeps the fully-sequential path.  ``None`` also lets the
        run's ``--benders-workers`` / ``FLEXTOOL_BENDERS_WORKERS`` set it.
        The region solves are independent (each region owns its own HiGHS
        handle) and each solves single-threaded, so the parallel result is
        DETERMINISTIC — bit-identical ``(cost_r, cut slopes)`` and therefore
        identical LB/UB/iteration-count to ``workers=1`` (see the
        determinism gate test).
    run_options
        The run's resolved operator options (the cascade passes them);
        ``None`` (a direct call) resolves ``benders_workers`` and
        ``benders_in_out_weight`` from the environment.
    solver_options
        The solve's resolved user HiGHS options (``solver_config/highs.opt``
        < ``solve.solver_mip_gap`` < ``solver_arguments`` < CLI flags; no
        engine baseline).  Merged into the master and every region Problem
        before the region autoscale and the Benders pins (``run_crossover``,
        the ``interior`` IPM settings, log silencing), which stay on top.
        While the region pass runs on more than one worker, ``threads`` /
        ``parallel`` reach the master only: the regions stay single-threaded
        so the parallel pass stays deterministic.  A time limit applies to
        each sub-solve, not to the whole decomposition.  An objective target
        or bound (``objective_target`` / ``objective_bound``) is a
        :class:`FlexToolConfigError`; an absolute gap (``mip_abs_gap``, in
        unscaled currency) is scaled for each Problem.  ``None`` = HiGHS
        defaults (tests).
    scaling_config
        The solve's autoscaler config (the run's ``--scaling`` /
        ``FLEXTOOL_SCALING`` over the solve's ``solve.scaling``), applied to
        every region subproblem.  ``None`` resolves it from the environment
        (:func:`resolve_scaling_config`), the form of a direct call.
    solve_name
        The solve's name, used by the scaling guard's messages (each region
        subproblem is judged after its Layer 3, ``--scaling-guard`` from
        ``run_options``; an error stops the loop before any region solves).
        ``None`` names it ``benders``.

    Returns
    -------
    BendersResult
    """
    # A whole-model objective target / bound is meaningless on the master or a region (the cascade checks it
    # first, naming the option layers; this guards a direct call).
    _objective_options.check_benders_options(solver_options, solve_name=None)
    # Slice C Guard 2 (defensive): a caller reaching solve_benders while
    # bypassing _run_benders_solve (the primary guard site) still fails
    # loudly on a stochastic model.  Same shared detector on the master
    # ``data``.  Benders x stochastics is not supported (recourse plan §4).
    if _is_genuinely_stochastic(data):
        raise FlexToolConfigError(
            "solve_benders called on a stochastic model "
            "(period__branch has non-realized branch periods with active "
            "time); Benders x stochastics is not supported "
            "(recourse plan §4)."
        )

    if build_problem is None:
        def build_problem(pb, d):
            _build_flextool(pb, d, scale_the_objective=scale_the_objective, solve_name=solve_name)

    _data_enums = getattr(data, "_axis_enums", None)
    _enums_token = None
    if _data_enums is not None and _data_enums != get_global_axis_enums():
        _enums_token = set_global_axis_enums(_data_enums)
    try:
        return _solve_benders_inner(
            data, regions, max_iters=max_iters, tol=tol,
            monolith_objective=monolith_objective, build_problem=build_problem,
            master=master, obj_scale=scale_the_objective,
            in_out_weight=in_out_weight,
            progress_callback=progress_callback,
            subsolve_callback=subsolve_callback, workers=workers,
            run_options=run_options,
            solver_options=solver_options, scaling_config=scaling_config,
            solve_name=solve_name,
        )
    finally:
        if _enums_token is not None:
            reset_global_axis_enums(_enums_token)


_BENDERS_PIN_DIAGNOSTIC_ENV = "FLEXTOOL_BENDERS_PIN_DIAGNOSTIC"
_BENDERS_PIN_MONOLITH_OBJ_ENV = "FLEXTOOL_BENDERS_PIN_MONOLITH_OBJ"
_BENDERS_PIN_BLOWUP_MULT_ENV = "FLEXTOOL_BENDERS_PIN_BLOWUP_MULT"
# Exactness band for the pin diagnostic's check (a): |Σcost − monolith| /
# monolith must be within this to call the decomposition "exact at the
# optimum".
_BENDERS_PIN_EXACT_BAND = 1e-2


def _maybe_run_pin_diagnostic(
    *, master, sub_adapters, arcs, f_bar,
    obj_scale: float, inv_s: float, eff_workers: int,
) -> "BendersResult | None":
    """The reusable go/no-go pin diagnostic (handoff §3).

    Gated ENTIRELY by the ``FLEXTOOL_BENDERS_PIN_DIAGNOSTIC`` env var (a path
    to a point file); UNSET ⇒ returns ``None`` and the caller runs the normal
    loop, byte-identical to today.  When set, it does NOT run the Benders loop
    — it evaluates the decomposed system ONCE at the pinned point and returns a
    :class:`BendersResult` carrying the diagnostic totals.

    The point file is a parquet with columns ``(p, source, sink, d, t,
    value)`` — the monolith's optimal flows on the coupling connections, keyed
    by the SAME ``(p, source, sink, d, t)`` identity each arc's ``dim_tuples``
    carry.  We map those onto the master coupling col-ids via
    ``zip(a.dim_tuples, a.f_col_ids)`` (the col-id ↔ (connection, source,
    sink, d, t) map), build the full coupling point over every arc f col-id
    (missing cells default to 0 and are counted), then:

      1. evaluate at ZERO coupling (``f_bar``) → per-region stand-alone
         reference cost;
      2. evaluate at the monolith point → per-region cost + master native
         cost, with each region flagged "blew up" iff it exceeds
         ``blowup_mult × stand-alone``.

    Verdict (handoff §3): (b) NO region blew up ⇒ the decomposition
    reproduces the monolith at its optimum with bounded recourse ⇒ **GO**;
    any region blew up ⇒ **STRUCTURAL**.  Check (a) — ``Σ region cost +
    master native ≈ monolith`` — is a corroborating exactness re-proof,
    printed when the monolith objective is supplied via
    ``FLEXTOOL_BENDERS_PIN_MONOLITH_OBJ`` (real units).
    """
    point_path = os.environ.get(_BENDERS_PIN_DIAGNOSTIC_ENV)
    if not point_path:
        return None
    back = sorted({a.conn for a in arcs if a.var != "v_flow"})
    if back:
        # The point file has one (p, source, sink, d, t) flow per arc: it cannot hold a one-variable
        # connection's reverse flow (v_flow_back) apart from its forward flow.
        raise FlexToolConfigError(
            f"Benders pin diagnostic ({_BENDERS_PIN_DIAGNOSTIC_ENV}): one-variable connection(s) between regions "
            f"are not supported: {', '.join(back)}.  Unset {_BENDERS_PIN_DIAGNOSTIC_ENV}.")

    blowup_mult = float(os.environ.get(_BENDERS_PIN_BLOWUP_MULT_ENV, "100"))
    mono_env = os.environ.get(_BENDERS_PIN_MONOLITH_OBJ_ENV)
    monolith_real = float(mono_env) if mono_env else None

    def _emit(line: str) -> None:
        print(line, flush=True)

    _emit(
        f"[benders pin-diagnostic] loading monolith handover flows from "
        f"{point_path!r}"
    )
    pts = pl.read_parquet(point_path)
    # Lookup keyed by the arc's (p, source, sink, d, t) identity.
    lookup: dict[tuple, float] = {
        (r["p"], r["source"], r["sink"], r["d"], r["t"]): float(r["value"])
        for r in pts.iter_rows(named=True)
    }
    # Build the full coupling point over EVERY arc f col-id; missing cells
    # default to 0 (the monolith carried no flow there) and are counted.
    point: dict[int, float] = {}
    n_cells = 0
    n_missing = 0
    for a in arcs:
        for dt, cid in zip(a.dim_tuples, a.f_col_ids):
            n_cells += 1
            v = lookup.get(tuple(dt))
            if v is None:
                n_missing += 1
                v = 0.0
            point[int(cid)] = v
    _emit(
        f"[benders pin-diagnostic] mapped {n_cells} coupling cell(s) onto "
        f"master col-ids ({n_missing} not present in the monolith flows → "
        f"pinned to 0)"
    )

    # (1) stand-alone reference at zero coupling; (2) the monolith point.
    ref = evaluate_at_point(
        master, sub_adapters, dict(f_bar), workers=eff_workers,
    )
    res = evaluate_at_point(
        master, sub_adapters, point,
        reference_costs=ref.sub_costs, blowup_mult=blowup_mult,
        workers=eff_workers,
    )

    # Report in REAL units (÷ obj_scale).
    total_real = res.total_cost * inv_s
    master_real = (
        res.master_native_cost * inv_s
        if res.master_native_cost is not None else None
    )
    _emit("[benders pin-diagnostic] === region + master breakdown "
          "(monolith optimal handover flows pinned) ===")
    for name in sorted(res.sub_costs):
        cost_real = res.sub_costs[name] * inv_s
        ref_real = ref.sub_costs.get(name, 0.0) * inv_s
        ratio = (
            abs(res.sub_costs[name]) / abs(ref.sub_costs[name])
            if ref.sub_costs.get(name) else float("inf")
        )
        flag = "BLEW UP" if res.blew_up.get(name) else "ok"
        _emit(
            f"[benders pin-diagnostic]   region {name!r}: cost={cost_real:.6e} "
            f"(stand-alone={ref_real:.6e}, ratio={ratio:.3g}×) [{flag}]"
        )
    if master_real is not None:
        _emit(
            f"[benders pin-diagnostic]   master native cost = {master_real:.6e}"
        )
    _emit(
        f"[benders pin-diagnostic]   TOTAL (Σ region + master native) = "
        f"{total_real:.6e}"
    )

    any_blew_up = any(res.blew_up.values())
    # (a) exactness re-proof (corroborating).
    if monolith_real is not None:
        rel = abs(total_real - monolith_real) / max(1.0, abs(monolith_real))
        exact_ok = rel <= _BENDERS_PIN_EXACT_BAND
        _emit(
            f"[benders pin-diagnostic]   (a) exactness: total {total_real:.6e} "
            f"vs monolith {monolith_real:.6e} → rel diff {rel:.3e} "
            f"({'MATCH' if exact_ok else 'MISMATCH'} at band "
            f"{_BENDERS_PIN_EXACT_BAND:g})"
        )
    else:
        exact_ok = None
        _emit(
            "[benders pin-diagnostic]   (a) exactness: monolith objective not "
            f"supplied ({_BENDERS_PIN_MONOLITH_OBJ_ENV} unset) — skipping the "
            "re-proof; (b) is the decisive check"
        )
    # (b) the decisive structural check.
    _emit(
        f"[benders pin-diagnostic]   (b) recourse: "
        f"{'a region HIT its penalty (blew up)' if any_blew_up else 'no region hit its penalty'}"
    )

    verdict = "STRUCTURAL" if any_blew_up else "GO"
    if verdict == "GO":
        _emit(
            "[benders pin-diagnostic] VERDICT: GO — the decomposed system "
            "reproduces the monolith at its optimal handover flows with "
            "bounded recourse; the stall is stabilization/volume, not "
            "structural."
        )
        if exact_ok is False:
            _emit(
                "[benders pin-diagnostic]   NOTE: (b) holds but (a) mismatched "
                "— check the point mapping / objective scale before trusting "
                "the exactness re-proof."
            )
    else:
        blown = sorted(n for n, b in res.blew_up.items() if b)
        _emit(
            "[benders pin-diagnostic] VERDICT: STRUCTURAL — region(s) "
            f"{blown} cannot reproduce the monolith even at the optimal "
            "handover flows (hit penalty/slack). Rank 1/2 will NOT save it; "
            "re-open the partition. STOP and surface this."
        )

    return BendersResult(
        converged=(verdict == "GO"),
        iterations=0,
        total_objective=total_real,
        lower_bound=total_real,
        upper_bound=total_real,
        gap=0.0,
        region_costs={n: c * inv_s for n, c in res.sub_costs.items()},
        invest={},
    )


def _solve_benders_inner(data, regions, *, max_iters, tol, monolith_objective,
                         build_problem, master="flextool",
                         obj_scale: float = 1.0,
                         in_out_weight: float = 0.0,
                         progress_callback=None, subsolve_callback=None,
                         workers=None, run_options: RunOptions | None = None,
                         solver_options=None,
                         scaling_config: ScalingConfig | None = None,
                         solve_name: str | None = None) -> BendersResult:
    # --- master-hosted node set (plan §3 membership rule): every balance/
    # state node in NO region group is hosted natively in the MASTER.
    # Empty on every all-nodes-grouped model ⇒ every branch below keyed on
    # it takes today's exact path (byte-parity gate).  Logged LOUDLY here
    # (and _emit-announced by ``_run_benders_solve``, since the cascade pins
    # per-solve loggers to ERROR): an unexpectedly non-empty set on a chain
    # that groups everything is the R10 tripwire — a silently re-partitioned
    # node (replicate → master-hosted) must never go unannounced.
    region_membership = _region_filter.load_region_membership(data, regions)
    master_hosted = frozenset(
        _region_filter.compute_master_hosted_nodes(data, region_membership)
    )
    if master_hosted:
        _logger.info(
            "Benders: %d master-hosted node(s) — balance/state nodes in no "
            "region group, hosted natively in the master: %s",
            len(master_hosted), sorted(master_hosted),
        )
    # Units whose nodes are on more than one side (two regions, or a region and the master): the master holds
    # them whole, and their arcs at region nodes are region↔master couplings.
    in_master = _region_filter.master_units(
        data, {r: m["nodes"] for r, m in region_membership.items()}, master_hosted)

    # --- split with the cross-region half-flows UNCAPPED so the master pin is
    # feasible (Phase-2 splitter Benders mode).
    splits = _region_filter.split(
        data, regions=regions, region_membership=region_membership,
        benders_uncap_cross_region=True,
        master_hosted_nodes=master_hosted,
    )
    # A region↔master boundary connection may join nodes of different time resolutions: a cross-region arc keeps
    # the solve's steps in every region and in the master (only a region's own coarse processes take a coarse
    # step, _region_filter._region_data._build_region_data) and a coarse node sums its fine flows
    # (nodeBalanceCoarse_eq), so the pinned half-flows describe the same physical flow on both sides.
    region_duals = _resolve_benders_region_duals()
    subproblems = [Problem() for _ in splits]
    # Full autoscale (Layer-2 per-type rescale + Layer-3 HiGHS-native top-up)
    # per region, aligned to ``splits``/``subproblems`` order.  Applied here —
    # after ``build_problem`` populates the FlexTool families and BEFORE
    # ``WarmProblem`` bakes the scaled bounds/coeffs into the canonical matrix —
    # so each region conditions like the (autoscaled) monolith instead of
    # grinding on raw 1e6-penalty columns.  Layer 3's ``simplex_scale_strategy``
    # is set via ``set_solver_option`` (which MERGES), so it composes with the
    # ``run_crossover`` pin below.  Only the Layer-2 plan is kept (to scale the
    # pins / unscale the solution); Layer 3 is HiGHS-internal and transparent to
    # the cut math.  The cascade passes the solve's resolved ``scaling_config``;
    # a direct call (``None``) resolves it from the environment.
    _scale_cfg = scaling_config if scaling_config is not None else resolve_scaling_config(None)
    # ``_resolve_benders_workers`` applies the machine-local env override and clamps to ``[1, n]`` (one region
    # per split).  Resolved before the region build: with more than one worker the region subproblems keep
    # HiGHS single-threaded (no user ``threads`` / ``parallel``) so the parallel pass stays deterministic.
    eff_workers = _resolve_benders_workers(len(splits), workers, run_options)
    region_options = dict(solver_options) if solver_options else {}
    master_options = dict(solver_options) if solver_options else {}
    thread_keys = {"threads", "parallel"} & set(region_options)
    if eff_workers > 1 and thread_keys and not _WARM_REPINS_SCHEDULER:
        # The region pass re-pins HiGHS' process-global scheduler to one thread; a polar-high without the
        # warm re-solve re-pin (< 3.10.0) then rejects the master's thread count on its next solve.
        _logger.info(
            "Benders: the region subproblems run on %d workers; this polar-high cannot re-pin HiGHS' thread "
            "scheduler between solves, so the HiGHS threads / parallel options (%s) are not used (polar-high "
            ">= 3.10.0 applies them to the master)",
            eff_workers, ", ".join(f"{k}={region_options[k]}" for k in sorted(thread_keys)),
        )
        master_options.pop("threads", None)
        master_options.pop("parallel", None)
    if eff_workers > 1 and thread_keys:
        _logger.info(
            "Benders: the region subproblems run on %d workers and stay single-threaded; the HiGHS threads / "
            "parallel options (%s) apply to the master only",
            eff_workers, ", ".join(f"{k}={region_options[k]}" for k in ("threads", "parallel")
                                   if k in region_options),
        )
        region_options.pop("threads", None)
        region_options.pop("parallel", None)
    region_plans: list[Layer2Plan | None] = []
    for s, pb in zip(splits, subproblems):
        build_problem(pb, s.data)
        # The solve's user options, merged (set_solver_option) under the region autoscale and the pins below.
        for key, value in region_options.items():
            pb.set_solver_option(key, value)
        region_plans.append(_apply_region_autoscale(
            pb, _scale_cfg, s.region,
            guard={"solve_name": solve_name or "benders", "run_options": run_options},
        ))
        # PIN ``run_crossover=on`` on every region subproblem.  The Benders cut
        # slope is the reduced cost of the pinned boundary-flow column, which is
        # only a well-defined *basic* dual when the solve ends on a simplex basis.
        # Warm re-solves already run dual simplex and HiGHS' default is
        # crossover-on — but if a region grows large enough that ``solver=choose``
        # picks interior-point, crossover-OFF would return drifting interior duals
        # and non-reproducible, ill-conditioned cut slopes.  Pinning it guarantees
        # basic cut duals regardless of size or a future HiGHS default change.  Set
        # AFTER ``build_problem`` and via ``set_solver_option`` (which MERGES) so
        # the autoscaler's options (user_bound_scale / simplex_scale_strategy /
        # presolve) are preserved; ``WarmProblem`` reads this dict on its cold
        # build and the option persists across warm re-solves.  ``on`` is already
        # the HiGHS default, so this is byte-identical today — it is regression-
        # proofing, not a numerics change.
        # EXPERIMENTAL override (env, default OFF): ``interior`` swaps the pin
        # for barrier-without-crossover so cut slopes come from a central dual
        # of the (possibly flat) optimal face — see _BENDERS_REGION_DUALS_ENV.
        if region_duals == "interior":
            pb.set_solver_option("solver", "ipm")
            pb.set_solver_option("run_crossover", "off")
            # ``ipm_optimality_tolerance`` is the barrier's primal-dual gap
            # target.  1e-9 is NOT an over-tight fantasy for crossover-off:
            # measured on this fixture, barrier reaches a gap of ~1e-12 on
            # essentially every pinned region solve and certifies kOptimal.
            # It is kept tight on purpose — a central dual is only as good as
            # the gap it was read at.  What actually crashed iter-N was a
            # DIFFERENT failure mode: on a rare pinned instance barrier
            # NUMERICALLY STALLS (kUnknown at a real ~3% primal-dual gap /
            # complementarity ~1e2), and no tolerance value changes that
            # (identical stall at 1e-9…1e-5).  That case is handled at the
            # solve site by a crossover fallback (see ``_pin_and_solve``),
            # which recovers a valid *basic* dual instead of crashing.
            pb.set_solver_option("ipm_optimality_tolerance", 1e-9)
        else:
            pb.set_solver_option("run_crossover", "on")
    warm = [WarmProblem(p) for p in subproblems]
    # Silence each region's per-solve HiGHS log by default (output_flag
    # persists across the cold build below and every warm parallel re-solve).
    for w in warm:
        _silence_if_quiet(w)
    # Initial build of every region (fix_cols / col_dual need a built model).
    for w in warm:
        w.solve()

    arcs = _build_arcs(splits, warm, master_hosted_nodes=master_hosted, master_units=in_master)
    if not arcs:
        raise RuntimeError(
            "Benders: no cross-region coupling arcs found — nothing to "
            "decompose"
        )

    # Boundary-node penalty finiteness precondition (optimality-cuts-only) —
    # extended (F9) to master-hosted balance nodes, which must carry BOTH
    # penalty params PRESENT and finite so the master's balance can always
    # be met with slack (incl. the D-c autarky pin below).
    _assert_finite_boundary_penalties(
        data, arcs, master_hosted_nodes=master_hosted
    )

    region_idx = {s.region: i for i, s in enumerate(splits)}

    # NOTE: ``_build_arcs`` filled each arc's ``f_col_ids`` with zeros; the
    # master rewrites them to its live HiGHS f columns at build time.  The
    # region-meta below references the REGION pin columns (export/import
    # half-flows), which are already resolved, so it can be built before the
    # master; we wire the master f col-ids into the meta after the master build.
    regions_meta: list[_Region] = []
    for s in splits:
        w = warm[region_idx[s.region]]
        forward: list[tuple[_ArcMaster, np.ndarray, np.ndarray]] = []
        fwd_region_cols: set[int] = set()
        for a in arcs:
            if s.region == a.export_region:
                region_cols = a.export_pin_cols
            elif s.region == a.import_region:
                region_cols = a.import_pin_cols
            else:
                continue
            forward.append((a, region_cols, a.f_col_ids))  # f_col_ids: see below
            fwd_region_cols.update(int(c) for c in region_cols)
        all_hf_cols = _reverse_cols(s, w)
        reverse_cols = np.array(
            [int(c) for c in all_hf_cols if int(c) not in fwd_region_cols],
            dtype=np.int64,
        )
        regions_meta.append(
            _Region(
                name=s.region, wp=w, forward=forward, reverse_cols=reverse_cols,
                plan=region_plans[region_idx[s.region]],
            )
        )

    # Pre-resolve dim-tuples for fix_cols (by region var frame, aligned to the
    # region pin col order).
    pin_dim_cache: dict[int, list[tuple]] = {}

    def _region_dim_tuples(w: WarmProblem, col_ids: np.ndarray, var: str = "v_flow") -> list[tuple]:
        vf = w._p._vars[var]
        fr = vf.frame.filter(pl.col("col_id").is_in(col_ids))
        # Order by the given col_ids.
        order = {int(c): i for i, c in enumerate(col_ids)}
        fr = fr.with_columns(
            pl.col("col_id").replace_strict(order, default=-1).alias("__o")
        ).sort("__o")
        return [tuple(r) for r in fr.select(*vf.dims).iter_rows()]

    def _pin_and_solve(rm: _Region, f_bar_local: dict[int, float]):
        """Pin region ``rm``'s forward half-flows to ``f_bar_local`` (reverse to
        0) and solve; return (cost_r, {master_f_col: slope}, region Solution).

        The returned :class:`polar_high.Solution` carries the region's
        recovered primal (incl. its in-region ``v_invest_p``/``v_invest_n``),
        used to assemble the whole-system TIER-1 invest handoff at the
        incumbent."""
        w = rm.wp
        for a, region_cols, master_cols in rm.forward:
            vals = np.array(
                [f_bar_local[int(mc)] for mc in master_cols], dtype=np.float64
            )
            # ``f_bar_local`` is a PHYSICAL boundary flow in master space, but
            # when the region is Layer-2 scaled the built model lives in scaled
            # column coordinates (``x_scaled = col_factor·x``).  ``fix_cols`` →
            # ``changeColsBounds`` writes the bound verbatim, so pin the SCALED
            # value ``col_factor·f̄``.  ``plan.col_factors`` is the forward
            # factor indexed by dense col-id; ``region_cols`` are those col-ids
            # in the same order as ``vals``/``master_cols``.
            if rm.plan is not None:
                vals = vals * rm.plan.col_factors[region_cols]
            dt = pin_dim_cache.setdefault(
                id(region_cols), _region_dim_tuples(w, region_cols, a.var)
            )
            w.fix_cols(a.var, dt, vals)
        if rm.reverse_cols.size:
            dt_rev = pin_dim_cache.setdefault(
                id(rm.reverse_cols), _region_dim_tuples(w, rm.reverse_cols)
            )
            w.fix_cols(
                "v_flow", dt_rev, np.zeros(rm.reverse_cols.size, dtype=np.float64)
            )
        # ``retry_on_unknown=True`` mirrors the master's self-healing pattern
        # (see ``_BendersMaster.solve``): on any non-certified WARM status
        # (kUnknown/kSolveError off an ill-conditioned warm basis) drop the
        # basis and re-solve once cold, instead of crashing immediately.
        sol_r = w.solve(retry_on_unknown=True)
        if region_duals == "interior" and not sol_r.optimal:
            # EXPERIMENTAL interior mode only: barrier-without-crossover can
            # NUMERICALLY STALL on a particular pinned instance — HiGHS returns
            # kUnknown at a real ~1e-2 primal-dual gap (complementarity stuck at
            # ~1e2), and loosening ``ipm_optimality_tolerance`` does NOT rescue
            # it (the stall is identical from 1e-9 down to 1e-5).  Accepting that
            # interior point would feed a garbage (non-optimal) dual into the
            # cut.  Instead re-solve THIS region once with crossover ON: the
            # simplex/crossover phase drives the same LP to a certified kOptimal
            # basis and a valid *basic* cut dual.  The central-dual character of
            # the knob is preserved wherever barrier does converge; this is only
            # the recovery path for the instances where it cannot.  The default
            # (basic) path never reaches here — it already pins crossover ON.
            sol_r, _ = w.solve_with_fallback({"run_crossover": "on"})
        if not sol_r.optimal:
            # Domain-side not-optimal: raised HERE, inside the adapter's
            # ``solve_at`` — it never reaches the coordinator's own checks
            # (which propagate it untouched, in region index order).  The
            # structured ``SubproblemNotOptimal`` type (a RuntimeError) lets
            # callers catch it while the message keeps the exact FlexTool
            # prose.
            raise SubproblemNotOptimal(rm.name, message=_benders_failure_message(
                summary=(
                    f"Benders node-group subproblem for {rm.name!r} did not "
                    "solve to optimality."
                ),
                meaning=(
                    "A single node group's dispatch+investment subproblem could "
                    "not be solved with the flows on its connections to other "
                    "node groups pinned to the master's values. Flow across the "
                    "node-group boundary is penalised rather than hard-"
                    "constrained, so this normally points to an infeasibility "
                    "WITHIN the node group (e.g. demand that cannot be met by "
                    "any combination of its own capacity, inflow and "
                    "investments) or a numerical problem there."
                ),
                how_to_avoid=(
                    f"Check node group {rm.name!r} in isolation: can its demand "
                    "be served by its own units/storages/inflows and allowed "
                    "investments? Look for missing capacity, an over-tight "
                    "constraint, or extreme parameter magnitudes. Re-run to rule "
                    "out a transient solver state. If it persists, please report "
                    "it with the model."
                ),
            ))
        # Undo the Layer-2 transform IN PLACE so cost/duals/primal come back
        # into master space: ``col_dual ×= col_factors`` (scaled reduced cost →
        # physical-space cut slope), ``col_value ÷= col_factors`` (→ physical,
        # what the TIER-1 invest handoff wants), ``obj`` invariant (already in
        # ``obj_scale`` space, = ``cost_r``).  After this the cut math in
        # ``_BendersMaster.add_cut`` is byte-consistent with the un-autoscaled
        # path and needs no change.  Detach the live HiGHS handle first so
        # ``unscale_solution``'s ``setSolution`` mirror is a no-op: the region
        # ``Solution.highs`` handle is never read downstream (unlike the
        # monolith's ``read_highs_solution`` path), and mirroring an unscaled
        # primal onto the WARM handle every iteration would perturb the next
        # warm re-solve — the exact conditioning this fix is protecting.
        if rm.plan is not None:
            sol_r.highs = None
            unscale_solution(sol_r, rm.plan)
        slopes: dict[int, float] = {}
        for a, region_cols, master_cols in rm.forward:
            rc = sol_r.col_dual[region_cols]
            for mc, g in zip(master_cols, rc):
                slopes[int(mc)] = slopes.get(int(mc), 0.0) + float(g)
        return float(sol_r.obj), slopes, sol_r

    # --- Build the master with a PROVISIONAL η floor (refined after the
    # bootstrap once we know the real cost scale).  The master assigns the live
    # f column ids (rewriting each arc's ``f_col_ids``), which the cut keying
    # below depends on, so it must be built BEFORE the bootstrap region solve.
    master_kind = master
    # Provisional floor in SCALED space (×obj_scale): just keeps the cut-less
    # initial build bounded; replaced post-bootstrap by the tight
    # -1.1·max|cost^autarky| floor below.  No cuts exist yet, so no warm-append
    # range concern at build time.
    master = _BendersMaster(
        data, arcs, [s.region for s in splits],
        eta_floor=-_ETA_FLOOR_MULT * 1e9 * obj_scale,
        master=master_kind, obj_scale=obj_scale,
        master_hosted_nodes=master_hosted, master_units=in_master,
        region_membership=region_membership,
        solver_options=master_options, solve_name=solve_name,
    )
    # Re-bind the region-meta forward tuples to the master-rewritten f col-ids.
    for rm in regions_meta:
        rm.forward = [
            (a, region_cols, a.f_col_ids) for (a, region_cols, _old) in rm.forward
        ]

    # --- f̄ bootstrap point, keyed by the LIVE master f col-id: the all-zero
    # (autarky) dict over every arc's forward master columns.  Its KEY SET is
    # the coupling column universe for the whole run — the coordinator derives
    # the universe from nothing else (``initial_point`` contract).
    f_bar: dict[int, float] = {int(cid): 0.0 for a in arcs for cid in a.f_col_ids}

    # --- Parallel region recourse plumbing.  The N region subproblems are
    # independent (each owns its own WarmProblem / HiGHS handle, and HiGHS
    # run() releases the GIL); the coordinator fans the ``solve_at`` closures
    # out over a thread pool via ``solve_indexed_parallel`` exactly as this
    # driver's in-module loop used to.  Every region's cold first build
    # already ran SEQUENTIALLY above (the ``for w in warm: w.solve()`` loop),
    # so only WARM re-solves are parallelized and the per-region
    # ``(cost_r, slopes)`` are bit-identical to the sequential path.
    # ``eff_workers`` was resolved before the region build; the coordinator's
    # own ``resolve_worker_count`` is a fixed point on the resolved value, so
    # the effective count is identical.
    _logger.info(
        "Benders: region recourse pass over %d region(s) with %d worker(s)",
        len(regions_meta), eff_workers,
    )

    # Inverse objective scale: the coordinator (like the old in-module loop)
    # runs its LB/UB arithmetic in scaled space (objectives built ×s);
    # callers/tests (and the progress callback) expect REAL-unit costs (÷s).
    # s=1.0 ⇒ no-op.
    inv_s = 1.0 / obj_scale

    # In-out separation weight λ (machine-local env overrides the per-solve
    # DB value; 0.0 = OFF = exact Benders, byte-identical inside the
    # coordinator by construction).
    in_out_weight = _resolve_benders_in_out_weight(in_out_weight, run_options)
    if in_out_weight > 0.0 and master_hosted:
        # λ>0 with master-hosted nodes is SUPPORTED via the coordinator's
        # consistent-point upper bound.  A master hosting balance/storage
        # nodes serves real demand through the coupling flows, so its native
        # cost DEPENDS on those flows; the naive UB
        # ``native_cost(master vertex) + Σ cost_r(interior f_sep)`` is then a
        # mixed-point sum that under-counts (measured: LB legitimately crosses
        # it → sandwich hard-fail).  The coordinator detects this via
        # :attr:`_BendersMaster.native_cost_flow_dependent` (True exactly when
        # master-hosted nodes exist) and re-evaluates the master's native cost
        # at the SAME overlay point the subproblems used
        # (:meth:`_BendersMaster.native_cost_at`), so the UB is scored at one
        # consistent feasible primal — a valid L-shaped feasible-point bound.
        # With polar-high >= 3.10.0 every in-out UB is scored this way (a
        # coupling connection's flow / online / startup cost also makes the
        # master's cost flow-dependent), and a coupling column shared by an
        # exporter and an importer region is pinned at one value in both.
        _logger.info(
            "Benders: in-out separation ON (weight λ=%.3f) with %d "
            "master-hosted node(s); UB scored at the consistent overlay "
            "point (native_cost_at) to keep the bound valid.",
            in_out_weight, len(master_hosted),
        )
    if in_out_weight > 0.0:
        _logger.info(
            "Benders: in-out separation ON (weight λ=%.3f) over %d region(s)",
            in_out_weight, len(regions_meta),
        )
        if not _IN_OUT_UB_FIXED:
            msg = (
                f"Benders: in-out separation (benders_in_out_weight={in_out_weight:g}) with this polar-high "
                "version can report an upper bound below the optimum (the run may stop early on it); use "
                "polar-high >= 3.10.0, or benders_in_out_weight 0."
            )
            _logger.warning(msg)
            # Per-solve loggers are pinned to ERROR inside the cascade: also print the warning.
            print(f"Warning: {msg}", flush=True)

    # --- Trust-region stabilization (machine-local env; RANK 3, theory §C).
    # ``trust_region_radius`` is an ABSOLUTE box half-width: Δ₀ = radius·1.0 =
    # radius, applied directly to the coupling columns in normalised
    # coupling-flow units.  ``trust_region_scale`` stays fixed at 1.0 (the
    # coordinator API keeps the field; there is no derived scale factor).
    # A properly RELATIVE scale would need the OPERATING coupling-flow magnitude
    # — NOT the Step-2 handover cap, which lives on the maxFlow constraint RHS
    # (leaving the f-cols ±inf) and is a loose blow-up guard 3–6 decades above
    # the O(1e-3) optimal flows, so a cap-derived box is non-binding — and no
    # clean pre-loop coupling-flow reference exists in the production driver.
    # The generic path (deferred) is adaptive self-calibration from the first
    # unboxed master proposal, a coordinator / polar-high change.
    # ``None`` ⇒ OFF ⇒ byte-identical.
    trust_region_radius = _resolve_benders_trust_region_radius()
    trust_region_scale = 1.0
    if trust_region_radius is not None:
        if in_out_weight > 0.0:
            # Mutually exclusive (in-out stabilizes the oracle query, the trust
            # region the master primal).  Error clearly FlexTool-side rather
            # than letting both flow into the coordinator's own guard.
            raise ValueError(
                "Benders: the trust region "
                f"({_BENDERS_TRUST_REGION_RADIUS_ENV}="
                f"{trust_region_radius!r}) and in-out separation "
                f"(λ={in_out_weight!r}) are MUTUALLY EXCLUSIVE stabilizers — "
                "select at most one (unset one of the env knobs / the "
                "solve.benders_in_out_weight parameter)."
            )
        n_coupling_cols = sum(int(a.f_col_ids.size) for a in arcs)
        _logger.info(
            "Benders: trust-region stabilization ON — absolute box half-width "
            "Δ₀=%.6g (normalised coupling-flow units) over %d coupling "
            "column(s), %d region(s).",
            trust_region_radius, n_coupling_cols, len(regions_meta),
        )

    # Periodic MASTER CUT COMPACTION threshold (env-resolved; 0 = OFF =
    # byte-identical to the pre-compaction path — the coordinator skips the
    # whole compaction block at 0).
    compact_at = _resolve_benders_cut_compact_at()
    cut_policy = _resolve_benders_cut_policy()  # 'slack' (default) | 'dominance'
    # Capability guard: master cut compaction needs
    # ``polar_high.WarmProblem.compact_cuts`` (polar-high >= 3.5.0).  The
    # pyproject pin now guarantees it for pip installs, but an editable / dev
    # environment can still lag the pin — keep the belt so a stale install
    # degrades with a clear one-time message instead of crashing mid-solve
    # with an ``AttributeError``; the run then proceeds exactly like the
    # default (OFF) path.
    if compact_at > 0 and not hasattr(
        getattr(master, "_wp", None), "compact_cuts"
    ):
        _logger.warning(
            "benders: master cut compaction was requested "
            "(FLEXTOOL_BENDERS_CUT_COMPACT_AT=%d) but the installed "
            "polar-high has no WarmProblem.compact_cuts (needs >= 3.5.0); "
            "continuing without compaction.",
            compact_at,
        )
        compact_at = 0
    # The dominance compaction compares the cuts of one η directly: they share one divisor (add_cut).
    master.common_cut_scale = compact_at > 0 and cut_policy == "dominance"

    # --- Subproblem adapters.  ``solve_at`` is ``_pin_and_solve`` verbatim
    # (plan risk R13: the pin ×col_factors → solve → highs detach →
    # unscale_solution → read col_dual sequence is load-bearing and must not
    # be split); the coordinator never touches a region column itself.
    def _make_solve_at(rm: _Region):
        def _solve_at(point: dict[int, float]) -> SubproblemResult:
            cost_r, slopes, sol_r = _pin_and_solve(rm, point)
            return SubproblemResult(cost=cost_r, slopes=slopes, payload=sol_r)
        return _solve_at

    sub_adapters = [
        SubproblemHandle(rm.name, rm.wp, _make_solve_at(rm))
        for rm in regions_meta
    ]

    def _on_iteration(info: dict) -> None:
        # DIAGNOSTIC: surface the accumulated master cut-row count on THIS
        # module's logger every iteration (the master row count grows by
        # one-per-region-per-iteration, so this line makes the O(cuts) growth
        # of the master solve directly observable; with compaction ON it is
        # the post-append peak, before the loop-end compaction resets it).
        # The per-solve wall times live on the coordinator's own
        # ``polar_high.benders`` timing line.
        _logger.info(
            "[benders timing] iter %d: master_cut_rows=%d",
            info["iter"], info["cut_rows"],
        )
        if progress_callback is not None:
            # Stream one live per-iteration summary.  Bounds are reported in
            # REAL units (÷s) so the orchestrator's lines match the returned
            # ``BendersResult`` fields regardless of ``scale_the_objective``.
            progress_callback({
                "iter": info["iter"],
                "lower_bound": info["lower_bound"] * inv_s,
                "upper_bound": info["upper_bound"] * inv_s,
                "best_upper_bound": info["best_upper_bound"] * inv_s,
                "gap": info["gap"],
                "converged": info["converged"],
                "region_costs": {
                    r: c * inv_s for r, c in info["sub_costs"].items()
                },
            })

    _on_subsolve = None
    if subsolve_callback is not None:
        def _on_subsolve(info: dict) -> None:
            # Per-region FINISH event (worker thread; iter 0 = bootstrap).
            # ``cost`` arrives in scaled space → REAL units for the caller.
            subsolve_callback({
                "iter": info["iter"],
                "region": info["sub"],
                "obj": info["cost"] / obj_scale,  # cost_r → REAL units
            })

    def _on_incumbent(msol, sub_results, info) -> dict:
        # Incumbent capture for the TIER-1 invest handoff.  Everything is
        # MATERIALIZED here: the master ``master_invest_frames`` are fresh
        # DataFrames (the warm-restart reuses the master's ``col_value``
        # buffer across iterations, so a stashed Solution would read a later
        # iteration's values), and each region primal is ``.copy()``-d (the
        # region Solutions' buffers are likewise reused by later warm
        # re-solves).  ``sub_results`` is regions_meta/splits-index aligned
        # (the coordinator returns subproblem results in adapter order).
        # ``msol`` is the solution whose plan the upper bound priced: the
        # master vertex, or with in-out ON the pinned master solution
        # (``pinned_solve_at``: investments re-optimised for the pinned flows).
        # The values handed on are snapped as any solve's (output._solution_noise): each region's with its own
        # floors (its tolerance, user_bound_scale and column factors), the master's with the master's.
        from flextool.engine.output._solution_noise import merge_floors, snap_frames, snapped_values

        frames = master.master_invest_frames(msol)
        master_snapped = snapped_values(msol, master._wp.problem)
        floors = [None if master_snapped is None else master_snapped[1]]
        if master_snapped is not None:
            frames = snap_frames(frames, master_snapped[1], values=master_snapped[0], variables=msol._vars)
        region_values = []
        for i, r in enumerate(sub_results):
            got = snapped_values(r.payload, subproblems[i])
            region_values.append(got[0] if got is not None else np.asarray(r.payload.col_value).copy())
            floors.append(None if got is None else got[1])
        return {
            "C": master.C_by_conn_at(msol),
            "master_invest_frames": frames,
            "region_col_values": region_values,
            "noise_floors": merge_floors(floors),
        }

    # --- D-c master-autarky stall reference — ONLY when master-hosted nodes
    # exist (byte-parity gate: an extra master solve perturbs warm-basis
    # state, so the empty-set path passes ``extra_reference_cost=None`` and
    # the coordinator adds nothing).  The coordinator calls the closure ONCE,
    # post-bootstrap, and folds |value| into the StallMonitor reference
    # scale: Σ_r|autarky_r| + |master_autarky|.  The computed value is kept
    # (``_master_autarky_holder``) so a later ``BendersStalled`` can carry
    # the master pseudo-entry into the stall diagnostics (D-c/D-d).
    _master_autarky_holder: list[float] = []
    extra_reference_cost = None
    if master_hosted or in_master:
        def extra_reference_cost() -> float:
            value = _master_autarky_cost(master)
            _master_autarky_holder.append(value)
            _logger.info(
                "Benders: master autarky (native cost at zero coupling "
                "flow) = %.6e (scaled space); added to the stall-guard "
                "reference scale", value,
            )
            return value

    options = BendersLoopOptions(
        max_iters=max_iters,
        tol=tol,
        in_out_weight=in_out_weight,
        trust_region_radius=trust_region_radius,
        trust_region_scale=trust_region_scale,
        workers=eff_workers,
        stall_window=_resolve_benders_max_stall(),
        # Raised gap floor so a loose ``tol`` never lets the floor fall below
        # the gap it must clear (same derivation the coordinator would apply
        # at None; passed explicitly to pin today's exact value).
        gap_floor=max(20.0 * tol, 0.02),
        compact_at=compact_at,
        cut_policy=cut_policy,
        cut_window=_resolve_benders_cut_window(),
        eta_floor_mult=_ETA_FLOOR_MULT,
        obj_scale=obj_scale,
        lb_gross_slack=_LB_GROSS_SLACK,
        # OPTIONAL test-time guard: M is supplied in REAL units; the
        # coordinator compares in the caller's (scaled) space, so pass M·s.
        monolith_objective=(
            monolith_objective * obj_scale
            if monolith_objective is not None else None
        ),
    )

    # --- OFF-LOOP pin diagnostic (handoff §3), env-gated by
    # ``FLEXTOOL_BENDERS_PIN_DIAGNOSTIC``.  When set, evaluate the decomposed
    # system ONCE at the monolith's optimal handover flows and return the
    # go/no-go verdict WITHOUT running the loop; UNSET ⇒ ``None`` and the
    # normal loop runs, byte-identical to today (nothing below reads the env
    # var).  Placed AFTER the split/subproblems/master are built and BEFORE
    # the coordinator, so it reuses the exact same adapters the loop would.
    _pin_result = _maybe_run_pin_diagnostic(
        master=master, sub_adapters=sub_adapters, arcs=arcs,
        f_bar=f_bar, obj_scale=obj_scale,
        inv_s=inv_s, eff_workers=eff_workers,
    )
    if _pin_result is not None:
        return _pin_result

    # --- Run the generic coordinator.  Its structured exceptions are
    # rendered below into the exact plain-English diagnostics this driver has
    # always raised (one ``_benders_failure_message`` call site per failure
    # kind — pinned by ``test_benders_failure_messages``).  The domain-side
    # not-optimal errors (region ``solve_at`` / ``_BendersMaster.solve``) and
    # the ``project_point`` capacity-clamp error carry their prose already
    # and propagate through the coordinator untouched.
    try:
        loop = solve_benders_loop(
            master,
            sub_adapters,
            options=options,
            initial_point=f_bar,
            extra_reference_cost=extra_reference_cost,
            on_iteration=_on_iteration,
            on_subsolve=_on_subsolve,
            on_incumbent=_on_incumbent,
        )
    except BendersBoundInvalid as exc:
        _raise_bound_invalid(
            exc, inv_s=inv_s, obj_scale=obj_scale,
            monolith_objective=monolith_objective,
        )
    except BendersStalled as exc:
        # D-c/D-d: hand the master pseudo-entry ("master-hosted nodes")
        # into the stall rendering — its stand-alone (autarky) cost next
        # to its per-iteration native cost, alongside the region maps —
        # so the diagnostic can name the master as root/symptom.  Both
        # are ``None`` (no entry injected) on the empty-set path.
        _raise_stalled(
            exc,
            master_autarky=(
                _master_autarky_holder[0]
                if _master_autarky_holder else None
            ),
            master_native_cost=master._last_master_native_cost,
        )

    # --- assemble result from the incumbent.  UNSCALE cost-valued outputs
    # back to real units (÷s): the loop's internal LB/UB/cost arithmetic ran
    # in scaled space (objectives built ×s), but callers/tests expect
    # real-unit costs.  ``invest`` (capacity C, MW) and ``trade_flow`` (MW)
    # are NOT costs and stay in their native (scale-invariant) units.
    # s=1.0 ⇒ no-op.
    payload = loop.incumbent_payload
    if payload is None:
        # No incumbent was recorded — only reachable on a zero-iteration run
        # (every real iteration improves the initial +inf best-UB).  Degrade
        # to an empty handoff rather than crash.
        payload = {
            "C": dict(master._last_C_by_conn),
            "master_invest_frames": {},
            "region_col_values": None,
        }
    trade_flow = _flow_frames(arcs, loop.incumbent_point)

    # --- TIER-1 whole-system invest handoff (GAP-a).  Assemble the same-shaped
    # ``{_INVEST_VAR_NAMES -> (entity, [cohort,] d, value)}``
    # dict the downstream rolling-dispatch consumes, as the UNION of:
    #   (a) each REGION's in-region invest (owner-de-duplicated so each entity
    #       is claimed exactly once), AND
    #   (b) the MASTER's own invest/divest frames — the coupling-connection
    #       ``v_invest_p`` (disjoint from any region's in-region invest since
    #       the splitter never assigns a coupling connection to a region's
    #       membership) plus, with master-hosted nodes, the hosted storage
    #       nodes' ``v_invest_n``/``v_divest_n`` and the master-local procs'
    #       invest (in NO region's membership by construction).
    # NORMALISATION: both the region subproblems and the master are FlexTool-
    # built (``build_flextool``), so their ``v_invest_p`` carry IDENTICAL
    # p_unitsize-normalised units — the same units ``Solution.value("v_invest_p")``
    # returns on the monolith.  The assembled frames therefore drop straight
    # into ``build_handoff_from_solution`` with no rescale.
    invest_solution_vars = _assemble_benders_invest_vars(
        subproblems=subproblems,
        region_of_index=[s.region for s in splits],
        region_membership=region_membership,
        regions=regions,
        region_col_values=payload.get("region_col_values"),
        master_invest_frames=payload.get("master_invest_frames"),
        trade_conns={a.conn for a in arcs},
        process_region_by_nodes=_region_filter.process_region_by_nodes(
            data.process_source_sink, {r: m["nodes"] for r, m in region_membership.items()}),
    )

    return BendersResult(
        converged=loop.converged,
        iterations=loop.iterations,
        total_objective=loop.best_upper_bound * inv_s,
        lower_bound=loop.lower_bound * inv_s,
        upper_bound=loop.best_upper_bound * inv_s,
        gap=loop.gap,
        region_costs={r: c * inv_s for r, c in loop.sub_costs.items()},
        invest=payload["C"],
        trade_flow=trade_flow,
        invest_solution_vars=invest_solution_vars,
        invest_noise_floors=payload.get("noise_floors"),
        tol=tol,
        max_iters=max_iters,
    )


def _flow_frames(arcs: list[_ArcMaster], f_bar: dict[int, float]) -> dict[tuple, pl.DataFrame]:
    out: dict[tuple, pl.DataFrame] = {}
    for a in arcs:
        rows = []
        _, s, k = a.key  # the direction of travel (a back arc's dim_tuples keep the original arc)
        for dt, cid in zip(a.dim_tuples, a.f_col_ids):
            p, _s, _k, d, t = dt
            rows.append(
                {"p": p, "source": s, "sink": k, "d": d, "t": t,
                 "value": f_bar[int(cid)]}
            )
        out[a.key] = pl.DataFrame(rows)
    return out
