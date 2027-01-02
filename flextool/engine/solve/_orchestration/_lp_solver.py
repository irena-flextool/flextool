"""One solve of a sub-solve: build the LP from its data, scale it, solve it, bring the solution back to the model's own
units and judge it.  :class:`LpSolver` does it on the path that keeps the LP for reuse and on the cold one; the caller
(:mod:`._cascade`) prepares the data and does everything that comes after an accepted or rejected outcome."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import polars as pl

from flextool import run_warnings
from flextool.engine.solve._acceptance import (
    Acceptance,
    classify_acceptance,
    diagnostics_of,
)
from flextool.engine.solve import _objective_options
from flextool.engine.input._solve_state import RunnerState
from flextool.engine.autoscale import (
    Layer2Plan as _AutoscaleLayer2Plan,
    Layer3Plan as _AutoscaleLayer3Plan,
    RangeReport as _AutoscaleRangeReport,
    RollRecheck as _AutoscaleRollRecheck,
    enforce_scaling_guard as _autoscale_enforce_guard,
    resolve_guard_mode as _autoscale_resolve_guard_mode,
)

if TYPE_CHECKING:
    from polar_high import NamedBasis, Problem, WarmProblem
    from polar_high.autoscale import ScalingConfig

    from flextool.engine.input._solver_settings import SolverConfig

from flextool.engine.solve._solver_dispatch import FlexToolSolveOutcomeError, integer_variables, problem_is_mip
from flextool.engine.solve._subprocess_solve import SolveOutcomeError, _SolHighsShim
from flextool.engine.solve._orchestration._fixed_integers import can_solve_again, for_the_child, solve_with_fixed_integers, solved_in_child, why_not_again
from flextool.engine.solve._orchestration._highs_options import (
    _baseline_highs_options,
    _basis_cache_active,
    _basis_cache_dir,
    _format_solver_args_line,
    _highs_echo_translations,
    _log_cold_rebuild,
    _print_solver_args,
    _run_options_or_env,
    _solve_highs_options,
)
from flextool.engine.solve._orchestration._autoscale_hooks import (
    _AutoscaleShapeCacheEntry,
    _autoscale_apply_layer2_from_cache,
    _autoscale_apply_layer2_pre_solve,
    _autoscale_apply_layer3_from_cache,
    _autoscale_apply_layer3_pre_solve,
    _autoscale_disable_cache,
    _autoscale_emit_console_summary,
    _autoscale_emit_layer1,
    _autoscale_guard_check,
    _autoscale_lp_shape_signature,
    _autoscale_report_recheck_stop,
    _autoscale_unscale_post_solve,
    _autoscale_write_presolve_report,
)
from flextool.engine.solve._orchestration._memory import (
    _phase_prof,
)
from flextool.run_record import write_log_only


#: What a relaxation has of its own among the HiGHS options.  A user's choice of the LP solver is not for it, as a MIP ignores ``solver``.  The simplex takes about
#: twice as long on a network with outages, and can break down on a line that is built in part (big-M rows).
_RELAXED_OPTIONS = {"solver": "ipm", "run_crossover": "on"}
#: The options of a user that end a search at a cost: what is proven then says nothing of the lowest cost.
_COST_STOPS = {"objective_bound", "objective_target"}
_FIRST_OPTIONS = {"mip_max_improving_sols": 1}
#: ``mip_rel_gap`` of HiGHS where nobody sets it.
_HIGHS_GAP = 1e-4
#: Of a cost, in a comparison of two: the rounding.
_ROUNDING = 1e-9


def _nothing() -> None:
    return None


@dataclass(frozen=True)
class SolveSettings:
    """How a sub-solve is built and solved, beside its data: the same for every solve of the sub-solve."""

    solve_name: str
    base_name: str
    roll_label: str
    solver: "SolverConfig"
    scaling: "ScalingConfig"
    objective_scale: float
    #: Keep the solved LP and use it again when the next one is identical (HiGHS in this process only).
    reuse: bool
    save_memory: bool
    #: Give the keys of the rows with the outcome (``SolveOutcome.row_keys``).
    keep_row_keys: bool = False
    #: ``{variable: values}``: the investment decisions of this LP are fixed to them.  Such an LP is neither kept nor a reuse of
    #: the kept one (whatever ``reuse`` says): its bounds are in neither the data nor the options, which reuse compares.
    pinned_investments: "dict | None" = None
    #: Gets the memory checkpoints of the build and the solve; None: no checkpoint for this sub-solve.
    memory_recorder: Any = None
    #: Do not print the scaling line of the console, but give it with the outcome (``SolveOutcome.print_scaling_line``): of a
    #: sub-solve that is solved several times only the last LP has one.
    hold_scaling_line: bool = False
    #: Solve the relaxation: the same LP with every integer variable continuous but for those of the names *keep_integers* (``SolveOutcome.relaxed``).
    relax_integers: bool = False
    keep_integers: tuple[str, ...] = ()
    #: ``{variable: values}`` (:func:`integer_values`): every variable that is (still) integer is fixed to its value there (``SolveOutcome.fixed``).
    fixed_integers: "dict[str, pl.DataFrame] | None" = None
    #: ``{variable: values}``, by the names of the columns and in the model's own units: a solution to start the search of a problem with integers from, of whatever
    #: earlier LP (HiGHS in this process; others start from nothing).  Only a hint, it never changes what is accepted: names that the LP does not have are left out,
    #: and for what has no value HiGHS solves the LP with the given integers.  The integers alone are enough.
    start: "dict[str, pl.DataFrame] | None" = None
    #: Stop at the first solution with whole numbers that is found, however far from the best (``SolveOutcome.first``; HiGHS only).
    first_solution: bool = False
    #: Give the integer solution with the outcome too, where the result is the solution with the integers fixed (``SolveOutcome.integer``).
    keep_integer_solution: bool = False


def cost_of(solution) -> float:
    """What a *solution* costs in the units of :class:`CostBound`: ``Solution.obj`` without its constant, which HiGHS does not know."""
    return solution.obj - solution.obj_offset


@dataclass(frozen=True)
class CostBound:
    """What HiGHS proved of a problem with integers: no solution costs less than ``lowest`` (:func:`cost_of`), read from the relative gap that HiGHS gives, which no scale changes.
    The search may end at the relative gap ``asked`` to it (``solver_mip_gap``) or at the difference ``asked_absolute`` (``mip_abs_gap``)."""

    lowest: float
    asked: float
    asked_absolute: float = 0.0

    def gap_of(self, cost: float) -> float:
        """The relative gap of a *cost*, also of a solution of another solve that has this problem's costs, as HiGHS counts it."""
        above = max(cost - self.lowest, 0.0)
        return above / abs(cost) if cost else math.inf if above else 0.0

    def within(self, cost: float) -> bool:
        """Whether that is the gap that was asked for, or less."""
        return cost - self.lowest <= max(self.asked * abs(cost), self.asked_absolute) + _ROUNDING * abs(cost)


@dataclass(frozen=True)
class SolveOutcome:
    """A finished solve, accepted or not (``acceptance.accepted``), its solution in the model's own units.

    ``data``: what the LP was built from; the outputs and the handoff of the solution read this one.  ``started`` / ``ended``:
    ``time.perf_counter`` around the solver.  ``highs_options``: those the LP was built with.
    ``relaxed``: the model has integers and was solved without them, or some of them (``SolveSettings.relax_integers``): no solution of the model.  ``fixed``: with its
    integers fixed (``SolveSettings.fixed_integers``): a solution, maybe not the best.  In both cases the solution is None where the solver ended without one,
    which raises for any other solve.  ``first``: stopped at its first solution (``SolveSettings.first_solution``), unless the solver
    proved that this is within the gap asked for: then it is a solve like any other.
    ``bound``: only of a HiGHS solve with free integers.

    A HiGHS solve of a problem with integers, to the end: ``solution`` is that of the LP with the integers fixed at their values, which has prices
    (:mod:`._fixed_integers`); ``acceptance`` and ``bound`` are those of the integer solve.  ``prices``: the verdict on the LP; None where there is none or it failed, and the solution is
    that of the integer solve, without prices.  ``prices_seconds``: how long the LP took, a part of the time until ``ended``.
    """

    data: Any
    solution: Any
    acceptance: "Acceptance"
    reused: bool
    highs_options: dict
    row_keys: "dict | None"
    started: float
    ended: float
    #: Prints the scaling line that was held back (``SolveSettings.hold_scaling_line``), once per base solve; else nothing.
    print_scaling_line: "Callable[[], None]" = _nothing
    relaxed: bool = False
    fixed: bool = False
    first: bool = False
    bound: "CostBound | None" = None
    prices: "Acceptance | None" = None
    prices_seconds: float = 0.0
    #: The outcome with the integer solution as the result (``SolveSettings.keep_integer_solution``).  It has no HiGHS model.
    integer: "SolveOutcome | None" = None

    @property
    def partial(self) -> bool:
        """Not a solve of the model with everything it can decide, to the end."""
        return self.relaxed or self.fixed or self.first


@dataclass
class _Scaling:
    """What the autoscaler did to one LP: the plans of Layer 2 and 3, the coefficient ranges before and after Layer 2, the
    outcome of the scaling guard and, for a decision taken over from an earlier LP of the same shape, its recheck."""

    layer2_plan: "_AutoscaleLayer2Plan | None"
    layer3_plan: "_AutoscaleLayer3Plan | None"
    ranges_pre: "_AutoscaleRangeReport | None"
    #: Only where the ranges before Layer 2 asked for scaling.
    ranges_post: "_AutoscaleRangeReport | None"
    #: What Layer 3 read; the guard of a new decision judges it.
    readout: "_AutoscaleRangeReport | None" = None
    cache_entry: "_AutoscaleShapeCacheEntry | None" = None
    replayed: bool = False
    guard: Any = None
    recheck: "_AutoscaleRollRecheck | None" = None
    #: Prints the console line, where it is held back.
    print_line: "Callable[[], None]" = _nothing

    @property
    def ranges(self) -> "_AutoscaleRangeReport | None":
        """The ranges that the solver gets."""
        return self.ranges_post or self.ranges_pre


class LpSolver:
    """Builds and solves the LPs of a run.

    :meth:`solve` can be called several times for one sub-solve, each time with other data; it knows nothing of why.
    Between the calls the object keeps what the next LP can use: the last LP itself, the scaling decisions per LP shape
    and the bases.

    *run_state* is the run's outer state (solver settings, option files, the logger that is not silenced), *state* the
    runner's (work folder, the logger held at ERROR).  *before_new_lp* (called with the solve's name) runs when the last LP
    is released and before a new one is built: it lets go of the solutions of finished sub-solves, which hold a HiGHS model.
    The outcome of an earlier call for the same sub-solve holds one too: the caller drops it before the next call.
    """

    def __init__(self, run_state: RunnerState, state: RunnerState, run_options, before_new_lp: "Callable[[str], None]") -> None:
        self.run_state, self.state, self.run_options = run_state, state, run_options
        self._before_new_lp = before_new_lp
        # Warm-LP carry-over state.  ``_warm_problem`` holds the live
        # :class:`polar_high.WarmProblem` of the last in-process build;
        # ``_prior_data`` / ``_prior_fp`` / ``_prior_solver_key`` hold
        # that sub-solve's FlexData, fingerprint and solver
        # configuration, against which the next sub-solve is compared
        # (reuse only when all are identical; :mod:`._warm`).  All stay
        # None when no solve is reusable; :meth:`release` drops
        # them before every LP that is not a reuse (fresh warm build,
        # cold / subprocess build, Benders solve).
        self._warm_problem: "WarmProblem | None" = None
        self._prior_data = None
        self._prior_fp: "tuple | None" = None
        self._prior_solver_key: "tuple | None" = None
        # Autoscale console summary dedup: one line per base solve.
        # Layer 1/2/3 decisions are identical across rolls of the
        # same base solve, so the operator-facing summary fires once.
        self._autoscale_summary_emitted: set[str] = set()
        # Layer 2's plan and the ranges before it, of the kept LP (``_warm_problem``, dropped with it).  Layer 2 is baked
        # into the matrix at the first build; a reuse solves exactly that LP, so the plan holds and every solve needs it
        # to bring the solution back to the model's units.  The ranges go on every ``Solution.streamed_lp_ranges``.
        self._kept_scaling: "_Scaling | None" = None
        # Per-structural-shape autoscale DECISION cache.  Keyed by the
        # BUILT LP's structural signature
        # (:func:`_autoscale_lp_shape_signature` — matrix shape +
        # per-family layout, scoped by base solve name), which stays
        # invariant across rolls of a rolling solve where
        # ``_fingerprint(data)`` would slide; each
        # value is an :class:`_AutoscaleShapeCacheEntry` carrying the
        # Layer-2 exponents, the Layer-3 plan, and the pre/post
        # RangeReports computed on the FIRST solve of that shape.  On
        # every subsequent same-shape solve (notably the COLD-rebuild-
        # per-roll path where ladder Params force a cold rebuild yet
        # the matrix shape is invariant) the cached decision is
        # re-applied via :func:`_autoscale_apply_layer2_from_cache` /
        # :func:`_autoscale_apply_layer3_from_cache` WITHOUT any
        # ``detect_ranges`` / ``bucket_coefficients`` traversal — that
        # traversal was the source of the per-roll multi-GB transient
        # peaks (the autoscale memory pyramid).  Disable with
        # ``FLEXTOOL_DISABLE_AUTOSCALE_CACHE=1`` (always recompute).
        self._autoscale_shape_cache: (
            "dict[tuple, _AutoscaleShapeCacheEntry]"
        ) = {}
        # In-process warm-start basis cache.  Keyed
        # by the built LP's name-set fingerprint
        # (``Problem.basis_name_fingerprint``); each value is a
        # :class:`polar_high.NamedBasis` captured off a fresh build's
        # optimal solve and re-injected into an identically-named fresh
        # build on a later cross-run solve (UC2 sweep / UC3 resume).
        # Populated only under ``FLEXTOOL_WARM_START=1`` on the
        # in-process HiGHS fresh-build path and mirrored on disk as
        # ``<cache_dir>/<fp>.nbasis`` (JSON) alongside the subprocess
        # arm's ``<fp>.bas``.  Stays empty + untouched when the opt-in
        # is off (byte-identical off-path).
        self._inproc_basis_cache: "dict[str, NamedBasis]" = {}
        # The solves whose first rebuild was logged (:func:`_log_cold_rebuild`).
        self._cold_rebuild_logged: set = set()

    def release(self) -> None:
        """Drop the previous in-process WarmProblem and everything tied
        to it (Layer-2 plan, cached ranges, the prior sub-solve's data,
        fingerprint and solver key).  Called before every LP that is not
        a reuse of it: a fresh warm build, a cold / subprocess build
        (non-HiGHS solver, save-memory) and a Benders solve.  Its HiGHS
        instance (``WarmProblem._h``) does not go with the
        solutions of the finished steps, so keeping it would let two LPs coexist."""
        self._warm_problem = None
        self._kept_scaling = None
        self._prior_data = None
        self._prior_fp = None
        self._prior_solver_key = None

    @property
    def holds_lp(self) -> bool:
        return self._warm_problem is not None

    def solve(self, data, s: SolveSettings) -> SolveOutcome:
        """Build the LP of *data*, solve it, bring the solution back to the model's own units and judge it.

        A rejected solution is returned like an accepted one.  Raises what stops the solve before it has a solution: the
        scaling guard, an option the solver refuses, a solver that ends without a solution file, no memory left."""
        fixed = s.fixed_integers is not None
        if s.reuse and (s.pinned_investments is not None or fixed or s.first_solution or s.start):
            s = replace(s, reuse=False)
        highs_options = _solve_highs_options(self.run_state, s.solve_name,
                                             baseline=_baseline_highs_options(scaling_mode=s.scaling.mode))
        # A reused LP keeps the options, autoscale mode and objective scale of its build, so a solve with other settings
        # needs a new one.
        solver_key = (repr(s.objective_scale), repr(s.scaling.mode),
                      tuple(sorted((str(k), repr(v)) for k, v in highs_options.items())))
        fingerprint = self._fingerprint_of(data) if s.reuse else None
        reused = s.reuse and self._can_reuse(data, s, fingerprint, solver_key)
        basis_key = commercial = None
        relaxed, first, own = False, False, {}
        if reused:
            pb, scaling = self._warm_problem.problem, self._kept_scaling
        else:
            # First of all the last LP goes: its HiGHS model must not live beside the new one.
            self.release()
            self._before_new_lp(s.solve_name)
            pb = self._build(data, s)
            relaxed = s.relax_integers and _relax(pb, s.keep_integers)
            if fixed:
                _fix(pb, s.fixed_integers)
            if s.start:
                pb.seed_primal(_by_column_name(s.start), frame="user")
            first = s.first_solution and s.solver.name == "highs" and problem_is_mip(pb._vars)
            own = {**(_RELAXED_OPTIONS if relaxed else {}), **(_FIRST_OPTIONS if first else {})}
            pb.set_solver_options({**highs_options, **own})
            mark = _no_marks if s.reuse else _rss_marks()
            scaling = self._scale(pb, s, mark)
            # Before the guard, which judges a commercial solve at that solver's own feasibility tolerance.
            if s.solver.name != "highs":
                commercial = self._commercial_options(pb, s)
            self._guard(pb, s, scaling, commercial)
            mark("console_summary_done")
            if s.reuse:
                # A reuse has no Layer 3 decision, guard outcome or recheck of its own.
                self._kept_scaling = _Scaling(scaling.layer2_plan, None, scaling.ranges_pre, None)
                # The problem with its integers has the same names, and would take the basis of the relaxation for its own.
                # Nor is there one to keep of a problem with integers: the last solve of its HiGHS model is another problem, with the same names.
                basis_key = None if relaxed or problem_is_mip(pb._vars) else self._load_basis(pb, s)

        # A blank line separates the solver's banner (and the grey solver output of the GUI) from the rows above.  The coded
        # warnings gathered so far print before it.
        run_warnings.flush()
        print("", flush=True)
        # Printed, not logged: the GUI's ``execution_window`` parses these markers.
        _print_solver_args(self._solver_args_line(pb, s, commercial, own))
        # Before the solve: a cold one releases the rows of the Problem.
        row_keys = pb.cstr_index() if s.keep_row_keys else None
        _phase_prof("solve_start")
        again_line = f"{s.roll_label}: solving again with the integers fixed, for the prices"
        # For a HiGHS in a process of its own, which solves the LP for the prices too.
        second = partial(for_the_child, again_line, first) if s.solver.name == "highs" and not relaxed and problem_is_mip(pb._vars) else None
        started = time.perf_counter()
        try:
            before_run = _objective_options.before_highs_runs(pb, scaling.recheck) if s.solver.name == "highs" else None
            sol = (self._warm_problem.solve(pre_run_check=before_run) if s.reuse
                   else self._solve_once(pb, s, commercial, before_run, second=second, keep_basis=not (relaxed or problem_is_mip(pb._vars))))
        except (SolveOutcomeError, FlexToolSolveOutcomeError) as exc:
            if not (relaxed or fixed or first):
                raise
            return SolveOutcome(data, None, Acceptance(False, False, str(exc), None), False, highs_options, row_keys, started,
                                time.perf_counter(), scaling.print_line, relaxed, fixed, first)
        except BaseException:
            # The recheck or the solve after it stopped: the YAML gets this LP's own verdict.
            _autoscale_report_recheck_stop(
                scaling.recheck, solve_name=s.solve_name, logger=self.state.logger, work_folder=self.state.paths.work_folder,
                ranges=scaling.ranges, layer2_plan=scaling.layer2_plan, scaling_config=s.scaling)
            raise
        ended = time.perf_counter()
        _phase_prof("after_solve")
        # Accept or reject on the solver's own diagnostics, not a bare ``kOptimal`` check.  An interior-point solve without
        # crossover (the model generator's ``run_crossover`` choice) can return a feasible, in practice optimal primal that
        # HiGHS refuses to certify (status Unknown), because postsolve left the dual objective slightly inconsistent.  That
        # case is accepted, genuine failures are not, and the message says only what the diagnostics show.
        judge = partial(classify_acceptance, ranges_post=scaling.ranges_post, solve_name=s.solve_name,
                        highs_options=highs_options if s.solver.name == "highs" else None, rules_of_user=not (relaxed or first))
        acceptance = prices = integer = None
        bound, prices_seconds, solved_again = None, 0.0, False
        if s.solver.name == "highs" and not relaxed and (sol.optimal or not first) and can_solve_again(sol):
            acceptance = judge(sol)
            if acceptance.accepted and not why_not_again(sol):
                solved_again = True
                bound = _cost_bound(sol, highs_options, s.objective_scale)
                in_child = solved_in_child(sol)
                if not in_child:
                    print(again_line, flush=True)
                again = solve_with_fixed_integers(sol, judge)
                prices_seconds = again.seconds
                write_log_only(f"Solve {s.roll_label}: the integer solve took {ended - started - (prices_seconds if in_child else 0.0):.2f} s and the solve with the integers fixed, for the prices, {again.seconds:.2f} s")
                ended = time.perf_counter()
                if again.solution is None:
                    run_warnings.warn_grouped("W-0670", solve=s.solve_name, why=again.status, details=f"in '{s.solve_name}': {again.problem}")
                else:
                    integer, sol, prices = sol if s.keep_integer_solution else None, again.solution, again.acceptance
                _phase_prof("after_fixed_integers")
        layer3_plan, guard = scaling.layer3_plan, scaling.guard
        if scaling.recheck is not None and scaling.recheck.called:
            # Report what the recheck used.
            layer3_plan = scaling.recheck.plan
            if scaling.recheck.outcome is not None:
                guard = scaling.recheck.outcome
        _attach_ranges(sol, scaling.ranges_pre if s.reuse else scaling.ranges)
        _phase_prof("unscale_start")
        _autoscale_unscale_post_solve(sol, scaling.layer2_plan, solve_name=s.solve_name, logger=self.state.logger, problem=pb,
                                      flex_data=data)
        _phase_prof("unscale_done")
        if s.reuse:
            if basis_key and sol.optimal:
                self._save_basis(sol, basis_key, s)
            # A relaxation is never used again: the next solve can be the same LP with its integers.  Nor is a model whose integers were fixed.
            self._prior_data, self._prior_fp, self._prior_solver_key = (None, None, None) if relaxed or solved_again else (data, fingerprint, solver_key)

        # Layer 1 (detect): the four coefficient ranges and the trigger, per solve in ``autoscale_<solve>.yaml``.
        _phase_prof("layer1emit_start")
        _autoscale_emit_layer1(
            sol, solve_name=s.solve_name, logger=self.state.logger,
            work_folder=self.state.paths.work_folder if self.state.paths is not None else None,
            layer2_plan=scaling.layer2_plan, layer3_plan=layer3_plan, scaling_config=s.scaling, guard=guard)
        _phase_prof("layer1emit_done")
        self._checkpoint(s, "solve_end", "Solver")
        if acceptance is None:
            acceptance = judge(sol)
        if not solved_again and s.solver.name == "highs":
            bound = _cost_bound(sol, highs_options, s.objective_scale)
        first = first and acceptance.model_status != "kOptimal"
        outcome = SolveOutcome(data, sol, acceptance, reused, highs_options, row_keys, started, ended, scaling.print_line, relaxed, fixed, first,
                               None if fixed else bound, prices, prices_seconds)
        if integer is None:
            return outcome
        # Its model is that of the LP now.  It can become the result, whose writers ask for a handle.
        integer = copy.copy(integer)
        integer.highs = _SolHighsShim(col_value=integer.col_value, col_dual=integer.col_dual, row_dual=integer.row_dual, dual_valid=False)
        _autoscale_unscale_post_solve(integer, scaling.layer2_plan, solve_name=s.solve_name, logger=self.state.logger, problem=pb, flex_data=data)
        return replace(outcome, integer=replace(outcome, solution=integer, prices=None))

    def _checkpoint(self, s: SolveSettings, stage: str, label: str) -> None:
        if s.memory_recorder is not None:
            s.memory_recorder.checkpoint(stage, self.state.logger, user_label=label)

    # --- the LP -----------------------------------------------------------

    @staticmethod
    def _fingerprint_of(data) -> tuple:
        from flextool.engine.solve._warm import _fingerprint

        return _fingerprint(data)

    def _can_reuse(self, data, s: SolveSettings, fingerprint: tuple, solver_key: tuple) -> bool:
        """The kept LP is the one that *data* and the settings would build (:mod:`flextool.engine.solve._warm`)."""
        from flextool.engine.solve._warm import _apply_warm_updates, _IncompatibleUpdate

        if self._warm_problem is None or self._prior_data is None or self._prior_fp != fingerprint:
            return False
        if s.relax_integers and _to_relax(self._warm_problem.problem, s.keep_integers):
            return False
        if self._prior_solver_key != solver_key:
            self.run_state.logger.debug(
                "warm reuse fell back to COLD REBUILD for %s: the solver configuration differs from the previous sub-solve "
                "(solver options / scaling / user_bound_scale / objective scale)", s.solve_name)
            return False
        try:
            _apply_warm_updates(self._warm_problem, self._prior_data, data)
        except _IncompatibleUpdate as exc:
            # The normal outcome for every roll (``dt`` shifts), so a debug line; it names the first differing field.
            _log_cold_rebuild(self.run_state.logger, self._cold_rebuild_logged, s.solve_name, str(exc))
            return False
        return True

    def _build(self, data, s: SolveSettings) -> "Problem":
        """A new LP of *data*, without solver options; kept in ``_warm_problem`` when it can be reused."""
        _phase_prof("build_start")
        if s.reuse:
            from flextool.engine.solve._warm import _build_warm_problem

            self._warm_problem = _build_warm_problem(data, scale_the_objective=s.objective_scale, solver_options=None,
                                                     solve_name=s.solve_name)
            pb = self._warm_problem.problem
        else:
            from polar_high import Problem

            from flextool.engine.model.core import build_flextool

            pb = Problem()
            build_flextool(pb, data, scale_the_objective=s.objective_scale, solve_name=s.solve_name)
        if s.pinned_investments is not None:
            # In the model's own units, before Layer 2 scales the columns.
            from flextool.engine.solve._benders_final import pin_invest_decisions
            pin_invest_decisions(pb, s.pinned_investments)
        _phase_prof("build_done")
        self._checkpoint(s, "lp_build_end", "Matrix built by polar-high")
        return pb

    # --- scaling ----------------------------------------------------------

    def _scale(self, pb: "Problem", s: SolveSettings, mark) -> _Scaling:
        """Layer 2 (factors per quantity type) and Layer 3 (HiGHS' own scaling options) on the new LP *pb*.

        The decision is made once per LP shape (:func:`_autoscale_lp_shape_signature`: matrix shape and layout per family,
        which stays the same over the rolls of a solve) and replayed on later LPs of that shape, without the walk over all
        coefficients that made a memory peak per roll.  ``FLEXTOOL_DISABLE_AUTOSCALE_CACHE=1`` decides anew each time."""
        logger, name = self.state.logger, s.solve_name
        # Fixed integers are other bounds in an LP of the same shape: it decides for itself.
        key = None if _autoscale_disable_cache() else (_autoscale_lp_shape_signature(pb, s.base_name), s.fixed_integers is not None)
        entry = self._autoscale_shape_cache.get(key) if key is not None else None
        _phase_prof("autoscale_l2_start")
        if entry is not None:
            layer2 = _autoscale_apply_layer2_from_cache(pb, entry, solve_name=name, logger=logger)
            mark("layer2_applied_cached", n_cstrs=len(pb._cstrs), n_vars=len(pb._vars))
            _phase_prof("autoscale_l3_start")
            layer3 = _autoscale_apply_layer3_from_cache(pb, entry, solve_name=name, logger=logger)
            mark("layer3_applied_cached")
            _phase_prof("autoscale_summary_start")
            mark("ranges_post_cached", ranges_post_ran=str(entry.ranges_post is not None))
            return _Scaling(layer2, layer3, entry.ranges_pre, entry.ranges_post, cache_entry=entry, replayed=True)

        layer2, ranges_pre = _autoscale_apply_layer2_pre_solve(pb, solve_name=name, logger=logger, scaling_config=s.scaling)
        mark("layer2_applied", n_cstrs=len(pb._cstrs), n_vars=len(pb._vars))
        _phase_prof("autoscale_l3_start")
        readout: dict = {}
        layer3 = _autoscale_apply_layer3_pre_solve(
            pb, layer2_plan=layer2, solve_name=name, logger=logger, scaling_config=s.scaling, ranges_pre=ranges_pre,
            readout=readout)
        mark("layer3_applied")
        _phase_prof("autoscale_summary_start")
        # The readout that Layer 3 decided on (no second walk), shown where the trigger fired.
        read = readout.get("ranges")
        ranges_post = read if ranges_pre is not None and ranges_pre.trigger else None
        mark("ranges_post_computed", ranges_post_ran=str(ranges_post is not None))
        if key is not None:
            entry = self._autoscale_shape_cache[key] = _AutoscaleShapeCacheEntry(
                layer2_exponents=dict(layer2.type_exponents) if layer2 is not None else None,
                layer2_buckets_before=dict(layer2.type_buckets_before) if layer2 is not None else {},
                layer2_buckets_after=dict(layer2.type_buckets_after) if layer2 is not None else {},
                layer3_plan=layer3, ranges_pre=ranges_pre, ranges_post=ranges_post)
        return _Scaling(layer2, layer3, ranges_pre, ranges_post, readout=read, cache_entry=entry)

    def _guard(self, pb: "Problem", s: SolveSettings, scaling: _Scaling, commercial: "list | None") -> None:
        """Judge the scaled LP before any solver runs, print the summary, write the report, and raise when the guard says so.

        A new decision is judged from Layer 3's readout.  A replayed one keeps its outcome, and this LP is rechecked from its
        own ranges when polar-high builds it for HiGHS (``pre_run_check``: at the first build of a WarmProblem, in
        ``Problem.solve`` and in the ``write_mps`` of --save-memory)."""
        if scaling.replayed:
            scaling.guard = scaling.cache_entry.guard
            if scaling.layer3_plan is not None and s.solver.name == "highs":
                scaling.recheck = _AutoscaleRollRecheck(
                    pb, plan=scaling.layer3_plan, config=s.scaling, mode=_autoscale_resolve_guard_mode(self.run_options),
                    solve_name=s.roll_label, base_solve=s.base_name, layer2_applied=scaling.layer2_plan is not None)
        else:
            scaling.guard = _autoscale_guard_check(
                pb, ranges=scaling.readout, ranges_pre=scaling.ranges_pre, layer2_plan=scaling.layer2_plan,
                layer3_plan=scaling.layer3_plan, solve_name=s.solve_name, run_options=self.run_options,
                scaling_config=s.scaling, logger=self.state.logger, solver=s.solver.name, commercial_options=commercial)
            if scaling.cache_entry is not None:
                scaling.cache_entry.guard = scaling.guard
        print_line = partial(
            _autoscale_emit_console_summary,
            ranges_pre=scaling.ranges_pre, ranges_post=scaling.ranges_post, layer2_plan=scaling.layer2_plan,
            layer3_plan=scaling.layer3_plan, solve_name=s.base_name, already_emitted=self._autoscale_summary_emitted,
            memrec=None if s.hold_scaling_line else s.memory_recorder, logger=self.state.logger, scaling_config=s.scaling,
            guard=scaling.guard)
        if s.hold_scaling_line:
            scaling.print_line = print_line
        else:
            print_line()
        _autoscale_write_presolve_report(
            solve_name=s.solve_name, logger=self.state.logger, work_folder=self.state.paths.work_folder,
            ranges=scaling.ranges, layer2_plan=scaling.layer2_plan, layer3_plan=scaling.layer3_plan, guard=scaling.guard,
            scaling_config=s.scaling)
        # Outside every ``except``: an error stops the run here, before a solver runs.
        _autoscale_enforce_guard(scaling.guard, base_solve=s.base_name)
        _phase_prof("autoscale_done")

    # --- the solver -------------------------------------------------------

    def _commercial_options(self, pb: "Problem", s: SolveSettings) -> "list | None":
        """The parameters that the commercial solver of *s* gets; None for a solver without a list of them."""
        from flextool.engine.solve._solver_dispatch import (
            _PARAM_MAP,
            commercial_opt_file_layer,
            resolve_commercial_options,
        )

        if s.solver.name not in _PARAM_MAP:
            return None
        paths = self.run_state.paths
        text, label, untrusted = commercial_opt_file_layer(
            s.solver.name, solver_option_files=paths.solver_option_files, solver_config_dir=paths.solver_config_dir,
            run_options=self.run_options)
        return resolve_commercial_options(
            s.solver.name, opt_file=label, opt_text=text, opt_untrusted=untrusted, solver_config=s.solver,
            run_options=self.run_options, solve_name=s.solve_name, logger=self.run_state.logger,
            is_mip=problem_is_mip(getattr(pb, "_vars", None)))

    def _solver_args_line(self, pb: "Problem", s: SolveSettings, commercial: "list | None", own: dict) -> "str | None":
        """The echo of the options the solver gets, so that a run can be repeated from its log alone: all layers merged
        (``highs.opt`` < ``solver_mip_gap`` < ``solver_arguments`` < flags), without FlexTool's own determinism and scale
        keys; *own*: those of this kind of solve.  A commercial solver's are in its own names; values in currency are shown as given and as the solver gets
        them, scaled when the option file is written."""
        if s.solver.name == "highs":
            touched = _solve_highs_options(self.run_state, s.solve_name, baseline=None) | own
            first = self.run_state.solve.solver_settings.arguments.get(s.solve_name, {})
            return _format_solver_args_line(touched, prefer_first=list(first or {}),
                                            translated=_highs_echo_translations(pb, touched))
        if commercial is None:
            return None
        _, translated = _objective_options.translate_for_solver(pb, s.solver.name, "mps", commercial)
        return _format_solver_args_line({o.name: o.value for o in commercial}, solver=s.solver.name,
                                        translated=_objective_options.echo_values(translated))

    def _solve_once(self, pb: "Problem", s: SolveSettings, commercial: "list | None",
                    before_run: "Callable[..., Any] | None", *, second: "Callable[..., dict] | None", keep_basis: bool):
        """The solution of an LP that nothing reuses: HiGHS in this process or, with --save-memory, in a child; a commercial
        program.  *second*: what the child needs to solve a problem with integers again (:func:`for_the_child`).  *keep_basis* False: neither takes nor leaves a basis for ``--warm-start``, which goes by names:
        a problem with integers has those of its relaxation, and its basis is that of a node of the search."""
        from flextool.engine.solve._solver_dispatch import run_one_solve

        paths, run_options = self.run_state.paths, self.run_options
        if not keep_basis:
            options = _run_options_or_env(run_options)
            run_options = replace(options, resolved={**options.resolved, "warm_start": replace(options.get("warm_start"), value=False)})
        return run_one_solve(
            pb, s.solver, logger=self.run_state.logger, save_memory=s.save_memory, solve_name=s.solve_name,
            work_folder=paths.work_folder, run_options=run_options, solver_config_dir=paths.solver_config_dir,
            commercial_options=commercial, solver_option_files=paths.solver_option_files, pre_run_check=before_run, second_solve=second)

    # --- the basis cache (--warm-start) -----------------------------------
    # Keyed on the exact set of names, so a roll starts only from the same roll of an earlier run, never from the previous
    # roll.  A failure here never fails a solve: it is noted (W-0550) and the solve starts cold.

    def _load_basis(self, pb: "Problem", s: SolveSettings) -> "str | None":
        """Give the kept LP the basis of an earlier solve of the same names, from this run or the cache folder.  Returns the
        key to save its own under; None while the cache is off.

        After Layer 2: the key does not depend on it, and the names assembled for it are used again by the build."""
        from polar_high import NamedBasis

        if not _basis_cache_active(self.run_state.solve.decomposition_for(s.base_name), s.solver.name, self.run_options):
            return None
        key = None
        try:
            key = pb.basis_name_fingerprint()
            if key:
                basis = self._inproc_basis_cache.get(key)
                path = _basis_cache_dir(self.state.paths.work_folder, self.run_options) / f"{key}.nbasis"
                if basis is None and path.exists():
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    basis = NamedBasis(col_status=raw["col_status"], row_status=raw["row_status"],
                                       fingerprint=raw["fingerprint"])
                if basis is not None:
                    self._warm_problem.set_named_basis(basis, policy="exact")
                    self.state.logger.debug("in-process warm-basis cache hit %s", key)
        except Exception as exc:  # noqa: BLE001
            self._note_basis(s, exc, step="loaded", effect="solved from scratch")
        return key

    def _save_basis(self, sol, key: str, s: SolveSettings) -> None:
        """Keep the basis of the optimal solution *sol* for a later solve of the same names."""
        try:
            basis = sol.get_named_basis()
            self._inproc_basis_cache[key] = basis
            folder = _basis_cache_dir(self.state.paths.work_folder, self.run_options)
            temporary = folder / f"{key}.nbasis.tmp.{os.getpid()}"
            temporary.write_text(json.dumps({"col_status": basis.col_status, "row_status": basis.row_status,
                                             "fingerprint": basis.fingerprint}), encoding="utf-8")
            os.replace(temporary, folder / f"{key}.nbasis")
            self.state.logger.debug("in-process warm-basis cache captured %s", key)
        except Exception as exc:  # noqa: BLE001
            self._note_basis(s, exc, step="saved", effect="a later solve starts cold")

    def _note_basis(self, s: SolveSettings, exc: Exception, *, step: str, effect: str) -> None:
        self.state.logger.debug("in-process warm-basis not %s (%s)", step, exc)
        # Coded: ``state.logger`` is at ERROR in a cascade.  One line per complete solve.
        run_warnings.warn_grouped("W-0550", solve=s.solve_name, step=step, effect=effect, details=f"in '{s.solve_name}': {exc}")


def _to_relax(pb: "Problem", keep: tuple[str, ...]) -> list:
    """The integer variables of an LP but those of the names *keep*."""
    return [v for name, v in pb._vars.items() if v.integer and v.frame.height > 0 and name not in keep]


def _relax(pb: "Problem", keep: tuple[str, ...]) -> bool:
    """Make them continuous in a new LP; whether it had any.  Before the scaling, which leaves integer columns as they are."""
    integers = _to_relax(pb, keep)
    for v in integers:
        v.integer = False
    return bool(integers)


def integer_values(solution) -> "dict[str, pl.DataFrame]":
    """``{variable: values}`` of the integer variables of a *solution*, as whole numbers, also of those that were fixed for the prices; empty without any."""
    integers = integer_variables(solution)
    return {name: solution.value(name).with_columns(pl.col("value").round()) for name, v in solution._vars.items() if name in integers and v.frame.height > 0}


def _fix(pb: "Problem", values: "dict[str, pl.DataFrame]") -> None:
    """Fix every integer variable of a new LP to its value (:func:`integer_values`).  They stay integer, so the same rules of acceptance hold as for the
    problem itself: a solve that a limit stops with a solution is accepted, which an LP is not.  The prices come from a solve after it, as for any problem with integers."""
    for name, v in pb._vars.items():
        if not v.integer or v.frame.height == 0:
            continue
        if name not in values:
            raise ValueError(f"there are no values to fix the integers of {name} to")
        keys = list(v.dims)
        fixed = v.frame.select(keys).join(values[name], on=keys, how="left", maintain_order="left")["value"].to_numpy()
        if len(fixed) != v.frame.height or np.isnan(fixed).any():
            raise ValueError(f"the values of {name} are not those of its columns")
        v.lower = np.clip(fixed, v.col_lower(), v.col_upper()).astype(np.float64)       # a tolerance of the solver
        v.upper = v.lower.copy()
    pb._canonical_dirty = True          # as in _benders_final.pin_invest_decisions


def _by_column_name(values: "dict[str, pl.DataFrame]") -> dict[str, float]:
    """``{column: value}``, the columns named as in the LP."""
    out: dict[str, float] = {}
    for name, frame in values.items():
        keys = [c for c in frame.columns if c != "value"]
        columns = frame.select(pl.format("{}[{}]", pl.lit(name), pl.concat_str(pl.col(keys).cast(pl.String), separator=",")) if keys else pl.lit(name))
        out.update(zip(columns.to_series().to_list(), frame["value"].to_list()))
    return out


def _cost_bound(sol, highs_options: dict, objective_scale: float) -> "CostBound | None":
    """The bound that HiGHS proved for a problem with free integers; None without one or with an option that cuts the search off at a cost."""
    if not problem_is_mip(sol._vars) or _COST_STOPS & highs_options.keys():
        return None
    diagnostics = diagnostics_of(sol)
    gap = getattr(sol, "shim_mip_gap", None) if diagnostics is None else diagnostics.mip_gap
    if gap is None or not math.isfinite(gap):
        return None
    cost = cost_of(sol)
    absolute = float(highs_options["mip_abs_gap"]) * objective_scale if "mip_abs_gap" in highs_options else _objective_options.HIGHS_ABSOLUTE_GAP
    return CostBound(cost - gap * abs(cost), float(highs_options.get("mip_rel_gap", _HIGHS_GAP)), absolute)


def _attach_ranges(sol, ranges: "_AutoscaleRangeReport | None") -> None:
    """The LP's ranges as ``Solution.streamed_lp_ranges``, where Layer 1 and the telemetry read them.  Only polar-high's
    streaming solve sets it itself; a WarmProblem and a subprocess do not."""
    if ranges is None or getattr(sol, "streamed_lp_ranges", None) is not None:
        return
    try:
        sol.streamed_lp_ranges = {"matrix": ranges.matrix, "cost": ranges.cost, "col_bound": ranges.bound,
                                  "row_bound": ranges.rhs}
    except Exception:  # pragma: no cover — Solution may forbid the assignment in a future polar-high
        pass


def _no_marks(phase: str, **extras) -> None:
    return None


def _rss_marks() -> "Callable[..., None]":
    """``FLEXTOOL_AUTOSCALE_PROFILE=1``: a function that writes the process' memory at each step between the build and the
    solver to stderr, in the format of polar-high's ``POLAR_HIGH_WRITE_MPS_PROFILE``.  Running out of memory there is seen
    by neither that profile nor the memory recorder.  Without the variable it does nothing."""
    if os.environ.get("FLEXTOOL_AUTOSCALE_PROFILE") != "1":
        return _no_marks
    try:
        import psutil
    except ImportError:
        print("FLEXTOOL_AUTOSCALE_PROFILE=1 but psutil not installed; profiling disabled.", file=sys.stderr, flush=True)
        return _no_marks
    process, begin = psutil.Process(), time.monotonic()
    last = process.memory_info().rss / (1024 ** 3)

    def mark(phase: str, **extras) -> None:
        nonlocal last
        rss = process.memory_info().rss / (1024 ** 3)
        more = "".join(f"\t{k}={v}" for k, v in extras.items())
        print(f"[autoscale profile]\tphase={phase}\trss_gb={rss:.2f}\tdelta_gb={rss - last:+.2f}"
              f"\twall_s={time.monotonic() - begin:.2f}{more}", file=sys.stderr, flush=True)
        last = rss

    mark("enter")
    return mark
