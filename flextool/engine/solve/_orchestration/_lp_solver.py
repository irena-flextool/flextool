"""One solve of a sub-solve: build the LP from its data, scale it, solve it, bring the solution back to the model's own
units and judge it.  :class:`LpSolver` does it on the path that keeps the LP for reuse and on the cold one; the caller
(:mod:`._cascade`) prepares the data and does everything that comes after an accepted or rejected outcome."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from flextool import run_warnings
from flextool.engine.solve._acceptance import (
    classify_acceptance,
)
from flextool.engine.solve import _objective_options
from flextool.engine.input._solve_state import RunnerState
from flextool.engine.autoscale import (
    Layer2Plan as _AutoscaleLayer2Plan,
    RangeReport as _AutoscaleRangeReport,
    RollRecheck as _AutoscaleRollRecheck,
    enforce_scaling_guard as _autoscale_enforce_guard,
    resolve_guard_mode as _autoscale_resolve_guard_mode,
)

if TYPE_CHECKING:
    from polar_high import NamedBasis, WarmProblem
    from polar_high.autoscale import ScalingConfig

    from flextool.engine.input._solver_settings import SolverConfig
    from flextool.engine.solve._acceptance import Acceptance

from flextool.engine.solve._orchestration._highs_options import (
    _baseline_highs_options,
    _basis_cache_active,
    _basis_cache_dir,
    _format_solver_args_line,
    _highs_echo_translations,
    _log_cold_rebuild,
    _print_solver_args,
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
    #: ``{variable: values}``: the investment decisions of this LP are fixed to them.
    pinned_investments: "dict | None" = None
    #: Gets the memory checkpoints of the build and the solve; None: no checkpoint for this sub-solve.
    memory_recorder: Any = None


@dataclass(frozen=True)
class SolveOutcome:
    """A finished solve, accepted or not (``acceptance.accepted``), its solution in the model's own units.

    ``started`` / ``ended``: ``time.perf_counter`` around the solver.  ``highs_options``: those the LP was built with.
    """

    solution: Any
    acceptance: "Acceptance"
    reused: bool
    highs_options: dict
    row_keys: "dict | None"
    started: float
    ended: float


@dataclass(frozen=True)
class _Solved:
    """A solution in the model's own units with what the report and the acceptance need of its LP."""

    solution: Any
    highs_options: dict
    row_keys: "dict | None"
    started: float
    ended: float
    layer2_plan: Any
    layer3_plan: Any
    ranges_post: Any
    guard: Any
    reused: bool


class LpSolver:
    """Builds and solves the LPs of a run.

    :meth:`solve` can be called several times for one sub-solve, each time with other data; it knows nothing of why.
    Between the calls the object keeps what the next LP can use: the last LP itself, the scaling decisions per LP shape
    and the bases.

    *run_state* is the run's outer state (solver settings, option files, the logger that is not silenced), *state* the
    runner's (work folder, the logger held at ERROR).  *before_new_lp* (called with the solve's name) runs when the last LP
    is released and before a new reusable one is built: it lets go of the solutions that still hold a HiGHS model.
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
        # Warm-path autoscale plan cache: Layer 2 writes side
        # vectors on the Problem at first-build; the WarmProblem's
        # canonical matrix bakes them in.  A reuse solves exactly the
        # LP it was built for (identical sub-solve, nothing pushed), so
        # the plan stays exact.  It is needed on every warm solve so
        # :func:`_autoscale_unscale_post_solve` can restore the
        # solution to physical coordinates.  Cleared whenever
        # ``self._warm_problem`` is dropped.
        self._autoscale_warm_layer2_plan: "_AutoscaleLayer2Plan | None" = None
        # Cache of the pre-Layer-2 RangeReport from the warm first
        # build, surfaced as ``Solution.streamed_lp_ranges`` after
        # every warm solve so downstream telemetry (the LP-bound-
        # range smoke in ``test_invest_chain_regression``, the
        # autoscale Layer-1 YAML) sees the same four (min, max)
        # pairs the autoscaler decided on.  Mirrors the cold path's
        # post-``run_one_solve`` ``sol.streamed_lp_ranges = …``
        # assignment (see the longer comment around the cold-path
        # write below); dropped together with the warm problem.
        self._autoscale_warm_ranges_pre: (
            "_AutoscaleRangeReport | None"
        ) = None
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

    def release(self) -> None:
        """Drop the previous in-process WarmProblem and everything tied
        to it (Layer-2 plan, cached ranges, the prior sub-solve's data,
        fingerprint and solver key).  Called before every LP that is not
        a reuse of it: a fresh warm build, a cold / subprocess build
        (non-HiGHS solver, save-memory) and a Benders solve.  Its HiGHS
        instance (``WarmProblem._h``) is not released by the parked
        ``Solution.highs`` loop, so keeping it would let two LPs coexist."""
        self._warm_problem = None
        self._autoscale_warm_layer2_plan = None
        self._autoscale_warm_ranges_pre = None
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
        done = self._solve_reusable(data, s) if s.reuse else self._solve_cold(data, s)
        # autoscale Layer 1 (detect) — log the four LP coefficient
        # ranges + trigger flag now that ``streamed_lp_ranges`` is
        # populated.  Detection only; Layer 2 / Layer 3 act elsewhere.
        _phase_prof("layer1emit_start")
        _autoscale_emit_layer1(
            done.solution,
            solve_name=s.solve_name,
            logger=self.state.logger,
            work_folder=self.state.paths.work_folder
            if self.state.paths is not None else None,
            layer2_plan=done.layer2_plan,
            layer3_plan=done.layer3_plan,
            scaling_config=s.scaling,
            guard=done.guard,
        )
        _phase_prof("layer1emit_done")
        # Memory checkpoint after the solve completes.  Fires on
        # level-boundary iters only; on within-group rolling iters
        # the suppressed deltas accumulate into the next emitted
        # group's lines.
        if s.memory_recorder is not None:
            s.memory_recorder.checkpoint(
                "solve_end", self.state.logger,
                user_label="Solver",
            )
        # Accept/reject the solve on its actual solver diagnostics, not
        # a bare ``kOptimal`` check.  An interior-point solve run without
        # crossover (the model generator's ``run_crossover`` choice) can
        # return a feasible, in-practice-optimal primal that HiGHS refuses
        # to *certify* (status Unknown) because postsolve left the dual
        # objective slightly inconsistent.  ``classify_acceptance`` accepts
        # that case (using the feasible primal) while still rejecting
        # genuine failures — and reports only what the diagnostics
        # actually show, never a raw-range scaling guess as the cause.
        acceptance = classify_acceptance(
            done.solution,
            ranges_post=done.ranges_post,
            solve_name=s.solve_name,
            highs_options=done.highs_options if s.solver.name == "highs" else None,
        )
        return SolveOutcome(done.solution, acceptance, done.reused, done.highs_options, done.row_keys, done.started, done.ended)

    def _solve_reusable(self, data, s: SolveSettings) -> "_Solved":
        """Solve *data* on a WarmProblem: the last one when it is the same LP, else a new one."""
        from polar_high import NamedBasis

        from flextool.engine.solve._warm import (
            _IncompatibleUpdate,
            _apply_warm_updates,
            _build_warm_problem,
            _fingerprint,
        )

        # A reused LP has no plan, ranges or guard outcome of its own.
        _autoscale_layer3_plan = _autoscale_ranges_post = _autoscale_guard = _autoscale_hook = _row_keys = None
        warm_used = False
        _solver_args_map = self.run_state.solve.solver_settings.arguments.get(s.solve_name, {})
        fp = _fingerprint(data)
        # Solver configuration of this sub-solve, resolved BEFORE the
        # reuse decision: a reused LP keeps the options, autoscale
        # mode and objective scale of its build, so a sub-solve with
        # other settings must build a new LP.  ``highs_options`` is
        # also what the fresh-build branch below applies.
        highs_options = _solve_highs_options(
            self.run_state, s.solve_name,
            baseline=_baseline_highs_options(scaling_mode=s.scaling.mode),
        )
        solver_key = (
            repr(s.objective_scale),
            repr(s.scaling.mode),
            tuple(sorted((str(k), repr(v)) for k, v in highs_options.items())),
        )
        # Warm-start basis bookkeeping — ``did_fresh_build`` gates
        # the post-solve basis CAPTURE to fresh builds only (a warm
        # reuse re-solves the identical LP, whose basis was already
        # captured at its build); ``fresh_fp`` carries the name-set
        # cache key from the inject block to the capture block.
        # Both are inert unless the basis-cache gate is active.
        did_fresh_build = False
        fresh_fp = None
        tried_warm = (
            self._warm_problem is not None
            and self._prior_data is not None
            and self._prior_fp == fp
        )
        if tried_warm and self._prior_solver_key != solver_key:
            tried_warm = False
            self.run_state.logger.debug(
                "warm reuse fell back to COLD REBUILD for %s: the "
                "solver configuration differs from the previous "
                "sub-solve (solver options / scaling / "
                "user_bound_scale / objective scale)",
                s.solve_name,
            )
        if tried_warm:
            try:
                _apply_warm_updates(self._warm_problem,
                                    self._prior_data, data)
                warm_used = True
            except _IncompatibleUpdate as _warm_exc:
                # The normal outcome for every roll (``dt`` shifts),
                # so a debug line.  The message names the first
                # differing FlexData field.
                _log_cold_rebuild(
                    self.run_state.logger, self.__dict__.setdefault("_cold_rebuild_logged", set()),
                    s.solve_name, str(_warm_exc),
                )
        if not warm_used:
            # Drop the previous WarmProblem BEFORE the new build on
            # every non-reuse path (fingerprint mismatch, solver
            # configuration change, differing field): its HiGHS
            # instance (``WarmProblem._h``) is not released by the
            # ``Solution.highs`` loop below, so keeping it would let
            # two LPs coexist during the build.  The cached Layer 2
            # plan and ranges die with it.
            self.release()
            self._before_new_lp(s.solve_name)
            # Build the warm problem first WITHOUT solver
            # options so we can inspect LP ranges, then push the
            # finalised HiGHS options through ``set_solver_options``
            # on the underlying Problem.
            _phase_prof("build_start")
            self._warm_problem = _build_warm_problem(
                data,
                scale_the_objective=s.objective_scale,
                solver_options=None,
                solve_name=s.solve_name,
            )
            _phase_prof("build_done")
            if s.memory_recorder is not None:
                s.memory_recorder.checkpoint(
                    "lp_build_end", self.state.logger,
                    user_label="Matrix built by polar-high",
                )
            inner_pb = self._warm_problem.problem
            # ``highs_options`` was resolved above, before the reuse
            # decision (it is part of ``solver_key``).
            inner_pb.set_solver_options(highs_options)
            # Autoscale Layer 2 + Layer 3 on the warm-active
            # first-build branch.  Same call sequence as the
            # cold path below — see the longer-form comment
            # there for the rationale.  Skipping these on warm
            # solves used to leave HiGHS staring at an unscaled
            # LP, costing both numerical health and ~tens of GB
            # of internal simplex working set on
            # poorly-conditioned LPs.
            #
            # First-build only: Layer 2 writes side vectors on
            # the Problem and ``WarmProblem._initial_build``
            # bakes them into the canonical matrix.  A reuse
            # solves the identical LP, so no Layer 2 re-apply is
            # needed; ``self._autoscale_warm_layer2_plan`` caches
            # the plan for use by
            # :func:`_autoscale_unscale_post_solve` after every
            # warm solve (first build AND reuses).
            #
            # Per-shape autoscale DECISION cache: keyed on the
            # BUILT LP's structural signature (matrix shape +
            # per-family layout), which is invariant across rolls
            # of the same rolling solve even though
            # ``_fingerprint(data)`` slides (a windowed period/dt
            # field's height tracks the rolling horizon).  On a HIT
            # we replay the cached Layer-2 exponents + Layer-3 plan
            # WITHOUT any ``detect_ranges`` / ``bucket_coefficients``
            # walk (the per-roll multi-GB spike).  A cold rebuild of
            # an already-seen shape (every roll after the first)
            # therefore skips the traversals entirely.
            _shape_key = _autoscale_lp_shape_signature(
                inner_pb, s.base_name,
            )
            _cache_entry = (
                None if _autoscale_disable_cache()
                else self._autoscale_shape_cache.get(_shape_key)
            )
            _l3_readout: dict = {}
            _autoscale_hook = None
            _phase_prof("autoscale_l2_start")
            if _cache_entry is not None:
                # HIT — replay decision, no range walk.
                self._autoscale_warm_layer2_plan = (
                    _autoscale_apply_layer2_from_cache(
                        inner_pb, _cache_entry,
                        solve_name=s.solve_name,
                        logger=self.state.logger,
                    )
                )
                _autoscale_ranges_pre = _cache_entry.ranges_pre
                self._autoscale_warm_ranges_pre = _autoscale_ranges_pre
                _phase_prof("autoscale_l3_start")
                _autoscale_layer3_plan = (
                    _autoscale_apply_layer3_from_cache(
                        inner_pb, _cache_entry,
                        solve_name=s.solve_name,
                        logger=self.state.logger,
                    )
                )
                _autoscale_ranges_post = _cache_entry.ranges_post
                # Replay the first roll's guard outcome; recheck this
                # roll's built LP in WarmProblem's first build.
                _autoscale_guard = _cache_entry.guard
                if _autoscale_layer3_plan is not None:
                    _autoscale_hook = _AutoscaleRollRecheck(
                        inner_pb, plan=_autoscale_layer3_plan,
                        config=s.scaling,
                        mode=_autoscale_resolve_guard_mode(self.run_options),
                        solve_name=s.roll_label,
                        base_solve=s.base_name,
                        layer2_applied=self._autoscale_warm_layer2_plan is not None,
                    )
            else:
                # MISS — run the full traversals, then cache.
                (
                    self._autoscale_warm_layer2_plan,
                    _autoscale_ranges_pre,
                ) = _autoscale_apply_layer2_pre_solve(
                    inner_pb,
                    solve_name=s.solve_name,
                    logger=self.state.logger,
                    scaling_config=s.scaling,
                )
                # Cache the pre-Layer-2 RangeReport so subsequent
                # warm reuses can still attach it as
                # ``Solution.streamed_lp_ranges`` (the cascade only
                # builds the LP once, so the four ranges are
                # invariant across rolls of the same warm problem).
                self._autoscale_warm_ranges_pre = _autoscale_ranges_pre
                _phase_prof("autoscale_l3_start")
                _autoscale_layer3_plan = _autoscale_apply_layer3_pre_solve(
                    inner_pb,
                    layer2_plan=self._autoscale_warm_layer2_plan,
                    solve_name=s.solve_name,
                    logger=self.state.logger,
                    scaling_config=s.scaling,
                    ranges_pre=_autoscale_ranges_pre,
                    readout=_l3_readout,
                )
                # The post-Layer-2 readout Layer 3 decided on, shown by
                # the summary when the trigger fired (as the cold path).
                _autoscale_ranges_post = (
                    _l3_readout.get("ranges")
                    if _autoscale_ranges_pre is not None
                    and _autoscale_ranges_pre.trigger
                    else None
                )
                _autoscale_guard = _autoscale_guard_check(
                    inner_pb, ranges=_l3_readout.get("ranges"),
                    ranges_pre=_autoscale_ranges_pre,
                    layer2_plan=self._autoscale_warm_layer2_plan,
                    layer3_plan=_autoscale_layer3_plan,
                    solve_name=s.solve_name, run_options=self.run_options,
                    scaling_config=s.scaling, logger=self.state.logger,
                )
                if not _autoscale_disable_cache():
                    _l2p = self._autoscale_warm_layer2_plan
                    self._autoscale_shape_cache[_shape_key] = (
                        _AutoscaleShapeCacheEntry(
                            layer2_exponents=(
                                dict(_l2p.type_exponents)
                                if _l2p is not None else None
                            ),
                            layer2_buckets_before=(
                                dict(_l2p.type_buckets_before)
                                if _l2p is not None else {}
                            ),
                            layer2_buckets_after=(
                                dict(_l2p.type_buckets_after)
                                if _l2p is not None else {}
                            ),
                            layer3_plan=_autoscale_layer3_plan,
                            ranges_pre=_autoscale_ranges_pre,
                            ranges_post=_autoscale_ranges_post,
                            guard=_autoscale_guard,
                        )
                    )
            _phase_prof("autoscale_summary_start")
            _autoscale_emit_console_summary(
                ranges_pre=_autoscale_ranges_pre,
                ranges_post=_autoscale_ranges_post,
                layer2_plan=self._autoscale_warm_layer2_plan,
                layer3_plan=_autoscale_layer3_plan,
                solve_name=s.base_name,
                already_emitted=self._autoscale_summary_emitted,
                memrec=s.memory_recorder,
                logger=self.state.logger,
                scaling_config=s.scaling,
                guard=_autoscale_guard,
            )
            _autoscale_write_presolve_report(
                solve_name=s.solve_name, logger=self.state.logger,
                work_folder=self.state.paths.work_folder,
                ranges=_autoscale_ranges_post or _autoscale_ranges_pre,
                layer2_plan=self._autoscale_warm_layer2_plan,
                layer3_plan=_autoscale_layer3_plan,
                guard=_autoscale_guard, scaling_config=s.scaling,
            )
            # Outside every ``except``: an error stops the run here,
            # before HiGHS runs.
            _autoscale_enforce_guard(_autoscale_guard, base_solve=s.base_name)
            _phase_prof("autoscale_done")
            # In-process warm-start basis
            # INJECT (fresh build only).  Keyed on the LP name-set
            # fingerprint, which is Layer-2-invariant, so it is
            # computed HERE — after Layer 2 — to reuse the memoized
            # ``canonicalise`` rather than assemble the names
            # twice.  On a cache hit (in-process dict first, else
            # the on-disk ``<fp>.nbasis``) we record the basis on
            # the WarmProblem; the actual ``setBasis`` fires once
            # in ``_initial_build`` before the first solve and
            # safely falls back to a cold solve on any fingerprint
            # mismatch.  Warm-start must NEVER break a solve, so
            # every step here is defensive — any failure logs and
            # continues cold.
            did_fresh_build = True
            if _basis_cache_active(
                self.run_state.solve.decomposition_for(s.base_name),
                s.solver.name,
                self.run_options,
            ):
                try:
                    fresh_fp = inner_pb.basis_name_fingerprint()
                    if fresh_fp:
                        nb = self._inproc_basis_cache.get(fresh_fp)
                        if nb is None:
                            _bc_dir = _basis_cache_dir(
                                self.state.paths.work_folder,
                                self.run_options,
                            )
                            _nb_path = (
                                _bc_dir / f"{fresh_fp}.nbasis"
                            )
                            if _nb_path.exists():
                                _raw = json.loads(
                                    _nb_path.read_text()
                                )
                                nb = NamedBasis(
                                    col_status=_raw["col_status"],
                                    row_status=_raw["row_status"],
                                    fingerprint=_raw["fingerprint"],
                                )
                        if nb is not None:
                            self._warm_problem.set_named_basis(
                                nb, policy="exact",
                            )
                            self.state.logger.debug(
                                "in-process warm-basis cache hit "
                                "%s", fresh_fp,
                            )
                except Exception as _basis_exc:  # noqa: BLE001
                    self.state.logger.debug(
                        "in-process warm-basis inject skipped "
                        "(%s); solving cold", _basis_exc,
                    )
                    # Coded: ``state.logger`` is at ERROR in a
                    # cascade.  One line per complete solve.
                    run_warnings.warn_grouped(
                        "W-0550", solve=s.solve_name,
                        step="loaded", effect="solved from scratch",
                        details=f"in '{s.solve_name}': "
                                f"{_basis_exc}",
                    )
        # ``WarmProblem.solve`` always keeps the HiGHS instance
        # alive on ``Solution.highs`` — that's the whole point
        # of warm reuse — so the output writer adapter
        # (``write_all_variables`` / ``write_all_handoffs``)
        # sees the live solver as it does for cold rebuilds
        # under ``keep_solver=True``.  No extra kwarg required.
        # Blank line so HiGHS' "Running HiGHS …" banner (and the
        # grey solver-output block in the GUI) separates from the
        # scaling/LP-build rows above it.  The sub-solve's coded
        # warnings gathered so far print before it.
        run_warnings.flush()
        print("", flush=True)
        # Echo the effective solver options right before HiGHS'
        # own banner: the full merged, post-precedence set the
        # solver actually received (``highs.opt`` floor ∪
        # ``solver_mip_gap`` ∪ DB ``solver_arguments`` ∪ CLI overrides), so the run is
        # replicable from the log alone.  Resolved with
        # ``baseline=None`` so the engine-internal determinism /
        # scale keys are excluded — only what the operator
        # touched is shown.  Uses ``print`` (not the logger) to
        # sit in the same stdout stream as the blank separator
        # above and HiGHS' native banner below — the GUI's
        # ``execution_window`` parses these printed markers.
        _eff_touched = _solve_highs_options(self.run_state, s.solve_name, baseline=None)
        _sa_line = _format_solver_args_line(
            _eff_touched, prefer_first=list(_solver_args_map or {}),
            translated=_highs_echo_translations(
                self._warm_problem.problem, _eff_touched,
            ),
        )
        _print_solver_args(_sa_line)
        _t_solve_start = time.perf_counter()
        _phase_prof("solve_start")
        # A fresh build replaying a cached plan is rechecked from its
        # own ranges (polar-high runs the hook on the first build only;
        # a reuse solves the LP already checked).
        _warm_hook = _autoscale_hook if did_fresh_build else None
        if _warm_hook is not None:
            try:
                sol = self._warm_problem.solve(pre_run_check=_warm_hook)
            except BaseException:
                # The recheck (or the build after it) stopped the
                # solve: the YAML gets this roll's own verdict.
                _autoscale_report_recheck_stop(
                    _warm_hook, solve_name=s.solve_name,
                    logger=self.state.logger,
                    work_folder=self.state.paths.work_folder,
                    ranges=_autoscale_ranges_post or _autoscale_ranges_pre,
                    layer2_plan=self._autoscale_warm_layer2_plan,
                    scaling_config=s.scaling,
                )
                raise
            if _warm_hook.called:
                _autoscale_layer3_plan = _warm_hook.plan
                if _warm_hook.outcome is not None:
                    _autoscale_guard = _warm_hook.outcome
        else:
            sol = self._warm_problem.solve()
        if s.keep_row_keys:
            # A WarmProblem keeps its constraint families alive.
            _row_keys = self._warm_problem.problem.cstr_index()
        _t_solve_end = time.perf_counter()
        _phase_prof("after_solve")
        # Attach the cached pre-Layer-2 RangeReport as
        # ``streamed_lp_ranges`` on the warm Solution so the
        # Layer-1 emit hook and downstream telemetry
        # (e.g. ``test_invest_chain_lp_bound_range_smoke``) see
        # the four (min, max) pairs the autoscaler decided on.
        # ``WarmProblem.solve`` returns a bare Solution with no
        # streamed ranges of its own — the polar-high in-process
        # streaming-solve path that populates that attribute is
        # bypassed when HiGHS' ``Highs.run`` is invoked directly
        # on the live instance, so the warm path has to surface
        # the ranges itself.  Mirrors the cold-path assignment
        # below (search for ``sol.streamed_lp_ranges = {``).
        _warm_ranges = self._autoscale_warm_ranges_pre
        if (
            _warm_ranges is not None
            and getattr(sol, "streamed_lp_ranges", None) is None
        ):
            try:
                sol.streamed_lp_ranges = {
                    "matrix": _warm_ranges.matrix,
                    "cost": _warm_ranges.cost,
                    "col_bound": _warm_ranges.bound,
                    "row_bound": _warm_ranges.rhs,
                }
            except Exception:  # pragma: no cover — Solution may
                # forbid the assignment in a future polar-high
                pass
        # Eager unscale on every warm solve (first-build AND
        # reuses) so output writers see physical-coordinate
        # primal / duals / reduced costs.  No-op when the
        # cached plan is None (Layer 2 was off or didn't
        # trigger at first-build).
        _phase_prof("unscale_start")
        _autoscale_unscale_post_solve(
            sol, self._autoscale_warm_layer2_plan,
            solve_name=s.solve_name,
            logger=self.state.logger,
            problem=self._warm_problem.problem,
            flex_data=data,
        )
        _phase_prof("unscale_done")
        # In-process warm-start basis CAPTURE
        # (fresh build only).  ``sol.highs`` is the live retained
        # handle (``WarmProblem.solve`` always keeps the solver),
        # so ``get_named_basis`` succeeds.  Persist atomically to
        # the shared cache dir so a later cross-run solve of the
        # same structural model can inject it (UC2 sweep / UC3
        # resume).  Never capture on the warm-reuse branch
        # (``did_fresh_build`` stays False there) — the LP is the
        # one captured at its build and is already optimally warm.
        # The cache is keyed on the exact name set, so a roll is
        # warm-started only from the same roll of an earlier run,
        # never from the previous roll (whose labels differ).
        # Capture failure is non-fatal (log + continue).  Only an
        # optimal solve's basis is a seed: a solve stopped by a limit
        # (kept or rejected by the acceptance check below) is not.
        if (
            did_fresh_build
            and sol.optimal
            and fresh_fp
            and _basis_cache_active(
                self.run_state.solve.decomposition_for(s.base_name),
                s.solver.name,
                self.run_options,
            )
        ):
            try:
                nb_out = sol.get_named_basis()
                self._inproc_basis_cache[fresh_fp] = nb_out
                _bc_dir = _basis_cache_dir(
                    self.state.paths.work_folder,
                    self.run_options,
                )
                _tmp = (
                    _bc_dir
                    / f"{fresh_fp}.nbasis.tmp.{os.getpid()}"
                )
                _tmp.write_text(json.dumps({
                    "col_status": nb_out.col_status,
                    "row_status": nb_out.row_status,
                    "fingerprint": nb_out.fingerprint,
                }))
                os.replace(
                    _tmp, _bc_dir / f"{fresh_fp}.nbasis",
                )
                self.state.logger.debug(
                    "in-process warm-basis cache captured %s",
                    fresh_fp,
                )
            except Exception as _basis_exc:  # noqa: BLE001
                self.state.logger.debug(
                    "in-process warm-basis capture skipped (%s)",
                    _basis_exc,
                )
                run_warnings.warn_grouped(
                    "W-0550", solve=s.solve_name,
                    step="saved", effect="a later solve starts cold",
                    details=f"in '{s.solve_name}': "
                            f"{_basis_exc}",
                )
        self._prior_data = data
        self._prior_fp = fp
        self._prior_solver_key = solver_key
        return _Solved(sol, highs_options, _row_keys, _t_solve_start, _t_solve_end, self._autoscale_warm_layer2_plan, _autoscale_layer3_plan,
                       _autoscale_ranges_post, _autoscale_guard, reused=warm_used)

    def _solve_cold(self, data, s: SolveSettings) -> "_Solved":
        """Solve *data* on an LP that nothing reuses: a commercial solver, --save-memory, pinned investments."""
        from polar_high import Problem

        from flextool.engine.model.core import build_flextool

        _row_keys = None
        _solver_args_map = self.run_state.solve.solver_settings.arguments.get(s.solve_name, {})
        # Not warm-active (non-HiGHS solver, save-memory, warm=False):
        # this LP is built cold, so the previous WarmProblem is no
        # reuse source; release it before the build.
        self.release()
        pb = Problem()
        _phase_prof("build_start")
        build_flextool(pb, data, scale_the_objective=s.objective_scale, solve_name=s.solve_name)
        if s.pinned_investments is not None:
            # In the model's own units, before Layer 2 scales the columns.
            from flextool.engine.solve._benders_final import pin_invest_decisions
            pin_invest_decisions(pb, s.pinned_investments)
        _phase_prof("build_done")
        if s.memory_recorder is not None:
            s.memory_recorder.checkpoint(
                "lp_build_end", self.state.logger,
                user_label="Matrix built by polar-high",
            )
        highs_options = _solve_highs_options(
            self.run_state, s.solve_name,
            baseline=_baseline_highs_options(scaling_mode=s.scaling.mode),
        )
        pb.set_solver_options(highs_options)
        # ── DIAGNOSTIC: per-substep RSS in the pre-write_mps gap ──
        # OOM in this gap (post "Matrix built", pre write_mps) is
        # invisible to both ``_MemoryRecorder`` (single checkpoint
        # for "Matrix built") and ``POLAR_HIGH_WRITE_MPS_PROFILE``
        # (only fires inside write_mps).  This closure samples
        # ``psutil.Process().memory_info().rss`` at each substep
        # below and writes to stderr in the same format as the
        # polar-high profile.  Activate with
        # ``FLEXTOOL_AUTOSCALE_PROFILE=1``; zero overhead when off.
        _autoscale_profile = (
            os.environ.get("FLEXTOOL_AUTOSCALE_PROFILE") == "1"
        )
        if _autoscale_profile:
            try:
                import psutil as _psutil
                _ap_proc = _psutil.Process()
                _ap_t0 = time.monotonic()
                _ap_prev = _ap_proc.memory_info().rss / (1024 ** 3)
                import sys as _sys
                def _ap(phase: str, **extras) -> None:
                    nonlocal _ap_prev
                    rss = _ap_proc.memory_info().rss / (1024 ** 3)
                    delta = rss - _ap_prev
                    wall = time.monotonic() - _ap_t0
                    sign = "+" if delta >= 0 else ""
                    extras_str = "\t".join(
                        f"{k}={v}" for k, v in extras.items()
                    )
                    print(
                        f"[autoscale profile]\tphase={phase}\t"
                        f"rss_gb={rss:.2f}\tdelta_gb={sign}{delta:.2f}"
                        f"\twall_s={wall:.2f}"
                        + (f"\t{extras_str}" if extras_str else ""),
                        file=_sys.stderr, flush=True,
                    )
                    _ap_prev = rss
                _ap("enter")
            except ImportError:
                _autoscale_profile = False
                print(
                    "FLEXTOOL_AUTOSCALE_PROFILE=1 but psutil not "
                    "installed; profiling disabled.",
                    file=__import__("sys").stderr, flush=True,
                )
        # autoscale Layer 2 (semantic per-type) pre-solve apply.
        # Trigger gate is the same Layer-1 four-range readout —
        # see ``_autoscale_apply_layer2_pre_solve``.  Plan is
        # consumed by ``_autoscale_unscale_post_solve`` once the
        # solve returns so downstream output writers see the
        # un-scaled solution.
        # Per-shape autoscale DECISION cache (cold ``warm=False``
        # / save_memory path).  Keyed on the BUILT LP's structural
        # signature (matrix shape + per-family layout), which is
        # invariant across rolls of the same rolling solve even
        # though ``_fingerprint(data)`` slides as the rolling
        # horizon moves.  Cheap to compute (no coefficient walk) so
        # repeated same-shape cold solves replay the cached decision
        # without the per-roll ``detect_ranges`` /
        # ``bucket_coefficients`` traversal.  Honours
        # ``FLEXTOOL_DISABLE_AUTOSCALE_CACHE=1``.
        _cold_key = (
            None if _autoscale_disable_cache()
            else _autoscale_lp_shape_signature(pb, s.base_name)
        )
        _cache_entry = (
            self._autoscale_shape_cache.get(_cold_key)
            if _cold_key is not None else None
        )
        _l3_readout: dict = {}
        _new_cache_entry: "_AutoscaleShapeCacheEntry | None" = None
        _phase_prof("autoscale_l2_start")
        if _cache_entry is not None:
            # HIT — replay decision, NO range walk.
            _autoscale_layer2_plan = _autoscale_apply_layer2_from_cache(
                pb, _cache_entry,
                solve_name=s.solve_name,
                logger=self.state.logger,
            )
            _autoscale_ranges_pre = _cache_entry.ranges_pre
            if _autoscale_profile:
                _ap("layer2_applied_cached",
                    n_cstrs=len(pb._cstrs),
                    n_vars=len(pb._vars))
            _phase_prof("autoscale_l3_start")
            _autoscale_layer3_plan = _autoscale_apply_layer3_from_cache(
                pb, _cache_entry,
                solve_name=s.solve_name,
                logger=self.state.logger,
            )
            if _autoscale_profile:
                _ap("layer3_applied_cached")
            _phase_prof("autoscale_summary_start")
            _autoscale_ranges_post = _cache_entry.ranges_post
            if _autoscale_profile:
                _ap("ranges_post_cached",
                    ranges_post_ran=str(_autoscale_ranges_post is not None))
        else:
            # MISS — run the full traversals, then cache.
            (
                _autoscale_layer2_plan,
                _autoscale_ranges_pre,
            ) = _autoscale_apply_layer2_pre_solve(
                pb,
                solve_name=s.solve_name,
                logger=self.state.logger,
                scaling_config=s.scaling,
            )
            if _autoscale_profile:
                _ap("layer2_applied",
                    n_cstrs=len(pb._cstrs),
                    n_vars=len(pb._vars))
            # Layer 3 (HiGHS-native top-up): set user_objective_scale,
            # user_bound_scale, and simplex_scale_strategy from the
            # post-Layer-2 ranges so HiGHS sees a final LP that is
            # already inside its comfort zone.  Layer 3 is HiGHS-
            # internal (no inverse transform on the solution); the
            # writeModel MPS export remains unscaled.
            _phase_prof("autoscale_l3_start")
            _autoscale_layer3_plan = _autoscale_apply_layer3_pre_solve(
                pb,
                layer2_plan=_autoscale_layer2_plan,
                solve_name=s.solve_name,
                logger=self.state.logger,
                scaling_config=s.scaling,
                ranges_pre=_autoscale_ranges_pre,
                readout=_l3_readout,
            )
            if _autoscale_profile:
                _ap("layer3_applied")
            # Console summary: one user-visible line per base solve
            # describing the autoscaler's pre/post ranges and the
            # Layer 2 / Layer 3 decisions.  Read post-Layer-2 ranges
            # from the (mutated) Problem so the "after" view reflects
            # what HiGHS will see; Layer 3 acts inside HiGHS so its
            # values are surfaced separately in the same line.
            _phase_prof("autoscale_summary_start")
            # The post-Layer-2 readout Layer 3 decided on (no second
            # walk); the summary shows it when the trigger fired.
            _autoscale_ranges_post: "_AutoscaleRangeReport | None" = (
                _l3_readout.get("ranges")
                if _autoscale_ranges_pre is not None and _autoscale_ranges_pre.trigger
                else None
            )
            if _autoscale_profile:
                _ap("ranges_post_computed",
                    ranges_post_ran=str(_autoscale_ranges_post is not None))
            if _cold_key is not None:
                _l2p = _autoscale_layer2_plan
                _new_cache_entry = self._autoscale_shape_cache[_cold_key] = (
                    _AutoscaleShapeCacheEntry(
                        layer2_exponents=(
                            dict(_l2p.type_exponents)
                            if _l2p is not None else None
                        ),
                        layer2_buckets_before=(
                            dict(_l2p.type_buckets_before)
                            if _l2p is not None else {}
                        ),
                        layer2_buckets_after=(
                            dict(_l2p.type_buckets_after)
                            if _l2p is not None else {}
                        ),
                        layer3_plan=_autoscale_layer3_plan,
                        ranges_pre=_autoscale_ranges_pre,
                        ranges_post=_autoscale_ranges_post,
                    )
                )
        # The commercial parameters are resolved before the scaling
        # guard, which judges a commercial solve at the solver's own
        # feasibility tolerance (and prints the ``Solver args`` echo
        # computed here further down, right before the solver).
        _commercial_opts = None
        if s.solver.name != "highs":
            from flextool.engine.solve._solver_dispatch import (
                _PARAM_MAP as _NATIVE_NAMES,
                commercial_opt_file_layer,
                problem_is_mip,
                resolve_commercial_options,
            )
            if s.solver.name in _NATIVE_NAMES:
                _opt_text, _opt_label, _opt_untrusted = commercial_opt_file_layer(
                    s.solver.name,
                    solver_option_files=self.run_state.paths.solver_option_files,
                    solver_config_dir=self.run_state.paths.solver_config_dir,
                    run_options=self.run_options,
                )
                _commercial_opts = resolve_commercial_options(
                    s.solver.name,
                    opt_file=_opt_label,
                    opt_text=_opt_text,
                    opt_untrusted=_opt_untrusted,
                    solver_config=s.solver,
                    run_options=self.run_options,
                    solve_name=s.solve_name,
                    logger=self.run_state.logger,
                    is_mip=problem_is_mip(getattr(pb, "_vars", None)),
                )
                # The values in unscaled currency become the solver's
                # values when the option file is written
                # (``solve_via_subprocess``); the echo shows both.
                _, _commercial_translated = _objective_options.translate_for_solver(
                    pb, s.solver.name, "mps", _commercial_opts,
                )
                _sa_line = _format_solver_args_line(
                    {o.name: o.value for o in _commercial_opts},
                    solver=s.solver.name,
                    translated=_objective_options.echo_values(_commercial_translated),
                )
            else:
                _sa_line = None
        else:
            _eff_touched = _solve_highs_options(self.run_state, s.solve_name, baseline=None)
            _sa_line = _format_solver_args_line(
                _eff_touched, prefer_first=list(_solver_args_map or {}),
                translated=_highs_echo_translations(pb, _eff_touched),
            )
        # Scaling guard (before any solver runs; the raise is outside
        # every ``except``).  First solve of a shape: judged from the
        # Layer 3 readout.  A cache HIT replays that outcome (no walk,
        # no ``locate_extremes``) and rechecks this roll's built LP in
        # polar-high's ``pre_run_check`` (HiGHS only: in-process
        # ``Problem.solve`` and the --save-memory ``write_mps``).
        _autoscale_hook = None
        if _cache_entry is not None:
            _autoscale_guard = _cache_entry.guard
            if (
                _autoscale_layer3_plan is not None
                and s.solver.name == "highs"
            ):
                _autoscale_hook = _AutoscaleRollRecheck(
                    pb, plan=_autoscale_layer3_plan, config=s.scaling,
                    mode=_autoscale_resolve_guard_mode(self.run_options),
                    solve_name=s.roll_label,
                    base_solve=s.base_name,
                    layer2_applied=_autoscale_layer2_plan is not None,
                )
        else:
            _autoscale_guard = _autoscale_guard_check(
                pb, ranges=_l3_readout.get("ranges"),
                ranges_pre=_autoscale_ranges_pre,
                layer2_plan=_autoscale_layer2_plan,
                layer3_plan=_autoscale_layer3_plan,
                solve_name=s.solve_name, run_options=self.run_options,
                scaling_config=s.scaling, logger=self.state.logger,
                solver=s.solver.name,
                commercial_options=_commercial_opts,
            )
            if _new_cache_entry is not None:
                _new_cache_entry.guard = _autoscale_guard
        _autoscale_emit_console_summary(
            ranges_pre=_autoscale_ranges_pre,
            ranges_post=_autoscale_ranges_post,
            layer2_plan=_autoscale_layer2_plan,
            layer3_plan=_autoscale_layer3_plan,
            solve_name=s.base_name,
            already_emitted=self._autoscale_summary_emitted,
            memrec=s.memory_recorder,
            logger=self.state.logger,
            scaling_config=s.scaling,
            guard=_autoscale_guard,
        )
        _autoscale_write_presolve_report(
            solve_name=s.solve_name, logger=self.state.logger,
            work_folder=self.state.paths.work_folder,
            ranges=_autoscale_ranges_post or _autoscale_ranges_pre,
            layer2_plan=_autoscale_layer2_plan,
            layer3_plan=_autoscale_layer3_plan,
            guard=_autoscale_guard, scaling_config=s.scaling,
        )
        _autoscale_enforce_guard(_autoscale_guard, base_solve=s.base_name)
        _phase_prof("autoscale_done")
        if _autoscale_profile:
            _ap("console_summary_done")
        # Multi-solver dispatch.  ``run_one_solve`` calls
        # ``pb.solve(keep_solver=True)`` for the default HiGHS path;
        # routes to
        # ``solve_via_subprocess`` (HiGHS CLI / commercial CLI) on
        # every cold path, which always returns a real
        # ``polar_high.Solution`` with the HiGHS instance read back
        # from the MPS.  The cascade-level SolverConfig lookup uses
        # the active solve name with the standard
        # default-when-absent fallback.
        from flextool.engine.solve._solver_dispatch import (
            run_one_solve,
        )
        _t_solve_start = time.perf_counter()
        # Pre-solve range capture: a subprocess (cold) solve's
        # Solution carries no
        # ``streamed_lp_ranges`` (polar-high populates that
        # during its in-process streaming solve, which the
        # subprocess child doesn't share with us).  Re-use the
        # post-Layer-2 RangeReport already computed above to
        # synthesize the dict :func:`_autoscale_emit_layer1`
        # consumes, so the per-solve ``autoscale_<solve>.yaml``
        # still lands under ``solve_data/``.
        _ranges_for_l1 = _autoscale_ranges_post or _autoscale_ranges_pre
        # Blank line so HiGHS' "Running HiGHS …" banner (and the
        # grey solver-output block in the GUI) separates from the
        # scaling/LP-build rows above it.  The sub-solve's coded
        # warnings gathered so far print before it.
        run_warnings.flush()
        print("", flush=True)
        # Echo the effective solver options right before HiGHS'
        # own banner: the full merged, post-precedence set the
        # solver actually received (``highs.opt`` floor ∪
        # ``solver_mip_gap`` ∪ DB ``solver_arguments`` ∪ CLI overrides), so the run is
        # replicable from the log alone.  Resolved with
        # ``baseline=None`` so the engine-internal determinism /
        # scale keys are excluded — only what the operator
        # touched is shown.  Uses ``print`` (not the logger) to
        # sit in the same stdout stream as the blank separator
        # above and HiGHS' native banner below — the GUI's
        # ``execution_window`` parses these printed markers.
        # A commercial solve echoes the parameters it passes, under
        # their native names (``Solver args (gurobi): ...``), from the
        # same resolved list ``run_one_solve`` hands to the CLI
        # (``_sa_line`` is computed above, before the scaling guard).
        _print_solver_args(_sa_line)
        _phase_prof("solve_start")
        if s.keep_row_keys:
            # Before the solve: it releases ``pb._cstrs``.
            _row_keys = pb.cstr_index()
        try:
            sol = run_one_solve(
                pb, s.solver, logger=self.run_state.logger,
                save_memory=s.save_memory,
                solve_name=s.solve_name,
                work_folder=self.run_state.paths.work_folder,
                run_options=self.run_options,
                solver_config_dir=self.run_state.paths.solver_config_dir,
                commercial_options=_commercial_opts,
                solver_option_files=self.run_state.paths.solver_option_files,
                pre_run_check=_autoscale_hook,
            )
        except BaseException:
            # The roll recheck (in ``Problem.solve`` or the
            # --save-memory ``write_mps``) or the solve after it
            # stopped: the YAML gets this roll's own verdict.
            _autoscale_report_recheck_stop(
                _autoscale_hook, solve_name=s.solve_name,
                logger=self.state.logger,
                work_folder=self.state.paths.work_folder,
                ranges=_ranges_for_l1, layer2_plan=_autoscale_layer2_plan,
                scaling_config=s.scaling,
            )
            raise
        if _autoscale_hook is not None and _autoscale_hook.called:
            # The roll's own recheck: report what it used.
            _autoscale_layer3_plan = _autoscale_hook.plan
            if _autoscale_hook.outcome is not None:
                _autoscale_guard = _autoscale_hook.outcome
        _t_solve_end = time.perf_counter()
        _phase_prof("after_solve")
        # Attach the pre-solve ranges as
        # ``streamed_lp_ranges`` on the Solution so the L1
        # emit hook (which expects a dict per polar-high's
        # in-process contract) sees the four (min, max) pairs
        # the solver actually saw — matrix / cost / col_bound /
        # row_bound, matching ``ranges_from_streamed``'s key
        # contract.
        if (
            _ranges_for_l1 is not None
            and getattr(sol, "streamed_lp_ranges", None) is None
        ):
            try:
                sol.streamed_lp_ranges = {
                    "matrix": _ranges_for_l1.matrix,
                    "cost": _ranges_for_l1.cost,
                    "col_bound": _ranges_for_l1.bound,
                    "row_bound": _ranges_for_l1.rhs,
                }
            except Exception:  # pragma: no cover — Solution may
                # forbid the assignment in a future polar-high
                pass
        # Eager unscale — restore primal / duals / reduced costs
        # to the un-scaled coordinate so output writers and
        # subsequent rolling iterations see physical values.
        _phase_prof("unscale_start")
        _autoscale_unscale_post_solve(
            sol, _autoscale_layer2_plan,
            solve_name=s.solve_name,
            logger=self.state.logger,
            problem=pb,
            flex_data=data,
        )
        _phase_prof("unscale_done")
        return _Solved(sol, highs_options, _row_keys, _t_solve_start, _t_solve_end, _autoscale_layer2_plan, _autoscale_layer3_plan,
                       _autoscale_ranges_post, _autoscale_guard, reused=False)
