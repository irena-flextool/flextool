"""Benders run options and quiet mode: the module logger, the HiGHS log silencing and the
``_resolve_benders_*`` readers of the run options and the machine-local ``FLEXTOOL_BENDERS_*`` environment
knobs.

Part of :mod:`flextool.engine.solve._benders` (see the package docstring)."""
from __future__ import annotations

import logging
import os

from polar_high import WarmProblem, resolve_worker_count

from flextool.run_options import OPTIONS as RUN_OPTIONS
from flextool.run_options import RunOptions
from flextool.run_options import resolve as resolve_run_option


_logger = logging.getLogger(__name__)


def _benders_quiet() -> bool:
    """Whether the per-solve HiGHS native log should be silenced.

    Benders solves a master plus N region subproblems (cold build + a warm
    re-solve per iteration, regions in parallel); leaving HiGHS verbose
    floods the console with many interleaved native logs.  By DEFAULT we
    mute every HiGHS solve and let the orchestrator's per-iteration
    LB/UB/gap log be the visible progress.  Set ``FLEXTOOL_BENDERS_VERBOSE``
    to restore the full native HiGHS output (the pre-silencing behaviour).
    """
    return not os.environ.get("FLEXTOOL_BENDERS_VERBOSE")


def _silence_if_quiet(wp: WarmProblem) -> None:
    """Mute the HiGHS native log on ``wp`` when Benders runs quietly.

    Output-flag persists on the WarmProblem's HiGHS handle across all of
    its subsequent cold / warm / retry solves, so a single call right after
    construction covers the whole lifetime.  Silencing changes no solve
    numerics — results are byte-identical with and without it.
    """
    if _benders_quiet():
        wp.set_output_flag(False)


# ``--benders-workers`` / ``FLEXTOOL_BENDERS_WORKERS`` and ``FLEXTOOL_BENDERS_IN_OUT_WEIGHT`` are run options:
# :mod:`flextool.run_options` parses them, once per run.  Unset / <= 0 workers = auto (min(n_regions, cpu-1));
# ``workers=1`` (or 1 region) keeps the fully-sequential path.


def _benders_run_option(key: str, run_options: RunOptions | None, db=None):
    """Value of the run option *key*: the run's resolved value, else (a direct call) the environment.

    The flag and environment tiers win over the solve's database value *db*.
    """
    if run_options is not None:
        return run_options.with_db(key, db).value
    return resolve_run_option(RUN_OPTIONS[key], db=db).value


def _resolve_benders_workers(n_regions: int, workers, run_options: RunOptions | None = None) -> int:
    """Resolve the effective region-solve worker count.

    Precedence: an explicit ``workers`` argument > the run's ``--benders-workers`` /
    ``FLEXTOOL_BENDERS_WORKERS`` (from *run_options*; ``None`` reads the environment) > the run's thread budget
    ``--threads`` / ``FLEXTOOL_THREADS``, else a Spine Toolbox run's default of 1
    (:func:`flextool._thread_budget.solver_budget`; one region solve per thread: with more than one worker the
    region solves run single-threaded) > auto ``min(n, cpu-1)``.  Clamped to ``[1, n_regions]`` by
    :func:`resolve_worker_count`.  An explicit worker count above the budget is kept, with one warning.
    """
    from flextool._thread_budget import solver_budget

    if workers is None:
        workers = _benders_run_option("benders_workers", run_options)
    budget = _benders_run_option("threads", run_options)
    source = "the run's --threads"
    if budget is None:
        implicit = solver_budget(run_options)
        if implicit is not None and implicit[1] == "toolbox":
            budget, source = implicit[0], "a Spine Toolbox run's default threads"
    if workers is None:
        workers = budget
    elif budget is not None and min(int(workers), n_regions) > int(budget):
        _logger.warning(
            "Benders: --benders-workers %d is more than %s %d; %d region solves run at once",
            int(workers), source, int(budget), min(int(workers), n_regions),
        )
    return resolve_worker_count(n_regions, workers)


# Default trailing window ``K`` for the stall guard: the best feasible cost must
# be frozen (no relative improvement) for this many consecutive iterations
# BEFORE a stall can be declared (in conjunction with a high gap + a blown-up
# incumbent; see :class:`polar_high.StallMonitor`).  Empirical, validated on
# spatial-decomposition traces up to N=10 regions (benign frozen windows there
# are <= 4 iters, so K=8 has a 2x margin).
_STALL_WINDOW_DEFAULT = 8

# Env override for the stall-guard window ``K`` (machine-local; NO schema/DB
# knob — mirrors the ``FLEXTOOL_BENDERS_WORKERS`` design note, avoids another
# migration).  Unset / <= 0 leaves the ``_STALL_WINDOW_DEFAULT``.  This is NOT a
# whole-guard opt-out (a correctness guard must not be disableable): a user who
# genuinely wants more iterations before the guard fires sets this HIGH.
_BENDERS_MAX_STALL_ENV = "FLEXTOOL_BENDERS_MAX_STALL"


def _resolve_benders_max_stall() -> int:
    """Resolve the stall-guard trailing window ``K``.

    Precedence: an explicit positive ``FLEXTOOL_BENDERS_MAX_STALL`` env wins;
    otherwise the ``_STALL_WINDOW_DEFAULT``.  Mirrors
    the run options' rule for a malformed value: it is ignored with a warning, not fatal.
    """
    k = _STALL_WINDOW_DEFAULT
    env = os.environ.get(_BENDERS_MAX_STALL_ENV)
    if env:
        try:
            env_n = int(env)
        except ValueError:
            _logger.warning(
                "Benders: ignoring non-integer %s=%r", _BENDERS_MAX_STALL_ENV, env
            )
        else:
            if env_n > 0:
                k = env_n
    return k


# Env knob for the periodic MASTER CUT COMPACTION threshold (machine-local; NO
# schema/DB knob for the first ship — mirrors ``FLEXTOOL_BENDERS_WORKERS`` /
# ``FLEXTOOL_BENDERS_MAX_STALL``, avoids a migration).  When the master's
# accumulated cut-row count reaches this positive threshold, the master is
# COMPACTED via ``WarmProblem.compact_cuts`` — polar-high classifies each
# retained cut row by PRIMAL slack at the current master optimum, deletes the
# strictly-slack rows in place (LB-preserving, with a verify-restore belt), and
# keeps only the binding ones.  ``0`` / unset = OFF = today's unbounded cut
# growth = byte-identical to the pre-compaction path.  A malformed or negative
# value is IGNORED with a warning (OFF is used), mirroring the sibling resolvers.
_BENDERS_CUT_COMPACT_AT_ENV = "FLEXTOOL_BENDERS_CUT_COMPACT_AT"


def _resolve_benders_cut_compact_at() -> int:
    """Resolve the master cut-compaction threshold.

    Reads ``FLEXTOOL_BENDERS_CUT_COMPACT_AT``: unset or ``0`` (or negative)
    ⇒ ``0`` = OFF (unbounded cut growth, byte-identical to the pre-compaction
    path); a positive integer ⇒ the active cut-row count at which the master is
    compacted (via ``WarmProblem.compact_cuts``) keeping only the
    currently-binding cuts.  A non-integer OR negative value is IGNORED (not
    fatal, warned), mirroring :func:`_resolve_benders_max_stall` EXACTLY,
    including the malformed-value warning branch.
    """
    compact_at = 0
    env = os.environ.get(_BENDERS_CUT_COMPACT_AT_ENV)
    if env:
        try:
            env_n = int(env)
        except ValueError:
            _logger.warning(
                "Benders: ignoring non-integer %s=%r",
                _BENDERS_CUT_COMPACT_AT_ENV, env,
            )
        else:
            if env_n >= 0:
                compact_at = env_n
            else:
                _logger.warning(
                    "Benders: ignoring negative %s=%r (must be >= 0; "
                    "0 = OFF)", _BENDERS_CUT_COMPACT_AT_ENV, env,
                )
    return compact_at


# Default trial-point WINDOW ``W`` for the dominance cut-compaction policy.  The
# ``compact_cuts(policy="dominance")`` selection keeps, per recourse group, the
# oldest max-achiever at EACH of the last ``W`` master trial points — so ``W``
# trades master size (≈ ``W``·regions retained) for convergence robustness (a
# too-small window starves the recourse approximation and stalls).  Empirical
# starting point; tune per model.
_BENDERS_CUT_WINDOW_DEFAULT = 10

# Env override for the dominance-policy trial-point window ``W`` (machine-local;
# NO schema/DB knob — mirrors ``FLEXTOOL_BENDERS_CUT_COMPACT_AT`` /
# ``FLEXTOOL_BENDERS_MAX_STALL``, avoids a migration).  Unset / <= 0 leaves the
# ``_BENDERS_CUT_WINDOW_DEFAULT``; a malformed value is IGNORED with a warning.
_BENDERS_CUT_WINDOW_ENV = "FLEXTOOL_BENDERS_CUT_WINDOW"


def _resolve_benders_cut_window() -> int:
    """Resolve the dominance-policy trial-point window ``W``.

    Reads ``FLEXTOOL_BENDERS_CUT_WINDOW``: an explicit positive value wins;
    otherwise the ``_BENDERS_CUT_WINDOW_DEFAULT``.  Mirrors
    :func:`_resolve_benders_max_stall` EXACTLY, including the
    non-integer-warning branch (a malformed value is ignored, not fatal).
    """
    w = _BENDERS_CUT_WINDOW_DEFAULT
    env = os.environ.get(_BENDERS_CUT_WINDOW_ENV)
    if env:
        try:
            env_n = int(env)
        except ValueError:
            _logger.warning(
                "Benders: ignoring non-integer %s=%r", _BENDERS_CUT_WINDOW_ENV, env
            )
        else:
            if env_n > 0:
                w = env_n
    return w


# Cut-compaction SELECTION POLICY.  ``slack`` (the DEFAULT) drops cuts strictly
# slack at the current optimum — cheap and LB-safe, effective when the master
# carries genuinely-redundant cuts.  ``dominance`` is a NON-DEFAULT alternative
# (env opt-in) that groups cuts by recourse column and keeps only the oldest
# group-max achiever over the trailing window, dropping dominated cuts AND
# degenerate ties; it costs a trial-point sweep + can trigger the verify-restore
# re-solve, and it is INEFFECTIVE where the cuts are load-bearing (a degenerate
# optimum with cheap inter-temporal storage, e.g. the H2-trade N=10 case), so it
# is not the default.  An unrecognised value is IGNORED with a warning.
_BENDERS_CUT_POLICY_DEFAULT = "slack"
_BENDERS_CUT_POLICY_ENV = "FLEXTOOL_BENDERS_CUT_POLICY"


def _resolve_benders_cut_policy() -> str:
    """Resolve the cut-compaction selection policy (``slack`` | ``dominance``).

    Reads ``FLEXTOOL_BENDERS_CUT_POLICY``; a recognised value wins, otherwise the
    ``_BENDERS_CUT_POLICY_DEFAULT`` (``slack``).  An unrecognised value is ignored
    with a warning (not fatal), mirroring the other benders env knobs."""
    policy = _BENDERS_CUT_POLICY_DEFAULT
    env = os.environ.get(_BENDERS_CUT_POLICY_ENV)
    if env:
        if env in ("slack", "dominance"):
            policy = env
        else:
            _logger.warning(
                "Benders: ignoring unrecognised %s=%r (expected 'slack' or "
                "'dominance'); using %r",
                _BENDERS_CUT_POLICY_ENV, env, _BENDERS_CUT_POLICY_DEFAULT,
            )
    return policy


# Env override of the Benders in-out separation weight ``λ`` (machine-local, over the per-solve
# ``solve.benders_in_out_weight``; parsed by :mod:`flextool.run_options`).  ``λ`` is the weight on
# the stable interior CENTRE in ``f_sep = λ·centre + (1-λ)·f_out`` fed to
# :class:`polar_high.InOutStabilizer` (one instance PER REGION).  ``0.0``
# (default) ⇒ OFF: the in-out block is skipped entirely and the loop is
# byte-identical to exact Benders.  ``λ ∈ (0, 1)`` ⇒ ON, larger = more
# stabilisation.  ``λ ≥ 1`` ("never query the master") is non-convergent and
# ``λ < 0`` is meaningless — both are IGNORED with a warning (the solve's value is
# used).
_BENDERS_IN_OUT_WEIGHT_ENV = RUN_OPTIONS["benders_in_out_weight"].env

# Machine-local trust-region stabilizer knob (specs/
# benders_masterfuel_convergence_theory.md §C, RANK 3).  An ABSOLUTE box
# half-width Δ₀ = radius (in normalised coupling-flow units): the value IS the
# box half-width applied to the coupling columns, not a factor on any derived
# scale.  Unset or ``<= 0`` ⇒ trust region OFF ⇒ today's behaviour verbatim
# (byte-identical).  Mutually exclusive with in-out (λ>0).  No DB schema
# parameter yet — productionizing it as a ``solve.*`` parameter is a later
# commit; keeping it a machine-local env avoids migration / autoscale-registry
# churn during proving.
_BENDERS_TRUST_REGION_RADIUS_ENV = "FLEXTOOL_BENDERS_TRUST_REGION_RADIUS"

# Experimental (specs/benders_research_master_stabilization.md §6): which dual
# the region subproblems report for cut slopes.  ``basic`` (default) keeps the
# ``run_crossover=on`` pin — reproducible vertex duals.  ``interior`` solves
# regions with barrier and NO crossover: on a degenerate (storage-flat) optimal
# face the barrier limit is a central point of the optimal-dual face, i.e. an
# "averaged" cut slope instead of an arbitrary vertex choice.  Trade-offs: no
# warm start (every region re-solve is a cold IPM), possible imprecise
# termination (surfaces as the existing not-optimal subproblem error).  Any
# other value is IGNORED with a warning and ``basic`` is used.
_BENDERS_REGION_DUALS_ENV = "FLEXTOOL_BENDERS_REGION_DUALS"


def _resolve_benders_region_duals() -> str:
    """Resolve the region dual mode: ``basic`` (default) or ``interior``."""
    mode = os.environ.get(_BENDERS_REGION_DUALS_ENV, "basic").strip().lower()
    if mode not in ("basic", "interior"):
        _logger.warning(
            "Benders: ignoring unknown %s=%r (must be 'basic' or 'interior')",
            _BENDERS_REGION_DUALS_ENV, mode,
        )
        mode = "basic"
    return mode


def _resolve_benders_in_out_weight(
    db_value: float = 0.0, run_options: RunOptions | None = None,
) -> float:
    """Resolve the Benders in-out separation weight ``λ``.

    A valid ``FLEXTOOL_BENDERS_IN_OUT_WEIGHT`` in ``[0, 1)`` (machine-local; from *run_options*, ``None``
    reads the environment) OVERRIDES the per-solve DB value; otherwise the DB ``db_value`` (the
    ``solve.benders_in_out_weight`` parameter, default ``0.0`` = OFF).  A non-float OR an out-of-``[0, 1)``
    environment value is IGNORED with one warning (by :func:`flextool.run_options.resolve`) and the DB value is
    used: ``λ ≥ 1`` never queries the master (non-convergent) and ``λ < 0`` is meaningless, both config mistakes
    worth surfacing rather than silently clamping.
    """
    return float(_benders_run_option("benders_in_out_weight", run_options, db=db_value))


def _resolve_benders_trust_region_radius() -> float | None:
    """Resolve the machine-local trust-region ABSOLUTE radius, or ``None`` = OFF.

    Reads ``FLEXTOOL_BENDERS_TRUST_REGION_RADIUS`` (machine-local, no DB
    parameter yet).  A valid ``> 0`` float selects the trust-region stabilizer
    with that absolute box half-width (Δ₀ = radius, in normalised coupling-flow
    units); unset, empty, a non-float, or ``<= 0`` ⇒ ``None`` = OFF = today's
    behaviour verbatim (byte-identical).  A non-float or ``<= 0`` value is
    IGNORED (warned, not fatal): ``<= 0`` is the documented OFF sentinel, so it
    degrades to OFF rather than crashing a run.
    """
    env = os.environ.get(_BENDERS_TRUST_REGION_RADIUS_ENV)
    if not env:
        return None
    try:
        radius = float(env)
    except ValueError:
        _logger.warning(
            "Benders: ignoring non-float %s=%r (trust region OFF)",
            _BENDERS_TRUST_REGION_RADIUS_ENV, env,
        )
        return None
    if radius <= 0.0:
        # <= 0 is the OFF sentinel — no warning for the explicit-off case.
        return None
    return radius
