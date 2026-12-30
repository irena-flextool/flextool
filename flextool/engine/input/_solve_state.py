"""Solve-orchestration state types.

Foundation module: every downstream orchestration module (timeline,
recursive solve, stochastic, orchestration loop) needs the exception
classes, ``ActiveTimeEntry`` namedtuple, ``SolveResult`` dataclass and
a slim ``RunnerState`` carrier.  Runs natively on HiGHS via
``polar_high``; per-CLI flags live on the CLI wrapper rather than in
shared state.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    import polars as pl

    from flextool._solver_config_source import SolverOptionFiles
    from flextool.cli._timing import TimingRecorder
    from flextool.engine.input._solve_config import SolveConfig
    from flextool.engine.solve._handoff import SolveHandoff
    from flextool.input_data import InputData
    from flextool.run_options import RunOptions


# ---------------------------------------------------------------------------
# Exception types
# ---------------------------------------------------------------------------


class FlexToolError(Exception):
    """Base exception for FlexTool runner errors."""


class FlexToolConfigError(FlexToolError):
    """Raised for configuration / input data errors."""


class FlexToolSolveError(FlexToolError):
    """Raised for solver execution errors."""


class ModelStatusError(FlexToolSolveError):
    """Raised when a solve's model has no solution: the solver proved it infeasible or unbounded (or could not tell
    which).  The message is the solve's acceptance message, which names the solve, says why and what to check; the
    CLI prints it without a traceback (with ``--debug``, the traceback too)."""


class ScalingRangeError(FlexToolConfigError):
    """Raised before a solve when its limits and bounds span more than the
    solver can enforce accurately after scaling (the scaling guard,
    ``--scaling-guard error``).  A configuration error: the CLI prints the
    message without a traceback."""


class LineageFilterError(ValueError):
    """Raised when the recourse scenario-lineage filter cannot be applied
    soundly.

    Subclasses ``ValueError`` so the lineage guards
    (``_walks._assert_lineage_castable``,
    ``_branch.assert_recourse_npv_preconditions``) can raise it
    without churning their ``pytest.raises(ValueError)`` pins.  Its
    dedicated type lets the four blanket ``except Exception`` swallows in
    ``apply_derived_c`` / ``apply_synthetic_invest_sets`` re-raise lineage
    failures loudly instead of silently reverting to the unfiltered
    first-stage sets — the exact silent failure the recourse guards exist
    to prevent.
    """


class CommissioningLagError(ValueError):
    """Raised when the construction-lead-time pipeline cannot apply
    the commissioning lag soundly on a genuinely lag-configured model.

    Two failure modes carry this type:

    * the ``commission_lf`` [e, d] join in
      :func:`._walks.period_walk_iterator` desyncs (a non-empty
      pre-cast key overlap collapses to zero post-cast survivors — a dtype
      or calendar skew that would otherwise silently drop the lag); and
    * :func:`._existing.commissioning_year_lf` throws on a model
      whose ``construction_lead_time`` is set (> 0).

    Subclasses ``ValueError`` (like :class:`LineageFilterError`) so it can
    be raised from the guards without churning any ``pytest.raises(
    ValueError)`` pins.  Its dedicated type lets the blanket
    ``except Exception`` swallows in ``apply_derived_c`` /
    ``apply_synthetic_invest_sets`` re-raise lag failures loudly instead of
    silently reverting to an unlagged (byte-parity-looking but wrong)
    model — the exact silent failure these guards exist to prevent.
    A no-lag model never reaches these raises (the helper returns ``None``
    and the walk keeps ``yr_d``), so existing models stay byte-identical.
    """


# ---------------------------------------------------------------------------
# Lightweight value types
# ---------------------------------------------------------------------------


class ActiveTimeEntry(NamedTuple):
    """A single timestep in an active time list.

    Backwards-compatible with the previous ``(timestep, index, duration)``
    tuples — ``entry[0]`` still works, but ``entry.timestep`` is preferred.
    """

    timestep: str
    index: int
    duration: str


@dataclass
class SolveResult:
    """Result container for the recursive solve structure builder.

    Populated by the recursive solve builder and consumed by the
    orchestration loop.
    """

    solves: list = field(default_factory=list)
    complete_solves: dict = field(default_factory=dict)
    active_time_lists: dict = field(default_factory=dict)
    plan_time_lists: dict = field(default_factory=dict)
    realized_time_lists: dict = field(default_factory=dict)
    parent_roll_lists: dict = field(default_factory=dict)


@dataclass
class PathConfig:
    """Directory layout for a FlexTool run.

    Carries the work folder plus the optional ancillary directories
    :class:`FlexToolRunner` resolves (a package data dir, a
    CLI-overrideable ``solver_config/`` for ``highs.opt`` and a project
    root).  Native engine callers only populate ``work_folder``;
    the rest are ``None``.
    """

    work_folder: Path
    output_path: Path | None = None
    flextool_dir: Path | None = None
    solver_config_dir: Path | None = None
    root_dir: Path | None = None
    # The run's solver option files, read once at run start (``run_chain_from_db``); every solve reads its
    # options from here, not from disk.  ``None`` (a bare PathConfig): ``solver_config_dir`` is read instead.
    solver_option_files: "SolverOptionFiles | None" = None


@dataclass
class RunnerState:
    """Cross-cutting state for a native polar_high solve run."""

    paths: PathConfig
    solve: "SolveConfig"
    logger: logging.Logger
    # The run's timeline (``_timeline`` module), set by the DB loader.
    # Typed as ``object`` so that importing :class:`RunnerState` doesn't
    # pull that module into the import graph.
    timeline: object | None = None
    # Roll-loop scratch — set by the orchestration loop just before
    # ``solver.run`` so per-roll diagnostics / handoff capture can find
    # the correct row.  ``None`` outside an active solve iteration.
    current_roll_index: int | None = None
    # The acceptance (``_acceptance.Acceptance``) of the solve the cascade just rejected: ``_run_model`` raises
    # :class:`ModelStatusError` with its message when the solver proved the model has no solution.  ``None``
    # outside a rejected solve.
    rejected_acceptance: object | None = None
    # LP scaling: the orchestration loop sets this to the
    # ``ScaleTable`` for the currently-active solve just before calling
    # ``solver.run``.  ``_run_highs`` uses it to update bound-scaling
    # diagnostics in the right cache entry even when the roll name
    # differs from the parent (complete) solve name passed to the
    # solver.  ``None`` outside an active solve iteration.
    current_scale_solve_name: str | None = None
    # Name of the most-recent solve whose post-solve hook deposited a
    # ``SolveHandoff`` into ``handoffs``.  Set by ``orchestration.run_model``
    # after each capture; consulted by post-solve writers (e.g. the
    # cumulative-handoff writers in ``solver_runner._run_highs``) to
    # source prior-roll state from the in-memory dict instead of disk.
    # ``None`` outside an active solve loop and on the first solve of
    # any loop.
    last_captured_solve: str | None = None
    # In-memory solve-to-solve handoff.  ``None`` keeps file-based
    # behaviour; opt-in by setting ``state.handoffs = {}``.
    handoffs: "dict[str, SolveHandoff] | None" = None
    # The run's realized history (``solve._realized_timeline.RealizedTimeline``): ``_run_model`` builds it before the
    # first sub-solve, the cascade writes each sub-solve's realized totals into it.  ``None`` outside a run.
    realized_timeline: object | None = None
    # External override provider.  When set, the runner
    # invokes this callable at iteration start (after the sequential
    # + parent handoff translators) and fans the returned dict into
    # the ``override/*`` Provider namespace via
    # :func:`flextool.engine.preprocess._provider_translators.translate_overrides_to_provider`.
    # The callable is owned by external code wrapping the runner
    # (e.g. file-watch, ZeroMQ bridge); ``None`` means no overrides.
    override_provider: Callable[[], "dict[str, pl.DataFrame]"] | None = None
    # Per-CLI-invocation phase timing recorder.  The CLI constructs one
    # very early in ``cmd_run_flextool.main`` and assigns it onto
    # ``state.timing_recorder``; callers using :class:`FlexToolRunner`
    # directly (without going through the CLI) bootstrap their own in
    # ``FlexToolRunner.__init__``.  Always non-None inside an active run.
    timing_recorder: "TimingRecorder | None" = None
    # ``perf_counter()`` when the run began to read its input: the start of the ``read_input`` row, which ends when the
    # run's reader exists.  ``None`` (no row) for a caller that prepared the input itself.
    read_input_start: float | None = None
    # HiGHS thread count (CLI override; solver_runner defaults to 4 when None).
    highs_threads: int | None = None
    # The run's operator options (flags over environment variables), see :mod:`flextool.run_options`.
    # ``run_chain_from_db`` always sets it; ``None`` on a state built directly (tests), where a reader falls
    # back to ``RunOptions.from_env()``.
    run_options: "RunOptions | None" = None
    # Gates ``data.dump_csvs`` from inside the cascade — set by
    # ``run_orchestration`` from its ``csv_dump`` argument.
    csv_dump: bool = False
    # Where the solves of the run write their results (``process_outputs.roll_store.RollStore``), set by
    # ``run_orchestration``.
    roll_store: object | None = None
    # Seeded cascade-input Provider — set by ``write_input`` / by the
    # orchestration entry point so per-sub-solve Providers can clone
    # the ``input/<class>`` frames.  Typed as ``object`` to avoid
    # pulling :class:`FlexDataProvider` into the import graph.
    cascade_input_provider: object | None = None
    # The scenario's input (``flextool.input_data.InputData``), read once at the start of ``run_chain_from_db``; the
    # cascade's reader is made on it.  ``None`` on a state built without a database.
    input_data: "InputData | None" = None
    # The run's input-database reader (``_orchestration._cascade._drive_cascade`` builds it): ``_run_model`` builds the run's
    # existing cohorts from it once, after the run calendar.  ``None`` outside a run.
    input_source: object | None = None
    # Per-sub-solve Provider currently driving the cascade.  Set by
    # ``_run_model`` immediately before each ``solver.run``
    # invocation; consumed by post-solve writers that need a Provider
    # handle but were called without one.  ``None`` outside an active
    # solve iteration.
    current_provider: object | None = None
    # The processes the solve that produced the routed roll-forward carriers of the current sub-solve left without
    # online variables (``RealizedEnd.online_left_out``, set by ``_run_model`` from the carried end state): only their carried
    # ramp flow starts cold; any other missing online carry raises.
    current_carry_online_left_out: frozenset = frozenset()
    # The current sub-solve's roll of a market stage (``_market_clock.StageRoll``, set by ``_run_model``; ``None`` for
    # any other sub-solve) and the fixes the cascade lowered to its data or released when it loaded it
    # (``flex_data._fix_caps``: ``{"lowered": …, "released": …}``), which the cascade writes back to the fixes of the
    # realized timeline after the roll solves (``solve._fix_ledger.close_market_roll``).
    current_market_roll: object | None = None
    current_fix_lowered: dict | None = None
    # The clock of each market design of the run (``_market_clock.DesignClock``, placed on the step clock) and the
    # run's market report (``engine.output._market_report.MarketReport``; ``None`` without a market design), set by
    # ``_run_model``.
    market_clocks: dict = field(default_factory=dict)
    market_report: object | None = None
    # Per-level Provider cache — keyed by :func:`compute_level_key`.
    # The orchestration loop populates this so sub-solves at the same
    # "level" (matching LP matrix shape) share a :class:`FlexDataProvider`.
    # Typed as ``dict | None``; ``None`` means "not yet initialised".
    _level_providers: dict | None = None


# ---------------------------------------------------------------------------
# Per-level Provider — level-key helper.
# ---------------------------------------------------------------------------


def compute_level_key(
    *,
    solve_name: str,
    complete_solve_name: str,
    solve_config,
    timeline_config,
) -> tuple:
    """Compute a cheap level identifier for a sub-solve.

    Two sub-solves with the same level_key share LP matrix shape and
    can share a :class:`FlexDataProvider` (per the user's per-level
    Provider intent).  Two sub-solves with different keys must not
    share.

    Composition (in order):

    1. Tuple of timesets used by ``complete_solve_name``
       (``solve_config.timesets_used_by_solves[complete_solve_name]``,
       sorted for determinism).
    2. ``timeline_config.new_step_durations.get(complete_solve_name)``
       — the explicit step-size override (1h, 3h, …).  ``None`` when
       absent.
    3. ``solve_config.rolling_times.get(complete_solve_name)`` — the
       rolling-window triple ``[jump, horizon, duration]``, coerced to
       a tuple.  ``None`` when not rolling.
    4. ``solve_config.solve_modes.get(complete_solve_name)``.
    5. Whether ``complete_solve_name`` is a realization solve
       (``solve_config.realized_dispatch_parent``): it copies its stochastic
       parent's timesets, step and rolls but has no branch structure, so the
       two never share LP matrix shape nor a Provider.

    Returns a hashable tuple.  Same key on consecutive iterations
    means "same level — reuse Provider"; different key means "level
    transition — fresh Provider".
    """
    timesets = solve_config.timesets_used_by_solves.get(
        complete_solve_name, ()
    )
    timesets = tuple(sorted(timesets)) if timesets else ()
    step_dur = timeline_config.new_step_durations.get(complete_solve_name)
    rolling = solve_config.rolling_times.get(complete_solve_name)
    if rolling is not None:
        rolling = tuple(rolling)
    mode = solve_config.solve_modes.get(complete_solve_name)
    realization = complete_solve_name in (getattr(solve_config, "realized_dispatch_parent", None) or {})
    return (timesets, step_dur, rolling, mode, realization)


__all__ = [
    "FlexToolError",
    "FlexToolConfigError",
    "FlexToolSolveError",
    "ScalingRangeError",
    "ActiveTimeEntry",
    "SolveResult",
    "PathConfig",
    "RunnerState",
    "compute_level_key",
]
