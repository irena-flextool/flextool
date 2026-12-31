"""Driver of the adequacy-margin calibrator.

This is the loop that COMPOSES P1's ``energy_margin_adder`` knob and P2's
solve-success detector into an iterate-until-adequate cycle, plus the pure
readers of :mod:`flextool.calibrate._readers`: solve, verify, read the
per-node residual unserved energy, size the adder increments and freeze a
node whose shedding stalls (:func:`compute_step`).

Loop shape (per iteration ``k`` in ``range(iterations + 1)``; ``k=0`` is the
BASELINE)::

    1. write_calib_alt(url, scenario, adders)     # k=0 clears the alt, writes empty
    2. clear (or, in debug, archive) the prior output_parquet
    3. run = run_solve(...);  outcome = assess_solve(run.assess_dir, exit_code=...)
       -> not outcome.succeeded  ⇒  raise CalibError   (fail-closed)
    4. residual  = read_residual_unserved(run.assess_dir)
       curtailment, penalty read too; record the iteration
    5. total_unserved <= slack_threshold_mwh  ⇒  converged, break
    6. increments = compute_step(..., W=W)        # sizing; a stalled node is frozen
       adders[node] += increment                  # bumps shedding nodes

The solve is *fail-closed*: an unverified solve (missing/stale/empty
required outputs, or an unoverridable nonzero exit) raises rather than
letting the calibrator step on numbers it cannot trust.
"""

from __future__ import annotations

import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from flextool import project_paths
from flextool._errors import FlexToolConfigError
from flextool.calibrate._db_alt import (
    Adder,
    calib_alt_name,
    keep_calib_alt,
    own_energy_margins,
    restore_calib_alt,
    write_calib_alt,
)
from flextool.calibrate._ending import IterationInDatabase, end_unfinished, stop_requested, was_stopped
from flextool.calibrate._guard import guard_freeze
from flextool.calibrate._readers import (
    read_curtailment_by_sink,
    read_residual_unserved,
    read_residual_unserved_dt,
    read_slack_penalty,
)
from flextool.calibrate._rescue_files import EARLIER_FILENAME, MARGINS_FILENAME, save_earlier, save_margins, set_aside
from flextool.calibrate._sizing import (
    _SHED_TOL_MWH,
    DEFAULT_SIZING,
    invest_weight_W,
    sized_increments,
    timed_increments,
)
from flextool.calibrate._solve import run_solve
from flextool.calibrate._solve_status import assess_solve
from flextool.input_writer import KeptValues
from flextool.safe_names import require_strictly_inside


class CalibError(RuntimeError):
    """Raised when an iteration's solve cannot be trusted (fail-closed).

    Carries the solve-success detector's ``reason`` so the operator sees
    exactly why the run was rejected (missing/stale outputs, unoverridable
    nonzero exit, …) instead of a bare failure.
    """


class CalibStopped(CalibError):
    """Raised when the calibration was stopped: the file named by ``FLEXTOOL_RUN_STOP_FILE`` (the FlexTool window's stop
    of the job) appeared, or Ctrl+C.  Its ``flextool-run`` supervisors stop their engine on the same file; the
    calibration ends through the restore of :func:`run_calibration`."""


def _raise_if_stopped(k: int) -> None:
    reason = stop_requested()
    if reason is not None:
        raise CalibStopped(f"stopped at iteration {k} ({reason})" + ("; the database was not changed" if k == 0 else ""))


@dataclass
class CalibConfig:
    """Configuration for a calibration run.

    ``iterations``          — number of ADJUSTMENT iterations after the
                              baseline; the loop runs ``iterations + 1``
                              solves (iteration 0 is the baseline).
    ``slack_threshold_mwh`` — total residual unserved energy at or below
                              which the run is considered converged.
    ``damping_first`` /
    ``damping_remaining``   — sizing damping factors (consumed by C1b).
    ``overshoot``           — planning-margin SAFETY multiplier on every sized
                              increment (default 1.0 = off; >1 provisions
                              beyond the measured slack for unmodeled
                              multi-year risk; MODEL-DEPENDENT).
    ``stall_fraction``      — over-build-guard STALL fraction (C1c): a shedding
                              node whose residual drops by less than this
                              fraction of its prior gap in response to its bump
                              is frozen as resource-capped.  Higher freezes
                              sooner.  Default 0.05.
    ``warm_start_cache_dir``— stable basis-cache dir shared across
                              iterations.
    ``work_dir``            — subprocess working directory.
    ``out_root``            — output-location root; results land under
                              ``out_root/output_parquet/<folder>/``.
    ``out_subdir``          — that result folder (``--output-subdir``);
                              ``None`` ⇒ the scenario name (:meth:`folder`).
                              The FlexTool window passes
                              ``<scenario>_<source number>``.
    ``debug``               — when True, archive each iteration's outputs to
                              ``out_root/out_iter_<k>/<folder>/`` instead of clearing
                              them.
    ``sizing``              — adder placement mode (default
                              :data:`._sizing.DEFAULT_SIZING`): ``"timed"`` —
                              the residual's annual energy placed per-cell at
                              the cells that shed (folded from
                              ``node_slack_up_dt_e``); or ``"uniform"`` — the
                              same annual energy as a constant per-timestep
                              margin sized ``λ·res/W``.
    ``final_write_methods`` — output formats to regenerate from the final
                              surviving parquet AFTER the loop, without
                              re-solving (a subset of csv/excel/spinedb/plot;
                              parquet is always already present).  Empty ⇒ leave
                              the parquet-only outputs as-is.  Consumed by the
                              CLI, not the loop itself.
    ``threads``             — thread budget of each solve (``--threads``);
                              ``None`` sends no flag.
    ``solver_config_dir``   — folders of the solver option files of each
                              solve, highest first (``--solver-config-dir``
                              once per folder); ``None`` sends no flag.
    ``workspace_solver_config_dir`` — the folders the FlexTool window found
                              (its project's, then its workspace's), highest
                              first (``--workspace-solver-config-dir`` once
                              per folder: each trusted only when this
                              computer set it up); ``None`` sends no flag.
    """

    iterations: int
    slack_threshold_mwh: float
    damping_first: float
    damping_remaining: float
    warm_start_cache_dir: Path
    work_dir: Path
    out_root: Path
    out_subdir: str | None = None
    debug: bool = False
    sizing: str = DEFAULT_SIZING
    overshoot: float = 1.0
    stall_fraction: float = 0.05
    final_write_methods: tuple[str, ...] = ("csv",)
    threads: int | None = None
    solver_config_dir: Path | tuple[Path, ...] | None = None
    workspace_solver_config_dir: Path | tuple[Path, ...] | None = None

    def folder(self, scenario: str) -> str:
        """The result folder of the calibration of *scenario* under ``output_parquet/`` (and
        ``calibration_reports/``, ``out_iter_<k>/``)."""
        return self.out_subdir or scenario

    def report_dir(self, scenario: str) -> Path:
        """The folder of the calibration's reports."""
        return Path(self.out_root) / "calibration_reports" / self.folder(scenario)


@dataclass
class IterRecord:
    """One iteration's observed state (the calibration trajectory element).

    ``adders`` is the per-node adder snapshot that was WRITTEN and SOLVED
    for this iteration (captured before any increment is applied), so the
    trajectory pairs each observation with the input that produced it.  For
    ``uniform`` sizing each value is a scalar float; for ``timed`` sizing it
    is a ``{(period, time): float}`` per-cell map.

    ``solve_seconds`` is this iteration's wall-clock solve time (end −
    ``started_at``), so the report surfaces the per-iteration cost (and the
    warm-start speedup across iterations) directly.
    """

    iteration: int
    adders: "dict[str, float | dict[tuple[str, str], float]]"
    residual: dict[str, float]
    curtailment: dict[str, float]
    penalty_total: float
    penalty_by_node: dict[str, float]
    solve_seconds: float = 0.0

    @property
    def total_unserved(self) -> float:
        """Total residual unserved energy (MWh) across all nodes."""
        return float(sum(self.residual.values()))


@dataclass
class CalibResult:
    """Outcome of a calibration run.

    ``stop_reason``         — why the loop stopped:

                              * ``"converged"`` — total unserved met the
                                threshold;
                              * ``"stalled"`` — above the threshold, but no
                                node can be bumped: every remaining shedding
                                node is resource-capped or has a margin of
                                its own;
                              * ``"no_step_to_size"`` — above the threshold
                                and nothing was bumped, but a shedding node is
                                neither: ``timed`` sizing found no time step
                                of the investment solve where it sheds;
                              * ``"budget_exhausted"`` — ran the full
                                ``iterations`` budget.
    ``converged``           — the calibration did what it can: the threshold
                              was met, or it stalled.  The energy that stays
                              unserved is ``remaining_unserved``; every report
                              of a stalled run states it.
    ``iterations_run``      — number of solves actually performed.
    ``final_adders``        — the per-node adders after the last step.
    ``trajectory``          — per-iteration :class:`IterRecord` list.
    ``guard_flagged_nodes`` — nodes the over-build guard flagged as
                              resource-capped.
    ``own_margin_nodes``    — nodes with an energy margin of their own
                              (``{node: what it is}``): left as the user set
                              them, never given a calibrated margin.
    """

    iterations_run: int
    final_adders: dict[str, float]
    trajectory: list[IterRecord]
    guard_flagged_nodes: list[str] = field(default_factory=list)
    stop_reason: str = "budget_exhausted"
    own_margin_nodes: dict[str, str] = field(default_factory=dict)

    @property
    def converged(self) -> bool:
        return self.stop_reason in ("converged", "stalled")

    @property
    def remaining_unserved(self) -> float:
        """Total unserved energy (MWh) of the last solve."""
        return self.trajectory[-1].total_unserved if self.trajectory else 0.0


def compute_step(
    residual: dict[str, float],
    prev_record: IterRecord | None,
    config: CalibConfig,
    *,
    W: float,
    flagged: set[str],
    url: str | None = None,
    scenario: str | None = None,
    dt_slack: "dict[str, dict[tuple[str, str], float]] | None" = None,
) -> "tuple[dict[str, float | dict[tuple[str, str], float]], set[str]]":
    """Compute per-node adder INCREMENTS for the next iteration.

    **C1b — sizing.**  Each shedding node's residual unserved energy is
    converted into an ``energy_margin_adder`` increment that (undamped) would
    inject that residual annual MWh back as demand, in one of two modes:

    * ``config.sizing == "uniform"`` — a CONSTANT per-timestep increment
      ``increment(node) = λ · residual(node) / W`` (see
      :func:`flextool.calibrate._sizing.sized_increments`); ``W`` is the
      invest-timeline annualisation weight, computed ONCE by the loop.
    * ``config.sizing == "timed"`` — the SAME total energy folded from the
      node's ``node_slack_up_dt_e`` stress profile onto the representative
      cells, so ``increment(node)`` is a ``{(period, time): float}`` map placed
      at the stressed hours (see
      :func:`flextool.calibrate._sizing.timed_increments`).  Requires *url*,
      *scenario* and this iteration's *dt_slack* profile.

    Every sized increment carries the ``config.overshoot`` planning-margin
    SAFETY multiplier (default 1.0 = off; >1 provisions beyond the measured
    slack) — applied identically in both sizing modes.

    ``λ`` is the damping factor: ``config.damping_first`` on the FIRST
    correction (no prior bump yet — ``prev_record is None``) and
    ``config.damping_remaining`` thereafter.  Non-shedding nodes get no
    increment.

    **C1c — over-build guard.**  On top of sizing this step:

    1. drops any node already in *flagged* — a node flagged resource-capped
       stays frozen for the rest of the run and is never bumped again;
    2. from the SECOND correction onward (``prev_record is not None``) runs
       :func:`flextool.calibrate._guard.guard_freeze` to REMOVE and FLAG any
       node whose residual FAILED to respond to its prior bump — the freeze
       keys off *residual* (this iteration) and *prev_record.residual* (the
       prior iteration): a node that was shedding last round
       (``prev_record.residual > shed_tol``, the same tolerance the sizer used
       above) but whose gap dropped by less than ``config.stall_fraction`` of
       its prior value is resource-capped (margin buys it no adequacy) and is
       frozen.  Curtailment is NOT consulted (a demand node never curtails, so
       keying the freeze on curtailment could never flag it).  A node that only
       STARTS shedding this round was never bumped, so it gets its first bump
       rather than being frozen.  On the first correction there is no prior to
       diff, so nothing is flagged and every shedding node is bumped.

    Returns ``(increments, newly_flagged)``: ``{node: increment_MWh}`` to ADD
    to the running adders (a missing node means "no change"), and the set of
    nodes newly flagged this round for the loop to union into its persistent
    flagged set.
    """
    lam = config.damping_first if prev_record is None else config.damping_remaining
    if config.sizing == "timed":
        if url is None or scenario is None or dt_slack is None:
            raise ValueError(
                "timed sizing requires url, scenario and dt_slack to be "
                "threaded into compute_step."
            )
        increments = timed_increments(
            residual, dt_slack, url, scenario,
            lam=lam, overshoot=config.overshoot,
        )
    else:
        increments = sized_increments(
            residual, W=W, lam=lam, overshoot=config.overshoot,
        )
    # A persistently-flagged node is resource-capped: never bump it again.
    increments = {n: v for n, v in increments.items() if n not in flagged}

    # The guard can only diff against a prior iteration, so it acts from the
    # SECOND correction onward; the first correction bumps all shedding nodes.
    if prev_record is None:
        return increments, set()

    return guard_freeze(
        increments,
        residual=residual,
        prev_residual=prev_record.residual,
        stall_fraction=config.stall_fraction,
        # Same shedding tolerance the sizer used above, so guard and sizer
        # agree on which nodes were shedding (and thus bumped) last round.
        shed_tol=_SHED_TOL_MWH,
    )


def _copy_adders(
    adders: "dict[str, float | dict[tuple[str, str], float]]",
) -> "dict[str, float | dict[tuple[str, str], float]]":
    """Snapshot the adder state (per-cell maps copied, scalars passed through)."""
    return {
        node: (dict(val) if isinstance(val, dict) else val)
        for node, val in adders.items()
    }


def _accumulate_adder(
    adders: "dict[str, float | dict[tuple[str, str], float]]",
    node: str,
    inc: "float | dict[tuple[str, str], float]",
) -> None:
    """Add *inc* into ``adders[node]`` in place.

    Scalar increments accumulate arithmetically (uniform sizing); per-cell map
    increments accumulate CELL-WISE (timed sizing), so a node's stressed cells
    keep rising across corrections just as the scalar adder does.
    """
    if isinstance(inc, dict):
        cur = adders.get(node)
        if not isinstance(cur, dict):
            cur = {}
        for cell, v in inc.items():
            cur[cell] = cur.get(cell, 0.0) + v
        adders[node] = cur
    else:
        base = adders.get(node, 0.0)
        adders[node] = (base if isinstance(base, float) else 0.0) + inc


def _prepare_out_root(out_root: Path, folder: str, iteration: int, debug: bool) -> None:
    """Clear (or, in debug, archive) the calibration's prior result folder *folder*.

    Only ``<out_root>/output_parquet/<folder>/`` is touched: *out_root* can be
    a project folder (the window passes it) whose ``output_parquet/`` also holds
    the results of every other scenario and source, so the rest of that folder
    is left as it is.

    A clean result folder each iteration means the files the loop reads are
    this iteration's: a failed solve writes no parquet, and nothing of the
    previous iteration is left to be read by mistake.  In debug mode the prior
    folder is preserved under ``out_iter_<k-1>/<folder>/`` for inspection; a
    stray folder present before the baseline (k=0) is simply removed.
    """
    parquet_root = project_paths.parquet_dir(out_root)
    prior = parquet_root / folder
    if not prior.exists():
        return
    require_strictly_inside(prior, parquet_root)
    if debug and iteration > 0:
        archive_root = Path(out_root) / f"out_iter_{iteration - 1}"
        dest = archive_root / folder
        if dest.exists():
            require_strictly_inside(dest, archive_root)
            shutil.rmtree(dest)
        archive_root.mkdir(parents=True, exist_ok=True)
        shutil.move(str(prior), str(dest))
    else:
        shutil.rmtree(prior)


def run_calibration(
    url: str, scenario: str, config: CalibConfig,
) -> CalibResult:
    """Run the adequacy-margin calibration loop for *scenario*.

    Solves ``config.iterations + 1`` times (iteration 0 is the baseline),
    verifying every solve with P2's detector and reading the per-node
    residual unserved energy each time.  With the C1b :func:`compute_step`
    each shedding node's residual is sized into an ``energy_margin_adder``
    increment (``λ · residual / W``) and accumulated, so the run actually
    raises adders and drives slack down across iterations.  C1c adds the
    over-build guard on top without changing the loop.

    The first write (k = 0) clears the calibration alternative's node values (an
    earlier calibration's margins must not reach the baseline solve); when the
    run does not finish (a failed solve, a database that is lost, Ctrl+C, a stop
    from the FlexTool window), the margins that its solves gave are saved in a
    file of the report folder and then the earlier values are put back, so the
    database holds the latest calibration that finished
    (:func:`~flextool.calibrate._ending.end_unfinished`).  When that fails too,
    the earlier margins are saved in a file as well.

    A node with an energy margin of its own (``inflow_multiplier`` other than 1,
    ``inflow_adder`` other than 0, read after the baseline write) is never given
    a calibrated margin: the engine applies one method per node, so writing the
    calibrator's adder would silently replace the user's margin.  The run says
    so at its start and lists those nodes in the result.

    Raises
    ------
    CalibError
        If any iteration's solve cannot be trusted (fail-closed), or the database
        could not be read or written; :class:`CalibStopped` after a stop or Ctrl+C.
    FlexToolConfigError
        If the database fails until the first write: nothing was calibrated or changed.
    """
    earlier = keep_calib_alt(url, scenario)
    # W — the invest-timeline annualisation weight; a fixed property of the
    # scenario's invest grid, so compute it ONCE and thread it to every
    # sizing step.
    W = invest_weight_W(url, scenario)
    progress = _Progress()
    try:
        return _calibration_loop(url, scenario, config, W, progress)
    except BaseException as exc:
        if not progress.in_database.any:    # (the first write is whole or not at all: there is nothing to put back)
            raise
        told = _end_unfinished(url, scenario, config, earlier, progress, exc)
        if isinstance(exc, (CalibError, FlexToolConfigError, KeyboardInterrupt)):
            raise (CalibStopped if was_stopped(exc) else CalibError)(told) from exc
        print(told, file=sys.stderr, flush=True)    # (a fault of the program keeps its traceback)
        raise


@dataclass
class _Progress:
    """How far a calibration has come, for its end before its time."""

    #: The margins for the next solve; what the solves that can be trusted gave.
    adders: dict[str, Adder] = field(default_factory=dict)
    trajectory: list[IterRecord] = field(default_factory=list)
    in_database: IterationInDatabase = field(default_factory=IterationInDatabase)
    #: Whether the solve with :attr:`adders` failed.
    solve_failed: bool = False

    def save(self, out_dir: Path) -> str | None:
        """Save the margins that were found, and say where; ``None`` when there are none."""
        if self.solve_failed and self.trajectory[-1:] and (confirmed := self.trajectory[-1].adders):
            return (f"The energy margins of iteration {self.trajectory[-1].iteration}, the last solve that can be trusted, are "
                    f"{save_margins(confirmed, out_dir)}.")
        if not self.adders:
            return None
        return f"The energy margins that {len(self.trajectory)} solve(s) gave are {save_margins(self.adders, out_dir)}."


def _end_unfinished(url: str, scenario: str, config: CalibConfig, earlier: KeptValues, progress: _Progress, why: BaseException) -> str:
    """Save the margins of the calibration that ends with *why*, put the *earlier* ones back, and tell it."""
    alternative, out_dir = calib_alt_name(scenario), config.report_dir(scenario)

    def not_restored(reason: str) -> str:
        lines = [f"The database could not be brought back to the state before this calibration: {reason}"]
        if earlier.rows:
            lines.append(f"The margins of the latest calibration that finished are {save_earlier(earlier, out_dir)}.")
        try:
            now = keep_calib_alt(url, scenario, 1.0).rows
        except (FlexToolConfigError, KeyboardInterrupt):
            lines.append(f"What the alternative '{alternative}' holds now is not known, as the database could not be read.  The last "
                         f"margins written to it were those of {progress.in_database} of this calibration (iteration 0 has none).")
        else:
            if now == earlier.rows:
                lines.append(f"The alternative '{alternative}' holds the same as before this calibration.")
            elif not now:
                lines.append(f"The alternative '{alternative}' holds no energy margins now: the scenario runs without them.")
            else:
                lines.append(f"The alternative '{alternative}' holds the margins of {progress.in_database} of this calibration, which did "
                             "not finish: calibrate the scenario again before you use them.")
        return "\n".join(lines)

    return end_unfinished(
        why, save=lambda: progress.save(out_dir), restore=lambda wait: restore_calib_alt(url, scenario, earlier, wait),
        restored=lambda: ("The database holds the latest calibration that finished." if earlier.rows else
                          "The database holds no energy margins of a calibration, as before."),
        not_restored=not_restored)


def _calibration_loop(url: str, scenario: str, config: CalibConfig, W: float, progress: _Progress) -> CalibResult:
    """The iterations of :func:`run_calibration`; *W* is the annualisation weight of the investment timeline."""
    adders, trajectory = progress.adders, progress.trajectory
    prev_record: IterRecord | None = None
    # C1c over-build guard state: the PERSISTENT set of nodes frozen as
    # resource-capped (never bumped again once flagged).  The freeze keys off
    # the residual RESPONSE to a bump, not curtailment, so no baseline spill is
    # tracked.
    flagged: set[str] = set()
    # Why the loop stopped (CalibResult); stays "budget_exhausted" unless an
    # exit below sets it.
    stop_reason = "budget_exhausted"
    iterations_run = 0
    # How many nodes were bumped by the PRIOR iteration's step; drives the
    # "bumping N node(s)" figure in the next iteration's pre-solve banner
    # (purely observational — see the progress prints below).
    last_bump_count = 0

    own_margins: dict[str, str] = {}

    for k in range(config.iterations + 1):
        _raise_if_stopped(k)
        # Progress banner (streamed to the GUI's live console). k=0 is the
        # baseline; from k=1 on it recalls the prior iteration's unserved and
        # how many nodes were bumped into this solve. print(flush=True) is
        # DELIBERATE: the deep solve dispatch redirects stdout for its own
        # banner and swallows logger.info, so only a flushed print reliably
        # reaches the streamed console.
        if k == 0:
            print(
                f"====== calibrate[{scenario}] iteration "
                f"0/{config.iterations} — baseline solve ======",
                flush=True,
            )
        else:
            prior_unserved = trajectory[-1].total_unserved
            print(
                f"====== calibrate[{scenario}] iteration "
                f"{k}/{config.iterations} — prior unserved "
                f"{prior_unserved:.1f} MWh, bumping {last_bump_count} "
                f"node(s) ======",
                flush=True,
            )

        # 1. Materialise the current adders in the calibration alternative
        #    (k=0 writes an empty/zero alt so the scenario is solved THROUGH
        #    the calib alt from the very first iteration; the alt stack is
        #    then constant across the run).  k=0 also clears the alt's node
        #    values: an earlier calibration of the scenario leaves nothing.
        with progress.in_database.written(k):
            write_calib_alt(url, scenario, adders, clear=(k == 0))
        if k == 0:
            report_dir = config.report_dir(scenario)
            set_aside(report_dir / MARGINS_FILENAME, report_dir / EARLIER_FILENAME)
            own_margins = own_energy_margins(url, scenario)
            if own_margins:
                listing = ", ".join(f"{node} ({what})" for node, what in own_margins.items())
                print(f"Nodes with an energy margin of their own are left as set and get no calibrated margin: "
                      f"{listing}.", flush=True)

        # 2. Give this iteration a clean output dir (archive in debug mode).
        _prepare_out_root(config.out_root, config.folder(scenario), k, config.debug)

        # 3. Solve, then verify fail-closed.
        run = run_solve(
            url,
            scenario,
            work_dir=config.work_dir,
            out_root=config.out_root,
            out_subdir=config.out_subdir,
            cache_dir=config.warm_start_cache_dir,
            threads=config.threads,
            solver_config_dir=config.solver_config_dir,
            workspace_solver_config_dir=config.workspace_solver_config_dir,
        )
        solve_seconds = time.time() - run.started_at
        iterations_run = k + 1
        outcome = assess_solve(run.assess_dir, exit_code=run.returncode)
        if not outcome.succeeded:
            _raise_if_stopped(k)
            progress.solve_failed = True
            raise CalibError(
                f"iteration {k} solve not trusted: {outcome.reason}"
            )

        # 4. Read the signals and record this iteration.
        residual = read_residual_unserved(run.assess_dir)
        curtailment = read_curtailment_by_sink(run.assess_dir)
        penalty_total, penalty_by_node = read_slack_penalty(run.assess_dir)
        # The per-cell stress profile is only needed for timed sizing.
        dt_slack = (
            read_residual_unserved_dt(run.assess_dir)
            if config.sizing == "timed"
            else None
        )
        record = IterRecord(
            iteration=k,
            adders=_copy_adders(adders),
            residual=residual,
            curtailment=curtailment,
            penalty_total=penalty_total,
            penalty_by_node=penalty_by_node,
            solve_seconds=solve_seconds,
        )
        trajectory.append(record)

        def _emit_summary(newly_flagged_count: int) -> None:
            """Print this iteration's one-line post-solve summary (streamed)."""
            print(
                f"------ iteration {k}/{config.iterations} done: "
                f"{record.total_unserved:.1f} MWh unserved, "
                f"{record.penalty_total:.1f} M€ penalty, "
                f"{newly_flagged_count} node(s) newly flagged, "
                f"{solve_seconds:.1f} s ------",
                flush=True,
            )

        # 5. Converge on total residual unserved energy.
        if record.total_unserved <= config.slack_threshold_mwh:
            stop_reason = "converged"
            _emit_summary(0)
            break

        # 6. Size the next step, apply the over-build guard, and accumulate —
        #    but ONLY when a further solve will VALIDATE it.  On the FINAL
        #    iteration (k == config.iterations) there is no subsequent solve,
        #    so applying an increment here would leave a phantom, unverified
        #    adder in final_adders that _report.py would mispair against the
        #    LAST solve's residual (the misleading budget_exhausted case).
        #    Skipping the step keeps final_adders == the adders actually SOLVED
        #    at the last iteration; converged/stalled still break earlier, so
        #    only the terminal budget_exhausted path changes.
        if k < config.iterations:
            increments, newly_flagged = compute_step(
                residual, prev_record, config,
                W=W, flagged=flagged | set(own_margins),
                url=url, scenario=scenario, dt_slack=dt_slack,
            )
            # A newly-flagged node is resource-capped from here on: persist it
            # so no future iteration bumps it again.  Union FIRST so the
            # flagged set is complete before the stall check reads it.
            flagged |= newly_flagged
            _emit_summary(len(newly_flagged))

            # Early stop.  An empty increment set means no node will be bumped
            # this round.  Since the adders are then frozen and the guard set is
            # monotone, the next solve would run on an IDENTICAL model and no
            # future iteration could differ: end the run now instead of burning
            # the rest of the --iterations budget on identical solves.  Usually
            # every remaining shedding node is flagged resource-capped or has a
            # margin of its own (or sheds less than the per-node sizing
            # tolerance): STALLED, no margin of the calibration can help.  A
            # shedding node that is neither got no increment from the timed
            # sizer, which another sizing could bump, so that is not a stall.
            if not increments:
                unsized = {n for n, mwh in residual.items() if mwh > _SHED_TOL_MWH} - flagged - set(own_margins)
                stop_reason = "no_step_to_size" if unsized else "stalled"
                break

            for node, inc in increments.items():
                _accumulate_adder(adders, node, inc)
            prev_record = record
            last_bump_count = len(increments)
        else:
            # Final iteration: no subsequent solve validates a step, so none is
            # taken — but the solve still happened, so summarise it (no node can
            # be newly flagged here).
            _emit_summary(0)

    result = CalibResult(
        stop_reason=stop_reason,
        iterations_run=iterations_run,
        final_adders=dict(adders),
        trajectory=trajectory,
        guard_flagged_nodes=sorted(flagged),
        own_margin_nodes=own_margins,
    )
    # Final status line reflecting how the loop terminated (streamed).
    print(
        f"====== calibrate[{scenario}] finished: {stop_reason} "
        f"(converged={result.converged}), {result.remaining_unserved:,.1f} MWh still unserved, "
        f"{iterations_run} iteration(s), {len(flagged)} node(s) flagged resource-capped ======",
        flush=True,
    )
    return result


__all__ = [
    "CalibConfig",
    "CalibError",
    "CalibStopped",
    "CalibResult",
    "IterRecord",
    "calib_alt_name",
    "compute_step",
    "guard_freeze",
    "run_calibration",
]
