"""Reusable launcher for RP-preprocess and calibration auxiliary jobs.

The ``CalibrateDialog`` (a separate task) resolves per-scenario knobs and then
calls :func:`launch_rp_jobs` / :func:`launch_calibration_jobs` from here. This
module is the ONLY place that turns those resolved knobs into running
subprocesses; it does not re-render command lines — it delegates to the single
argv renderers in :mod:`flextool.gui.calibrate_commands`.

Why NOT the scheduler
---------------------
``ExecutionManager``'s scheduler dispatches only ``JobType.SCENARIO`` jobs
(``_pick_next_pending`` filters SCENARIO; ``any_active`` is SCENARIO-only). RP
and calibration runs therefore use the *auxiliary-job* pattern:
``add_auxiliary_job`` registers a tracked, streamable job entry, and THIS module
runs the subprocess in its own background thread — draining stdout line by line
into ``append_stdout`` and finalising with ``finish_job``. Aux jobs are
rendered generically by the execution window (only SCENARIO is special-cased),
so they reuse ``JobType.OUTPUT_ACTION`` and carry a descriptive
``display_name``; no new ``JobType`` is required.

Concurrency cap
---------------
Aux jobs bypass the scheduler's ``max_workers`` gate, so naively threading N
calibrations would launch all N heavy solves at once and thrash memory. Each
job kind is funnelled through a single module-global FIFO worker
(:class:`_SerialRunner`): calibrations run strictly one at a time, and RP jobs
(lighter, but serialized for the same simplicity) likewise. The cap is the
runner, not an incidental side effect — submitting M jobs enqueues M callables
that the one worker thread drains sequentially. Separate runners for RP and
calibration mean the two kinds don't block each other, only themselves; but a
calibration waits for the RP jobs that were queued before it for its scenario,
and does not run when one of them failed (:func:`_failed_before`).

Each job is listed PENDING in the execution window when it is queued
(``add_auxiliary_job(pending=True)``), and its callable starts it only through
``ExecutionManager.start_auxiliary_job``: a job stopped while it waits ("Kill
all", "Kill selected", a project switch) or removed from the list never starts.

Watchdog interaction
--------------------
``MemoryWatchdog`` picks its kill victim as the RUNNING job with the largest
``rss - memory_cap_gb`` overage under global memory pressure. A long
calibration has ``memory_cap_gb == 0`` (no reliable estimate), so its overage
would equal its whole RSS — it would be the automatic victim and get killed
mid-run. We take the smallest, least-surprising fix: mark these aux jobs
``watchdog_exempt = True`` (a one-field addition on ``ExecutionJob``). The
watchdog still tracks their peak RSS but never selects them to kill. We chose
this over faking a ``memory_cap_gb`` estimate (Option A) because a made-up
estimate would still be fragile — a calibration that legitimately grows past it
would become the victim again — whereas the exemption states the intent
directly: these user-initiated, non-scenario runs are not memory-managed.

Thread safety
-------------
All subprocess work happens off the Tk thread. ``append_stdout`` and
``finish_job`` lock internally, so the worker can call them freely.
"""
from __future__ import annotations

import logging
import queue
import re
import shutil
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from flextool import project_paths
from flextool._child_python import child_env
from flextool._solver_config_source import gui_solver_config_ladder
from flextool.gui.calibrate_commands import (
    build_calibrate_command,
    build_rp_command,
    command_to_display_string,
    overshoot_pct_to_multiplier,
)
from flextool.gui.execution_manager import (
    KILL_REASON_WINDOW,
    ExecutionJob,
    ExecutionManager,
    JobStatus,
    JobType,
    stop_aux_tree,
)
from flextool.gui.execution_manager._aux_stop import AUX_RESTORE_GRACE_S
from flextool.run_record import RUN_STOP_FILE_ENV
from flextool.scenario_key import format_subdir

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Job specifications (what the dialog hands us)
# --------------------------------------------------------------------------- #

@dataclass
class RpJobSpec:
    """One representative-periods preprocess run.

    ``db_url`` / ``scenario`` identify the target; the remaining fields are the
    resolved knobs consumed verbatim by :func:`build_rp_command`. RP writes back
    into the database, so no per-scenario output directories are needed.
    """

    db_url: str
    scenario: str
    n_rp: int
    period_length: int
    force_sustained: bool = False
    force_peak: bool = False
    force_window: int | None = None
    solves: Sequence[str] = field(default_factory=list)
    alternative_name: str | None = None
    alternative_description: str | None = None
    # Where the alternative goes, in one write with the selection: into the
    # scenario, into a copy of it with this name, or (neither) nowhere.
    add_to_scenario: bool = False
    new_scenario: str | None = None


@dataclass
class CalibJobSpec:
    """One calibration run.

    ``db_url`` / ``scenario`` identify the target, ``source_number`` its input
    source (``ScenarioInfo.source_number``): the calibration writes the
    scenario's regular result folder ``output_parquet/<scenario>_<source_number>/``
    (``scenario_key.format_subdir``). ``overshoot_pct`` is the
    dialog's planning-safety-margin PERCENT (0 = off); the launcher converts it
    to the CLI multiplier via :func:`overshoot_pct_to_multiplier`. The three
    per-scenario directories are derived under the project path by the launcher
    (see :func:`_calib_dirs`) — leave them ``None`` to use the derived defaults,
    or set them to override.
    """

    db_url: str
    scenario: str
    source_number: int
    iterations: int
    # The window passes ``ProjectSettings.calib_sizing`` (no default here, so
    # the settings' default is the only one on this side).
    sizing: str
    overshoot_pct: float = 0.0
    damping_first: float = 1.0
    damping_remaining: float = 0.5
    stall_fraction: float = 0.05
    debug: bool = False
    # Which formats the calibrator regenerates from the final parquet after the
    # loop (the project's "File outputs" choices, parquet excluded — always
    # present). ``None`` = inherit the CLI default (csv); ``[]`` = skip (leave
    # results parquet-only); non-empty = those formats.
    final_write_methods: list[str] | None = None
    warm_start_cache_dir: str | None = None
    work_dir: str | None = None
    output_location: str | None = None


# --------------------------------------------------------------------------- #
# Per-scenario directory derivation
# --------------------------------------------------------------------------- #

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def solver_config_kwargs(project_path: str | Path | None) -> dict[str, list[Path]]:
    """The solver option folders of a calibration the FlexTool window starts for the project at *project_path*,
    as :func:`~flextool.gui.calibrate_commands.build_calibrate_command` takes them: the same ladder as the window's
    runs (:func:`flextool._solver_config_source.gui_solver_config_ladder`), ``workspace_solver_config_dir`` for the
    folders the window found (the project's ``solver_config``, the workspace's; trusted only when this computer
    set them up, item 240 B3) and ``solver_config_dir`` for those of ``FLEXTOOL_SOLVER_CONFIG_DIR``."""
    found, named = gui_solver_config_ladder(project_path)
    out: dict[str, list[Path]] = {}
    if found:
        out["workspace_solver_config_dir"] = found
    if named:
        out["solver_config_dir"] = named
    return out


def _safe_name(scenario: str) -> str:
    """Filesystem-safe slug for a scenario name (spaces / slashes → ``_``)."""
    slug = _SAFE_RE.sub("_", scenario).strip("_")
    return slug or "scenario"


def _calib_dirs(
    project_path: Path, scenario: str, source_number: int, *, create: bool = True
) -> tuple[str, str, str, str]:
    """Return ``(warm_start_cache_dir, work_dir, output_location, output_subdir)`` for a scenario of a source.

    * ``output_subdir`` — ``<scenario>_<source_number>``
      (``scenario_key.format_subdir``), the folder of the scenario's regular
      runs: the calibrate CLI writes solve results under
      ``<output-location>/output_parquet/<output_subdir>/`` and report CSVs
      under ``<output-location>/calibration_reports/<output_subdir>/``, so a
      scenario of the same name in another source keeps its results.
    * ``output_location`` — the project root (one shared output root, as the
      scenario runner).
    * ``work_dir`` — ``<project>/work/calibrate_<output_subdir>`` (per scenario
      and source, so repeat runs of different scenarios don't collide).
    * ``warm_start_cache_dir`` — ``<work_dir>/warm_start_cache`` (the calibrate
      CLI's own default relative to the work dir; made explicit here so the
      copied command line is self-contained).

    When ``create`` is True (the launch path) the directories are created
    eagerly so the subprocess never races to ``mkdir`` a parent. The live CLI
    preview passes ``create=False`` so refreshing it on every keystroke does
    not litter empty directories.
    """
    subdir = format_subdir(source_number, scenario)
    work_dir = project_path / "work" / f"calibrate_{_safe_name(subdir)}"
    warm_start = work_dir / "warm_start_cache"
    output_location = project_path
    if create:
        for d in (work_dir, warm_start, project_paths.parquet_dir(output_location)):
            d.mkdir(parents=True, exist_ok=True)
    return str(warm_start), str(work_dir), str(output_location), subdir


# --------------------------------------------------------------------------- #
# Serial FIFO worker (the concurrency cap)
# --------------------------------------------------------------------------- #

class _SerialRunner:
    """A single background thread draining a FIFO queue of callables.

    Guarantees that at most one submitted callable runs at a time and that they
    run in submission order. The worker is a lazily-started daemon thread that
    parks on the queue when idle; it dies with the process. ``submit`` is
    thread-safe. ``wait`` (test helper) blocks until the queue is drained.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def submit(self, fn) -> None:
        self._q.put(fn)
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._loop, name=self._name, daemon=True
                )
                self._thread.start()

    def _loop(self) -> None:
        while True:
            fn = self._q.get()
            try:
                fn()
            except Exception:  # never let the worker thread die
                logger.exception("%s: job callable raised", self._name)
            finally:
                self._q.task_done()

    def wait(self, timeout: float | None = None) -> None:
        """Block until every submitted callable has finished (test helper)."""
        # queue.Queue.join() has no timeout; emulate one so tests can't hang.
        if timeout is None:
            self._q.join()
            return
        deadline = threading.Event()
        t = threading.Timer(timeout, deadline.set)
        t.daemon = True
        t.start()
        try:
            while self._q.unfinished_tasks and not deadline.is_set():
                deadline.wait(0.02)
        finally:
            t.cancel()


# Module-global runners: one per job kind, each serialising its own kind across
# every launch call for the process lifetime.
_CALIBRATE_RUNNER = _SerialRunner("flextool-calibrate")
_RP_RUNNER = _SerialRunner("flextool-rp")


@dataclass
class _Queued:
    """A job on a runner; *done* is set when the runner is through with it, also when it never started."""

    job: ExecutionJob
    done: threading.Event = field(default_factory=threading.Event)


#: The last selection that was queued for a scenario, by database and scenario: a calibration that is queued before it is done
#: waits for it.
_SELECTIONS: dict[tuple[str, str], _Queued] = {}
_LOOK_EVERY_S = 0.1


# --------------------------------------------------------------------------- #
# The worker body: run one aux-job subprocess to completion
# --------------------------------------------------------------------------- #

def _queue_aux_job(
    mgr: ExecutionManager,
    run: _SerialRunner,
    *,
    display_name: str,
    action_key: str,
    argv: list[str],
    cwd: str,
    graceful_stop: bool = False,
    after: _Queued | None = None,
) -> _Queued:
    """List the job PENDING now and queue its run on *run* (see the module docstring).  *graceful_stop*: the
    process ends cleanly on its stop file (a calibration), so a stop waits for it before killing it.  *after*: the
    job that it waits for."""
    job = mgr.add_auxiliary_job(JobType.OUTPUT_ACTION, display_name, action_key, pending=True)
    # Mark exempt from the memory watchdog (long run, no cap estimate).
    job.watchdog_exempt = True
    job.graceful_stop = graceful_stop
    queued = _Queued(job)

    def work() -> None:
        try:
            _run_aux_subprocess(mgr, job, argv=argv, cwd=cwd, after=after)
        finally:
            queued.done.set()

    run.submit(work)
    return queued


def _failed_before(mgr: ExecutionManager, job: ExecutionJob, after: _Queued | None) -> bool:
    """Wait until the job *after* is done; whether it did not succeed, which the log of *job* then tells and which ends *job*."""
    if after is None:
        return False
    while not after.done.wait(_LOOK_EVERY_S) and job.status is JobStatus.PENDING:
        pass
    if job.status is not JobStatus.PENDING or after.job.status is JobStatus.SUCCESS:
        return False            # (one that was stopped while it waited is not started, and says nothing)
    if mgr.start_auxiliary_job(job):
        mgr.append_stdout(job.job_id, f"Not started: the job '{after.job.display_name}', which was queued before it, did not succeed, so the "
                                      "scenario does not have the new representative periods. Run that job again before the calibration; or "
                                      "start the calibration again to use the periods that the scenario has.")
        mgr.finish_job(job.job_id, False)
    return True


def _run_aux_subprocess(
    mgr: ExecutionManager,
    job: ExecutionJob,
    *,
    argv: list[str],
    cwd: str,
    after: _Queued | None = None,
) -> None:
    """Start the queued auxiliary *job*, run ``argv`` as a subprocess, stream + finalise.

    Nothing runs when the job was stopped or removed while it waited
    (``ExecutionManager.start_auxiliary_job`` says no).

    Robust by construction: any exception is caught, logged into the job's own
    stream, and the job is finalised FAILED — this never raises out of the
    worker thread. A nonzero exit (including the known intermittent exit-144)
    finalises FAILED with the streamed log left intact.

    A calibration waits for the selection *after*, which was queued before it
    for its scenario, and fails without a start when that did not succeed: it
    would size the investments on other periods than the user asked for.

    The process gets ``FLEXTOOL_RUN_STOP_FILE`` (a file in a private folder of
    its own), which every ``flextool-run`` supervisor it starts inherits: a
    stop from the GUI writes that file, so each supervisor records its engine
    run as killed (``ExecutionManager._stop_job_locked``).  Once a stop has
    started, its stop thread owns the folder and removes it; otherwise this
    worker removes it at the end.
    """
    if _failed_before(mgr, job, after) or not mgr.start_auxiliary_job(job):
        return
    display_name = job.display_name

    # Log the exact command first, mirroring the scenario runner.
    mgr.append_stdout(job.job_id, command_to_display_string(argv))
    mgr.append_stdout(job.job_id, "")

    success = False
    stop_dir: Path | None = None
    try:
        stop_dir = Path(tempfile.mkdtemp(prefix="flextool-stop-"))
        stop_file = stop_dir / "stop"
        env = child_env(**{RUN_STOP_FILE_ENV: str(stop_file)})

        def _adopt(proc) -> None:
            stop_now = False
            with mgr._lock:
                if job.status is JobStatus.KILLED:
                    # Stopped (or replaced) before its process existed: stop it the same way, here.
                    job.stop_started = stop_now = True
                else:
                    job.process = proc
                    job.stop_file = stop_file
            if stop_now:
                stop_aux_tree(proc, stop_file, job.kill_reason or KILL_REASON_WINDOW,
                              own_grace_s=AUX_RESTORE_GRACE_S if job.graceful_stop else None)

        return_code = mgr.stream_child(job, argv, cwd=cwd, env=env, on_spawn=_adopt)
        success = return_code == 0
        if not success:
            mgr.append_stdout(
                job.job_id, f"Process exited with code {return_code}"
            )
    except Exception as exc:  # never propagate out of the worker
        logger.exception("Auxiliary job '%s' failed", display_name)
        mgr.append_stdout(job.job_id, f"Job failed with exception: {exc}")
        success = False
    finally:
        with mgr._lock:
            job.process = None
            stop_started = job.stop_started
        if stop_dir is not None and not stop_started:
            shutil.rmtree(stop_dir, ignore_errors=True)
        mgr.finish_job(job.job_id, success)


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #

def _refuse_unsafe_name(mgr: ExecutionManager, kind: str, scenario: str) -> bool:
    """Whether *scenario* cannot be a folder name or a command argument (``flextool.safe_names``); if so, an
    already-failed job in the execution window says why, and nothing is started."""
    from flextool.safe_names import UnsafeNameError, check_output_name, describe_name

    try:
        check_output_name(scenario, "scenario name")
    except UnsafeNameError as exc:
        job = mgr.add_auxiliary_job(JobType.OUTPUT_ACTION, f"{kind}: {describe_name(scenario)}",
                                    f"{kind.lower()}:refused")
        mgr.append_stdout(job.job_id, str(exc))
        mgr.finish_job(job.job_id, False)
        return True
    return False


def _workspace_cwd() -> str:
    """The folder the RP and calibration processes run in: the workspace the GUI was started from, like the
    other jobs (never the project folder, which may come from someone else)."""
    return str(Path.cwd())


def launch_rp_jobs(
    mgr: ExecutionManager,
    *,
    python_exe: str,
    project_path: Path,
    jobs: Sequence[RpJobSpec],
    runner: _SerialRunner | None = None,
) -> None:
    """Enqueue one serialized RP-preprocess aux job per scenario.

    Returns immediately; the jobs run one at a time on the RP runner. The
    optional ``runner`` override exists for tests (inject a local
    :class:`_SerialRunner` to wait on it deterministically).
    """
    run = runner if runner is not None else _RP_RUNNER
    cwd = _workspace_cwd()
    for spec in jobs:
        if _refuse_unsafe_name(mgr, "RP", spec.scenario):
            continue
        argv = build_rp_command(
            python_exe,
            spec.db_url,
            spec.scenario,
            n_rp=spec.n_rp,
            period_length=spec.period_length,
            force_sustained=spec.force_sustained,
            force_peak=spec.force_peak,
            force_window=spec.force_window,
            solves=list(spec.solves),
            alternative_name=spec.alternative_name,
            alternative_description=spec.alternative_description,
            add_to_scenario=spec.add_to_scenario,
            new_scenario=spec.new_scenario,
        )
        display_name = f"RP: {spec.scenario}"
        action_key = f"rp:{spec.scenario}"
        queued = _queue_aux_job(mgr, run, display_name=display_name, action_key=action_key, argv=argv, cwd=cwd)
        if spec.add_to_scenario or spec.new_scenario is not None:
            _SELECTIONS[spec.db_url, spec.new_scenario or spec.scenario] = queued


def launch_calibration_jobs(
    mgr: ExecutionManager,
    *,
    python_exe: str,
    project_path: Path,
    jobs: Sequence[CalibJobSpec],
    runner: _SerialRunner | None = None,
) -> None:
    """Enqueue one serialized calibration aux job per scenario.

    Returns immediately; calibrations run strictly one at a time on the
    calibration runner. Per-scenario directories are derived (and created)
    under ``project_path`` unless the spec overrides them. The optional
    ``runner`` override exists for tests.
    """
    run = runner if runner is not None else _CALIBRATE_RUNNER
    cwd = _workspace_cwd()
    for spec in jobs:
        if _refuse_unsafe_name(mgr, "Calibrate", spec.scenario):
            continue
        warm_start, work_dir, output_location, output_subdir = _calib_dirs(
            project_path, spec.scenario, spec.source_number
        )
        argv = build_calibrate_command(
            python_exe,
            spec.db_url,
            spec.scenario,
            iterations=spec.iterations,
            sizing=spec.sizing,
            overshoot=overshoot_pct_to_multiplier(spec.overshoot_pct),
            damping_first=spec.damping_first,
            damping_remaining=spec.damping_remaining,
            stall_fraction=spec.stall_fraction,
            warm_start_cache_dir=spec.warm_start_cache_dir or warm_start,
            work_dir=spec.work_dir or work_dir,
            output_location=spec.output_location or output_location,
            output_subdir=output_subdir,
            debug=spec.debug,
            final_write_methods=spec.final_write_methods,
            threads=mgr.execution_limits.max_cores_per_job,
            **solver_config_kwargs(project_path),
        )
        display_name = f"Calibrate: {spec.scenario}"
        action_key = f"calibrate:{output_subdir}"
        selection = _SELECTIONS.get((spec.db_url, spec.scenario))
        # The calibrator ends cleanly on its stop file (it puts the earlier calibration back): a stop waits.
        _queue_aux_job(mgr, run, display_name=display_name, action_key=action_key, argv=argv, cwd=cwd,
                       graceful_stop=True, after=None if selection is None or selection.done.is_set() else selection)
