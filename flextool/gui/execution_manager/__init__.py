"""Thread-safe execution manager for running FlexTool scenarios as subprocesses."""

from __future__ import annotations

import atexit
import shutil
import subprocess
import threading
import time
import weakref
from datetime import datetime
from pathlib import Path
from typing import Callable

import psutil

from flextool import project_paths
from flextool._child_python import engine_env
from flextool._safe_text import printable
from flextool.safe_names import describe_name, output_name_problem, require_strictly_inside
from flextool._process_tree import kill_process_tree
from flextool.gui.cli_format import format_cmd_for_log, terminal_command
from flextool.gui.data_models import TIMESTAMP_FORMAT, ProjectSettings, ScenarioInfo
from flextool.scenario_key import format_subdir
from flextool.run_record import (
    RUN_LOG_OWNER_ENV,
    ExpectedRun,
    RunLogOwner,
    model_warnings,
    now_iso,
    read_status_file,
)
from flextool.run_input import input_address
from flextool.sqlite_url import sqlite_url_string
from flextool.gui.execution_manager._helpers import logger
from flextool.gui.execution_manager._jobs import PIP_JOBS, ExecutionJob, JobStatus, JobType
from flextool.gui.execution_manager._memory_guard import MemoryWatchdog, _is_solver_warm_marker, scope_command
from flextool.gui.execution_manager._aux_stop import AUX_RESTORE_GRACE_S, stop_aux_tree
from flextool.gui.execution_manager._commands import _JobCommands
from flextool.gui.execution_manager._outcomes import FailedRun, missing_folder_reason, unwritten_record_reason


# Why the GUI stopped a job: the ``kill_reason`` of the job and the error message of its run record.
KILL_REASON_WINDOW = "stopped from the FlexTool window"
KILL_REASON_SOURCE_REMOVED = "its input source was removed"
KILL_REASON_CLOSED = "FlexTool was closed"
KILL_REASON_REPLACED = "replaced by a new run of the same action"
KILL_REASON_PROJECT_DELETED = "the project was deleted"
KILL_REASON_PROJECT_SWITCHED = "the project was switched"

#: How long :meth:`ExecutionManager.cleanup` waits for the stopped jobs to finish their run records.
CLEANUP_WAIT_S = 15.0


def _cleanup_at_exit(ref: "weakref.ref[ExecutionManager]") -> None:
    """At exit: :meth:`ExecutionManager.cleanup` of the manager *ref* names, while it lives.  ``atexit`` holds only
    this weak reference, so a manager the window dropped (a project switch) is freed once its workers end."""
    manager = ref()
    if manager is not None:
        manager.cleanup()


def _wait_done(wait: threading.Event | threading.Thread) -> bool:
    """Whether a worker's ``worker_done`` event is set, or a stop thread has ended."""
    if isinstance(wait, threading.Thread):
        return not wait.is_alive()
    return wait.is_set()



class ExecutionManager(_JobCommands):
    """Thread-safe manager for parallel FlexTool scenario execution."""

    def __init__(
        self,
        project_path: Path,
        settings: ProjectSettings,
        on_status_change: Callable[[ExecutionJob], None] | None = None,
        on_all_finished: Callable[[], None] | None = None,
        on_run_record_closed: Callable[[ExecutionJob], None] | None = None,
        on_comparison_done: Callable[[Path, list[str], bool, str | None], None] | None = None,
    ):
        """
        Args:
            project_path: Path to the project directory.
            settings: Project settings (auto-generate flags, plot settings).
            on_status_change: Callback when a job's status changes.  Called from
                a worker thread -- the caller should use ``root.after()`` to
                safely update tkinter.
            on_all_finished: Callback when all jobs are done (for post-execution
                hooks like comparison).
            on_run_record_closed: Callback, from the job's worker thread, after
                the GUI has finished a scenario job's run record (a kill, a
                failure, a run that ended before its record started).  The
                job's status notify came earlier, while the record still said
                ``running``: this one is when the executed list can show the
                final state.
            on_comparison_done: Callback, from the post-batch thread, after the comparison made after a batch
                succeeded: ``(project path, compared result folders, comparison pngs made, workbook written
                into the project folder, its name, or None)``.  The settings are the caller's to change (on its own
                thread), never this thread's.
        """
        self._lock = threading.Lock()
        self._jobs: list[ExecutionJob] = []
        self._next_id = 0
        self._max_workers = max(1, settings.max_workers)
        self._running_count = 0
        # The output folders of scenario jobs from their pick until their worker has finished the run record
        # (also of a job ``remove_jobs_for_source`` took off the list while its worker still runs).
        self._subdirs_in_use: set[str] = set()
        # What ``cleanup`` waits for: each scenario worker's ``worker_done`` and each running aux-job stop thread,
        # whether or not the job is still on the list.
        self._live_waits: set[threading.Event | threading.Thread] = set()
        self._wind_down = False
        self._stopped = False
        self._memory_limited: bool = False  # set by scheduler when admission blocked by RAM
        self._thread_limited: bool = False  # set by scheduler when running == max_workers and pending exist
        # Memory-guard switch (session-only, never persisted). When False the
        # watchdog stops KILLING jobs; it does not change how many jobs start
        # (the reserve still limits admission — ``force_start`` is the
        # deliberate per-job override). So only Allow swap (a watchdog-only
        # threshold) becomes non-binding. Defaults on; re-disable each session.
        self._memory_guard_enabled: bool = True
        self.project_path = project_path
        self.settings = settings
        self._on_status_change = on_status_change
        self._on_all_finished = on_all_finished
        self._on_run_record_closed = on_run_record_closed
        self._on_comparison_done = on_comparison_done
        self._scheduler_thread: threading.Thread | None = None
        #: When the running batch started (:meth:`start`): the comparison after it looks at the jobs that ended since.
        self._batch_started_at: datetime | None = None
        self._pending_select_job_id: int | None = None  # for auto-selecting new jobs in UI

        self._converted_xlsx: set[Path] = set()  # the workbook sources (their files) converted for this batch
        # Runs whose result folder cannot tell the executed list what happened (``_outcomes``): a failed run without
        # a folder, by (source number, scenario); a run whose final record could not be written, by its folder:
        # (run_id, reason).  Read through ``failed_runs`` / ``unwritten_record``.
        self._failed_runs: dict[tuple[int, str], FailedRun] = {}
        self._unwritten_records: dict[Path, tuple[str, str]] = {}
        self._watchdog: MemoryWatchdog | None = None

        # Register cleanup for when the Python process exits (by a weak reference: atexit does not keep it alive).
        atexit.register(_cleanup_at_exit, weakref.ref(self))

    @property
    def execution_limits(self):
        """Return the active ExecutionLimits from ProjectSettings."""
        from flextool.gui.data_models import ExecutionLimits
        proj = getattr(self.settings, "execution_limits", None)
        return proj if proj is not None else ExecutionLimits()

    @property
    def memory_guard_enabled(self) -> bool:
        """Whether the watchdog may kill jobs under memory pressure.

        Session-only; not persisted to settings.yaml. When False the
        watchdog still tracks peak RSS but never kills — the OS is the only
        backstop. Admission (how many jobs start) is unaffected: the reserve
        still limits it, and ``force_start`` is the per-job override.
        """
        return self._memory_guard_enabled

    @memory_guard_enabled.setter
    def memory_guard_enabled(self, value: bool) -> None:
        with self._lock:
            self._memory_guard_enabled = bool(value)

    def _compute_memory_budget_for_job(
        self, job: ExecutionJob | None = None
    ) -> tuple[float, str]:
        """Return ``(per_job_budget_gb, source)``. Budget 0 means none set.

        Resolution order (``source`` in parentheses):
          1. ``"explicit"`` — user-set ``ExecutionLimits.memory_cap_per_job_gb``
             when > 0. A *soft* target, not a guarantee.
          2. ``"history"`` — learned peak from a prior successful run in
             ``ProjectSettings.scenario_resource_history``, ×1.05 for safety.
          3. ``"auto"`` — fair-share fallback ``(system_total - reserve) /
             max_workers``.

        The ``source`` drives admission (see ``_memory_admits``): ``explicit``
        and ``history`` are solid enough to admit a batch up front, whereas
        ``auto`` is an unreliable guess that must be staggered one job at a
        time until its real footprint is observed.
        """
        limits = self.execution_limits
        if limits.memory_cap_per_job_gb > 0:
            return limits.memory_cap_per_job_gb, "explicit"
        if job is not None and job.output_subdir:
            history = self.settings.scenario_resource_history.get(job.output_subdir)
            if history is not None and history.peak_rss_mb > 0:
                return (history.peak_rss_mb / 1024.0) * 1.05, "history"
        try:
            total_gb = psutil.virtual_memory().total / (1024 ** 3)
        except Exception:
            return 0.0, "auto"
        available = max(0.0, total_gb - limits.system_reserve_gb)
        workers = max(1, self._max_workers)
        return available / workers, "auto"

    def _job_warming(self, job: ExecutionJob) -> bool:
        """A RUNNING scenario job whose solver hasn't begun optimising yet —
        its real memory footprint is still unknown. Holds ``self._lock``."""
        return (
            job.job_type == JobType.SCENARIO
            and job.status == JobStatus.RUNNING
            and not job.footprint_solid
        )

    def _predicted_available_gb(self, vm_available_gb: float) -> float:
        """Free RAM debited by the *unrealised* growth of still-warming jobs.

        ``vm.available`` already reflects every running job's RSS so far. A
        warming job will keep growing toward its estimate, so we reserve the
        shortfall ``max(0, estimate - measured_rss)``. Warmed jobs are fully
        reflected in ``vm.available`` and reserve nothing — their measured RSS
        is the truth, not the estimate. Holds ``self._lock``.
        """
        reserved = 0.0
        for j in self._jobs:
            if not self._job_warming(j) or j.memory_cap_gb <= 0:
                continue
            measured_gb = j.peak_rss_mb / 1024.0
            reserved += max(0.0, j.memory_cap_gb - measured_gb)
        return vm_available_gb - reserved

    def _memory_admits(
        self, candidate: ExecutionJob, source: str, estimate_gb: float
    ) -> bool:
        """Decide whether live free RAM allows admitting *candidate*.

        Must hold ``self._lock``; ``_running_count`` is > 0 here (the first job
        is admitted unconditionally upstream). Admission keys off actual
        ``vm.available``, re-measured every tick, not a static reservation
        against total RAM — so freed memory lets more jobs start.

        * ``auto`` source (no cap, no history): the estimate is an unreliable
          fair-share guess, so *stagger* — refuse while any job is still
          warming, to observe one job's real footprint before starting the
          next unknown.
        * ``explicit`` / ``history`` source: the estimate is solid, so budget
          directly against predicted-available RAM with no staggering; a burst
          of pending jobs is admitted up to the point one no longer fits.
        """
        if estimate_gb <= 0:
            return True  # no estimate; let the watchdog handle it
        if source == "auto" and any(self._job_warming(j) for j in self._jobs):
            return False
        try:
            vm_available_gb = psutil.virtual_memory().available / (1024 ** 3)
        except Exception:
            return True
        limits = self.execution_limits
        predicted = self._predicted_available_gb(vm_available_gb)
        return predicted - estimate_gb >= limits.system_reserve_gb

    def _record_scenario_peak(self, job: ExecutionJob, runtime_s: float) -> None:
        """Persist this job's peak RSS into the project settings history.

        Called once per successful scenario run. Auxiliary jobs are skipped.
        """
        if job.job_type != JobType.SCENARIO:
            return
        if not job.output_subdir or job.peak_rss_mb <= 0:
            return
        from flextool.gui.data_models import ScenarioRun
        record = ScenarioRun(
            peak_rss_mb=float(job.peak_rss_mb),
            runtime_s=float(runtime_s),
            last_run=datetime.now().isoformat(timespec="seconds"),
        )
        from flextool.gui.settings_io import SETTINGS_LOCK, save_project_settings
        # The settings object is the main window's too: change and save it under the lock every save takes, so a
        # save on the Tk thread never snapshots it half changed or lands after this one with an older snapshot.
        with SETTINGS_LOCK:
            with self._lock:
                self.settings.scenario_resource_history[job.output_subdir] = record
            try:
                save_project_settings(self.project_path, self.settings)
            except Exception:
                logger.warning(
                    "Could not persist scenario_resource_history for '%s'",
                    job.output_subdir, exc_info=True,
                )

    # ------------------------------------------------------------------
    # max_workers property
    # ------------------------------------------------------------------

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @max_workers.setter
    def max_workers(self, value: int) -> None:
        self._max_workers = max(1, value)

    # ------------------------------------------------------------------
    # Job management
    # ------------------------------------------------------------------

    def add_jobs(self, scenarios: list[ScenarioInfo]) -> list[ExecutionJob]:
        """Add scenarios to the execution queue. Returns the created jobs."""
        new_jobs: list[ExecutionJob] = []
        with self._lock:
            for scenario in scenarios:
                # The name becomes work/, output_parquet/... folder names: never queue one that is not a plain
                # folder name (the main window tells the user before it gets here).
                reason = output_name_problem(scenario.name)
                if reason is not None:
                    logger.warning("Scenario %s is not run: its name %s.", describe_name(scenario.name), reason)
                    continue
                source_path = scenario.source_path
                input_db_url = input_address(
                    project_paths.run_database(self.project_path, source_path, scenario.kind))

                output_subdir = format_subdir(scenario.source_number, scenario.name)

                job = ExecutionJob(
                    job_id=self._next_id,
                    scenario_name=scenario.name,
                    source_name=scenario.source_name,
                    source_number=scenario.source_number,
                    output_subdir=output_subdir,
                    input_db_url=input_db_url,
                    is_xlsx_source=scenario.kind.converted_to_run,
                    source_path=source_path,
                )
                self._next_id += 1
                self._jobs.append(job)
                new_jobs.append(job)

        # Upfront seeding of input-DB entity colors into the project plot_settings.yaml (Stage 5), from ALL the
        # project's input sources (a batch over one source must not prune the colors of another's entities).
        # This runs ONCE here in the GUI thread (the single writer) — scenarios themselves run as parallel
        # subprocesses, so per-scenario writes would race.  We seed OUTSIDE self._lock: the reads + file splice
        # are slow I/O that must not hold the manager lock and block other job operations.  A source that cannot be
        # read (a workbook not converted yet, a locked file) is skipped, and then nothing is pruned.  Best-effort /
        # non-fatal: any failure is logged and never breaks job queuing.  GUI-execution path only.
        if new_jobs:
            try:
                from flextool.gui import input_facts
                from flextool.gui.input_sources import InputSourceManager
                from flextool.scenario_comparison.input_entity_colors import (
                    seed_input_entity_colors,
                )
                sources = InputSourceManager(self.project_path, self.settings).database_paths()
                names = [input_facts.plot_names(path) for path in sources]
                seed_input_entity_colors(self.project_path, [found and found.entities for found in names])
            except Exception:
                logger.warning(
                    "Upfront input-DB color seeding failed (non-fatal)",
                    exc_info=True,
                )

        return new_jobs

    # ------------------------------------------------------------------
    # Auxiliary (non-scenario) jobs
    # ------------------------------------------------------------------

    def add_auxiliary_job(
        self,
        job_type: JobType,
        display_name: str,
        action_key: str,
        *,
        source_path: Path | None = None,
        insert_before_source: bool = False,
        pending: bool = False,
    ) -> ExecutionJob:
        """Create a non-scenario job (conversion, output action, etc.).

        Auxiliary jobs are **not** managed by the scheduler — the caller is
        responsible for running them in a thread and calling
        :meth:`append_stdout` / :meth:`finish_job`.

        A job queued behind others of its kind (*pending*: the calibrations and
        representative-period runs, one at a time) is listed PENDING at once, so
        "Kill all", "Kill selected" and a project switch stop it before it
        starts; its worker starts it with :meth:`start_auxiliary_job`.

        If a finished or running job with the same *action_key* already
        exists, it is killed (if running) and removed first.

        Args:
            job_type: The kind of auxiliary job.
            display_name: What to show in the job tree.
            action_key: Unique key for replacement logic.
            source_path: The input source the job works on (its file); deleting the source removes the job
                (:meth:`remove_jobs_for_source`).
            insert_before_source: Insert the job right before the first SCENARIO job of *source_path* (used for
                conversion jobs).  Otherwise appended at end.
            pending: List the job PENDING (it starts later, :meth:`start_auxiliary_job`) instead of RUNNING.
        """
        with self._lock:
            # Kill and remove old job with the same action_key
            for old in list(self._jobs):
                if old.action_key and old.action_key == action_key:
                    self._stop_job_locked(old, KILL_REASON_REPLACED)
                    self._jobs.remove(old)

            job = ExecutionJob(
                job_id=self._next_id,
                job_type=job_type,
                display_name=display_name,
                action_key=action_key,
                source_path=source_path,
                status=JobStatus.PENDING if pending else JobStatus.RUNNING,
                start_time=None if pending else datetime.now(),
            )
            self._next_id += 1

            # Determine insertion position
            if insert_before_source and source_path is not None:
                idx = len(self._jobs)
                for i, j in enumerate(self._jobs):
                    if (
                        j.job_type == JobType.SCENARIO
                        and j.source_path == source_path
                    ):
                        idx = i
                        break
                self._jobs.insert(idx, job)
            else:
                self._jobs.append(job)

            self._pending_select_job_id = job.job_id

        self._notify_status_change(job)
        return job

    def record_finished_job(self, job_type: JobType, display_name: str, action_key: str, lines: list[str], *,
                            success: bool, source_path: Path | None = None) -> ExecutionJob:
        """Add a finished auxiliary job whose log is *lines*: the record of something the GUI did itself (a
        database change, an editor that would not start), shown in the Execution window with the jobs."""
        job = self.add_auxiliary_job(job_type, display_name, action_key, source_path=source_path)
        for line in lines:
            self.append_stdout(job.job_id, line)
        self.finish_job(job.job_id, success)
        return job

    def start_auxiliary_job(self, job: ExecutionJob) -> bool:
        """Start the PENDING auxiliary job *job* (``add_auxiliary_job(pending=True)``): RUNNING from now.  False,
        and nothing changes, when it was stopped (KILLED) or removed from the list while it waited: its worker then
        does not run it."""
        with self._lock:
            if job.status is not JobStatus.PENDING or all(j is not job for j in self._jobs):
                return False
            job.status = JobStatus.RUNNING
            job.start_time = datetime.now()
            self._pending_select_job_id = job.job_id
        self._notify_status_change(job)
        return True

    def append_stdout(self, job_id: int, line: str) -> None:
        """Thread-safe append of a stdout line to a job (control characters shown as ``\\xNN``)."""
        line = printable(line, keep_newlines=True)
        with self._lock:
            job = self._get_job(job_id)
            if job is not None:
                job.stdout_lines.append(line)

    def finish_job(self, job_id: int, success: bool) -> None:
        """Mark an auxiliary job as finished (SUCCESS or FAILED); a job the GUI stopped stays KILLED."""
        with self._lock:
            job = self._get_job(job_id)
            if job is None:
                return
            job.process = None
            if job.status is JobStatus.KILLED:
                self._note_stop_locked(job)
                return
            now = datetime.now()
            job.end_time = now
            job.finish_timestamp = now.strftime(TIMESTAMP_FORMAT)
            job.status = JobStatus.SUCCESS if success else JobStatus.FAILED
        self._notify_status_change(job)

    def remove_jobs_for_source(self, source_path: Path) -> None:
        """Remove every job of the input source whose file is *source_path*: its scenario jobs and the auxiliary
        jobs created for it (``add_auxiliary_job(source_path=…)``, its pre-run conversion).

        Running or pending jobs are stopped first (recorded as killed: "its input source was removed").  A
        removed job's worker still finishes its run record, and its output folder stays busy until then.
        """
        with self._lock:
            to_remove = [job for job in self._jobs if job.source_path == source_path]
            for job in to_remove:
                self._stop_job_locked(job, KILL_REASON_SOURCE_REMOVED)
                self._jobs.remove(job)

    def start(self) -> None:
        """Start executing pending jobs up to *max_workers* concurrently.

        Launches a scheduler thread that monitors and dispatches jobs.
        """
        with self._lock:
            if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
                return
            self._wind_down = False
            self._stopped = False
            self._batch_started_at = datetime.now()

        # Pre-create the shared results.sqlite once, in-process, before any
        # scenario subprocess runs. Each run writes its alternative at the
        # end via the spinedb write-method; spinedb_api gives writers a
        # 1800s busy_timeout so concurrent *appends* to an existing file
        # serialize safely. The unsafe part is the create-from-JSON path,
        # whose guard is a non-atomic os.path.exists() — on a project's
        # first batch every parallel subprocess would otherwise find the
        # file missing and race to build the schema. Doing it here once
        # closes that race without touching the engine writer.
        self._precreate_results_db_if_needed()

        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop, daemon=True
        )
        self._scheduler_thread.start()

        if self._watchdog is None:
            self._watchdog = MemoryWatchdog(self)
        self._watchdog.start()

    def _precreate_results_db_if_needed(self) -> None:
        """Initialize the shared results.sqlite schema once before the batch.

        No-op unless the SpineDB output is enabled and at least one scenario
        job is pending. Idempotent (``ensure_results_db`` short-circuits on
        an existing file). Non-fatal: on failure the scenario subprocesses
        fall back to creating it themselves (the pre-existing behaviour).
        """
        if not getattr(self.settings, "auto_generate_comp_spinedb", False):
            return
        with self._lock:
            has_pending = any(
                j.job_type == JobType.SCENARIO and j.status == JobStatus.PENDING
                for j in self._jobs
            )
        if not has_pending:
            return
        db_url = sqlite_url_string(project_paths.results_db(self.project_path))
        try:
            from flextool.process_outputs.write_spinedb import ensure_results_db
            ensure_results_db(db_url)
        except Exception:
            logger.warning(
                "Could not pre-create results SpineDB at %s; scenario runs "
                "will attempt to create it (possible cold-start race).",
                db_url, exc_info=True,
            )

    # ------------------------------------------------------------------
    # Scheduler
    # ------------------------------------------------------------------

    def _pick_next_pending(self) -> "ExecutionJob | None":
        """Choose the next pending scenario job to dispatch this tick.

        Must be called while holding ``self._lock``. Resets and sets the
        ``_thread_limited`` / ``_memory_limited`` status flags, and on a
        successful pick increments ``_running_count``. Returns the chosen
        job, or ``None`` when nothing can start.

        Admission rules, in order:
          1. Thread slots (``max_workers``) always bind — a full pool sets
             ``_thread_limited`` and nothing starts, even forced jobs. This is
             the upper limit on concurrency; live RAM decides how much of it is
             actually used.
          2. A job flagged ``force_start`` bypasses the memory check and is
             admitted ahead of the queue.
          3. With nothing running, the first scenario is admitted
             unconditionally — even if its estimate says it might not fit — so
             a single oversized scenario always gets its shot and a tight
             machine never deadlocks.
          4. Otherwise the live free-RAM check (``_memory_admits``) binds;
             failing it sets ``_memory_limited``.

        On a successful pick the job is marked RUNNING here, under the lock, so
        the scheduler's immediate re-pick can't double-dispatch the same
        still-PENDING job before its worker thread starts.

        The memory-guard switch does NOT enter here: it only governs the
        watchdog's killing. How many runs start is always limited by RAM, and
        ``force_start`` is the deliberate per-job override.
        """
        self._thread_limited = False
        self._memory_limited = False
        if self._wind_down or self._pip_running_locked():
            return None             # a run that starts while pip changes the packages can find them incomplete

        candidate: ExecutionJob | None = None
        forced: ExecutionJob | None = None
        # A job whose output folder belongs to a running job, or to a pending job ahead of it, waits: two runs
        # in one folder would overwrite each other's results and run record, and the second would empty the
        # first's work folder.  A job's folder stays busy until its worker has finished the run record, after
        # the job has already ended (or been removed from the list).
        busy = set(self._subdirs_in_use) | {
            j.output_subdir for j in self._jobs
            if j.job_type == JobType.SCENARIO and j.status == JobStatus.RUNNING and j.output_subdir
        }
        for job in self._jobs:
            if job.job_type == JobType.SCENARIO and job.status == JobStatus.PENDING:
                if job.output_subdir and job.output_subdir in busy:
                    continue
                if job.output_subdir:
                    busy.add(job.output_subdir)
                if candidate is None:
                    candidate = job
                if forced is None and job.force_start:
                    forced = job
                if forced is not None:
                    break
        if candidate is None:
            return None

        if self._running_count >= self._max_workers:
            self._thread_limited = True
            return None

        if forced is not None:
            chosen = forced
        elif self._running_count == 0:
            # Always give at least one scenario its shot, fit or not.
            chosen = candidate
        else:
            estimate_gb, source = self._compute_memory_budget_for_job(candidate)
            if self._memory_admits(candidate, source, estimate_gb):
                chosen = candidate
            else:
                self._memory_limited = True
                return None

        # Mark RUNNING under the lock so the scheduler's immediate re-pick
        # doesn't see this job as still-PENDING and dispatch it twice. The
        # worker thread re-asserts this (idempotent) and sets start_time.
        chosen.status = JobStatus.RUNNING
        self._running_count += 1
        if chosen.output_subdir:
            self._subdirs_in_use.add(chosen.output_subdir)
        return chosen

    def _scheduler_loop(self) -> None:
        """Main loop of the scheduler thread.

        The lock is only held for brief critical sections (checking state,
        updating counters).  It is never held while spawning threads,
        running subprocesses, sleeping, or calling callbacks.
        """
        while True:
            # --- brief lock: read state ---
            with self._lock:
                if self._stopped:
                    break

                next_job = self._pick_next_pending()

                # Check if all SCENARIO jobs are done (auxiliary jobs are
                # managed externally and don't block the scheduler).  A job
                # whose worker is still finishing its run record counts: the
                # post-execution step reads those records.
                any_active = bool(self._subdirs_in_use) or any(
                    j.status in (JobStatus.PENDING, JobStatus.RUNNING)
                    for j in self._jobs
                    if j.job_type == JobType.SCENARIO
                )
            # --- lock released ---

            # Spawn the worker thread WITHOUT holding the lock
            if next_job is not None:
                worker = threading.Thread(
                    target=self._run_job, args=(next_job,), daemon=True
                )
                worker.start()
                continue  # Re-check immediately for more slots

            if not any_active:
                # All jobs finished — run post-execution in a separate thread
                # so the scheduler exits promptly and start() can launch a new
                # scheduler if the user submits more jobs.
                def _post():
                    self._run_post_execution()
                    if self._on_all_finished is not None:
                        try:
                            self._on_all_finished()
                        except Exception:
                            logger.exception("on_all_finished callback failed")
                threading.Thread(target=_post, daemon=True).start()
                break

            time.sleep(0.1)

    # ------------------------------------------------------------------
    # Job execution
    # ------------------------------------------------------------------

    def _run_job(self, job: ExecutionJob) -> None:
        """Run a single job in a worker thread.

        The GUI is the run's pipe owner: a :class:`RunLogOwner` (created before the engine starts, holding the
        command line) writes the engine's output into the run's ``_run.log`` and, at the end, finishes a
        ``_run_status.json`` the engine could not finish (a kill, a crash).  The order at the end is fixed: the
        engine has ended, the record is finished (then ``on_run_record_closed``), and only then is the job's output
        folder free for the next job and ``worker_done`` set.  That last step runs whatever failed before it.
        """
        with self._lock:
            self._live_waits.add(job.worker_done)
        owner: RunLogOwner | None = None
        proc: subprocess.Popen | None = None
        launch: tuple[str, list[str]] | None = None  # (launched_at, command) of the engine
        try:
            try:
                with self._lock:
                    # Stopped between its pick and this thread's start (a kill, "delete source", closing
                    # FlexTool): it never starts, and KILLED is never overwritten with RUNNING.
                    if job.status is JobStatus.KILLED:
                        return
                    job.status = JobStatus.RUNNING
                    job.start_time = datetime.now()
                    self._failed_runs.pop((job.source_number, job.scenario_name), None)
                self._notify_status_change(job)

                # xlsx conversion must be done before jobs are dispatched
                if job.is_xlsx_source and job.source_path not in self._converted_xlsx:
                    raise RuntimeError(
                        f"Bug: xlsx source '{job.source_name}' was not pre-converted"
                    )

                # Step 2: Build and run the main FlexTool command
                work_folder = self.project_path / "work" / job.output_subdir

                # Clean work folder so re-executions start fresh (only ever a folder under <project>/work/)
                if work_folder.exists():
                    require_strictly_inside(work_folder, self.project_path / "work")
                    shutil.rmtree(work_folder, ignore_errors=True)
                work_folder.mkdir(parents=True, exist_ok=True)

                cmd = self._build_run_command(job, work_folder)

                estimate_gb, _src = self._compute_memory_budget_for_job(job)
                with self._lock:
                    job.memory_cap_gb = estimate_gb

                wrapped_cmd = scope_command(cmd)
                logger.info("Running job %d (%s):\n%s", job.job_id, job.scenario_name, format_cmd_for_log(wrapped_cmd))
                # The command as a terminal would run it (``flextool-run ...``): the first line of the progress
                # output, for copying, and of the run's _run.log.
                cmd_str = format_cmd_for_log(terminal_command(wrapped_cmd))
                owner = RunLogOwner(launcher="gui", preamble=[cmd_str, ""])

                # Log the CLI command as the first line in the progress output
                with self._lock:
                    job.stdout_lines.append(cmd_str)
                    job.stdout_lines.append("")
                self._notify_status_change(job)

                # Run from flextool root so relative paths (templates/, etc.) work
                flextool_root = Path.cwd()  # subprocess cwd — user workspace, formerly the repo root

                # The pipe-owner variables (docs/dev/architecture.md, "Runtime options" item 4): the engine prints
                # the run-record marker instead of copying its own output into _run.log, and writes UTF-8 unbuffered;
                # glibc's malloc arena cap, which glibc reads when the engine starts (``engine_env``).
                env = engine_env(
                    PYTHONUNBUFFERED="1",
                    PYTHONIOENCODING="utf-8",
                    **{RUN_LOG_OWNER_ENV: "1"},
                )
                popen_kwargs = dict(
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                    cwd=str(flextool_root), env=env,
                )
                # Taken just before the start: a record in the folder that started at or after it is this
                # run's own (or a later run's), never one to replace (``record_run_without_marker``).
                launch = (now_iso(), list(cmd))
                proc = subprocess.Popen(wrapped_cmd, **popen_kwargs)
                killed = False
                with self._lock:
                    # Check if killed while we were setting up
                    if job.status == JobStatus.KILLED:
                        killed = True
                    else:
                        job.process = proc

                if killed:
                    kill_process_tree(proc)
                    proc.wait()
                    return

                # Read stdout line by line
                assert proc.stdout is not None
                for line in proc.stdout:
                    # Control characters inside a line are shown as \xNN in the log window and _run.log.
                    stripped = printable(line.rstrip("\r\n"))
                    if not owner.feed(stripped):
                        # The engine's run-record marker (its record now says "running"), or a line for the
                        # run log only (not shown).
                        if job.run_record_folder != owner.folder:
                            with self._lock:
                                job.run_record_folder = owner.folder
                            self._notify_status_change(job)
                        continue
                    with self._lock:
                        job.stdout_lines.append(stripped)
                        # Fast-path warmed flip: the solver has loaded the matrix
                        # and begun reserving memory, so this job's RSS is now a
                        # reliable footprint. The watchdog's RSS-plateau backstop
                        # covers quiet/suppressed logs where no marker appears.
                        if not job.footprint_solid and _is_solver_warm_marker(stripped):
                            job.footprint_solid = True
                    # Notify so the GUI can update the log view
                    self._notify_status_change(job)

                return_code = proc.wait()

                # Finalise
                now = datetime.now()
                peak_to_record: tuple[ExecutionJob, float] | None = None
                with self._lock:
                    if job.status == JobStatus.KILLED:
                        return
                    job.end_time = now
                    job.finish_timestamp = now.strftime(TIMESTAMP_FORMAT)
                    job.process = None
                    if return_code == 0:
                        job.status = JobStatus.SUCCESS
                        runtime_s = (
                            (now - job.start_time).total_seconds()
                            if job.start_time else 0.0
                        )
                        # Capture under lock; persist below (outside lock) to
                        # avoid blocking other workers on YAML I/O.
                        peak_to_record = (job, runtime_s)
                    else:
                        job.status = JobStatus.FAILED
                        if job.killed_for_memory:
                            job.stdout_lines.append(
                                f"[execution_manager] Killed: {job.kill_reason or 'memory pressure'}"
                            )
                        from flextool import env_check
                        if env_check.is_native_fault(return_code):
                            job.native_fault = True
                            job.stdout_lines.append(
                                f"[execution_manager] Process crashed: "
                                f"{env_check.describe_fault(return_code)} "
                                f"(exit code {return_code})"
                            )
                            job.stdout_lines.append(
                                "[execution_manager] This is a native library crash, "
                                "not a model error. It may be an incompatible solver "
                                "wheel (polars or HiGHS) that FlexTool can re-install — "
                                "see the prompt at the next start, or run 'Update "
                                "FlexTool'. If the solver check passes, the cause is "
                                "usually the Python environment itself: a venv built on "
                                "Anaconda/conda, or running from a network/mapped drive. "
                                "Rebuild from a clean python.org Python on a local disk."
                            )
                        else:
                            job.stdout_lines.append(
                                f"[execution_manager] Process exited with code {return_code}"
                            )
                    self._prune_old_jobs(job)
                if peak_to_record is not None:
                    self._record_scenario_peak(*peak_to_record)
                self._notify_status_change(job)

            except Exception as exc:  # noqa: BLE001 - the job fails and its own log says why
                logger.exception("Unexpected error running job %d (%s)", job.job_id, job.scenario_name)
                with self._lock:
                    # The reason shows in the job's log pane too (a child that could not start, a folder outside
                    # the project), not only in flextool_gui.log.
                    job.stdout_lines.append(f"[execution_manager] The job failed: {type(exc).__name__}: {exc}")
                    if job.status is not JobStatus.KILLED:
                        job.status = JobStatus.FAILED
                        job.end_time = datetime.now()
                        job.finish_timestamp = job.end_time.strftime(TIMESTAMP_FORMAT)
                self._notify_status_change(job)
            finally:
                self._finish_run_record(job, proc, owner, launch)
        finally:
            # Last: the folder is free for the next job only once its record is finished.
            with self._lock:
                self._running_count -= 1
                if job.output_subdir:
                    self._subdirs_in_use.discard(job.output_subdir)
                self._live_waits.discard(job.worker_done)
            job.worker_done.set()

    def _finish_run_record(
        self,
        job: ExecutionJob,
        proc: subprocess.Popen | None,
        owner: RunLogOwner | None,
        launch: tuple[str, list[str]] | None = None,
    ) -> None:
        """Stop an engine still running, finish its run record and call ``on_run_record_closed``; never raises.

        An engine that ended before it started its record (an early error, a kill in its first seconds) gets a
        minimal ``failed`` / ``killed`` record in the job's folder (``record_run_without_marker``), so the
        folder's earlier results are no longer offered as the latest run's.
        """
        try:
            if proc is not None and proc.poll() is None:
                # The job failed here while its engine still runs: stop it, so no second run starts in its
                # folder and the run record below is finished.
                kill_process_tree(proc)
                proc.wait()
        except Exception:
            logger.exception("Could not stop the engine of job %d (%s)", job.job_id, job.scenario_name)
        with self._lock:
            self._note_stop_locked(job)
        if owner is None:
            if self._note_missing_folder(job, None) and self._on_run_record_closed is not None:
                try:
                    self._on_run_record_closed(job)
                except Exception:
                    logger.exception("on_run_record_closed callback failed for job %d", job.job_id)
            return
        try:
            with self._lock:
                killed = job.status is JobStatus.KILLED or job.killed_for_memory
                kill_reason = job.kill_reason or KILL_REASON_WINDOW
            expected = None
            if proc is not None and launch is not None and job.output_subdir:
                folder = project_paths.parquet_dir(self.project_path) / job.output_subdir
                expected = ExpectedRun(
                    folder=folder, pid=proc.pid, launched_at=launch[0], argv=launch[1],
                    input={"db_url": job.input_db_url, "scenario": job.scenario_name},
                    output={"location": str(self.project_path), "subdir": job.output_subdir,
                            "parquet_dir": str(folder)},
                )
            owner.close(
                proc.returncode if proc is not None else None,
                killed=killed,
                kill_reason=kill_reason if killed else None,
                expected=expected,
            )
        except Exception:
            logger.exception("Could not finish the run record of job %d (%s)", job.job_id, job.scenario_name)
            return
        changed = owner.record_changed
        try:
            changed = self._note_outcome(job, owner, proc) or changed
        except Exception:
            logger.exception("Could not note the outcome of job %d (%s)", job.job_id, job.scenario_name)
        if changed and self._on_run_record_closed is not None:
            try:
                self._on_run_record_closed(job)
            except Exception:
                logger.exception("on_run_record_closed callback failed for job %d", job.job_id)


    def _note_outcome(self, job: ExecutionJob, owner: RunLogOwner, proc: subprocess.Popen | None) -> bool:
        """After the run record is finished: the run's model-changing warnings (``job.model_warnings``), a run whose
        final record could not be written (the job FAILED, its log's last line says so), a failed run that left
        no result folder (``failed_runs``).  Returns whether the executed list must be read again."""
        if owner.record_error is not None and owner.folder is not None and owner.run_id is not None:
            reason = unwritten_record_reason(owner.record_error)
            with self._lock:
                self._unwritten_records[owner.folder.resolve()] = (owner.run_id, reason)
                if job.status is not JobStatus.KILLED:
                    job.status = JobStatus.FAILED
                job.stdout_lines.append(reason[0].upper() + reason[1:] + ".")
            self._notify_status_change(job)
            return True
        if owner.folder is not None:
            if job.status is JobStatus.SUCCESS:
                found = tuple(model_warnings(read_status_file(owner.folder)))
                with self._lock:
                    job.model_warnings = found
            return False
        return self._note_missing_folder(job, proc.returncode if proc is not None else None)

    def _note_missing_folder(self, job: ExecutionJob, returncode: int | None) -> bool:
        """Keep a FAILED scenario job whose result folder does not exist as a failed run (``failed_runs``)."""
        if job.job_type is not JobType.SCENARIO or job.status is not JobStatus.FAILED or not job.output_subdir:
            return False
        folder = project_paths.parquet_dir(self.project_path) / job.output_subdir
        if folder.exists():
            return False
        reason = missing_folder_reason(folder, self.project_path, returncode)
        with self._lock:
            self._failed_runs[(job.source_number, job.scenario_name)] = FailedRun(
                job.source_number, job.scenario_name, folder, reason, job.finish_timestamp, tuple(job.stdout_lines))
        return True

    def failed_runs(self) -> list[FailedRun]:
        """The scenario runs of this session that failed before their result folder existed (the latest of each)."""
        with self._lock:
            return list(self._failed_runs.values())

    def forget_failed_run(self, source_number: int, scenario_name: str) -> None:
        """Drop the failed run of *scenario_name* of source *source_number* (its row was deleted)."""
        with self._lock:
            self._failed_runs.pop((source_number, scenario_name), None)

    def unwritten_record(self, folder: Path, run_id: str | None) -> str | None:
        """The reason when the final run record of the run *run_id* in *folder* could not be written (it still
        says ``running``), else ``None``."""
        with self._lock:
            known = self._unwritten_records.get(folder.resolve())
        return known[1] if known is not None and known[0] == run_id else None

    @staticmethod
    def _note_stop_locked(job: ExecutionJob) -> None:
        """End a job the window stopped with its reason as the last line of its log, once (caller holds the lock)."""
        if job.status is not JobStatus.KILLED or job.stop_noted:
            return
        job.stop_noted = True
        reason = job.kill_reason or KILL_REASON_WINDOW
        job.stdout_lines.append(reason[0].upper() + reason[1:] + ".")

    # ------------------------------------------------------------------
    # Control methods
    # ------------------------------------------------------------------

    def pause(self) -> None:
        """Let currently running jobs finish but don't start new ones."""
        with self._lock:
            self._wind_down = True

    def resume(self) -> None:
        """Resume starting new jobs after a pause.

        If the scheduler thread has exited (all jobs were done when paused),
        a new scheduler is started.
        """
        with self._lock:
            self._wind_down = False
        # Re-launch the scheduler if it has exited
        self.start()

    @property
    def is_paused(self) -> bool:
        """Return True if the manager is in wind-down / paused state."""
        with self._lock:
            return self._wind_down

    def _stop_job_locked(self, job: ExecutionJob, reason: str) -> threading.Thread | None:
        """Stop *job* on purpose; the caller holds ``self._lock``.

        A RUNNING job becomes KILLED with *reason* as its ``kill_reason`` (unless one is set already) before its
        process is killed, so its worker records the run as ``killed`` with that reason, never as a crash or an
        out-of-memory kill.  A job still being set up (no process yet) is KILLED too: its worker does not start
        the engine.  A PENDING job becomes KILLED.  Returns the thread that stops an auxiliary job's process
        tree when one was started (it waits, so it never runs under the lock).
        """
        if job.status is JobStatus.PENDING:
            job.status = JobStatus.KILLED
            return None
        if job.status is not JobStatus.RUNNING:
            return None
        job.status = JobStatus.KILLED
        job.kill_reason = job.kill_reason or reason
        job.end_time = datetime.now()
        job.finish_timestamp = job.end_time.strftime(TIMESTAMP_FORMAT)
        if job.process is None:
            return None
        if job.stop_file is not None:
            job.stop_started = True
            thread = threading.Thread(
                target=self._stop_aux_job, args=(job.process, job.stop_file, job.kill_reason, job.graceful_stop),
                name=f"flextool-stop-job-{job.job_id}", daemon=True,
            )
            self._live_waits.add(thread)
            thread.start()
            return thread
        kill_process_tree(job.process)
        return None

    def _stop_aux_job(self, proc: subprocess.Popen, stop_file: Path, reason: str, graceful: bool) -> None:
        """The stop thread of an auxiliary job (see :func:`stop_aux_tree`; *graceful*: the job's own process ends
        on the stop file itself and gets ``AUX_RESTORE_GRACE_S`` first)."""
        try:
            stop_aux_tree(proc, stop_file, reason, own_grace_s=AUX_RESTORE_GRACE_S if graceful else None)
        except Exception:
            logger.exception("Could not stop an auxiliary job's processes")
            kill_process_tree(proc)
        finally:
            with self._lock:
                self._live_waits.discard(threading.current_thread())

    def kill_all(self, reason: str = KILL_REASON_WINDOW) -> None:
        """Kill all running jobs and cancel pending ones; the run records give *reason*."""
        with self._lock:
            self._stopped = True
            for job in self._jobs:
                self._stop_job_locked(job, reason)

    def cleanup(self, progress: Callable[[], None] | None = None) -> None:
        """Stop every job and wait (at most ``CLEANUP_WAIT_S``) for their run records. Called on exit.

        This method is registered with ``atexit`` so it runs when Python
        exits normally (``sys.exit``, end of script).  It is also safe to
        call explicitly from signal handlers or window-close callbacks --
        the method is idempotent.  Running jobs are recorded as killed ("FlexTool
        was closed").  The worker threads are daemon threads, so without the
        wait the process could end before they finish the records; jobs
        already taken off the list are waited for as well.  The wait is done
        without the lock (the workers need it to finish).  *progress*, when
        given, is called about every 0.1 s while waiting (the window keeps
        its event loop going with it).
        """
        if self._watchdog is not None:
            self._watchdog.stop()
        with self._lock:
            self._stopped = True
            for job in self._jobs:
                self._stop_job_locked(job, KILL_REASON_CLOSED)
            waits = list(self._live_waits)
        if not waits:
            return
        logger.info("Waiting up to %.0f s for %d job(s) to finish their run records.", CLEANUP_WAIT_S, len(waits))
        deadline = time.monotonic() + CLEANUP_WAIT_S
        pending = waits
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            step = min(0.1, remaining)
            first = pending[0]
            if isinstance(first, threading.Thread):
                first.join(step)
            else:
                first.wait(step)
            pending = [w for w in pending if not _wait_done(w)]
            if pending and progress is not None:
                try:
                    progress()
                except Exception:
                    logger.debug("cleanup progress callback failed", exc_info=True)
        if pending:
            logger.warning("%d job(s) did not finish their run records within %.0f s of closing.", len(pending),
                           CLEANUP_WAIT_S)

    def retire(self, reason: str) -> None:
        """The window drops this manager (project switch or delete): every job is stopped (their run records give
        *reason*), no new job starts and the memory watchdog stops.  A worker still finishing its run record keeps
        the manager until it is done (and the exit waits for it); then nothing holds it."""
        self.kill_all(reason)
        if self._watchdog is not None:
            self._watchdog.stop()

    def kill_job(self, job_id: int) -> None:
        """Kill a specific running job (recorded as "stopped from the FlexTool window")."""
        with self._lock:
            job = self._get_job(job_id)
            if job is not None and job.status is JobStatus.RUNNING:
                self._stop_job_locked(job, KILL_REASON_WINDOW)
        if job:
            self._notify_status_change(job)

    def _prune_old_jobs(self, finished_job: ExecutionJob) -> None:
        """Remove previous jobs for the same scenario after a job finishes.

        Must be called while holding ``self._lock``.

        Only applies to SCENARIO jobs.  Auxiliary jobs are pruned via
        ``action_key`` in :meth:`add_auxiliary_job`.

        Rules:
        - New job succeeded → remove all previous jobs for this scenario.
        - New job failed    → remove previous failed/killed jobs, keep successful ones.
        """
        if finished_job.job_type != JobType.SCENARIO:
            return
        to_remove = []
        for old in self._jobs:
            if old is finished_job:
                continue
            if old.job_type != JobType.SCENARIO:
                continue
            if (old.source_number, old.scenario_name) != (
                finished_job.source_number, finished_job.scenario_name
            ):
                continue
            if old.status in (JobStatus.PENDING, JobStatus.RUNNING):
                continue
            if finished_job.status == JobStatus.SUCCESS:
                to_remove.append(old)
            elif old.status in (JobStatus.FAILED, JobStatus.KILLED):
                to_remove.append(old)
        for old in to_remove:
            self._jobs.remove(old)

    def remove_job(self, job_id: int) -> None:
        """Remove a finished or pending job from the list."""
        with self._lock:
            job = self._get_job(job_id)
            if job and job.status in (
                JobStatus.PENDING,
                JobStatus.SUCCESS,
                JobStatus.FAILED,
                JobStatus.KILLED,
            ):
                self._jobs.remove(job)

    def move_pending_up(self, job_id: int) -> None:
        """Move a pending job one position earlier in the queue."""
        with self._lock:
            job = self._get_job(job_id)
            if job is None or job.status != JobStatus.PENDING:
                return
            idx = self._jobs.index(job)
            if idx <= 0:
                return
            # Swap with the previous item (only if it is also pending)
            prev = self._jobs[idx - 1]
            if prev.status == JobStatus.PENDING:
                self._jobs[idx - 1], self._jobs[idx] = self._jobs[idx], self._jobs[idx - 1]

    def move_pending_down(self, job_id: int) -> None:
        """Move a pending job one position later in the queue."""
        with self._lock:
            job = self._get_job(job_id)
            if job is None or job.status != JobStatus.PENDING:
                return
            idx = self._jobs.index(job)
            if idx >= len(self._jobs) - 1:
                return
            # Swap with the next item (only if it is also pending)
            nxt = self._jobs[idx + 1]
            if nxt.status == JobStatus.PENDING:
                self._jobs[idx], self._jobs[idx + 1] = self._jobs[idx + 1], self._jobs[idx]

    def set_force_start(self, job_id: int, force: bool = True) -> None:
        """Flag (or unflag) a pending scenario job to bypass the memory check.

        Only affects ``PENDING`` ``SCENARIO`` jobs; finished or running jobs
        are ignored. A forced job is admitted by the scheduler ahead of the
        memory-reserve check, but still respects the thread-slot limit and
        the watchdog.
        """
        with self._lock:
            job = self._get_job(job_id)
            if (
                job is not None
                and job.job_type == JobType.SCENARIO
                and job.status == JobStatus.PENDING
            ):
                job.force_start = bool(force)

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def get_jobs(self) -> list[ExecutionJob]:
        """Return a copy of the job list."""
        with self._lock:
            return list(self._jobs)

    def get_stdout(self, job_id: int) -> list[str]:
        """Get stdout lines for a specific job."""
        with self._lock:
            job = self._get_job(job_id)
            if job is None:
                return []
            return list(job.stdout_lines)

    def pip_running(self, before: int | None = None) -> bool:
        """Whether a job changes FlexTool's Python packages now (with *before*: a job listed before that job id)."""
        with self._lock:
            return self._pip_running_locked(before)

    def _pip_running_locked(self, before: int | None = None) -> bool:
        return any(j.job_type in PIP_JOBS and j.status is JobStatus.RUNNING and (before is None or j.job_id < before)
                   for j in self._jobs)

    def has_pending_or_running(self) -> bool:
        """Check if there are any pending or running jobs (any type)."""
        with self._lock:
            return any(
                j.status in (JobStatus.PENDING, JobStatus.RUNNING) for j in self._jobs
            )

    def get_execution_status(self) -> dict:
        """Return a snapshot of the dispatcher's state for the GUI status bar.

        Keys:
            running          int  — number of currently running scenario jobs
            max_threads      int  — current ``max_workers`` setting
            pending          int  — number of queued scenario jobs
            pip_running      bool — pending jobs wait until pip has changed FlexTool's packages
            used_gb          float — system RAM in use (total - available)
            total_gb         float — system RAM total
            thread_limited   bool  — pending jobs are being held by max_workers
            memory_limited   bool  — pending jobs are being held by free RAM
                                     (live ``vm.available`` admission check)
            memory_guard     bool  — whether the memory guard is active this session
        """
        with self._lock:
            running = self._running_count
            max_threads = self._max_workers
            pending = sum(
                1 for j in self._jobs
                if j.job_type == JobType.SCENARIO and j.status == JobStatus.PENDING
            )
            thread_limited = self._thread_limited
            memory_limited = self._memory_limited
            memory_guard = self._memory_guard_enabled
        try:
            vm = psutil.virtual_memory()
            total_gb = vm.total / (1024 ** 3)
            used_gb = (vm.total - vm.available) / (1024 ** 3)
        except Exception:
            total_gb = 0.0
            used_gb = 0.0
        return {
            "running": running,
            "max_threads": max_threads,
            "pending": pending,
            "pip_running": self.pip_running(),
            "used_gb": used_gb,
            "total_gb": total_gb,
            "thread_limited": thread_limited,
            "memory_limited": memory_limited,
            "memory_guard": memory_guard,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_job(self, job_id: int) -> ExecutionJob | None:
        """Find job by ID. Must be called with lock held."""
        for job in self._jobs:
            if job.job_id == job_id:
                return job
        return None

    def _notify_status_change(self, job: ExecutionJob) -> None:
        """Invoke the on_status_change callback (if set)."""
        if self._on_status_change is not None:
            try:
                self._on_status_change(job)
            except Exception:
                logger.exception(
                    "on_status_change callback failed for job %d", job.job_id
                )
