"""Memory of the scenario jobs: the per-platform subprocess wrap (systemd slice on Linux), the solver
"warmed" detection and :class:`MemoryWatchdog`, which tracks peak RSS and kills a job under memory pressure."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from typing import TYPE_CHECKING, Callable

import psutil

from flextool._process_tree import kill_process_tree
from flextool.gui.execution_manager._helpers import logger
from flextool.gui.execution_manager._jobs import ExecutionJob, JobStatus

if TYPE_CHECKING:
    from flextool.gui.execution_manager import ExecutionManager


_slice_probe_cache: dict[str, bool] = {}

def _slice_exists(name: str) -> bool:
    """Return True if a user-level systemd slice with this name is loaded.

    Result is cached for the process lifetime so repeated job spawns don't
    re-probe. Probe failures (missing systemctl, timeout) cache as False.
    """
    if name in _slice_probe_cache:
        return _slice_probe_cache[name]
    loaded = False
    try:
        result = subprocess.run(
            ["systemctl", "--user", "show", name, "--property=LoadState"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=2.0, check=False,
        )
        loaded = "LoadState=loaded" in result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        loaded = False
    _slice_probe_cache[name] = loaded
    if not loaded:
        logger.warning(
            "FLEXTOOL_SLICE=%s requested but slice is not loaded; "
            "running without slice isolation.", name,
        )
    return loaded


def _wrap_linux(
    cmd: list[str],
    estimate_gb: float,
) -> tuple[list[str], dict, Callable[[subprocess.Popen], object | None] | None]:
    """Wrap via systemd-run user scope for slice isolation; no memory cap.

    MemoryHigh throttles allocations (stalls the process) and MemoryMax kills
    it — both interfere with large polars collect_all calls.  The watchdog is
    the sole memory enforcer.  systemd-run is still used so the process can be
    placed in a cgroup slice (FLEXTOOL_SLICE) for scheduling isolation.
    """
    if not shutil.which("systemd-run"):
        return cmd, {}, None
    wrapped = ["systemd-run", "--user", "--scope", "--quiet"]
    slice_name = os.environ.get("FLEXTOOL_SLICE")
    if slice_name and _slice_exists(slice_name):
        wrapped.append(f"--slice={slice_name}")
    wrapped.append("--")
    wrapped.extend(cmd)
    return wrapped, {}, None


def _wrap_windows(
    cmd: list[str],
    estimate_gb: float,
) -> tuple[list[str], dict, Callable[[subprocess.Popen], object | None] | None]:
    """No OS-level memory cap on Windows — MemoryWatchdog is the sole enforcer."""
    return cmd, {}, None


def _wrap_macos(
    cmd: list[str],
    estimate_gb: float,
) -> tuple[list[str], dict, Callable[[subprocess.Popen], object | None] | None]:
    """No OS-level memory cap on macOS — MemoryWatchdog is the sole enforcer."""
    return cmd, {}, None


def _wrap_for_memory_cap(
    cmd: list[str],
    estimate_gb: float,
) -> tuple[list[str], dict, Callable[[subprocess.Popen], object | None] | None]:
    """Optionally wrap a command with a soft memory hint and return Popen extras.

    Returns a triple ``(wrapped_cmd, popen_extras, post_spawn)``:

    * ``wrapped_cmd`` — argv to hand to ``subprocess.Popen``.
    * ``popen_extras`` — kwargs to merge into the ``Popen`` call.
    * ``post_spawn`` — optional callable invoked with the spawned ``Popen``;
      its return value MUST be retained by the caller until the child exits.

    Per-platform mechanism:

    * Linux: transient ``systemd-run --user --scope`` for cgroup slice
      isolation only (``FLEXTOOL_SLICE``). No memory property is set —
      ``MemoryHigh`` throttles allocations and ``MemoryMax`` kills the
      process, both of which stall or abort large solver runs.
    * Windows / macOS: no OS-level wrapping.

    ``MemoryWatchdog`` is the sole memory enforcer on all platforms.
    """
    if estimate_gb < 0:
        estimate_gb = 0
    if sys.platform.startswith("linux"):
        return _wrap_linux(cmd, estimate_gb)
    if sys.platform == "win32":
        return _wrap_windows(cmd, estimate_gb)
    if sys.platform == "darwin":
        return _wrap_macos(cmd, estimate_gb)
    return cmd, {}, None


# --- Solver "warmed" detection ---------------------------------------------
# A scenario job is "warming" from dispatch until its solver has loaded the
# matrix and begun reserving its working memory — the high-water point at
# which its measured RSS is a reliable proxy for its real footprint. Until
# then admission only has an *estimate* to go on (see ExecutionJob.footprint_
# solid and ExecutionManager admission).
#
# These strings are matched case-insensitively as substrings of the job's
# stdout. NONE is load-bearing on its own: the watchdog's RSS-plateau detector
# (see MemoryWatchdog._loop) is the wording-proof, log-level-proof backstop, so
# a HiGHS release that renames any of them — or a quiet ``--solver-log-level``
# that suppresses the block entirely — degrades to a ~10s-later flip rather
# than breaking. ``tests/gui/test_warm_markers.py`` pins them so silent drift
# turns a test red.
_SOLVER_WARM_MARKERS: tuple[str, ...] = (
    "coefficient ranges",          # HiGHS load-time statistics block
    "running highs",               # HiGHS startup banner
    "presolving model",            # HiGHS presolve phase
    "solving lp",                  # HiGHS LP solve phase
    "solving mip",                 # HiGHS MIP solve phase
    "matrix built by polar-high",  # our own engine phase checkpoint
)


def _is_solver_warm_marker(line: str) -> bool:
    """True if *line* shows the solver has begun optimising (memory reserved)."""
    low = line.lower()
    return any(m in low for m in _SOLVER_WARM_MARKERS)


# RSS-plateau backstop (used when no marker is seen — e.g. quiet solver log or
# suppressed phase checkpoints on within-group rolling iters):
#  * consider a job warmed once its RSS grows < WARM_PLATEAU_RATIO between two
#    consecutive polls, for WARM_PLATEAU_POLLS polls in a row, and it has
#    allocated at least WARM_MIN_RSS_MB (HiGHS has actually started);
#  * WARM_TIMEOUT_S is the last-resort anti-deadlock cap.
WARM_PLATEAU_RATIO = 1.03
WARM_PLATEAU_POLLS = 2
WARM_MIN_RSS_MB = 200.0
WARM_TIMEOUT_S = 180.0


class MemoryWatchdog:
    """Polls running scenario jobs every 5s; tracks peak RSS and enforces
    global memory/swap thresholds by killing the job most over its
    budget."""

    POLL_INTERVAL_S = 5.0

    def __init__(self, manager: "ExecutionManager") -> None:
        self._manager = manager
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # Captured at start(): swap usage attributable to other processes
        # (kswapd cache of inactive pages, other apps, etc.). Only swap
        # GROWTH past this baseline counts toward swap_allowance_gb.
        self._baseline_swap_used: int = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        try:
            self._baseline_swap_used = psutil.swap_memory().used
        except (psutil.Error, OSError):  # no swap figure: all swap counts as growth
            self._baseline_swap_used = 0
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _maybe_mark_warmed(self, job: "ExecutionJob", rss_mb: float) -> None:
        """Backstop warmed-detection from measured RSS. Holds ``_manager._lock``.

        Flips ``footprint_solid`` once the job's RSS has plateaued (grew less
        than ``WARM_PLATEAU_RATIO`` for ``WARM_PLATEAU_POLLS`` consecutive
        polls, having allocated at least ``WARM_MIN_RSS_MB``) or a hard
        ``WARM_TIMEOUT_S`` has elapsed. The stdout warm-marker (see
        ``_run_job``) usually flips it sooner; this covers quiet solver logs
        and suppressed phase checkpoints so the auto-stagger never deadlocks.
        """
        if job.footprint_solid:
            return
        if job.start_time is not None:
            elapsed = (datetime.now() - job.start_time).total_seconds()
            if elapsed > WARM_TIMEOUT_S:
                job.footprint_solid = True
                return
        prev = job._warm_last_rss_mb
        if rss_mb >= WARM_MIN_RSS_MB and prev > 0 and rss_mb <= prev * WARM_PLATEAU_RATIO:
            job._warm_stable_polls += 1
        else:
            job._warm_stable_polls = 0
        job._warm_last_rss_mb = rss_mb
        if job._warm_stable_polls >= WARM_PLATEAU_POLLS:
            job.footprint_solid = True

    def _loop(self) -> None:
        while not self._stop.wait(self.POLL_INTERVAL_S):
            try:
                self._tick()
            except Exception:  # noqa: BLE001 - one failed tick must not end memory enforcement for the session
                logger.exception("The memory watchdog's check failed; it checks again in %s s", self.POLL_INTERVAL_S)

    def _tick(self) -> None:
        """One check: measure the running jobs, track their peaks, kill the worst one when memory runs out."""
        with self._manager._lock:
            snapshot = [
                (j, j.process, j.memory_cap_gb, j.watchdog_exempt)
                for j in self._manager._jobs
                if j.status == JobStatus.RUNNING and j.process is not None
            ]

        measured: list[tuple[ExecutionJob, int, int]] = []
        for job, proc, est_gb, exempt in snapshot:
            if proc.poll() is not None:
                continue
            try:
                parent = psutil.Process(proc.pid)
                rss = parent.memory_info().rss
                for child in parent.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            rss_mb = rss / (1024 ** 2)
            with self._manager._lock:
                if rss_mb > job.peak_rss_mb:
                    job.peak_rss_mb = rss_mb
                self._maybe_mark_warmed(job, rss_mb)
            # Exempt jobs (calibrator / RP aux jobs) still have their peak
            # RSS tracked above, but are never eligible to be killed: keep
            # them out of the victim-selection candidate list.
            if exempt:
                continue
            est_bytes = int(est_gb * (1024 ** 3))
            measured.append((job, rss, est_bytes))

        if not measured:
            return

        # Peaks above are always tracked (they feed the learned budget),
        # but with the memory guard switched off we never kill: the user
        # has accepted the OOM risk for this session. Admission still
        # honours the reserve, so this only disables killing.
        if not self._manager._memory_guard_enabled:
            return

        limits = self._manager.execution_limits
        reserve_bytes = int(limits.system_reserve_gb * (1024 ** 3))
        swap_allow_bytes = int(limits.swap_allowance_gb * (1024 ** 3))

        try:
            vm = psutil.virtual_memory()
            sm = psutil.swap_memory()
        except (psutil.Error, OSError):  # no memory figures this tick: check again at the next
            return

        # Both thresholds are safety nets, not independent triggers.
        # We only kill when BOTH are exhausted: the system is short
        # on free RAM AND swap growth has reached the allowance.
        # Plenty of free RAM ⇒ never kill, regardless of swap growth
        # (Linux's kswapd may proactively swap inactive pages even
        # when RAM is plentiful, which is harmless).
        reason = ""
        if vm.available < reserve_bytes:
            swap_growth = max(0, sm.used - self._baseline_swap_used)
            if swap_growth > swap_allow_bytes:
                reason = (
                    f"system out of memory: {vm.available / 1024**3:.1f} GB free "
                    f"(reserve {limits.system_reserve_gb:.1f} GB) and swap grew "
                    f"{swap_growth / 1024**3:.1f} GB since FlexTool started "
                    f"> allowance {limits.swap_allowance_gb:.1f} GB"
                )

        if not reason:
            return

        victim, victim_rss, victim_est = max(
            measured, key=lambda t: t[1] - t[2]
        )
        overage_gb = (victim_rss - victim_est) / 1024**3
        logger.warning(
            "Killing job %d (%s): %s. RSS %.1f GB, estimate %.1f GB (overage %+.1f GB).",
            victim.job_id,
            victim.scenario_name or victim.display_name,
            reason,
            victim_rss / 1024**3,
            victim_est / 1024**3,
            overage_gb,
        )
        with self._manager._lock:
            victim.killed_for_memory = True
            victim.kill_reason = reason
        vproc = victim.process
        if vproc is not None:
            kill_process_tree(vproc)
