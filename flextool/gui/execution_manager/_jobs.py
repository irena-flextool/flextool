"""The jobs of the execution list: their status, their kind and :class:`ExecutionJob`."""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from pathlib import Path


class JobStatus(Enum):
    PENDING = auto()
    RUNNING = auto()
    SUCCESS = auto()
    FAILED = auto()
    KILLED = auto()


class JobType(Enum):
    """Distinguishes different kinds of jobs in the execution list."""

    SCENARIO = auto()       # FlexTool scenario run
    CONVERSION = auto()     # xlsx → sqlite pre-conversion
    OUTPUT_ACTION = auto()  # output generation (plots, Excel, CSV, comparison)
    OLD_CONVERT = auto()    # old FlexTool 2.0 import
    MIGRATION = auto()      # database schema / data version migration, extensions added
    UPDATE = auto()         # FlexTool self-update (git pull / pip upgrade)
    DB_EDITOR = auto()      # Spine DB Editor launch (recorded only on failure)
    ENV_REPAIR = auto()     # native-library compatibility fix (polars compat runtime, highspy pin)


#: The jobs in which pip changes the packages that every FlexTool program runs from: the others wait for them.
PIP_JOBS = frozenset({JobType.UPDATE, JobType.ENV_REPAIR})


@dataclass
class ExecutionJob:
    """Represents a single job in the execution list.

    For scenario runs, the scenario-specific fields (``scenario_name``,
    ``source_name``, etc.) are populated.  For auxiliary jobs (conversions,
    output actions) only ``display_name`` and ``action_key`` are used.
    """

    job_id: int
    job_type: JobType = JobType.SCENARIO
    display_name: str = ""   # Shown in the tree for non-scenario jobs
    action_key: str = ""     # For replacement: same key → old entry removed
    # --- Scenario-specific fields ---
    scenario_name: str = ""
    source_name: str = ""
    source_number: int = 0
    output_subdir: str = ""  # on-disk folder under output_parquet/
    input_db_url: str = ""   # sqlite:///path/to/input.sqlite, or the path of a nodal-db file
    is_xlsx_source: bool = False
    # The input source's file (ScenarioInfo.source_path): its identity, since two sources may share a name.  Also
    # set on an auxiliary job of a source (its pre-run conversion), so that deleting the source removes it.
    source_path: Path | None = None
    # --- Common fields ---
    status: JobStatus = JobStatus.PENDING
    stdout_lines: list[str] = field(default_factory=list)
    start_time: datetime | None = None
    end_time: datetime | None = None
    process: subprocess.Popen | None = None
    finish_timestamp: str = ""  # DD.MM.YY hh:mm format
    memory_cap_gb: float = 0.0       # snapshot of estimate at dispatch (0 = none)
    peak_rss_mb: float = 0.0         # high-water mark, fed by MemoryWatchdog
    # ``footprint_solid`` flips True once the solver has begun optimising — by a
    # stdout warm-marker (fast path) or the watchdog's RSS-plateau/timeout
    # backstop. Until then the job is "warming": admission only has its
    # estimate (``memory_cap_gb``) to reserve against; afterwards its measured
    # RSS (already reflected in ``vm.available``) is the truth. See admission.
    footprint_solid: bool = False
    _warm_stable_polls: int = 0      # consecutive flat-RSS watchdog polls
    _warm_last_rss_mb: float = 0.0   # RSS at the previous watchdog poll
    killed_for_memory: bool = False  # set by watchdog just before SIGTERM
    kill_reason: str = ""  # populated by watchdog: "exceeded estimate" / "global memory pressure" / "global swap pressure"
    force_start: bool = False  # user override: admit despite the memory-reserve check (watchdog still applies)
    # ``watchdog_exempt`` removes a RUNNING job from the watchdog's kill-victim
    # selection. Long calibrator / RP auxiliary jobs run with no reliable
    # ``memory_cap_gb`` estimate (0), so their ``rss - estimate`` overage would
    # equal their whole RSS and make them the automatic victim under global
    # memory pressure — killed mid-run through no fault of their own. Their peak
    # RSS is still tracked; they are only excluded from being chosen to kill.
    # Set by ``flextool/gui/calibrate_jobs.py``. See MemoryWatchdog._loop.
    watchdog_exempt: bool = False
    native_fault: bool = False  # set on finalize when the process died from a native crash (segfault / illegal instruction)
    # The run folder whose _run_status.json / _run.log this job's engine writes, set when the engine's marker
    # arrives (its record says "running" from then on): the main window refreshes its executed list once then.
    run_record_folder: Path | None = None
    # The first lines of the run's warnings that change what the model did (``run_record.model_warnings``), read
    # when a successful run's record is finished: the job row is orange.
    model_warnings: tuple[str, ...] = ()
    # Whether the job's log already ends with why the window stopped it.
    stop_noted: bool = False
    # Set by the job's worker thread as its very last step, after the run record is finished and the job's
    # output folder is free again.  ``cleanup`` waits for it.
    worker_done: threading.Event = field(default_factory=threading.Event)
    # An auxiliary job whose process starts ``flextool-run`` supervisors: the file that asks them to stop
    # (``FLEXTOOL_RUN_STOP_FILE``), and whether a stop through it has started (its stop thread then owns the file).
    stop_file: Path | None = None
    stop_started: bool = False
    # The job's own process reads ``stop_file`` too and ends cleanly on it (a calibration puts the earlier
    # calibration back): a stop waits for it (``_aux_stop.AUX_RESTORE_GRACE_S``) before killing it.
    graceful_stop: bool = False
