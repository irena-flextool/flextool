"""The engine side of the run record: ``_run_status.json`` of one engine run.

:class:`RunRecorder` is created by ``cmd_run_flextool.main`` once the scenario and the output folder are known
(:meth:`RunRecorder.start`), made the process' active recorder (:func:`set_active`) and fed by hooks in the solve
loop, the acceptance check, the Benders driver, the database reader and ``write_outputs``.  Those hooks call
:func:`active`, which returns a no-op recorder when no run is recording (a library call, a test, a replay).
The active recorder is a module global rather than a ``RunnerState`` field because ``write_outputs`` and the
database version check run outside the state the cascade builds, and the console copy and the warning handler
are process-wide anyway.

Writes are throttled to at most one per second (a heartbeat thread flushes a pending change on its 1 s tick and
stamps ``heartbeat_at`` every 30 s); the first and the final write go out at once.  An ``OSError`` while
writing (a Windows reader holding the file, a full disk) is transient: the change stays pending and is retried
after 1, 2, 4, ... (at most 30) seconds, with one warning per streak of failures; the final write always tries,
and :meth:`RunRecorder.close` tries a failed final write once more.  A status that cannot be serialised (a bug)
logs one warning and stops the recorder.  When another run takes the folder over (another ``run_id`` on disk)
this recorder stops writing.  The run record never changes a run's exit code.

``psutil`` (a core dependency) is imported lazily (process start time, :func:`effective_state`).
"""
from __future__ import annotations

import glob
import logging
import math
import os
import platform as _platform
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence, TypeVar

from flextool.run_warnings import CASES_ATTR as _CASES_ATTR
from flextool.run_warnings import CODE_ATTR as _CODE_ATTR
from flextool.run_record._owner import (
    ABANDONED_STATE,
    RESULTS_FORMAT,
    RUN_LOG_FILE,
    RUN_STATUS_FILE,
    STATUS_SCHEMA,
    STATUS_SCHEMA_VERSION,
    STATUS_TMP_PREFIX,
    STATUS_TMP_SUFFIX,
    UNKNOWN_STATE,
    carried_outputs,
    now_iso,
    parse_iso,
    read_status_file,
    status_run_id,
    unusable_reason,
    worst_verdict,
    write_log_header,
    write_status_atomic,
)

if TYPE_CHECKING:
    from flextool.run_options import RunOptions

_logger = logging.getLogger(__name__)

#: The command-line text that identifies an engine process (see :func:`effective_state`).
CMDLINE_TAG = "cmd_run_flextool"
HEARTBEAT_SECONDS = 30.0
_TICK_SECONDS = 1.0
_MIN_WRITE_INTERVAL = 1.0
#: A ``running`` status whose heartbeat is older than this, and whose process is gone, is ``abandoned``.
ABANDONED_AFTER_SECONDS = 600.0
_CREATE_TIME_SLACK = 5.0

MAX_SOLVES = 1000
_KEEP_FIRST_SOLVES = 100
#: The most entries of ``warnings``.  A coded warning (``flextool.run_warnings``) takes one entry per code: ``cases``
#: is the code's total over the run (the console tally's count), ``lines`` how many lines it printed, ``message``
#: the first line and ``messages`` its distinct lines (other solves, other parameters), at most
#: :data:`MAX_CODE_MESSAGES`; ``messages_omitted`` counts the distinct lines left out.
MAX_WARNINGS = 50
MAX_CODE_MESSAGES = 10
_MESSAGE_LIMIT = 2000
_WARNING_MESSAGE_LIMIT = 500
#: The longest wait before a failed write is tried again (the waits double from 1 s).
_RETRY_MAX_SECONDS = 30.0


def _monotonic() -> float:
    """The clock of the write throttle and the retry waits."""
    return time.monotonic()


def _finite(value: Any) -> float | None:
    """*value* as a float when it is a finite number (JSON has no NaN / infinity), else ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _pct(value: float | None) -> str:
    return f"{value * 100:.4g}%" if value is not None else "unknown"


def _jsonable(value: Any) -> Any:
    """A JSON-safe copy of an option value."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (tuple, list)):  # several folders of --solver-config-dir
        return [_jsonable(item) for item in value]
    return str(value)


def _mtime_iso(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(stamp).astimezone().isoformat(timespec="seconds")


def _versions() -> dict[str, str | None]:
    """``versions`` of a run record: the plain FlexTool version (compared), the test-build tag (``None`` outside a
    test build; shown with the version, :func:`writer_version_label`) and the solver stack's versions."""
    from importlib.metadata import PackageNotFoundError, version

    from flextool import project_paths
    from flextool.update_flextool.install_info import flextool_version

    out: dict[str, str | None] = {"flextool": flextool_version(), "test_build": project_paths.TEST_BUILD_TAG or None}
    for key, dist in (("polar_high", "polar-high"), ("highspy", "highspy")):
        try:
            out[key] = version(dist)
        except PackageNotFoundError:
            out[key] = None
    return out


def _host_key() -> tuple[str, str]:
    return socket.gethostname(), sys.platform


def _cmdline_tag(cmdline: Sequence[str]) -> str:
    """The text of this process' command line that :func:`effective_state` looks for later.

    ``cmd_run_flextool`` for the engine module (``-m flextool.cli.cmd_run_flextool``, the GUI, the supervisor);
    ``run_flextool`` for the root ``run_flextool.py`` script; else the program's name (a Spine Toolbox console
    runs the engine inside ``python -i``), where the start time alone tells a reused pid apart.
    """
    joined = " ".join(cmdline)
    for tag in (CMDLINE_TAG, "run_flextool"):
        if tag in joined:
            return tag
    if cmdline:
        return os.path.basename(cmdline[0]) or CMDLINE_TAG
    return CMDLINE_TAG


def _process_info() -> dict[str, Any]:
    create_time: float | None = None
    cmdline: list[str] = list(sys.orig_argv) if hasattr(sys, "orig_argv") else list(sys.argv)
    import psutil

    try:
        proc = psutil.Process(os.getpid())
        create_time = proc.create_time()
        cmdline = proc.cmdline()
    except (psutil.Error, OSError) as exc:
        # A sandbox can refuse even the own process: the record then has no start time, and
        # :func:`effective_state` judges the run by its process, its command line and a fresh heartbeat.
        logging.getLogger(__name__).debug("this process' start time is not readable: %s", exc)
    host, plat = _host_key()
    return {
        "pid": os.getpid(),
        "pid_create_time": create_time,
        "host": host,
        "platform": plat,
        "python": _platform.python_version(),
        "cmdline_tag": _cmdline_tag(cmdline),
    }


def threads_record(run_options: "RunOptions") -> dict[str, Any]:
    """The run's thread budget: the facts of the run header's ``Threads:`` line.

    ``budget`` / ``source`` from ``_thread_budget.run_budget``; ``polars`` / ``polars_source`` from the decision
    made at ``import flextool`` (``already_loaded``, with the pool polars has, when polars was imported earlier or
    by an earlier run in this interpreter); ``highs`` is the ``threads`` HiGHS gets (``None`` = its default).
    """
    from flextool import _thread_budget

    budget, source = _thread_budget.run_budget(run_options)
    polars, polars_source = _thread_budget.polars_pool()
    highs = _thread_budget.highs_thread_options(run_options)[0].get("threads")
    return {
        "budget": budget,
        "source": source,
        "polars": polars,
        "polars_source": polars_source,
        "highs": highs,
    }


def options_resolved_record(run_options: "RunOptions") -> dict[str, dict[str, Any]]:
    """``{key: {value, source, env}}`` of every registered run option."""
    from flextool.run_options import OPTIONS

    out: dict[str, dict[str, Any]] = {}
    for key, resolved in run_options.resolved.items():
        spec = OPTIONS.get(key)
        out[key] = {
            "value": _jsonable(resolved.value),
            "source": resolved.source,
            "env": spec.env if spec is not None else None,
        }
    return out


# A log record with this attribute set (``extra={IN_SOLVE_RECORD: True}``) is already in its solve's entry
# (``solves[].message``), so the warning handler does not add it to ``warnings`` a second time.
IN_SOLVE_RECORD = "flextool_in_solve_record"


class _WarningHandler(logging.Handler):
    """Collects WARNING and worse records into the active recorder's ``warnings`` list.

    A record marked :data:`IN_SOLVE_RECORD` is skipped: its solve's entry already holds the message.

    It takes no lock of its own (:meth:`handle` skips the handler lock) and never the recorder's: a record is
    queued under the recorder's leaf lock and merged into the status by the next write.  So a thread that logs
    while another holds the recorder lock never waits for it (no lock-order deadlock).
    """

    def __init__(self, recorder: "RunRecorder") -> None:
        super().__init__(level=logging.WARNING)
        self._recorder = recorder

    def handle(self, record: logging.LogRecord) -> logging.LogRecord | bool:
        rv = self.filter(record)
        if isinstance(rv, logging.LogRecord):
            record = rv
        if rv:
            self.emit(record)
        return rv

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, IN_SOLVE_RECORD, False):
            return
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - a malformed log call must not break the run
            message = str(record.msg)
        code = getattr(record, _CODE_ATTR, None)
        cases = getattr(record, _CASES_ATTR, None)
        self._recorder._queue_warning(record.levelname, record.name, message,
                                      code=code if isinstance(code, str) else None,
                                      cases=cases if isinstance(cases, int) else 1)


_F = TypeVar("_F", bound=Callable[..., Any])


def _flushing(method: _F) -> _F:
    """Log the messages *method* deferred, once the recorder lock is no longer held (see ``_flush_deferred``)."""

    @wraps(method)
    def wrapper(self: "RunRecorder", *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        finally:
            self._flush_deferred()

    return wrapper  # type: ignore[return-value]


class RunRecorder:
    """Writes ``_run_status.json`` of one engine run.  Create it with :meth:`start`.

    Locking: ``_lock`` (re-entrant, always taken with a plain ``with``, so a signal raised in the main thread can
    never leave it held where the same thread's ``finish`` could not take it again) guards the status.  Nothing
    logs while it is held: messages are deferred (``_defer``) and logged by ``_flush_deferred`` after the
    outermost block, from the public methods (``_flushing``) and the heartbeat loop.  Warnings arrive through
    ``_queue_warning`` under the leaf lock ``_wq_lock``, which is held for nothing else.
    """

    #: ``False`` for the no-op recorder returned by :func:`active` when no run records.
    is_recording = True

    def __init__(self) -> None:
        self.run_id: str = uuid.uuid4().hex
        self.folder: Path | None = None
        self._status: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._deferred: list[tuple[int, str, tuple[Any, ...]]] = []
        self._wq_lock = threading.Lock()
        self._wq: list[dict[str, str]] = []
        self._wq_omitted = 0
        # code -> its entry (queued or in the status) of the coded warnings (guarded by _wq_lock).
        self._wq_coded: dict[str, dict[str, Any]] = {}
        # Codes whose entry did not fit in ``warnings`` (their later lines are not counted again).
        self._wq_dropped: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._dirty = False
        self._last_write = 0.0
        self._last_heartbeat = 0.0
        self._taken_over = False
        self._disabled = False
        self._fail_count = 0
        self._retry_at = 0.0
        self._final_pending = False
        self._final_warned = False
        self._finished = False
        self._current: dict[str, Any] | None = None
        self._current_t0: float | None = None
        self._t0 = time.monotonic()
        self._handler: _WarningHandler | None = None

    # -- construction ---------------------------------------------------------------------------------------

    @classmethod
    def start(
        cls,
        *,
        parquet_dir: Path | str,
        input: Mapping[str, Any],
        output: Mapping[str, Any],
        options: Sequence[str],
        argv: Sequence[str],
        log_capture: str,
        launcher: str,
        run_options: "RunOptions",
    ) -> "RunRecorder":
        """Create the folder, carry the previous run's outputs, truncate ``_run.log`` and write ``running``.

        *input* gives ``db_url``, ``scenario`` and optionally ``source_file``; the database file, its time and the
        source file's time are filled in here.  *output* gives ``location``, ``subdir``, ``work_folder`` and
        ``write_methods``.  Raises ``OSError`` when the folder cannot be written.
        """
        rec = cls()
        folder = Path(parquet_dir)
        folder.mkdir(parents=True, exist_ok=True)
        rec.folder = folder
        old = read_status_file(folder)
        outputs = carried_outputs(folder, old)
        for stale in glob.glob(str(folder / (glob.escape(STATUS_TMP_PREFIX) + "*" + STATUS_TMP_SUFFIX))):
            try:
                os.remove(stale)
            except OSError:
                pass
        started_at = now_iso()
        write_log_header(folder / RUN_LOG_FILE, rec.run_id, started_at)

        db_url = input.get("db_url")
        from flextool.sqlite_url import sqlite_file_path

        db_path = sqlite_file_path(db_url)
        source_file = input.get("source_file")
        source_path = Path(source_file) if source_file else None
        rec._status = {
            "schema": STATUS_SCHEMA,
            "schema_version": STATUS_SCHEMA_VERSION,
            "run_id": rec.run_id,
            "state": "running",
            "verdict": None,
            "exit_code": None,
            "error": None,
            "started_at": started_at,
            "updated_at": started_at,
            "heartbeat_at": started_at,
            "finished_at": None,
            "wall_time_s": None,
            "process": _process_info(),
            "launcher": launcher,
            "log_capture": log_capture,
            "argv": list(argv),
            "versions": _versions(),
            "solver": None,
            "solver_config": None,
            "solver_wrappers": None,
            "input": {
                "db_url": db_url,
                "db_path": str(db_path.resolve()) if db_path is not None else None,
                "db_mtime": _mtime_iso(db_path),
                "db_version": input.get("db_version"),
                "scenario": input.get("scenario"),
                "alternatives": list(input.get("alternatives") or []),
                "source_file": str(source_path.resolve()) if source_path is not None else None,
                "source_file_mtime": _mtime_iso(source_path),
            },
            "output": {
                "location": output.get("location"),
                "subdir": output.get("subdir"),
                "parquet_dir": str(folder.resolve()),
                "work_folder": output.get("work_folder"),
                "write_methods": list(output.get("write_methods") or []),
            },
            "options": list(options),
            "options_resolved": options_resolved_record(run_options),
            "threads": threads_record(run_options),
            "outputs": outputs,
            "progress": None,
            "solves": [],
            "solves_omitted": 0,
            "warnings": [],
            "warnings_omitted": 0,
        }
        write_status_atomic(folder, rec._status)
        rec._last_write = rec._last_heartbeat = _monotonic()
        rec._thread = threading.Thread(target=rec._heartbeat_loop, name="flextool-run-record", daemon=True)
        rec._thread.start()
        return rec

    # -- writing --------------------------------------------------------------------------------------------

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(_TICK_SECONDS):
            with self._lock:
                if self._taken_over or self._disabled or self._finished:
                    continue
                now = _monotonic()
                if now - self._last_heartbeat >= HEARTBEAT_SECONDS:
                    self._last_heartbeat = now
                    self._status["heartbeat_at"] = now_iso()
                    self._write(force=True)
                elif self._dirty:
                    self._write()
            self._flush_deferred()

    def _defer(self, level: int, msg: str, *args: Any) -> None:
        """Log *msg* once the lock is released (caller holds the lock)."""
        self._deferred.append((level, msg, args))

    def _flush_deferred(self) -> None:
        """Log the deferred messages, unless this thread still holds the lock (an outer block flushes them)."""
        if self._lock._is_owned():
            return
        with self._lock:
            if not self._deferred:
                return
            pending, self._deferred = self._deferred, []
        for level, msg, args in pending:
            _logger.log(level, msg, *args)

    def _queue_warning(self, level: str, logger_name: str, message: str, *, code: str | None = None,
                       cases: int = 1) -> None:
        """Queue one warning for the status (the warning handler; takes only the leaf lock).

        A coded warning whose code already has an entry adds its *cases*, one line and (when new) its text to that
        entry; a code whose first line found ``warnings`` full is remembered, so its later lines are not counted
        in ``warnings_omitted`` again.
        """
        if self._finished or self._taken_over or self._disabled:
            return
        text = message[:_WARNING_MESSAGE_LIMIT]
        entry: dict[str, Any] = {"level": level, "logger": logger_name, "message": text}
        with self._wq_lock:
            if code is not None:
                if code in self._wq_dropped:
                    return
                known = self._wq_coded.get(code)
                if known is not None:
                    known["cases"] += cases
                    known["lines"] += 1
                    if text not in known["messages"]:
                        if len(known["messages"]) < MAX_CODE_MESSAGES:
                            known["messages"].append(text)
                        else:
                            known["messages_omitted"] = known.get("messages_omitted", 0) + 1
                    self._dirty = True
                    return
                entry.update(code=code, cases=cases, lines=1, messages=[text])
            if len(self._wq) + len(self._status.get("warnings") or ()) >= MAX_WARNINGS:
                self._wq_omitted += 1
                if code is not None:
                    self._wq_dropped.add(code)
            else:
                self._wq.append(entry)
                if code is not None:
                    self._wq_coded[code] = entry
        self._dirty = True

    def add_warning_cases(self, code: str, cases: int) -> None:
        """Add *cases* to the entry of coded warning *code* without a line (the names a later call of the same
        solve added: :func:`flextool.run_warnings.add_cases_listener`), so ``cases`` agrees with the tally."""
        if self._finished or self._taken_over or self._disabled or cases <= 0:
            return
        with self._wq_lock:
            known = self._wq_coded.get(code)
            if known is None:
                return
            known["cases"] += cases
        self._dirty = True

    def _drain_warnings(self) -> None:
        """Merge the queued warnings into the status (caller holds the lock)."""
        with self._wq_lock:
            queued, self._wq = self._wq, []
            omitted, self._wq_omitted = self._wq_omitted, 0
            if not queued and not omitted:
                return
            warnings = self._status.setdefault("warnings", [])
            for entry in queued:
                if len(warnings) >= MAX_WARNINGS:
                    omitted += 1
                    code = entry.get("code")
                    if code is not None:          # no stale pointer: the code's later lines are dropped too
                        self._wq_coded.pop(code, None)
                        self._wq_dropped.add(code)
                else:
                    warnings.append(entry)
        if omitted:
            self._status["warnings_omitted"] = self._status.get("warnings_omitted", 0) + omitted

    def _foreign_run_id(self) -> str | None:
        """The ``run_id`` of another run that took the folder over, else ``None`` (caller holds the lock).

        Reads the first bytes of the file (``run_id`` is near its start); only when they do not show a run id is
        the whole file read (:func:`status_run_id`).  An absent or unreadable file, or one that names no run, is
        not a takeover: this run writes it again.
        """
        assert self.folder is not None
        _exists, run_id = status_run_id(self.folder)
        if run_id is None or run_id == self.run_id:
            return None
        return str(run_id)

    def _write(self, *, force: bool = False, final: bool = False, retry_now: bool = False) -> None:
        """Write the status (caller holds the lock); throttled unless *force*.

        While earlier writes fail, a non-final write waits for its retry time unless *retry_now*; the *final*
        write always tries.
        """
        if self._taken_over or self._disabled or self.folder is None:
            return
        self._drain_warnings()
        now = _monotonic()
        if not final and not retry_now and now < self._retry_at:
            self._dirty = True
            return
        if not force and now - self._last_write < _MIN_WRITE_INTERVAL:
            self._dirty = True
            return
        other = self._foreign_run_id()
        if other is not None:
            self._taken_over = True
            self._defer(
                logging.WARNING, "Another run took over %s (run %s); this run no longer updates its run record.",
                self.folder, other,
            )
            return
        path = self.folder / RUN_STATUS_FILE
        self._status["updated_at"] = now_iso()
        try:
            write_status_atomic(self.folder, self._status, final=final)
        except (ValueError, TypeError) as exc:
            self._disabled = True
            self._defer(logging.WARNING, "Cannot write the run record %s: %s; the run continues without it.",
                        path, exc)
            return
        except OSError as exc:
            self._dirty = True
            self._fail_count += 1
            self._retry_at = now + min(2.0 ** (self._fail_count - 1), _RETRY_MAX_SECONDS)
            if final:
                self._final_pending = True
                if not self._final_warned:
                    self._final_warned = True
                    self._defer(logging.WARNING, "Cannot write the final run record %s: %s; trying once more "
                                "when the run ends.", path, exc)
                else:
                    self._defer(logging.WARNING, "Cannot write the final run record %s: %s; it keeps its last "
                                "written state.", path, exc)
            elif self._fail_count == 1:
                self._defer(logging.WARNING, "Cannot write the run record %s: %s; retrying.", path, exc)
            return
        if self._fail_count:
            self._defer(logging.INFO, "The run record %s was written again after %d failed attempts.", path,
                        self._fail_count)
            self._fail_count = 0
            self._retry_at = 0.0
        self._dirty = False
        self._final_pending = False
        self._last_write = now

    @_flushing
    def _update(self, *, force: bool = False) -> None:
        with self._lock:
            self._write(force=force)

    # -- facts ----------------------------------------------------------------------------------------------

    @_flushing
    def note_input(self, **fields: Any) -> None:
        """Add facts about the input: ``db_version``, ``alternatives`` (ranked), ..."""
        with self._lock:
            target = self._status.setdefault("input", {})
            for key, value in fields.items():
                if key == "alternatives":
                    value = [str(v) for v in value]
                target[key] = value
            self._write()

    @_flushing
    def note_solver(self, name: str | None) -> None:
        """The solver a solve was dispatched to (the last one wins)."""
        with self._lock:
            if name is not None and self._status.get("solver") != name:
                self._status["solver"] = str(name)
                self._write()

    @_flushing
    def note_solver_config(self, record: Mapping[str, Any]) -> None:
        """The solver option files the run read (``SolverOptionFiles.record()``: folder, reason, and a SHA-256
        of each file)."""
        with self._lock:
            self._status["solver_config"] = dict(record)
            self._write()

    @_flushing
    def note_solver_wrapper(self, solver: str, record: Mapping[str, Any]) -> None:
        """The solver wrapper a commercial solve started through (item 240 B2): ``solver_wrappers[solver]`` =
        ``{"argv": [...], "source": ...}``, set at the solver's first wrapped solve of the run."""
        with self._lock:
            wrappers = self._status.get("solver_wrappers")
            wrappers = dict(wrappers) if isinstance(wrappers, dict) else {}
            if solver in wrappers:
                return
            wrappers[str(solver)] = dict(record)
            self._status["solver_wrappers"] = wrappers
            self._write()

    @_flushing
    def solve_started(self, name: str, parent: str | None, index: int, log_anchor: str | None) -> None:
        """A solve of the loop starts (``name`` = the per-roll solve, ``parent`` its complete solve)."""
        with self._lock:
            entry = {
                "name": name,
                "parent": parent if parent and parent != name else None,
                "index": index,
                "kind": "lp",
                "state": "running",
                "model_status": None,
                "acceptance": None,
                "message": None,
                "objective": None,
                "started_at": now_iso(),
                "wall_s": None,
                "warm_used": None,
                "benders": None,
                "reduced": None,
                "times_solved": None,
                "times_solved_in_full": None,
                "log_anchor": log_anchor,
            }
            solves = self._status["solves"]
            solves.append(entry)
            if len(solves) > MAX_SOLVES:
                del solves[_KEEP_FIRST_SOLVES]
                self._status["solves_omitted"] += 1
            self._current = entry
            self._current_t0 = time.monotonic()
            self._status["progress"] = None
            self._write()  # throttled: the heartbeat writes it within a second

    @_flushing
    def solve_reduced(self, unit: str, system: str, network: str, summary: str | None) -> None:
        """The running solve left out detail (``solve.reduce_unit_detail_method`` / ``reduce_system_detail_method`` /
        ``reduce_network_detail_method``): ``reduced`` = the three levels and the run-log line that says what was left
        out.  Every roll of a reduced solve carries the levels; only its first roll carries the line (``summary`` None
        on the later rolls), so a long rolling run does not repeat it."""
        with self._lock:
            entry = self._current
            if entry is None:
                return
            entry["reduced"] = {"unit": str(unit), "system": str(system), "network": str(network),
                                "summary": None if summary is None else str(summary)[:_MESSAGE_LIMIT]}
            self._write()

    @_flushing
    def solve_repeated(self, solves: int, in_full: int) -> None:
        """The running solve was solved *solves* times, each time with more N-1 rows (``solve.n_1_solve_method``): ``times_solved``,
        None of a solve that is solved once by its method.  *in_full* of them (``times_solved_in_full``) were of the problem itself: all of an LP; the others of
        a problem with integers were without these or with fixed ones, to find most of the rows."""
        with self._lock:
            if self._current is not None:
                self._current["times_solved"] = int(solves)
                self._current["times_solved_in_full"] = int(in_full)
                self._write()

    @_flushing
    def solve_classified(
        self,
        *,
        model_status: str | None,
        acceptance: str,
        message: str | None,
        objective: float | None,
        warm_used: bool | None,
    ) -> None:
        """The acceptance check's decision on the running LP solve (``optimal`` / ``near_optimal`` /
        ``rejected``)."""
        with self._lock:
            entry = self._current
            if entry is None:
                return
            entry["state"] = "rejected" if acceptance == "rejected" else "accepted"
            entry["model_status"] = model_status
            entry["acceptance"] = acceptance
            entry["message"] = (message or None) and message[:_MESSAGE_LIMIT]
            entry["objective"] = _finite(objective)
            entry["warm_used"] = None if warm_used is None else bool(warm_used)
            self._status["progress"] = None
            self._status["verdict"] = worst_verdict(self._status["solves"])
            self._write()

    @_flushing
    def solve_benders(
        self,
        *,
        converged: bool,
        has_incumbent: bool,
        objective: float | None,
        gap: float | None,
        tol: float | None,
        iterations: int | None,
    ) -> None:
        """The running solve was a Benders decomposition: ``converged``, ``not_converged`` (a feasible incumbent,
        the run goes on) or ``no_incumbent`` (the run fails)."""
        with self._lock:
            entry = self._current
            if entry is None:
                return
            entry["kind"] = "benders"
            gap_v, tol_v = _finite(gap), _finite(tol)
            if converged:
                entry["acceptance"], entry["state"] = "converged", "accepted"
                entry["message"] = None
            elif has_incumbent:
                entry["acceptance"], entry["state"] = "not_converged", "accepted"
                entry["message"] = (
                    f"decomposed solve {entry['name']!r} did not meet its convergence tolerance after "
                    f"{iterations} iterations (gap {_pct(gap_v)}, tolerance {_pct(tol_v)}); its results are "
                    "feasible but not certified optimal"
                )
            else:
                entry["acceptance"], entry["state"] = "no_incumbent", "rejected"
                entry["message"] = (
                    f"decomposed solve {entry['name']!r} found no feasible solution in {iterations} iterations"
                )
            entry["objective"] = _finite(objective)
            entry["warm_used"] = False
            entry["benders"] = {"gap": gap_v, "tol": tol_v,
                                "iterations": None if iterations is None else int(iterations)}
            self._status["progress"] = None
            self._status["verdict"] = worst_verdict(self._status["solves"])
            self._write()

    @_flushing
    def solve_benders_final(self, *, accepted: bool, model_status: str | None, objective: float | None) -> None:
        """The final solve of the running Benders solve (the whole model with the Benders investments fixed) ended.

        Written to ``benders.final_solve``; the solve's ``acceptance`` / ``state`` stay the Benders verdict
        (:meth:`solve_benders`), so a not-converged Benders solve stays ``not_converged`` and a failed final solve
        does not fail the run."""
        with self._lock:
            entry = self._current
            if entry is None:
                return
            benders = entry.get("benders")
            if not isinstance(benders, dict):
                benders = entry["benders"] = {}
            benders["final_solve"] = {"accepted": bool(accepted), "model_status": model_status,
                                      "objective": _finite(objective)}
            self._write()

    @_flushing
    def benders_progress(self, iteration: int, gap: float | None) -> None:
        """A Benders iteration finished (shown as ``progress`` until the solve ends)."""
        with self._lock:
            entry = self._current
            self._status["progress"] = {
                "solve": entry["name"] if entry is not None else None,
                "benders_iteration": int(iteration),
                "benders_gap": _finite(gap),
            }
            self._write()

    @_flushing
    def solve_finished(self, exit_status: int) -> None:
        """``solver.run`` returned *exit_status* for the running solve."""
        with self._lock:
            entry = self._current
            if entry is None:
                return
            if self._current_t0 is not None:
                entry["wall_s"] = round(time.monotonic() - self._current_t0, 3)
            if entry["state"] == "running":
                entry["state"] = "accepted" if exit_status == 0 else "error"
            self._current = None
            self._current_t0 = None
            self._status["verdict"] = worst_verdict(self._status["solves"])
            self._write()

    @_flushing
    def _set_outputs(self, **fields: Any) -> None:
        with self._lock:
            self._status["outputs"].update(fields)
            self._write()

    def outputs_cleared(self) -> None:
        """``write_outputs`` emptied the parquet folder: until :meth:`outputs_written` it holds a partial set."""
        self._set_outputs(parquet_state="partial", previous=None, reason=None)

    def outputs_written(self, by: str = "run") -> None:
        """The parquet files of this run are complete, in this FlexTool's results format."""
        self._set_outputs(parquet_state="written", written_at=now_iso(), by=by, reason=None,
                          results_format=RESULTS_FORMAT)

    @_flushing
    def outputs_skipped(self, reason: str) -> None:
        """The run wrote no outputs although it succeeded (the folder keeps what it had)."""
        with self._lock:
            outputs = self._status["outputs"]
            if outputs.get("parquet_state") != "partial":
                outputs["parquet_state"] = "skipped"
            outputs["reason"] = str(reason)
            self._write()

    @_flushing
    def outputs_not_requested(self) -> None:
        """The run's write methods have no parquet."""
        with self._lock:
            outputs = self._status["outputs"]
            if outputs.get("parquet_state") != "written":
                outputs["parquet_state"] = "not_requested"
                outputs["reason"] = None
            self._write()

    @property
    def parquet_state(self) -> str | None:
        with self._lock:
            return (self._status.get("outputs") or {}).get("parquet_state")

    def warning_handler(self) -> logging.Handler:
        """A logging handler (WARNING and worse) that adds each record to ``warnings`` (at most 50 kept)."""
        if self._handler is None:
            self._handler = _WarningHandler(self)
        return self._handler

    # -- end ------------------------------------------------------------------------------------------------

    @_flushing
    def finish(self, state: str, *, exit_code: int | None, error: Mapping[str, Any] | None) -> None:
        """Write the run's final state (idempotent: only the first call counts).

        For a ``failed`` run with a rejected solve, the error message is that solve's acceptance message (the
        exception the solve loop raises only says ``Error: 1``).  Solves still running become ``error``.
        """
        with self._lock:
            if self._finished:
                return
            status = self._status
            err = dict(error) if error else None
            if state != "succeeded":
                for entry in status["solves"]:
                    if entry.get("state") == "running":
                        entry["state"] = "error"
            if err is not None and state == "failed":
                rejected = [e for e in status["solves"] if e.get("state") == "rejected" and e.get("message")]
                if rejected:
                    err["message"] = rejected[-1]["message"]
            if err is not None:
                err["message"] = str(err.get("message") or "")[:_MESSAGE_LIMIT]
            status["state"] = state
            status["exit_code"] = exit_code
            status["error"] = err
            status["verdict"] = worst_verdict(status["solves"])
            status["progress"] = None
            status["finished_at"] = now_iso()
            status["wall_time_s"] = round(time.monotonic() - self._t0, 3)
            self._write(force=True, final=True)
            self._finished = True

    @property
    def finished(self) -> bool:
        return self._finished

    @_flushing
    def close(self) -> None:
        """Stop the heartbeat thread and write a pending change (a final write that failed is tried once more)."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        with self._lock:
            if self._final_pending:
                self._write(force=True, final=True)
            elif self._dirty and not self._finished:
                self._write(force=True, retry_now=True)

    def snapshot(self) -> dict[str, Any]:
        """A copy of the status as it would be written now (for tests and diagnostics)."""
        import copy

        with self._lock:
            self._drain_warnings()
            return copy.deepcopy(self._status)


class _NullRecorder:
    """The recorder :func:`active` returns when no run records: every call does nothing."""

    is_recording = False
    #: ``True`` for a run whose recorder stopped (taken over, or a status it cannot write): see
    #: :class:`_StoppedRecorder`.
    stopped = False
    run_id = None
    folder = None
    finished = False
    parquet_state = None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _noop

    def warning_handler(self) -> logging.Handler:
        return logging.NullHandler()


def _noop(*args: Any, **kwargs: Any) -> None:
    return None


class _StoppedRecorder(_NullRecorder):
    """What :func:`active` returns for a run whose recorder stopped: a no-op that says so.

    Code that would otherwise update ``_run_status.json`` itself without a recorder (``write_outputs``) leaves
    it alone: after a takeover the file is another run's record.
    """

    stopped = True

    def __init__(self, run_id: str, folder: Path | None) -> None:
        self.run_id = run_id  # type: ignore[assignment]
        self.folder = folder  # type: ignore[assignment]


NULL_RECORDER = _NullRecorder()
_active: RunRecorder | None = None


def active() -> "RunRecorder | _NullRecorder":
    """The recorder of the run in progress in this process, or a no-op recorder.

    A recorder that stopped (another run took the folder over, or its status cannot be serialised) gives a
    no-op whose ``stopped`` is ``True``; one whose writes fail for now stays active (they are retried).
    """
    rec = _active
    if rec is None:
        return NULL_RECORDER
    if rec._taken_over or rec._disabled:
        return _StoppedRecorder(rec.run_id, rec.folder)
    return rec


def set_active(rec: RunRecorder | None) -> None:
    """Make *rec* the process' active recorder (``None`` ends it)."""
    global _active
    _active = rec


def effective_state(status: Mapping[str, Any] | None, *, now: datetime | None = None) -> str | None:
    """The state to show for *status*: its ``state``, except that a ``running`` record is checked.

    ``running`` stays when the recording process is alive on this host (host name and platform match, which
    also tells WSL from Windows), is not a zombie, started within 5 s of the recorded start time and has the
    recorded ``cmdline_tag`` (``cmd_run_flextool`` for an engine module run) in its command line; a record without
    a start time (its writer could not read it) needs a heartbeat of the last 10 minutes instead.  Otherwise a
    record whose heartbeat is more than 10 minutes old is ``abandoned``, a newer one ``unknown`` (the process may
    be on another host, or just ended).
    """
    if status is None:
        return None
    state = status.get("state")
    if state != "running":
        return state
    process = status.get("process") or {}
    beat = parse_iso(status.get("heartbeat_at")) or parse_iso(status.get("started_at"))
    current = now or datetime.now().astimezone()
    stale = beat is None or (current - beat).total_seconds() > ABANDONED_AFTER_SECONDS
    if (process.get("host"), process.get("platform")) == _host_key() and _process_alive(process, fresh=not stale):
        return "running"
    if beat is not None and stale:
        return ABANDONED_STATE
    return UNKNOWN_STATE


def describe_unusable(status: Mapping[str, Any] | None, state: str | None = None) -> str | None:
    """:func:`~flextool.run_record._owner.unusable_reason` for display: a stale ``running`` reads as abandoned.

    *state* is :func:`effective_state` of *status* when the caller has it already.
    """
    reason = unusable_reason(status)
    if reason is None or status is None or status.get("state") != "running":
        return reason
    if state is None:
        state = effective_state(status)
    if state == "abandoned":
        return "latest run was abandoned: it stopped without finishing its record"
    if state == "unknown":
        process = status.get("process") or {}
        if (process.get("host"), process.get("platform")) == _host_key():
            # Its process is not running on this computer: it ended (a moment ago) without finishing its record.
            return "latest run ended without finishing its record"
        return "latest run did not finish its record and may still be running elsewhere"
    return reason


@dataclass(frozen=True)
class InputChange:
    """The times behind :func:`input_change`: when the run started, the input file's time as the run read it and
    the file's time now (local, aware)."""

    run_started: datetime | None
    recorded: datetime
    current: datetime

    @property
    def changed(self) -> bool:
        """Whether the file was saved after the run read it (to the second: the record keeps whole seconds)."""
        return int(self.current.timestamp()) > int(self.recorded.timestamp())


def input_change(status: Mapping[str, Any] | None, source_file: Path | None,
                 db_file: Path | None = None) -> InputChange | None:
    """The input file of the run whose record is *status*, then and now; ``None`` when that cannot be told.

    *source_file* is the input source as the project lists it (the SQLite file, or the spreadsheet); *db_file* the
    database the run read when that is another file (a spreadsheet's conversion; default *source_file*).  A run of
    a spreadsheet recorded its time (``input.source_file_mtime``), a run of a database the database's
    (``input.db_mtime``).  FlexTool cannot tell which scenarios a change of the file affects.
    """
    recorded_input = status.get("input") if isinstance(status, Mapping) else None
    if not isinstance(recorded_input, Mapping) or source_file is None:
        return None
    if recorded_input.get("source_file"):
        then, path = recorded_input.get("source_file_mtime"), source_file
    else:
        then, path = recorded_input.get("db_mtime"), db_file or source_file
    stamp = parse_iso(then)
    if stamp is None:
        return None
    try:
        now = path.stat().st_mtime
    except OSError:
        return None
    return InputChange(parse_iso(status.get("started_at")), stamp,
                       datetime.fromtimestamp(now).astimezone())


def model_warnings(status: Mapping[str, Any] | None) -> list[str]:
    """``"W-0303 <its first line>"`` for each warning of the record *status* whose code changes what the model did
    (``WarningSpec.changes_model``), in the order the run gave them; informational warnings and notes are left
    out."""
    from flextool.run_warnings.registry import WARNINGS

    found: list[str] = []
    entries = status.get("warnings") if isinstance(status, Mapping) else None
    for entry in entries if isinstance(entries, list) else ():
        code = entry.get("code") if isinstance(entry, Mapping) else None
        spec = WARNINGS.get(code) if isinstance(code, str) else None
        if spec is None or not spec.changes_model:
            continue
        text = str(entry.get("message") or spec.message)
        text = text.removeprefix("Warning: ").removesuffix(f" [{code}]")
        found.append(f"{code} {text}")
    return found

def _process_alive(process: Mapping[str, Any], *, fresh: bool = False) -> bool:
    """Whether the recording *process* runs: its pid alive (not a zombie), started at the recorded time and with
    the recorded command-line tag.  A record without a start time (the writer could not read its own, a sandbox)
    counts as running by the pid and the tag only while its heartbeat is *fresh*."""
    import psutil

    pid = process.get("pid")
    if not isinstance(pid, int):
        return False
    try:
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False
        recorded = _finite(process.get("pid_create_time"))
        if recorded is None:
            if not fresh:
                return False
        elif abs(proc.create_time() - recorded) > _CREATE_TIME_SLACK:
            return False
        tag = process.get("cmdline_tag") or CMDLINE_TAG
        return tag in " ".join(proc.cmdline())
    except (psutil.Error, OSError):
        return False


__all__ = [
    "NULL_RECORDER",
    "InputChange",
    "RunRecorder",
    "active",
    "effective_state",
    "input_change",
    "model_warnings",
    "options_resolved_record",
    "set_active",
    "threads_record",
]
