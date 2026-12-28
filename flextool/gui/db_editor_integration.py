"""Manages Spine DB Editor instances and detects potential uncommitted changes."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PureWindowsPath

import psutil

from flextool._child_python import child_env
from flextool.gui.platform_utils import SPINE_DB_EDITOR_MODULE, spine_db_editor_argv, spine_toolbox_available
from flextool.sqlite_url import SQLITE_PREFIX

logger = logging.getLogger(__name__)


@dataclass
class EditorSession:
    """One time a database was open in the database editor.

    *process* is the editor FlexTool launched; ``None`` for a session FlexTool learnt of another way (it stays open
    until :meth:`DbEditorManager.close_session` ends it).  *found_process* is an editor that was already running
    when the project opened (:meth:`DbEditorManager.redetect`: one an earlier FlexTool or the user started); the
    session ends when that process does.  *closed_at* is when FlexTool saw it end (at or after the real end, as
    the process is polled), ``None`` while it is open.
    """

    path: Path
    opened_at: datetime
    process: subprocess.Popen | None = None
    closed_at: datetime | None = None
    found_process: psutil.Process | None = None

    @property
    def pid(self) -> int | None:
        """The editor process's id (launched or found), ``None`` without one."""
        process = self.process if self.process is not None else self.found_process
        return None if process is None else process.pid

    def editor_alive(self) -> bool:
        """Whether the session is open and has an editor process FlexTool can see running."""
        if self.closed_at is not None:
            return False
        if self.process is not None:
            return self.process.poll() is None
        if self.found_process is not None:
            return _process_alive(self.found_process)
        return False

    def open_at_or_after(self, when: datetime) -> bool:
        """Whether the session was open at any time at or after *when*: opened then or later, or not closed
        before it."""
        return self.opened_at >= when or self.closed_at is None or self.closed_at >= when


class DbEditorManager:
    """Manages communication with Spine DB Editor instances.

    Tracks launched editor processes so the GUI can:
    - Warn when a user tries to execute scenarios whose source database
      is still open in an editor.
    - Open additional databases by launching new editor instances.
    - Tell whether a database was open in an editor since a time
      (:meth:`opened_since`), so a scenario still running from before
      an edit can be restarted.

    The editor is started with the interpreter running FlexTool
    (``<sys.executable> -m spinetoolbox.spine_db_editor.main <url>...``,
    see :func:`~flextool.gui.platform_utils.spine_db_editor_argv`), never
    via a ``spine-db-editor`` looked up on PATH: a ``flextool-gui`` started
    from a venv that is not activated has no venv ``bin`` on PATH.  It
    accepts multiple database URLs and opens them as tabs.  However, there
    is no IPC mechanism to add a tab to an already-running instance, so
    each call to :meth:`open_database` launches a new process.
    """

    def __init__(self) -> None:
        # The database file (as the caller resolved it) -> its editor sessions, open and ended, of this FlexTool
        # process (a file can be opened several times).  Keyed by path: an internal and an external source, or two
        # projects' results.sqlite, may share a name.
        self._sessions: dict[Path, list[EditorSession]] = {}
        # Captured stdout/stderr per launched process, so an immediate crash
        # (e.g. an incomplete Spine Toolbox install) can be shown in the GUI
        # instead of only printing a traceback to the launching terminal.
        self._launch_logs: dict[subprocess.Popen, Path] = {}

    # ── Opening databases ─────────────────────────────────────────

    def open_database(
        self, db_url: str | Sequence[str], db_path: Path
    ) -> subprocess.Popen | None:
        """Launch the Spine DB editor for *db_url* and track the process.

        The editor's own stdout/stderr is redirected to a temporary log file
        so that, if it exits immediately, the caller can read the failure via
        :meth:`read_launch_output` and surface it to the user.

        Args:
            db_url: SQLAlchemy-style database URL (e.g. ``sqlite:///path``),
                or several URLs to open as tabs of one editor.
            db_path: The database file, which tracks the editor
                (:meth:`is_editor_running`).

        Returns:
            The :class:`subprocess.Popen` object, or ``None`` if Spine
            Toolbox is not importable by the interpreter running FlexTool
            (or the launch itself fails).
        """
        if not spine_toolbox_available():
            logger.warning(
                "Spine Toolbox (spinetoolbox) is not installed in this Python "
                "environment (%s); cannot open the Spine DB editor",
                sys.executable)
            return None
        argv = spine_db_editor_argv(db_url)

        log_path: Path | None = None
        log_handle = None
        try:
            fd, name = tempfile.mkstemp(prefix="flextool_db_editor_", suffix=".log")
            log_path = Path(name)
            log_handle = os.fdopen(fd, "wb")
        except OSError:
            logger.debug("Could not create db-editor launch log", exc_info=True)
            log_path = None

        try:
            if log_handle is not None:
                # The editor writes its launch output as UTF-8, as read_launch_output reads it (a name outside
                # the Windows code page reads the same).
                proc = subprocess.Popen(
                    argv, stdout=log_handle, stderr=subprocess.STDOUT, env=child_env(PYTHONIOENCODING="utf-8"),
                )
            else:
                proc = subprocess.Popen(argv)
        except OSError:
            logger.warning("Failed to launch the Spine DB editor", exc_info=True)
            if log_path is not None:
                try:
                    log_path.unlink(missing_ok=True)
                except OSError:
                    pass
            return None
        finally:
            # The child inherits its own dup of the fd; close the parent copy.
            if log_handle is not None:
                log_handle.close()

        if log_path is not None:
            self._launch_logs[proc] = log_path
        self.record_open(db_path, datetime.now(), proc)
        self._reap_dead(db_path)
        return proc

    def record_open(self, db_path: Path, when: datetime, process: subprocess.Popen | None = None, *,
                    found_process: psutil.Process | None = None) -> EditorSession:
        """Record that *db_path* is open in the database editor from *when* (its *process* when FlexTool launched
        it, its *found_process* when :meth:`redetect` found it running); returns the session."""
        session = EditorSession(db_path, when, process, found_process=found_process)
        self._sessions.setdefault(db_path, []).append(session)
        return session

    def close_session(self, session: EditorSession, when: datetime | None = None) -> None:
        """End an open *session* at *when* (now by default)."""
        if session.closed_at is None:
            session.closed_at = when or datetime.now()

    def read_launch_output(self, proc: subprocess.Popen) -> str:
        """Return (and consume) the captured launch output for *proc*.

        Used by the GUI when an editor process died right after launch, to
        show the user why.  The temporary log is removed once read.
        """
        log_path = self._launch_logs.pop(proc, None)
        if log_path is None:
            return ""
        text = ""
        try:
            if log_path.exists():
                text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            logger.debug("Could not read db-editor launch log", exc_info=True)
        finally:
            try:
                log_path.unlink(missing_ok=True)
            except OSError:
                pass
        return text

    # ── Status queries ────────────────────────────────────────────

    def is_editor_running(self, db_path: Path) -> bool:
        """Return ``True`` if at least one editor process (launched or found by :meth:`redetect`) is alive for the
        database *db_path*."""
        self._reap_dead(db_path)
        return any(s.editor_alive() for s in self._sessions.get(db_path, []))

    def running_under(self, folder: Path) -> list[Path]:
        """The tracked databases in *folder* (at any depth) that a database editor has open now: those a rename or
        move of *folder* would leave the editor writing to a path that is gone."""
        try:
            root = Path(folder).resolve()
        except OSError:
            return []
        found = []
        for path in list(self._sessions):
            try:
                inside = Path(path).resolve().is_relative_to(root)
            except OSError:
                continue
            if inside and self.is_editor_running(path):
                found.append(path)
        return found

    def redetect(self, db_paths: Iterable[Path]) -> list[Path]:
        """Record a session for each of *db_paths* that a running database editor has open and FlexTool does not
        track yet (an editor left open over a FlexTool restart, or one the user started); returns those paths.

        The editors are found by their command line (:func:`running_editor_databases`); a path is matched to
        *db_paths* as a resolved path and recorded under the caller's spelling.
        """
        wanted: dict[Path, Path] = {}
        for path in db_paths:
            try:
                wanted.setdefault(Path(path).resolve(), Path(path))
            except OSError:
                continue
        if not wanted:
            return []
        found: list[Path] = []
        now = datetime.now()
        for process, path in running_editor_databases():
            key = wanted.get(path)
            if key is None:
                continue
            self._reap_dead(key)
            if any(s.closed_at is None and s.pid == process.pid for s in self._sessions.get(key, [])):
                continue
            self.record_open(key, now, found_process=process)
            found.append(key)
        return found

    def opened_since(self, when: datetime, db_paths: Iterable[Path]) -> list[Path]:
        """The databases of *db_paths* that were open in the database editor at any time at or after *when*
        (opened then or later, or still open then), as far as FlexTool knows: an edit made with another program
        or a script is not seen."""
        found: list[Path] = []
        for path in dict.fromkeys(db_paths):
            self._reap_dead(path)
            if any(s.open_at_or_after(when) for s in self._sessions.get(path, [])):
                found.append(path)
        return found

    def has_uncommitted_changes(self, db_path: Path) -> bool:
        """Heuristic check for potential uncommitted changes.

        The Spine DB Editor keeps uncommitted edits in an in-memory
        SQLAlchemy session, so there is **no reliable** way to detect
        them from outside the process.  This method uses two heuristics:

        1. **Process tracking** -- if we launched an editor for the
           database and it is still running, we conservatively assume
           there *may* be uncommitted changes.
        2. **SQLite artefact files** -- the presence of a non-empty
           ``-journal`` or ``-wal`` file alongside the database can
           indicate an open write transaction (though these can also
           linger after a crash).

        Both checks are combined: if either signals a potential issue,
        ``True`` is returned.
        """
        # Check 1: Is an editor process we launched still running?
        if self.is_editor_running(db_path):
            return True

        # Check 2: SQLite journal / WAL artefacts
        journal = db_path.parent / (db_path.name + "-journal")
        wal = db_path.parent / (db_path.name + "-wal")
        for artefact in (journal, wal):
            try:
                if artefact.exists() and artefact.stat().st_size > 0:
                    return True
            except OSError:
                pass

        return False

    # ── Internals ─────────────────────────────────────────────────

    def _reap_dead(self, db_path: Path) -> None:
        """Close the sessions of *db_path* whose editor process has ended.

        A process that exited cleanly has its launch log discarded here; a
        non-zero exit keeps its log so :meth:`read_launch_output` can still
        surface the failure to the user.
        """
        for session in self._sessions.get(db_path, []):
            if session.closed_at is not None or (session.process is None and session.found_process is None):
                continue
            if session.editor_alive():
                continue
            self.close_session(session)
            proc = session.process
            if proc is not None and proc.returncode == 0:
                self._drop_log(proc)

    def _drop_log(self, proc: subprocess.Popen) -> None:
        """Discard the captured launch log for *proc*, if any."""
        log_path = self._launch_logs.pop(proc, None)
        if log_path is not None:
            try:
                log_path.unlink(missing_ok=True)
            except OSError:
                pass


def _process_alive(process: psutil.Process) -> bool:
    """Whether *process* still runs (a zombie, ended but not yet reaped, does not)."""
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def _is_editor_command(cmdline: Sequence[str]) -> bool:
    """Whether *cmdline* runs the Spine DB editor: ``python -m spinetoolbox.spine_db_editor.main`` (how FlexTool
    starts it) or the ``spine-db-editor`` script (how a user may)."""
    for arg in cmdline:
        if arg == SPINE_DB_EDITOR_MODULE:
            return True
        stem = PureWindowsPath(arg).name.lower()  # either separator, so a Windows path reads the same anywhere
        for suffix in (".exe", "-script.py", ".py"):
            stem = stem.removesuffix(suffix)
        if stem == "spine-db-editor":
            return True
    return False


def _editor_process_name(name: str | None) -> bool:
    """Whether a process called *name* may be an editor (an interpreter or the editor script), so only those
    processes have their command line read."""
    lowered = (name or "").lower()
    return "python" in lowered or "spine" in lowered


def running_editor_databases() -> list[tuple[psutil.Process, Path]]:
    """``(process, database file)`` of each SQLite database a running Spine DB editor was started with (its
    ``sqlite:///`` arguments, resolved); processes FlexTool may not read are skipped."""
    found: list[tuple[psutil.Process, Path]] = []
    for process in psutil.process_iter(["name"]):
        if not _editor_process_name(process.info.get("name")):
            continue
        try:
            cmdline = process.cmdline()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
            continue
        if not _is_editor_command(cmdline):
            continue
        for arg in cmdline:
            if not arg.startswith(SQLITE_PREFIX):
                continue
            location = arg[len(SQLITE_PREFIX):].split("?", 1)[0].removeprefix("file:")
            if not location:
                continue
            try:
                found.append((process, Path(location).resolve()))
            except OSError:
                continue
    return found
