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
from pathlib import Path

from flextool._child_python import child_env
from flextool.gui.platform_utils import spine_db_editor_argv, spine_toolbox_available

logger = logging.getLogger(__name__)


@dataclass
class EditorSession:
    """One time a database was open in the database editor.

    *process* is the editor FlexTool launched; ``None`` for a session FlexTool learnt of another way (it stays open
    until :meth:`DbEditorManager.close_session` ends it).  *closed_at* is when FlexTool saw it end (at or after the
    real end, as the process is polled), ``None`` while it is open.
    """

    path: Path
    opened_at: datetime
    process: subprocess.Popen | None = None
    closed_at: datetime | None = None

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

    def record_open(self, db_path: Path, when: datetime, process: subprocess.Popen | None = None) -> EditorSession:
        """Record that *db_path* is open in the database editor from *when* (its *process*, when FlexTool has
        it); returns the session."""
        session = EditorSession(db_path, when, process)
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
        """Return ``True`` if at least one editor process is alive for the database *db_path*."""
        self._reap_dead(db_path)
        return any(s.process is not None and s.closed_at is None for s in self._sessions.get(db_path, []))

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
            proc = session.process
            if session.closed_at is not None or proc is None or proc.poll() is None:
                continue
            self.close_session(session)
            if proc.returncode == 0:
                self._drop_log(proc)

    def _drop_log(self, proc: subprocess.Popen) -> None:
        """Discard the captured launch log for *proc*, if any."""
        log_path = self._launch_logs.pop(proc, None)
        if log_path is not None:
            try:
                log_path.unlink(missing_ok=True)
            except OSError:
                pass
