"""Whether another program saves in a database while FlexTool upgrades it: the copy from before the upgrade does not have those changes,
so it must not simply take the place of the file.

The sign is SQLite's ``PRAGMA data_version``: for one connection the number changes when *another* connection has saved, and not when it
has saved itself.  So each connection of the upgrade is compared with itself, from its start to its end.  One more connection, which
only watches, is open from before the copy until the restore and covers the time between the others.  The connections of Spine's library
are found by SQLAlchemy's events, in the thread of the upgrade; code that connects by ``sqlite3`` to write uses :func:`own_connection`.

There is no sure sign after a commit of the upgrade that could be neither finished nor taken back (a full disk): the next connection
that reads the file takes it back, which looks like a change.  :attr:`OtherPrograms.unsure` is set then, and the message says it."""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Literal

from sqlalchemy import event
from sqlalchemy.pool import Pool

from flextool.update_flextool.left_journal import is_busy, journal_of

logger = logging.getLogger(__name__)

#: For how many seconds another program that is using the database is waited for, before the copy and before the restore.
SHORT_WAIT_S = 5.0
#: Where the header of a SQLite file counts the commits (big-endian; not of those that are in ``-wal`` only).
_CHANGE_COUNTER = slice(24, 28)

_upgrade = threading.local()


class OtherPrograms:
    """A watch over the database file *path* for the time of one upgrade, in one thread."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.saved = False
        self.unsure = False
        self._watching: sqlite3.Connection | None = None
        self._seen = 0
        self._own: dict[int, tuple[sqlite3.Connection, int]] = {}
        self._counter: bytes | None = None

    def __enter__(self) -> OtherPrograms:
        self._outer = getattr(_upgrade, "watch", None)
        _upgrade.watch = self
        return self

    def __exit__(self, *_exc) -> None:
        _upgrade.watch = self._outer
        self._end_own()
        self.release()

    @contextmanager
    def locked_out(self) -> Iterator[None]:
        """Begin to watch, and let nobody change the file while the body copies it.  ``sqlite3.OperationalError`` when another program
        is saving for longer than :data:`SHORT_WAIT_S`.  A file that is no database is not watched."""
        self._connect()
        try:
            # (A reader's lock: on Windows nobody could read a large file past that of a writer, not even the body.)
            self._watching.execute("BEGIN")
            self._seen = _data_version(self._watching)
        except sqlite3.Error as exc:
            self.release()
            if is_busy(exc):
                raise
            logger.debug("%s cannot be watched: %s", self.path, exc)
        try:
            yield
        finally:
            if self._watching is not None:
                self._watching.execute("ROLLBACK")

    def lock_out(self, *, readers: bool) -> Literal["", "saved", "using"]:
        """Let nobody save (with *readers*: nor read) in the file until :meth:`release`; if that cannot be, why: another program has
        ``saved`` since the copy was made, or is ``using`` the file now.  Empty too for a file that SQLite cannot read."""
        self._end_own()
        begin = "BEGIN EXCLUSIVE" if readers else "BEGIN IMMEDIATE"
        try:
            if self._counter is not None:       # (after :meth:`step_aside`)
                self._connect()
                self._watching.execute(begin)
                self.saved = self.saved or _change_counter(self.path) != self._counter
            elif self._watching is not None:
                left = journal_of(self.path).exists()
                self._watching.execute(begin)
                if _data_version(self._watching) != self._seen:
                    self._note_change(left)
                if not self.saved and _journal_mode(self._watching) == "wal":
                    # Only who has the file alone can end this mode, and nobody notices there that a file was replaced.
                    self._watching.execute("ROLLBACK")
                    self._watching.execute("PRAGMA journal_mode=DELETE").fetchall()
                    self._watching.execute(begin)
        except sqlite3.Error as exc:
            self.release()
            if is_busy(exc):
                return "using"
            logger.debug("%s cannot be locked: %s", self.path, exc)
        if self.saved:
            self.release()
            return "saved"
        return ""

    def step_aside(self) -> None:
        """Close the watching connection, as Windows replaces no file that is open; the next :meth:`lock_out` still tells whether
        somebody saved meanwhile."""
        if self._watching is not None:
            self._counter = _change_counter(self.path)
            self.release()

    def release(self) -> None:
        if self._watching is not None:
            self._watching.close()
            self._watching = None

    def _connect(self) -> None:
        self._watching = sqlite3.connect(self.path, timeout=SHORT_WAIT_S, isolation_level=None)

    def _note_change(self, left_journal: bool) -> None:
        if left_journal:
            self.unsure = True
        else:
            self.saved = True

    def begin_own(self, connection: sqlite3.Connection) -> None:
        """A *connection* of the upgrade begins.  What was saved before it, the watching one tells; from now on it tells itself."""
        if self._watching is None or not self._is_of_the_file(connection):
            return
        try:
            left = journal_of(self.path).exists()
            start = _data_version(connection)
            if self._own:                       # (two at a time would each take the other for another program)
                self.unsure = True
            elif _data_version(self._watching) != self._seen:
                self._note_change(left)
        except sqlite3.Error as exc:
            self._cannot_tell(exc)
            return
        self._own[id(connection)] = (connection, start)

    def end_own(self, connection: sqlite3.Connection) -> None:
        """A *connection* of the upgrade ends.  If it has seen no other save, neither before nor after the look of the watching one,
        what that one sees are the upgrade's own."""
        _connection, start = self._own.pop(id(connection), (None, 0))
        if _connection is None or self._watching is None:
            return
        try:
            connection.rollback()
            connection.execute(f"PRAGMA busy_timeout = {int(SHORT_WAIT_S * 1000)}")
            left = journal_of(self.path).exists()
            first, self._seen, last = _data_version(connection), _data_version(self._watching), _data_version(connection)
            if not first == last == start:
                self._note_change(left)
        except sqlite3.Error as exc:
            self._cannot_tell(exc)

    def _end_own(self) -> None:
        """A connection that is open still would stop the restore."""
        for connection, _start in list(self._own.values()):
            self.end_own(connection)
            with suppress(sqlite3.Error):
                connection.close()

    def _cannot_tell(self, exc: sqlite3.Error) -> None:
        logger.debug("%s: %s", self.path, exc)
        if is_busy(exc):
            self.saved = True                   # (another program was saving, for longer than the wait)
        else:
            self.unsure = True

    def _is_of_the_file(self, connection: sqlite3.Connection) -> bool:
        file = next((row[2] for row in connection.execute("PRAGMA database_list").fetchall() if row[1] == "main"), "")
        with suppress(OSError):
            return bool(file) and os.path.samefile(file, self.path)
        return False


@contextmanager
def own_connection(connection: sqlite3.Connection) -> Iterator[None]:
    """The body writes by *connection*; when it is a part of an upgrade that watches the file, that does not count as another
    program."""
    _begins(connection)
    try:
        yield
    finally:
        _ends(connection)


def _begins(connection: object, _record: object = None) -> None:
    watch = getattr(_upgrade, "watch", None)
    if watch is not None and isinstance(connection, sqlite3.Connection):
        watch.begin_own(connection)


def _ends(connection: object, _record: object = None) -> None:
    watch = getattr(_upgrade, "watch", None)
    if watch is not None and isinstance(connection, sqlite3.Connection):
        watch.end_own(connection)


# For every connection pool of the process, from the import on: they do nothing in a thread that upgrades no database.
event.listen(Pool, "connect", _begins)
event.listen(Pool, "close", _ends)


def _data_version(connection: sqlite3.Connection) -> int:
    return connection.execute("PRAGMA data_version").fetchall()[0][0]


def _journal_mode(connection: sqlite3.Connection) -> str:
    return connection.execute("PRAGMA journal_mode").fetchall()[0][0]


def _change_counter(path: Path) -> bytes:
    with open(path, "rb") as file:
        return file.read(_CHANGE_COUNTER.stop)[_CHANGE_COUNTER]
