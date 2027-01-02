"""Whether another program saves in a database while FlexTool upgrades it: the copy from before the upgrade does not have those changes,
so it must not simply take the place of the file.  :class:`State` lists what can have happened, and :attr:`OtherPrograms.state` decides.

The sign is SQLite's ``PRAGMA data_version``: for one connection the number changes when *another* connection has saved, and not when it
has saved itself.  So each connection of the upgrade is compared with itself, from its start to its end.  One more connection, which
only watches, is open from before the copy until the restore.  It covers the time between the others, and it tells whether one of them
has saved: its number has moved then, and theirs has not.  The connections of Spine's library
are found by SQLAlchemy's events, in the thread of the upgrade; code that connects by ``sqlite3`` to write uses :func:`own_connection`.

What is not known counts as saved by the upgrade: from the start of a connection until its end has been noted, the state is
:attr:`State.UNCLEAR`, so an interruption at any point leaves both files, or the next look asks the connection again.

A commit of the upgrade that could be neither finished nor taken back (a full disk) moves the number of its own connection too.  It
leaves a journal that nobody holds, which SQLite tells from that of a running program (``left_journal.has_unfinished_commit``)."""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.pool import Pool

from flextool.update_flextool.left_journal import has_unfinished_commit, is_busy, take_back

logger = logging.getLogger(__name__)

#: For how many seconds another program that is using the database is waited for, before the copy and before the restore.
SHORT_WAIT_S = 5.0
#: Where the header of a SQLite file counts the commits (big-endian; not of those that are in ``-wal`` only).
_CHANGE_COUNTER = slice(24, 28)

_upgrade = threading.local()


class State(Enum):
    """What an upgrade that did not complete finds in the database file, and what becomes of the file and of the copy from before it."""

    UNTOUCHED = "the upgrade has saved nothing: the file stays, with what others saved in it, and the copy goes"
    OURS = "only the upgrade has saved: the copy takes the place of the file"
    CUT_OFF = "as OURS, but after a commit of the upgrade that was cut off nobody can tell whether another program saved: the message says so"
    SAVED = "the upgrade and another program have saved: both files stay"
    IN_USE = "the upgrade has saved, and another program keeps the file locked: both files stay"
    REPLACED = "another file has the name of the database: both files stay"
    UNCLEAR = "nobody can tell whether the upgrade has saved, as another program locked the file, or as it was interrupted: both files stay"
    MIXED = "somebody wrote in the file while the copy was written over it: both files stay"


#: The states in which the copy may take the place of the file.
MAY_RESTORE = (State.OURS, State.CUT_OFF)


@dataclass
class _Own:
    """A connection of the upgrade, with the numbers that it saw at its start."""

    connection: sqlite3.Connection
    version: int
    schema: int
    #: How many rows it had changed at its last commit.
    rows: int = 0
    #: Whether a commit of it was cut off: its number has moved then without another program.
    cut_off: bool = False


class OtherPrograms:
    """A watch over the database file *path* for the time of one upgrade, in one thread."""

    def __init__(self, path: Path) -> None:
        self.path = path
        #: Whether another program has saved in the file since the copy.
        self.saved = False
        #: The state in which the restore found the file (it is another file afterwards).
        self.found: State | None = None
        self._ours = False
        #: Whether a connection of the upgrade could not be asked at its start or its end: if anybody has saved since the last look, nobody
        #: knows who.
        self._unclear = False
        self._cut_off = False
        self._in_use = False
        self._file: tuple[int, int] | None = None
        self._watching: sqlite3.Connection | None = None
        self._seen = 0
        self._own: dict[int, _Own] = {}
        self._counter: bytes | None = None

    @property
    def state(self) -> State:
        there = _identity(self.path)
        if there is not None:
            if there != self._file:
                return State.REPLACED
            if self._own or self._unclear:
                return State.UNCLEAR
            if not self._ours:
                return State.UNTOUCHED
        if self.saved:
            return State.SAVED
        if self._in_use:
            return State.IN_USE
        return State.CUT_OFF if self._cut_off else State.OURS

    def __enter__(self) -> OtherPrograms:
        self._outer = getattr(_upgrade, "watch", None)
        _upgrade.watch = self
        return self

    def __exit__(self, *_exc) -> None:
        _upgrade.watch = self._outer
        self._close_own()
        self.release()

    @contextmanager
    def locked_out(self) -> Iterator[None]:
        """Begin to watch, and let nobody change the file while the body copies it.  ``sqlite3.OperationalError`` when another program
        is saving for longer than :data:`SHORT_WAIT_S`.  A file that is no database is not watched."""
        self._file = _identity(self.path)
        try:
            self._connect()
            # (A reader's lock: on Windows nobody could read a large file past that of a writer, not even the body.)
            self._watching.execute("BEGIN")
            self._seen = _data_version(self._watching)
        except sqlite3.Error as exc:
            self.release()
            if is_busy(exc):
                raise
            logger.debug("%s cannot be watched: %s", self.path, exc)
            self._ours = True                   # (for all that one can tell)
        try:
            yield
        finally:
            if self._watching is not None:
                self._watching.execute("ROLLBACK")

    def finish(self) -> None:
        """The upgrade saves nothing more."""
        self._close_own()
        self._look()

    def _close_own(self) -> None:
        """A connection that is open still would stop the restore."""
        for own in list(self._own.values()):
            self.end_own(own.connection)
            with suppress(sqlite3.Error):
                own.connection.close()

    def lock_out(self, *, readers: bool) -> None:
        """Let nobody save (with *readers*: nor read) in the file until :meth:`release`, if :attr:`state` still allows the restore
        then.  Nothing for a file that SQLite cannot read."""
        if self.state not in MAY_RESTORE:
            self.release()
            return
        begin = "BEGIN EXCLUSIVE" if readers else "BEGIN IMMEDIATE"
        try:
            if self._counter is not None:       # (after :meth:`step_aside`)
                self._connect()
                self._watching.execute(begin)
                self.look_again()
            elif self._watching is not None:
                self._take_back_left()
                self._watching.execute(begin)
                self._compare()
                if not self.saved and _journal_mode(self._watching) == "wal":
                    # Only who has the file alone can end this mode, and nobody notices there that a file was replaced.
                    self._watching.execute("ROLLBACK")
                    self._watching.execute("PRAGMA journal_mode=DELETE").fetchall()
                    self._watching.execute(begin)
                    self._compare()
        except sqlite3.Error as exc:
            self.release()
            self._in_use = is_busy(exc)
            logger.debug("%s cannot be locked: %s", self.path, exc)
        if self.state not in MAY_RESTORE:
            self.release()

    def step_aside(self) -> None:
        """Close the watching connection, as Windows replaces no file that is open; :meth:`look_again` and the next :meth:`lock_out`
        still tell whether somebody saved meanwhile."""
        if self._watching is not None:
            self._counter = _change_counter(self.path)
            self.release()

    def look_again(self) -> None:
        """After :meth:`step_aside`, without a lock: has somebody saved since?  (Another file of that name, :attr:`state` sees itself.)"""
        with suppress(FileNotFoundError):
            if self._counter is not None and _change_counter(self.path) != self._counter:
                self.saved = True

    def release(self) -> None:
        if self._watching is not None:
            self._watching.close()
            self._watching = None

    def _connect(self) -> None:
        self._watching = sqlite3.connect(self.path, timeout=SHORT_WAIT_S, isolation_level=None)

    def _look(self) -> None:
        """No connection of the upgrade is open: what has changed since the last look, another program saved."""
        if self._watching is None:
            return
        try:
            self._take_back_left()
            self._compare()
        except sqlite3.Error as exc:            # (busy: another program is saving at this moment, and the next look sees it)
            if not is_busy(exc):
                logger.debug("%s cannot be read: %s", self.path, exc)
                self._ours = True

    def _compare(self) -> None:
        now = _data_version(self._watching)
        if now == self._seen:
            self._unclear = False               # (nobody has saved, so the upgrade has not either)
        elif not self._unclear:
            self.saved = True
            self._seen = now

    def _take_back_left(self) -> None:
        """Let SQLite take back a commit that was cut off, by a connection of its own: for the others the file is then as it was before
        that commit, and their numbers do not move."""
        if has_unfinished_commit(self.path):
            take_back(self.path, 0)

    def begin_own(self, connection: sqlite3.Connection) -> None:
        """A *connection* of the upgrade begins.  What was saved before it, the watching one tells; from now on it tells itself."""
        if self._watching is None or not self._is_of_the_file(connection):
            return
        try:
            own = _Own(connection, _data_version(connection), _schema_version(connection))
        except sqlite3.Error as exc:
            self._cannot_tell(exc)
            if not self._unclear:
                return
            own = _Own(connection, 0, 0)        # (it can still save; its numbers are not used)
        else:
            if not self._own:
                self._look()
        self._own[id(connection)] = own

    def committed(self, connection: sqlite3.Connection) -> None:
        """A *connection* of the upgrade commits."""
        if own := self._own.get(id(connection)):
            own.rows = connection.total_changes

    def end_own(self, connection: sqlite3.Connection) -> None:
        """A *connection* of the upgrade ends.  It is forgotten last: when this is interrupted, the state stays unclear, and
        :meth:`finish` asks the connection again."""
        own = self._own.get(id(connection))
        if own is None or self._watching is None:
            return
        try:
            self._note_end(own)
        except sqlite3.Error as exc:
            self._cannot_tell(exc)
        del self._own[id(connection)]

    def _note_end(self, own: _Own) -> None:
        """If *own* has seen no other save, neither before nor after the look of the watching one, what that one sees are the upgrade's
        own.  If it has, the upgrade has saved too when the connection has committed changed rows or when the tables are others.  A second
        call, after an interruption, notes the same."""
        connection = own.connection
        connection.rollback()
        if self._unclear:
            return
        connection.execute(f"PRAGMA busy_timeout = {int(SHORT_WAIT_S * 1000)}")
        if has_unfinished_commit(self.path):
            self._ours = self._cut_off = own.cut_off = True
            take_back(self.path, 0)
        first, seen, schema, last = (_data_version(connection), _data_version(self._watching), _schema_version(connection),
                                     _data_version(connection))
        others = not own.cut_off and not first == last == own.version
        if seen != self._seen and (not others or own.rows or schema != own.schema):
            self._ours = True
        if others:
            self.saved = True
        self._seen = seen

    def _cannot_tell(self, exc: sqlite3.Error) -> None:
        logger.debug("%s: %s", self.path, exc)
        if is_busy(exc) or isinstance(exc, sqlite3.ProgrammingError):
            self._unclear = True                # (another program was saving for longer than the wait, or the connection is closed already)
        else:
            self._ours = self._cut_off = True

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
        if watch := _watch_of(connection):
            watch.committed(connection)
        _ends(connection)


def _watch_of(connection: object) -> OtherPrograms | None:
    """The watch of the upgrade that runs in this thread, if *connection* can be one of a database file."""
    watch = getattr(_upgrade, "watch", None)
    return watch if watch is not None and isinstance(connection, sqlite3.Connection) else None


def _begins(connection: object, _record: object = None) -> None:
    if watch := _watch_of(connection):
        watch.begin_own(connection)


def _commits(connection: Connection) -> None:
    if getattr(_upgrade, "watch", None) is not None and (watch := _watch_of(connection.connection.driver_connection)):
        watch.committed(connection.connection.driver_connection)


def _ends(connection: object, _record: object = None) -> None:
    if watch := _watch_of(connection):
        watch.end_own(connection)


# For every connection pool and engine of the process, from the import on: they do nothing in a thread that upgrades no database.
event.listen(Pool, "connect", _begins)
event.listen(Engine, "commit", _commits)
event.listen(Pool, "close", _ends)


def _data_version(connection: sqlite3.Connection) -> int:
    return connection.execute("PRAGMA data_version").fetchall()[0][0]


def _schema_version(connection: sqlite3.Connection) -> int:
    """SQLite's number of the changes of the tables."""
    return connection.execute("PRAGMA schema_version").fetchall()[0][0]


def _journal_mode(connection: sqlite3.Connection) -> str:
    return connection.execute("PRAGMA journal_mode").fetchall()[0][0]


def _change_counter(path: Path) -> bytes:
    with open(path, "rb") as file:
        return file.read(_CHANGE_COUNTER.stop)[_CHANGE_COUNTER]


def _identity(path: Path) -> tuple[int, int] | None:
    """What tells the file *path* from another one that gets its name (a file system without such numbers gives 0); ``None`` for no file."""
    try:
        status = path.stat()
    except OSError:
        return None
    return status.st_dev, status.st_ino
