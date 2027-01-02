"""The journal that a program leaves beside a SQLite file when it is killed in a commit, or when the disk is full.

SQLite notes in ``<file>-journal`` what the file held before a commit, and takes a commit that was not finished back from there: by
itself, but only for a connection that may write.  A read-only one gets an error, again and again.  So whoever opens a
database read-only (``db_handle.open_read_only``, ``frozen._connect_ro``) asks :func:`is_left_behind` about the error and lets
:func:`take_back` open it for writing once.  Whether a program that is still running holds the journal, SQLite's locks tell; no
journal is deleted here, as the file is damaged without it.  SQLite can finish that only where the user may write the file and its
folder (:func:`may_write`): with the file alone it writes the old contents back and then fails.  So elsewhere nothing is tried."""

from __future__ import annotations

import os
import sqlite3
import time
from contextlib import closing, suppress
from pathlib import Path
from typing import Literal

from flextool.source_files import file_behind


class JournalLeftError(sqlite3.OperationalError):
    """An unfinished commit that cannot be taken back; the message says why, without the path of the file."""


def journal_of(path: Path) -> Path:
    """SQLite's journal of the file *path*: of a symbolic link, beside the file behind it."""
    file = file_behind(path)
    return file.with_name(file.name + "-journal")


def may_write(file: Path) -> bool:
    """Whether the user may write the file *file* and its folder, so that SQLite can take back or take in what is beside it.  Windows
    says yes for every folder; SQLite's error tells it there."""
    return os.access(file, os.W_OK) and os.access(file.parent, os.W_OK)


def open_to_read(file: Path, timeout: float) -> sqlite3.Connection:
    """A connection to *file* for :func:`begin_to_read`, a read-only one where the user may not write."""
    from flextool.update_flextool.frozen import ro_uri

    if may_write(file):
        return sqlite3.connect(file, timeout=timeout, isolation_level=None)
    return sqlite3.connect(ro_uri(file), uri=True, timeout=timeout, isolation_level=None)


def begin_to_read(connection: sqlite3.Connection, file: Path) -> Literal["", "written", "left"]:
    """Begin to read *file*: what is in it stays as it is until *connection* ends the read.  Instead ``written`` when a running program
    is writing in the file (one that has begun a change but not reached the file yet does not count), and ``left`` when a program that is
    gone was, and SQLite cannot take that back in this place.  A file that is no database gives the empty answer, as a sound one."""
    try:
        connection.execute("BEGIN")
        connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlite3.Error as exc:
        if is_busy(exc):
            return "written"
        return "left" if is_left_behind(exc) or _counts(journal_of(file)) else ""
    return "written" if _counts(journal_of(file)) else ""       # (SQLite has read past it: its program is there)


def _counts(journal: Path) -> bool:
    """Whether *journal* is there and SQLite heeds it.  Its first bytes are zero until the program is about to write in the file, and
    some programs empty or overwrite it after a commit in place of deleting it."""
    try:
        with open(journal, "rb") as file:
            return file.read(1) not in (b"", b"\0")
    except FileNotFoundError:
        return False
    except OSError:     # (it is there, and what it holds is not known)
        return True


def wal_that_stays(file: Path, wait: float = 0.0) -> Path | None:
    """``<file>-wal``, in which SQLite keeps changes that are not in *file* itself, if it is still there after *wait* seconds.  SQLite
    takes that of a program that is gone in, where the user may write."""
    wal = file.with_name(file.name + "-wal")
    end = time.monotonic() + wait
    while wal.exists():
        if may_write(file):
            with suppress(sqlite3.Error), closing(sqlite3.connect(file, timeout=0)) as connection:
                connection.execute("SELECT count(*) FROM sqlite_master").fetchall()
        if not wal.exists():
            return None
        if time.monotonic() >= end:
            return wal
        time.sleep(0.1)
    return None


def is_left_behind(exc: BaseException) -> bool:
    """Whether *exc*, or an error that it came from, is SQLite's of a read-only connection to a file with an unfinished commit,
    whose program is gone."""
    seen: BaseException | None = exc
    while seen is not None:
        if getattr(seen, "sqlite_errorcode", None) == sqlite3.SQLITE_READONLY_ROLLBACK:
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def has_unfinished_commit(path: Path) -> bool:
    """Whether a program that is gone left an unfinished commit in the file *path*.  SQLite itself tells it, to a read-only connection: not
    for the journal of a program that is running, however long its commit takes, nor for one that was emptied after a commit.  Does not
    wait, and takes nothing back."""
    from flextool.update_flextool.frozen import ro_uri

    if not journal_of(path).exists():
        return False
    try:
        with closing(sqlite3.connect(ro_uri(path), uri=True, timeout=0)) as connection:
            connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlite3.Error as exc:
        return is_left_behind(exc)
    return False


def take_back(path: Path, timeout: float = 30.0) -> None:
    """Let SQLite take the unfinished commit of the file *path* back; nothing if there is none.  :class:`JournalLeftError` when it
    cannot, SQLite's own error when another program has the file locked for longer than *timeout* seconds."""
    try:
        with closing(open_to_read(file_behind(path), timeout)) as connection:
            connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlite3.Error as exc:
        if is_busy(exc) or not journal_of(path).exists():
            raise
        why, remedy = str(exc), "Open it again when that is solved"
        if "readonly" in why:
            why, remedy = "the file or its folder is read-only", "Make the file and its folder writable and open it again"
        raise JournalLeftError(
            f"a change that a program began to write to the file was not finished, and it cannot be taken back ({why}). {remedy}. "
            f"Until then keep {journal_of(path).name} beside it: the database is damaged without that file") from exc


def being_written(path: Path) -> bool:
    """Whether a running program is writing the file *path*: it has a journal, and somebody holds the write lock.  A journal that
    was left behind is taken back on the way, where the user may write.  Does not wait."""
    if not (journal_of(path).exists() and path.is_file()):
        return False
    file = file_behind(path)
    try:
        if not may_write(file):
            with closing(open_to_read(file, 0)) as connection:
                return begin_to_read(connection, file) == "written"
        with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("ROLLBACK")
    except sqlite3.Error as exc:
        return is_busy(exc)
    return False


def is_busy(exc: sqlite3.Error) -> bool:
    """Whether *exc* is that of a file that another connection has locked.  (An error of the Python module itself has no code.)"""
    return getattr(exc, "sqlite_errorcode", 0) & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
