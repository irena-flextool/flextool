"""The journal that a program leaves beside a SQLite file when it is killed in a commit, or when the disk is full.

SQLite notes in ``<file>-journal`` what the file held before a commit, and takes a commit that was not finished back from there: by
itself, but only for a connection that may write.  A read-only one gets an error, again and again.  So whoever opens a
database read-only (``db_handle.open_read_only``, ``frozen._connect_ro``) asks :func:`is_left_behind` about the error and lets
:func:`take_back` open it for writing once.  Whether a program that is still running holds the journal, SQLite's locks tell; no
journal is deleted here, as the file is damaged without it."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from flextool.source_files import file_behind


class JournalLeftError(sqlite3.OperationalError):
    """An unfinished commit that cannot be taken back; the message says why, without the path of the file."""


def journal_of(path: Path) -> Path:
    """SQLite's journal of the file *path*: of a symbolic link, beside the file behind it."""
    file = file_behind(path)
    return file.with_name(file.name + "-journal")


def is_left_behind(exc: BaseException) -> bool:
    """Whether *exc*, or an error that it came from, is SQLite's of a read-only connection to a file with an unfinished commit,
    whose program is gone."""
    seen: BaseException | None = exc
    while seen is not None:
        if getattr(seen, "sqlite_errorcode", None) == sqlite3.SQLITE_READONLY_ROLLBACK:
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def take_back(path: Path, timeout: float = 30.0) -> None:
    """Let SQLite take the unfinished commit of the file *path* back; nothing if there is none.  :class:`JournalLeftError` when it
    cannot, SQLite's own error when another program has the file locked for longer than *timeout* seconds."""
    try:
        with closing(sqlite3.connect(path, timeout=timeout)) as connection:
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
    was left behind is taken back on the way.  Does not wait."""
    if not (journal_of(path).exists() and path.is_file()):
        return False
    try:
        with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("ROLLBACK")
    except sqlite3.Error as exc:
        return is_busy(exc)
    return False


def is_busy(exc: sqlite3.Error) -> bool:
    """Whether *exc* is that of a file that another connection has locked."""
    return exc.sqlite_errorcode & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
