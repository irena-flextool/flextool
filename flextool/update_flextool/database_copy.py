"""Copying a database file safely.  For an input source of a project: the same bytes, with all that was saved (:func:`copy_whole`).
For the tools that repair one: a consistent private copy (:func:`snapshot`), a file name that is free (:func:`free_path`), a rename that never replaces a file (:func:`move_new`), and the refusal of a
SpineDB schema that is newer than the Spine library (:func:`check_schema`)."""
from __future__ import annotations

import contextlib
import os
import shutil
import sqlite3
import time
from functools import partial
from pathlib import Path

from flextool.source_files import copy_file, file_behind
from flextool.source_kinds import beside
from flextool.update_flextool.left_journal import begin_to_read, being_written, journal_of, may_write, open_to_read, take_back, wal_that_stays

_BUSY_TIMEOUT_S = 5.0
#: How long :func:`copy_whole` waits for a program that saves a small change; the window's thread may be the one that waits.
_COPY_WAIT_S = 1.0


class DatabaseCopyError(Exception):
    """A refusal or a failure; the message says why.  Nothing was written to the source."""


def remove_database(path: Path) -> None:
    """Delete the sqlite file *path* and its journal files."""
    for suffix in ("", "-journal", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def copy_whole(source: Path, target: Path) -> None:
    """Make *target* a byte for byte copy of the Spine database *source*, also where there is a file or a link of that name.

    SQLite first puts into the file what a program that is gone left beside it: it takes an unfinished commit back, and the
    changes in ``-wal`` in.  Where the user may not write, an unfinished commit is taken back in the copy, and the source stays as it is.
    :class:`DatabaseCopyError` (*target* stays as it was) for a database that a program is writing, and for one whose changes stay in ``-wal``."""
    file = file_behind(source)
    wal_mode = _in_wal_mode(file)       # (first: the system's own words for a file that is not there, or that the user may not read)
    if wal := wal_that_stays(file):
        raise DatabaseCopyError(_wal_text(source, wal))
    if being_written(file):
        raise DatabaseCopyError(_written_text(source))
    if wal_mode and not may_write(file):        # (a reader that may not write would leave files beside it)
        copy_file(file, target, partial(_refuse_if_changed, source, file, _states(file)))
        return
    try:
        with contextlib.closing(open_to_read(file, _COPY_WAIT_S)) as reader:
            state = begin_to_read(reader, file)
            if state == "written":
                raise DatabaseCopyError(_written_text(source))
            wal = file.with_name(f"{file.name}-wal")
            if wal.exists() and wal.stat().st_size:     # (an empty one is of this reader)
                raise DatabaseCopyError(_wal_text(source, wal))
            copy_file(file, target, partial(_take_back_in_copy, source, file, _states(file)) if state == "left" else None)
    except sqlite3.Error as exc:
        raise DatabaseCopyError(f"{source.name} could not be copied: {exc}.") from exc


def _take_back_in_copy(source: Path, file: Path, before: list[tuple[int, int] | None], copy: Path) -> None:
    """Take the unfinished commit of *file*, of which *copy* was just made, back in the copy.  Nothing kept another program from doing that in
    *file* meanwhile, and then the copies of the two files do not belong together: *before* has their states from before they were made."""
    journal = journal_of(copy)
    try:
        shutil.copyfile(journal_of(file), journal)
        _refuse_if_changed(source, file, before, copy)
        take_back(copy, 0)
    except sqlite3.Error as exc:
        raise DatabaseCopyError(f"A program began to write a change to {source.name} and did not finish it, and the change cannot be taken back in the "
                                f"copy ({exc.__cause__ or exc}).") from exc
    finally:
        journal.unlink(missing_ok=True)


def _refuse_if_changed(source: Path, file: Path, before: list[tuple[int, int] | None], _copy: Path) -> None:
    if _states(file) != before:
        raise DatabaseCopyError(_written_text(source))


def _in_wal_mode(file: Path) -> bool:
    """Whether programs save in *file* by way of ``-wal``, as its header says."""
    with open(file, "rb") as opened:
        return opened.read(20)[18:] == b"\x02\x02"


def _states(file: Path) -> list[tuple[int, int] | None]:
    """What differs when *file* or its journal was written or deleted."""
    states: list[tuple[int, int] | None] = []
    for path in (file, journal_of(file)):
        try:
            stat = path.stat()
            states.append((stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError:
            states.append(None)
    return states


def _written_text(source: Path) -> str:
    return f"{source.name} is being written by another program. Close it there."


def _wal_text(source: Path, wal: Path) -> str:
    alone = "" if may_write(file_behind(source)) else (" If none has, copy both files into a folder of your own and take that copy, as FlexTool may not put the "
                                 "changes into a file in this folder.")
    return (f"{source.name} is not complete: {wal.name}, {beside(source)}, can have changes that are not in the file itself yet. Close "
            f"{source.name} in the program that has it open.{alone}")


def snapshot(source: str | Path, directory: str | Path, name: str | None = None) -> Path:
    """Copy *source* to ``<directory>/<name or source name>.partial-<pid>`` with the ``sqlite3`` backup API (a
    consistent copy even while Spine Toolbox has the file open) and return the copy's path."""
    from flextool.update_flextool.frozen import _connect_ro

    source = Path(source)
    if not source.is_file():
        raise DatabaseCopyError(f"{source} does not exist.")
    target = Path(directory) / f"{name or source.name}.partial-{os.getpid()}"
    if target.exists():
        raise DatabaseCopyError(f"{target} exists already; remove it and try again.")
    try:
        with contextlib.closing(_connect_ro(source, _BUSY_TIMEOUT_S)) as src, \
                contextlib.closing(sqlite3.connect(target)) as dst:
            # Hold a read lock for the whole copy: the busy timeout applies here, while the backup itself would
            # retry a locked source forever.
            src.execute("BEGIN")
            src.execute("SELECT count(*) FROM sqlite_master").fetchone()
            src.backup(dst)
            src.execute("ROLLBACK")
            dst.execute("PRAGMA journal_mode=DELETE")
    except sqlite3.Error as exc:
        remove_database(target)
        if "locked" in str(exc).lower() or "busy" in str(exc).lower():
            raise DatabaseCopyError(f"{source.name} is in use: close Spine Toolbox / the FlexTool GUI and try again.") \
                from exc
        raise DatabaseCopyError(f"{source} could not be copied: {exc}") from exc
    except BaseException:
        remove_database(target)
        raise
    return target


def free_path(path: str | Path) -> Path:
    """*path*, or the first of ``<stem>-1<suffix>``, ``-2``, … that does not exist (never overwrite)."""
    path = Path(path)
    n = 0
    while (p := path if n == 0 else path.with_name(f"{path.stem}-{n}{path.suffix}")).exists():
        n += 1
    return p


def move_new(src: Path, dst: Path) -> None:
    """Rename *src* to *dst*, never replacing a file at *dst*."""
    appeared = DatabaseCopyError(f"{dst} appeared while the copy was being made; it was not overwritten.")
    if os.name != "nt":
        try:
            os.link(src, dst)
        except FileExistsError:
            raise appeared from None
        except OSError:  # a file system without hard links
            if dst.exists():
                raise appeared from None
            os.replace(src, dst)
            return
        try:
            os.unlink(src)
        except BaseException:
            dst.unlink(missing_ok=True)
            raise
        return
    for attempt in range(20):
        try:
            os.rename(src, dst)
            return
        except FileExistsError:
            raise appeared from None
        except PermissionError:  # a virus scanner or the indexer still holds the file
            if attempt == 19:
                raise
            time.sleep(0.25)


def check_schema(path: str | Path) -> None:
    """Refuse a SpineDB schema revision this spinedb_api does not know (written by a newer Spine Toolbox)."""
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    from flextool.update_flextool.frozen import read_schema_revision_ro

    revision = read_schema_revision_ro(path)
    if revision is None:
        return
    config = Config()
    config.set_main_option("script_location", "spinedb_api:alembic")
    try:
        known = ScriptDirectory.from_config(config).get_revision(revision) is not None
    except Exception:
        known = False
    if not known:
        raise DatabaseCopyError(f"The SpineDB schema of the database (revision {revision}) is newer than this "
                                "FlexTool's Spine library: update FlexTool.")
