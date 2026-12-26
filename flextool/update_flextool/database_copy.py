"""Copying a database file safely, for the tools that repair one: a consistent private copy (:func:`snapshot`), a file
name that is free (:func:`free_path`), a rename that never replaces a file (:func:`move_new`), and the refusal of a
SpineDB schema that is newer than the Spine library (:func:`check_schema`)."""
from __future__ import annotations

import contextlib
import os
import sqlite3
import time
from pathlib import Path

_BUSY_TIMEOUT_S = 5.0


class DatabaseCopyError(Exception):
    """A refusal or a failure; the message says why.  Nothing was written to the source."""


def remove_database(path: Path) -> None:
    """Delete the sqlite file *path* and its journal files."""
    for suffix in ("", "-journal", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def snapshot(source: str | Path, directory: str | Path, name: str | None = None) -> Path:
    """Copy *source* to ``<directory>/<name or source name>.partial-<pid>`` with the ``sqlite3`` backup API (a
    consistent copy even while Spine Toolbox has the file open) and return the copy's path."""
    from flextool.update_flextool.frozen import ro_uri

    source = Path(source)
    if not source.is_file():
        raise DatabaseCopyError(f"{source} does not exist.")
    target = Path(directory) / f"{name or source.name}.partial-{os.getpid()}"
    if target.exists():
        raise DatabaseCopyError(f"{target} exists already; remove it and try again.")
    try:
        with contextlib.closing(sqlite3.connect(ro_uri(source), uri=True, timeout=_BUSY_TIMEOUT_S)) as src, \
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
