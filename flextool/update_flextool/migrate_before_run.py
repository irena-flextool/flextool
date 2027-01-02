"""Migrate an input database before a model run, safely when several runs start on the same file.

``flextool-run --migrate`` (and ``execute_flextool_workflow.py``) call :func:`migrate_before_run` before the engine
starts.  Runs are often launched in parallel on one database, so every in-place migration of a local sqlite file
(:func:`~flextool.update_flextool.db_migration.migrate_database`, and through it ``flextool-migrate-database``, the
Toolbox **Migrate database** tool and the FlexTool window's refresh) holds :func:`migration_lock`, an exclusive lock
on the sidecar file ``<db>.migrate.lock``, and reads the version again once it holds the lock: the first migrator
migrates, the others wait for it and then find the database current.  A pre-migration copy beside the file is
looked at only with the lock held (the migration that holds it has its copy there while it runs).  A database that
reads as current is never opened for writing and never waits for the lock; one that cannot be read (another
migration is committing) is decided under the lock.

The frozen guard of :func:`~flextool.update_flextool.db_migration.migrate_database` applies: a frozen database older
than this FlexTool raises :class:`~flextool.update_flextool.frozen.FrozenDatabaseError`, and the run stops.
"""
from __future__ import annotations

import errno
import importlib.util
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from flextool._errors import InputInUseError
from flextool._file_lock import FileLockError, exclusive_file_lock
from flextool.source_kinds import is_nodal_file
from flextool.sqlite_url import sqlite_url_string

#: The exit code of a command that refused a frozen database (``flextool-migrate-database``, ``flextool-run
#: --migrate``, the workflow runner).
EXIT_FROZEN = 2

#: The suffix of the lock file next to the database.
LOCK_SUFFIX = ".migrate.lock"
#: The environment variable that sets how long (seconds) a migration waits for the lock on Windows.
TIMEOUT_ENV = "FLEXTOOL_MIGRATION_LOCK_TIMEOUT"
#: The default of :data:`TIMEOUT_ENV`.
DEFAULT_TIMEOUT_S = 600.0

_held = threading.local()
#: Whether the lock is polled (Windows, no ``fcntl``); only then is :data:`TIMEOUT_ENV` read.
_POLLED = importlib.util.find_spec("fcntl") is None


def migration_lock_path(path: Path) -> Path:
    """The sidecar lock file of the database at *path*."""
    return path.with_name(path.name + LOCK_SUFFIX)


def lock_timeout() -> float:
    """The wait for the migration lock on Windows, seconds (:data:`TIMEOUT_ENV`, default 10 minutes).

    Read only where the lock is polled (Windows): on POSIX the kernel waits and the variable is not read, so a bad
    value there does not stop a migration.
    """
    text = os.environ.get(TIMEOUT_ENV, "").strip()
    if not text:
        return DEFAULT_TIMEOUT_S
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not value > 0:
        raise FileLockError(errno.EINVAL, f"{TIMEOUT_ENV} must be a positive number of seconds, not {text!r}")
    return value


@contextmanager
def migration_lock(path: Path) -> Iterator[None]:
    """Hold the migration lock of the local sqlite database *path* (re-entrant within a thread).

    Prints one ``Waiting for another migration of <db> ...`` line when the lock is not free at once.  Raises
    :class:`~flextool._file_lock.FileLockError` when the lock cannot be taken (no file-lock support, or the Windows
    wait timed out).
    """
    key = str(path.resolve())
    held: set[str] = _held.__dict__.setdefault("paths", set())
    if key in held:
        yield
        return

    def _wait() -> None:
        print(f"  Waiting for another migration of {key} ...", flush=True)

    timeout = lock_timeout() if _POLLED else None
    with exclusive_file_lock(migration_lock_path(Path(key)), timeout=timeout, on_wait=_wait):
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)


def refuse_unwritable(path: Path) -> None:
    """Raise ``MigrationBackupError`` when this user may not write the database file *path* or its folder, where the lock and the
    copy before the migration go: nothing is made there then."""
    from flextool.update_flextool.migration_backup import MigrationBackupError

    for closed, what in ((path, "the file"), (path.parent, f"in its folder {path.parent}, where the copy from before the migration goes")):
        if not os.access(closed, os.W_OK):
            raise MigrationBackupError(
                f"{path} was not migrated: this user may not write {what}. The database is unchanged. Get the permission to write "
                "there, or make a copy of the database in a folder of your own and use that.")


def migrate_before_run(database: str) -> int | None:
    """Migrate the local sqlite database *database* (URL or path) if it is not current; return the version it had.

    A database at the current data version whose SpineDB schema is an older revision is upgraded too.  Returns
    ``None`` when nothing was migrated: the database is current (or newer, which the engine reports), another
    run migrated it while this one waited for the lock, or *database* is not a local sqlite file (the engine reports
    a missing file, another URL or a nodal-db file of another version).  Raises :class:`~flextool.update_flextool.frozen.FrozenDatabaseError` for a frozen
    database that would have to be migrated, and :class:`~flextool._file_lock.FileLockError` when the lock cannot be
    taken, and :class:`~flextool.update_flextool.migration_backup.MigrationBackupError` when a pre-migration copy of
    an earlier migration is still there or the file or its folder cannot be written.
    """
    from flextool.update_flextool.frozen import FrozenCheckError, frozen_guard, sqlite_path_from

    path = sqlite_path_from(database)
    if path is None or not path.is_file() or is_nodal_file(path):
        return None
    asked, path = path, path.resolve()
    needed, _version = _needed(path)
    if needed is None:
        return None
    if needed != "unknown":             # (a file without a version is not migrated: the engine tells what it is)
        refuse_unwritable(path)
    # Refuse a frozen database before waiting for the lock (checked again under it).  A marker that cannot be read
    # now (another migration is committing, or the file is half migrated) is checked again under the lock.
    try:
        frozen_guard(path)
    except FrozenCheckError:
        pass
    with migration_lock(path):
        return _migrate_locked(path, asked)


def migrate_or_report(database: str) -> int:
    """:func:`migrate_before_run` for a command line (``flextool-run --migrate``, the workflow runner): ``0`` when
    the database is current now; otherwise the one-line message on the standard error and the exit code,
    :data:`EXIT_FROZEN` for a frozen database, ``1`` when it was not migrated (the lock could not be taken, another
    program went on using the file, this user may not write it, or a pre-migration copy of an earlier migration is still there) or a failed migration could not be put back."""
    import sys

    from flextool.update_flextool.frozen import FrozenDatabaseError
    from flextool.update_flextool.migration_backup import MigrationBackupError, MigrationRestoreError

    try:
        migrate_before_run(database)
    except FrozenDatabaseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return EXIT_FROZEN
    except (FileLockError, InputInUseError) as exc:
        print(f"The input database was not migrated: {exc}", file=sys.stderr, flush=True)
        return 1
    except (MigrationBackupError, MigrationRestoreError) as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 1
    return 0


def _needed(path: Path) -> tuple[str | None, int | None]:
    """What *path* needs, read read-only, and its data version.

    ``"data"`` (an older data version), ``"schema"`` (a current data version with an older SpineDB schema),
    ``"unknown"`` (the version could not be read: decide under the lock) or ``None`` (current or newer: the engine
    reports a newer one).
    """
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.frozen import read_db_version_ro, schema_outdated_ro

    version = read_db_version_ro(path)
    if version is None:
        return "unknown", None
    if version > FLEXTOOL_DB_VERSION:
        return None, version
    if version < FLEXTOOL_DB_VERSION:
        return "data", version
    return ("schema" if schema_outdated_ro(path) else None), version


def _migrate_locked(path: Path, asked: Path) -> int | None:
    """The migration itself, run while holding the lock: the version is read again, as another run may have done it.  *asked* is the
    name that the run was given, which can be a link to *path*."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.db_migration import migrate_database
    from flextool.update_flextool.frozen import frozen_guard
    from flextool.update_flextool.migration_backup import refuse_kept_copy

    needed, version = _needed(path)
    if needed is None:
        if version == FLEXTOOL_DB_VERSION:
            print(f"  The input database was migrated by another run: {path}", flush=True)
        return None
    # A pre-migration copy left by an earlier migration may be the only intact original: name it before anything
    # else reads the file.  Checked only with the lock held: a migration in progress has its own copy beside it.
    refuse_kept_copy(path, asked)
    frozen_guard(path)
    if needed == "unknown":
        # Not a FlexTool database (or unreadable with the lock held): the engine reports it.
        print(f"  Could not read the FlexTool version of the input database; not migrated: {path}", flush=True)
        return None
    if needed == "schema":
        print(f"  Upgrading the SpineDB schema of the input database: {path}", flush=True)
    else:
        print(f"  Migrating the input database from version {version} to {FLEXTOOL_DB_VERSION}: {path}", flush=True)
    migrate_database(sqlite_url_string(path))
    return version
