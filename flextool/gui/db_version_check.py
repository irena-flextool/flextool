"""Database version checking and upgrade utilities for FlexTool GUI.

Checks both the SpineDB API schema version and the FlexTool data version,
upgrading automatically when needed.  All errors are caught and returned
as human-readable messages so the GUI never crashes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from flextool.source_files import file_behind, missing_text
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_migration import MigrationCancelled
from flextool.sqlite_url import sqlite_url_string
from flextool.update_flextool.migration_backup import (
    MigrationBackupError,
    OtherProgramError,
    keep_or_remove_backup,
    make_backup,
    outcome_text,
    recovery_text,
    refuse_kept_copy,
    restore_from_backup,
)
from flextool.update_flextool.other_programs import OtherPrograms

logger = logging.getLogger(__name__)

ISSUE_TRACKER_URL = "https://github.com/irena-flextool/flextool/issues"


def _recovery(db_path: Path, backup: Path | None) -> str:
    """How to recover the original database, when its pre-migration copy is kept."""
    if backup is not None and backup.exists():
        return recovery_text(db_path, backup)
    return "Restore it from your own backup."


def _read_flextool_version(db_url: str) -> int | None:
    """Read the current FlexTool data version from a database.

    Reads with sqlite3 in read-only mode, so probing a file never upgrades its
    SpineDB schema or writes to it (an external or frozen source is only
    changed after the user agrees).  Returns the integer version, or ``None``
    if it cannot be determined.
    """
    from flextool.update_flextool.frozen import read_db_version_ro, sqlite_path_from

    path = sqlite_path_from(db_url)
    if path is None:
        return None
    return read_db_version_ro(path)


def get_target_flextool_version() -> int:
    """Return the FlexTool DB version this build migrates to."""
    return int(FLEXTOOL_DB_VERSION)


def needs_flextool_migration(db_path: Path) -> bool | None:
    """Return True if this file's FlexTool data version is below the target,
    or it is at the target but its SpineDB schema is an older revision.

    Both are read read-only.  Returns ``None`` if the version cannot be
    determined (file unreadable, not a FlexTool DB, etc.).
    """
    from flextool.update_flextool.frozen import schema_outdated_ro

    db_url = sqlite_url_string(db_path)
    current = _read_flextool_version(db_url)
    if current is None:
        return None
    if current < FLEXTOOL_DB_VERSION:
        return True
    return current == FLEXTOOL_DB_VERSION and schema_outdated_ro(db_path)


def check_and_upgrade_database(
    db_path: Path,
    *,
    progress_callback: Callable[[int, int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    allow_frozen: bool = False,
) -> tuple[bool, bool, list[str]]:
    """Check and upgrade a FlexTool database if needed.

    Performs two levels of upgrade:

    1. **SpineDB API schema upgrade** -- handled automatically by opening
       the database with ``DatabaseMapping(url, upgrade=True)``.
    2. **FlexTool data version upgrade** -- delegates to
       :func:`~flextool.update_flextool.db_migration.migrate_database`.

    Both steps mutate the file in place (migration commits per step, the
    version stamp lagging one step behind), so before the first
    mutating operation a byte-for-byte backup copy is taken.  On success the
    backup is deleted; if the migration is cancelled or fails, the backup is
    restored so the database is always left either fully upgraded or exactly
    as it was found.  When another program has saved in it meanwhile, that stays (``other_programs.State``), and the message says what each
    file holds.  The backup is taken lazily — a database that needs no
    upgrade is never copied.  Of a symbolic link, the file behind it is upgraded and its backup
    stands beside that file; the messages name both.

    Args:
        db_path: Path to the ``.sqlite`` file.
        progress_callback: Optional callable forwarded to
            :func:`migrate_database`.  Invoked before each migration
            step with ``(current_version, target_version, next_version)``.
        cancel_check: Optional callable forwarded to
            :func:`migrate_database`.  When it returns ``True``, the
            migration stops cleanly between steps, the database is restored
            to its original state, and this function returns instead of
            raising.
        allow_frozen: Migrate a frozen database in place (the user agreed);
            its marker is kept with the new version.  Without it, a frozen
            database is never opened for writing: one that needs an upgrade
            is reported as failed, one that is current is left as it is.

    Returns:
        A ``(was_upgraded, failed, messages)`` tuple where *was_upgraded* is
        ``True`` if any upgrade was performed and persisted, *failed* is
        ``True`` only if a migration error left work that had to be rolled
        back (the caller should not proceed to use the database), and
        *messages* is a list of human-readable descriptions of what happened.

    This function never raises -- all exceptions are caught and reported
    as messages.
    """
    messages: list[str] = []
    was_upgraded = False
    failed = False

    try:
        from flextool.update_flextool.db_handle import open_database_mapping  # noqa: F401  (availability check)
    except ImportError as exc:
        messages.append(f"Cannot check database version (spinedb_api not available): {exc}")
        return was_upgraded, failed, messages

    # The frozen check reads the file read-only, before anything below can
    # open it with ``upgrade=True``.  A marker that cannot be read now (another
    # migration is committing) is checked again under the migration lock.
    from flextool._file_lock import FileLockError
    from flextool.update_flextool.frozen import FrozenCheckError, FrozenDatabaseError, frozen_guard, is_current_ro
    from flextool.update_flextool.migrate_before_run import migration_lock, refuse_unwritable

    source, db_path = db_path, file_behind(db_path)
    name = f"{source.name} (a link to {db_path})" if source.is_symlink() else source.name
    if not db_path.is_file():
        messages.append(f"{source.name}: not upgraded: {missing_text(source)}")
        return was_upgraded, True, messages

    def _guard() -> bool:
        """Whether the migration may go on; adds the frozen refusal to *messages*."""
        nonlocal failed
        try:
            frozen_guard(db_path, allow_frozen=allow_frozen)
        except FrozenDatabaseError as exc:
            if not exc.up_to_date:
                messages.append(str(exc))
                failed = True
            return False
        return True

    # A current database is never opened for writing and never waits for the lock.
    if is_current_ro(db_path):
        return was_upgraded, failed, messages
    try:
        frozen_guard(db_path, allow_frozen=allow_frozen)
    except FrozenCheckError:
        pass        # unreadable now (another migration is committing, or the file is half migrated): under the lock
    except FrozenDatabaseError:
        _guard()
        return was_upgraded, failed, messages

    # Every in-place migration of the file holds ``<db>.migrate.lock``
    # (shared with flextool-run --migrate and flextool-migrate-database); the
    # state is read again under it, as another process may have migrated it.
    try:
        refuse_unwritable(db_path)
        with migration_lock(db_path):
            if is_current_ro(db_path):
                return was_upgraded, failed, messages
            # A pre-migration copy left by an earlier migration may be the only intact original; the file itself may
            # be half migrated or truncated (then even the frozen check cannot read it).  Name the copy first.  Only
            # with the lock held: a migration in progress has its own copy beside the file.
            refuse_kept_copy(db_path, source)
            if not _guard():
                return was_upgraded, failed, messages
            with OtherPrograms(db_path) as others:
                return _upgrade_locked(db_path, name, messages, progress_callback, cancel_check, allow_frozen, others)
    except MigrationBackupError as exc:
        messages.append(str(exc))
        return was_upgraded, True, messages
    except FileLockError as exc:
        messages.append(f"{name}: not migrated: {exc}")
        return was_upgraded, True, messages


def _upgrade_locked(
    db_path: Path,
    name: str,
    messages: list[str],
    progress_callback: Callable[[int, int, int], None] | None,
    cancel_check: Callable[[], bool] | None,
    allow_frozen: bool,
    others: OtherPrograms,
) -> tuple[bool, bool, list[str]]:
    """The upgrade of :func:`check_and_upgrade_database`, run while holding the migration lock; the messages call the file
    *name*, and *others* watches it."""
    from flextool.update_flextool.db_handle import open_database_mapping

    from flextool.gui.input_facts import PROBE_WAIT_S, DatabaseBusy
    from flextool.update_flextool.frozen import is_locked

    was_upgraded = False
    failed = False
    db_url = sqlite_url_string(db_path)

    # Probe the schema read-only first so a database that is already current
    # is never copied.  An out-of-date schema makes this raise; so does another program that has the file locked, which
    # is left as it is.
    try:
        with open_database_mapping(db_url, create=False, upgrade=False, sqlite_timeout=PROBE_WAIT_S):
            pass
        schema_current = True
    except Exception as exc:
        if is_locked(exc):
            messages.append(f"{name}: not upgraded: {DatabaseBusy(db_path)}")
            return was_upgraded, True, messages
        schema_current = False

    backup: Path | None = None
    backup_error = ""
    both_kept = ""          # what the two files are, when another program saved in the database meanwhile
    completed = False
    version_before: int | None = None
    version_after: int | None = None

    def _ensure_backup() -> bool:
        """Take the pre-migration backup once; return ``True`` if available."""
        nonlocal backup, backup_error
        if backup is not None:
            return True
        try:
            backup = make_backup(db_path, others)
            return True
        except Exception as exc:
            backup_error = (str(exc) if isinstance(exc, MigrationBackupError) else
                            f"{name} was not migrated: its pre-migration copy could not be made ({exc}). "
                            "The database is unchanged.")
            logger.error("Could not create migration backup for %s", db_path, exc_info=True)
            return False

    def _put_back() -> bool:
        """Put the original back; ``False`` when that is not possible."""
        nonlocal both_kept
        try:
            return backup is not None and restore_from_backup(db_path, backup, others)
        except OtherProgramError as exc:
            both_kept = str(exc)
            return False

    try:
        # ── Step 1: SpineDB API schema upgrade ─────────────────────
        if not schema_current:
            if not _ensure_backup():
                messages.append(backup_error)
                return was_upgraded, True, messages
            with open_database_mapping(db_url, create=False, upgrade=True):
                pass
            messages.append(f"{name}: SpineDB schema upgraded to latest version.")
            was_upgraded = True
            logger.info("SpineDB schema upgraded for %s", db_path)

        # ── Step 2: FlexTool data version upgrade ──────────────────
        version_before = _read_flextool_version(db_url)
        if version_before is None:
            from flextool.update_flextool.data_version import DataVersionError, read_data_version_ro

            try:
                read_data_version_ro(db_path)
            except DataVersionError as exc:
                messages.append(f"{name}: not migrated: {exc}")
        elif version_before < FLEXTOOL_DB_VERSION:
            if not _ensure_backup():
                messages.append(backup_error)
                return was_upgraded, True, messages

            from flextool.update_flextool.db_migration import migrate_database

            # The backup above covers the whole upgrade (and its messages); no second copy.  (By its URL: a file behind a link can
            # have any name.)
            migrate_database(
                db_url,
                backup=False,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
                allow_frozen=allow_frozen,
            )

            version_after = _read_flextool_version(db_url)
            if version_after is not None and version_after > version_before:
                messages.append(
                    f"{name}: FlexTool data upgraded from version "
                    f"{version_before} to {version_after}."
                )
                was_upgraded = True
                logger.info(
                    "FlexTool data upgraded %s: v%s -> v%s",
                    db_path,
                    version_before,
                    version_after,
                )
        completed = True

    except MigrationCancelled:
        was_upgraded = False
        if _put_back():
            messages.append(
                f"{name}: migration cancelled — {outcome_text(others, 'the database was restored to its original state')}. "
                "Re-run to migrate it."
            )
        elif both_kept:
            failed = True
            messages.append(f"{name}: migration cancelled. {both_kept}")
        else:
            failed = True
            messages.append(
                f"{name}: migration cancelled, but the database could "
                f"NOT be restored automatically. Do not use it. "
                f"{_recovery(db_path, backup)} Please report this at {ISSUE_TRACKER_URL}."
            )
        logger.info("FlexTool migration cancelled for %s", db_path)

    except BaseException as exc:
        if not isinstance(exc, Exception):
            # An interruption (Ctrl+C, SystemExit): put the original back, then let it go on.
            if _put_back():
                backup = None
            raise
        import traceback as _tb
        tb_text = _tb.format_exc()
        was_upgraded = False
        failed = True
        if _put_back():
            restored = "the database was restored to its original state, so it is safe to keep using the unmigrated copy"
            messages.append(
                f"{name}: migration FAILED — {outcome_text(others, restored)}. Please report this at {ISSUE_TRACKER_URL}: "
                f"copy the traceback below and, if possible, share the database "
                f"file.\n\nError: {exc}\n\nTraceback:\n{tb_text}"
            )
        else:
            state = f". {both_kept}" if both_kept else (
                f" and the database could NOT be restored automatically. Do not use it. {_recovery(db_path, backup)}")
            messages.append(
                f"{name}: migration FAILED{state} "
                f"Please report this at {ISSUE_TRACKER_URL}: copy the "
                f"traceback below and, if possible, share the database file."
                f"\n\nError: {exc}\n\nTraceback:\n{tb_text}"
            )
        logger.warning("FlexTool migration failed for %s: %s", db_path, exc, exc_info=True)

    finally:
        # After an upgrade the copy goes, or is kept when the upgrade crossed the version that keeps it; after a
        # restore it is gone already (moved back).  Otherwise (the restore failed, or an interruption) it is kept: it
        # is the original.
        if backup is not None:
            if completed:
                kept = keep_or_remove_backup(db_path, backup, version_before, version_after)
                if kept is not None:
                    messages.append(f"{name}: the database before the migration is kept as {kept}.")
            elif backup.exists():
                print(both_kept or recovery_text(db_path, backup), flush=True)

    return was_upgraded, failed, messages
