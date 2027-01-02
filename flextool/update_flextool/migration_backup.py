"""The pre-migration backup of a database file: a migration either completes or leaves the file as it was found.

A migration commits step by step (each step's commit also carries the previous step's version stamp), so a failure
part way would leave a half-migrated file.  :func:`restored_on_failure` copies the file to ``<db>.premigration.bak``
(beside it, as large as it; a file of that name is always whole) before the first write and, on any exception (a cancellation or
Ctrl+C too), moves that copy back over the file in one atomic rename.  :func:`~flextool.update_flextool.db_migration.migrate_database` and the window's upgrade
(:mod:`flextool.gui.db_version_check`) both use it, for the file behind a symbolic link (``source_files.file_behind``): the copies
stand beside that file, and the link stays a link.

A migration that crosses :data:`KEPT_COPY_VERSION` (the storage class of 4.8.0: a user may go back to 4.7.x) keeps that
copy on success as ``<db>.v<old version>.bak`` (:func:`keep_or_remove_backup`), never over an existing one.  A test
copy of a FlexTool test build (``project_paths.is_test_copy``) keeps no copy: its original is the copy.

What another program saves in the database meanwhile is not in the copy.  ``other_programs.State`` lists what the restore can find, and
what becomes of the two files: both stay when the copy lacks something (:class:`OtherProgramError` says what each holds), and the database
stays alone when the migration has saved nothing in it.

Whenever the copy cannot be put back (a failure or an interruption during the restore), it is kept and its path is
printed with how to recover the original by hand.  A copy left from such a migration is never overwritten: a new
migration of the file refuses to start until it is dealt with.
"""
from __future__ import annotations

import contextlib
import errno
import logging
import os
import shutil
import sqlite3
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from flextool._atomic_write import copy_file_atomic, retry_sharing
from flextool.source_files import side_files
from flextool.update_flextool import other_programs
from flextool.update_flextool.frozen import read_db_version_ro, ro_uri
from flextool.update_flextool.left_journal import is_busy, may_write, wal_that_stays
from flextool.update_flextool.other_programs import MAY_RESTORE, OtherPrograms, State

logger = logging.getLogger(__name__)

#: Windows refuses a rename over a file another program holds open; only there is the restore a copy instead.
_WINDOWS = os.name == "nt"
#: From this byte on, SQLite's locks close a file on Windows for every other handle too.
_LOCKED_FROM = 0x40000000
_CHUNK = 1 << 20


class MigrationBackupError(RuntimeError):
    """The pre-migration copy could not be made, or the file cannot be written at all, so the database was not migrated (and is
    unchanged)."""


class MigrationRestoreError(RuntimeError):
    """A migration failed and its database could not be restored from the pre-migration copy (which is kept)."""


class OtherProgramError(MigrationRestoreError):
    """The database was not restored, as another program has saved in it meanwhile, is using it or has replaced it."""


#: A migration from below this data version to it or above keeps the copy of the database it migrated.
KEPT_COPY_VERSION = 85
_COPY_SUFFIX = ".premigration.bak"
#: The copy while it is written.  No longer than the name of the copy itself: a longer one would refuse databases with long names.
_UNFINISHED_SUFFIX = ".premigration.tmp"


def backup_path(db_path: Path) -> Path:
    """The sidecar path that holds the pre-migration copy of *db_path*."""
    return db_path.with_name(db_path.name + _COPY_SUFFIX)


def recovery_text(db_path: Path, backup: Path) -> str:
    """How to recover the original of *db_path* from its kept pre-migration copy *backup*."""
    return (f"The database {db_path} may be half migrated. Its original is kept at {backup}. To recover it, close "
            f"every program that uses the database, {_by_hand(db_path, backup)} (both in {db_path.parent}).")


def _count_names(db_path: Path) -> int:
    """How many names (hard links) the file *db_path* has; 1 for a file that is not there."""
    with contextlib.suppress(OSError):
        return db_path.stat().st_nlink
    return 1


def _by_hand(db_path: Path, backup: Path) -> str:
    """How to put *backup* in the place of *db_path*.  What SQLite keeps beside the old file would be written into the new one."""
    journal, wal, names = f"{db_path.name}-journal", f"{db_path.name}-wal", _count_names(db_path)
    if names > 1:
        return (f"delete {journal} and {wal}, if they are there, copy the contents of {backup} into {db_path} (with cp, or copy on Windows, in a "
                f"terminal; the file has {names} names (hard links), and the others would keep the old contents if this one were deleted) and "
                f"delete {backup.name}")
    sides = f"and, if they are there, {journal} and {wal}"
    if backup.parent == db_path.parent:
        return f"delete {db_path.name} {sides}, and rename {backup.name} to {db_path.name}"
    return f"delete {db_path} {sides}, and move {backup} to {db_path}"


def _set_aside(db_path: Path, backup: Path) -> str:
    """As :func:`_by_hand`, but nothing is lost: what has the name *db_path* goes to another folder."""
    sides, names = f"if they are there, {db_path.name}-journal and {db_path.name}-wal", _count_names(db_path)
    if names > 1:
        return (f"copy {db_path.name} to another folder, move there too, {sides}, "
                f"copy the contents of {backup} into {db_path} (with cp, or copy on Windows, in a terminal; the file has {names} names "
                f"(hard links), and the others would keep the old contents if this one were moved) and move {backup.name} to another folder")
    return f"move {db_path.name} and, {sides} to another folder, and rename {backup.name} to {db_path.name}"


def _kept_apart(db_path: Path, backup: Path, state: State) -> str:
    """What the two files hold when *db_path* was not replaced by its copy *backup*, because of *state*."""
    if state is State.REPLACED:
        return (f"The database was not put back as it was before the migration, because another file has its name now: a program that "
                f"synchronises files, for example, put it there meanwhile. {db_path} is that other file, and {backup} is the whole database from "
                f"before the migration. Look which of the two you need. For the other file, delete {backup.name}. For the database from before, "
                f"close every program that uses the other file, {_by_hand(db_path, backup)} (both in {db_path.parent}).")
    if state is State.UNCLEAR:
        return (f"The database was not put back as it was before the migration, because FlexTool could not see who has saved in it: another "
                f"program kept it locked, or the migration was interrupted. {db_path} may be half migrated, and what another program saved "
                f"since is only there. {backup} is the whole database from before the migration. Keep both. To go on, close every program that "
                f"uses the database, {_set_aside(db_path, backup)} (both in {db_path.parent}); then make the changes that are missing again. "
                "They are in the file in the other folder.")
    what, held = {
        State.SAVED: ("another program saved changes in it meanwhile", "half migrated and holds those changes"),
        State.IN_USE: ("another program is using it", "half migrated, and what that program saves from now on is only there"),
        State.MIXED: ("another program wrote in it at the same time", "a mix of the two and damaged"),
    }[state]
    return (f"The database was not put back as it was before the migration, because {what}. {db_path} is {held}: do "
            f"not use it. {backup} is the whole database from before the migration, without what another program saved since. Close every "
            f"program that uses the database, {_by_hand(db_path, backup)} (both in {db_path.parent}); then make the changes that are "
            "missing again.")


def _made_on(backup: Path) -> str:
    """When *backup* was written (its creation time; its modification time is the original's, kept by the copy)."""
    try:
        st = backup.stat()
    except OSError:
        return "at an unknown time"
    made = getattr(st, "st_birthtime", None) or st.st_ctime
    return datetime.fromtimestamp(made).strftime("on %Y-%m-%d %H:%M")


def kept_copy_error(db_path: Path, backup: Path) -> MigrationBackupError:
    """The refusal to migrate *db_path* while the pre-migration copy *backup* of an earlier migration is there, beside it or beside a
    link to it."""
    if _is_cut_off(backup):
        return MigrationBackupError(
            f"{db_path} was not migrated: the pre-migration copy {backup.name}, made {_made_on(backup)} by an earlier migration, is still "
            f"there (in {backup.parent}), and it is cut off: that migration was stopped while it wrote the copy, before it changed the "
            f"database. Delete {backup.name}, not the database, and migrate again.")
    link = f" ({backup.with_name(backup.name.removesuffix(_COPY_SUFFIX))} stays a link)" if backup.parent != db_path.parent else ""
    return MigrationBackupError(
        f"{db_path} was not migrated: the pre-migration copy {backup.name}, made {_made_on(backup)} by an earlier "
        f"migration, is still there (in {backup.parent}). If that migration did not complete (it was stopped or "
        f"its restore failed), the copy is the original and the database may be half migrated: close every program "
        f"that uses the database, {_by_hand(db_path, backup)}{link}. If that "
        f"migration completed and the database has been used since, the copy is out of date: delete "
        f"{backup.name}. Then migrate again.")


def _is_cut_off(backup: Path) -> bool:
    """Whether *backup* is surely only the beginning of the SQLite file that it began to copy, as FlexTool 4.9.0 and before could leave it.
    The header has the size in pages, which counts when the two commit counters in it agree.  A file can have its full length before its
    contents (Windows): then it ends in zeros.  The last page of a whole database can be empty too, so SQLite looks at the pages."""
    with contextlib.suppress(OSError), open(backup, "rb") as file:
        header = file.read(100)
        size = os.fstat(file.fileno()).st_size
        magic = b"SQLite format 3\0"
        if len(header) < 100:
            return header[:16] == magic[:len(header)]
        file.seek(-min(size, 512), os.SEEK_END)     # (512: the smallest page)
        if not file.read().strip(b"\0"):
            return not _is_sound(backup)
        if not header.startswith(magic):
            return False
        page = int.from_bytes(header[16:18], "big")
        pages = int.from_bytes(header[28:32], "big")
        return header[24:28] == header[92:96] and size < pages * (65536 if page == 1 else page)
    return False


def _is_sound(backup: Path) -> bool:
    """Whether all pages of the SQLite file *backup* are there; reads the whole file, and leaves nothing beside it."""
    try:
        with contextlib.closing(sqlite3.connect(ro_uri(backup) + "&immutable=1", uri=True)) as connection:
            return connection.execute("PRAGMA quick_check(1)").fetchall() == [("ok",)]
    except sqlite3.Error:
        return False


def refuse_kept_copy(db_path: Path, asked: Path | None = None) -> None:
    """Raise :func:`kept_copy_error` when a pre-migration copy of *db_path* is still there: it may be the only intact
    original, so nothing may migrate (or overwrite it) until the user has put it back or deleted it.  Of a link to *db_path* (*asked*:
    the name that the user gave), FlexTool 4.9.0 and before made the copy beside the link."""
    for path in (db_path, asked or db_path):
        if backup_path(path).exists():
            raise kept_copy_error(db_path, backup_path(path))


def refuse_open_wal(db_path: Path) -> None:
    """Raise :class:`MigrationBackupError` when changes of *db_path* are in ``<db>-wal`` and not in the file, which alone is copied.
    SQLite takes those of a program that is gone in; one that has the database open is waited for shortly."""
    if wal := wal_that_stays(db_path, other_programs.SHORT_WAIT_S):
        raise _open_wal_error(db_path, wal)


def _open_wal_error(db_path: Path, wal: Path) -> MigrationBackupError:
    alone = "" if may_write(db_path) else (
        " If none has it open, get the permission to write the file and its folder: FlexTool then takes the changes in.")
    return MigrationBackupError(
        f"{db_path} was not migrated: another program has it open, and what that program saves goes into {wal.name} beside it first, not "
        f"into the file itself, so a copy of the file could lack changes. The database is unchanged. Close the program that has the database open "
        f"and migrate again.{alone}")


def make_backup(db_path: Path, others: OtherPrograms) -> Path:
    """Copy *db_path* to :func:`backup_path` and return that path; *others* watches the file from then on.

    The copy gets that name only when it is whole and on the disk.  (Until then it is ``<db>.premigration.tmp``, which a killed process
    leaves; the migration lock is held, so nobody else is writing it.)  Raises :class:`MigrationBackupError` (the file is unchanged, no
    partial copy is left) when a copy from an earlier migration is still there (:func:`refuse_kept_copy`), when another program is
    writing or has changes that are not in the file yet (:func:`refuse_open_wal`), when something that cannot be deleted has the
    name of the unfinished copy (a folder), when the disk has no room for the copy, or when it cannot be written.
    """
    backup = backup_path(db_path)
    refuse_kept_copy(db_path)
    refuse_open_wal(db_path)
    unfinished = db_path.with_name(db_path.name + _UNFINISHED_SUFFIX)
    try:
        retry_sharing(lambda: unfinished.unlink(missing_ok=True))
    except OSError as exc:
        raise MigrationBackupError(
            f"{db_path} was not migrated: {unfinished} is in the way. FlexTool writes its pre-migration copy under that name first, and what is "
            f"there cannot be deleted ({exc.strerror or exc}). The database is unchanged. Move {unfinished.name} away or give it another name, and "
            "migrate again.") from exc
    size = db_path.stat().st_size
    try:
        free = shutil.disk_usage(db_path.parent).free
    except OSError:
        free = None
    if free is not None and free < size:
        raise MigrationBackupError(
            f"{db_path} was not migrated: there is no room for its pre-migration copy ({size / 1e6:.1f} MB needed "
            f"beside it, {free / 1e6:.1f} MB free in {db_path.parent}). Free some space and migrate again.")
    try:
        with others.locked_out():
            wal = db_path.with_name(db_path.name + "-wal")
            if wal.exists() and wal.stat().st_size:
                raise _open_wal_error(db_path, wal)
            copy_file_atomic(db_path, backup, temp=unfinished)
    except BaseException as exc:
        with contextlib.suppress(OSError):
            backup.unlink(missing_ok=True)
        if isinstance(exc, sqlite3.Error) and is_busy(exc):
            raise MigrationBackupError(
                f"{db_path} was not migrated: another program is writing it. The database is unchanged. Migrate again when that program "
                "is ready.") from exc
        if isinstance(exc, OSError):
            if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
                reason = f"there is no room for its pre-migration copy ({size / 1e6:.1f} MB needed beside it)"
            else:
                reason = f"its pre-migration copy {backup} could not be written ({exc.strerror or exc})"
            raise MigrationBackupError(f"{db_path} was not migrated: {reason}. The database is unchanged.") from exc
        raise
    logger.info("Pre-migration backup written: %s", backup)
    return backup


def restore_from_backup(db_path: Path, backup: Path, others: OtherPrograms) -> bool:
    """Put the pre-migration copy *backup* back as *db_path*; ``True`` on success (the copy is then gone).  A file in which the migration
    has saved nothing stays as it is, with what another program saved in it (:func:`outcome_text` tells the two apart).

    The copy replaces the file in one rename (``os.replace``: atomic, needs no space), so the file is either the
    migrated one or the original, never a mix.  Only where Windows refuses the rename because another program holds
    the file is the copy written over it instead (said on the console), and everywhere when the file has several names (hard links);
    the copy is deleted only after that write is on the disk and compared with it.  What SQLite left beside the file of the aborted migration (:func:`~flextool.source_files.side_files`: a journal
    when a commit or its rollback failed) is removed first: it would be written into the restored file.  Nobody may write meanwhile: :class:`OtherProgramError` (both files stay)
    when *others* finds that the copy lacks something.  A failure is logged and gives ``False`` (the copy is kept); an
    interruption propagates (the copy is kept unless the rename completed).
    """
    try:
        others.finish()
        others.found = others.state
        if others.found is State.UNTOUCHED:
            remove_backup(backup)
            return True
        several_names = _count_names(db_path) > 1
        _lock_out(db_path, backup, others, readers=several_names)
        for side in side_files(db_path):
            retry_sharing(lambda side=side: side.unlink(missing_ok=True))
        if several_names:
            _write_over(db_path, backup, others)
            return True
        if _WINDOWS:
            others.step_aside()

        def replace() -> None:
            # (Only Windows tries more than once.  Nobody is locked out there, so another program can save between two tries.)
            others.look_again()
            _refuse_to_lose(db_path, backup, others)
            os.replace(backup, db_path)

        try:
            retry_sharing(replace)
        except PermissionError:
            if not _WINDOWS:
                raise
            print(f"{db_path} is open in another program, so it is restored by copying {backup} over it (not "
                  "atomic: if this is interrupted, recover the original from the copy).", flush=True)
            _lock_out(db_path, backup, others, readers=True)
            _write_over(db_path, backup, others)
        return True
    except OtherProgramError:
        raise
    except Exception:
        logger.error("Failed to restore %s from backup %s", db_path, backup, exc_info=True)
        return False
    finally:
        others.release()


def _lock_out(db_path: Path, backup: Path, others: OtherPrograms, *, readers: bool) -> None:
    others.lock_out(readers=readers)
    _refuse_to_lose(db_path, backup, others)


def _refuse_to_lose(db_path: Path, backup: Path, others: OtherPrograms) -> None:
    """:class:`OtherProgramError` when the copy may not take the place of the file."""
    others.found = others.state
    if others.found not in MAY_RESTORE:
        raise OtherProgramError(_kept_apart(db_path, backup, others.found))


def _write_over(db_path: Path, backup: Path, others: OtherPrograms) -> None:
    """Give the file *db_path* the contents of *backup*, and delete that one when they are on the disk and nobody else wrote meanwhile
    (:class:`OtherProgramError`)."""
    if _WINDOWS and backup.stat().st_size > _LOCKED_FROM:
        others.release()
    # (One handle for all: when a process closes a file, a POSIX system takes its locks away, and with them the one of *others*.)
    with open(backup, "rb") as copy, open(db_path, "r+b") as file:
        shutil.copyfileobj(copy, file, _CHUNK)
        file.truncate()
        file.flush()
        os.fsync(file.fileno())
        same = _same_contents(copy, file)
    if not same:
        raise OtherProgramError(_kept_apart(db_path, backup, State.MIXED))
    shutil.copystat(backup, db_path)
    remove_backup(backup)


def _same_contents(one: BinaryIO, other: BinaryIO) -> bool:
    one.seek(0)
    other.seek(0)
    while (chunk := one.read(_CHUNK)) == other.read(_CHUNK):
        if not chunk:
            return True
    return False


def outcome_text(others: OtherPrograms, restored: str) -> str:
    """What :func:`restore_from_backup` did when it succeeded, without the full stop; *restored* is the caller's word for a restore."""
    if others.found is State.UNTOUCHED:
        return ("the database was not upgraded, as FlexTool had saved nothing in it yet"
                + ("; what another program saved in it meanwhile is there" if others.saved else ""))
    return restored + (". If another program saved changes in it meanwhile, they are not in it" if others.found is State.CUT_OFF else "")


def remove_backup(backup: Path) -> None:
    """Delete *backup* (a failure to delete is only logged)."""
    try:
        backup.unlink(missing_ok=True)
    except Exception:
        logger.debug("Could not remove migration backup %s", backup, exc_info=True)


def keeps_copy(path: Path) -> bool:
    """Whether a migration of *path* across :data:`KEPT_COPY_VERSION` keeps a copy of it: not of a test copy of a
    FlexTool test build, whose original is that copy."""
    from flextool import project_paths

    return not project_paths.is_test_copy(path)


def kept_copy_path(db_path: Path, version: int) -> Path:
    """The first free name of ``<db>.v<version>.bak``, ``<db>.v<version>.2.bak``, ``.3`` ...: the kept copy of
    *db_path* at data version *version*; an existing copy is never overwritten."""
    path = db_path.with_name(f"{db_path.name}.v{version}.bak")
    n = 1
    while path.exists():
        n += 1
        path = db_path.with_name(f"{db_path.name}.v{version}.{n}.bak")
    return path


def kept_workbook_path(xlsx_path: Path, version: int) -> Path:
    """The first free name of ``<stem>.v<version>.bak<suffix>``, ``<stem>.v<version>.2.bak<suffix>`` ...: the kept
    copy of a workbook at data version *version* that an update rewrites in place (the suffix stays last, so the
    copy still opens in a spreadsheet program); an existing copy is never overwritten."""
    path = xlsx_path.with_name(f"{xlsx_path.stem}.v{version}.bak{xlsx_path.suffix}")
    n = 1
    while path.exists():
        n += 1
        path = xlsx_path.with_name(f"{xlsx_path.stem}.v{version}.{n}.bak{xlsx_path.suffix}")
    return path


def keep_or_remove_backup(db_path: Path, backup: Path, version_before: int | None,
                          version_after: int | None) -> Path | None:
    """After a completed migration of *db_path* from *version_before* to *version_after*: when it crossed
    :data:`KEPT_COPY_VERSION` and :func:`keeps_copy`, rename the pre-migration copy *backup* to :func:`kept_copy_path`
    (said on the console) and return that path; otherwise delete the copy and return ``None``."""
    if (version_before is not None and version_after is not None and keeps_copy(db_path)
            and version_before < KEPT_COPY_VERSION <= version_after and backup.exists()):
        kept = kept_copy_path(db_path, version_before)
        try:
            os.replace(backup, kept)
        except OSError:
            logger.error("Could not keep the pre-migration copy %s as %s", backup, kept, exc_info=True)
            print(f"{db_path}: the copy of the database before the migration is {backup} (it could not be renamed "
                  f"to {kept.name}); rename it before the next migration of the database.", flush=True)
            return backup
        print(f"{db_path}: a copy of the database before the migration (data version {version_before}) is kept "
              f"as {kept} (FlexTool 4.7 can still open it).", flush=True)
        return kept
    remove_backup(backup)
    return None


def _report_kept_backup(db_path: Path, backup: Path) -> None:
    """Print where the original is, when the pre-migration copy is still there."""
    if backup.exists():
        print(recovery_text(db_path, backup), flush=True)


@contextlib.contextmanager
def restored_on_failure(db_path: Path, *, keep_copy: bool = True) -> Iterator[None]:
    """Run the body with a pre-migration copy of *db_path* (:func:`make_backup`): on any exception from the body, put
    the copy back (:func:`restore_from_backup`) and re-raise, so the database is as it was found; else keep the copy
    when the migration crossed :data:`KEPT_COPY_VERSION` and *keep_copy* (:func:`keep_or_remove_backup`), or delete
    it.  ``keep_copy=False`` is for a file the caller has just built (an import's own database).

    When the copy cannot be put back, it is kept, :func:`recovery_text` is printed and :class:`MigrationRestoreError`
    is raised from the original error.  An interruption during the restore also prints it (when the copy is still
    there) and propagates.  When the copy lacks what another program did meanwhile, :class:`OtherProgramError` is raised from the
    original error.
    """
    version_before = read_db_version_ro(db_path) if keep_copy else None
    with OtherPrograms(db_path) as others:
        backup = make_backup(db_path, others)
        try:
            yield
        except BaseException as exc:
            try:
                restored = restore_from_backup(db_path, backup, others)
                if restored:
                    print(f"{db_path}: the migration did not complete; "
                          f"{outcome_text(others, 'the database was restored to its state before it')}", flush=True)
            except OtherProgramError as kept:
                why = f" ({exc})" if str(exc) else ""
                raise OtherProgramError(f"The migration of {db_path} did not complete{why}. {kept}") from exc
            except BaseException:
                _report_kept_backup(db_path, backup)
                raise
            if not restored:
                _report_kept_backup(db_path, backup)
                raise MigrationRestoreError(
                    f"The migration of {db_path} failed and the database could not be restored. "
                    f"{recovery_text(db_path, backup)}") from exc
            raise
    keep_or_remove_backup(db_path, backup, version_before, read_db_version_ro(db_path) if keep_copy else None)
