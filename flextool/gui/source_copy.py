"""Copying an input source of any kind into a project: the copy has all that was saved in the file, or the file is refused."""

from __future__ import annotations

from pathlib import Path

from flextool import source_files
from flextool.source_kinds import is_nodal_file, kind_of, unsaved_text, wal_of


def copy_source(source: Path, path: Path) -> None:
    """Make *path* in ``input_sources/`` a copy of *source*, also where there is a file or a link of that name.  ``DatabaseCopyError``
    for a database that cannot be copied whole now: what to do about it.  Whatever fails leaves *path* as it was."""
    from flextool.update_flextool.database_copy import DatabaseCopyError, copy_whole

    if is_nodal_file(source):
        if reason := _why_not_whole(source):
            raise DatabaseCopyError(reason)
        source_files.copy_file(source, path)
    elif kind_of(path).spine_database:      # (the file behind a link can have any name)
        copy_whole(source, path)
    else:
        source_files.copy_file(source, path)


def _why_not_whole(path: Path) -> str:
    """Why a copy of the nodal-db file *path* would not have all of it, empty when it would: one that a program is writing has a part of
    its contents beside it (``source_kinds.wal_of``)."""
    from flextool.gui import input_facts

    wal = wal_of(path)
    if not wal.exists():
        return f"{path.name} is open in another program. Close it there." if input_facts.locked(path, input_facts.PROBE_WAIT_S) else ""
    try:
        input_facts.scenarios(path)
    except Exception as exc:  # noqa: BLE001 - only what the loader says of the second file matters here
        if wal.name in str(exc):  # (changes that do not belong to this file)
            return str(exc)
    return unsaved_text(path)
