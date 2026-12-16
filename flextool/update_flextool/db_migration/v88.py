"""Data version 88 (FlexTool 4.8.0, after data versions 85, 86 and 87): database extensions.  One step,
:func:`_migrate_v88_schema_batch`: first the v87 definitions a database at 87 lacks (the release's refresh, which a
copy stamped 87 by an earlier 4.8.0 test build needs now that the walk from 87 runs only this step), then every
extension (``extensions.EXTENSIONS``) marked installed, written at data version 88: an upgraded database has every
extension, as it had every parameter before, so an existing user sees no change.  From 88 on a step part of an
extension runs only when the database's installed list has it (``common.extension_installed``).  The step is run by
``db_migration``."""
from __future__ import annotations

from flextool.update_flextool.db_migration.common import _commit_step
from flextool.update_flextool.db_migration.v87 import _v87_definitions
from flextool.update_flextool.extensions import FIRST_VERSION, extension_names, write_installed


def _v88_mark_installed(db) -> None:
    """Every extension of this FlexTool in the installed list, at data version 88 (a name already there keeps its
    entry).  Idempotent; no commit."""
    write_installed(db, extension_names(), version=FIRST_VERSION)


def _migrate_v88_schema_batch(db) -> None:
    """All schema changes of database version 88 (v87 -> v88), in one step committed at the end; each part is
    idempotent: the v87 definitions the database lacks, then every extension marked installed."""
    _v87_definitions(db)
    _v88_mark_installed(db)
    _commit_step(db, "v88: the v87 definitions the database lacked; every extension marked installed")
