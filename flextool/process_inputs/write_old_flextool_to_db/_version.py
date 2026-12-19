"""The frozen import schema (v56) and the checks of the target database's version.

Part of :mod:`flextool.process_inputs.write_old_flextool_to_db` (see the package docstring)."""

from __future__ import annotations

import spinedb_api as api
from flextool.update_flextool.db_handle import open_database_mapping


# ---------------------------------------------------------------------------
# Full import pipeline: frozen-template init → write → migrate
# ---------------------------------------------------------------------------
#
# The FlexTool-2 importer hand-writes a *fixed* schema version — the one that
# was current when it was written (v56; see ``OLD_FLEXTOOL_IMPORT_SCHEMA``,
# whose ``model.version`` default is 56).  It is deliberately NOT kept in step
# with the live schema: the DB is initialised from the frozen template, the
# importer writes its v56 data, and ``migrate_database`` then carries the
# result forward to whatever the current ``FLEXTOOL_DB_VERSION`` is.
#
# This is what removes the maintenance burden — a future schema rename is
# handled by its migration step (``db_migration``), not by editing this
# importer.  Initialising from the *live* schema instead (the old behaviour)
# would silently drop every value whose name a later rename had changed,
# because ``_add_param`` skips unknown parameters.  The frozen template +
# always-migrate keeps the importer correct without touching it again.

#: Frozen schema the importer targets.  Snapshot of ``spinedb_schema.json``
#: taken at DB version 56; do NOT update it to track the live schema — that is
#: precisely what migration exists to do.
OLD_FLEXTOOL_IMPORT_SCHEMA = "schemas/old_flextool_import_template.json"
OLD_FLEXTOOL_IMPORT_SCHEMA_VERSION = 56


def _sqlite_path_from_url(db_url: str) -> str | None:
    """Return the filesystem path of a ``sqlite:///`` URL, else ``None``.

    ``sqlite:///rel.sqlite`` → ``rel.sqlite`` (relative); the absolute form
    ``sqlite:////abs/path.sqlite`` → ``/abs/path.sqlite`` (the 4th slash is
    the leading slash of the path).
    """
    from flextool.sqlite_url import SQLITE_PREFIX, sqlite_file_path

    if db_url.startswith(SQLITE_PREFIX):
        path = sqlite_file_path(db_url)
        return None if path is None else str(path)
    return None


#: :func:`_db_version` of a database that has data but no FlexTool schema.
_NOT_FLEXTOOL = -1


def _db_version(db_url: str) -> int | None:
    """``model.version`` of a FlexTool DB; ``None`` for a new (missing or
    empty) database; :data:`_NOT_FLEXTOOL` for a database with entity
    classes but no FlexTool version.

    A file that cannot be opened as a database is a ``ValueError``: the
    importer must not initialise over (and on failure delete) a user's file.
    """
    path = _sqlite_path_from_url(db_url)
    if path is not None:
        from pathlib import Path

        if not Path(path).exists() or Path(path).stat().st_size == 0:
            return None
    try:
        with open_database_mapping(db_url) as db:
            pdef = db.get_parameter_definition_item(
                entity_class_name="model", name="version"
            )
            if pdef:
                return int(api.from_database(pdef["default_value"],
                                             pdef["default_type"]))
            return _NOT_FLEXTOOL if db.get_items("entity_class") else None
    except Exception as exc:  # noqa: BLE001 - any open failure is reported
        raise ValueError(
            f"Could not open {db_url} as a database ({exc}). Give a new file "
            "name for the import."
        ) from exc


def _require_import_version(db_url: str) -> None:
    """Refuse a FlexTool DB that is not at the import schema version (56),
    and a database that is not a FlexTool database.

    The importer writes v56 names and values; only ``migrate_database`` may
    carry them to a later version (it renames parameters *and* rewrites
    values, e.g. v65 ``has_capacity_margin`` → ``capacity_margin_method``,
    v77 ``not_allowed`` → ``not_active``).  Writing v56 data into a later
    database would lose every renamed value with only a log line, so it is a
    hard error.
    """
    version = _db_version(db_url)
    if version is None or version == OLD_FLEXTOOL_IMPORT_SCHEMA_VERSION:
        return
    if version == _NOT_FLEXTOOL:
        raise ValueError(
            f"{db_url} is a database with data but not a FlexTool database, "
            "so the FlexTool 2 import will not write into it. Give a new file "
            "name for the import."
        )
    raise ValueError(
        f"{db_url} is a FlexTool database at version {version}. The FlexTool 2 "
        f"importer writes version {OLD_FLEXTOOL_IMPORT_SCHEMA_VERSION} data, "
        "which is then migrated, so it cannot write into a database at "
        "another version. Import into a new database instead "
        "(flextool-read-old BASE.xlsm sqlite:///new.sqlite "
        "--master MASTER.xlsm imports the sensitivities too)."
    )
