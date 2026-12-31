"""What the loader checks of an open database before it reads a value: its data version and its defaults."""
from __future__ import annotations

import logging

from flextool import run_record
from flextool._errors import FlexToolConfigError, InputVersionError
from flextool._child_python import quoted_for
from flextool.sqlite_url import SQLITE_PREFIX, sqlite_file_path


def _how_to_migrate(location: str, for_run: bool) -> str:
    """The advice for an older database at *location*; *for_run*: a run is being started, whose command can migrate it."""
    with_the_run = "or add --migrate to the flextool-run command to migrate it before the run.\n" if for_run else ""
    return (
        f"Migrate it first:  flextool-migrate-database {location}\n{with_the_run}"
        "A frozen database is not migrated in place: add --copy-to NEW.sqlite to migrate a copy and run that.\n"
        "(The FlexTool window migrates its input sources when it refreshes them, and Spine Toolbox runs the "
        "'Migrate database' tool before FlexTool.)")


def check_version(db, logger: logging.Logger, *, for_run: bool = False) -> int:
    """The data version of the input database, which must be this FlexTool's (:class:`InputVersionError` if not).

    The version is read by :func:`~flextool.update_flextool.data_version.stored_data_version` (a missing or unreadable
    stamp is refused with its message).  *for_run* as in :func:`flextool.input_data.load_input`."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.data_version import (
        DataVersionError, NoDataVersionError, newer_version_message, stored_data_version)

    try:
        found = stored_data_version(db, "The input database")
    except DataVersionError as exc:
        state = "no_version" if isinstance(exc, NoDataVersionError) else "unreadable"
        raise InputVersionError(str(exc), state) from None
    run_record.active().note_input(db_version=found)
    if found == FLEXTOOL_DB_VERSION:
        return found
    if found < FLEXTOOL_DB_VERSION:
        location = _database_location(db)
        raise InputVersionError(
            f"The input database is at FlexTool data version {found}; this FlexTool needs version "
            f"{FLEXTOOL_DB_VERSION}. FlexTool does not run a database that has not been migrated.\n"
            + _how_to_migrate(location, for_run), "older", found
        )
    raise InputVersionError(newer_version_message(found), "newer", found)


def check_defaults(db, *, for_export: bool = False) -> None:
    """Refuse (:class:`FlexToolConfigError`) a database whose parameter defaults or ``active_by_default`` flags are not
    FlexTool's; the message names them.

    Called by the load of a scenario (:func:`flextool.input_data.load_input`, every run's first read) on the open
    mapping.  Silent for a database that is not at this
    FlexTool's data version: :func:`check_version` reports it.

    *for_export*: silent too for a database whose own value lists lack FlexTool's default.  No command can set that
    default back, and the message of a run sends the user to a workbook export."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.data_version import DataVersionError, db_data_version
    from flextool.update_flextool.shipped_defaults import default_differences, differences_message, not_flextools_lists
    from flextool.update_flextool.frozen import sqlite_path_from
    from flextool.update_flextool.value_list_history import overwritten_defaults

    try:
        if db_data_version(db) != FLEXTOOL_DB_VERSION:
            return
    except DataVersionError:
        return
    found = default_differences(db)
    if found:
        path = sqlite_path_from(str(getattr(db, "sa_url", "")))
        overwritten = overwritten_defaults(path, found)
        if for_export and not overwritten and not_flextools_lists(found):
            return
        raise FlexToolConfigError(differences_message(
            found, overwritten, path if path is not None and path.is_file() else None))


def schema_refusal(db_url: str, exc: Exception, *, for_run: bool = False) -> InputVersionError:
    """The refusal of a database whose SpineDB schema revision is not this spinedb_api's.  A local file that is no FlexTool
    database, or that lost its data version, is refused as that: the migration would not help it."""
    from flextool.update_flextool.data_version import (
        DataVersionError, LostDataVersionError, NoDataVersionError, read_data_version_ro)
    from flextool.update_flextool.frozen import sqlite_path_from

    path = sqlite_path_from(str(db_url))
    if path is not None:
        try:
            read_data_version_ro(path)
        except NoDataVersionError as no_version:
            return InputVersionError(str(no_version), "no_version")
        except LostDataVersionError as lost:
            return InputVersionError(str(lost), "unreadable")
        except DataVersionError:
            pass                    # (a schema that the probe does not know)
    return InputVersionError(schema_version_message(db_url, exc, for_run=for_run), "schema")


def schema_version_message(db_url: str, exc: Exception, *, for_run: bool = False) -> str:
    """The run error for an input database whose SpineDB schema revision is not this spinedb_api's."""
    from flextool.update_flextool.db_handle import shown_url
    from flextool.update_flextool.frozen import sqlite_path_from

    path = sqlite_path_from(str(db_url))
    location = quoted_for(path if path is not None else shown_url(str(db_url)))
    if getattr(exc, "upgrade_available", True):
        return (
            "The SpineDB schema of the input database is older than this FlexTool's spinedb_api, and FlexTool does "
            "not upgrade it when it runs.\n"
            + _how_to_migrate(location, for_run)
        )
    return (
        "The SpineDB schema of the input database is newer than this FlexTool's spinedb_api (it was written by a "
        "newer Spine Toolbox or FlexTool). Update FlexTool (flextool-update, or pip install --upgrade flextool) to "
        f"run it. ({exc})"
    )


def _database_location(db) -> str:
    """The file of a sqlite input database for the migrate hint (its URL otherwise, ``<database>`` if unknown)."""
    url = getattr(db, "sa_url", None)
    if url is None:
        return "<database>"
    database = getattr(url, "database", None)
    if getattr(url, "drivername", "").startswith("sqlite") and database:
        if database.startswith("file:") and url.query.get("uri") == "true":      # opened read-only, named by a URI
            return quoted_for(sqlite_file_path(f"{SQLITE_PREFIX}{database}?uri=true"))
        return quoted_for(database)
    return str(url)
