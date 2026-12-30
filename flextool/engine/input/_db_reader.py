"""
db_reader — Pure functions for reading from spinedb_api.
No state, no side effects. All functions take explicit parameters.
"""
import logging
from collections import defaultdict
from enum import Enum

import spinedb_api as api

from flextool import run_record
from flextool._child_python import quoted_for
from flextool.engine.input._solve_state import FlexToolConfigError


class DictMode(Enum):
    """Output container shape for :func:`params_to_dict`."""

    DICT = "dict"
    DEFAULTDICT = "defaultdict"
    LIST = "list"


def check_version(db: api.DatabaseMapping, logger: logging.Logger) -> None:
    """Verify that the input database is at this FlexTool's data version (:class:`FlexToolConfigError` if not).

    The version is read by :func:`~flextool.update_flextool.data_version.db_data_version` (a missing or unreadable
    stamp is refused with its message)."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.data_version import DataVersionError, db_data_version, newer_version_message

    try:
        found = db_data_version(db, "The input database")
    except DataVersionError as exc:
        raise FlexToolConfigError(str(exc)) from None
    run_record.active().note_input(db_version=found)
    if found == FLEXTOOL_DB_VERSION:
        return
    if found < FLEXTOOL_DB_VERSION:
        location = _database_location(db)
        raise FlexToolConfigError(
            f"The input database is at FlexTool data version {found}; this FlexTool needs version "
            f"{FLEXTOOL_DB_VERSION}. FlexTool does not run a database that has not been migrated.\n"
            f"Migrate it first:  flextool-migrate-database {location}\n"
            "or add --migrate to the flextool-run command to migrate it before the run.\n"
            "A frozen database is not migrated in place: add --copy-to NEW.sqlite to migrate a copy and run that.\n"
            "(The FlexTool window migrates its input sources when it refreshes them, and Spine Toolbox runs the "
            "'Migrate database' tool before FlexTool.)"
        )
    raise FlexToolConfigError(newer_version_message(found))


def check_defaults(db: api.DatabaseMapping) -> None:
    """Refuse (:class:`FlexToolConfigError`) a database whose parameter defaults or ``active_by_default`` flags are not
    FlexTool's; the message names them.

    Called where a database is read for a model, on the open mapping before the scenario filter: the input derivation
    (every run, before its other checks) and :class:`SpineDbReader`.  Silent for a database that is not at this
    FlexTool's data version: :func:`check_version` reports it."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.data_version import DataVersionError, db_data_version
    from flextool.update_flextool.shipped_defaults import default_differences, differences_message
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
        raise FlexToolConfigError(differences_message(
            found, overwritten_defaults(path, found), path if path is not None and path.is_file() else None))


def schema_version_message(db_url: str, exc: Exception) -> str:
    """The run error for an input database whose SpineDB schema revision is not this spinedb_api's."""
    from flextool.update_flextool.frozen import sqlite_path_from

    path = sqlite_path_from(str(db_url))
    location = quoted_for(path if path is not None else str(db_url))
    if getattr(exc, "upgrade_available", True):
        return (
            "The SpineDB schema of the input database is older than this FlexTool's spinedb_api, and FlexTool does "
            "not upgrade it when it runs.\n"
            f"Migrate it first:  flextool-migrate-database {location}\n"
            "or add --migrate to the flextool-run command to migrate it before the run.\n"
            "A frozen database is not migrated in place: add --copy-to NEW.sqlite to migrate a copy and run that.\n"
            "(The FlexTool window migrates its input sources when it refreshes them, and Spine Toolbox runs the "
            "'Migrate database' tool before FlexTool.)"
        )
    return (
        "The SpineDB schema of the input database is newer than this FlexTool's spinedb_api (it was written by a "
        "newer Spine Toolbox or FlexTool). Update FlexTool (flextool-update, or pip install --upgrade flextool) to "
        f"run it. ({exc})"
    )


def _database_location(db: api.DatabaseMapping) -> str:
    """The file of a sqlite input database for the migrate hint (its URL otherwise, ``<database>`` if unknown)."""
    url = getattr(db, "sa_url", None)
    if url is None:
        return "<database>"
    database = getattr(url, "database", None)
    if getattr(url, "drivername", "").startswith("sqlite") and database:
        return quoted_for(database)
    return str(url)


def parameter_definition_default(db, entity_class: str, parameter: str):
    """The parsed schema default of a parameter definition (None when unset or unreadable).  A definition the
    database lacks (an extension it does not have installed) takes the shipped schema's default."""
    for item in db.find_parameter_definitions(entity_class_name=entity_class, name=parameter):
        if item["default_type"] is None or item["default_value"] is None:
            return None
        try:
            return api.from_database(item["default_value"], item["default_type"])
        except Exception:  # noqa: BLE001 - an unreadable default is treated as unset
            return None
    from flextool.update_flextool.extensions import shipped_definition_default

    return shipped_definition_default(entity_class, parameter)


def without_nulls(value):
    """A parsed parameter value without its null entries, ``None`` when nothing is left of it.

    A null and an empty map or array are no value: a higher alternative of the scenario clears a lower one's value
    with them (``docs/excel_interface.md``, *(null)* and *(empty)*).  A null entry of a map, and an empty map inside
    a map, are no entry.  (Spine reads a null entry of an array as a text: ``validate_value_types`` refuses it.)"""
    if isinstance(value, api.Array):
        return value if len(value.values) else None
    if not isinstance(value, api.Map):
        return value
    items = [without_nulls(item) for item in value.values]
    kept = [i for i, item in enumerate(items) if item is not None]
    if not kept:
        return None
    if len(kept) == len(items) and not any(isinstance(item, api.Map) for item in items):
        return value
    return api.Map([value.indexes[i] for i in kept], [items[i] for i in kept], index_name=value.index_name)


def get_single_entities(db: api.DatabaseMapping, entity_class_name: str) -> list[str]:
    """Return a list of entity names for a single-dimension entity class."""
    return [entity["entity_byname"][0] for entity in db.find_entities(entity_class_name=entity_class_name)]


def params_to_dict(
    db: api.DatabaseMapping,
    cl: str,
    par: str,
    mode: DictMode,
    str_to_list: bool = False,
) -> dict | defaultdict | list:
    """
    Read parameter values of *par* on entity class *cl* and return as a
    dict, defaultdict, or list depending on *mode*.

    mode="defaultdict" → defaultdict(list)
    mode="dict"        → plain dict
    mode="list"        → list of [entity_name, value] pairs
    str_to_list        → wrap string values in a list (only for dict/defaultdict modes)

    Value-type dispatch (dict modes): Map of float / str → list of (index, value) tuples; Map of Map →
    :func:`spinedb_api.convert_map_to_table`; Array → ``values``; float scalar → its ``str``; str scalar → the
    string (or ``[string]`` with *str_to_list*).  An entity whose value is null or empty is left out, and so is a
    null entry of a map (:func:`without_nulls`).
    """
    all_params = db.find_parameter_values(
        entity_class_name=cl, parameter_definition_name=par
    )
    if mode == DictMode.DEFAULTDICT:
        result: dict | defaultdict | list = defaultdict(list)
    elif mode == DictMode.DICT:
        result = dict()
    elif mode == DictMode.LIST:
        result = []
    for param in all_params:
        param_value = without_nulls(api.from_database(param["value"], param["type"]))
        if mode in (DictMode.DEFAULTDICT, DictMode.DICT):
            if isinstance(param_value, api.Map):
                if isinstance(param_value.values[0], float):
                    result[param["entity_name"]] = list(
                        zip(list(param_value.indexes), list(map(float, param_value.values)))
                    )
                elif isinstance(param_value.values[0], str):
                    result[param["entity_name"]] = list(
                        zip(list(param_value.indexes), param_value.values)
                    )
                elif isinstance(param_value.values[0], api.Map):
                    result[param["entity_name"]] = api.convert_map_to_table(param_value)
                else:
                    raise TypeError(
                        "params_to_dict function does not handle other values than floats and strings"
                    )
            elif isinstance(param_value, api.Array):
                result[param["entity_name"]] = param_value.values
            elif isinstance(param_value, float):
                result[param["entity_name"]] = str(param_value)
            elif isinstance(param_value, str):
                if str_to_list:
                    result[param["entity_name"]] = [param_value]
                else:
                    result[param["entity_name"]] = param_value
        elif mode == DictMode.LIST:
            if isinstance(param_value, (float, str)):
                result.append([param["entity_name"], param_value])  # type: ignore[union-attr]
    return result
