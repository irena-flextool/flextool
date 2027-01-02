"""The FlexTool data version of a database (``model.version``, a parameter definition's default): one reader, one rule.

The rule: the stamp is a whole number, or the database is refused with a message naming it
(:class:`DataVersionError`).  A database without the stamp is refused too, except one with the ``model`` class and
FlexTool's time structure as it was then (:data:`_TIME_CLASS`) and nothing of a later version: that is a FlexTool database
from before the stamp existed (3.0–3.2), which is data version 0 (the migration starts there).  With something of a later
version (:data:`LATER_DEFINITIONS`) the stamp got lost (:class:`LostDataVersionError`): the steps from 0 on would write
the old defaults of parameters as values, which changes results.  Another tool's Spine database can have a ``model`` class
too (SpineOpt's do); the migration cannot bring that to a FlexTool database.  A database newer than this FlexTool is refused
by the callers that would write it or run it (:func:`refuse_newer`); nothing here decides that a version is "current".

:func:`db_data_version` reads an open ``DatabaseMapping``, :func:`read_data_version_ro` a local file read-only
(never upgrades or writes it).  :func:`flextool.update_flextool.frozen.read_db_version_ro` is the probe built on the
latter: ``None`` where this module refuses.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flextool.input_data._request import Purpose


class DataVersionError(ValueError):
    """The data version of a database or workbook cannot be used: it is missing, unreadable or newer than this
    FlexTool.  The message says which and names the file."""


class NoDataVersionError(DataVersionError):
    """The database has no data version and is not a FlexTool database."""


class LostDataVersionError(DataVersionError):
    """The database has no data version, but holds what only a FlexTool that writes the version makes."""


class NewerDataVersionError(DataVersionError):
    """The database or workbook is at a data version newer than this FlexTool's."""

    def __init__(self, message: str, version: int) -> None:
        super().__init__(message)
        self.version = version


#: The data version of a FlexTool database from before ``model.version`` existed (FlexTool 3.0–3.2).
PRE_STAMP_VERSION = 0
#: The class of FlexTool's time structure, by its name before and since data version 25.
_TIME_CLASS, _LATER_TIME_CLASS = "timeblockSet", "timeset"
#: ``(class, parameter)`` of which every database from data version 12 on has at least one, and no older one any: in versions
#: 13 to 86, 12 to 41 and from 17 on.
LATER_DEFINITIONS = (("group", "share_loss_of_load"), ("group", "output_aggregate_flows"), ("solve", "stochastic_branches"))


def newer_version_message(found: float, subject: str = "The input database", purpose: Purpose = "run") -> str:
    """The sentence for a database at data version *found*, newer than this FlexTool (the run error, the window's
    box, the migration's refusal); *purpose*: what it was to be used for."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    shown = int(found) if float(found).is_integer() else found
    return (
        f"{subject} is at FlexTool data version {shown}, newer than this FlexTool (version {FLEXTOOL_DB_VERSION}). "
        f"Update FlexTool (flextool-update, or pip install --upgrade flextool) to {purpose} it."
    )


def refuse_newer(version: int, subject: str) -> None:
    """Raise :class:`NewerDataVersionError` when *version* is above this FlexTool's data version."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    if version > FLEXTOOL_DB_VERSION:
        raise NewerDataVersionError(newer_version_message(version, subject), version)


def _unreadable(source: str, shown: object) -> DataVersionError:
    return DataVersionError(
        f"The FlexTool data version of {source} cannot be read (model.version is {shown!r}, not a whole number). "
        "Check that it is a FlexTool database; FlexTool does not guess its version.")


def _without_stamp(classes: Iterable[str], definitions: Iterable[tuple[str, str]], source: str) -> int:
    """The data version of a database that has the entity *classes*, the parameter *definitions* (class, name) and no
    ``model.version``; raises :class:`NoDataVersionError` when they are not FlexTool's and
    :class:`LostDataVersionError` when some are of a version that has the stamp."""
    names = set(classes)
    if "model" not in names or names.isdisjoint((_TIME_CLASS, _LATER_TIME_CLASS)):
        raise NoDataVersionError(
            f"{source} has no FlexTool data version (model.version) and is not a FlexTool database. Check that it is "
            "the right file.")
    defined = set(definitions)
    later = [f"the class {_LATER_TIME_CLASS}"] if _LATER_TIME_CLASS in names else []
    later += [f"the parameter {cls}.{name}" for cls, name in LATER_DEFINITIONS if (cls, name) in defined]
    if later:
        from flextool.update_flextool import FLEXTOOL_DB_VERSION

        raise LostDataVersionError(
            f"{source} has lost its FlexTool data version: it has no parameter 'version' in the class 'model', but it has "
            f"{later[0]}, which only databases with a version have. FlexTool does not guess it, because an upgrade from a "
            "wrong version can change the results. Use a copy of the file that still has its version. Or, if you know the "
            "version, add the parameter 'version' to the class 'model' in Spine DB editor, with the version as its "
            f"default value (a database of this FlexTool has {FLEXTOOL_DB_VERSION}).")
    return PRE_STAMP_VERSION


def decode_stamp(value, value_type, source: str) -> int:
    """The data version from the stored default *value* / *value_type* of ``model.version``; raises
    :class:`DataVersionError` for a value that is not a whole number (a null default included)."""
    from spinedb_api import from_database

    if value is None:
        raise _unreadable(source, None)
    try:
        decoded = from_database(value.encode("utf-8") if isinstance(value, str) else value, value_type)
    except Exception:  # noqa: BLE001 - any undecodable stamp is the same refusal
        raise _unreadable(source, value) from None
    if isinstance(decoded, bool):
        raise _unreadable(source, decoded)
    try:
        number = float(decoded)
    except (TypeError, ValueError):
        raise _unreadable(source, decoded) from None
    if not number.is_integer():
        raise _unreadable(source, decoded)
    return int(number)


def db_data_version(db, source: str | None = None) -> int:
    """The data version of the open ``DatabaseMapping`` *db* (its session, staged changes included); the rule of the
    module docstring.  *source* names the database in a refusal (default: the mapping's URL)."""
    source = source if source is not None else str(getattr(db, "db_url", "the database"))
    pdef = db.get_item("parameter_definition", entity_class_name="model", name="version")
    if pdef:
        return decode_stamp(pdef["default_value"], pdef["default_type"], source)
    return _without_stamp((c["name"] for c in db.find_entity_classes()),
                          ((d["entity_class_name"], d["name"]) for d in db.find_parameter_definitions()), source)


def stored_data_version(db, source: str) -> int:
    """:func:`db_data_version` of what is stored, by two queries through the filters of *db*: without the 0.1 s that its
    mapped items take."""
    definition = db.entity_parameter_definition_sq.c
    pdef = db.query(definition.default_value, definition.default_type).filter(
        definition.entity_class_name == "model", definition.parameter_name == "version").first()
    if pdef is not None:
        return decode_stamp(pdef.default_value, pdef.default_type, source)
    return _without_stamp((row.name for row in db.query(db.entity_class_sq.c.name)),
                          map(tuple, db.query(definition.entity_class_name, definition.parameter_name)), source)


#: ``model.version``, the names of the classes and the parameters of each class, for the entity schema and the one before it.
_QUERIES = (
    ("SELECT pd.default_value, pd.default_type FROM parameter_definition pd JOIN entity_class ec "
     "ON pd.entity_class_id = ec.id WHERE ec.name = 'model' AND pd.name = 'version'",
     "SELECT name FROM entity_class",
     "SELECT ec.name, pd.name FROM parameter_definition pd JOIN entity_class ec ON pd.entity_class_id = ec.id"),
    # SpineDB schemas from before the entity refactor.
    ("SELECT pd.default_value, pd.default_type FROM parameter_definition pd JOIN object_class oc "
     "ON pd.object_class_id = oc.id WHERE oc.name = 'model' AND pd.name = 'version'",
     "SELECT name FROM object_class",
     "SELECT oc.name, pd.name FROM parameter_definition pd JOIN object_class oc ON pd.object_class_id = oc.id"),
)


def read_data_version_ro(path: str | Path) -> int:
    """The data version of the local file *path*, read with sqlite3 read-only; the rule of the module docstring.
    Raises :class:`DataVersionError` also for a missing file and for a file that is not a Spine database."""
    from flextool.update_flextool.frozen import _connect_ro, _is_missing_table

    path = Path(path)
    if not path.is_file():
        raise DataVersionError(f"There is no database file at {path}.")
    try:
        con = _connect_ro(path)
    except sqlite3.Error as exc:
        raise DataVersionError(f"{path} cannot be opened as a database ({exc}).") from None
    try:
        for stamp_query, class_query, definition_query in _QUERIES:
            try:
                row = con.execute(stamp_query).fetchone()
                classes = [] if row is not None else [name for (name,) in con.execute(class_query)]
                definitions = [] if row is not None else con.execute(definition_query).fetchall()
            except sqlite3.Error as exc:
                if _is_missing_table(exc) or "no such column" in str(exc).lower():
                    continue        # the other SpineDB schema
                raise DataVersionError(f"The FlexTool data version of {path} cannot be read ({exc}).") from None
            break
        else:
            raise DataVersionError(f"{path} is not a Spine database, so it has no FlexTool data version.")
    finally:
        con.close()
    if row is not None:
        return decode_stamp(row[0], row[1], str(path))
    return _without_stamp(classes, definitions, str(path))
