"""The current data version: its rerunnable step and the read-only schema check of a database already at it."""
import functools
import json
from typing import Callable

from spinedb_api import from_database

from flextool._resources import package_data_path
from flextool.update_flextool.extensions import extension_names, read_installed_ro, uninstalled_items
from flextool.update_flextool.db_migration.v90 import _migrate_v90_schema_batch


#: The unreleased schema steps.  The template sync reruns them on the master template, so that schema entries
#: appended to their tables after the version was first stamped reach the shipped schema (a database at the current
#: version is otherwise not migrated again): 90 while the release after 4.8.1 is not out.
RERUNNABLE_HEAD_STEP: dict[int, Callable] = {90: _migrate_v90_schema_batch}


def _schema_entries_ro(path) -> tuple[set[str], set[tuple[str, str]], dict[str, set], frozenset[str]] | None:
    """``(classes, definitions, list members, installed extensions)`` of the database *path*, read read-only: the
    entity class names, the ``(class, definition)`` pairs, the parsed members of each value list and the installed
    list (``extensions.read_installed_ro``); ``None`` when it cannot be read."""
    import sqlite3

    from flextool.update_flextool.frozen import _connect_ro

    try:
        con = _connect_ro(path)
    except sqlite3.Error:
        return None
    try:
        classes = {r[0] for r in con.execute("SELECT name FROM entity_class").fetchall()}
        definitions = set(con.execute(
            "SELECT ec.name, pd.name FROM parameter_definition pd "
            "JOIN entity_class ec ON pd.entity_class_id = ec.id").fetchall())
        members: dict[str, set] = {r[0]: set() for r in con.execute("SELECT name FROM parameter_value_list")}
        for name, value, typ in con.execute(
                "SELECT pvl.name, lv.value, lv.type FROM list_value lv "
                "JOIN parameter_value_list pvl ON lv.parameter_value_list_id = pvl.id").fetchall():
            members.setdefault(name, set()).add(from_database(value, typ))
        installed = read_installed_ro(con)
    except sqlite3.Error:
        return None
    finally:
        con.close()
    return classes, definitions, members, installed


@functools.cache
def _schema_entries(installed: frozenset[str]) -> tuple[frozenset[str], frozenset[tuple[str, str]], dict[str, frozenset]]:
    """``(classes, definitions, list members)`` of this FlexTool's schema, ``schemas/spinedb_schema.json``, with core
    and the extensions *installed* (as :func:`_schema_entries_ro` reads them from a database)."""
    with open(package_data_path("schemas/spinedb_schema.json"), encoding="utf-8") as f:
        schema = json.load(f)
    skip = uninstalled_items(installed)
    members: dict[str, set] = {}
    for name, value in schema["parameter_value_lists"]:
        if (name, value) not in skip.value_list_entries:
            members.setdefault(name, set()).add(value)
    return (frozenset(row[0] for row in schema["entity_classes"]) - skip.classes,
            frozenset((row[0], row[1]) for row in schema["parameter_definitions"]) - skip.definitions,
            {name: frozenset(values) for name, values in members.items()})


def schema_differs_ro(path) -> bool | None:
    """Whether the database *path* (read read-only) has other entity classes, parameter definitions ``(class,
    name)`` or value-list members than this FlexTool's schema with core and the extensions its installed list names
    (:func:`_schema_entries`): any one missing or extra.  Descriptions, defaults and types are not compared.  ``None``
    when it cannot be read.

    A database built from the schema JSON matches it, whatever extensions it was given; one left at the current data
    version by an earlier build of the release (an older form of its step) does not, nor one whose items its list does
    not explain."""
    have = _schema_entries_ro(path)
    if have is None:
        return None
    if have[3] - set(extension_names()):  # an extension this FlexTool does not have
        return True
    classes, definitions, members = _schema_entries(frozenset(have[3]))
    return have[0] != classes or have[1] != definitions or have[2] != members
