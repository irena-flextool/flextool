"""The current data version: its rerunnable step and the refresh of a database already at it."""
import functools
import json
from typing import Callable

from spinedb_api import from_database

from flextool._resources import package_data_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_migration.common import _append_list_members, _pair_is, _replace_text_pairs
from flextool.update_flextool.extensions import extension_names, read_installed_ro, uninstalled_items
from flextool.update_flextool.db_migration.v82 import _v82_definitions_part, _v82_superseded_texts
from flextool.update_flextool.db_migration.v83 import _replace_release_texts, _V83_NEW_MEMBERS, _v83_superseded_texts
from flextool.update_flextool.db_migration.v87 import _migrate_v87_schema_batch
from flextool.update_flextool.db_migration.v88 import _migrate_v88_schema_batch
from flextool.update_flextool.db_migration.v89 import _migrate_v89_schema_batch, _v89_definitions, v89_head_additions


def _rerun_v87_v89(db) -> None:
    """Steps 87 and 88 (4.8.0, not released yet) and 89 (4.9.0) run again on the master template."""
    _migrate_v87_schema_batch(db)
    _migrate_v88_schema_batch(db)
    _migrate_v89_schema_batch(db)


#: The unreleased schema steps.  The template sync reruns them on the master template, so that schema entries
#: appended to their tables after the version was first stamped reach the shipped schema (a database at the current
#: version is otherwise not migrated again): 89 (4.9.0), and 87 and 88 while 4.8.0 is not released.
RERUNNABLE_HEAD_STEP: dict[int, Callable] = {89: _rerun_v87_v89}


def _head_schema_additions() -> tuple[set[tuple[str, str]], dict[str, tuple[str, ...]]]:
    """``(definitions, list members)`` the schema step of the current release adds: what a database at that version
    must have (on the classes it has, of the extensions it has): those of step 89 (:func:`v89.v89_head_additions`)."""
    if FLEXTOOL_DB_VERSION != 89:
        return set(), {}
    return v89_head_additions()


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


def _head_schema_missing_ro(path) -> bool:
    """Whether the database *path* (read read-only) lacks a definition (on a class it has) or a list member (of a
    list it has) that the schema step of the current data version adds (``True`` when it cannot be read)."""
    definitions, lists = _head_schema_additions()
    if not definitions and not lists:
        return False
    have = _schema_entries_ro(path)
    if have is None:
        return True
    classes, have_definitions, members, installed = have
    skip = uninstalled_items(installed)
    definitions = {d for d in definitions if d not in skip.definitions}
    lists = {name: tuple(m for m in wanted if (name, m) not in skip.value_list_entries)
             for name, wanted in lists.items()}
    if any(cls in classes and (cls, name) not in have_definitions for cls, name in definitions):
        return True
    return any(name in members and not set(wanted) <= members[name] for name, wanted in lists.items())


def _head_superseded() -> dict[tuple[str, str], list[tuple[str | None, str]]]:
    """The superseded shipped ``(default, description)`` pairs that the refresh of the current data version replaces,
    per definition.  None at 89: no 4.9.0 shipped pair is superseded."""
    return {}


def _head_superseded_texts() -> dict[tuple[str, str], tuple[str, str]]:
    """``{(class, name): (old, new)}``: the superseded shipped descriptions that the refresh of the current data
    version replaces by text alone, whatever the default.  None at 89."""
    return {}


def _is_superseded_pair(cls: str, name: str, default, description: str | None) -> bool:
    """Whether the definition ``(cls, name)`` has exactly a superseded shipped pair of :func:`_head_superseded`:
    its parsed default and its description both equal to what FlexTool shipped.  The test of
    :func:`_head_defaults_stale_ro`; :func:`_replace_superseded_pairs` applies the same one (:func:`_pair_is`)."""
    return any(_pair_is(pair, default, description) for pair in _head_superseded().get((cls, name), ()))


def _head_defaults_stale_ro(path) -> bool:
    """Whether the database *path* (read read-only) has a definition with a superseded shipped default and
    description (:func:`_is_superseded_pair`) or a superseded shipped description (:func:`_head_superseded_texts`,
    by text alone; ``True`` when it cannot be read)."""
    import sqlite3

    from flextool.update_flextool.frozen import _connect_ro

    superseded = _head_superseded()
    texts = {key: old for key, (old, _new) in _head_superseded_texts().items()}
    if not superseded and not texts:
        return False
    names = sorted({name for _cls, name in (*superseded, *texts)})
    try:
        con = _connect_ro(path)
    except sqlite3.Error:
        return True
    try:
        rows = con.execute(
            "SELECT ec.name, pd.name, pd.default_value, pd.default_type, pd.description FROM parameter_definition pd "
            "JOIN entity_class ec ON pd.entity_class_id = ec.id WHERE pd.name IN (%s)" % ",".join("?" * len(names)),
            names).fetchall()
        # A default from a value list is stored as a reference to its list member.
        members = {int(i): (v, t) for i, v, t in con.execute("SELECT id, value, type FROM list_value").fetchall()}
    except sqlite3.Error:
        return True
    finally:
        con.close()

    def parsed(value, typ):
        if value is None:
            return None
        if typ == "list_value_ref":
            # A payload that is not an id (a member's text, item 279) reads as None, as in spinedb_api.
            raw = value.encode() if isinstance(value, str) else bytes(value)
            member = members.get(int(raw)) if raw.isdigit() else None
            return from_database(*member) if member is not None else None
        return from_database(value, typ)

    return any(texts.get((cls, name)) == (desc or "") or _is_superseded_pair(cls, name, parsed(value, typ), desc)
               for cls, name, value, typ, desc in rows)


def _refresh_head_schema(db) -> None:
    """Bring a database at the current data version to the schema of its release's step: the v89 definitions and
    list member it lacks (:func:`v89._v89_definitions`; an existing definition keeps its fields, no value is written;
    nothing of an extension it lacks).  Idempotent."""
    if FLEXTOOL_DB_VERSION == 89:
        _v89_definitions(db)


def _refresh_v84_release(db) -> None:
    """The 4.7.0 refresh, run on a database at 84 before step 85: the v82 definitions it lacks
    (:func:`_v82_definitions_part`; an existing definition keeps its fields), the members v83 adds to the lists it
    has (:data:`_V83_NEW_MEMBERS`), the v84 value list and definition it lacks
    (:func:`v84_branching._v84_definitions_part`) and the current description in place of a superseded shipped one
    (by text alone).  A file stamped 84 by a 4.7.0 pre-release build lacks some of them, and the walk from 84 runs
    only step 85.  Removed with the other pre-release repairs by item 308 (after 4.8.0).  Idempotent."""
    from flextool.update_flextool.db_migration.v84_branching import (
        _v84_definitions_part,
        _v84_dispatch_realization_texts,
    )

    _v82_definitions_part(db, update=False)
    for name, members in _V83_NEW_MEMBERS.items():
        if db.get_item("parameter_value_list", name=name):
            _append_list_members(db, name, members)
    _v84_definitions_part(db, update=False)
    _replace_text_pairs(db, {**_v82_superseded_texts(), **_v83_superseded_texts()})
    _replace_release_texts(db)
    _replace_text_pairs(db, _v84_dispatch_realization_texts())
