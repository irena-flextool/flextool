"""The current data version: its rerunnable step and the refresh of a database already at it."""
from typing import Callable

from spinedb_api import from_database

from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_migration.common import _append_list_members, _pair_is, _replace_text_pairs
from flextool.update_flextool.db_migration.v82 import _v82_definitions_part, _v82_superseded_texts
from flextool.update_flextool.db_migration.v83 import _replace_release_texts, _V83_NEW_MEMBERS, _v83_superseded_texts
from flextool.update_flextool.db_migration.v85 import (
    V85_METHOD_LIST,
    V85_METHODS,
    V85_MOVED,
    _migrate_v85_schema_batch,
    _v85_classes,
    _v85_definitions,
    _v85_new_definitions,
)


#: The schema step of the current data version.  The template sync reruns it on the master template, so that schema
#: entries appended to its tables after the version was first stamped reach the shipped schema (a database at the
#: current version is otherwise not migrated again).
RERUNNABLE_HEAD_STEP: dict[int, Callable] = {85: _migrate_v85_schema_batch}


def _head_schema_additions() -> tuple[set[tuple[str, str]], dict[str, tuple[str, ...]]]:
    """``(definitions, list members)`` the schema step of the current release adds: what a database at that version
    must have (on the classes it has).  4.8.0 has one step, 85."""
    if FLEXTOOL_DB_VERSION != 85:
        return set(), {}
    definitions = {("storage", new) for new in V85_MOVED.values()} | set(_v85_new_definitions())
    definitions.add(("storage__profile", "profile_method"))
    return definitions, {V85_METHOD_LIST: V85_METHODS}


def _head_schema_missing_ro(path) -> bool:
    """Whether the database *path* (read read-only) lacks a definition (on a class it has) or a list member (of a
    list it has) that the schema step of the current data version adds (``True`` when it cannot be read)."""
    import sqlite3

    from flextool.update_flextool.frozen import _connect_ro

    definitions, lists = _head_schema_additions()
    if not definitions and not lists:
        return False
    try:
        con = _connect_ro(path)
    except sqlite3.Error:
        return True
    try:
        classes = {r[0] for r in con.execute("SELECT name FROM entity_class").fetchall()}
        have = set(con.execute(
            "SELECT ec.name, pd.name FROM parameter_definition pd "
            "JOIN entity_class ec ON pd.entity_class_id = ec.id").fetchall())
        members: dict[str, set] = {r[0]: set() for r in con.execute("SELECT name FROM parameter_value_list")}
        for name, value, typ in con.execute(
                "SELECT pvl.name, lv.value, lv.type FROM list_value lv "
                "JOIN parameter_value_list pvl ON lv.parameter_value_list_id = pvl.id").fetchall():
            members.setdefault(name, set()).add(from_database(value, typ))
    except sqlite3.Error:
        return True
    finally:
        con.close()
    if any(cls in classes and (cls, name) not in have for cls, name in definitions):
        return True
    return any(name in members and not set(wanted) <= members[name] for name, wanted in lists.items())


def _head_superseded() -> dict[tuple[str, str], list[tuple[str | None, str]]]:
    """The superseded shipped ``(default, description)`` pairs that the refresh of the current data version replaces,
    per definition.  None at 85: every database at 84 passed the 4.7.0 refreshes inside steps 83 and 84."""
    return {}


def _head_superseded_texts() -> dict[tuple[str, str], tuple[str, str]]:
    """``{(class, name): (old, new)}``: the superseded shipped descriptions that the refresh of the current data
    version replaces by text alone, whatever the default.  None at 85."""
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
    """Bring a database at the current data version to the schema of its release's step: the v85 classes, value
    list members and definitions it lacks (:func:`v85._v85_classes`, :func:`v85._v85_definitions`; an existing
    definition keeps its fields, no value is written).  Idempotent."""
    if FLEXTOOL_DB_VERSION == 85 and db.get_item("entity_class", name="node"):
        _v85_classes(db)
        _v85_definitions(db)


def _refresh_v84_release(db) -> None:
    """The 4.7.0 refresh, run on a database at 84 before step 85: the v82 definitions it lacks
    (:func:`_v82_definitions_part`; an existing definition keeps its fields), the members v83 adds to the lists it
    has (:data:`_V83_NEW_MEMBERS`), the v84 value list and definition it lacks
    (:func:`v84_branching._v84_definitions_part`) and the current description in place of a superseded shipped one
    (by text alone).  A file stamped 84 by a 4.7.0 pre-release build lacks some of them, and the walk from 84 runs
    only step 85.  Removed with the other pre-release repairs by item 308 (4.9.0).  Idempotent."""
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
