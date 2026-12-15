"""Database extensions: named parts of the schema a database carries only when it uses them.

An extension is a set of entity classes, parameter definitions and value-list entries.  Every schema item belongs
to core or to exactly one extension (its *tag*); an extension may depend on others, and installing it installs
them.  A database without an extension runs as a full database in which that extension's parameters are unset: the
engine readers fall back to the shipped schema for a class or definition the database lacks
(``engine/input/_spinedb_reader.py``, ``engine/input/_db_reader.parameter_definition_default``).

* :data:`EXTENSIONS` holds the rules.  ``sync_master_json_template`` expands them into the ``extensions`` section of
  ``schemas/spinedb_schema.json`` (:func:`tag_section`): the registry and one row per tagged item (class,
  definition, value-list entry, parameter group).  The section
  lives only in FlexTool's schema; :func:`import_sections` drops it before a template is imported into a database.
* The installed extensions of a database are metadata items ``flextool_extension:<name>`` (value: the data version
  they were written at), like the behaviour-change markers: :func:`read_installed`, :func:`write_installed`.
"""
from __future__ import annotations

import fnmatch
import functools
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

#: The top-level key of the extension section in ``schemas/spinedb_schema.json``.
SCHEMA_KEY = "extensions"
#: The metadata name prefix of an installed extension.
METADATA_PREFIX = "flextool_extension:"


@dataclass(frozen=True)
class Extension:
    """One extension and the rules that tag its schema items.

    ``classes`` tags those entity classes, every definition on them and every relationship class that has one of
    them as a dimension (with its definitions).  ``definition_patterns`` tags the definitions whose name matches a
    pattern (``fnmatch``) on any class; ``value_lists`` every entry of those lists; ``value_list_entries`` single
    ``(list, value)`` entries of a list that is otherwise core.  A parameter group whose definitions all belong
    to one extension belongs to it."""
    name: str
    title: str
    depends_on: tuple[str, ...] = ()
    classes: tuple[str, ...] = ()
    definition_patterns: tuple[str, ...] = ()
    value_lists: tuple[str, ...] = ()
    value_list_entries: tuple[tuple[str, str], ...] = ()


EXTENSIONS: tuple[Extension, ...] = (
    Extension(
        name="user_constraints",
        title="User constraints",
        classes=("constraint",),
        definition_patterns=("constraint_*_coeff",),
        value_lists=("constraint_period_methods", "senses"),
    ),
)


class ExtensionTagError(ValueError):
    """A schema item matched the rules of two extensions, or a rule names an item the schema lacks."""


# ---------------------------------------------------------------------------
# Tagging the shipped schema (sync_master_json_template)
# ---------------------------------------------------------------------------


def _set_tag(tags: dict, key, ext: str, what: str) -> None:
    old = tags.get(key)
    if old is not None and old != ext:
        raise ExtensionTagError(f"{what} {key!r} is tagged both {old!r} and {ext!r}; a schema item belongs to one "
                                "extension")
    tags[key] = ext


def tag_section(schema: Mapping[str, Any], extensions: Iterable[Extension] = EXTENSIONS) -> dict[str, list]:
    """The ``extensions`` section of *schema* (the import sections of a ``spinedb_schema.json``) under the rules of
    *extensions*: the registry and the expanded tag of every tagged class, definition, value-list entry and
    parameter group (one whose definitions all have the same tag), sorted.  Raises :class:`ExtensionTagError` for
    an item with two tags, a rule that names a class, list or entry the schema lacks or a pattern that matches no
    definition, an unknown dependency or a dependency cycle."""
    extensions = tuple(extensions)
    names = {e.name for e in extensions}
    for ext in extensions:
        unknown = set(ext.depends_on) - names
        if unknown:
            raise ExtensionTagError(f"extension {ext.name!r} depends on unknown {sorted(unknown)}")
    _closure({e.name: e.depends_on for e in extensions}, names)  # rejects cycles

    class_dims = {row[0]: tuple(row[1] or ()) for row in schema["entity_classes"]}
    list_entries: dict[str, list[str]] = {}
    for name, value in schema["parameter_value_lists"]:
        list_entries.setdefault(name, []).append(value)

    class_tags: dict[str, str] = {}
    for ext in extensions:
        for cls in ext.classes:
            if cls not in class_dims:
                raise ExtensionTagError(f"extension {ext.name!r} names class {cls!r}, not in the schema")
            _set_tag(class_tags, cls, ext.name, "class")
    changed = True
    while changed:  # a relationship class of relationship classes takes the tag through any depth
        changed = False
        for cls, dims in class_dims.items():
            for dim in dims:
                if dim in class_tags and class_tags.get(cls) != class_tags[dim]:
                    _set_tag(class_tags, cls, class_tags[dim], "class")
                    changed = True

    definition_tags: dict[tuple[str, str], str] = {}
    matched: set[tuple[str, str]] = set()
    for row in schema["parameter_definitions"]:
        key = (row[0], row[1])
        if row[0] in class_tags:
            _set_tag(definition_tags, key, class_tags[row[0]], "definition")
        for ext in extensions:
            for pattern in ext.definition_patterns:
                if fnmatch.fnmatchcase(row[1], pattern):
                    _set_tag(definition_tags, key, ext.name, "definition")
                    matched.add((ext.name, pattern))
    for ext in extensions:
        for pattern in ext.definition_patterns:
            if (ext.name, pattern) not in matched:
                raise ExtensionTagError(f"extension {ext.name!r}: pattern {pattern!r} matches no definition")

    # A parameter group whose definitions all belong to one extension belongs to it.
    group_tags: dict[str, set[str | None]] = {}
    for row in schema["parameter_definitions"]:
        if len(row) > 5 and row[5]:
            group_tags.setdefault(row[5], set()).add(definition_tags.get((row[0], row[1])))
    groups = {name: next(iter(tags)) for name, tags in group_tags.items() if len(tags) == 1 and None not in tags}

    entry_tags: dict[tuple[str, str], str] = {}
    for ext in extensions:
        for name in ext.value_lists:
            if name not in list_entries:
                raise ExtensionTagError(f"extension {ext.name!r} names value list {name!r}, not in the schema")
            for value in list_entries[name]:
                _set_tag(entry_tags, (name, value), ext.name, "value-list entry")
        for name, value in ext.value_list_entries:
            if value not in list_entries.get(name, ()):
                raise ExtensionTagError(f"extension {ext.name!r} names value-list entry {name}.{value}, not in the "
                                        "schema")
            _set_tag(entry_tags, (name, value), ext.name, "value-list entry")

    return {
        "registry": [[e.name, e.title, sorted(e.depends_on)] for e in sorted(extensions, key=lambda e: e.name)],
        "entity_classes": [[cls, ext] for cls, ext in sorted(class_tags.items())],
        "parameter_definitions": [[cls, name, ext] for (cls, name), ext in sorted(definition_tags.items())],
        "parameter_value_lists": [[lst, value, ext] for (lst, value), ext in sorted(entry_tags.items())],
        "parameter_groups": [[name, ext] for name, ext in sorted(groups.items())],
    }


def import_sections(template: Mapping[str, Any]) -> dict[str, Any]:
    """*template* without the ``extensions`` section, for ``spinedb_api.import_data``: the tags never go into a
    database."""
    return {key: value for key, value in template.items() if key != SCHEMA_KEY}


# ---------------------------------------------------------------------------
# The shipped schema
# ---------------------------------------------------------------------------


@functools.cache
def _shipped() -> dict[str, Any]:
    from flextool._resources import package_data_path

    with open(package_data_path("schemas/spinedb_schema.json"), encoding="utf-8") as f:
        return json.load(f)


@dataclass(frozen=True)
class ShippedTags:
    """The extension section of the shipped schema."""
    dependencies: dict[str, tuple[str, ...]]
    titles: dict[str, str]
    classes: dict[str, str]
    definitions: dict[tuple[str, str], str]
    value_list_entries: dict[tuple[str, str], str]
    parameter_groups: dict[str, str]


@functools.cache
def shipped_tags() -> ShippedTags:
    section = _shipped().get(SCHEMA_KEY) or {}
    return ShippedTags(
        dependencies={name: tuple(deps) for name, _title, deps in section.get("registry", [])},
        titles={name: title for name, title, _deps in section.get("registry", [])},
        classes={cls: ext for cls, ext in section.get("entity_classes", [])},
        definitions={(cls, name): ext for cls, name, ext in section.get("parameter_definitions", [])},
        value_list_entries={(lst, value): ext for lst, value, ext in section.get("parameter_value_lists", [])},
        parameter_groups={name: ext for name, ext in section.get("parameter_groups", [])},
    )


def extension_names() -> tuple[str, ...]:
    """Every extension of the shipped schema, sorted."""
    return tuple(sorted(shipped_tags().dependencies))


def _closure(dependencies: Mapping[str, Iterable[str]], names: Iterable[str]) -> frozenset[str]:
    out: set[str] = set()

    def visit(name: str, path: tuple[str, ...]) -> None:
        if name in path:
            raise ExtensionTagError(f"extension dependency cycle: {' -> '.join(path + (name,))}")
        if name in out:
            return
        if name not in dependencies:
            raise ExtensionTagError(f"unknown extension {name!r}")
        for dep in dependencies[name]:
            visit(dep, path + (name,))
        out.add(name)

    for name in names:
        visit(name, ())
    return frozenset(out)


def with_dependencies(names: Iterable[str], dependencies: Mapping[str, Iterable[str]] | None = None
                      ) -> frozenset[str]:
    """*names* and every extension they depend on, directly or not (the shipped registry unless *dependencies*
    is given).  An unknown name raises :class:`ExtensionTagError`."""
    return _closure(shipped_tags().dependencies if dependencies is None else dependencies, names)


@dataclass(frozen=True)
class SchemaItems:
    """Entity classes, parameter definitions ``(class, name)``, value-list entries ``(list, value)`` and parameter
    groups."""
    classes: frozenset[str]
    definitions: frozenset[tuple[str, str]]
    value_list_entries: frozenset[tuple[str, str]]
    parameter_groups: frozenset[str]


def uninstalled_items(installed: Iterable[str]) -> SchemaItems:
    """The shipped schema items a database with the extensions *installed* does not have: those tagged with an
    extension outside *installed*."""
    have = set(installed)
    tags = shipped_tags()
    return SchemaItems(
        classes=frozenset(c for c, ext in tags.classes.items() if ext not in have),
        definitions=frozenset(d for d, ext in tags.definitions.items() if ext not in have),
        value_list_entries=frozenset(e for e, ext in tags.value_list_entries.items() if ext not in have),
        parameter_groups=frozenset(g for g, ext in tags.parameter_groups.items() if ext not in have),
    )


@functools.cache
def _shipped_definitions() -> dict[tuple[str, str], Any]:
    return {(row[0], row[1]): row[2] for row in _shipped()["parameter_definitions"]}


@functools.cache
def _shipped_classes() -> dict[str, tuple[str, ...]]:
    return {row[0]: tuple(row[1] or ()) for row in _shipped()["entity_classes"]}


def shipped_definitions() -> tuple[tuple[str, str], ...]:
    """``(class, name)`` of every parameter definition of the shipped schema."""
    return tuple(_shipped_definitions())


def shipped_classes() -> dict[str, tuple[str, ...]]:
    """``{class: dimension classes}`` of the shipped schema (``()`` for a 0-dimensional class)."""
    return dict(_shipped_classes())


def shipped_definition_default(entity_class: str, parameter: str) -> Any:
    """The parsed default of a definition in the shipped schema (as ``spinedb_api.from_database`` gives it from a
    database built from that schema); ``None`` when it has none or the schema lacks the definition."""
    raw = _shipped_definitions().get((entity_class, parameter))
    if raw is None:
        return None
    from spinedb_api import from_database, to_database

    return from_database(*to_database(raw))


# ---------------------------------------------------------------------------
# The installed list of a database
# ---------------------------------------------------------------------------


def read_installed(db) -> frozenset[str]:
    """The extensions an open ``DatabaseMapping`` records as installed (its ``flextool_extension:*`` metadata)."""
    return frozenset(str(md["name"])[len(METADATA_PREFIX):] for md in db.get_items("metadata")
                     if str(md["name"]).startswith(METADATA_PREFIX))


def write_installed(db, names: Iterable[str]) -> frozenset[str]:
    """Record *names* and their dependencies as installed in an open ``DatabaseMapping`` (not committed).  Only the
    list: the schema items are written by whoever installs the extension.  Returns the names added (already
    recorded ones are kept as they are)."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    have = read_installed(db)
    added = with_dependencies(names) - have
    for name in sorted(added):
        db.add_item("metadata", name=METADATA_PREFIX + name, value=str(FLEXTOOL_DB_VERSION))
    return added
