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
* Installing: ``initialize_database`` imports the shipped schema :func:`without_items` of the extensions not chosen
  and writes the list; :func:`add_extensions` (``flextool-extensions add``) writes the missing items of an extension
  into a database at the current data version (:func:`install_into`).  Data version 88 marks every extension
  installed in an upgraded database (:data:`FIRST_VERSION`); from then on the migration gates on the list
  (``db_migration.common.extension_installed``).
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
#: The data version that introduced the installed list: it marks every extension installed in an upgraded database,
#: so a database below it has every extension whatever its (absent) list says.
FIRST_VERSION = 88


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


def write_installed(db, names: Iterable[str], version: int | None = None) -> frozenset[str]:
    """Record *names* and their dependencies as installed in an open ``DatabaseMapping`` (not committed), with the
    data version they are written at (*version*, else this FlexTool's).  Only the list: the schema items are written
    by whoever installs the extension.  Returns the names added (already recorded ones are kept as they are)."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    have = read_installed(db)
    added = with_dependencies(names) - have
    for name in sorted(added):
        db.add_item("metadata", name=METADATA_PREFIX + name,
                    value=str(FLEXTOOL_DB_VERSION if version is None else version))
    return added


def read_installed_ro(con) -> frozenset[str]:
    """The installed extensions of the database open on the ``sqlite3`` connection *con* (read-only callers)."""
    return frozenset(str(name)[len(METADATA_PREFIX):] for (name,) in con.execute(
        "SELECT name FROM metadata WHERE substr(name, 1, ?) = ?", (len(METADATA_PREFIX), METADATA_PREFIX)))


# ---------------------------------------------------------------------------
# Installing: a new database and adding an extension to an existing one
# ---------------------------------------------------------------------------


class ExtensionInstallError(ValueError):
    """An extension cannot be added to this database (not at the current data version, frozen, unknown name)."""


def _definition_rows_kept(rows, items: SchemaItems):
    return [row for row in rows if (row[0], row[1]) not in items.definitions and row[0] not in items.classes]


def without_items(template: Mapping[str, Any], items: SchemaItems) -> dict[str, Any]:
    """The import sections of the shipped schema *template* without *items*: their classes (with the entities of
    those classes), definitions (with their types), value-list entries and parameter groups.  A list whose every
    entry is left out is gone."""
    out = dict(import_sections(template))
    out["entity_classes"] = [row for row in template["entity_classes"] if row[0] not in items.classes]
    out["entities"] = [row for row in template.get("entities", []) if row[0] not in items.classes]
    out["parameter_definitions"] = _definition_rows_kept(template["parameter_definitions"], items)
    out["parameter_types"] = _definition_rows_kept(template.get("parameter_types", []), items)
    out["parameter_value_lists"] = [row for row in template["parameter_value_lists"]
                                    if (row[0], row[1]) not in items.value_list_entries]
    out["parameter_groups"] = [row for row in template.get("parameter_groups", [])
                               if row[0] not in items.parameter_groups]
    return out


def only_items(template: Mapping[str, Any], items: SchemaItems) -> dict[str, list]:
    """The rows of the shipped schema *template* that are *items* (a definition with its types; the entities of a
    class), in the schema's order, for ``spinedb_api.import_data``."""
    def defs(rows):
        return [row for row in rows if (row[0], row[1]) in items.definitions]

    return {
        "entity_classes": [row for row in template["entity_classes"] if row[0] in items.classes],
        "entities": [row for row in template.get("entities", []) if row[0] in items.classes],
        "parameter_value_lists": [row for row in template["parameter_value_lists"]
                                  if (row[0], row[1]) in items.value_list_entries],
        "parameter_groups": [row for row in template.get("parameter_groups", []) if row[0] in items.parameter_groups],
        "parameter_definitions": defs(template["parameter_definitions"]),
        "parameter_types": defs(template.get("parameter_types", [])),
    }


def _present_items(db) -> SchemaItems:
    """What an open ``DatabaseMapping`` has of the schema items."""
    return SchemaItems(
        classes=frozenset(c["name"] for c in db.get_items("entity_class")),
        definitions=frozenset((d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition")),
        value_list_entries=frozenset((v["parameter_value_list_name"], v["parsed_value"])
                                     for v in db.get_items("list_value")),
        parameter_groups=frozenset(g["name"] for g in db.get_items("parameter_group")),
    )


def _missing(items: SchemaItems, present: SchemaItems) -> SchemaItems:
    return SchemaItems(classes=items.classes - present.classes,
                       definitions=items.definitions - present.definitions,
                       value_list_entries=items.value_list_entries - present.value_list_entries,
                       parameter_groups=items.parameter_groups - present.parameter_groups)


def install_into(db, names: Iterable[str]) -> frozenset[str]:
    """Add the extensions *names* (and their dependencies) to an open ``DatabaseMapping`` at the current data version
    (not committed): their classes, entities of those classes, definitions with their types, value-list entries and
    parameter groups as the shipped schema has them, each only where the database lacks it (an existing item keeps
    its fields), and the installed list.  Returns the extensions added (empty when all were installed)."""
    from spinedb_api import import_data

    have = read_installed(db)
    wanted = with_dependencies(names)
    if wanted <= have:
        return frozenset()
    before, after = uninstalled_items(have), uninstalled_items(have | wanted)
    items = SchemaItems(classes=before.classes - after.classes,
                        definitions=before.definitions - after.definitions,
                        value_list_entries=before.value_list_entries - after.value_list_entries,
                        parameter_groups=before.parameter_groups - after.parameter_groups)
    rows = only_items(_shipped(), _missing(items, _present_items(db)))
    if any(rows.values()):
        # Descriptions as the shipped rows give them (database extensions phase 1 task 3 resolves their variants
        # here and rewrites the present definitions that the new extensions change).
        _num, errors = import_data(db, **rows)
        if errors:
            raise ExtensionInstallError("Adding " + ", ".join(sorted(wanted - have)) + " failed: "
                                        + "; ".join(str(e) for e in errors))
    return write_installed(db, wanted)


def add_extensions(database: str, names: Iterable[str]) -> frozenset[str]:
    """Add the extensions *names* (and their dependencies) to the database file or URL *database* and commit.  The
    database must be at this FlexTool's data version (migrate it first) and not frozen.  Returns the extensions
    added; prints what it did."""
    from flextool.sqlite_url import sqlite_url_string
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.frozen import read_db_version_ro, read_frozen, sqlite_path_from

    names = tuple(names)
    unknown = sorted(set(names) - set(extension_names()))
    if unknown:
        raise ExtensionInstallError(f"Unknown extension {', '.join(unknown)}; FlexTool has "
                                    f"{', '.join(extension_names())}.")
    path = sqlite_path_from(database)
    if path is None or not path.is_file():
        raise ExtensionInstallError(f"No sqlite file at {database}.")
    version = read_db_version_ro(path)
    if version != FLEXTOOL_DB_VERSION:
        raise ExtensionInstallError(
            f"{path.name} is at data version {version}, this FlexTool at {FLEXTOOL_DB_VERSION}: migrate it first "
            f"(flextool-migrate-database {path}).")
    if read_frozen(path) is not None:
        raise ExtensionInstallError(f"{path.name} is frozen: add extensions to a migrated copy "
                                    "(flextool-migrate-database --copy-to).")
    with open_database_mapping(sqlite_url_string(path)) as db:
        added = install_into(db, names)
        if added:
            db.commit_session("Added extensions " + ", ".join(sorted(added)))
    if added:
        print(f"Added to {path.name}: {', '.join(sorted(added))}.")
    else:
        print(f"{path.name} already has {', '.join(sorted(names))}.")
    return added


# ---------------------------------------------------------------------------
# The command-line selection of a new database
# ---------------------------------------------------------------------------


def add_selection_arguments(parser) -> None:
    """The extension choice of a command that creates a new database: every extension unless ``--core-only`` or
    ``--extensions NAME...`` (an ``argparse`` parser)."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--core-only", action="store_true",
                       help="Create the database without extensions (add them later with flextool-extensions add).")
    group.add_argument("--extensions", nargs="+", metavar="NAME", choices=extension_names(),
                       help="Create the database with these extensions (and the ones they need) only; default: "
                            f"every extension ({', '.join(extension_names())}).")


def selection_from_args(args) -> tuple[str, ...] | None:
    """The selection of :func:`add_selection_arguments`: ``None`` (every extension), ``()`` or the names."""
    if args.core_only:
        return ()
    return tuple(args.extensions) if args.extensions else None
