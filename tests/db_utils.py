"""The databases of the tests: built from a fixture, the shipped schema or rows (:func:`new_db`), and the fixtures.

A test of a small model starts from ``tests.engine._unit_db.make_db`` (a fixture and one override alternative) or, for
a model of its own, from :func:`new_db`.  Neither loads the engine.

Developer workflow
------------------
Edit the Spine DB in Spine Toolbox, then commit changes to git:

    python test/db_utils.py export test/tests.sqlite test/fixtures/tests.json

To (re-)create the SQLite DB from the JSON fixture (e.g. after pulling changes):

    python test/db_utils.py import test/fixtures/tests.json test/tests.sqlite

The SQLite DB is NOT committed to git. The JSON fixture is.
The fixture ``fixture_db`` of ``tests/conftest.py`` builds the databases that several tests share.
"""
from __future__ import annotations

import base64
import datetime
import functools
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
from spinedb_api import Array, Map, export_data, from_database, import_data, to_database

# The fixtures' [base64, type] value packing lives with the schema-section
# generator so that tools in the package need not import from ``tests``.
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.fixture_schema import pack_value as _pack_value
from flextool.update_flextool.fixture_schema import unpack_value as _unpack_value
from flextool.update_flextool.fixture_schema import dump_fixture_json
from flextool.update_flextool.db_handle import open_database_mapping

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def db_to_json(db_path: Path, json_path: Path) -> None:
    """Export a Spine SQLite DB to a JSON file for version control."""
    # ``.as_posix()`` — SQLite URLs need forward slashes; a Windows backslash
    # path (``C:\...``) mangles to an invalid ``/C:\...`` when the URL is
    # resolved back to a filesystem path. No-op on POSIX. (cf.
    # cmd_open_results_db._sqlite_url, which already does this.)
    url = f"sqlite:///{db_path.resolve().as_posix()}"
    with open_database_mapping(url) as db_map:
        data = export_data(db_map, parse_value=_pack_value)
    dump_fixture_json(data, json_path)
    print(f"Exported {len(data.get('parameter_values', []))} parameter values -> {json_path}")


def json_to_db(json_path: Path, db_path: Path) -> str:
    """Import a JSON fixture into a new SQLite DB. Returns the sqlite:/// URL."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    # ``.as_posix()`` — SQLite URLs need forward slashes; a Windows backslash
    # path (``C:\...``) mangles to an invalid ``/C:\...`` when the URL is
    # resolved back to a filesystem path. No-op on POSIX. (cf.
    # cmd_open_results_db._sqlite_url, which already does this.)
    url = f"sqlite:///{db_path.resolve().as_posix()}"
    with open_database_mapping(url, create=True) as db_map:
        count, errors = import_data(db_map, unparse_value=_unpack_value, **data)
        if errors:
            raise RuntimeError(f"Import errors: {errors[:5]}")
        db_map.commit_session("Import test fixture")
    print(f"Imported {count} items -> {db_path}")
    return url


def b64(value, kind: str | None = None) -> list:
    """*value* as the fixtures pack it, ``[base64, type]``.  Without *kind* the type is read from the value: a text, a
    yes / no, a number (stored as a float), a list of texts (an array), a dict (an array with ``value_type``, else a
    map); a null has none."""
    if kind is None and value is not None:
        if isinstance(value, list | tuple):
            value = {"value_type": "str", "data": list(value)}
        if isinstance(value, dict):
            kind = "array" if "value_type" in value else "map"
        elif isinstance(value, bool | str):
            kind = "bool" if isinstance(value, bool) else "str"
        else:
            value, kind = float(value), "float"
    return [base64.b64encode(json.dumps(value).encode()).decode("ascii"), kind]


def b64_map(values: dict, index_name: str | None = "period") -> list:
    """The packed one-level map *values* (``index_name=None``: no name is written, Spine's silent ``x``)."""
    named = {} if index_name is None else {"index_name": index_name}
    return b64({"index_type": "str", **named, "data": [[k, v] for k, v in values.items()]}, "map")


def named_apart(suffix: str, entities: list, values: list, *, names: tuple[str, ...] = ()) -> tuple[list, list]:
    """The rows ``[class, entity, …]`` and ``[class, entity, parameter, packed value]`` with *suffix* on every name that
    *entities* add, or on *names*, wherever it stands: several cases of one small system fit into one model this way.  Each
    of *names* must stand in a row: a name written wrongly would leave its entity shared by the cases."""
    own = set(names) or {row[1] for row in entities if isinstance(row[1], str)}
    in_rows = {n for row in (*entities, *values) for n in ([row[1]] if isinstance(row[1], str) else row[1])}
    if own - in_rows:
        raise ValueError(f"no row has the name(s) {', '.join(sorted(own - in_rows))}")

    def name(x):
        return [name(y) for y in x] if isinstance(x, list | tuple) else f"{x}{suffix}" if x in own else x

    def value(param: str, packed):
        if not (param.startswith("constraint_") and param.endswith("_coeff")):
            return packed
        table = json.loads(base64.b64decode(packed[0]))         # a map keyed by constraint names
        return b64({**table, "data": [[name(k), v] for k, v in table["data"]]}, "map")

    return [[cls, name(e), *rest] for cls, e, *rest in entities], [
        [cls, name(e), param, v if isinstance(v, bool) else value(param, v), *rest] for cls, e, param, v, *rest in values]


def scenario_chain(fixture: Path, scenario: str) -> list[str]:
    """The alternatives of *scenario* in the fixture JSON, in their order (the lowest rank first)."""
    after = {alternative: following for name, alternative, following
             in json.loads(fixture.read_text(encoding="utf-8"))["scenario_alternatives"] if name == scenario}
    chain = [next(alternative for alternative in after if alternative not in after.values())]
    while after[chain[-1]] is not None:
        chain.append(after[chain[-1]])
    return chain


def new_db(path: Path | str, source: Path | dict | None = None, **rows) -> str:
    """A new database *path* at the current version; returns its URL.  It holds the shipped schema or, with *source*, a
    fixture (its JSON file, or its data), and on top the *rows*: the sections of ``spinedb_api.import_data``, their
    values packed (:func:`b64`) or plain.

    The schema and the committed fixtures are built once per process and copied from then on."""
    path = Path(path)
    if isinstance(source, Path) and source.resolve().parent != FIXTURES:
        source = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(source, dict):
        _write_db(path, source)
    else:
        path.write_bytes(_built(None if source is None else source.resolve()))
    url = _url(path)
    if rows and not _insert(path, rows):
        with open_database_mapping(url) as db:
            _import(db, rows)
    return url


def _url(path: Path) -> str:
    return f"sqlite:///{path.resolve().as_posix()}"


@functools.lru_cache(maxsize=None)
def _built(fixture: Path | None) -> bytes:
    """The database file of the shipped schema, or of the committed *fixture*."""
    from flextool._resources import package_data_path
    from flextool.update_flextool.initialize_database import initialize_database

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "base.sqlite"
        if fixture is None:
            initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path), verbose=False)
        else:
            _write_db(path, json.loads(fixture.read_text(encoding="utf-8")))
        return path.read_bytes()


def _write_db(path: Path, data: dict) -> None:
    from flextool.update_flextool.db_migration import migrate_database

    with open_database_mapping(_url(path), create=True) as db:
        _import(db, data)
    migrate_database(_url(path))


def _stored(value) -> tuple[bytes, str | None]:
    return _unpack_value(value) if isinstance(value, list) else to_database(value)


def _import(db, rows: dict) -> None:
    _count, errors = import_data(db, unparse_value=_stored, **rows)
    if errors:
        raise RuntimeError(f"Import errors: {errors[:5]}")
    db.commit_session("Import test data")


class _LeftToSpine(Exception):
    """Rows that :func:`_insert` does not write."""


#: The sections that :func:`_insert` writes.
_INSERTED = {"alternatives", "scenarios", "scenario_alternatives", "entities", "entity_alternatives", "parameter_values"}


def _insert(path: Path, rows: dict) -> bool:
    """Write the *rows* that add a model to the database *path* straight into its tables, as ``import_data`` would (``tests/test_db_utils.py`` compares the
    tables): it reads the whole database first, which is half the time of a small run.  False, and nothing written, where there is more to do than to add rows: other
    sections, an entity with a description or a value that is there already, an unknown name, a value that is not in the list of its parameter.
    Spine then does it, or says what is wrong."""
    if any(rows[section] and section not in _INSERTED for section in rows):
        return False
    connection = sqlite3.connect(path)
    try:
        with connection:                    # one transaction, taken back by an exception
            _insert_rows(connection, rows)
    except (_LeftToSpine, sqlite3.IntegrityError):
        return False
    finally:
        connection.close()
    return True


def _insert_rows(connection: sqlite3.Connection, rows: dict) -> None:
    def ids(query: str) -> dict:
        return {key[0] if len(key) == 1 else tuple(key): id_ for id_, *key in connection.execute(query)}

    def known(table: dict, key):
        if key not in table:
            raise _LeftToSpine(key)
        return table[key]

    def add(table: str, **values) -> int:
        return connection.execute(f'INSERT INTO "{table}" ({", ".join(values)}) VALUES ({", ".join("?" * len(values))})', list(values.values())).lastrowid

    def byname(name) -> tuple[str, ...]:
        return (name,) if isinstance(name, str) else tuple(name)

    commit = add("commit", comment="Import test data", date=f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M:%S.%f}", user="anon")
    alternatives, scenarios = ids("SELECT id, name FROM alternative"), {}
    for name, *rest in ([row] if isinstance(row, str) else row for row in rows.get("alternatives", ())):
        alternatives[name] = add("alternative", name=name, description=rest[0] if rest else None, commit_id=commit)
    for name, *rest in ([row] if isinstance(row, str) else row for row in rows.get("scenarios", ())):
        scenarios[name] = add("scenario", name=name, active=bool(rest and rest[0]), description=rest[1] if len(rest) > 1 else None, commit_id=commit)
    following: dict[str, dict] = {}
    for scenario, alternative, *rest in rows.get("scenario_alternatives", ()):
        following.setdefault(scenario, {})[alternative] = rest[0] if rest else None
    for scenario, chain in following.items():
        # Written from the first on: each row but the last names the one after it.
        if list(chain.values()) != [*list(chain)[1:], None]:
            raise _LeftToSpine(scenario)
        for rank, alternative in enumerate(chain, 1):
            add("scenario_alternative", scenario_id=known(scenarios, scenario), alternative_id=known(alternatives, alternative), rank=rank, commit_id=commit)

    classes = ids("SELECT id, name FROM entity_class")
    dimensions: dict[int, list[int]] = {}
    for cls, dimension in connection.execute("SELECT entity_class_id, dimension_id FROM entity_class_dimension ORDER BY entity_class_id, position"):
        dimensions.setdefault(cls, []).append(dimension)
    entities = ids("SELECT id, class_id, name FROM entity")
    elements: dict[tuple, int] = {}
    parts: dict[int, list[int]] = {}
    for entity, cls, element in connection.execute("SELECT entity_id, entity_class_id, element_id FROM entity_element ORDER BY entity_id, position"):
        parts.setdefault((entity, cls), []).append(element)
    elements = {(cls, *of): entity for (entity, cls), of in parts.items()}

    def entity_key(cls: str, name) -> tuple:
        """The key of the entity in *elements*, or (without dimensions) in *entities*."""
        class_id, name = known(classes, cls), byname(name)
        of = dimensions.get(class_id)
        if of is None and len(name) == 1:
            return (class_id, *name)
        if of is None or len(of) != len(name):
            raise _LeftToSpine(name)
        return (class_id, *(known(entities, (dimension, part)) for dimension, part in zip(of, name)))

    def entity_id(cls: str, name) -> int:
        key = entity_key(cls, name)
        return known(elements if key[0] in dimensions else entities, key)

    for cls, name, *rest in sorted(rows.get("entities", ()), key=lambda row: 0 if isinstance(row[1], str) else len(row[1])):
        if any(x is not None for x in rest):
            raise _LeftToSpine(name)
        key = entity_key(cls, name)
        table = elements if key[0] in dimensions else entities
        if key in table:
            continue
        if (key[0], full := "__".join(byname(name))) in entities:
            raise _LeftToSpine(name)
        entities[key[0], full] = table[key] = entity = add("entity", class_id=key[0], name=full, commit_id=commit)
        for position, (element, dimension) in enumerate(zip(key[1:], dimensions.get(key[0], ()))):
            add("entity_element", entity_id=entity, entity_class_id=key[0], element_id=element, dimension_id=dimension, position=position)
    for cls, name, alternative, active in rows.get("entity_alternatives", ()):
        add("entity_alternative", entity_id=entity_id(cls, name), alternative_id=known(alternatives, alternative), active=bool(active), commit_id=commit)

    definitions = ids("SELECT id, entity_class_id, name FROM parameter_definition")
    lists = dict(connection.execute("SELECT id, parameter_value_list_id FROM parameter_definition WHERE parameter_value_list_id IS NOT NULL"))
    listed = ids("SELECT id, parameter_value_list_id, type, value FROM list_value")
    for cls, name, parameter, value, *rest in rows.get("parameter_values", ()):
        definition = known(definitions, (known(classes, cls), parameter))
        stored, type_ = _stored(value)
        if definition in lists and type_ is not None:
            stored, type_ = str(known(listed, (lists[definition], type_, stored))).encode(), "list_value_ref"
        add("parameter_value", parameter_definition_id=definition, entity_id=entity_id(cls, name), entity_class_id=classes[cls], type=type_, value=stored,
            alternative_id=known(alternatives, rest[0] if rest else "Base"), commit_id=commit)


def add_class(db, name: str) -> None:
    """Add the class *name*, active by default as in the shipped schema, to the open mapping *db* of a database that a
    test builds without that schema.  The class ``model`` comes with the current data version, which every reader
    asks for."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.shipped_schema import shipped_schema

    shipped = shipped_schema().classes.get(name)
    db.add_or_update_entity_class(name=name, active_by_default=shipped is None or shipped.active_by_default)
    if name == "model":
        version, type_ = to_database(float(FLEXTOOL_DB_VERSION))
        db.add_parameter_definition(entity_class_name="model", name="version", default_value=version, default_type=type_)


def stored_values(url: str) -> dict:
    """``{(class, byname, parameter, alternative): value}`` of the database, as Spine reads them."""
    with open_database_mapping(url) as db:
        return {(v["entity_class_name"], tuple(v["entity_byname"]), v["parameter_definition_name"],
                 v["alternative_name"]): from_database(v["value"], v["type"]) for v in db.get_items("parameter_value")}


def database_rows(path: Path | str) -> dict[str, dict | list]:
    """All rows of the database file *path* by name, the values as they are stored, to compare two databases: without
    ids and commits, a scenario as its alternatives in order (the ranks themselves left out)."""
    connection = sqlite3.connect(path)
    try:
        def rows(query: str) -> list[tuple]:
            return connection.execute(query).fetchall()

        def in_order(query: str) -> dict:
            out: dict = {}
            for owner, name in rows(query):
                out[owner] = (*out.get(owner, ()), name)
            return out

        classes = dict(rows("SELECT id, name FROM entity_class"))
        dimensions = in_order("SELECT entity_class_id, dimension_id FROM entity_class_dimension ORDER BY entity_class_id, position")
        elements = in_order("SELECT p.entity_id, e.name FROM entity_element p JOIN entity e ON e.id = p.element_id ORDER BY p.entity_id, p.position")
        entities = {id_: (classes[cls], elements.get(id_, (name,))) for id_, cls, name in rows("SELECT id, class_id, name FROM entity")}
        alternatives = dict(rows("SELECT id, name FROM alternative"))
        stack = in_order("SELECT s.scenario_id, a.name FROM scenario_alternative s JOIN alternative a ON a.id = s.alternative_id ORDER BY s.scenario_id, s.rank")
        lists = dict(rows("SELECT id, name FROM parameter_value_list"))
        members = {id_: (type_, value) for id_, type_, value in rows("SELECT id, type, value FROM list_value")}
        parameters = {id_: (classes[cls], name) for id_, cls, name in rows("SELECT id, entity_class_id, name FROM parameter_definition")}

        def stored(type_: str | None, value: bytes | None) -> tuple:
            return members[int(value)] if type_ == "list_value_ref" else (type_, value)

        return {
            "classes": {name: tuple(classes[of] for of in dimensions.get(id_, ())) for id_, name in classes.items()},
            "definitions": {parameters[id_]: (lists.get(list_), *stored(type_, value), text) for id_, list_, type_, value, text in rows(
                "SELECT id, parameter_value_list_id, default_type, default_value, description FROM parameter_definition")},
            "types": sorted((*parameters[id_], type_, rank) for id_, type_, rank in rows("SELECT parameter_definition_id, type, rank FROM parameter_type")),
            "list members": sorted((lists[id_], value) for id_, value in rows("SELECT parameter_value_list_id, value FROM list_value")),
            "alternatives": dict(rows("SELECT name, description FROM alternative")),
            "scenarios": {name: (text, stack.get(id_, ())) for id_, name, text in rows("SELECT id, name, description FROM scenario")},
            "entities": {entities[id_]: (name, text) for id_, name, text in rows("SELECT id, name, description FROM entity")},
            "locations": {entities[id_]: tuple(at) for id_, *at in rows("SELECT entity_id, lat, lon, alt, shape_name, shape_blob FROM entity_location")},
            "activity": {(*entities[id_], alternatives[alternative]): bool(active)
                         for id_, alternative, active in rows("SELECT entity_id, alternative_id, active FROM entity_alternative")},
            "values": {(*entities[id_], parameters[parameter][1], alternatives[alternative]): stored(type_, value)
                       for id_, parameter, alternative, type_, value in rows(
                           "SELECT entity_id, parameter_definition_id, alternative_id, type, value FROM parameter_value")},
            "metadata": sorted(rows("SELECT name, value FROM metadata")),
        }
    finally:
        connection.close()


def plain(value):
    """A value to compare, with its index names (a ladder and a map with the same numbers differ only there): a map as
    ``(index name, ((index, value), ...))``, an array as ``("array", (value, ...))``."""
    if isinstance(value, Map):
        return value.index_name, tuple((str(i), plain(v)) for i, v in zip(value.indexes, value.values))
    return ("array", tuple(plain(v) for v in value.values)) if isinstance(value, Array) else value


def round_trip(url: str, folder: Path, *, include_advanced: bool = True) -> str:
    """The database written to the workbook ``folder/book.xlsx`` and read into a new one; returns the new one's URL."""
    from flextool.export_to_tabular.export_to_excel import export_to_excel

    export_to_excel(url, str(folder / "book.xlsx"), include_advanced=include_advanced, verbose=False)
    return db_of_workbook(folder / "book.xlsx", folder / "back.sqlite")


def db_of_workbook(xlsx: Path, path: Path) -> str:
    """A new database *path* with the content of the workbook, as the window imports it; returns its URL."""
    from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
    from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db

    url = new_db(path)
    write_sheet_data_to_db(read_self_describing_excel(str(xlsx), skip_sheets={"navigate", "version"}), url,
                           purge_first=True, keep_entities=True)
    return url


def names_before_v85() -> dict[tuple[str, str], tuple[str, str]]:
    """``{(class, name) at data version 85: (class, name) before it}`` of the definitions the v85 step moved from
    ``node`` / ``node__profile`` to ``storage`` / ``storage__profile`` (renamed or not)."""
    from flextool.update_flextool.db_migration.common import _DEFINITION_RENAMES

    return {(new_cls, new): (old_cls, old) for version, old_cls, old, new_cls, new in _DEFINITION_RENAMES
            if version == 85}


def name_at_v85(key: tuple[str, str]) -> tuple[str, str]:
    """The ``(class, name)`` at data version 85 of the definition *key* (its name before 85): the ``storage`` /
    ``storage__profile`` one where v85 moved it (:func:`names_before_v85`), else *key*."""
    return {old: new for new, old in names_before_v85().items()}.get(key, key)


def name_now(key: tuple[str, str], since: int = 85, up_to: int = FLEXTOOL_DB_VERSION) -> tuple[str, str]:
    """The ``(class, name)`` at data version *up_to* (the current one) of the definition *key*, as the steps from *since*
    on rename it (``common._DEFINITION_RENAMES`` in order: v85 moves it to ``storage``, v86 renames
    ``storage_nested_fix_method`` and ``fix_storage_periods``, v90 the CO2 limits)."""
    from flextool.update_flextool.db_migration.common import _DEFINITION_RENAMES

    for version, old_cls, old, new_cls, new in _DEFINITION_RENAMES:
        if since <= version <= up_to and (old_cls, old) == key:
            key = (new_cls, new)
    return key


def name_before_v90(key: tuple[str, str]) -> tuple[str, str]:
    """The ``(class, name)`` at data version 89 of the definition *key* (its name now)."""
    from flextool.update_flextool.db_migration.v90_names import V90_RENAMES

    return {(cls, new): (cls, old) for cls, old, new in V90_RENAMES}.get(key, key)


def as_v85_writes(key: tuple[str, str], text: str | None) -> str | None:
    """*text* of the definition *key* (its name before v85) as the v85 step writes it: moved to ``storage``
    (``v85._moved_text``: "the node's storage capacity" is "the storage capacity"), then the parts of
    ``V85_TEXT_EDITS`` of its name at 85 replaced (``v85.v85_edited_text``: e.g. a storage text that named the unit's
    ``invest_cost``).  The shipped text is this one."""
    from flextool.update_flextool.db_migration.v85 import _moved_text, v85_edited_text

    if text is None:
        return None
    if key in set(names_before_v85().values()):
        text = _moved_text(text)
    return v85_edited_text(name_at_v85(key), text)


def as_written_now(key: tuple[str, str], text: str | None) -> str | None:
    """*text* of the definition *key* (its name before v85) as the steps from 85 on write it: :func:`as_v85_writes`,
    then the v86 and v87 text edits of its name there (:func:`name_now`; ``common.edited_text``, which keeps the rest
    of an edited text), then the v87 layout (``v87_layout.V87_DESCRIPTION_LAYOUT``: the laid-out text in place of
    exactly its old one), then the v88 texts (``v88_separate_dispatch.TEXTS``, the members it removes left out: in
    place of exactly the old text, in a database with every extension), then the v90 texts of its new name
    (``v90_names.V90_NAME_TEXTS``), then the v91 texts (``v91.V91_TEXTS``)."""
    from flextool.update_flextool.db_migration import v86, v87
    from flextool.update_flextool.db_migration.v88_separate_dispatch import TEXTS
    from flextool.update_flextool.extensions import resolve_description
    from flextool.update_flextool.db_migration.common import edited_text
    from flextool.update_flextool.db_migration.v87_layout import V87_DESCRIPTION_LAYOUT
    from flextool.update_flextool.db_migration.v90_names import V90_NAME_TEXTS
    from flextool.update_flextool.db_migration.v91 import V91_TEXTS

    text, then = as_v85_writes(key, text), name_now(key, up_to=89)
    if text is None:
        return None
    edits = {**v86._v86_lifetime_text_edits(), **v86._V86_STORAGE_TEXT_EDITS, **v86._V86_CO2_TEXT_EDITS}
    text = edited_text(edits.get(then, ()), text)
    text = edited_text(v87._V87_COMMODITY_PRICE_TEXT_EDITS.get(then, ()), text)
    old, laid_out = V87_DESCRIPTION_LAYOUT.get(then, (None, None))
    text = laid_out if text == old else text
    old, new = TEXTS.get(then, (None, None))
    text = resolve_description(new) if old is not None and text == resolve_description(old) else text
    old, new = V90_NAME_TEXTS.get(name_now(key), (None, None))
    text = new if text == old else text
    old, new = V91_TEXTS.get(name_now(key), (None, None))
    return resolve_description(new) if old is not None and text == resolve_description(old) else text


def without_built_in_storages(data: dict) -> dict:
    """The fixture data *data* (the JSON import form) without its built-in storages (a storage without a
    ``node_is_the_storage`` value) and every entity, entity alternative and value that names one: what a database
    before data version 85, which cannot hold them, becomes after the v85 migration.  A new dict."""
    import copy

    data = copy.deepcopy(data)
    nits = b64("node_is_the_storage")[0]
    node_storages = {pv[1] for pv in data["parameter_values"]
                     if pv[0] == "storage" and pv[2] == "storage_method" and pv[3][0] == nits}
    built_in = {e[1] for e in data["entities"] if e[0] == "storage"} - node_storages

    def names_built_in(name) -> bool:
        return bool(built_in.intersection([name] if isinstance(name, str) else name))
    data["entities"] = [e for e in data["entities"] if not names_built_in(e[1])]
    data["entity_alternatives"] = [ea for ea in data["entity_alternatives"] if not names_built_in(ea[1])]
    data["parameter_values"] = [pv for pv in data["parameter_values"] if not names_built_in(pv[1])]
    return data


def before_v86_text(key: tuple[str, str], text: str | None) -> str | None:
    """*text* of the definition *key* (its class and name now or at data version 86) with the v86 text edits undone: the
    description a database at 85 holds (the 4.8.0 shipped text, where the shipped schema has the one of data version 86)."""
    from flextool.update_flextool.db_migration import v86

    if text is None:
        return None
    edits = {**v86._v86_lifetime_text_edits(), **v86._V86_STORAGE_TEXT_EDITS, **v86._V86_CO2_TEXT_EDITS}
    for old, new in reversed(edits.get(name_before_v90(key), ())):
        text = text.replace(new, old)  # an insertion's new part holds its old part: no guard on the old one
    return text


def before_v87_text(key: tuple[str, str], text: str | None) -> str | None:
    """*text* of the definition *key* (its class and name now) with the changes of v87 and later undone: the texts
    data versions 91, 90 and 89 rewrote (``V91_TEXTS``, ``V90_TEXTS``, ``V90_NAME_TEXTS``, ``V89_TEXTS``), then the v87 layout
    (``v87_layout.V87_DESCRIPTION_LAYOUT``, which also names the window user constraints and the max-holding
    baseline), then the commodity price text edits: the description a database at 86 holds, where the shipped schema
    has the one of data version 87."""
    from flextool.update_flextool.db_migration import v87
    from flextool.update_flextool.db_migration.v87_layout import V87_DESCRIPTION_LAYOUT
    from flextool.update_flextool.db_migration.v89 import V89_TEXTS
    from flextool.update_flextool.db_migration.v90 import V90_TEXTS
    from flextool.update_flextool.db_migration.v90_names import V90_NAME_TEXTS
    from flextool.update_flextool.db_migration.v91 import V91_TEXTS
    from flextool.update_flextool.extensions import resolve_description

    if text is None:
        return None
    for texts in (V91_TEXTS, V90_TEXTS, V90_NAME_TEXTS, V89_TEXTS):
        before, after = (resolve_description(t) for t in texts.get(key, (None, None)))
        if text == after:
            text = before
    key = name_before_v90(key)
    old_text, laid_out = V87_DESCRIPTION_LAYOUT.get(key, (None, None))
    if text == laid_out:
        text = old_text
    for old, new in reversed(v87._V87_COMMODITY_PRICE_TEXT_EDITS.get(key, ())):
        text = text.replace(new, old)  # an insertion's new part holds its old part: no guard on the old one
    return text


def with_names_before_v90(data: dict) -> dict:
    """The fixture data *data* (the JSON import form) with the parameter names and ``co2_method`` choices of data version
    89 (``v90_names``); the descriptions stay.  A new dict."""
    import copy

    from flextool.update_flextool.db_migration.v90_names import V90_CO2_CHOICES

    choices = {b64(new)[0]: b64(old)[0] for old, new in V90_CO2_CHOICES.items()}

    def old_choice(value):
        return [choices.get(value[0], value[0]), *value[1:]]

    data = copy.deepcopy(data)
    data["parameter_value_lists"] = [[r[0], old_choice(r[1])] if r[0] == "co2_methods" else r
                                     for r in data["parameter_value_lists"]]
    for section in ("parameter_definitions", "parameter_types"):
        data[section] = [[*name_before_v90((r[0], r[1])), *r[2:]] for r in data[section]]
    data["parameter_values"] = [
        [pv[0], pv[1], name_before_v90((pv[0], pv[2]))[1],
         old_choice(pv[3]) if (pv[0], pv[2]) == ("group", "co2_method") else pv[3], *pv[4:]]
        for pv in data["parameter_values"]]
    return data


def as_v85_data(data: dict) -> dict:
    """The fixture data *data* (the current data version, the JSON import form) in the vocabulary of data version 85: the
    v90 renames undone (:func:`with_names_before_v90`), the v86
    renames undone (``storage_nested_method`` / ``plans_to_lower_solve_periods`` and the value list), the
    ``lifetime_method`` defaults reinvest_automatic, the definitions, list and member v86 adds gone, and the v86
    descriptions edited back (``v86`` text edits reversed).  The ``lifetime_method`` values the v86 upgrade wrote stay:
    under the old default they change nothing, and the v86 step writes nothing where they are.  A new dict."""
    from flextool.update_flextool.db_migration import v86

    data = with_names_before_v90(data)
    renamed = {(cls, new): old for cls, old, new in v86.V86_RENAMES}
    added = {("group", "co2_max_nested_method"), ("storage", "storage_nested_shortfall_penalty")}
    follow = b64("follow_quantity")[0]
    data["parameter_value_lists"] = [
        [v86.V86_OLD_NESTED_LIST if r[0] == v86.V86_NESTED_LIST else r[0], *r[1:]]
        for r in data["parameter_value_lists"]
        if r[0] != v86.V86_CO2_LIST and not (r[0] == v86.V86_NESTED_LIST and r[1][0] == follow)]
    definitions = []
    for row in data["parameter_definitions"]:
        key = (row[0], row[1])
        if key in added:
            continue
        row = list(row)
        row[4] = before_v86_text(key, row[4])
        if key in renamed:
            row[1] = renamed[key]
        if row[3] == v86.V86_NESTED_LIST:
            row[3] = v86.V86_OLD_NESTED_LIST
        if row[1] == "lifetime_method" and row[0] in v86.V86_LIFETIME_CLASSES:
            row[2] = b64(v86.V86_OLD_LIFETIME_DEFAULT)
        definitions.append(row)
    data["parameter_definitions"] = definitions
    data["parameter_types"] = [[r[0], renamed.get((r[0], r[1]), r[1]), *r[2:]] for r in data["parameter_types"]
                               if (r[0], r[1]) not in added]
    data["parameter_values"] = [[pv[0], pv[1], renamed.get((pv[0], pv[2]), pv[2]), *pv[3:]]
                                for pv in data["parameter_values"] if (pv[0], pv[2]) not in added]
    return data


def as_node_storage_data(data: dict, *, version: int | None = None) -> dict:
    """The fixture data *data* (the current data version, the JSON import form; :func:`as_v85_data` first undoes v86)
    in the vocabulary before data version 85, for
    the tests of earlier migration steps that stamp a fixture with an older version: each ``node_is_the_storage``
    storage becomes its node again (``node_type`` storage where the storage is active, its parameters back on the
    node under their old names, ``unit_size_energy`` / ``number_of_existing_storages`` as ``virtual_unitsize`` /
    ``existing``), ``storage__profile`` becomes ``node__profile`` and ``group__storage`` becomes ``group__node``;
    the classes v85 adds (:data:`V85_CLASSES`), the storage, storage__profile and reserve__upDown__storage definitions v85 adds (``storage_method``,
    ``profile_target`` and the built-in storages' own parameters, none of which has a name before 85) and the value lists v85 adds go, a built-in storage
    (no ``node_is_the_storage`` value) goes with every row that names it, and the connection and group
    ``transfer_method`` member and values ``exclusive_mip`` are ``exact`` again.  The v85 migration turns the result
    back into *data* (the size in the count form).  *version*: stamp ``model.version`` with it.  A new dict; *data*
    is not changed."""

    from flextool.update_flextool.db_migration.v85 import (
        V85_CLASSES,
        V85_LISTS,
        V85_TRANSFER_LISTS,
        V85_TRANSFER_RENAME,
    )

    data = as_v85_data(data)
    old_name = names_before_v85()
    renamed = {b64(new)[0]:
               b64(old)[0] for old, new in V85_TRANSFER_RENAME.items()}
    transfer_params = set(V85_TRANSFER_LISTS.values())

    def before_v85(value):
        """A packed ``[base64, type]`` member or value with its v85 transfer-method name undone."""
        return [renamed.get(value[0], value[0]), *value[1:]]
    gone = {name for name, *_rest in V85_CLASSES}
    data = without_built_in_storages(data)
    node_of = {e[1][0]: e[1][1] for e in data["entities"] if e[0] == "storage__node"}

    def entity(cls: str, name):
        if cls == "storage__profile":
            return "node__profile", [node_of.get(name[0], name[0]), name[1]]
        if cls == "group__storage":
            return "group__node", [name[0], node_of.get(name[1], name[1])]
        return cls, name

    profile_class = next(r for r in data["entity_classes"] if r[0] == "storage__profile")
    data["entity_classes"] = [r for r in data["entity_classes"] if r[0] not in gone] + [
        ["node__profile", ["node", "profile"], *profile_class[2:]]]
    lists = [[r[0], before_v85(r[1])] if r[0] in V85_TRANSFER_LISTS else r
             for r in data["parameter_value_lists"] if r[0] not in V85_LISTS]
    lists.append(["node_type", b64("storage")])
    data["parameter_value_lists"] = lists
    for key in ("parameter_definitions", "parameter_types"):
        rows = []
        for row in data[key]:
            if row[0] in ("storage", "storage__profile", "reserve__upDown__storage") and (
                    row[0], row[1]) not in old_name:
                continue
            if (row[0], row[1]) in old_name:
                row = [*old_name[(row[0], row[1])], *row[2:]]
            rows.append(row)
        data[key] = rows
    known = {(e[0], json.dumps(e[1])) for e in data["entities"]}
    entities = []
    for e in data["entities"]:
        if e[0] in ("storage", "storage__node"):
            continue
        cls, name = entity(e[0], e[1])
        if cls != e[0] and (cls, json.dumps(name)) in known:
            continue
        entities.append([cls, name, *e[2:]])
    data["entities"] = entities
    storage_alts = {}
    alternatives = []
    for ea in data["entity_alternatives"]:
        if ea[0] == "storage":
            if ea[3]:
                storage_alts.setdefault(node_of[ea[1][0]], []).append(ea[2])
            continue
        cls, name = entity(ea[0], ea[1])
        alternatives.append([cls, name, *ea[2:]])
    data["entity_alternatives"] = alternatives
    storage_type = b64("storage")
    values = []
    for pv in data["parameter_values"]:
        if pv[0] == "storage":
            if pv[2] == "storage_method":
                continue
            cls, name = old_name[("storage", pv[2])]
            values.append([cls, node_of[pv[1]], name, *pv[3:]])
        elif pv[0] == "storage__profile":
            cls, name = entity(pv[0], pv[1])
            values.append([cls, name, *old_name[(pv[0], pv[2])][1:], *pv[3:]])
        elif pv[0] == "node" and pv[2] == "node_type" and pv[4] in storage_alts.get(pv[1], ()):
            continue
        elif (pv[0], pv[2]) in transfer_params:
            values.append([*pv[:3], before_v85(pv[3]), *pv[4:]])
        else:
            values.append(pv)
    for node, alts in sorted(storage_alts.items()):
        values += [["node", node, "node_type", storage_type, alt] for alt in alts]
    data["parameter_values"] = values
    if version is not None:
        for row in data["parameter_definitions"]:
            if row[:2] == ["model", "version"]:
                row[2] = b64(version)
    return data


def round_for_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Round numeric columns for stable comparison across solver versions.

    Rounding to 4 decimals (absolute ±5e-5) is layered with the caller's
    ``pd.testing.assert_frame_equal(..., rtol=1e-4)``.  The combined
    tolerance is comfortably looser than HiGHS / glpsol solver noise on
    the v3.32 frozen goldens (e.g. the regen agent observed one cell at
    0.0002% relative drift, well within ±5e-5 absolute + rtol=1e-4).

    TODO: tighten once the v3.32.0 gate is at 65/65.  The current setting
    can hide a real engine bug that perturbs a small-value column by
    ~0.001 (round(4) absorbs anything below 5e-5), and at large costs
    the rtol=1e-4 gate is ±100 EUR on a 1M EUR figure.  Once cascade ≡
    v3.32.0 is established, drop the round(4) and tighten rtol to 1e-7
    or 1e-8 (HiGHS feasibility tolerance is 1e-8).  This requires
    regenerating goldens against current HiGHS via
    ``pytest tests/test_scenarios_*.py --regenerate <scenario>`` so the
    new tighter baseline absorbs solver-version-noise without masking
    real engine bugs.  See project memory
    ``feedback_tighten_test_tolerance_after_parity.md``.

    The previous docstring claimed "one order of magnitude coarser than
    1e-8" — that's mathematically wrong (1e-8 vs 1e-4 is four orders
    coarser).  Corrected here.
    """
    numeric_cols = df.select_dtypes(include="number").columns
    df = df.copy()
    # Cast numeric columns to float64.  ``write_outputs`` uses
    # ``float_format='%.8g'`` so integer-valued floats are emitted as
    # ``5`` (no trailing ``.0``); pd.read_csv then infers int64.  The
    # v3.32.0 goldens were emitted through a path that left ``5.0`` in
    # place (float64).  Without this cast a column whose all values are
    # whole numbers fails dtype-equality even when the values match.
    df[numeric_cols] = df[numeric_cols].astype(float).round(4)
    return df


if __name__ == "__main__":
    import sys

    usage = "Usage: python db_utils.py export <db.sqlite> <out.json>\n" \
            "       python db_utils.py import <in.json> <db.sqlite>"

    if len(sys.argv) != 4:
        print(usage)
        sys.exit(1)

    command, arg1, arg2 = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if command == "export":
        db_to_json(arg1, arg2)
    elif command == "import":
        json_to_db(arg1, arg2)
    else:
        print(usage)
        sys.exit(1)


def storage_rows(node: str, *, unit_size_energy: float, number_of_existing_storages=None, pack=None,
                 alternative: str | None = None, described: bool = False, storage: str | None = None,
                 **parameters) -> tuple[list, list]:
    """``(entities, values)`` of a ``node_is_the_storage`` storage named as its *node* (or *storage*; data version 85), in the
    ``[class, name]`` / ``[class, name, parameter, value]`` row form of ``tools/lp_snapshot_fixtures/_common._overlay``: the storage,
    its ``storage__node`` link, ``storage_method``, ``unit_size_energy``, ``number_of_existing_storages`` (when
    given) and the other storage *parameters* (``storage_state_start=0.5``, ``invest_cost_energy=...``).

    The other row forms of the tests: *pack* packs each value that is not packed already (a list), as the JSON
    fixtures store them (``[base64, type]``); *alternative* is appended to each value row (``[class, name,
    parameter, value, alternative]``); *described* adds the ``None`` description to each entity row."""
    storage = node if storage is None else storage
    entities = [["storage", storage], ["storage__node", [storage, node]]]
    raw = [("storage_method", "node_is_the_storage"), ("unit_size_energy", unit_size_energy)]
    if number_of_existing_storages is not None:
        raw.append(("number_of_existing_storages", number_of_existing_storages))
    raw += list(parameters.items())
    values = []
    for name, value in raw:
        if pack is not None and not isinstance(value, list):
            value = pack(value)
        values.append(["storage", storage, name, value] + ([alternative] if alternative is not None else []))
    if described:
        entities = [[*e, None] for e in entities]
    return entities, values


def add_storage(db, node: str, alternative: str, *, unit_size_energy: float, number_of_existing_storages=None,
                **parameters) -> None:
    """Add to the open ``DatabaseMapping`` *db* a ``node_is_the_storage`` storage on *node* (named as the node),
    active in *alternative*, with the values of :func:`storage_rows` in *alternative* (Spine value objects, such as
    ``Map``, are written as they are).  Commits nothing."""
    entities, values = storage_rows(node, unit_size_energy=unit_size_energy,
                                    number_of_existing_storages=number_of_existing_storages, **parameters)
    for cls, name in entities:
        byname = tuple(name) if isinstance(name, list) else (name,)
        if not db.get_item("entity", entity_class_name=cls, entity_byname=byname):
            db.add_item("entity", entity_class_name=cls, entity_byname=byname)
    db.add_item("entity_alternative", entity_class_name="storage", entity_byname=(node,),
                alternative_name=alternative, active=True)
    for cls, name, parameter, value in values:
        raw, typ = to_database(value)
        db.add_item("parameter_value", entity_class_name=cls, entity_byname=(name,), parameter_definition_name=parameter,
                    alternative_name=alternative, value=raw, type=typ)


def leave_unfinished_commit(path: Path) -> None:
    """Bring the database file *path* into the state that a program killed in the middle of a large commit leaves: changed pages in
    the file, and beside it the journal with the old ones.  (Both are copied from under a running transaction.)"""
    work, journal = path.with_name(f"work-{path.name}"), path.with_name(f"{path.name}-journal")
    shutil.copy(path, work)
    connection = sqlite3.connect(work, isolation_level=None)
    try:
        connection.execute("PRAGMA cache_size = 5")          # (pages; so SQLite writes to the file before the commit)
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("UPDATE entity SET name = name || '_unfinished'")
        connection.execute("CREATE TABLE unfinished AS WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 2000) "
                           "SELECT i, hex(zeroblob(500)) AS filler FROM n")
        shutil.copy(work, path)
        shutil.copy(work.with_name(f"{work.name}-journal"), journal)
        connection.execute("ROLLBACK")
    finally:
        connection.close()
    work.unlink()
    assert journal.read_bytes()[:4] == b"\xd9\xd5\x05\xf9"      # (SQLite's mark of a journal that counts)
