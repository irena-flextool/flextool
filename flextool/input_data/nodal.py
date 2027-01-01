"""Read a nodal-db file (a DuckDB database) into an :class:`~flextool.input_data._data.InputData`.

The file is opened once, read-only, and closed before :func:`load_input` returns or raises: an open connection keeps
nodal-editor from saving. It is read with the ``duckdb`` package alone, which only this module imports, through the views
that nodal-db puts into every file (its read surface: the ``*_current`` views and those named here).

These views are SQL that comes with the file, and a file can come from anybody: :data:`_LOCKED` keeps them from the
files of the computer, the network and DuckDB's extensions, and nothing that is read from a file goes into the text of
a query.

An axis, the keys of one level of a map, is stored once for all the values that share it, and a series as one list of
numbers. They are read in that form: a row for each number, as nodal-db's own macros give them, takes many times as long.
"""

from __future__ import annotations

import contextvars
import json
import logging
import math
import os
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_for
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeVar

from flextool import run_record
from flextool._errors import FlexToolConfigError, InputInUseError, InputTooSlowError, InputVersionError
from flextool.input_data._builder import WHOLE_PARAMETERS, InputBuilder, scalar_type
from flextool.input_data._data import (
    ArrayValue,
    ByName,
    InputData,
    MapValue,
    ParameterGroup,
    ParameterKey,
    SourceDetails,
    UnreadValue,
)
from flextool.input_data._request import (
    LONGEST_WAIT,
    Purpose,
    Wanted,
    check_alternatives,
    empty_scenario,
    no_such_scenario,
    unreadable_value,
    wanted_of,
)
from flextool.input_data._scenario_rules import winners
from flextool.source_kinds import wal_of
from flextool.update_flextool.shipped_schema import shipped_schema

#: The nodal-db schema that this module reads. Another one can have other views, or the same with another meaning.
SCHEMA_VERSION = "13"
TEMPLATE = "flextool"
#: The pause, in seconds, between two looks at a file that another program uses.
_PAUSE = 0.05
#: How often, in seconds, a read looks whether its time is over and whether Ctrl+C was pressed.
_LOOK = 0.2
#: DuckDB holds the whole answer to a query, so the series and maps are asked for in parts: how many numbers (an hourly year
#: has 8760) and how many entries of other maps are in one, and how many values or axes at most.
_NUMBERS_AT_A_TIME = 150_000
_ENTRIES_AT_A_TIME = 50_000
_IDS_PER_QUERY = 1000
_AXES_PER_QUERY = 50

#: The settings of the connection. The SQL of the file reaches no file, network or extension and cannot change a setting;
#: without a ``temp_directory`` DuckDB makes no folder beside the file. ``debug_enable_caching_operators`` is a fault of
#: DuckDB 2.0 that nodal-db works around in the same way (its ``docs/dev/engine_rules.md``). More threads make these queries
#: no faster and take more memory.
_LOCKED = {
    "enable_external_access": "false",
    "autoload_known_extensions": "false",
    "autoinstall_known_extensions": "false",
    "allow_community_extensions": "false",
    "allow_persistent_secrets": "false",
    "temp_directory": "",
    "debug_enable_caching_operators": "false",
    "threads": "1",
    "lock_configuration": "true",
}
#: What DuckDB says of a file that another program has open, on Linux and macOS, on Windows, and in this process.
_IN_USE = ("Could not set lock", "being used by another process", "different configuration than existing connections")

#: The levels of FlexTool's own parameters whose keys are numbers: nodal-db has no such kind of key, so they are texts in
#: the file (``NUMBER_DIMS`` of nodal-db-flextool, which writes them).
_NUMBER_LEVELS = frozenset({"delay_hours", "load"})
#: The form in which FlexTool has the keys of each kind of axis.
_KEY_TYPES = {"label": "str", "time_pattern": "str", "datetime": "date_time", "period": "date_time",
              "integer": "float", "float": "float"}
#: The name of a level for which the file has none, as of a Spine map without an index name.
_NO_NAME = "x"
_T = TypeVar("_T")
_PAYLOAD = "value_kind, v_float, v_int, v_bool, v_str, v_datetime, v_dur_months, v_dur_micros"
_AXES = "axis1_id, axis2_id, axis3_id, axis4_id"


def load_input(
    path: str | os.PathLike[str],
    scenario: str | None = None,
    *,
    alternatives: Literal["scenario", "all"] = "scenario",
    parameters: Iterable[str | ParameterKey] | Literal["names"] | None = None,
    classes: Iterable[str] | None = None,
    lock_timeout: float | None = None,
    purpose: Purpose = "use",
    logger: logging.Logger | None = None,
    time_limit: float | None = None,
) -> InputData:
    """The input in the nodal-db file *path*: the options, the result and the errors of
    :func:`flextool.input_data.spine.load_input`.

    *logger* changes nothing here: a nodal-db file is not migrated. A file that is still in use after
    *lock_timeout* seconds is an :class:`~flextool._errors.InputInUseError`. *time_limit* is how many
    seconds the reading may take after that (``None``: any): the file brings its own SQL, which need not end. One that takes
    longer is an :class:`~flextool._errors.InputTooSlowError`."""
    check_alternatives(alternatives, scenario)
    if alternatives == "scenario" and scenario is None:
        raise FlexToolConfigError("No scenario to read: name one.")
    wanted = wanted_of(parameters, classes)
    path = Path(path)
    with _open(path, LONGEST_WAIT if lock_timeout is None else lock_timeout) as connection:

        def read() -> InputData:
            reader = _Reader(connection, path, scenario, wanted, _check_version(connection, path, purpose))
            return reader.read(defaults_for=purpose if scenario is not None or purpose == "export" else None)

        return _in_time(connection, path, time_limit, read)


# -- the file ------------------------------------------------------------------------------------------------


def _duckdb(path: Path) -> Any:
    """The ``duckdb`` package, an optional one."""
    install = 'Install it with:  pip install "flextool[nodal]"'
    try:
        import duckdb
    except ImportError as exc:
        why = "is not installed" if isinstance(exc, ModuleNotFoundError) and exc.name == "duckdb" else f"does not load ({exc})"
        raise FlexToolConfigError(
            f"{path.name} is a nodal-db file. FlexTool reads it with the Python package duckdb, which {why}. {install}"
        ) from exc
    if int(duckdb.__version__.split(".")[0]) < 2:
        raise FlexToolConfigError(
            f"{path.name} is a nodal-db file. FlexTool reads it with the Python package duckdb, version 2 or newer; "
            f"version {duckdb.__version__} is installed. {install}"
        )
    return duckdb


def in_use(path: Path, wait: float) -> bool:
    """Whether another program still has the nodal-db file *path* open for writing after *wait* seconds.  ``False`` for one
    that cannot be opened for another reason, which :func:`load_input` tells."""
    try:
        with _open(path, wait):
            return False
    except InputInUseError:
        return True
    except FlexToolConfigError:
        return False


@contextmanager
def _open(path: Path, wait: float) -> Iterator[Any]:
    """A connection to the file, which is waited for *wait* seconds and closed at the end."""
    duckdb = _duckdb(path)
    try:
        connection = _connect(duckdb, path, wait)
        try:
            yield connection
        finally:
            connection.close()
    except duckdb.OutOfMemoryException as exc:
        raise FlexToolConfigError(f"There is not enough memory to read {path}. DuckDB says: {_first_line(exc)}") from exc
    except duckdb.Error as exc:
        raise _not_readable(path, exc) from exc


def _in_time(connection: Any, path: Path, limit: float | None, read: Callable[[], _T]) -> _T:
    """What *read* gives, which Ctrl+C and the end of the time *limit* stop. It is done in a thread of its own: in the main
    thread DuckDB can keep a signal waiting until a query ends."""
    begun = time.monotonic()
    with ThreadPoolExecutor(1, "nodal-db") as pool:
        reading = pool.submit(contextvars.copy_context().run, read)
        try:
            while not wait_for([reading], _LOOK).done:
                if limit is not None and time.monotonic() - begun > limit:
                    raise InputTooSlowError(
                        f"{path} was not read within {limit:g} seconds, so the reading was stopped. A nodal-db file brings its "
                        "own queries, and one of this file may never end. Convert the Spine database again.")
        except BaseException:
            while not wait_for([reading], _PAUSE).done:  # (again and again: each call stops only the query of that moment)
                connection.interrupt()
            raise
        return reading.result()


def _connect(duckdb: Any, path: Path, wait: float) -> Any:
    begun = time.monotonic()
    while True:
        try:
            return duckdb.connect(str(path.absolute()), read_only=True, config=_LOCKED)
        except duckdb.Error as exc:
            if not any(said in str(exc) for said in _IN_USE):
                raise
            left = begun + wait - time.monotonic()
            if left <= 0:
                raise InputInUseError(path.name, wait) from exc
            time.sleep(min(_PAUSE, left))


def _first_line(exc: Exception) -> str:
    return str(exc).strip().split("\n")[0]


def _not_readable(path: Path, exc: Exception) -> FlexToolConfigError:
    """What to say of a file that DuckDB does not read."""
    said = _first_line(exc)
    if "version number" in said:
        return FlexToolConfigError(
            f"{path} was written by another version of DuckDB than the installed Python package duckdb reads. Update the "
            f'package:  pip install --upgrade "flextool[nodal]"\nDuckDB says: {said}'
        )
    wal = wal_of(path)
    for file in (path, wal):
        try:
            with open(file, "rb"):
                pass
        except PermissionError:
            return FlexToolConfigError(
                f"FlexTool may not read {file}: check the permissions of the file, and whether another program has it open.")
        except OSError:
            pass
    if "?" in str(path.absolute()):
        return FlexToolConfigError(f"DuckDB cannot open {path}, as its path has a question mark. Rename the file or its folder.")
    if "WAL" in said and wal.exists():
        return FlexToolConfigError(
            f"{path} could not be read because of the file {wal.name} beside it. That file has changes to another version of "
            f"{path.name}: a program that was stopped left it there, or {path.name} was replaced since. Move {wal.name} to another "
            f"folder; {path.name} is then read without those changes.\nDuckDB says: {said}"
        )
    return FlexToolConfigError(
        f"{path} could not be read: the file is damaged or not complete. Use a copy of it, or convert the Spine database "
        f"again.\nDuckDB says: {said}"
    )


def _check_version(connection: Any, path: Path, purpose: Purpose) -> int:
    """The FlexTool data version of the file, which must be this FlexTool's, in a schema of nodal-db that this module
    knows (:class:`InputVersionError` if not). nodal-db itself does not refuse to read another schema."""
    import duckdb

    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.data_version import newer_version_message

    again = "A nodal-db file cannot be upgraded yet: convert the Spine database again."
    try:
        said = dict(connection.execute(
            "select key, value from database_property_current where key in ('schema_version', 'template_name', 'template_version')"
        ).fetchall())
    except (duckdb.CatalogException, duckdb.BinderException):
        said = {}
    schema, template, version = (said.get(key) for key in ("schema_version", "template_name", "template_version"))
    if schema is None:
        raise InputVersionError(f"{path} is a DuckDB database, but not a nodal-db file.", "no_version")
    if schema != SCHEMA_VERSION:
        newer = _whole(schema) is not None and int(schema) > int(SCHEMA_VERSION)
        raise InputVersionError(
            f"{path} has version {schema} of nodal-db's schema; this FlexTool reads version {SCHEMA_VERSION}. "
            + ("Update FlexTool, or convert the Spine database again with the version of nodal-db that belongs to this FlexTool."
               if newer else again),
            "schema",
        )
    if template != TEMPLATE:
        what = "no template" if template is None else f"the template '{template}'"
        raise InputVersionError(
            f"{path} is a nodal-db file, but not a FlexTool database: it has {what}, not '{TEMPLATE}'.", "no_version"
        )
    found = _whole(version)
    if found is None:
        raise InputVersionError(
            f"The FlexTool data version of {path} is not readable: {version!r} is no whole number. {again}", "unreadable"
        )
    run_record.active().note_input(db_version=found)
    if found > FLEXTOOL_DB_VERSION:
        raise InputVersionError(newer_version_message(found, purpose=purpose), "newer", found)
    if found < FLEXTOOL_DB_VERSION:
        raise InputVersionError(
            f"The input database is at FlexTool data version {found}; this FlexTool needs version {FLEXTOOL_DB_VERSION}. {again}",
            "older", found,
        )
    return found


def _whole(text: str | None) -> int | None:
    return int(text) if text is not None and text.isascii() and text.isdigit() else None


# -- reading -------------------------------------------------------------------------------------------------


class _Head(NamedTuple):
    """Where a stored value belongs, in ids of the file."""

    definition: int
    entity: int
    alternative: int


class _Axis(NamedTuple):
    """The keys of one level of a map in their order, and the place of each in the stored numbers (``None``: the same)."""

    kind: str
    keys: list
    places: list[int] | None
    order: dict[int, int]


class _Reader:
    """One load of the open file, which is at the data *version*."""

    def __init__(self, connection: Any, path: Path, scenario: str | None, wanted: Wanted, version: int) -> None:
        self._connection = connection
        self._path = path
        self._scenario = scenario
        self._wanted = wanted
        self._version = version

    def _rows(self, query: str, *values: Any) -> list[tuple]:
        return self._connection.execute(query, values).fetchall()

    def _not_whole(self, what: str) -> FlexToolConfigError:
        """The error for a file in which something is missing or stands twice. nodal-db looks for that when it writes, and DuckDB
        does not, so that another program can leave such a file; a Spine database refuses it."""
        return FlexToolConfigError(
            f"{self._path} is not in order: {what}. Another program left the file like this. Repair it there, or convert the "
            "Spine database again.")

    def read(self, *, defaults_for: Purpose | None) -> InputData:
        self._alternatives = dict(self._rows("select id, name from alternative_current order by id"))
        rank = self._read_scenarios()
        self._read_definitions()
        if defaults_for is not None:
            self._check_defaults(defaults_for)
        if rank is not None and not rank:
            raise empty_scenario()
        read_classes = self._wanted.classes_to_read(self._dimensions)
        self._read_keys = self._wanted.among(
            set(self._definitions.values()) | set(shipped_schema().parameters), read_classes
        )
        self._classes_read = None if read_classes is None else sorted(read_classes & set(self._dimensions))
        metadata = self._read_metadata()
        self._builder = InputBuilder(
            list(self._alternatives.values()),
            self._scenarios,
            self._scenario,
            metadata=dict(metadata),
            read=self._read_keys,
            read_classes=read_classes,
        )
        self._add_definitions(self._builder)
        active = self._read_entities()
        if rank is None:
            self._builder.add_details(self._read_details(metadata))
        if not self._wanted.names_only and self._classes_read != []:
            self._read_values(rank, active)
        return self._builder.build()

    def _read_scenarios(self) -> dict[int, int] | None:
        """The rank of each alternative (by id) of the scenario; ``None`` for a load of all alternatives."""
        names = dict(self._rows("select id, name from scenario_current order by id"))
        ranks: dict[int, dict[int, int]] = {scenario: {} for scenario in names}
        for scenario, alternative, rank in self._rows(
            "select scenario_id, alternative_id, rank from scenario_alternative_current order by scenario_id, rank"
        ):
            if scenario not in names:
                continue
            if alternative not in self._alternatives:
                raise self._not_whole(f"the scenario '{names[scenario]}' has an alternative that is not in the file")
            ranks[scenario][alternative] = rank
        self._scenarios = {names[s]: [self._alternatives[a] for a in ranked] for s, ranked in ranks.items()}
        if self._scenario is None:
            return None
        if self._scenario not in self._scenarios:  # (the macros of nodal-db ignore case, and know no error)
            raise no_such_scenario(self._scenario)
        return next(ranks[s] for s, name in names.items() if name == self._scenario)

    def _read_metadata(self) -> list[tuple[str, str]]:
        """The metadata, with FlexTool's own markers, which nodal-db keeps as properties ``flextool:<name>``."""
        markers = self._rows("select key, value from database_property_current where starts_with(key, 'flextool:') order by key")
        return self._rows("select name, value from metadata_pair_current order by id") + [
            (key.replace(":", "_", 1), value) for key, value in markers
        ]

    # -- classes and definitions

    def _read_definitions(self) -> None:
        self._classes = self._rows("select id, name, active_by_default, description from entity_class_current order by id")
        names = {row[0]: row[1] for row in self._classes}
        self._dimensions: dict[str, list[str]] = {name: [] for name in names.values()}
        for cls, dimension in self._rows(
            "select entity_class_id, dimension_class_id from entity_class_dimension_current order by entity_class_id, position"
        ):
            if cls in names:
                if dimension not in names:
                    raise self._not_whole(f"a dimension of the class '{names[cls]}' is no class of the file")
                self._dimensions[names[cls]].append(names[dimension])
        self._definition_rows = self._rows(
            "select id, entity_class_id, name, description, parameter_value_list_id from parameter_definition_current order by id"
        )
        for _, cls, name, _, _ in self._definition_rows:
            if cls not in names:
                raise self._not_whole(f"the class of the parameter '{name}' is not in the file")
        self._definitions: dict[int, ParameterKey] = {row[0]: (names[row[1]], row[2]) for row in self._definition_rows}
        self._lists = dict(self._rows("select id, name from parameter_value_list_current order by id"))
        self._list_of = {row[0]: row[4] for row in self._definition_rows if row[4] is not None}
        for definition, value_list in self._list_of.items():
            if value_list not in self._lists:
                raise self._not_whole(f"the value list of the parameter '{'.'.join(self._definitions[definition])}' is not in the file")
        self._list_rows = self._rows(
            f"select parameter_value_list_id, {_PAYLOAD} from list_value_current order by parameter_value_list_id, ordinal"
        )
        self._defaults = {
            row[0]: row[1:] for row in self._rows(f"select parameter_definition_id, {_PAYLOAD} from parameter_default_rows")
        }

    def _add_definitions(self, builder: InputBuilder) -> None:
        for _, name, active, description in self._classes:
            builder.add_class(name, self._dimensions[name], active_by_default=bool(active), description=description)
        self._members = members = {name: [] for name in self._lists.values()}
        for of_list, *payload in self._list_rows:
            if (name := self._lists.get(of_list)) is None:
                continue
            members[name].append(self._own(payload, lambda exc, name=name: (
                f"A member of the value list '{name}' could not be read: {exc}"))[0])
        for name, values in members.items():
            builder.add_value_list(name, values)
        for id_, _, name, description, value_list in self._definition_rows:
            cls = self._definitions[id_][0]
            default, type_ = self._own(self._defaults.get(id_, ("cleared",)), lambda exc, cls=cls, name=name: (
                f"The default value of parameter '{name}' of class '{cls}' could not be read: {exc}"))
            builder.add_definition(
                cls, name, default, type_, value_list=self._lists.get(value_list), description=description
            )

    def _own(self, payload: Sequence, message: Callable[[Exception], str]) -> tuple[Any, str | None]:
        """The value and type of a default or of a member of a value list. A whole number stays one for a run, as from
        a Spine database."""
        try:
            value, type_ = _scalar(payload)
        except ValueError as exc:
            if self._scenario is not None:
                raise FlexToolConfigError(message(exc)) from exc
            return UnreadValue(b"", message(exc)), payload[0]
        return (float(value) if type(value) is int and self._scenario is None else value), type_

    def _check_defaults(self, purpose: Purpose) -> None:
        """Refuse a file whose defaults or ``active_by_default`` flags are not FlexTool's, as
        :func:`~flextool.input_data._database_checks.check_defaults` does."""
        from flextool.update_flextool.shipped_defaults import differences_message, input_differences, not_flextools_lists

        builder = InputBuilder([], {})
        self._add_definitions(builder)
        found = input_differences(builder.build())
        if found and not (self._scenario is None and not_flextools_lists(found)):
            raise FlexToolConfigError(differences_message(found, purpose=purpose))

    # -- entities

    def _read_entities(self) -> set[int]:
        """Add the entities; the ids of the active ones."""
        self._entities: dict[int, tuple[str, ByName]] = {}
        if self._classes_read == []:
            return set()
        of_classes, classes = self._of_classes("class")
        names = self._rows(
            f"select entity_id, class, entity, element_names, element_classes from entity_byname {of_classes} order by entity_id", *classes
        )
        # (the scenario's own rule is nodal-db's: one entity can require another there)
        active = None if self._scenario is None else {
            id_ for (id_,) in self._rows("select entity_id from entity_activation_in(?) where active", self._scenario)
        }
        seen = set()
        for id_, cls, name, elements, element_classes in names:
            if element_classes != self._dimensions[cls] or None in elements:
                wanted = ", ".join(self._dimensions[cls]) or "none"
                raise self._not_whole(f"the entity '{name}' of the class '{cls}' does not have its elements ({wanted})")
            self._entities[id_] = place = cls, tuple(elements) or (name,)
            if place in seen:
                raise self._not_whole(f"the class '{cls}' has the entity '{','.join(place[1])}' twice")
            seen.add(place)
            self._builder.add_entity(*self._entities[id_], active=active is None or id_ in active)
        return set(self._entities) if active is None else active

    def _of_classes(self, column: str) -> tuple[str, list]:
        """The condition, and its value, for the rows whose class (name in *column*) is read."""
        return ("", []) if self._classes_read is None else (f"where {column} in (select unnest(?))", [self._classes_read])

    def _read_details(self, metadata: list[tuple[str, str]]) -> SourceDetails:
        """What only a load of every alternative takes from the file."""
        descriptions: dict[str, dict[ByName, str]] = defaultdict(dict)
        names: dict[str, dict[ByName, str]] = defaultdict(dict)
        activity: dict[str, dict[ByName, dict[str, bool]]] = defaultdict(dict)
        if self._entities:
            for id_, name, text in self._rows("select id, name, description from entity_current order by id"):
                if id_ in self._entities:
                    cls, byname = self._entities[id_]
                    if self._dimensions[cls]:
                        names[cls][byname] = name
                    if text:
                        descriptions[cls][byname] = text
            for id_, alternative, active in self._rows(
                "select entity_id, alternative_id, active from entity_alternative_current order by entity_id, alternative_id"
            ):
                if id_ in self._entities and alternative in self._alternatives:
                    cls, byname = self._entities[id_]
                    activity[cls].setdefault(byname, {})[self._alternatives[alternative]] = active
        groups, group_of = self._read_groups()
        return SourceDetails(
            self._version,
            metadata,
            dict(self._rows("select name, description from alternative_current order by id")),
            dict(self._rows("select name, description from scenario_current order by id")),
            dict(descriptions),
            dict(names),
            dict(activity),
            self._read_types(),
            groups,
            group_of,
        )

    def _read_types(self) -> dict[ParameterKey, tuple[str, ...]]:
        found: dict[ParameterKey, set[tuple[str, int]]] = defaultdict(set)
        for definition, kind, rank, of_array in self._rows(
            "select t.parameter_definition_id, t.value_kind, t.rank, bool_or(d.kind = 'integer') "
            "from parameter_type_current t left join parameter_type_dimension_current d on d.parameter_type_id = t.id "
            "group by all order by 1"
        ):
            if definition in self._definitions:
                type_ = {"string": "str", "int": "float"}.get(kind, kind) if not rank else "array" if of_array and rank == 1 else "map"
                found[self._definitions[definition]].add((type_, rank))
        return {
            key: tuple(f"{rank}d_map" if type_ == "map" else type_ for type_, rank in sorted(types))
            for key, types in found.items()
        }

    def _read_groups(self) -> tuple[dict[str, ParameterGroup], dict[ParameterKey, str]]:
        """The parameter groups, which nodal-db keeps for the programs that show a file, in one property."""
        rows = self._rows("select value from database_property_current where key = 'presentation'")
        try:
            shown = json.loads(rows[0][0]) if rows else {}
            groups = {g["name"]: ParameterGroup(g["order"], g["color"]) for g in shown.get("parameter_groups", ())}
            member_of = dict(shown.get("parameter_group_membership", {}))
        except (ValueError, KeyError, TypeError, AttributeError):  # (they only order what is shown)
            return {}, {}
        named = ((key, member_of.get(".".join(key))) for key in self._definitions.values())
        return groups, {key: group for key, group in named if group in groups}

    # -- values

    def _read_values(self, rank: dict[int, int] | None, active: set[int]) -> None:
        """Choose the values without reading the series and maps, then read those: the scenario's, and the facts of the
        whole database."""
        definitions = [id_ for id_, (cls, _) in self._definitions.items()
                       if self._classes_read is None or cls in self._classes_read]
        place, of_these = "parameter_definition_id, entity_id, alternative_id", "where parameter_definition_id in (select unnest(?))"
        scalars, maps, lists = ({_Head(*row[:3]): row[3:] for row in self._rows(query, definitions)} for query in (
            f"select {place}, {_PAYLOAD} from value_scalar_current {of_these}",
            f"select {place}, count(*) from value_long_current {of_these} group by all",
            f"select {place}, array_id, parameter_type_id, {_AXES} from value_array_current {of_these}"))
        heads: dict[int, list[_Head]] = defaultdict(list)
        for head in sorted(scalars.keys() | maps.keys() | lists.keys()):
            cls, parameter = self._definitions[head.definition]
            if self._entities.get(head.entity, ("",))[0] != cls or head.alternative not in self._alternatives:
                what = "alternative" if head.alternative not in self._alternatives else "entity"
                raise self._not_whole(f"a value of the parameter '{cls}.{parameter}' belongs to no {what} of the file")
            heads[head.definition].append(head)
            self._builder.note_stored(*self._place(head), null=head in scalars and scalars[head][0] == "cleared")
        for head in (scalars.keys() & maps.keys()) | (scalars.keys() & lists.keys()) | (maps.keys() & lists.keys()):
            cls, parameter, byname, alternative = self._place(head)
            raise self._not_whole(f"the parameter '{cls}.{parameter}' has two values for '{','.join(byname)}' in the alternative '{alternative}'")
        self._whole = {id_ for id_, key in self._definitions.items() if key in WHOLE_PARAMETERS}
        self._chosen: set[_Head] = set()
        for definition, of_parameter in heads.items():
            if self._read_keys is None or self._definitions[definition] in self._read_keys:
                self._chosen.update(of_parameter if rank is None else winners(of_parameter, rank, active))
        to_read = [head for of_parameter in heads.values() for head in of_parameter
                   if head in self._chosen or head.definition in self._whole]
        for head in to_read:
            if head in scalars:
                self._add(head, scalars[head][0], lambda payload=scalars[head]: _scalar(payload))
        self._axes: dict[int, _Axis] = {}
        self._read_names_of_levels()
        self._read_maps({head: maps[head][0] for head in to_read if head in maps})
        self._read_lists({head: lists[head] for head in to_read if head in lists})

    def _place(self, head: _Head) -> tuple[str, str, ByName, str]:
        return *self._definitions[head.definition], self._entities[head.entity][1], self._alternatives[head.alternative]

    def _add(self, head: _Head, type_: str, read: Callable[[], tuple[Any, str | None]]) -> None:
        """Add the value that *read* gives; *type_* is for the message of one that cannot be read."""
        cls, parameter, byname, alternative = self._place(head)
        value: Any = None
        found: str | None = None
        problem: Exception | None = None
        try:
            value, found = read()
            self._check_listed(head.definition, value)
        except ValueError as exc:
            problem = unreadable_value((cls, parameter), byname, alternative, found or type_, exc)
            problem.__cause__ = exc
        if head.definition in self._whole:  # (it may belong to another scenario: only a value of this one stops the run)
            whole = (value, found) if problem is None else (UnreadValue(b""), type_)
            self._builder.add_whole_value(cls, parameter, byname, alternative, *whole)
        if head not in self._chosen:
            return
        if problem is None:
            try:
                self._builder.add_value(cls, parameter, byname, alternative, value, found)
                return
            except FlexToolConfigError as refused:  # (a key that stands twice, or a NaN)
                problem = refused
        if self._scenario is not None:
            raise problem
        self._builder.add_value(cls, parameter, byname, alternative, UnreadValue(b"" if value is None else _as_stored(value), str(problem)), found or type_)

    def _check_listed(self, definition: int, value: Any) -> None:
        """``ValueError`` for a *value* that is not in the value list of its parameter. A Spine database takes no such value, so
        that nothing after the loader looks at it."""
        value_list = self._lists.get(self._list_of.get(definition))
        if value_list is None or value is None:
            return
        members = self._members[value_list]
        if not any(value == member and isinstance(value, bool) == isinstance(member, bool) for member in members):
            shown = f"'{value}'" if isinstance(value, str) else value if isinstance(value, (bool, int, float)) else "a map or an array"
            raise ValueError(f"{shown} is not in the value list '{value_list}' ({', '.join(map(str, members))})")

    def _read_names_of_levels(self) -> None:
        """The names of the levels of each declared type, by its id, and by parameter and depth for a value that does not
        say which type it has."""
        self._names: dict[int | tuple[int, int], list[str]] = defaultdict(list)
        definition_of: dict[int, int] = {}
        for type_, definition, name in self._rows(
            "select d.parameter_type_id, t.parameter_definition_id, d.dimension_name from parameter_type_dimension_current d "
            "join parameter_type_current t on t.id = d.parameter_type_id order by d.parameter_type_id, d.position"
        ):
            self._names[type_].append(name)
            definition_of[type_] = definition
        for type_, definition in definition_of.items():
            self._names.setdefault((definition, len(self._names[type_])), self._names[type_])

    def _levels(self, definition: int, type_: int | None, axes: Sequence[int]) -> list[tuple[str, str, list]]:
        """The name, key type and keys of each level of a map on the *axes*."""
        names = self._names.get(type_, ())
        if len(names) != len(axes):
            names = self._names.get((definition, len(axes)), [_NO_NAME] * len(axes))
        levels = []
        for name, id_ in zip(names, axes, strict=True):
            axis = self._axis(id_)
            key_type, keys = _KEY_TYPES[axis.kind], axis.keys
            if name in _NUMBER_LEVELS and key_type == "str" and self._definitions[definition] in shipped_schema().parameters:
                key_type, keys = "float", [float(key) for key in keys]
            levels.append((name, key_type, keys))
        return levels

    def _axis(self, id_: int) -> _Axis:
        axis = self._axes.get(id_)
        if axis is None or axis.kind not in _KEY_TYPES:
            raise ValueError("its keys are missing" if axis is None else f"keys of the kind '{axis.kind}'")
        return axis

    def _read_axes(self, named: set[int | None]) -> None:
        """Read the keys of the axes *named* that are not read yet."""
        ids = sorted(id_ for id_ in named if id_ is not None and id_ not in self._axes)
        positions = (row for some in _in_parts(ids, lambda _: 1, _AXES_PER_QUERY) for row in self._rows(
            "select axis_id, kind, pos, ordinal, label, ts, num, coord from axis_position "
            "where axis_id in (select unnest(?)) order by axis_id, ordinal", some))
        for (id_, kind), of_axis in groupby(positions, key=lambda row: row[:2]):
            keys, places = [], []
            for _, _, place, _, label, stamp, number, coordinate in of_axis:
                keys.append(label if label is not None else stamp.isoformat() if stamp is not None
                            else float(number if number is not None else coordinate))
                places.append(place)
            order = {place: at for at, place in enumerate(places)}
            self._axes[id_] = _Axis(kind, keys, None if places == list(range(len(places))) else places, order)

    def _read_maps(self, sizes: dict[_Head, int]) -> None:
        """Add the values that are stored with a row for each of their entries, those with texts or with gaps; *sizes* says
        how many each has."""
        chosen = ("from value_long_current v join (select unnest(?) as d, unnest(?) as e, unnest(?) as a) w "
                  "on v.parameter_definition_id = w.d and v.entity_id = w.e and v.alternative_id = w.a")
        for some in _in_parts(sizes, sizes.__getitem__, _ENTRIES_AT_A_TIME):
            rows = self._rows(f"select d, e, a, parameter_type_id, {_AXES}, i1_pos, i2_pos, i3_pos, i4_pos, {_PAYLOAD} {chosen} "
                              "order by d, e, a", *(list(ids) for ids in zip(*some, strict=True)))
            self._read_axes({id_ for row in rows for id_ in row[4:8]})
            for place, of_value in groupby(rows, key=lambda row: row[:3]):
                entries = [row[3:] for row in of_value]
                head = _Head(*place)
                self._add(head, "map", lambda head=head, entries=entries: self._map_of_entries(head.definition, entries))

    def _map_of_entries(self, definition: int, entries: list[tuple]) -> tuple[Any, str]:
        paths, plain = [], True
        for (type_, axes), alike in groupby(entries, key=lambda row: (row[0], row[1:5])):
            used = [id_ for id_ in axes if id_ is not None]
            levels = self._levels(definition, type_, used)
            orders = [self._axis(id_).order for id_ in used]
            for row in alike:
                try:
                    at = tuple(order[position] for order, position in zip(orders, row[5:9], strict=False))
                except KeyError:
                    raise ValueError("an entry has no key") from None
                leaf, kind = _scalar(row[9:])
                if isinstance(leaf, UnreadValue):  # (a date or a duration)
                    leaf, plain = {"type": kind, **json.loads(leaf.stored)}, False
                paths.append((at, levels, leaf))
        paths.sort(key=lambda path: path[0])
        array = self._is_array([axis for axis in entries[0][1:5] if axis is not None])
        return _finished(_nested(paths, 0), plain=plain, array=array)

    def _is_array(self, axes: list[int]) -> bool:
        return self._axis(axes[-1]).kind == "integer"

    def _read_lists(self, stored: dict[_Head, tuple]) -> None:
        """Add the values that are stored as one list of numbers over all their keys; *stored* has the id, the type and the
        axes of each."""
        self._read_axes({id_ for _, _, *axes in stored.values() for id_ in axes})

        def size(head: _Head) -> int:
            return math.prod(len(self._axes[id_].keys) for id_ in stored[head][2:] if id_ in self._axes)

        for some in _in_parts(stored, size, _NUMBERS_AT_A_TIME):
            numbers = {row[0]: row[1:] for row in self._rows(
                'select array_id, "values", values_int from value_array_current where array_id in (select unnest(?))',
                [stored[head][0] for head in some])}
            for head in some:
                array, type_, *axes = stored[head]
                used = [id_ for id_ in axes if id_ is not None]
                floats, whole_numbers = numbers.pop(array)
                leaves = whole_numbers if floats is None else floats
                self._add(head, "map", lambda head=head, type_=type_, used=used, leaves=leaves: (
                    self._map_of_list(head.definition, type_, used, leaves)))

    def _map_of_list(self, definition: int, type_: int | None, axes: list[int], leaves: list) -> tuple[Any, str]:
        levels = self._levels(definition, type_, axes)
        if math.prod(len(keys) for _, _, keys in levels) != len(leaves):
            raise ValueError("it does not have one number for each of its keys")
        places = [self._axis(id_).places for id_ in axes]

        def under(depth: int, first: int, length: int) -> MapValue:
            name, key_type, keys = levels[depth]
            step = length // len(keys)
            starts = range(len(keys)) if places[depth] is None else places[depth]
            if depth < len(levels) - 1:
                return MapValue(name, key_type, keys, [under(depth + 1, first + step * at, step) for at in starts])
            part = leaves if length == len(leaves) else leaves[first : first + length]
            return MapValue(name, key_type, keys, part if places[depth] is None else [part[at] for at in starts])

        return _finished(under(0, 0, len(leaves)), plain=True, array=self._is_array(axes))


def _in_parts(items: Iterable[_T], size: Callable[[_T], int], most: int) -> Iterator[list[_T]]:
    """The *items* in their order, in parts that together are not larger than *most*, but for a larger one alone, and have at
    most :data:`_IDS_PER_QUERY` items."""
    part: list[_T] = []
    held = 0
    for item in items:
        of_item = size(item)
        if part and (held + of_item > most or len(part) == _IDS_PER_QUERY):
            yield part
            part, held = [], 0
        part.append(item)
        held += of_item
    if part:
        yield part


# -- the stored forms ----------------------------------------------------------------------------------------


def _scalar(payload: Sequence) -> tuple[Any, str | None]:
    """The value and type of one stored number, text or boolean; a date or duration, which no parameter takes, in the
    form in which a Spine database has it. ``ValueError`` for anything else."""
    kind, *columns = payload
    if kind == "cleared":
        return None, None
    at = {"float": 0, "int": 1, "bool": 2, "string": 3, "date_time": 4}.get(kind)
    if at is not None and columns[at] is not None:
        value = columns[at]
        return (value, scalar_type(value)) if at < 4 else (_kept(value.isoformat()), kind)
    if kind == "duration":
        return _kept(_duration(columns[5] or 0, columns[6] or 0)), kind
    raise ValueError(f"a value of the kind '{kind}'" if at is None else f"the {kind} is missing")


def _kept(text: str) -> UnreadValue:
    return UnreadValue(json.dumps({"data": text}).encode())


def _duration(months: int, microseconds: int) -> str:
    """A duration as Spine writes it, in its largest whole unit: ``1Y``, ``3M``, ``2D``, ``90m``."""
    if months and not microseconds:
        return f"{months // 12}Y" if months % 12 == 0 else f"{months}M"
    for unit, seconds in (("D", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        if not months and microseconds % (seconds * 1_000_000) == 0:
            return f"{microseconds // (seconds * 1_000_000)}{unit}"
    raise ValueError(f"a duration of {months} months and {microseconds} microseconds")


def _nested(paths: list[tuple], depth: int) -> MapValue:
    """The map of its leaves, each ``(the place of its key at each level, the levels, the leaf)``, in the order of the
    places."""
    name, key_type, keys = max((levels for _, levels, _ in paths), key=len)[depth]
    found: list[tuple[Any, Any]] = []
    for place, group in groupby(paths, key=lambda path: path[0][depth]):
        below = list(group)
        ends = [path for path in below if len(path[0]) == depth + 1]
        if ends and len(ends) < len(below):
            raise ValueError(f"the key '{keys[place]}' has both a value and keys below it")
        found += [(keys[place], leaf) for _, _, leaf in ends] or [(keys[place], _nested(below, depth + 1))]
    return MapValue(name, key_type, [key for key, _ in found], [leaf for _, leaf in found])


def _finished(value: MapValue, *, plain: bool, array: bool) -> tuple[Any, str]:
    """The value and type of a map that was read. *array*: its last level is the numbering of an array. One that holds
    an array below a key, or (not *plain*) a date or a duration, is kept unread, as from a Spine database."""
    if not array:
        return (value if plain else UnreadValue(_as_stored(value))), "map"
    whole = _with_arrays(value)
    if isinstance(whole, ArrayValue):
        return (whole if plain else UnreadValue(_as_stored(whole))), "array"
    return UnreadValue(_as_stored(whole)), "map"


def _with_arrays(value: MapValue) -> MapValue | ArrayValue:
    if value.values and isinstance(value.values[0], MapValue):
        return MapValue(value.index_name, value.key_type, value.indexes, [_with_arrays(leaf) for leaf in value.values])
    first = value.values[0]
    type_ = first["type"] if isinstance(first, dict) else scalar_type(first)
    return ArrayValue("i", type_, value.values)


def _as_stored(value: Any) -> bytes:
    """A value in the form in which a Spine database has it, for the tools that show what is kept unread."""
    if isinstance(value, UnreadValue):
        return value.stored

    def node(value: Any) -> Any:
        if isinstance(value, ArrayValue):
            return {"type": "array", "value_type": value.value_type,
                    "data": [leaf["data"] if isinstance(leaf, dict) else leaf for leaf in value.values]}
        if isinstance(value, MapValue):
            return {"type": "map", "index_type": value.key_type, "index_name": value.index_name,
                    "data": [[key, node(leaf)] for key, leaf in zip(value.indexes, value.values, strict=True)]}
        return value

    whole = node(value)
    if isinstance(whole, dict):
        del whole["type"]  # (the type of a whole value stands beside it)
    return json.dumps(whole).encode()
