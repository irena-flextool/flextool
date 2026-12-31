"""Read a Spine database into an :class:`~flextool.input_data._data.InputData`.

The database is opened once, read-only and without the scenario and alternative filters of its URL, and closed before
:func:`load_input` returns or raises. The scenario's values are chosen in FlexTool's own code by the rules of Spine's
scenario filter (:mod:`flextool.input_data._scenario_rules`), so that the facts of the whole database come from the same
open. Values are read through the public query attributes of ``DatabaseMapping`` (``*_sq``, through which the renamers of
the URL act), never as its mapped items, and parsed a few at a time without spinedb-api's value objects: the stored
texts of a large input take many times the memory of its numbers. The value transformers of the URL change them first
(:func:`_transformed`).
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from operator import itemgetter
from typing import Any, Literal, NamedTuple

import numpy as np
from spinedb_api import Array, DateTime, Duration, SpineDBAPIError, SpineDBVersionError, from_database, to_database
from spinedb_api.filters.value_transformer import _transform  # (its rules, without its limit: open_read_only)
from spinedb_api.parameter_value import IndexedValue
from sqlalchemy import select

from flextool._errors import FlexToolConfigError
from flextool.input_data import _database_checks
from flextool.input_data._builder import WHOLE_PARAMETERS, InputBuilder, scalar_type
from flextool.input_data._data import (
    TIME_SERIES,
    ArrayValue,
    ByName,
    InputData,
    MapValue,
    ParameterGroup,
    ParameterKey,
    SourceDetails,
    UnreadValue,
)
from flextool.input_data._scenario_rules import active_entities, winners
from flextool.input_data._time_series_maps import _as_map_json
from flextool.update_flextool.db_handle import database_url, open_read_only, scenario_names, url_filters
from flextool.update_flextool.shipped_schema import shipped_schema

_logger = logging.getLogger(__name__)

#: How many stored values are in memory at a time (an hourly year of a map is about 0.4 MB of text), and how many ids
#: one query names.
_ROWS_AT_A_TIME = 16
_IDS_PER_QUERY = 900

#: What a stored value that does not decode can raise while it is read (``ValueError``: no JSON, or a key that is no
#: number or date).
_DECODE_ERRORS = (
    SpineDBAPIError,
    ValueError,
    KeyError,
    TypeError,
    IndexError,
    AttributeError,
    ArithmeticError,
    RecursionError,
)

#: The type of a value that cannot be read and has none: without one it would be a null.
_NO_TYPE = "unread"


def load_input(
    source: str | os.PathLike[str],
    scenario: str | None = None,
    *,
    alternatives: Literal["scenario", "all"] = "scenario",
    parameters: Iterable[str | ParameterKey] | Literal["names"] | None = None,
    classes: Iterable[str] | None = None,
    lock_timeout: float | None = None,
    refuse_changed_defaults: bool = False,
    for_run: bool = False,
    logger: logging.Logger | None = None,
) -> InputData:
    """The input in the database *source* (a path, a URL or the address of a Spine DB server).

    *alternatives*: ``"scenario"`` reads the active entities and the values of one scenario, named by *scenario* or by
    the scenario filter of the URL (Spine Toolbox); ``"all"`` every entity and the values of every alternative.
    *parameters* are the values to read: all, a list of classes and ``(class, parameter)`` pairs, or ``"names"`` for
    none. *classes* are the classes whose entities are read, with the classes that these are made of: all, or a list
    (an empty one for none); the values are of these classes only. Classes and definitions are read in any case, and
    with every alternative the :class:`~flextool.input_data._data.SourceDetails` too. *lock_timeout* is how many seconds
    a SQLite file that another program has locked is waited for (``None``: as long as Spine does, half an hour).
    *refuse_changed_defaults* is for the workbook export: every alternative is read, and a database whose parameter
    defaults are not FlexTool's is refused as for a scenario, but for one that only an export can put right
    (:func:`~flextool.input_data._database_checks.check_defaults`). *for_run* tells that a run is being started: the
    refusal of an older database then names the ``--migrate`` of the run command too.

    Raises ``FlexToolConfigError`` for a database that is not at this FlexTool's version and, when a scenario is read,
    for one whose parameter defaults are not FlexTool's (both before any value is read), for an unknown scenario, one without alternatives, a value that cannot be read and a key that stands twice in one map. A load of every
    alternative keeps such a value as an :class:`~flextool.input_data._data.UnreadValue` with the message."""
    if alternatives not in ("scenario", "all"):
        raise ValueError(f"alternatives must be 'scenario' or 'all', not {alternatives!r}")
    if alternatives == "all":
        if scenario is not None:
            raise ValueError("a load of all alternatives takes no scenario")
    if isinstance(source, str):
        source = database_url(source)
    if alternatives == "scenario" and scenario is None:
        scenario = _scenario_of(url_filters(source))
    wanted = _wanted(parameters, classes)
    try:
        with open_read_only(source, lock_timeout) as (db, instructions):
            version = _database_checks.check_version(db, logger or _logger, for_run=for_run)
            if alternatives == "scenario":  # (the input of a run)
                _database_checks.check_defaults(db)
            elif refuse_changed_defaults:
                _database_checks.check_defaults(db, for_export=True)
            data = _Reader(db, scenario, wanted, instructions, version).read()
    except SpineDBVersionError as exc:
        raise _database_checks.schema_refusal(os.fspath(source), exc, for_run=for_run) from None
    if alternatives == "scenario" and not data.alternatives:
        raise FlexToolConfigError("No alternatives in the scenario, i.e. empty scenario.")
    return data


def _scenario_of(filters: list[dict]) -> str:
    names = scenario_names(filters)
    if len(names) != 1:
        raise FlexToolConfigError("No scenario to read: name one, or use a database URL with one scenario filter.")
    return names[0]


def _wanted(
    parameters: Iterable[str | ParameterKey] | Literal["names"] | None, classes: Iterable[str] | None = None
) -> _Wanted:
    if isinstance(classes, str):
        raise ValueError(f"classes must be None or a list, not {classes!r}")
    entities_of = None if classes is None else frozenset(classes)
    if parameters is None:
        return _Wanted(entities_of=entities_of)
    if parameters == "names":
        return _Wanted(frozenset(), frozenset(), entities_of)
    if isinstance(parameters, str):
        raise ValueError(f"parameters must be None, 'names' or a list, not {parameters!r}")
    listed = list(parameters)
    return _Wanted(
        frozenset(p for p in listed if isinstance(p, str)),
        frozenset(tuple(p) for p in listed if not isinstance(p, str)),
        entities_of,
    )


@dataclass(frozen=True)
class _Wanted:
    """The classes and parameters whose values are read (both ``None``: all), and the classes whose entities are
    (``None``: all)."""

    classes: frozenset[str] | None = None
    parameters: frozenset[ParameterKey] | None = None
    entities_of: frozenset[str] | None = None

    @property
    def all(self) -> bool:
        return self.classes is None

    @property
    def names_only(self) -> bool:
        return not self.all and not self.classes and not self.parameters

    def among(self, known: set[ParameterKey], read_classes: frozenset[str] | None) -> frozenset[ParameterKey] | None:
        """The wanted ones of the *known* parameters; ``None`` for all. A name that is not known, or whose class is not
        one of the *read_classes*, is an error of the caller."""
        if self.all:
            return None if read_classes is None else frozenset(key for key in known if key[0] in read_classes)
        if read_classes is not None:
            unread = sorted((self.classes | {cls for cls, _ in self.parameters}) - read_classes)
            if unread:
                raise ValueError(f"values of classes whose entities are not read: {', '.join(unread)}")
        missing = [*sorted(self.classes - {cls for cls, _ in known}), *map(".".join, sorted(self.parameters - known))]
        if missing:
            raise ValueError(f"no such class or parameter: {', '.join(missing)}")
        return frozenset(key for key in known if key[0] in self.classes or key in self.parameters)


class _Head(NamedTuple):
    """A stored value without the value itself."""

    id: int
    entity: int
    alternative: int


# -- reading -------------------------------------------------------------------------------------------------


class _Reader:
    """One load of the open database *db*, which is at the data *version*."""

    def __init__(
        self, db, scenario: str | None, wanted: _Wanted, instructions: dict[int, list[dict]], version: int
    ) -> None:
        self._db = db
        self._scenario = scenario
        self._wanted = wanted
        self._instructions = instructions
        self._version = version
        self._series_stamps: dict[str, list[str]] = {}

    def read(self) -> InputData:
        db = self._db
        self._alternatives = {a.id: a.name for a in db.query(db.alternative_sq).order_by(db.alternative_sq.c.id)}
        rank = self._read_scenarios()
        self._read_definitions()
        self._read_dimensions()
        read_classes = self._classes_to_read()
        self._read_keys = self._wanted.among(
            set(self._definitions.values()) | set(shipped_schema().parameters), read_classes
        )
        self._builder = InputBuilder(
            list(self._alternatives.values()),
            self._scenarios,
            self._scenario,
            metadata={m.name: m.value for m in db.query(db.metadata_sq)},
            read=self._read_keys,
            read_classes=read_classes,
        )
        active = self._read_entities(rank)
        self._add_definitions()
        if rank is None:
            self._builder.add_details(self._read_details())
        if not self._wanted.names_only and self._entity_classes != []:
            self._read_values(rank, active)
        return self._builder.build()

    def _read_scenarios(self) -> dict[int, int] | None:
        """The rank of each alternative (by id) of the scenario; ``None`` for a load of all alternatives."""
        db = self._db
        names = {s.id: s.name for s in db.query(db.scenario_sq).order_by(db.scenario_sq.c.id)}
        ranks: dict[int, dict[int, int]] = {scenario: {} for scenario in names}
        for row in db.query(db.scenario_alternative_sq):
            ranks[row.scenario_id][row.alternative_id] = row.rank
        self._scenarios = {
            names[s]: [self._alternatives[a] for a in sorted(ranked, key=ranked.get)] for s, ranked in ranks.items()
        }
        if self._scenario is None:
            return None
        if self._scenario not in self._scenarios:
            raise FlexToolConfigError(f"The input database has no scenario '{self._scenario}'.")
        return next(ranks[s] for s, name in names.items() if name == self._scenario)

    def _read_definitions(self) -> None:
        db = self._db
        self._classes = {c.id: c for c in db.query(db.entity_class_sq).order_by(db.entity_class_sq.c.id)}
        rows = db.query(db.wide_parameter_definition_sq).order_by(db.wide_parameter_definition_sq.c.id).all()
        self._definition_rows = rows
        self._definitions: dict[int, ParameterKey] = {
            p.id: (self._classes[p.entity_class_id].name, p.name) for p in rows
        }
        for what, names in (
            ("classes", [c.name for c in self._classes.values()]),
            ("parameters", [".".join(key) for key in self._definitions.values()]),
        ):
            if twice := sorted({name for name in names if names.count(name) > 1} if len(set(names)) < len(names) else ()):
                raise FlexToolConfigError(
                    f"Two {what} of the input database have the same name: {', '.join(twice)}. A renamer in the address of the "
                    "database (a Data Transformer in Spine Toolbox) gives one of them the name of the other: change it there."
                )

    def _read_dimensions(self) -> None:
        db = self._db
        self._dimensions: dict[int, list[int]] = defaultdict(list)
        for row in db.query(db.entity_class_dimension_sq).order_by(db.entity_class_dimension_sq.c.position):
            self._dimensions[row.entity_class_id].append(row.dimension_id)

    def _classes_to_read(self) -> frozenset[str] | None:
        """The classes whose entities are read, with the classes that they are made of; ``None`` for all. Their ids in
        the database are kept for its queries."""
        self._entity_classes: list[int] | None = None
        wanted = self._wanted.entities_of
        if wanted is None:
            return None
        shipped = shipped_schema().classes
        ids = {cls.name: id_ for id_, cls in self._classes.items()}
        if missing := sorted(wanted - set(ids) - set(shipped)):
            raise ValueError(f"no such class: {', '.join(missing)}")
        found: set[int] = set()
        to_add = [ids[name] for name in wanted if name in ids]
        while to_add:
            id_ = to_add.pop()
            if id_ not in found:
                found.add(id_)
                to_add += self._dimensions[id_]
        self._entity_classes = sorted(found)
        return wanted | {self._classes[id_].name for id_ in found}

    def _of_read_classes(self, column) -> list:
        """The conditions of a query for the rows whose class (id in *column*) is read."""
        return [] if self._entity_classes is None else [column.in_(self._entity_classes)]

    def _of_read_entities(self, column) -> list:
        """The conditions of a query for the rows whose entity (id in *column*) is of a class that is read."""
        entity = self._db.entity_sq.c
        classes = self._of_read_classes(entity.class_id)
        return [column.in_(select(entity.id).where(*classes))] if classes else []

    def _add_definitions(self) -> None:
        db = self._db
        lists = {row.id: row.name for row in db.query(db.parameter_value_list_sq)}
        members: dict[str, list] = {name: [] for name in lists.values()}
        for row in db.query(db.list_value_sq).order_by(db.list_value_sq.c.index):
            name = lists[row.parameter_value_list_id]
            try:
                member = from_database(row.value, row.type)
            except _DECODE_ERRORS as exc:
                if self._scenario is not None:
                    raise
                member = UnreadValue(row.value, f"A member of the value list '{name}' could not be read: {exc}")
            members[name].append(member)
        for name, values in members.items():
            self._builder.add_value_list(name, values)
        for row in self._definition_rows:
            key = self._definitions[row.id]
            try:
                default, type_, origin = stored_value(row.default_value, row.default_type, self._series_stamps)
                if self._scenario is None:
                    default = _with_floats(default)
            except _DECODE_ERRORS as exc:
                message = f"The default value of parameter '{key[1]}' of class '{key[0]}' could not be read: {exc}"
                if self._scenario is not None:
                    raise FlexToolConfigError(message) from exc
                default, type_, origin = UnreadValue(row.default_value, message), row.default_type or _NO_TYPE, None
            self._builder.add_definition(
                *key,
                default,
                type_,
                origin=origin,
                value_list=lists.get(row.parameter_value_list_id),
                description=row.description,
            )

    def _read_entities(self, rank: dict[int, int] | None) -> set[int]:
        """Add the classes and entities; the ids of the active ones."""
        db = self._db
        for cls in self._classes.values():
            self._builder.add_class(
                cls.name,
                [self._classes[dimension].name for dimension in self._dimensions[cls.id]],
                active_by_default=bool(cls.active_by_default),
                description=cls.description,
            )
        self._bynames: dict[int, ByName] = {}
        if self._entity_classes == []:
            return set()
        entity = db.entity_sq.c
        entities = {
            e.id: (e.class_id, e.name)
            for e in db.query(entity.id, entity.class_id, entity.name)
            .filter(*self._of_read_classes(entity.class_id))
            .order_by(entity.id)
        }
        elements: dict[int, list[int]] = defaultdict(list)
        element = db.entity_element_sq
        for row in (
            db.query(element)
            .filter(*self._of_read_classes(element.c.entity_class_id))
            .order_by(element.c.entity_id, element.c.position)
        ):
            elements[row.entity_id].append(row.element_id)
        if rank is None:
            active = set(entities)
        else:
            said = db.query(
                db.entity_alternative_sq.c.entity_id,
                db.entity_alternative_sq.c.alternative_id,
                db.entity_alternative_sq.c.active,
            ).filter(*self._of_read_entities(db.entity_alternative_sq.c.entity_id))
            active = active_entities(
                {c.id: bool(c.active_by_default) for c in self._classes.values()},
                {e: cls for e, (cls, _) in entities.items()},
                elements,
                said,
                rank,
            )
        for id_, (cls, name) in entities.items():
            parts = elements.get(id_)
            self._bynames[id_] = byname = tuple(entities[part][1] for part in parts) if parts else (name,)
            self._builder.add_entity(self._classes[cls].name, byname, active=id_ in active)
        return active

    def _read_details(self) -> SourceDetails:
        """What only a load of every alternative takes from the database; a few plain tables."""
        db = self._db
        of_entities = self._entity_details() if self._entity_classes != [] else ({}, {}, {})
        types: dict[ParameterKey, list[str]] = {}
        listed = db.parameter_type_sq.c
        for row in db.query(db.parameter_type_sq).order_by(listed.parameter_definition_id, listed.type, listed.rank):
            types.setdefault(self._definitions[row.parameter_definition_id], []).append(
                f"{row.rank}d_map" if row.type == "map" else row.type
            )
        groups = {g.id: g for g in db.query(db.parameter_group_sq).order_by(db.parameter_group_sq.c.id)}
        definition = db.parameter_definition_sq.c
        in_groups = db.query(definition.id, definition.parameter_group_id).order_by(definition.id)
        return SourceDetails(
            self._version,
            tuple((m.name, m.value) for m in db.query(db.metadata_sq).order_by(db.metadata_sq.c.id)),
            {a.name: a.description for a in db.query(db.alternative_sq).order_by(db.alternative_sq.c.id)},
            {s.name: s.description for s in db.query(db.scenario_sq).order_by(db.scenario_sq.c.id)},
            *of_entities,
            {key: tuple(found) for key, found in types.items()},
            {g.name: ParameterGroup(g.priority, g.color) for g in groups.values()},
            {self._definitions[id_]: groups[group].name for id_, group in in_groups if group in groups},
        )

    def _entity_details(
        self,
    ) -> tuple[dict[str, dict[ByName, str]], dict[str, dict[ByName, str]], dict[str, dict[ByName, dict[str, bool]]]]:
        """The descriptions, the stored names and the activity of the entities, as in the ``SourceDetails``."""
        db = self._db
        descriptions: dict[str, dict[ByName, str]] = {}
        names: dict[str, dict[ByName, str]] = {}
        class_of: dict[int, str] = {}
        entity = db.entity_sq.c
        for id_, class_id, name, text in (
            db.query(entity.id, entity.class_id, entity.name, entity.description)
            .filter(*self._of_read_classes(entity.class_id))
            .order_by(entity.id)
        ):
            cls, byname = self._classes[class_id].name, self._bynames[id_]
            class_of[id_] = cls
            if self._dimensions[class_id]:
                names.setdefault(cls, {})[byname] = name
            if text:
                descriptions.setdefault(cls, {})[byname] = text
        activity: dict[str, dict[ByName, dict[str, bool]]] = {}
        said = db.entity_alternative_sq.c
        rows = (
            db.query(said.entity_id, said.alternative_id, said.active)
            .filter(*self._of_read_entities(said.entity_id))
            .order_by(said.entity_id, said.id)
        )
        same: dict[tuple, dict[str, bool]] = {}  # (most entities say the same: one object for all of them)
        for id_, of_entity in groupby(rows, key=itemgetter(0)):
            stated = tuple((self._alternatives[alternative], bool(active)) for _, alternative, active in of_entity)
            activity.setdefault(class_of[id_], {})[self._bynames[id_]] = same.setdefault(stated, dict(stated))
        return descriptions, names, activity

    def _read_values(self, rank: dict[int, int] | None, active: set[int]) -> None:
        """Choose the values without reading them, then read those: the scenario's, and the facts of the whole
        database."""
        sq = self._db.parameter_value_sq
        heads: dict[int, list[_Head]] = defaultdict(list)
        # (by id, so that the values of equal entities and alternatives come in the same order on every system)
        rows = self._db.query(sq.c.id, sq.c.parameter_definition_id, sq.c.entity_id, sq.c.alternative_id, sq.c.type)
        for row in rows.filter(*self._of_read_classes(sq.c.entity_class_id)).order_by(sq.c.id):
            heads[row.parameter_definition_id].append(_Head(row.id, row.entity_id, row.alternative_id))
            self._builder.note_stored(
                *self._definitions[row.parameter_definition_id],
                self._bynames[row.entity_id],
                self._alternatives[row.alternative_id],
                null=row.type is None,
            )
        for definition, key in self._definitions.items():
            of_parameter = heads.pop(definition, None)
            if of_parameter is None:
                continue
            if self._read_keys is None or key in self._read_keys:
                chosen = of_parameter if rank is None else winners(of_parameter, rank, active)
                self._read_parameter(key, chosen, self._instructions.get(definition))
            if key in WHOLE_PARAMETERS:
                self._read_whole_parameter(key, of_parameter, self._instructions.get(definition))

    def _read_parameter(self, key: ParameterKey, heads: Sequence[_Head], instructions: list[dict] | None) -> None:
        for head, stored, stored_type in self._stored(heads):
            byname, alternative = self._bynames[head.entity], self._alternatives[head.alternative]
            try:
                stored, stored_type = _transformed(stored, stored_type, instructions)
                value, type_, origin = stored_value(stored, stored_type, self._series_stamps)
                self._builder.add_value(*key, byname, alternative, value, type_, origin)
            except FlexToolConfigError as exc:  # (a key that stands twice)
                self._keep_unread(key, byname, alternative, stored, stored_type, exc)
            except _DECODE_ERRORS as exc:
                error = FlexToolConfigError(
                    "Input data found in a parameter could not be read."
                    f"\nEntity class: {key[0]}"
                    f"\nEntity: {','.join(byname)}"
                    f"\nAlternative: {alternative}"
                    f"\nParameter: {key[1]}"
                    f"\nParameter type: {stored_type}"
                    f"\nReason: {_spine_error(stored, stored_type) or exc}"
                )
                error.__cause__ = exc
                self._keep_unread(key, byname, alternative, stored, stored_type, error)

    def _keep_unread(
        self, key: ParameterKey, byname: ByName, alternative: str, stored: bytes, type_: str | None, error: Exception
    ) -> None:
        """Keep a value that cannot be used with the *error* as its message; in the load of a scenario, raise it."""
        if self._scenario is not None:
            raise error
        self._builder.add_value(*key, byname, alternative, UnreadValue(stored, str(error)), type_ or _NO_TYPE)

    def _read_whole_parameter(self, key: ParameterKey, heads: Sequence[_Head], instructions: list[dict] | None) -> None:
        for head, stored, stored_type in self._stored(heads):
            byname, alternative = self._bynames[head.entity], self._alternatives[head.alternative]
            try:
                stored, stored_type = _transformed(stored, stored_type, instructions)
                self._builder.add_whole_value(
                    *key, byname, alternative, *stored_value(stored, stored_type, self._series_stamps)
                )
            except _DECODE_ERRORS:  # it may belong to another scenario: only a value of this one stops the run
                self._builder.add_whole_value(*key, byname, alternative, UnreadValue(stored), stored_type)

    def _stored(self, heads: Sequence[_Head]) -> Iterator[tuple[_Head, bytes, str | None]]:
        """The stored form and type of each value, a few in memory at a time."""
        sq = self._db.parameter_value_sq
        by_id = {head.id: head for head in heads}
        ids = sorted(by_id)
        for first in range(0, len(ids), _IDS_PER_QUERY):
            query = self._db.query(sq.c.id, sq.c.value, sq.c.type).filter(
                sq.c.id.in_(ids[first : first + _IDS_PER_QUERY])
            )
            for id_, stored, stored_type in query.yield_per(_ROWS_AT_A_TIME):
                yield by_id[id_], stored, stored_type


# -- the stored forms ----------------------------------------------------------------------------------------


def _transformed(stored: bytes, type_: str | None, instructions: list[dict] | None) -> tuple[bytes, str | None]:
    """The stored form and type of a value after the *instructions* of the value transformers of the URL."""
    return to_database(_transform(from_database(stored, type_), instructions)) if instructions else (stored, type_)


def stored_value(
    stored: bytes | None, type_: str | None, stamps_seen: dict[str, list[str]]
) -> tuple[Any, str | None, str | None]:
    """``(value, type, origin)`` of a stored value, as :meth:`InputBuilder.add_value` takes them. Raises one of
    :data:`_DECODE_ERRORS`."""
    parsed = None if stored is None else json.loads(stored)
    if parsed is None:
        return None, None, None
    if not isinstance(parsed, dict):
        if isinstance(parsed, list):
            raise ValueError("a list is no parameter value")
        if type_ in (None, "float", "str", "bool"):
            return parsed, type_ or scalar_type(parsed), None
    elif type_ is None:
        raise ValueError("a value without a type is no number, text or boolean")
    origin = None
    if type_ == "time_series" or type_ == "map" and b'"time_series"' in stored:
        as_map = _as_map_json(parsed, type_, stamps_seen)
        if as_map is not None:
            parsed, type_, origin = as_map, "map", TIME_SERIES
    value = map_value(parsed) if type_ == "map" else _array_value(parsed) if type_ == "array" else None
    if value is None:  # (kept as stored, but for the time series in it that are maps)
        value = UnreadValue(stored if origin is None else json.dumps(parsed).encode())
    return value, type_, origin


def _with_floats(default: Any) -> Any:
    """A default with its whole numbers as floats, the form that the values have."""
    if isinstance(default, MapValue):
        return replace(default, values=[_with_floats(value) for value in default.values])
    return float(default) if type(default) is int else default


def map_value(node: dict) -> MapValue | None:
    """The map of its stored form; ``None`` when it holds something that is neither a map, a number nor a text."""
    data = node["data"]
    keys, leaves = (
        (list(data), list(data.values()))
        if isinstance(data, dict)
        else ([key for key, _ in data], [leaf for _, leaf in data])
    )
    if any(type(leaf) is dict for leaf in leaves):
        for at, leaf in enumerate(leaves):
            if type(leaf) is dict:
                branch = map_value(leaf) if leaf["type"] == "map" else None
                if branch is None:
                    return None
                leaves[at] = branch
    key_type = node["index_type"]
    return MapValue(node.get("index_name") or "x", key_type, map_keys(key_type, keys), leaves)


def _array_value(node: dict) -> ArrayValue | None:
    value_type = node.get("value_type", "float")
    if value_type not in ("float", "str"):
        return None
    convert = float if value_type == "float" else str
    return ArrayValue(
        node.get("index_name", "i"), value_type, [value if value is None else convert(value) for value in node["data"]]
    )


def map_keys(key_type: str, keys: list) -> list:
    """The *keys* of one map as a :class:`~flextool.input_data._data.MapValue` has them; an error of :data:`_DECODE_ERRORS`
    for one that is no *key_type*."""
    if key_type == "str":
        return keys if all(type(key) is str for key in keys) else [str(key) for key in keys]
    if key_type == "float":
        return [float(key) for key in keys]
    if key_type in ("date_time", "duration"):  # one form of each, whichever the database holds
        convert = DateTime if key_type == "date_time" else Duration
        return [str(convert(key)) for key in keys]
    raise ValueError(f"unknown index_type '{key_type}'")


def key_text(key_type: str, key: Any) -> str:
    """One map key or array entry of a value that is kept unread, as a text in the form that :func:`map_keys` gives it; as it
    is stored when it is no *key_type*."""
    try:
        return str(map_keys(key_type, [key])[0])
    except _DECODE_ERRORS:
        return str(key)


def map_with_repeats(value: UnreadValue) -> MapValue | None:
    """The map that is kept unread because a key stands twice in it, with every one of its rows; ``None`` for a value
    that does not decode or that holds something that is neither a map, a number nor a text."""
    try:
        read = map_value(json.loads(value.stored))
    except _DECODE_ERRORS:
        return None
    return None if read is None else _with_floats(read)


def as_stored(value: UnreadValue, type_: str | None) -> Any:
    """An unread value without a problem (it has a type that no parameter takes), decoded: a series, a time pattern or a
    map as a ``MapValue``, an array as an ``ArrayValue``, a datetime (also as a key) in ISO form, ``2020-01-01T00:00:00``,
    and a duration as its text."""

    def own(read: Any) -> Any:
        if isinstance(read, np.generic):
            read = read.item()
        if isinstance(read, DateTime):
            read = read.value
        if isinstance(read, IndexedValue):
            entries = [own(entry) for entry in read.values]
            if isinstance(read, Array):
                return ArrayValue(read.index_name, "str", entries)
            return MapValue(read.index_name, "str", [own(key) for key in read.indexes], entries)
        if isinstance(read, (datetime.date, datetime.time)):
            return read.isoformat()
        return read if isinstance(read, (str, int, float, bool)) or read is None else str(read)

    return own(from_database(value.stored, type_))


def as_far_as_read(value: UnreadValue, kind: str | None) -> MapValue | ArrayValue | str | UnreadValue:
    """What can be read of an unread map or array (it holds something that no parameter takes, or belongs to another
    scenario and does not decode): its keys and the entries of an array in the form of the keys of a map that is read, a
    date-time or duration as its text, its numbers; ``None`` for the rest."""

    def read(node: Any, kind: str | None) -> Any:
        if kind == "array":
            value_type = node.get("value_type", "str")
            return ArrayValue("i", "str", [key_text(value_type, entry) for entry in node["data"]])
        data = node["data"]
        if kind != "map":
            return data if kind in ("date_time", "duration") else None
        entries = list(data.items() if isinstance(data, dict) else data)
        key_type = node.get("index_type", "str")
        return MapValue(node.get("index_name") or "x", key_type, [key_text(key_type, key) for key, _ in entries], [
            read(under, under.get("type")) if isinstance(under, dict) else float(under) if isinstance(under, int) else under
            for _, under in entries])

    try:
        return read(json.loads(value.stored), kind) or value
    except (ValueError, KeyError, TypeError, AttributeError):
        return value


def _spine_error(stored: bytes, type_: str | None) -> Exception | None:
    """What spinedb-api says of a value that cannot be read, for the message."""
    try:
        from_database(stored, type_)
    except Exception as exc:  # noqa: BLE001 - whatever it raises is the reason
        return exc
    return None
