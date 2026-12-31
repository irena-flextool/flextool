"""A changed input: :class:`InputChange` makes a new :class:`~flextool.input_data._data.InputData` of another.

The engine sees some of the input under other classes and entities than the user gave it (a storage as a node). A step
that does this knows its rules; here is only what every step needs: added classes, entities, definitions and values,
and removed entities and values.
The new object shares every table that did not change, and a changed one is a
:class:`~flextool.input_data._data.SharedRows`: a value under another entity is a row over the same numbers and keys.
The first object, and the facts of the source in ``whole``, stay as they are.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from flextool.input_data._builder import _Collector, _KeyLists, scalar_type
from flextool.input_data._data import (
    ArrayValue,
    ByName,
    ClassInfo,
    Definition,
    InputData,
    MapValue,
    MapView,
    ParameterKey,
    SharedRows,
    UnreadValue,
    ValueTable,
)

#: A row of a changed parameter: the positions of the entity and the alternative, the table and the row in it. The
#: table is ``None`` for a made value, whose row is one of the change's own.
_Row = tuple[int, int, ValueTable | None, int]


class InputChange:
    """Collects the changes of *data*; :meth:`build` gives the changed input.

    Added entities and rows come after those that are there, in the order in which they are added."""

    def __init__(self, data: InputData) -> None:
        self._data = data
        self._classes = dict(data.classes)
        self._definitions = dict(data.definitions)
        self._active: dict[str, list[ByName]] = {}
        self._names: dict[str, list[ByName]] = {}
        self._positions: dict[str, dict[ByName, int]] = {}
        self._alternatives = {name: at for at, name in enumerate(data._alternative_names)}
        self._rows: dict[ParameterKey, list[_Row]] = {}
        # The values that are not in a table yet, of all parameters.
        self._made = _Collector(_KeyLists())
        self._made_count = 0

    def add_class(self, name: str, dimensions: Sequence[str]) -> None:
        """Add a class, unless the input has it."""
        if name not in self._classes:
            self._classes[name] = ClassInfo(name, tuple(dimensions), active_by_default=True, installed=False)

    def add_entity(self, entity_class: str, byname: ByName) -> None:
        """Add an active entity."""
        if entity_class not in self._classes:
            raise KeyError(f"no class '{entity_class}' in the input")
        if entity_class not in self._active:
            self._active[entity_class] = list(self._data._active.get(entity_class, ()))
        self._active[entity_class].append(byname)
        names, positions = self._entities(entity_class)
        positions[byname] = len(names)
        names.append(byname)

    def remove_entities(self, entity_class: str, entities: Collection[ByName], keep: Collection[str] = ()) -> None:
        """Switch these entities off: they are not active, and have values of the parameters in *keep* only."""
        if entity_class not in self._active:
            self._active[entity_class] = list(self._data._active.get(entity_class, ()))
        self._active[entity_class] = [name for name in self._active[entity_class] if name not in entities]
        for parameter in self._parameters(entity_class):
            if parameter not in keep:
                self.remove_values(entity_class, parameter, entities)

    def copy_entity(self, entity_class: str, source: ByName, target: ByName, without: Collection[str] = ()) -> None:
        """Add the active entity *target* with the values of *source* (the same numbers and keys), except those of the
        parameters in *without*."""
        self.add_entity(entity_class, target)
        for parameter in self._parameters(entity_class):
            if parameter in without or not self._has_values(entity_class, parameter, [source]):
                continue
            at = self._entities(entity_class)[1][source]
            for row in [row for row in self._rows_of(entity_class, parameter) if row[0] == at]:
                self._add(entity_class, parameter, target, *row[1:])

    def define(self, definition: Definition) -> None:
        """Add a parameter, or define it anew: then it has no values."""
        key = (definition.entity_class, definition.name)
        self._definitions[key] = replace(definition, installed=False)
        self._rows[key] = []

    def remove_values(self, entity_class: str, parameter: str, entities: Collection[ByName]) -> None:
        """Remove the values of these entities."""
        if not self._has_values(entity_class, parameter, entities):
            return
        names, _ = self._entities(entity_class)
        rows = self._rows_of(entity_class, parameter)
        rows[:] = [row for row in rows if names[row[0]] not in entities]

    def share_value(
        self, entity_class: str, parameter: str, byname: ByName, table: ValueTable | SharedRows, row: int
    ) -> None:
        """Give the entity the value in *row* of *table* (one of the input): the same numbers and keys."""
        place = (table, row) if isinstance(table, ValueTable) else table.places[row]
        self._add(entity_class, parameter, byname, int(table.alternative[row]), *place)

    def add_value(
        self,
        entity_class: str,
        parameter: str,
        byname: ByName,
        value: Any,
        alternative: str | None = None,
        origin: str | None = None,
    ) -> None:
        """Give the entity a *value*: a number, a text, a boolean, ``None`` (a null), an array or a map. A map of a table
        (:class:`~flextool.input_data._data.MapView`) keeps its place there. *alternative* is ``None`` for a value
        that is in none, *origin* ``TIME_SERIES`` for new numbers of a map that is stored as a time series."""
        at = -1 if alternative is None else self._alternatives[alternative]
        place = value.place if isinstance(value, MapView) else None
        if place is not None:
            self._add(entity_class, parameter, byname, at, *place)
            return
        self._add(entity_class, parameter, byname, at, None, self._made_count)
        value = value.copied() if isinstance(value, MapView) else value
        self._made.add(self._made_count, 0, value, _type_of(value), origin)
        self._made_count += 1

    def build(self) -> InputData:
        """The changed input. The change is used up."""
        data, made = self._data, self._made.table((), (), ())
        names = {**data._entity_names, **{cls: tuple(found) for cls, found in self._names.items()}}
        tables = dict(data.tables)
        for key, rows in self._rows.items():
            if not rows:
                tables.pop(key, None)
                continue
            entity, alternative, sources, places = zip(*rows, strict=True)
            tables[key] = SharedRows(
                self._classes[key[0]].dimensions,
                names.get(key[0], ()),
                data._alternative_names,
                np.array(entity, np.int32),
                np.array(alternative, np.int32),
                [(made if table is None else table, at) for table, at in zip(sources, places, strict=True)],
            )
        return replace(
            data,
            classes=self._classes,
            definitions=self._definitions,
            tables=tables,
            _active={**data._active, **self._active},
            _entity_names=names,
        )

    def _entities(self, entity_class: str) -> tuple[list[ByName], dict[ByName, int]]:
        """The names of the class's entities and the position of each."""
        if entity_class not in self._names:
            names = self._names[entity_class] = list(self._data._entity_names.get(entity_class, ()))
            self._positions[entity_class] = {name: at for at, name in enumerate(names)}
        return self._names[entity_class], self._positions[entity_class]

    def _parameters(self, entity_class: str) -> list[str]:
        return [name for of_class, name in self._definitions if of_class == entity_class]

    def _has_values(self, entity_class: str, parameter: str, entities: Collection[ByName]) -> bool:
        """Whether one of these entities has a value: a table without one is not taken apart."""
        key, positions = self._key(entity_class, parameter), self._entities(entity_class)[1]
        wanted = [positions[name] for name in entities if name in positions]
        if key in self._rows:
            return any(row[0] in wanted for row in self._rows[key])
        table = self._data.tables.get(key)
        return table is not None and bool(np.isin(table.entity, wanted).any())

    def _key(self, entity_class: str, parameter: str) -> ParameterKey:
        if (entity_class, parameter) not in self._definitions:
            raise KeyError(f"no parameter '{parameter}' of class '{entity_class}' in the input")
        return entity_class, parameter

    def _rows_of(self, entity_class: str, parameter: str) -> list[_Row]:
        key = self._key(entity_class, parameter)
        if key not in self._rows:
            table = self._data.tables.get(key)
            places = (
                ()
                if table is None
                else table.places
                if isinstance(table, SharedRows)
                else [(table, row) for row in range(table.height)]
            )
            self._rows[key] = [
                (int(table.entity[row]), int(table.alternative[row]), *place) for row, place in enumerate(places)
            ]
        return self._rows[key]

    def _add(
        self, entity_class: str, parameter: str, byname: ByName, alternative: int, table: ValueTable | None, row: int
    ) -> None:
        rows = self._rows_of(entity_class, parameter)
        rows.append((self._entities(entity_class)[1][byname], alternative, table, row))


def _type_of(value: Any) -> str | None:
    """The stored type of a made value."""
    if isinstance(value, MapValue):
        return "map"
    if isinstance(value, ArrayValue):
        return "array"
    return "unread" if isinstance(value, UnreadValue) else scalar_type(value)
