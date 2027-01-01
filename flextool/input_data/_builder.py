"""What a loader writes to: :class:`InputBuilder` makes the :class:`~flextool.input_data._data.InputData`.

The rules that hold for every input format are here: how values are stored and which of them share a key list, their
order, the errors of a key that stands twice in one map and of a NaN, what is kept of the whole database, and the shipped classes
and definitions that the source lacks.

A loader (or a test) adds the classes and entities first, in the source's order, then the values, each as the object
gives it back: a number, a text, a boolean, ``None``, :class:`~flextool.input_data._data.MapValue`,
:class:`~flextool.input_data._data.ArrayValue` or :class:`~flextool.input_data._data.UnreadValue`. The values may come
in any order.
"""

from __future__ import annotations

import hashlib
import json
import math
from array import array
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import polars as pl

from flextool._errors import FlexToolConfigError
from flextool.input_data._data import (
    BOOLEAN,
    EMPTY,
    NULL,
    NUMBER,
    SCALAR,
    TEXT,
    TIME_SERIES,
    ArrayValue,
    ByName,
    ClassInfo,
    Definition,
    InputData,
    KeyLevel,
    KeyList,
    MapValue,
    ParameterKey,
    SourceDetails,
    UnreadValue,
    ValueTable,
    WhatWasRead,
    WholeDatabase,
)

#: The parameters whose values in every alternative the input checks ask for: they hold the periods and time steps of
#: the whole database.
WHOLE_PARAMETERS: tuple[ParameterKey, ...] = (
    ("timeline", "timestep_duration"),
    ("model", "periods_available"),
    ("solve", "period_timeset"),
    ("solve", "years_represented"),
    ("solve", "stochastic_branches"),
    ("solve", "realized_periods"),
    ("solve", "invest_periods"),
    ("solve", "realized_invest_periods"),
    ("solve", "plans_to_lower_solve_periods"),
)

_SEPARATOR = "\x1f"
_NUMBER_TYPES = frozenset({float, int})


class RepeatedKeyError(ValueError):
    """A key stands twice in one map."""


class NotANumberError(ValueError):
    """A value is NaN, or has one at the key that the error names."""


class _KeyLists:
    """The key lists of an input: one per distinct list of keys, labels and key types."""

    def __init__(self) -> None:
        self.lists: list[KeyList] = [SCALAR]
        self._position: dict[tuple, int] = {}
        self._repeated: dict[int, str] = {}  # the first key that stands twice, by position

    def of_array(self, level: KeyLevel, length: int) -> int:
        known = ("array", level, length)
        if known not in self._position:
            self._add(
                known, KeyList("array", (level,), pl.DataFrame({"k0": np.arange(length, dtype=np.int64)}), length)
            )
        return self._position[known]

    def of_map(self, value: MapValue, *, may_repeat: bool) -> tuple[int, list]:
        """``(position of the key list, the leaves in its order)`` of a map. :class:`RepeatedKeyError` unless
        *may_repeat*."""
        if not any(type(leaf) is MapValue for leaf in value.values):
            level = KeyLevel(value.index_name, value.key_type)
            known = ("map", level, len(value.indexes), _digest([value.indexes]))
            if known not in self._position:
                self._add(
                    known,
                    KeyList(
                        "map", (level,), pl.DataFrame([_key_column(0, value.indexes, (level,))]), len(value.indexes)
                    ),
                    _first_repeated(value.indexes),
                )
            position, leaves = self._position[known], value.values
        else:
            position, leaves = self._of_nested(value)
        if not may_repeat and position in self._repeated:
            raise RepeatedKeyError(self._repeated[position])
        return position, leaves

    def _of_nested(self, value: MapValue) -> tuple[int, list]:
        paths: list[tuple] = []
        leaves: list = []
        branches: dict[tuple, KeyLevel] = {}
        repeated: list[str] = []
        _walk(value, (), paths, leaves, branches, repeated)
        by_depth: list[list[KeyLevel]] = [[] for _ in range(max(map(len, branches)) + 1)]
        for path, level in branches.items():
            if level not in by_depth[len(path)]:
                by_depth[len(path)].append(level)
        levels = tuple(found[0] for found in by_depth)
        columns = [[path[depth] if depth < len(path) else None for path in paths] for depth in range(len(levels))]
        differing = (
            None
            if all(len(found) == 1 for found in by_depth)
            else {tuple(map(str, path)): level for path, level in branches.items()}
        )
        known = ("map", levels, len(paths), _digest(columns), None if differing is None else tuple(differing.items()))
        if known not in self._position:
            frame = pl.DataFrame([_key_column(depth, column, by_depth[depth]) for depth, column in enumerate(columns)])
            self._add(known, KeyList("map", levels, frame, len(paths), differing), repeated[0] if repeated else None)
        return self._position[known], leaves

    def _add(self, known: tuple, keys: KeyList, repeated: str | None = None) -> None:
        self._position[known] = len(self.lists)
        if repeated is not None:
            self._repeated[len(self.lists)] = repeated
        self.lists.append(keys)


def _walk(value: MapValue, path: tuple, paths: list, leaves: list, branches: dict, repeated: list) -> None:
    """Add the leaves of *value* with the keys that lead to each, and the level of each branch."""
    branches[path] = KeyLevel(value.index_name, value.key_type)
    twice = _first_repeated(value.indexes)
    if twice is not None:
        repeated.append(twice)
    if not value.indexes and path:
        paths.append(path)
        leaves.append(value)
    for key, leaf in zip(value.indexes, value.values, strict=True):
        if type(leaf) is MapValue:
            _walk(leaf, (*path, key), paths, leaves, branches, repeated)
        else:
            paths.append((*path, key))
            leaves.append(leaf)


def _first_repeated(keys: Sequence) -> str | None:
    if len(set(keys)) == len(keys):
        return None
    seen = set()
    return next(str(key) for key in keys if key in seen or seen.add(key))


def _first_nan(leaves: list) -> int | None:
    """The place of the first NaN among the *leaves*."""
    try:
        if not math.isnan(sum(leaves)):  # (the common case of a long series; infinite numbers can give a NaN too)
            return None
    except (TypeError, OverflowError):  # texts and nulls, or a whole number that no float can hold
        pass
    return next((at for at, leaf in enumerate(leaves) if isinstance(leaf, float) and math.isnan(leaf)), None)


def _digest(columns: Iterable[list]) -> bytes:
    """A digest of lists of keys: the lists themselves would hold every key as a Python text."""
    out = hashlib.blake2b(digest_size=16)
    for column in columns:
        try:
            text = _SEPARATOR.join(column)
            plain = text.count(_SEPARATOR) == max(len(column) - 1, 0)
        except TypeError:  # number keys, or null below a short branch
            plain = False
        out.update((text if plain else json.dumps(column)).encode("utf-8", "surrogatepass"))
        out.update(b"\x1e")
    return out.digest()


def _key_column(depth: int, keys: list, levels: Iterable[KeyLevel]) -> pl.Series:
    if all(level.key_type == "float" for level in levels):
        return pl.Series(f"k{depth}", keys, dtype=pl.Float64)
    return pl.Series(f"k{depth}", [key if key is None else str(key) for key in keys], dtype=pl.String)


class _Collector:
    """The values of one parameter as they come."""

    def __init__(self, key_lists: _KeyLists, *, may_repeat: bool = False, may_be_nan: Callable[[], bool] = lambda: True) -> None:
        self._key_lists = key_lists
        self._may_repeat = may_repeat
        self._may_be_nan = may_be_nan
        self._entity, self._alternative, self._key_list, self._start = array("i"), array("i"), array("i"), array("q")
        self._types: list[str | None] = []
        self._numbers = array("d")
        self._kinds: bytearray | None = None
        self._texts: dict[int, str] = {}
        self._unread: dict[int, bytes] = {}
        self._problems: dict[int, str] = {}
        self._from_series: set[int] = set()

    def add(self, entity: int, alternative: int, value: Any, type_: str | None, origin: str | None) -> None:
        start = len(self._numbers)
        position = -1
        if value is None:
            type_ = None
        elif isinstance(value, UnreadValue):
            self._unread[len(self._types)] = value.stored
            if value.problem is not None:
                self._problems[len(self._types)] = value.problem
        elif isinstance(value, MapValue):
            position, leaves = self._key_lists.of_map(value, may_repeat=self._may_repeat)
            keys = self._key_lists.lists[position].keys
            self._refuse_nan(leaves, lambda at: ", ".join(str(key) for key in keys.row(at) if key is not None))
            self._add_leaves(leaves)
        elif isinstance(value, ArrayValue):
            self._refuse_nan(value.values, lambda at: f"entry {at + 1}")
            self._add_leaves(value.values)
            position = self._key_lists.of_array(KeyLevel(value.index_name, value.value_type), len(value.values))
        else:
            self._refuse_nan([value], lambda _: "")
            self._add_leaves([value], scalar=True)
            position = 0
        if origin == TIME_SERIES:
            self._from_series.add(len(self._types))
        self._entity.append(entity)
        self._alternative.append(alternative)
        self._key_list.append(position)
        self._start.append(start)
        self._types.append(type_)

    def _refuse_nan(self, leaves: list, key_of: Callable[[int], str]) -> None:
        if (at := _first_nan(leaves)) is not None and not self._may_be_nan():
            raise NotANumberError(key_of(at))

    def _add_leaves(self, leaves: list, *, scalar: bool = False) -> None:
        first = len(self._numbers)
        if set(map(type, leaves)) <= _NUMBER_TYPES:
            self._numbers.extend(array("d", leaves))
            if self._kinds is not None:
                self._kinds.extend(bytes(len(leaves)))
            return
        numbers, kinds, texts = array("d"), bytearray(), {}
        for at, leaf in enumerate(leaves, first):
            number, kind = float("nan"), NUMBER
            if leaf is None:
                kind = NULL
            elif isinstance(leaf, str):
                kind = TEXT
                texts[at] = leaf
            elif isinstance(leaf, MapValue):
                kind = EMPTY
            elif isinstance(leaf, bool | int | float):
                number = float(leaf)  # (Spine reads a boolean inside a map as 1 or 0 too)
                kind = BOOLEAN if scalar and isinstance(leaf, bool) else NUMBER
            else:
                raise TypeError(f"a value cannot hold a {type(leaf).__name__}")
            numbers.append(number)
            kinds.append(kind)
        if self._kinds is None:
            self._kinds = bytearray(first)
        self._numbers.extend(numbers)
        self._kinds.extend(kinds)
        self._texts.update(texts)

    def table(
        self, dimensions: tuple[str, ...], entity_names: Sequence[ByName], alternative_names: Sequence[str]
    ) -> ValueTable:
        """The values, ordered by entity and alternative.  The leaves keep the order in which they came."""
        entity, alternative = np.array(self._entity, np.int32), np.array(self._alternative, np.int32)
        order = np.lexsort((alternative, entity))
        moved = {int(row): at for at, row in enumerate(order)} if self._unread or self._from_series else {}
        kinds = None if self._kinds is None else np.frombuffer(bytes(self._kinds), np.uint8)
        return ValueTable(
            dimensions,
            entity_names,
            alternative_names,
            self._key_lists.lists,
            entity[order],
            alternative[order],
            np.array(self._key_list, np.int32)[order],
            np.array(self._start, np.int64)[order],
            [self._types[row] for row in order],
            np.array(self._numbers, np.float64),
            kinds,
            self._texts,
            {moved[row]: stored for row, stored in self._unread.items()},
            {moved[row]: problem for row, problem in self._problems.items()},
            frozenset(moved[row] for row in self._from_series),
        )


class InputBuilder:
    """Collects what a loader reads; :meth:`build` gives the :class:`~flextool.input_data._data.InputData`.

    *alternatives* are all of the source in its order, *scenarios* the alternatives of each scenario from the lowest
    rank up. With a *scenario* the loader adds each value once, the one the scenario uses, and marks the entities that
    the scenario leaves out; without one it adds every value. *read* are the parameters whose values the loader reads
    and *read_classes* the classes whose entities it reads (``None``: all)."""

    def __init__(
        self,
        alternatives: Sequence[str],
        scenarios: Mapping[str, Sequence[str]],
        scenario: str | None = None,
        *,
        metadata: Mapping[str, str] | None = None,
        read: Iterable[ParameterKey] | None = None,
        read_classes: Iterable[str] | None = None,
    ) -> None:
        self._alternatives = tuple(alternatives)
        self._alternative_position = {name: at for at, name in enumerate(self._alternatives)}
        self._scenarios = {name: tuple(ranked) for name, ranked in scenarios.items()}
        self._scenario = scenario
        self._metadata = dict(metadata or {})
        self._read = None if read is None else frozenset(read)
        self._read_classes = None if read_classes is None else frozenset(read_classes)
        self._classes: dict[str, ClassInfo] = {}
        self._definitions: dict[ParameterKey, Definition] = {}
        self._value_lists: dict[str, tuple] = {}
        self._entities: dict[str, dict[ByName, int]] = {}
        self._active: dict[str, list[ByName]] = {}
        self._key_lists = _KeyLists()
        self._values: dict[ParameterKey, _Collector] = {}
        self._whole_values: dict[ParameterKey, _Collector] = {}
        self._profile_alternatives: dict[ByName, list[str]] = {}
        self._storage_alternatives: dict[ByName, list[str]] = {}
        self._details: SourceDetails | None = None

    def add_class(
        self,
        name: str,
        dimensions: Sequence[str] = (),
        *,
        active_by_default: bool = True,
        description: str | None = None,
    ) -> None:
        self._classes[name] = ClassInfo(name, tuple(dimensions), active_by_default, description)
        self._entities[name] = {}
        self._active[name] = []

    def add_entity(self, entity_class: str, byname: ByName, *, active: bool = True) -> None:
        entities = self._entities[entity_class]
        entities[byname] = len(entities)
        if active:
            self._active[entity_class].append(byname)

    def add_value_list(self, name: str, members: Sequence[Any]) -> None:
        self._value_lists[name] = tuple(members)

    def add_definition(
        self,
        entity_class: str,
        name: str,
        default: Any = None,
        default_type: str | None = None,
        *,
        origin: str | None = None,
        value_list: str | None = None,
        description: str | None = None,
    ) -> None:
        self._definitions[entity_class, name] = Definition(
            entity_class, name, default, default_type, value_list, description, default_origin=origin
        )

    def add_value(
        self,
        entity_class: str,
        parameter: str,
        byname: ByName,
        alternative: str,
        value: Any,
        type_: str | None,
        origin: str | None = None,
    ) -> None:
        """Add the *value* of an active entity; *type_* is its stored type, *origin* ``TIME_SERIES`` for a map made of
        one. Raises ``FlexToolConfigError`` for a key that stands twice in one map, and for a NaN in a parameter of FlexTool (of
        the user's own parameters nothing is calculated); a loader of the whole source then
        adds an ``UnreadValue`` with that message instead."""
        try:
            self._add(self._values, (entity_class, parameter), byname, alternative, value, type_, origin)
        except RepeatedKeyError as twice:
            raise _refused(
                f"The key '{twice}' stands twice in a map of the input data, so FlexTool cannot tell which value to use. Remove one of the two.",
                entity_class, byname, alternative, parameter) from None
        except NotANumberError as nan:
            raise _refused(
                "A value of the input data is NaN (not a number), so FlexTool cannot calculate with it. Give a number, or remove the value.",
                entity_class, byname, alternative, parameter, str(nan)) from None

    def add_whole_value(
        self,
        entity_class: str,
        parameter: str,
        byname: ByName,
        alternative: str,
        value: Any,
        type_: str | None,
        origin: str | None = None,
    ) -> None:
        """Add a value of one of the :data:`WHOLE_PARAMETERS` in any alternative. It may belong to another scenario,
        so a key that stands twice is no error here."""
        self._add(self._whole_values, (entity_class, parameter), byname, alternative, value, type_, origin)

    def note_stored(self, entity_class: str, parameter: str, byname: ByName, alternative: str, *, null: bool) -> None:
        """Tell of a value stored in any alternative, without the value: the checks ask in which alternatives a
        profile and a storage have one."""
        if entity_class == "storage":
            alternatives = self._storage_alternatives
        elif (entity_class, parameter) == ("profile", "profile") and not null:
            alternatives = self._profile_alternatives
        else:
            return
        found = alternatives.setdefault(byname, [])
        if alternative not in found:
            found.append(alternative)

    def add_details(self, details: SourceDetails) -> None:
        """Tell what a load of the whole source has besides (for a scenario: nothing). Empty descriptions are left
        out."""
        self._details = replace(
            details,
            alternative_descriptions=_given(details.alternative_descriptions),
            scenario_descriptions=_given(details.scenario_descriptions),
            entity_descriptions={
                cls: given for cls, texts in details.entity_descriptions.items() if (given := _given(texts))
            },
        )

    def _add(
        self,
        to: dict[ParameterKey, _Collector],
        key: ParameterKey,
        byname: ByName,
        alternative: str,
        value: Any,
        type_: str | None,
        origin: str | None,
    ) -> None:
        collector = to.get(key)
        if collector is None:
            whole = to is self._whole_values
            collector = to[key] = _Collector(self._key_lists, may_repeat=whole, may_be_nan=lambda: whole or not _is_flextools(key))
        collector.add(self._entities[key[0]][byname], self._alternative_position[alternative], value, type_, origin)

    def build(self) -> InputData:
        """The input.  The builder is used up."""
        self._add_shipped()
        read = self._entities if self._read_classes is None else self._read_classes
        entities = {cls: tuple(names) for cls, names in self._entities.items() if cls in read}
        # (a load of names reads no value of any alternative; another one those of its classes)
        with_values = frozenset(cls for cls in (*(cls for cls, _ in WHOLE_PARAMETERS), "profile", "storage")
                                if (self._read is None or self._read) and (self._read_classes is None or cls in self._read_classes))
        whole = WholeDatabase(
            self._metadata,
            self._scenarios,
            WhatWasRead(entities, "entities", self._read_classes),
            WhatWasRead(self._tables(self._whole_values, entities), "values",
                        [key for key in WHOLE_PARAMETERS if key[0] in with_values]),
            self._profile_alternatives if "profile" in with_values else None,
            self._storage_alternatives if "storage" in with_values else None,
            self._details,
        )
        return InputData(
            self._scenario,
            self._alternatives if self._scenario is None else self._scenarios[self._scenario],
            self._classes,
            self._definitions,
            self._value_lists,
            self._tables(self._values, entities),
            whole,
            self._read,
            self._active,
            entities,
            self._alternatives,
            self._key_lists.lists,
            self._read_classes,
        )

    def _tables(
        self, collected: dict[ParameterKey, _Collector], entities: dict[str, tuple[ByName, ...]]
    ) -> dict[ParameterKey, ValueTable]:
        out = {}
        for key in list(collected):
            collector = collected.pop(key)  # one after the other, so that only one parameter is held twice
            out[key] = collector.table(self._classes[key[0]].dimensions, entities[key[0]], self._alternatives)
        return out

    def _add_shipped(self) -> None:
        """Add the classes and definitions of the shipped schema that the source lacks (an extension it does not
        have): the run reads it as a full input in which those parameters are unset."""
        from flextool.update_flextool.shipped_schema import shipped_schema

        shipped = shipped_schema()
        for name, cls in shipped.classes.items():
            if name not in self._classes:
                self._classes[name] = ClassInfo(
                    name, cls.dimensions, cls.active_by_default, cls.description, installed=False
                )
                self._entities[name], self._active[name] = {}, []
        for key, definition in shipped.parameters.items():
            if key not in self._definitions:
                default = definition.default
                self._definitions[key] = Definition(
                    *key, default, scalar_type(default), definition.value_list, definition.description, installed=False
                )


def _is_flextools(key: ParameterKey) -> bool:
    from flextool.update_flextool.shipped_schema import shipped_schema

    return key in shipped_schema().parameters


def _given(descriptions: Mapping[Any, str | None]) -> dict[Any, str]:
    return {name: text for name, text in descriptions.items() if text}


def scalar_type(value: Any) -> str | None:
    """The stored type of a scalar."""
    return (
        None if value is None else "bool" if isinstance(value, bool) else "str" if isinstance(value, str) else "float"
    )


def _refused(what: str, entity_class: str, byname: ByName, alternative: str, parameter: str, key: str = "") -> Exception:
    return FlexToolConfigError(
        what
        + f"\nEntity class: {entity_class}"
        f"\nEntity: {','.join(byname)}"
        f"\nAlternative: {alternative}"
        f"\nParameter: {parameter}"
        + (f"\nKey: {key}" if key else "")
    )
