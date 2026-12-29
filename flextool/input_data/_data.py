"""The input of a run as FlexTool's own object: :class:`InputData`.

It holds what a loader read from an input source (:mod:`flextool.input_data.spine`) and knows nothing of the source's
format. :class:`~flextool.input_data._builder.InputBuilder` makes it.

The values of one ``(class, parameter)`` are a :class:`ValueTable`: a row per stored value (entity, alternative,
type), the numbers of all its values in one flat array, and the keys of a map as a :class:`KeyList` that every value
with the same keys shares, over all tables. An hourly series so costs its numbers only. The objects a reader gets from
a table (:class:`MapValue`, :class:`ArrayValue`) are made for the call and not kept.

Everything here is read-only after the build: a changed input is a new :class:`InputData` that shares the unchanged
tables.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import polars as pl

#: The names of an entity's elements (the entity's own name for a class without dimensions).
ByName = tuple[str, ...]
#: ``(class, parameter)``.
ParameterKey = tuple[str, str]

#: What a leaf of a value is (:attr:`ValueTable.kinds`).  A boolean is one only as a scalar; ``EMPTY`` is an empty map
#: inside a map.
NUMBER, TEXT, BOOLEAN, NULL, EMPTY = range(5)

#: :attr:`StoredValue.origin` of a map that is stored as a time series.
TIME_SERIES = "time_series"


# -- values as a reader gets them ----------------------------------------------------------------------------


@dataclass(frozen=True)
class MapValue:
    """A map, or one branch of it: its *values* are numbers, texts, ``None`` or ``MapValue`` branches, one per key of
    *indexes*.

    *index_name* is the label as stored (``x`` for a blank one), *key_type* one of ``str``, ``float``, ``date_time``
    and ``duration``. The keys are numbers for ``float`` and texts for the others (a date-time in ISO form with
    seconds)."""

    index_name: str
    key_type: str
    indexes: list
    values: list


@dataclass(frozen=True)
class ArrayValue:
    """An array of numbers (*value_type* ``float``) or texts (``str``)."""

    index_name: str
    value_type: str
    values: list

    @property
    def indexes(self) -> list[int]:
        return list(range(len(self.values)))


@dataclass(frozen=True)
class UnreadValue:
    """A value of a type that no FlexTool parameter takes (a time pattern, a series that repeats, an array inside a
    map): only its stored form."""

    stored: bytes


class StoredValue(NamedTuple):
    """One value of a parameter. *type* is the stored type (``None``: a null), *origin* :data:`TIME_SERIES` for a map
    stored as one."""

    entity: ByName
    alternative: str
    type: str | None
    value: float | str | bool | MapValue | ArrayValue | UnreadValue | None
    origin: str | None = None


# -- the storage ---------------------------------------------------------------------------------------------


class KeyLevel(NamedTuple):
    """One level of a map: its label and the type of its keys."""

    label: str
    key_type: str


@dataclass(frozen=True, eq=False)
class KeyList:
    """The keys of a map (*form* ``map``), the positions of an array (``array``), or no key at all (``scalar``).

    *keys* has a row per leaf in the map's order and a column per level (``k0``, ``k1`` ...): numbers when every
    branch of the level has number keys, else texts; null below a branch that ends earlier. An empty map inside a map
    is a row that ends at its branch."""

    form: str
    levels: tuple[KeyLevel, ...]
    keys: pl.DataFrame
    height: int
    #: The level of each branch by the keys that lead to it (as texts), only when the branches of one level differ in
    #: label or key type.
    branch_levels: Mapping[tuple[str, ...], KeyLevel] | None = None

    def level(self, path: tuple) -> KeyLevel:
        """The level of the branch that the keys *path* lead to."""
        return self.levels[len(path)] if self.branch_levels is None else self.branch_levels[tuple(map(str, path))]

    def as_map(self, leaves: list) -> MapValue:
        """The map with these keys and *leaves*, one per row (an ``EMPTY`` leaf as :data:`EMPTY_MAP`)."""
        columns = [column.to_list() for column in self.keys.get_columns()]

        def branch(path: tuple, first: int, end: int) -> MapValue:
            depth = len(path)
            level = self.level(path)
            here = columns[depth]
            below = columns[depth + 1] if depth + 1 < len(columns) else None
            keys, values = [], []
            row = first
            while row < end:
                key, leaf, after = here[row], leaves[row], row + 1
                if below is not None and below[row] is not None:
                    while after < end and here[after] == key and below[after] is not None:
                        after += 1
                    leaf = branch((*path, key), row, after)
                elif leaf is EMPTY_MAP:
                    leaf = MapValue(*self.level((*path, key)), [], [])
                keys.append(key)
                values.append(leaf)
                row = after
            if level.key_type == "float" and self.branch_levels is not None:
                keys = [float(key) for key in keys]  # (a column that another branch fills with texts)
            return MapValue(*level, keys, values)

        return branch((), 0, self.height)


class _EmptyMap:
    """The leaf that stands for an empty map inside a map."""

    def __repr__(self) -> str:
        return "<empty map>"


EMPTY_MAP = _EmptyMap()

#: The key list of every scalar.
SCALAR = KeyList("scalar", (), pl.DataFrame(), 1)


@dataclass(frozen=True, eq=False)
class ValueTable:
    """The values of one parameter, ordered by entity (the source's order) and then alternative.

    Iterating gives a :class:`StoredValue` per value; ``len`` counts the same. A null is a row too (it clears the
    value of a lower alternative), which only :meth:`stored` gives."""

    #: The dimensions of the class, and all its entities (active or not); the class's tables share them.
    dimensions: tuple[str, ...]
    entity_names: Sequence[ByName]
    #: Every alternative of the source.
    alternative_names: Sequence[str]
    #: The key lists of all tables of the input.
    all_key_lists: Sequence[KeyList]

    # Per value: positions in the lists above (key list -1: a null or an unread value), the first leaf, the stored type.
    entity: np.ndarray
    alternative: np.ndarray
    key_list: np.ndarray
    start: np.ndarray
    types: Sequence[str | None]

    #: The leaves of all values; NaN where a leaf is no number, 1 and 0 for a boolean.
    numbers: np.ndarray
    #: What each leaf is; ``None`` when all are numbers.
    kinds: np.ndarray | None = None
    #: The text of a leaf, by its position.
    texts: Mapping[int, str] = field(default_factory=dict)
    #: The stored form of the values that are not read, by row.
    unread: Mapping[int, bytes] = field(default_factory=dict)
    #: The rows that are stored as a time series.
    from_series: frozenset[int] = frozenset()

    @property
    def height(self) -> int:
        """The number of rows, nulls included."""
        return len(self.entity)

    def __len__(self) -> int:
        return self.height - self.types.count(None)

    def __iter__(self) -> Iterator[StoredValue]:
        return (value for value in self.stored() if value.type is not None)

    def stored(self) -> Iterator[StoredValue]:
        """Every row, nulls included."""
        return (self.row(row) for row in range(self.height))

    def row(self, row: int) -> StoredValue:
        return StoredValue(
            self.entity_names[self.entity[row]],
            self.alternative_names[self.alternative[row]],
            self.types[row],
            self._value(row),
            TIME_SERIES if row in self.from_series else None,
        )

    def keys_of(self, row: int) -> KeyList | None:
        """The key list of a row; ``None`` for a null and an unread value."""
        position = self.key_list[row]
        return None if position < 0 else self.all_key_lists[position]

    def key_lists(self) -> list[tuple[KeyList, np.ndarray]]:
        """The distinct key lists of the maps and arrays, each with the rows that have it: a check of the keys looks
        at each once."""
        out = []
        for position in np.unique(self.key_list[self.key_list >= 0]).tolist():
            keys = self.all_key_lists[position]
            if keys.form != "scalar":
                out.append((keys, np.flatnonzero(self.key_list == position)))
        return out

    def frame(self) -> pl.DataFrame:
        """A row per number or text, in the order of the values and their maps.

        The columns are the entity's (the class's dimensions, ``name`` for a class without; ``node_1``, ``node_2`` for
        a repeated one), a key column per level (``k0`` ...; null where a value has fewer levels) and ``value``. A
        table that holds a text has the column ``text`` too: ``value`` is null there. A null inside a map is a row
        with neither. Null, unread and empty values and branches have no row."""
        shown = np.flatnonzero(self.key_list >= 0)
        lists = [self.all_key_lists[position] for position in self.key_list[shown].tolist()]
        heights = np.array([keys.height for keys in lists], dtype=np.int64)
        first = np.repeat(
            self.start[shown] - np.concatenate(([0], np.cumsum(heights)[:-1])) if len(lists) else self.start[shown],
            heights,
        )
        leaves = first + np.arange(len(first))
        columns = [pl.Series("value", self.numbers[leaves], dtype=pl.Float64)]
        kinds = None if self.kinds is None else self.kinds[leaves]
        if kinds is not None:
            columns = [columns[0].set(pl.Series((kinds == TEXT) | (kinds == NULL)), None)]
            if (kinds == TEXT).any():
                columns.append(pl.Series("text", [self.texts.get(leaf) for leaf in leaves.tolist()], dtype=pl.String))
        names = pl.DataFrame(
            list(self.entity_names), schema=dict.fromkeys(entity_columns(self.dimensions), pl.String), orient="row"
        )
        out = names[np.repeat(self.entity[shown], heights)].hstack([*_joined_keys(lists), *columns])
        return out if kinds is None or not (kinds == EMPTY).any() else out.filter(pl.Series(kinds != EMPTY))

    def nbytes(self) -> int:
        """The size of the arrays, without what the tables share (key lists, entity names)."""
        arrays = (
            self.entity,
            self.alternative,
            self.key_list,
            self.start,
            self.numbers,
            *(() if self.kinds is None else (self.kinds,)),
        )
        return sum(a.nbytes for a in arrays)

    def _value(self, row: int) -> Any:
        keys = self.keys_of(row)
        if keys is None:
            return UnreadValue(self.unread[row]) if row in self.unread else None
        start = int(self.start[row])
        leaves = self._leaves(start, start + keys.height)
        if keys.form == "scalar":
            return leaves[0]
        if keys.form == "array":
            return ArrayValue(*keys.levels[0], leaves)
        return keys.as_map(leaves)

    def _leaves(self, first: int, end: int) -> list:
        numbers = self.numbers[first:end].tolist()
        if self.kinds is None:
            return numbers
        kinds = self.kinds[first:end]
        for at in np.flatnonzero(kinds).tolist():
            kind = kinds[at]
            numbers[at] = (
                self.texts[first + at]
                if kind == TEXT
                else bool(numbers[at])
                if kind == BOOLEAN
                else EMPTY_MAP
                if kind == EMPTY
                else None
            )
        return numbers


def entity_columns(dimensions: Sequence[str]) -> list[str]:
    """The column names of the entities of a class: its dimensions, a repeated one numbered (``node_1``, ``node_2``);
    ``name`` without dimensions."""
    if not dimensions:
        return ["name"]
    return [f"{d}_{dimensions[:i].count(d) + 1}" if dimensions.count(d) > 1 else d for i, d in enumerate(dimensions)]


def _joined_keys(lists: Sequence[KeyList]) -> list[pl.Series]:
    """The key columns of the *lists* one after the other: as many as the deepest has, texts where they do not agree
    on the type."""
    depth = max((len(keys.levels) for keys in lists), default=0)
    if depth == 0:
        return []
    distinct = {id(keys): keys for keys in lists}
    columns = [f"k{level}" for level in range(depth)]
    types = {}
    for column in columns:
        found = {keys.keys.schema[column] for keys in distinct.values() if column in keys.keys.columns}
        types[column] = found.pop() if len(found) == 1 else pl.String
    filled = {
        at: pl.DataFrame(
            [
                keys.keys.get_column(c).cast(t)
                if c in keys.keys.columns
                else pl.Series(c, [None] * keys.height, dtype=t)
                for c, t in types.items()
            ]
        )
        for at, keys in distinct.items()
    }
    return pl.concat([filled[id(keys)] for keys in lists]).get_columns()


# -- the input -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassInfo:
    name: str
    dimensions: tuple[str, ...]
    active_by_default: bool
    description: str | None = None
    #: ``False``: a class of the shipped schema that the source lacks (an extension it does not have).
    installed: bool = True


@dataclass(frozen=True)
class Definition:
    entity_class: str
    name: str
    default: Any = None
    default_type: str | None = None
    value_list: str | None = None
    description: str | None = None
    #: ``False``: the shipped definition, which the source lacks.
    installed: bool = True


@dataclass(frozen=True)
class WholeDatabase:
    """The facts of the source that do not depend on the scenario: the names of all entities and what the input checks
    ask about every alternative."""

    metadata: Mapping[str, str]
    #: The alternatives of each scenario, the lowest rank first.
    scenarios: Mapping[str, Sequence[str]]
    #: Every entity, active or not.
    entities: Mapping[str, Sequence[ByName]]
    #: The values of :data:`~flextool.input_data._builder.WHOLE_PARAMETERS` in every alternative; empty after a load
    #: of names only.
    values: Mapping[ParameterKey, ValueTable]
    #: The alternatives in which ``profile.profile`` of a profile has a value.
    profile_alternatives: Mapping[ByName, Sequence[str]]
    #: The alternatives in which a storage has a value, or a null, of any parameter.
    storage_alternatives: Mapping[ByName, Sequence[str]]


@dataclass(frozen=True, eq=False)
class InputData:
    """The input of one scenario, or of the whole source (*scenario* ``None``: every alternative and entity)."""

    scenario: str | None
    #: The alternatives of the scenario, the lowest rank first; without a scenario all of the source, in its order.
    alternatives: Sequence[str]
    classes: Mapping[str, ClassInfo]
    definitions: Mapping[ParameterKey, Definition]
    #: The members of each value list.
    value_lists: Mapping[str, Sequence[Any]]
    tables: Mapping[ParameterKey, ValueTable]
    whole: WholeDatabase
    #: The parameters that were read; ``None``: all.
    read: frozenset[ParameterKey] | None
    _active: Mapping[str, Sequence[ByName]]
    _alternative_names: Sequence[str]
    _key_lists: Sequence[KeyList]

    def entities(self, entity_class: str) -> Sequence[ByName]:
        """The active entities of the class, in the source's order."""
        self._class(entity_class)
        return self._active.get(entity_class, ())

    def definition(self, entity_class: str, parameter: str) -> Definition:
        try:
            return self.definitions[entity_class, parameter]
        except KeyError:
            raise KeyError(
                f"no parameter '{parameter}' of class '{entity_class}' in the input or in FlexTool's schema"
            ) from None

    def values(self, entity_class: str, parameter: str) -> ValueTable:
        """The values of the active entities that the scenario's alternatives set; no defaults. Empty when nothing is
        set."""
        key = (entity_class, parameter)
        table = self.tables.get(key)
        if table is not None:
            return table
        self.definition(*key)
        if self.read is not None and key not in self.read:
            raise KeyError(f"the values of '{entity_class}.{parameter}' were not read")
        return empty_table(
            self._class(entity_class).dimensions,
            self.whole.entities.get(entity_class, ()),
            self._alternative_names,
            self._key_lists,
        )

    def _class(self, entity_class: str) -> ClassInfo:
        try:
            return self.classes[entity_class]
        except KeyError:
            raise KeyError(f"no class '{entity_class}' in the input or in FlexTool's schema") from None


def empty_table(
    dimensions: tuple[str, ...],
    entity_names: Sequence[ByName],
    alternative_names: Sequence[str],
    key_lists: Sequence[KeyList],
) -> ValueTable:
    none = np.zeros(0, np.int32)
    return ValueTable(
        dimensions, entity_names, alternative_names, key_lists, none, none, none, np.zeros(0, np.int64), [], np.zeros(0)
    )
