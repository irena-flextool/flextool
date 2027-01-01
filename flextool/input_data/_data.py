"""The input of a run as FlexTool's own object: :class:`InputData`.

It holds what a loader read from an input source (:mod:`flextool.input_data.spine`) and knows nothing of the source's
format. :class:`~flextool.input_data._builder.InputBuilder` makes it.

The values of one ``(class, parameter)`` are a :class:`ValueTable`: a row per stored value (entity, alternative,
type), the numbers of all its values in one flat array, and the keys of a map as a :class:`KeyList` that every value
with the same keys shares, over all tables. An hourly series so costs its numbers only. The objects a reader gets from
a table (:class:`MapValue`, :class:`ArrayValue`) are made for the call and not kept; a reader that keeps its values
holds them as :class:`MapView`.

Everything here is read-only after the build: a changed input (:class:`~flextool.input_data._change.InputChange`) is a
new :class:`InputData` that shares the unchanged tables; a changed parameter is a :class:`SharedRows`, whose rows are
rows of value tables.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from flextool._errors import FlexToolConfigError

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

    @property
    def size(self) -> int:
        """The number of keys."""
        return len(self.indexes)

    def at(self, position: int) -> Any:
        """The value of the key at *position*."""
        return self.values[position]


@dataclass(frozen=True)
class ArrayValue:
    """An array of numbers (*value_type* ``float``) or texts (``str``), with ``None`` for a null entry (which the check
    of the value types refuses)."""

    index_name: str
    value_type: str
    values: list

    @property
    def indexes(self) -> list[int]:
        return list(range(len(self.values)))


@dataclass(frozen=True)
class UnreadValue:
    """A value that is there in its stored form only.

    Without a *problem* it has a type that no FlexTool parameter takes (a time pattern, a series that repeats, an array
    inside a map; a time series in it that is read as a map is that map already). *problem* is the message for a value
    that cannot be used at all: it does not decode, or a key stands twice in it. Only a load of the whole source keeps
    such a value; it stops the load of a scenario."""

    stored: bytes
    problem: str | None = None

    def refuse(self) -> None:
        """Raise the *problem* as ``FlexToolConfigError``, if there is one: for whoever would use the value."""
        if self.problem is not None:
            raise FlexToolConfigError(self.problem)


class StoredValue(NamedTuple):
    """One value of a parameter. *type* is the stored type (``None``: a null), *origin* :data:`TIME_SERIES` for a map
    stored as one. *alternative* is ``None`` for a value that FlexTool made (:class:`SharedRows`)."""

    entity: ByName
    alternative: str | None
    type: str | None
    value: float | str | bool | MapValue | ArrayValue | UnreadValue | None
    origin: str | None = None


# -- the storage ---------------------------------------------------------------------------------------------


class KeyLevel(NamedTuple):
    """One level of a map: its label and the type of its keys."""

    label: str
    key_type: str


class Branch(NamedTuple):
    """One map inside a :class:`KeyList`: the keys *path* lead to it, and it has the rows from *first* to *end*.

    *starts* is the first row of each of its keys and *below* the branch under each key that has one; both ``None``
    when every row is a key of its own with a leaf."""

    path: tuple
    first: int
    end: int
    starts: list[int] | None = None
    below: Mapping[int, Branch] | None = None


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

    @cached_property
    def root(self) -> Branch:
        """The map's branches, worked out once for all values with these keys."""
        columns = [column.to_list() for column in self.keys.get_columns()]

        def branch(path: tuple, first: int, end: int) -> Branch:
            depth = len(path)
            if depth + 1 == len(columns) or all(key is None for key in columns[depth + 1][first:end]):
                return Branch(path, first, end)
            here, under = columns[depth], columns[depth + 1]
            starts, below = [], {}
            row = first
            while row < end:
                key, after = here[row], row + 1
                if under[row] is not None:
                    while after < end and here[after] == key and under[after] is not None:
                        after += 1
                    below[len(starts)] = branch((*path, key), row, after)
                starts.append(row)
                row = after
            return Branch(path, first, end, starts, below)

        return branch((), 0, self.height)

    def keys_of(self, branch: Branch) -> list:
        """The keys of one map."""
        depth = len(branch.path)
        column = self.keys.get_column(f"k{depth}")
        keys = column[branch.first : branch.end] if branch.starts is None else column.gather(branch.starts)
        if self.branch_levels is not None and self.level(branch.path).key_type == "float":
            keys = keys.cast(pl.Float64)  # (a column that another branch fills with texts)
        return keys.to_list()


class _EmptyMap:
    """The leaf that stands for an empty map inside a map."""

    def __repr__(self) -> str:
        return "<empty map>"


EMPTY_MAP = _EmptyMap()

#: The key list of every scalar.
SCALAR = KeyList("scalar", (), pl.DataFrame(), 1)


class _Values:
    """What :class:`ValueTable` and :class:`SharedRows` have in common."""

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


@dataclass(frozen=True, eq=False)
class ValueTable(_Values):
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
    #: The :attr:`UnreadValue.problem` of those that have one, by row.
    problems: Mapping[int, str] = field(default_factory=dict)
    #: The rows that are stored as a time series.
    from_series: frozenset[int] = frozenset()

    def held(self, row: int) -> Any:
        """The value of a row for a reader that keeps it: a map as a :class:`MapView`, all else as :meth:`row` has
        it."""
        keys = self.keys_of(row)
        return MapView(self, row, keys, keys.root) if keys is not None and keys.form == "map" else self.value(row)

    def holds_nothing(self, row: int) -> bool:
        """Whether the row is a map without a value in it: empty, or with empty maps only."""
        keys = self.keys_of(row)
        if keys is None or keys.form != "map":
            return False
        start = int(self.start[row])
        return keys.height == 0 or (
            self.kinds is not None and bool((self.kinds[start : start + keys.height] == EMPTY).all())
        )

    def says_nothing(self, row: int) -> bool:
        """Whether the row is a map or an array of which nothing is left without its nulls and empty maps."""
        keys = self.keys_of(row)
        if keys is None or keys.form == "scalar":
            return False
        start = int(self.start[row])
        return keys.height == 0 or (
            self.kinds is not None and bool(np.isin(self.kinds[start : start + keys.height], (EMPTY, NULL)).all())
        )

    def row(self, row: int) -> StoredValue:
        return StoredValue(
            self.entity_names[self.entity[row]],
            self.alternative_names[self.alternative[row]],
            self.types[row],
            self.value(row),
            self.origin(row),
        )

    def origin(self, row: int) -> str | None:
        """The :attr:`StoredValue.origin` of a row."""
        return TIME_SERIES if row in self.from_series else None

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
        with neither. Null, unread and empty values and branches have no row; an unread value with a problem raises
        it (:meth:`UnreadValue.refuse`)."""
        return _frame_of(self, [(self, row) for row in range(self.height)])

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

    def value(self, row: int) -> Any:
        """The value of a row, a map with its lists."""
        keys = self.keys_of(row)
        if keys is None:
            return UnreadValue(self.unread[row], self.problems.get(row)) if row in self.unread else None
        if keys.form == "map":
            return MapView(self, row, keys, keys.root).copied()
        start = int(self.start[row])
        leaves = self.leaves(start, start + keys.height)
        return leaves[0] if keys.form == "scalar" else ArrayValue(*keys.levels[0], leaves)

    def leaves(self, first: int, end: int) -> list:
        """The leaves from *first* to *end*: numbers, texts, a boolean, ``None`` and :data:`EMPTY_MAP`."""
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


@dataclass(frozen=True, eq=False)
class SharedRows(_Values):
    """The values of a parameter in a changed input: each row is a row of a :class:`ValueTable` (*places*: the table and
    the row in it) under an entity of its own, so no number and no key is copied. It answers what a table answers; its
    rows stand in the order in which they were added."""

    dimensions: tuple[str, ...]
    entity_names: Sequence[ByName]
    alternative_names: Sequence[str]
    #: Per value: positions in the lists above (alternative -1: a value that FlexTool made).
    entity: np.ndarray
    alternative: np.ndarray
    places: Sequence[tuple[ValueTable, int]]

    @cached_property
    def types(self) -> list[str | None]:
        return [table.types[at] for table, at in self.places]

    def held(self, row: int) -> Any:
        """:meth:`ValueTable.held`."""
        table, at = self.places[row]
        return table.held(at)

    def holds_nothing(self, row: int) -> bool:
        """:meth:`ValueTable.holds_nothing`."""
        table, at = self.places[row]
        return table.holds_nothing(at)

    def says_nothing(self, row: int) -> bool:
        """:meth:`ValueTable.says_nothing`."""
        table, at = self.places[row]
        return table.says_nothing(at)

    def keys_of(self, row: int) -> KeyList | None:
        """:meth:`ValueTable.keys_of`."""
        table, at = self.places[row]
        return table.keys_of(at)

    def row(self, row: int) -> StoredValue:
        table, at = self.places[row]
        alternative = self.alternative[row]
        return StoredValue(
            self.entity_names[self.entity[row]],
            None if alternative < 0 else self.alternative_names[alternative],
            table.types[at],
            table.value(at),
            table.origin(at),
        )

    def origin(self, row: int) -> str | None:
        """:meth:`ValueTable.origin`."""
        table, at = self.places[row]
        return table.origin(at)

    def key_lists(self) -> list[tuple[KeyList, np.ndarray]]:
        """:meth:`ValueTable.key_lists`, in the order of the rows."""
        found: dict[int, tuple[KeyList, list[int]]] = {}
        for row in range(self.height):
            keys = self.keys_of(row)
            if keys is not None and keys.form != "scalar":
                found.setdefault(id(keys), (keys, []))[1].append(row)
        return [(keys, np.array(rows)) for keys, rows in found.values()]

    def frame(self) -> pl.DataFrame:
        """:meth:`ValueTable.frame`."""
        return _frame_of(self, self.places)


def _frame_of(values: ValueTable | SharedRows, places: Sequence[tuple[ValueTable, int]]) -> pl.DataFrame:
    """:meth:`ValueTable.frame` of *values*, whose rows are at *places*."""
    for table, at in places:
        if at in table.problems:
            table.value(at).refuse()
    shown = [row for row, (table, at) in enumerate(places) if table.key_list[at] >= 0]
    lists = [places[row][0].keys_of(places[row][1]) for row in shown]
    heights = np.array([keys.height for keys in lists], dtype=np.int64)
    # Slices: an array with the position of every leaf would be as large as the numbers.
    leaves = []
    for row, height in zip(shown, heights.tolist(), strict=True):
        table, at = places[row]
        first = int(table.start[at])
        leaves.append((table, slice(first, first + height)))
    numbers = np.concatenate([table.numbers[part] for table, part in leaves]) if leaves else np.zeros(0)
    columns = [pl.Series("value", numbers, dtype=pl.Float64)]
    kinds = None
    if any(table.kinds is not None for table, _ in leaves):
        kinds = np.concatenate(
            [
                np.zeros(part.stop - part.start, np.uint8) if table.kinds is None else table.kinds[part]
                for table, part in leaves
            ]
        )
        columns = [columns[0].set(pl.Series((kinds == TEXT) | (kinds == NULL)), None)]
        if (kinds == TEXT).any():
            texts = [table.texts.get(leaf) for table, part in leaves for leaf in range(part.start, part.stop)]
            columns.append(pl.Series("text", texts, dtype=pl.String))
    names = pl.DataFrame(
        list(values.entity_names), schema=dict.fromkeys(entity_columns(values.dimensions), pl.String), orient="row"
    )
    entity = values.entity[np.array(shown, dtype=np.int64)]
    out = names[np.repeat(entity, heights)].hstack([*_joined_keys(lists), *columns])
    return out if kinds is None or not (kinds == EMPTY).any() else out.filter(pl.Series(kinds != EMPTY))


class MapView(MapValue):
    """A map of a :class:`ValueTable` read in place: it holds where it is, and its keys and values are made each time
    they are asked for. Its branches are views too. *names* are its index names by level where they are not the
    stored ones."""

    __slots__ = ("_branch", "_keys", "_names", "_row", "_table")

    def __init__(
        self, table: ValueTable, row: int, keys: KeyList, branch: Branch, names: tuple[str, ...] = ()
    ) -> None:
        for name, value in (
            ("_table", table),
            ("_row", row),
            ("_keys", keys),
            ("_branch", branch),
            ("_names", names),
        ):
            object.__setattr__(self, name, value)

    def renamed(self, names: tuple[str, ...]) -> MapView:
        """The same map with other index names, one per level (the levels below keep theirs)."""
        return MapView(self._table, self._row, self._keys, self._branch, names)

    def _name(self, path: tuple) -> str:
        return self._names[len(path)] if len(path) < len(self._names) else self._keys.level(path).label

    @property
    def index_name(self) -> str:
        return self._name(self._branch.path)

    @property
    def key_type(self) -> str:
        return self._keys.level(self._branch.path).key_type

    @property
    def indexes(self) -> list:
        return self._keys.keys_of(self._branch)

    @property
    def values(self) -> list:
        if self._branch.starts is not None:
            return [self.at(position) for position in range(self.size)]
        start = int(self._table.start[self._row])
        leaves = self._table.leaves(start + self._branch.first, start + self._branch.end)
        if self._table.kinds is not None and any(leaf is EMPTY_MAP for leaf in leaves):
            leaves = [self._empty(at) if leaf is EMPTY_MAP else leaf for at, leaf in enumerate(leaves)]
        return leaves

    @property
    def size(self) -> int:
        branch = self._branch
        return branch.end - branch.first if branch.starts is None else len(branch.starts)

    def at(self, position: int) -> Any:
        branch = self._branch
        if branch.below is not None and position in branch.below:
            return MapView(self._table, self._row, self._keys, branch.below[position], self._names)
        row = branch.first + position if branch.starts is None else branch.starts[position]
        leaf = int(self._table.start[self._row]) + row
        value = self._table.leaves(leaf, leaf + 1)[0]
        return self._empty(position) if value is EMPTY_MAP else value

    @property
    def keys_id(self) -> int:
        """The same for maps with the same keys, labels and key types on every level."""
        return id(self._keys)

    @property
    def index_names(self) -> tuple[str, ...]:
        """The names that :meth:`renamed` gave its levels."""
        return self._names

    def number_columns(self) -> tuple[KeyList, np.ndarray] | None:
        """The keys and the numbers of the map as they stand in the columns, when they say all there is: a whole map
        (no branch of one), every leaf a number, and one label and key type per level. ``None`` for any other."""
        keys, start = self._keys, int(self._table.start[self._row])
        end, kinds = start + keys.height, self._table.kinds
        if self._branch.path or keys.branch_levels is not None or (kinds is not None and (kinds[start:end] != NUMBER).any()):
            return None
        return keys, self._table.numbers[start:end]

    @property
    def place(self) -> tuple[ValueTable, int] | None:
        """The table and the row that this map is all of; ``None`` for a branch and a map with other index names."""
        return None if self._branch.path or self._names else (self._table, self._row)

    def with_values(self, values: list) -> MapValue:
        """The map with other *values*, one per key: numbers, nulls, or maps with the keys of the branches that stand there.
        A whole map stays a view: its numbers are in a new table of one row, its keys are the same :class:`KeyList`."""
        if self._branch.path:
            return MapValue(self.index_name, self.key_type, self.indexes, values)
        table, row, here = self._table, self._row, slice(self._row, self._row + 1)
        leaves = list(_leaves_of(values))
        kinds = np.array([NULL if leaf is None else EMPTY if isinstance(leaf, MapValue) else NUMBER for leaf in leaves], np.uint8)
        numbers = np.array([leaf if kind == NUMBER else float("nan") for leaf, kind in zip(leaves, kinds)], np.float64)
        if len(numbers) != self._keys.height:
            raise ValueError(f"{len(numbers)} values for a map of {self._keys.height}")
        made = ValueTable(
            table.dimensions,
            table.entity_names,
            table.alternative_names,
            table.all_key_lists,
            table.entity[here],
            table.alternative[here],
            table.key_list[here],
            np.zeros(1, np.int64),
            [table.types[row]],
            numbers,
            kinds if (kinds != NUMBER).any() else None,
            from_series=frozenset({0}) if row in table.from_series else frozenset(),
        )
        return MapView(made, 0, self._keys, self._branch, self._names)

    def copied(self) -> MapValue:
        """The map with its keys and values as lists."""
        values = [value.copied() if isinstance(value, MapView) else value for value in self.values]
        return MapValue(self.index_name, self.key_type, self.indexes, values)

    def _empty(self, position: int) -> MapValue:
        """The empty map under the key at *position*."""
        path = (*self._branch.path, self.indexes[position])
        return MapValue(self._name(path), self._keys.level(path).key_type, [], [])

    __hash__ = None

    def __eq__(self, other: object) -> bool:
        return self.copied() == (other.copied() if isinstance(other, MapView) else other)

    def __repr__(self) -> str:
        return f"MapView({self.index_name!r}, {self.size} keys)"


def _leaves_of(values: list) -> Iterator[Any]:
    """The leaves of the *values* of a map in the order of its :class:`KeyList`; an empty map is a leaf."""
    for value in values:
        if isinstance(value, MapValue) and value.size:
            yield from _leaves_of(value.values)
        else:
            yield value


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
    #: ``False``: a class that the source lacks: one of the shipped schema (an extension it does not have), or one that
    #: a changed input adds.
    installed: bool = True


@dataclass(frozen=True)
class Definition:
    entity_class: str
    name: str
    default: Any = None
    default_type: str | None = None
    value_list: str | None = None
    description: str | None = None
    #: ``False``: a definition that the source lacks: the shipped one, or one that a changed input adds.
    installed: bool = True
    #: :data:`TIME_SERIES` for a default that is a map made of a time series, as :attr:`StoredValue.origin`.
    default_origin: str | None = None


class ParameterGroup(NamedTuple):
    """A group under which an editor or a workbook shows its parameters: the lowest *priority* first, *color* as the
    source has it."""

    priority: int | None
    color: str | None


@dataclass(frozen=True)
class SourceDetails:
    """What a whole source has that no run asks for: the workbook export and the AI assistant do. A format without
    one of these leaves it out."""

    #: The FlexTool data version.
    version: int
    #: The metadata in the source's order; one name can stand in several rows.
    metadata: Sequence[tuple[str, str]] = ()
    #: The descriptions, of those that have one.
    alternative_descriptions: Mapping[str, str] = field(default_factory=dict)
    scenario_descriptions: Mapping[str, str] = field(default_factory=dict)
    entity_descriptions: Mapping[str, Mapping[ByName, str]] = field(default_factory=dict)
    #: The name of its own that an entity with elements has in the source, by class.
    entity_names: Mapping[str, Mapping[ByName, str]] = field(default_factory=dict)
    #: ``{class: {entity: {alternative: active}}}``, where an alternative says whether the entity is active.
    activity: Mapping[str, Mapping[ByName, Mapping[str, bool]]] = field(default_factory=dict)
    #: The value types that the source lists for a parameter: ``float``, ``str``, ``array``, ``1d_map``, ``2d_map`` ...
    parameter_types: Mapping[ParameterKey, Sequence[str]] = field(default_factory=dict)
    parameter_groups: Mapping[str, ParameterGroup] = field(default_factory=dict)
    #: The name of the group of each parameter that is in one.
    group_of: Mapping[ParameterKey, str] = field(default_factory=dict)


class WhatWasRead(dict):
    """A dict that knows which keys were *read* (``None``: all): to look another one up, also with :meth:`get`, is a
    ``KeyError``, not "there is none"."""

    def __init__(self, found: Mapping, what: str, read: Collection | None) -> None:
        super().__init__(found)
        self._what, self._read = what, read

    def __missing__(self, key: str | ParameterKey) -> Any:
        if self._read is not None and key not in self._read:
            name = key if isinstance(key, str) else ".".join(key)
            raise KeyError(f"the {self._what} of '{name}' were not read")
        raise KeyError(key)

    def get(self, key: str | ParameterKey, default: Any = None) -> Any:
        return self[key] if key in self or self._read is not None and key not in self._read else default


@dataclass(frozen=True)
class WholeDatabase:
    """The facts of the source that do not depend on the scenario: the names of all entities and what the input checks
    ask about every alternative.  To ask for something that a limited load did not read is a ``KeyError``, as in
    :class:`InputData`."""

    metadata: Mapping[str, str]
    #: The alternatives of each scenario, the lowest rank first.
    scenarios: Mapping[str, Sequence[str]]
    #: Every entity, active or not, of the classes that were read.
    entities: Mapping[str, Sequence[ByName]]
    #: The values of :data:`~flextool.input_data._builder.WHOLE_PARAMETERS` in every alternative.
    values: Mapping[ParameterKey, ValueTable]
    #: (``None`` in these two: not read)
    _profile_alternatives: Mapping[ByName, Sequence[str]] | None
    _storage_alternatives: Mapping[ByName, Sequence[str]] | None
    #: ``None`` after the load of a scenario, which does not read them.
    details: SourceDetails | None = None

    @property
    def profile_alternatives(self) -> Mapping[ByName, Sequence[str]]:
        """The alternatives in which ``profile.profile`` of a profile has a value."""
        if self._profile_alternatives is None:
            raise KeyError("the values of 'profile' were not read")
        return self._profile_alternatives

    @property
    def storage_alternatives(self) -> Mapping[ByName, Sequence[str]]:
        """The alternatives in which a storage has a value, or a null, of any parameter."""
        if self._storage_alternatives is None:
            raise KeyError("the values of 'storage' were not read")
        return self._storage_alternatives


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
    tables: Mapping[ParameterKey, ValueTable | SharedRows]
    #: The source as it is, also in a changed input.
    whole: WholeDatabase
    #: The parameters that were read; ``None``: all.
    read: frozenset[ParameterKey] | None
    _active: Mapping[str, Sequence[ByName]]
    #: Every entity, active or not, those of a changed input after the source's: what the tables count in.
    _entity_names: Mapping[str, Sequence[ByName]]
    _alternative_names: Sequence[str]
    _key_lists: Sequence[KeyList]
    #: The classes whose entities were read; ``None``: all.
    read_classes: frozenset[str] | None = None

    def entities(self, entity_class: str) -> Sequence[ByName]:
        """The active entities of the class, in the source's order."""
        self._class(entity_class)
        if self.read_classes is not None and entity_class not in self.read_classes:
            raise KeyError(f"the entities of '{entity_class}' were not read")
        return self._active.get(entity_class, ())

    def definition(self, entity_class: str, parameter: str) -> Definition:
        try:
            return self.definitions[entity_class, parameter]
        except KeyError:
            raise KeyError(
                f"no parameter '{parameter}' of class '{entity_class}' in the input or in FlexTool's schema"
            ) from None

    def values(self, entity_class: str, parameter: str) -> ValueTable | SharedRows:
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
            self._entity_names.get(entity_class, ()),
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
