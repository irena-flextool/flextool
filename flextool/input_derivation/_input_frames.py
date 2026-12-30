"""The ``input/`` frames of the spec lists (:mod:`flextool.input_derivation._specs`), made from the run's input.

:class:`InputFrames` makes the three kinds of frame: the defaults of parameters, the entities of classes and the values
of parameters.  Every column is a text and every cell the ``str()`` of a name, a key or a value.  A number is therefore
written as Python writes it (``1e-05``), which polars does not always do (``0.00001``): each distinct number is
formatted by Python once, and the rows refer to the texts.
"""
from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Iterator, Sequence
from itertools import groupby
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import InputData, KeyList, ValueTable
from flextool.input_data._data import BOOLEAN, EMPTY_MAP, SCALAR, TEXT, ByName

#: ``filter_in_type`` words of a map with that many index levels.
_MAP_DEPTHS = {f"{depth}d_map": depth for depth in range(1, 6)}

#: The number of rows, or a little more, that are laid out at a time: it bounds the arrays and Python texts between the
#: numbers and the frame.
_ROWS_AT_A_TIME = 200_000


class _Value(NamedTuple):
    """One value to write: the cells before its keys (*names*), and the row *at* of *table* with its *keys*."""

    names: tuple[str, ...]
    table: ValueTable
    at: int
    keys: KeyList
    with_leaf: bool


class InputFrames:
    """The frames of *data*: the run's input with its storages and without the hidden start-up arcs."""

    def __init__(self, data: InputData) -> None:
        self._data = data
        self._active: dict[str, frozenset[ByName]] = {}
        #: The key columns of a key list as texts, by its id; ``None`` where a branch is shorter than another.
        self._key_texts: dict[int, list[pl.Series] | None] = {}

    # -- the frames ------------------------------------------------------------------------------------------------

    def defaults(self, *, cl_pars: Iterable[tuple[str, str]], header: str,
                 filter_in_type: Collection[str] | None = None) -> pl.DataFrame:
        """``class, parameter, default`` of each parameter in *cl_pars* (only those whose default has a type in
        *filter_in_type*).  A default that is no number, text or boolean is an input error."""
        rows = []
        for cls, name in cl_pars:
            definition = self._data.definition(cls, name)
            if filter_in_type is not None and definition.default_type not in filter_in_type:
                continue
            if definition.default_type not in ("str", "float", "bool"):
                raise FlexToolConfigError("Default_value found in a parameter definition not of supported default type"
                                          f"\nParameter: {name}")
            rows.append((cls, name, _scalar_text(definition.default)))
        return _frame_of_rows(rows, _columns(header))

    def entities(self, *, classes: Iterable[str], header: str,
                 entity_dimens: Sequence[Sequence[int]] | None = None) -> pl.DataFrame:
        """The entities of *classes*, one class after the other; *entity_dimens* are the elements of each class's
        entities to write, in their order (``None``: all)."""
        rows: list[tuple[str, ...]] = []
        for i, cls in enumerate(classes):
            entities = self._data.entities(cls)
            rows += entities if entity_dimens is None else [
                tuple(entity[element] for element in entity_dimens[i]) for entity in entities]
        return _frame_of_rows(rows, _columns(header))

    def values(self, *, cl_pars: Iterable[tuple[str, str]], header: str, filter_in_type: Iterable[str] | None = None,
               filter_out_index: str | None = None, filter_in_index: str | None = None, filter_in_value: Any = None,
               no_value: bool = False, param_print: bool = False, dimens: Sequence[int] | None = None,
               no_entity: bool = False, fill_default: bool = False) -> pl.DataFrame:
        """The values of the parameters *cl_pars*, one parameter after the other, each in the input's order.

        A map gives a row per leaf with its keys, an array a row per element, a scalar one row.  The entity's names
        come first (element *i* in column ``dimens[i]``), then with *param_print* the parameter's name (alone with
        *no_entity*; an array has none), the keys and the value (*no_value*: none, but for an array).  A row that is
        shorter than *header* is filled with ``""``, a longer one cut.  A leaf above the deepest level stands right after
        its keys, and the last column is then ``None``.

        *filter_in_type* are the types to write, with at most one ``Nd_map`` (a map of N levels).  *filter_out_index*
        and *filter_in_index* leave out the maps whose outer label is, or is not, that one.  *filter_in_value* is the
        scalar to write, or a set of them.  *fill_default* adds a row with the parameter's default for each entity
        without a value.  A type that cannot be written is an input error."""
        columns = _columns(header)
        types, depth = _accepted_types(filter_in_type)
        scalars = filter_in_value if filter_in_value is None or isinstance(filter_in_value, (set, frozenset)) else {
            filter_in_value}

        def names_of(entity: ByName, parameter: str) -> tuple[ByName, ByName]:
            """The entity's names in their columns, and with the parameter's."""
            if dimens is not None:
                ordered = [""] * len(entity)
                for i, dim in enumerate(dimens):
                    ordered[dim] = entity[i]
                entity = tuple(ordered)
            return entity, entity if not param_print else (parameter,) if no_entity else (*entity, parameter)

        def chosen(parameter: str, rows: Iterable[tuple[ByName, str, ValueTable, int]]) -> Iterator[_Value]:
            for entity, kind, table, at in rows:
                if types and kind not in types:
                    continue
                entity, names = names_of(entity, parameter)
                keys = table.keys_of(at)
                if keys is None:
                    raise _unsupported_type(entity, parameter, types, kind)
                if keys.form == "map":
                    label = keys.level(()).label
                    if (filter_out_index and label == filter_out_index or filter_in_index and label != filter_in_index
                            or depth is not None and depth != len(keys.levels)):
                        continue
                    yield _Value(names, table, at, keys, not no_value)
                elif keys.form == "array":
                    yield _Value(entity, table, at, keys, True)
                elif scalars is None or table.value(at) in scalars:
                    yield _Value(names, table, at, keys, not no_value)

        parts = []
        for cls, name in cl_pars:
            rows = list(self._rows(cls, name))
            parts += self._blocks(chosen(name, rows), columns)
            default = self._data.definition(cls, name).default if fill_default else None
            if default is not None and (scalars is None or default in scalars):
                given = {entity for entity, *_ in rows}
                tail = () if no_value else (_scalar_text(default),)
                parts.append(_frame_of_rows([(*names_of(entity, name)[1], *tail) for entity in self._data.entities(cls)
                                             if entity not in given], columns))
        return pl.concat(parts) if parts else _frame_of_rows([], columns)

    # -- the rows --------------------------------------------------------------------------------------------------

    def _rows(self, cls: str, name: str) -> Iterator[tuple[ByName, str, ValueTable, int]]:
        """``(entity, type, table, row)`` of the values of the class's entities, without the nulls.  (A hidden start-up
        arc is no entity, but keeps its start-up values.)"""
        if cls not in self._active:
            self._active[cls] = frozenset(self._data.entities(cls))
        active, values = self._active[cls], self._data.values(cls, name)
        places = [(values, row) for row in range(values.height)] if isinstance(values, ValueTable) else values.places
        for position, kind, place in zip(values.entity.tolist(), values.types, places, strict=True):
            entity = values.entity_names[position]
            if kind is not None and entity in active:
                yield entity, kind, *place

    def _blocks(self, values: Iterable[_Value], columns: list[str]) -> Iterator[pl.DataFrame]:
        """The frames of *values*, one for each run of values whose cells stand in the same columns."""
        def cells(value: _Value) -> tuple:
            even = value.keys is SCALAR or value.keys.form == "array" or self._keys_as_texts(value.keys) is not None
            n_keys = len(value.keys.levels) if value.keys.form == "map" else 0
            return (even, len(value.names), n_keys, value.with_leaf) if even else (even, id(value.keys), value.at)

        filled = (value for value in values if value.keys.height)
        for (even, *_), group in groupby(filled, key=cells):
            if even:
                yield from (self._even_block(some, columns) for some in _some_at_a_time(group))
            else:
                yield from (_frame_of_rows(_uneven_rows(value), columns) for value in group)

    def _even_block(self, values: list[_Value], columns: list[str]) -> pl.DataFrame:
        """The frame of *values* that have a leaf at the end of every row."""
        heights = np.array([value.keys.height for value in values])
        height = int(heights.sum())
        cells = [pl.Series(texts, dtype=pl.String) for texts in zip(*(value.names for value in values), strict=True)]
        if height != len(values):
            of_row = np.repeat(np.arange(len(values)), heights)
            cells = [names.gather(of_row) for names in cells]
        if values[0].keys.form == "map":
            cells += self._joined_keys([value.keys for value in values], heights)
        if values[0].with_leaf and len(cells) < len(columns):
            cells.append(_leaf_texts(values))
        cells += [pl.repeat("", height, dtype=pl.String, eager=True)] * (len(columns) - len(cells))
        return pl.DataFrame([texts.alias(column) for column, texts in zip(columns, cells)])

    def _joined_keys(self, lists: list[KeyList], heights: np.ndarray) -> list[pl.Series]:
        """The key columns of *lists* one after the other; each distinct list is there once, for all its values."""
        distinct = {id(keys): keys for keys in lists}
        first, texts = {}, [self._keys_as_texts(keys) for keys in distinct.values()]
        end = 0
        for at, keys in distinct.items():
            first[at], end = end, end + keys.height
        columns = [pl.concat(level, rechunk=True) if len(level) > 1 else level[0] for level in zip(*texts, strict=True)]
        if len(lists) == 1:
            return columns
        starts = np.array([first[id(keys)] for keys in lists])
        before = np.cumsum(heights) - heights
        rows = np.arange(int(heights.sum())) + np.repeat(starts - before, heights)
        return [column.gather(rows) for column in columns]

    def _keys_as_texts(self, keys: KeyList) -> list[pl.Series] | None:
        """The key columns of a map as texts; ``None`` when a leaf stands above the deepest level."""
        if id(keys) not in self._key_texts:
            columns = keys.keys.get_columns()
            self._key_texts[id(keys)] = None if columns[-1].null_count() else [
                (column if column.dtype == pl.String else _number_texts(column.to_numpy())).alias("")
                for column in columns]
        return self._key_texts[id(keys)]


def _accepted_types(filter_in_type: Iterable[str] | None) -> tuple[list[str] | None, int | None]:
    """The stored types to write (``None``: all) and the number of levels of a map (``None``: any)."""
    if filter_in_type is None:
        return None, None
    listed = list(filter_in_type)
    types, maps = [t for t in listed if t not in _MAP_DEPTHS], [_MAP_DEPTHS[t] for t in listed if t in _MAP_DEPTHS]
    if len(maps) > 1:
        raise _logged("Trying to have two different dimensionalities in the same parameter to be written out")
    return (types + ["map"], maps[0]) if maps else (types, None)


def _unsupported_type(entity: ByName, parameter: str, types: list[str] | None, kind: str) -> FlexToolConfigError:
    return _logged("Input data found in a parameter not of supported type."
                   f"\nEntity: {','.join(entity)}"
                   f"\nParameter: {parameter}"
                   f"\nSupported types: {types or ['bool', 'str', 'float', 'array', 'map']}"
                   f"\nParameter type: {kind}")


def _logged(message: str) -> FlexToolConfigError:
    logging.error(message)
    return FlexToolConfigError(message)


# -- the cells -----------------------------------------------------------------------------------------------------


def _columns(header: str) -> list[str]:
    return [column.strip() for column in header.split(",")]


def _frame_of_rows(rows: Sequence[Sequence[str]], columns: list[str]) -> pl.DataFrame:
    """The frame of rows of texts; a row that is too short is filled with ``""``, one that is too long is cut."""
    cells: list[list[str]] = [[] for _ in columns]
    for row in rows:
        for i, column in enumerate(cells):
            column.append(row[i] if i < len(row) else "")
    return pl.DataFrame(dict(zip(columns, cells)), schema=dict.fromkeys(columns, pl.String))


def _scalar_text(value: float | str | bool) -> str:
    """The text of a default; a whole number is a float, as in the values."""
    return str(float(value)) if type(value) is int else str(value)


def _some_at_a_time(values: Iterable[_Value]) -> Iterator[list[_Value]]:
    """*values* in lists of :data:`_ROWS_AT_A_TIME` rows; a value is not divided."""
    some, height = [], 0
    for value in values:
        some.append(value)
        height += value.keys.height
        if height >= _ROWS_AT_A_TIME:
            yield some
            some, height = [], 0
    if some:
        yield some


def _uneven_rows(value: _Value) -> list[tuple[str, ...]]:
    """The rows of a map with a leaf above its deepest level: the leaf follows its keys, the short rows are filled with
    ``""`` and end with ``None``.  An empty map inside the map gives none."""
    table, start = value.table, int(value.table.start[value.at])
    rows = [[*(key for key in path if key is not None), leaf]
            for path, leaf in zip(value.keys.keys.iter_rows(), table.leaves(start, start + value.keys.height), strict=True)
            if leaf is not EMPTY_MAP]
    width = max(map(len, rows), default=0)
    out = []
    for row in rows:
        row += [None] * (width - len(row))
        cells = ["" if cell is None else str(cell) for cell in row[:-1]]
        out.append((*value.names, *cells, *([str(row[-1])] if value.with_leaf else ())))
    return out


def _leaf_texts(values: list[_Value]) -> pl.Series:
    """The texts of the leaves of *values*, one value after the other."""
    parts = []
    for value in values:
        start = int(value.table.start[value.at])
        parts.append((value.table, start, start + value.keys.height))
    out = _number_texts(np.concatenate([table.numbers[start:end] for table, start, end in parts]))
    at, places, texts = 0, [], []
    for table, start, end in parts:
        if table.kinds is not None:
            for i in np.flatnonzero(table.kinds[start:end]).tolist():
                kind = table.kinds[start + i]
                places.append(at + i)
                texts.append(table.texts[start + i] if kind == TEXT
                             else str(bool(table.numbers[start + i])) if kind == BOOLEAN else "None")
        at += end - start
    return out.scatter(places, texts) if places else out


def _number_texts(numbers: np.ndarray) -> pl.Series:
    """``str()`` of each number; each distinct one (by its bits: ``-0.0`` is not ``0.0``) is formatted once."""
    distinct, which = np.unique(numbers.view(np.int64), return_inverse=True)
    return pl.Series(list(map(str, distinct.view(np.float64).tolist())), dtype=pl.String).gather(which)
