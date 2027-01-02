"""Values of a type the parameter does not take: every explicit value against the schema's type list.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data._data import EMPTY, NULL
from flextool.input_derivation._validators._common import value_label

if TYPE_CHECKING:
    from flextool.input_data import InputData, KeyList, StoredValue, ValueTable
    from flextool.input_data._data import ParameterKey

_HEADER = "Values of a type the parameter does not take:\n  "

#: The price ladders: an empty map inside one (a period, a tier, a quantity) gives nothing there, as an empty ladder
#: gives no ladder, so it does not count as a branch with fewer levels.
_LADDERS = frozenset((("commodity", "price_ladder_annual"), ("commodity", "price_ladder_cumulative")))


def _entries(node: dict) -> list[tuple[Any, Any]]:
    """The keys and values of a map in its stored form (a list of pairs or, in the older form, an object); an entry
    that is no pair, as those of an array, has the key ``None``."""
    data = node.get("data")
    if isinstance(data, dict):
        return list(data.items())
    if not isinstance(data, list):
        return []
    return [tuple(e) if isinstance(e, list) and len(e) == 2 else (None, e) for e in data]


def _map_depths(raw: bytes) -> set[int]:
    """The depths of the leaves of a map in its stored form (a definition's default): the map itself is depth 1, a
    nested map one level more, a time series inside a map, which is read as a map of its time stamps, one level more.
    An empty map has no leaves (the empty set: it fits any map rank; the Excel import writes one to cancel a lower
    alternative's value).  An empty map inside a map counts as a leaf."""
    depths: set[int] = set()
    stack = [(json.loads(raw), 1)]
    while stack:
        node, depth = stack.pop()
        entries = _entries(node)
        if not entries and depth > 1:
            depths.add(depth)
        for _key, element in entries:
            kind = element.get("type") if isinstance(element, dict) else None
            if kind == "map":
                stack.append((element, depth + 1))
            else:
                depths.add(depth + 1 if kind == "time_series" else depth)
    return depths


def _held_in_map(node: dict, path: tuple = ()) -> Iterator[tuple[str, tuple]]:
    """``(type, the keys that lead to it)`` of each thing in a map in its stored form that is no number, text or map: an
    array, a time pattern, a date-time, a duration, a time series.  In the order of the map."""
    for key, element in _entries(node):
        kind = element.get("type") if isinstance(element, dict) else None
        if kind == "map":
            yield from _held_in_map(element, (*path, key))
        elif kind is not None:
            yield kind, (*path, key)


def _keys_per_leaf(keys: KeyList) -> np.ndarray:
    """The number of keys that lead to each leaf of a map (to an empty map inside it too)."""
    return keys.keys.select(pl.sum_horizontal(pl.all().is_not_null())).to_series().to_numpy()


class _MapDepths:
    """The depths of the leaves of the maps that the loader reads (as :func:`_map_depths` counts them), each key list
    looked at once."""

    def __init__(self) -> None:
        self._seen: dict[int, tuple[np.ndarray, frozenset[int]]] = {}

    def of(self, table: ValueTable, row: int, *, empty_branches: bool) -> set[int] | frozenset[int]:
        """An empty map inside a map counts as a leaf unless *empty_branches* is False."""
        keys = table.keys_of(row)
        assert keys is not None
        if id(keys) not in self._seen:
            per_leaf = _keys_per_leaf(keys)
            self._seen[id(keys)] = per_leaf, frozenset(np.unique(per_leaf).tolist())
        per_leaf, depths = self._seen[id(keys)]
        kinds = _leaf_kinds(table, row, keys)
        if kinds is None or not (empty := kinds == EMPTY).any():
            return depths
        found = set(np.unique(per_leaf[~empty]).tolist())
        return found | set((np.unique(per_leaf[empty]) + 1).tolist()) if empty_branches else found


def _leaf_kinds(table: ValueTable, row: int, keys: KeyList) -> np.ndarray | None:
    """What the leaves of a value are; ``None`` when the table holds numbers only."""
    start = int(table.start[row])
    return None if table.kinds is None else table.kinds[start : start + keys.height]


#: Why a Spine time series is still one when it is checked: the loader reads every other one as a time map
#: (:mod:`flextool.input_data._time_series_maps`).
_SERIES_KEPT = ("that repeats or ignores the year (FlexTool reads a time series as a map of its time stamps, and "
                "such a series has no single time stamp per value)")


def _has_null_entry(table: ValueTable, row: int) -> bool:
    """Whether an array has a null among its values."""
    keys = table.keys_of(row)
    if keys is None:
        return None in [entry for _key, entry in _entries(json.loads(table.unread[row]))]
    kinds = _leaf_kinds(table, row, keys)
    return kinds is not None and bool((kinds == NULL).any())


def _given(kind: str, depths: set[int] | frozenset[int] | None) -> str:
    """The stored value's type in words."""
    if kind == "map":
        assert depths is not None
        if not depths:
            return "an empty map"
        if len(depths) > 1:
            levels = sorted(depths)
            return (f"a map whose branches have {', '.join(map(str, levels[:-1]))} and {levels[-1]} index levels; "
                    "every branch of a map needs the same number of levels")
        rank = next(iter(depths))
        return f"a map with {rank} index level{'' if rank == 1 else 's'}"
    return {"float": "a number", "str": "a text value", "bool": "a boolean", "array": "an array",
            "time_series": f"a time series {_SERIES_KEPT}", "time_pattern": "a time pattern", "date_time": "a date-time value",
            "duration": "a duration"}.get(kind, f"a value of type '{kind}'")


def _given_unread(raw: bytes) -> str:
    """A map that the loader keeps as it is stored, in words: it holds something that no map of FlexTool has.  The first
    such thing is named, with the keys that lead to it."""
    kind, path = next(_held_in_map(json.loads(raw)))
    given = f"a map holding {_given(kind, None)}"
    if kind == "time_series":           # (the words say why it is refused; one with stamps of its own is a map)
        return given
    keys = " → ".join(f"'{key}'" for key in path)
    instead = ("give the array as a map with a key for each of its values" if kind == "array" else
               "give one of these instead")
    return f"{given} under the key {keys}; a map can hold numbers, texts and other maps: {instead}"


def validate_value_types(data: InputData) -> None:
    """Stop the run on explicit values whose type the parameter does not take (the shipped schema's
    ``parameter_types``, :func:`flextool.update_flextool.shipped_schema.shipped_schema`).

    Spine does not enforce a definition's type list on write (Spine Toolbox's value editor and scripts can store any
    type).  A value off the list was read wrongly or not at all: an array ``inflow`` lost the node's demand
    without a word, a map whose branches differ in depth crashed the reader, a map ``reactance`` crashed with a
    ``TypeError``, a period map ``virtual_unitsize`` changed the model.  Checked: every explicit value of the
    scenario (``data``: the input as the loader made it, the names as the user gave them) of a parameter the schema
    types: its type, a map's number of index levels (:class:`_MapDepths`), that every branch of a map has the
    same depth, and that a map holds only numbers, texts and maps (an array in it is no index level).  An array with a
    null entry is refused too.  The loader reads a Spine time series as a time map; one that cannot be (it repeats or
    ignores the year) is refused here.  One :class:`FlexToolConfigError` lists every
    offender with the types the parameter takes.  Runs first among the input checks (``input_derivation.run``),
    because the others read the values by their schema types.  A parameter the shipped schema does not define is not
    checked."""
    if errors := [text for _key, _value, text in wrong_types(data)]:
        raise FlexToolConfigError(_HEADER + "\n  ".join(errors))


def wrong_types(data: InputData) -> Iterator[tuple[ParameterKey, StoredValue, str]]:
    """The values that :func:`validate_value_types` refuses: the parameter, the value and the sentence about it."""
    from flextool.update_flextool.shipped_schema import ranks_in_words, shipped_schema

    types = shipped_schema().value_types
    map_depths = _MapDepths()
    for (cls, par), table in data.tables.items():
        allowed = types.get((cls, par))
        if not allowed:
            continue
        names = {name for name, _rank in allowed}
        for row, kind in enumerate(table.types):
            if kind is None:
                continue
            if row in table.problems:
                yield (cls, par), table.row(row), table.problems[row]
                continue
            depths: set[int] | frozenset[int] | None = None
            if kind == "map":
                if row in table.unread:
                    yield (cls, par), table.row(row), (
                        f"{value_label(cls, par, table.row(row))}: {_given_unread(table.unread[row])}; {par} takes "
                        f"{ranks_in_words(allowed)}.")
                    continue
                depths = map_depths.of(table, row, empty_branches=(cls, par) not in _LADDERS)
                if not depths and "map" in names:
                    continue  # an empty map
                if len(depths) == 1 and ("map", next(iter(depths))) in allowed:
                    continue
            elif kind in names:
                if kind == "array" and _has_null_entry(table, row):
                    yield (cls, par), table.row(row), (
                        f"{value_label(cls, par, table.row(row))}: an array with a null entry; leave the entry out of the "
                        "array.")
                continue
            yield (cls, par), table.row(row), (
                f"{value_label(cls, par, table.row(row))}: {_given(kind, depths)}; {par} takes {ranks_in_words(allowed)}.")
