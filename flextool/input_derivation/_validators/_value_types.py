"""Values of a type the parameter does not take: every explicit value against the schema's type list.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data._data import EMPTY, NULL
from flextool.input_derivation._validators._common import value_label

if TYPE_CHECKING:
    from flextool.input_data import InputData, KeyList, ValueTable

#: Value types that hold one level of their own inside a map (spinedb-api's indexed values).
_INDEXED_TYPES = frozenset(("time_series", "array", "time_pattern"))

_HEADER = "Values of a type the parameter does not take:\n  "

#: The price ladders: an empty map inside one (a period, a tier, a quantity) gives nothing there, as an empty ladder
#: gives no ladder, so it does not count as a branch with fewer levels.
_LADDERS = frozenset((("commodity", "price_ladder_annual"), ("commodity", "price_ladder_cumulative")))


def _elements(node: dict) -> list:
    """The values of a map in its stored form (a list of pairs or, in the older form, an object)."""
    data = node.get("data")
    if isinstance(data, dict):
        return list(data.values())
    return [e[1] if isinstance(e, list) and len(e) == 2 else e for e in data] if isinstance(data, list) else []


def _map_depths(raw: bytes, empty_branches: bool = True) -> set[int]:
    """The depths of the leaves of a map in its stored form (one that the loader does not read, or a definition's
    default), as spinedb-api's ``map_dimensions`` counts them: the map itself is depth 1, a nested map one level
    more, a time series or array inside a map one level more.  An empty map has no leaves (the empty set: it fits any
    map rank; the Excel import writes one to cancel a lower alternative's value).  An empty map inside a map counts
    as a leaf unless *empty_branches* is False."""
    depths: set[int] = set()
    stack = [(json.loads(raw), 1)]
    while stack:
        node, depth = stack.pop()
        elements = _elements(node)
        if not elements and empty_branches and depth > 1:
            depths.add(depth)
        for element in elements:
            kind = element.get("type") if isinstance(element, dict) else None
            if kind == "map":
                stack.append((element, depth + 1))
            else:
                depths.add(depth + 1 if kind in _INDEXED_TYPES else depth)
    return depths


def _keys_per_leaf(keys: KeyList) -> np.ndarray:
    """The number of keys that lead to each leaf of a map (to an empty map inside it too)."""
    return keys.keys.select(pl.sum_horizontal(pl.all().is_not_null())).to_series().to_numpy()


class _MapDepths:
    """The depths of the leaves of the maps of an input (as :func:`_map_depths` counts them), each key list looked at
    once."""

    def __init__(self) -> None:
        self._seen: dict[int, tuple[np.ndarray, frozenset[int]]] = {}

    def of(self, table: ValueTable, row: int, *, empty_branches: bool) -> set[int] | frozenset[int]:
        keys = table.keys_of(row)
        if keys is None:
            return _map_depths(table.unread[row], empty_branches)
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
#: (:mod:`flextool.spinedb_backend._time_series_maps`).
_SERIES_KEPT = ("that repeats or ignores the year (FlexTool reads a time series as a map of its time stamps, and "
                "such a series has no single time stamp per value)")


def _holds_time_series(raw: bytes) -> bool:
    """Whether a map in its stored form holds a time series at any depth (one that repeats or ignores the year: the
    others are read as maps)."""
    stack = [json.loads(raw)]
    while stack:
        for element in _elements(stack.pop()):
            kind = element.get("type") if isinstance(element, dict) else None
            if kind == "time_series":
                return True
            if kind == "map":
                stack.append(element)
    return False


def _has_null_entry(table: ValueTable, row: int) -> bool:
    """Whether an array has a null among its values."""
    keys = table.keys_of(row)
    if keys is None:
        return None in _elements(json.loads(table.unread[row]))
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


def validate_value_types(data: InputData) -> None:
    """Stop the run on explicit values whose type the parameter does not take (the shipped schema's
    ``parameter_types``, :func:`flextool.update_flextool.shipped_schema.shipped_schema`).

    Spine does not enforce a definition's type list on write (Spine Toolbox's value editor and scripts can store any
    type).  A value off the list was read wrongly or not at all: an array ``inflow`` lost the node's demand
    without a word, a map whose branches differ in depth crashed the reader, a map ``reactance`` crashed with a
    ``TypeError``, a period map ``virtual_unitsize`` changed the model.  Checked: every explicit value of the
    scenario (``data``: the input as the loader made it, the names as the user gave them) of a parameter the schema
    types: its type, a map's number of index levels (:class:`_MapDepths`), and that every branch of a map has the
    same depth.  An array with a null entry is refused too.  The loader reads a Spine time series as a time map; one
    that cannot be (it repeats or ignores the year) is refused here.  One :class:`FlexToolConfigError` lists every
    offender with the types the parameter takes.  Runs first among the input checks (``input_derivation.run``),
    because the others read the values by their schema types.  A parameter the shipped schema does not define is not
    checked."""
    from flextool.update_flextool.shipped_schema import ranks_in_words, shipped_schema

    types = shipped_schema().value_types
    map_depths = _MapDepths()
    errors: list[str] = []
    for (cls, par), table in data.tables.items():
        allowed = types.get((cls, par))
        if not allowed:
            continue
        names = {name for name, _rank in allowed}
        for row, kind in enumerate(table.types):
            if kind is None:
                continue
            depths: set[int] | frozenset[int] | None = None
            if kind == "map":
                if row in table.unread and _holds_time_series(table.unread[row]):
                    errors.append(f"{value_label(cls, par, table.row(row))}: a map holding a time series "
                                  f"{_SERIES_KEPT}; {par} takes {ranks_in_words(allowed)}.")
                    continue
                depths = map_depths.of(table, row, empty_branches=(cls, par) not in _LADDERS)
                if not depths and "map" in names:
                    continue  # an empty map
                if len(depths) == 1 and ("map", next(iter(depths))) in allowed:
                    continue
            elif kind in names:
                if kind == "array" and _has_null_entry(table, row):
                    errors.append(f"{value_label(cls, par, table.row(row))}: an array with a null entry; leave the "
                                  "entry out of the array.")
                continue
            errors.append(f"{value_label(cls, par, table.row(row))}: {_given(kind, depths)}; {par} takes "
                          f"{ranks_in_words(allowed)}.")
    if errors:
        raise FlexToolConfigError(_HEADER + "\n  ".join(errors))
