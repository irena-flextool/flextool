"""Values of a type the parameter does not take: every explicit value against the schema's type list.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import json
import re

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.spinedb_backend._storage_view_mapping import is_projected

#: Value types that hold one level of their own inside a map (spinedb-api's indexed values).
_INDEXED_TYPES = frozenset(("time_series", "array", "time_pattern"))

_HEADER = "Values of a type the parameter does not take:\n  "

#: The price ladders: an empty map inside one (a period, a tier, a quantity) gives nothing there, as an empty ladder
#: gives no ladder, so it does not count as a branch with fewer levels.
_LADDERS = frozenset((("commodity", "price_ladder_annual"), ("commodity", "price_ladder_cumulative")))

#: The data of an empty map in its database JSON (a list or, in the older form, an object).
_RAW_EMPTY_DATA = re.compile(rb'"data"\s*:\s*(?:\[\s*\]|\{\s*\})')


def _map_depths(raw: bytes, empty_branches: bool = True) -> set[int]:
    """The depths of the leaves of a map value's database JSON, as spinedb-api's ``map_dimensions`` counts them:
    the map itself is depth 1, a nested map one level more, a time series or array inside a map one level more.
    An empty map has no leaves (the empty set: it fits any map rank; the Excel import writes one to cancel a lower
    alternative's value).  A map without a nested typed value (no ``"type"`` in its JSON: a quoted key or text
    cannot hold that sequence unescaped) is depth 1, or empty, without being decoded; a nested one is decoded as
    JSON and walked (no value objects).  An empty map inside a map counts as a leaf unless *empty_branches* is
    False."""
    if b'"type"' not in raw:
        return set() if _RAW_EMPTY_DATA.search(raw) else {1}
    depths: set[int] = set()
    stack = [(json.loads(raw), 1)]
    while stack:
        node, depth = stack.pop()
        data = node.get("data")
        if isinstance(data, dict):
            elements = list(data.values())
        elif isinstance(data, list):
            elements = [e[1] if isinstance(e, list) and len(e) == 2 else e for e in data]
        else:
            elements = []
        if not elements and empty_branches:
            depths.add(depth)
        for element in elements:
            kind = element.get("type") if isinstance(element, dict) else None
            if kind == "map":
                stack.append((element, depth + 1))
            elif kind in _INDEXED_TYPES:
                depths.add(depth + 1)
            else:
                depths.add(depth)
    return depths


#: Why a Spine time series is still one when it is checked: every other one is read as a time map
#: (:mod:`flextool.spinedb_backend._time_series_maps`).
_SERIES_KEPT = ("that repeats or ignores the year (FlexTool reads a time series as a map of its time stamps, and "
                "such a series has no single time stamp per value)")


def _holds_time_series(raw: bytes) -> bool:
    """Whether the database JSON of a map holds a time series at any depth (one that repeats or ignores the year:
    the others are read as maps)."""
    if b'"time_series"' not in raw:
        return False
    stack = [json.loads(raw)]
    while stack:
        node = stack.pop()
        data = node.get("data")
        elements = (list(data.values()) if isinstance(data, dict)
                    else [e[1] if isinstance(e, list) and len(e) == 2 else e for e in data or []])
        for element in elements:
            kind = element.get("type") if isinstance(element, dict) else None
            if kind == "time_series":
                return True
            if kind == "map":
                stack.append(element)
    return False


def _has_null_entry(raw: bytes | str) -> bool:
    """Whether the database JSON of an array has a null among its values (spinedb-api reads it as the text ``None``)."""
    if isinstance(raw, str):
        raw = raw.encode()
    return b"null" in raw and None in json.loads(raw).get("data", ())


def _given(kind: str, depths: set[int] | None) -> str:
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


def validate_value_types(db) -> None:
    """Stop the run on explicit values whose type the parameter does not take (the shipped schema's
    ``parameter_types``, :func:`flextool.update_flextool.shipped_schema.shipped_schema`).

    Spine does not enforce a definition's type list on write (Spine Toolbox's value editor and scripts can store any
    type).  A value off the list was read wrongly or not at all: an array ``inflow`` lost the node's demand
    without a word, a map whose branches differ in depth crashed the reader, a map ``reactance`` crashed with a
    ``TypeError``, a period map ``virtual_unitsize`` changed the model.  Checked: every explicit value of the
    scenario (``db``: the scenario-filtered mapping, the names as the user gave them) of a parameter the schema
    types: its type, a map's number of index levels (:func:`_map_depths`), and that every branch of a map has the
    same depth.  An array with a null entry is refused too.  A Spine time series is read as a time map before this check; one that cannot be (it repeats or
    ignores the year) is refused here.  One :class:`FlexToolConfigError` lists every offender with the types the parameter takes.  Runs
    first among the input checks (``input_derivation.run``), because the others read the values by their schema
    types.  A parameter the shipped schema does not define is not checked."""
    from flextool.update_flextool.shipped_schema import ranks_in_words, shipped_schema

    types = shipped_schema().value_types
    depth_seen: dict[tuple[bytes, bool], set[int]] = {}
    errors: list[str] = []
    for pv in db.find_parameter_values():
        kind = pv["type"]
        if kind is None or is_projected(pv):
            continue
        cls, par = pv["entity_class_name"], pv["parameter_definition_name"]
        allowed = types.get((cls, par))
        if not allowed:
            continue
        depths: set[int] | None = None
        if kind == "map":
            raw = pv["value"]
            if isinstance(raw, str):
                raw = raw.encode()
            key = (raw, (cls, par) not in _LADDERS)
            depths = depth_seen.get(key)
            if depths is None:
                depths = depth_seen[key] = _map_depths(*key)
            if _holds_time_series(raw):
                entity = ", ".join(str(b) for b in pv["entity_byname"])
                errors.append(f"{cls} '{entity}', parameter '{par}' (alternative '{pv['alternative_name']}'): "
                              f"a map holding a time series {_SERIES_KEPT}; {par} takes {ranks_in_words(allowed)}.")
                continue
            if not depths and any(name == "map" for name, _rank in allowed):
                continue  # an empty map
            if len(depths) == 1 and ("map", next(iter(depths))) in allowed:
                continue
        elif any(name == kind for name, _rank in allowed):
            if kind == "array" and _has_null_entry(pv["value"]):
                entity = ", ".join(str(b) for b in pv["entity_byname"])
                errors.append(f"{cls} '{entity}', parameter '{par}' (alternative '{pv['alternative_name']}'): "
                              "an array with a null entry; leave the entry out of the array.")
            continue
        entity = ", ".join(str(b) for b in pv["entity_byname"])
        errors.append(f"{cls} '{entity}', parameter '{par}' (alternative '{pv['alternative_name']}'): "
                      f"{_given(kind, depths)}; {par} takes {ranks_in_words(allowed)}.")
    if errors:
        raise FlexToolConfigError(_HEADER + "\n  ".join(errors))
