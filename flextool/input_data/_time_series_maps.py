"""Spine time series read as time maps.

Spine Toolbox can store a time-varying value as a *time series* (fixed or variable resolution), FlexTool's time
parameters take a *map* keyed by time steps.  The input loader reads every time series (also one inside a map, e.g. a
stochastic branch) as the equal 1-D map keyed by its time stamps as text, ``2050-01-01T00:00:00`` (the form in which
date-time timelines name their steps; spinedb-api writes a date-time map key so too), its index named ``time``:
nothing after the loader sees a time series.  The database file is not changed.

A time series that repeats or ignores the year has no single stamp per value; it is left as it is and the value-type
check (``input_derivation._validators.validate_value_types``) refuses it with that reason.  On a timeline whose
steps are not date-time stamps (``t0001`` ...), the converted keys are no time steps: the time-series key check says
so, naming the value as a time series (``InputData``: ``StoredValue.origin``).
"""
from __future__ import annotations

import json
from typing import Any

#: The index name of a converted series (the name FlexTool's time maps carry).
TIME_INDEX_NAME = "time"


def _series_as_map(stored: dict, stamps_seen: dict[str, list[str]]) -> dict | None:
    """The database JSON (a dict) of the 1-D map equal to the time series *stored* (its database JSON): its time
    stamps as text, seconds included, the index named ``time``; ``None`` when it repeats or ignores the year (it has
    no single stamp per value).  *stamps_seen* keeps the stamps of a fixed-resolution index by its JSON and length
    (series of one model usually share one)."""
    import numpy as np
    from spinedb_api.parameter_value import from_dict

    index = stored.get("index")
    data = stored.get("data")
    if isinstance(index, dict) and isinstance(data, list):        # fixed resolution: the stamps follow from the index
        if index.get("repeat") or index.get("ignore_year"):
            return None
        key = f"{json.dumps(index, sort_keys=True)}#{len(data)}"
        stamps = stamps_seen.get(key)
        if stamps is None:
            series = from_dict({**stored, "type": "time_series"})
            stamps = stamps_seen[key] = np.datetime_as_string(series.indexes.astype("datetime64[s]"),
                                                              unit="s").tolist()
        values = data
    else:
        series = from_dict({**stored, "type": "time_series"})
        if series.repeat or series.ignore_year:
            return None
        stamps = np.datetime_as_string(series.indexes.astype("datetime64[s]"), unit="s").tolist()
        values = np.asarray(series.values, dtype=float).tolist()
    return {"type": "map", "index_type": "str", "rank": 1, "index_name": TIME_INDEX_NAME,
            "data": list(zip(stamps, values))}


def _as_map_json(stored: Any, kind: str, stamps_seen: dict[str, list[str]]) -> dict | None:
    """The database JSON (a dict) of the stored value *stored* (its decoded database JSON, type *kind*) with every
    time series in it replaced by its map (:func:`_series_as_map`); ``None`` when one cannot be (or none is there)."""
    if kind == "time_series":
        return _series_as_map(stored, stamps_seen)
    data = stored.get("data") if isinstance(stored, dict) else None
    if isinstance(data, dict):
        entries = [[key, element] for key, element in data.items()]
    elif isinstance(data, list):
        entries = [list(entry) for entry in data]
    else:
        return None
    changed = False
    for entry in entries:
        element = entry[1] if len(entry) == 2 else None
        element_kind = element.get("type") if isinstance(element, dict) else None
        if element_kind not in ("time_series", "map"):
            continue
        as_map = _as_map_json(element, element_kind, stamps_seen)
        if as_map is None:
            if element_kind == "time_series":
                return None     # repeats / ignores the year: the whole value stays as stored
            continue
        entry[1] = as_map
        changed = True
    if not changed:
        return None
    out = dict(stored)
    out["data"] = entries
    out.setdefault("type", "map")
    return out
