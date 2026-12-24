"""Spine time series read as time maps: one conversion for every reader of an input database.

Spine Toolbox can store a time-varying value as a *time series* (fixed or variable resolution), FlexTool's time
parameters take a *map* keyed by time steps.  :func:`read_time_series_as_maps` makes an open
:class:`spinedb_api.DatabaseMapping` read every time series (also one inside a map, e.g. a stochastic branch) as the
equal 1-D map keyed by its time stamps as text, ``2050-01-01T00:00:00`` (the form in which date-time timelines name
their steps; spinedb-api writes a date-time map key so too), its index named ``time``.  The conversion is made in the
mapping's ``parameter_value`` subquery (the public hook spinedb-api's own filters use), so the items, the raw queries
of the engine's reader and every check read the map: nothing downstream sees a time series.  The database file is
not changed.

A time series that repeats or ignores the year has no single stamp per value; it is left as it is and the value-type
check (``input_derivation._validators.validate_value_types``) refuses it with that reason.  On a timeline whose
steps are not date-time stamps (``t0001`` ...), the converted keys are no time steps: the time-series key check says
so, naming the value as a time series (:func:`stored_as_time_series`).
"""
from __future__ import annotations

import json
import weakref
from functools import partial
from typing import Any

#: The index name of a converted series (the name FlexTool's time maps carry).
TIME_INDEX_NAME = "time"

#: Ids of the parameter values each mapping reads as converted time series (for the messages that name them).
_CONVERTED: weakref.WeakKeyDictionary[Any, frozenset[int]] = weakref.WeakKeyDictionary()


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


def read_time_series_as_maps(db) -> None:
    """Make the open mapping *db* read every Spine time series as a time map (:func:`_as_map_json`).

    Call it right after the mapping is opened, before anything is read from it (a scenario filter can come before
    or after it).  The values to convert are found with one query (``type`` is ``time_series``, or a map whose
    stored JSON holds one) and converted once; a database without any costs only that query.  A later open of the
    same unchanged file reuses the conversion (:data:`_LAST_FILE`).  Applying it twice to one mapping is a no-op."""
    import sqlalchemy as sa

    if db in _CONVERTED:
        return
    with db:   # (a mapping not yet entered gets its session for the setup only)
        sq = db.parameter_value_sq
        file_key = _file_key(db)
        if file_key is not None and _LAST_FILE[:1] == [file_key]:
            converted_ids, chunks = _LAST_FILE[1], _LAST_FILE[2]
            _CONVERTED[db] = converted_ids
            if chunks:
                db.override_parameter_value_sq_maker(partial(_converting_sq, original=sq, chunks=chunks))
            return
        rows = db.query(sq.c.id, sq.c.type, sq.c.value).filter(
            (sq.c.type == "time_series")
            | ((sq.c.type == "map") & (sa.func.instr(sq.c.value, sa.literal(b'"time_series"')) > 0))
        ).all()
        converted: dict[int, str] = {}
        stamps_seen: dict[str, list[str]] = {}
        for row in rows:
            as_map = _as_map_json(json.loads(row.value), row.type, stamps_seen)
            if as_map is None:
                continue    # repeats / ignores the year: the value-type check refuses it; or text that reads so
            as_map.pop("type")   # (the type is the row's, not part of a top-level value's JSON)
            converted[int(row.id)] = json.dumps(as_map)
        _CONVERTED[db] = converted_ids = frozenset(converted)
        chunks = _chunks(converted)
        if file_key is not None:
            _LAST_FILE[:] = [file_key, converted_ids, chunks]
        if chunks:
            db.override_parameter_value_sq_maker(partial(_converting_sq, original=sq, chunks=chunks))


#: ``[file key, converted ids, chunks]`` of the database file converted last (:func:`_file_key`): a run opens its
#: input database several times, and each open after the first reuses the conversion.
_LAST_FILE: list = []


def _file_key(db) -> tuple | None:
    """``(path, size, modification time)`` of the SQLite file of the mapping *db*; ``None`` for another database
    (nothing is reused)."""
    import os

    url = getattr(db, "sa_url", None)
    path = getattr(url, "database", None) if url is not None and url.drivername.startswith("sqlite") else None
    if not path:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (os.path.realpath(path), stat.st_size, stat.st_mtime_ns)


#: Most characters of database JSON one bound text of :func:`_converting_sq` carries (SQLite refuses a text over
#: 1e9 bytes; a chunk of 64 MB is ~170 hourly-year series).
_CHUNK_CHARS = 64_000_000


def _chunks(converted: dict[int, str]) -> list[str]:
    """*converted* (value id: database JSON text of an object) as JSON objects ``{id: that object}`` of at most about
    :data:`_CHUNK_CHARS` characters each (a larger value alone in its chunk).  The texts are embedded as they are
    (no second encoding)."""
    chunks: list[str] = []
    part: list[str] = []
    size = 0
    for value_id, text in converted.items():
        if part and size + len(text) > _CHUNK_CHARS:
            chunks.append("{" + ",".join(part) + "}")
            part, size = [], 0
        part.append(f'"{value_id}":{text}')
        size += len(text)
    if part:
        chunks.append("{" + ",".join(part) + "}")
    return chunks


def _converting_sq(db_map, *, original, chunks: list[str]):
    """The ``parameter_value`` subquery of *db_map*: *original*'s rows, those whose id is a key of the *chunks*
    (:func:`_chunks`) with the database JSON there and the type ``map``.  ``json_each`` reads the chunks into one
    materialised CTE that SQLite joins by an automatic index on ``id``: one pass over the texts per query, whatever
    the number of converted values."""
    import sqlalchemy as sa

    parts = []
    for chunk in chunks:
        each = sa.func.json_each(sa.literal(chunk)).table_valued("key", "value")
        parts.append(sa.select(sa.cast(each.c.key, sa.Integer).label("id"),
                               sa.cast(each.c.value, sa.LargeBinary).label("value")))
    as_maps = (parts[0] if len(parts) == 1 else sa.union_all(*parts)).cte("time_series_as_maps")
    as_maps = as_maps.prefix_with("MATERIALIZED")
    columns = [sa.func.coalesce(as_maps.c.value, original.c.value).label("value") if c.name == "value"
               else sa.case((as_maps.c.id.is_not(None), sa.literal("map")), else_=original.c.type).label("type")
               if c.name == "type" else c for c in original.c]
    return (db_map.query(*columns)
            .outerjoin(as_maps, as_maps.c.id == original.c.id)
            .subquery())


def stored_as_time_series(src, value_id: Any) -> bool:
    """Whether the parameter value *value_id* (an item's ``id``: its database id, or spinedb-api's ``TempId`` of it)
    read through *src* (a mapping, or a ``SpineDBBackend`` / ``StorageViewMapping`` on one) is a Spine time series
    read as a map (:func:`read_time_series_as_maps`)."""
    db = src
    while hasattr(db, "_db"):    # the wrappers keep the mapping they read as ``_db``
        db = db._db
    try:
        return getattr(value_id, "db_id", value_id) in _CONVERTED.get(db, frozenset())
    except TypeError:      # an object that cannot be a weak key: no conversion was installed on it
        return False
