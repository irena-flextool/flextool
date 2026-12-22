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


def time_series_as_map(value: Any) -> Any:
    """*value* with every Spine time series in it (or *value* itself) replaced by the equal 1-D map keyed by its
    time stamps as text (seconds included) and named ``time``; ``None`` when a time series in it repeats or ignores
    the year (it has no single stamp per value).  A value without a time series is returned as it is."""
    from spinedb_api import Map, TimeSeries

    if isinstance(value, TimeSeries):
        if value.repeat or value.ignore_year:
            return None
        stamps = value.indexes.astype("datetime64[s]")
        return Map([str(stamp) for stamp in stamps], [float(v) for v in value.values], index_type=str,
                   index_name=TIME_INDEX_NAME)
    if isinstance(value, Map):
        values = []
        changed = False
        for element in value.values:
            converted = time_series_as_map(element)
            if converted is None:
                return None
            changed = changed or converted is not element
            values.append(converted)
        if not changed:
            return value
        return Map(list(value.indexes), values, index_type=value.index_type, index_name=value.index_name)
    return value


def read_time_series_as_maps(db) -> None:
    """Make the open mapping *db* read every Spine time series as a time map (:func:`time_series_as_map`).

    Call it right after the mapping is opened, before anything is read from it (a scenario filter can come before
    or after it).  The values to convert are found with one query (``type`` is ``time_series``, or a map whose
    stored JSON holds one) and converted once; a database without any costs only that query.  Applying it twice is
    a no-op."""
    import sqlalchemy as sa
    from spinedb_api import from_database, to_database

    if db in _CONVERTED:
        return
    with db:   # (a mapping not yet entered gets its session for the setup only)
        sq = db.parameter_value_sq
        rows = db.query(sq.c.id, sq.c.type, sq.c.value).filter(
            (sq.c.type == "time_series")
            | ((sq.c.type == "map") & (sa.func.instr(sq.c.value, sa.literal(b'"time_series"')) > 0))
        ).all()
        converted: dict[str, str] = {}
        for row in rows:
            value = from_database(row.value, row.type)
            as_map = time_series_as_map(value)
            if as_map is None or as_map is value:
                continue    # repeats / ignores the year: the value-type check refuses it; or text that reads so
            converted[str(row.id)] = to_database(as_map)[0].decode("utf-8")
        _CONVERTED[db] = frozenset(int(i) for i in converted)
        if converted:
            db.override_parameter_value_sq_maker(partial(_converting_sq, original=sq, converted=converted))


def _converting_sq(db_map, *, original, converted: dict[str, str]):
    """The ``parameter_value`` subquery of *db_map*: *original*'s rows, those whose id is in *converted* with its
    database JSON text and the type ``map``.  The texts come from one bound JSON object ``{id: text}`` (and the ids
    from one bound text), so the statement has the same few parameters whatever the number of converted values."""
    import sqlalchemy as sa

    ids = "," + ",".join(converted) + ","
    id_text = sa.cast(original.c.id, sa.String)
    is_converted = sa.func.instr(sa.literal(ids), "," + id_text + ",") > 0
    new_value = sa.case(
        (is_converted, sa.cast(sa.func.json_extract(sa.literal(json.dumps(converted)), '$."' + id_text + '"'),
                               sa.LargeBinary)),
        else_=original.c.value)
    new_type = sa.case((is_converted, sa.literal("map")), else_=original.c.type)
    columns = [new_value.label("value") if c.name == "value" else new_type.label("type") if c.name == "type"
               else c for c in original.c]
    return db_map.query(*columns).subquery()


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
