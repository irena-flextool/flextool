"""Row access and value readers the validators share: parameter-value rows (:func:`_pv_rows`), explicit
values of a class or an arc, string values, a method's value or default (:func:`_effective_values`), the numeric
screens (:func:`_first_bad`, :func:`_raw_numbers`, :func:`_bad_hit`, :func:`_has_hit`), the message helper
:func:`_where` and the group limits with their switches (:data:`GROUP_LIMITS`).

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Iterable
from typing import NamedTuple

import numpy as np

from flextool.engine.input._db_reader import parameter_definition_default
from flextool.spinedb_backend._storage_view_mapping import is_projected


class GroupLimit(NamedTuple):
    """A limit of a ``group`` that a method or flag switches on."""

    limit: str
    switch: str
    on: str
    #: What the limit does at 0 ("0 ...").
    zero: str
    #: The value that means no limit, as advice ("" where 0 already asks for nothing).
    no_limit: str
    #: Whether a 0 limits anything: a 0 on a group without the switch is then a forgotten switch too.
    zero_acts: bool


_MARGIN_ZERO = "asks for capacity to cover the demand without a margin"
GROUP_LIMITS: tuple[GroupLimit, ...] = (
    GroupLimit("capacity_margin_absolute", "capacity_margin_method", "absolute", _MARGIN_ZERO,
               "-inf sets no requirement", True),
    GroupLimit("capacity_margin_relative", "capacity_margin_method", "relative_of_peak_demand", _MARGIN_ZERO,
               "-inf sets no requirement", True),
    GroupLimit("inertia_limit", "has_inertia", "yes", "sets no requirement", "", False),
    GroupLimit("non_synchronous_limit", "has_non_synchronous", "yes",
               "allows no non-synchronous supply without the penalty", "inf sets no limit", True),
)


class _RowsView:
    """``find_parameter_values`` / ``find_entities`` over :func:`_pv_rows` (a backend's bulk index), for the
    readers that take a backend-like object (``_timeline_rules.time_structure_from_backend``): a
    ``DatabaseMapping.find_parameter_values`` per parameter scans the whole value table each time."""

    def __init__(self, src) -> None:
        self._src = src

    def find_parameter_values(self, *, entity_class_name: str, parameter_definition_name: str) -> list:
        return list(_pv_rows(self._src, entity_class_name, parameter_definition_name))

    def find_entities(self, *, entity_class_name: str) -> list:
        return self._src.find_entities(entity_class_name=entity_class_name)


def _pv_rows(src, entity_class: str, parameter: str) -> Iterable:
    """Parameter-value items of ``(entity_class, parameter)``.  ``src`` is a ``SpineDBBackend`` (its bulk
    ``(class, param)`` index, built once per backend, through ``parameter_value_items``) or a ``DatabaseMapping``."""
    if hasattr(src, "parameter_value_items"):
        return src.parameter_value_items(entity_class, parameter)
    return src.find_parameter_values(entity_class_name=entity_class, parameter_definition_name=parameter)


def _parsed_then_evict(pv):
    """Parse ``pv``'s value and drop spinedb-api's cached parse on the item right away, so a validator never
    keeps every series of a class parsed at once (the backend's own reads never cache a parse, see
    ``spinedb_backend._backend.decode_value``)."""
    value = pv["parsed_value"]
    item = getattr(pv, "mapped_item", None)
    if item is not None:
        item._parsed_value = None
    return value


def _explicit_values(db, entity_class: str, parameter: str) -> dict[str, list[float]]:
    """``{entity: [numeric elements]}`` of the scenario's explicit values of a one-dimensional class's
    ``parameter`` (scalars and every value of a period / time / stochastic-time map)."""
    out: dict[str, list[float]] = {}
    for pv in db.find_parameter_values(entity_class_name=entity_class, parameter_definition_name=parameter):
        if pv["type"] is None:
            continue
        out[pv["entity_byname"][0]] = _numeric_values(pv["parsed_value"])
    return out


def _entities_with_value(db, entity_class: str, parameter: str, value: str) -> set[str]:
    """Entities of ``entity_class`` whose explicit ``parameter`` value is ``value``."""
    return {pv["entity_byname"][0]
            for pv in db.find_parameter_values(entity_class_name=entity_class, parameter_definition_name=parameter)
            if pv["type"] is not None and pv["parsed_value"] == value}


def _numeric_values(parsed) -> list[float]:
    """Every numeric element of a parsed parameter value (a float, or the
    values of a Map / TimeSeries / array).  Non-numeric values give []."""
    if parsed is None or isinstance(parsed, (str, bool)):
        return []
    if isinstance(parsed, (int, float)):
        return [float(parsed)]
    values = getattr(parsed, "values", None)
    if values is None:
        return []
    out: list[float] = []
    for v in values:
        out.extend(_numeric_values(v))
    return out


def _arc_values(db, entity_class: str, parameter: str
                ) -> dict[tuple[str, str], list[float]]:
    """``{(unit, node): [numeric elements]}`` of the scenario's explicit
    values of ``entity_class.parameter``."""
    out: dict[tuple[str, str], list[float]] = {}
    for pv in db.find_parameter_values(entity_class_name=entity_class,
                                       parameter_definition_name=parameter):
        if pv["type"] is None:
            continue
        vals = _numeric_values(pv["parsed_value"])
        if vals:
            out[(pv["entity_byname"][0], pv["entity_byname"][1])] = vals
    return out


def _arcs(db, entity_class: str) -> dict[str, list[str]]:
    """``{unit: [nodes]}`` of the scenario's ``entity_class`` entities."""
    out: dict[str, list[str]] = {}
    for ent in db.find_entities(entity_class_name=entity_class):
        unit, node = ent["entity_byname"][0], ent["entity_byname"][1]
        out.setdefault(unit, []).append(node)
    return out


def _process_methods(provider) -> dict[str, str]:
    """``{process: method}`` from ``derive_process_method``'s output."""
    if provider is None or not provider.has("input/process_method"):
        return {}
    df = provider.get("input/process_method")
    if df is None or df.height == 0:
        return {}
    return dict(zip(df.get_column("process").to_list(),
                    df.get_column("method").to_list()))


def _entity_names(db, entity_class: str) -> set[str]:
    return {ent["entity_byname"][0] for ent in db.find_entities(entity_class_name=entity_class)}


def _str_values(src, entity_class: str, parameter: str) -> dict[tuple[str, ...], str]:
    """``{entity_byname: value}`` of the scenario's explicit string (list) values of ``entity_class.parameter``
    (``src``: a ``SpineDBBackend`` or a DatabaseMapping, :func:`_pv_rows`)."""
    return {tuple(pv["entity_byname"]): str(pv["parsed_value"])
            for pv in _pv_rows(src, entity_class, parameter) if pv["type"] is not None}


def _effective_values(src, entity_class: str, parameter: str) -> dict[str, tuple[str, bool]]:
    """``{entity: (value, whether it is the default)}`` of a method or switch of a one-dimensional class, as the
    engine reads it: the scenario's explicit value, else the default of the parameter's definition (an entity is left
    out when there is neither).  The entities the storage view makes of a storage are not the user's: left out."""
    out = {names[0]: (value, False) for names, value in _str_values(src, entity_class, parameter).items()}
    db = getattr(src, "_db", src)
    default = parameter_definition_default(db, entity_class, parameter)
    if default is not None:
        for ent in db.find_entities(entity_class_name=entity_class):
            if not is_projected(ent):
                out.setdefault(ent["entity_byname"][0], (str(default), True))
    return out


def _first_bad(parsed, bad) -> tuple[str | None, float] | None:
    """``(key, value)`` of the first element of a constant / map / series for which ``bad(value)`` holds (key None
    for a constant), else None."""
    if isinstance(parsed, bool) or parsed is None or isinstance(parsed, str):
        return None
    if isinstance(parsed, (int, float)):
        return (None, float(parsed)) if bad(float(parsed)) else None
    indexes = getattr(parsed, "indexes", None)
    values = getattr(parsed, "values", None)
    if values is None:
        return None
    for i, v in enumerate(values):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if bad(float(v)):
                return (str(indexes[i]) if indexes is not None else str(i), float(v))
        elif hasattr(v, "values"):
            hit = _first_bad(v, bad)
            if hit is not None:
                key = str(indexes[i]) if indexes is not None else str(i)
                return (f"{key}, {hit[0]}" if hit[0] is not None else key, hit[1])
    return None


_RAW_PUNCT = bytes.maketrans(b"{}[],:", b"      ")
_RAW_RANK = re.compile(rb'"rank"\s*:\s*\d+')


def _raw_numbers(raw, kind: str):
    """The numeric elements of a ``float`` / ``map`` value read from its database JSON (one
    ``json.loads``, the values as numpy arrays; no spinedb-api parse), or None when the fast read cannot tell
    (another type, booleans or strings among the values, an unknown nested value): the caller then parses."""
    if isinstance(raw, str):
        raw = raw.encode()
    if kind == "float":
        try:
            return [np.array([float(raw)])]
        except ValueError:
            return None
    if kind != "map":
        return None
    if b"\\" not in raw and b'"float"' not in raw:
        # Byte-level read (no JSON parse): outside the quoted strings (the keys, labels and stamps; no escape, so
        # the quotes pair) and the ``"rank": n`` fields, a value's JSON holds only punctuation, the numbers and
        # true / false / null (booleans and nulls are not numbers, as in :func:`_first_bad`).  A float index (unquoted keys) takes the JSON read.
        bare = (b" ".join(_RAW_RANK.sub(b"", raw).split(b'"')[0::2]).translate(_RAW_PUNCT)
                .replace(b"true", b" ").replace(b"false", b" ").replace(b"null", b" "))
        if not bare.strip():
            return []
        with warnings.catch_warnings():
            # A token that is not a number ends the C parse with a warning (a ValueError in later numpy).
            warnings.simplefilter("error")
            try:
                return [np.fromstring(bare, sep=" ")]
            except (ValueError, DeprecationWarning):
                pass
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    out: list = []
    stack = [value]
    while stack:
        node = stack.pop()
        data = node.get("data") if isinstance(node, dict) else None
        if isinstance(data, dict):
            elements = list(data.values())
        elif isinstance(data, list):
            elements = [e[1] for e in data] if data and isinstance(data[0], list) else data
        else:
            return None
        try:
            arr = np.array(elements)
        except ValueError:  # ragged
            arr = None
        if arr is not None and arr.dtype.kind in "fiu":
            out.append(arr.astype(float, copy=False))
            continue
        for e in elements:
            if isinstance(e, dict) and e.get("type") == "map":
                stack.append(e)
            elif isinstance(e, (int, float)) and not isinstance(e, bool):
                out.append(np.array([float(e)]))
            elif e is not None and not isinstance(e, str):
                return None
    return out


_UNREAD = object()


def _bad_hit(pv, bad, numbers=_UNREAD) -> tuple[str | None, float] | None:
    """:func:`_first_bad` of ``pv``'s value: the numeric screen (``numbers``, :func:`_raw_numbers` of the value
    unless given; ``bad`` on arrays) first; the value is parsed only to name the key of a hit (or when the screen
    cannot read it)."""
    if numbers is _UNREAD:
        numbers = _raw_numbers(pv["value"], pv["type"])
    if numbers is not None and not any(arr.size and np.any(bad(arr)) for arr in numbers):
        return None
    return _first_bad(_parsed_then_evict(pv), bad)


def _has_hit(pv, bad, numbers=_UNREAD) -> bool:
    """Whether ``bad`` holds for an element of ``pv``'s value (:func:`_bad_hit` without naming the key): the
    numeric screen decides when it can read the value, and the value is parsed only when it cannot."""
    if numbers is _UNREAD:
        numbers = _raw_numbers(pv["value"], pv["type"])
    if numbers is not None:
        return any(arr.size and np.any(bad(arr)) for arr in numbers)
    return _first_bad(_parsed_then_evict(pv), bad) is not None


def _where(alt: str, key: str | None) -> str:
    return f"(alternative '{alt}'" + (f", at {key})" if key is not None else ")")
