"""What the checks share to read values.

Of the run's :class:`~flextool.input_data.InputData`: the values of a parameter under the name the user gave it
(:func:`own_values`), the entities with a value (:func:`with_value`), texts (:func:`texts`), a method or its default
(:func:`with_default`; :func:`chosen` tells which of the two), the numbers of each value (:func:`numbers_of`), its first
bad one (:func:`first_bad`), the numbers of a period map (:func:`keyed_numbers`) and the nodes of the units
(:func:`nodes_by_unit`).

Of a database mapping, for the checks that are not moved yet (``_network``): the names that begin with an underscore, and
:func:`delayed_units` for the process method.

:func:`_process_methods` (of the Provider) and the message helpers :func:`_where` and :func:`value_label` serve both.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from flextool.engine.input._db_reader import parameter_definition_default
from flextool.engine.input._storage_view import NODE_PARAMETERS
from flextool.input_data import NUMBER, SharedRows, ValueTable
from flextool.input_derivation._validators._time_facts import rows
from flextool.spinedb_backend._storage_view_mapping import is_projected

if TYPE_CHECKING:
    from flextool.input_data import InputData, StoredValue

    ByName = tuple[str, ...]


# ---- of the input object -----------------------------------------------------------------------------------------

#: ``{node parameter: storage parameter}``: the name that the class ``storage`` has for a parameter of the other classes.
_STORAGE_NAME = {node_name: storage_name for storage_name, node_name in NODE_PARAMETERS.items()}


def own_name(cls: str, parameter: str) -> str:
    """The name of a parameter in its class: ``existing`` of a storage is ``number_of_existing_storages``."""
    return _STORAGE_NAME.get(parameter, parameter) if cls == "storage" else parameter


def own_values(data: InputData, cls: str, parameter: str) -> ValueTable | SharedRows:
    """The values of a parameter, found by its :func:`own_name`."""
    return data.values(cls, own_name(cls, parameter))


def with_value(table: ValueTable | SharedRows) -> set[ByName]:
    """The entities with a value that is no null; an empty map is one."""
    return {table.entity_names[at] for at, kind in zip(table.entity.tolist(), table.types) if kind is not None}


def texts(table: ValueTable | SharedRows) -> dict[ByName, str]:
    """``{entity: value}`` of a parameter whose values are texts."""
    return {entity: str(value) for entity, _, value in rows(table)}


def chosen(data: InputData, cls: str, parameter: str) -> dict[str, tuple[str, bool]]:
    """``{entity: (value, whether it is the default)}`` of a method or switch of a class without dimensions, as the
    engine reads it: the value, else the default of the definition (without one the entity is left out)."""
    out = {entity[0]: (value, False) for entity, value in texts(own_values(data, cls, parameter)).items()}
    default = data.definition(cls, own_name(cls, parameter)).default
    if default is not None:
        for entity in data.entities(cls):
            out.setdefault(entity[0], (str(default), True))
    return out


def with_default(data: InputData, cls: str, parameter: str) -> dict[ByName, str]:
    """``{entity: value}`` of a method or switch: the value of each entity, else the default of the definition (without
    one the entity is left out)."""
    default = data.definition(cls, parameter).default
    return ({} if default is None else dict.fromkeys(data.entities(cls), str(default))) | texts(data.values(cls, parameter))


def nodes_by_unit(data: InputData, cls: str) -> dict[str, list[str]]:
    """``{unit: its nodes}`` of ``unit__inputNode`` or ``unit__outputNode``."""
    out: dict[str, list[str]] = {}
    for unit, node in data.entities(cls):
        out.setdefault(unit, []).append(node)
    return out


def _places(table: ValueTable | SharedRows) -> Iterable[tuple[ValueTable, int]]:
    """The table and the row that hold each value of *table*."""
    return table.places if isinstance(table, SharedRows) else ((table, row) for row in range(table.height))


def numbers_of(table: ValueTable | SharedRows) -> dict[ByName, list[float]]:
    """``{entity: every number of its value}`` (one of a constant, those of all branches of a map).  A value without a
    number is left out."""
    out: dict[ByName, list[float]] = {}
    for entity, (source, at) in zip(table.entity.tolist(), _places(table)):
        keys = source.keys_of(at)
        if keys is None:
            continue
        leaves = slice(int(source.start[at]), int(source.start[at]) + keys.height)
        found = source.numbers[leaves]
        if source.kinds is not None:
            found = found[source.kinds[leaves] == NUMBER]
        if found.size:
            out[table.entity_names[entity]] = found.tolist()
    return out


class BadNumber(NamedTuple):
    """The first bad number of a value.  *key*: the keys that lead to it (``p2020, t01``; the position in an array);
    ``None`` for a constant."""

    entity: ByName
    alternative: str | None
    key: str | None
    number: float


def first_bad(table: ValueTable | SharedRows, bad: Callable[[np.ndarray], np.ndarray]) -> Iterator[BadNumber]:
    """The first number of each value for which *bad* holds, in the order of the values.  *bad* takes an array: it looks at
    the number column of the table once.  A text, a boolean, a null and an empty map are no number."""
    hits: dict[int, tuple[np.ndarray, list[int]]] = {}
    for row, (source, at) in enumerate(_places(table)):
        if id(source) not in hits:
            is_bad = bad(source.numbers)
            if source.kinds is not None:
                is_bad = is_bad & (source.kinds == NUMBER)
            found = np.flatnonzero(is_bad)
            # (of each value, the first bad number at or after its first leaf)
            hits[id(source)] = found, np.searchsorted(found, source.start).tolist()
        found, nexts = hits[id(source)]
        keys = source.keys_of(at)
        if keys is None or nexts[at] == len(found):
            continue
        leaf = int(found[nexts[at]])
        position = leaf - int(source.start[at])
        if position < keys.height:
            alternative = int(table.alternative[row])
            yield BadNumber(
                table.entity_names[table.entity[row]],
                None if alternative < 0 else table.alternative_names[alternative],
                None if keys.form == "scalar" else ", ".join(str(k) for k in keys.keys.row(position) if k is not None),
                float(source.numbers[leaf]))


def keyed_numbers(value: Any) -> dict[str, float] | None:
    """``{key: number}`` of a map with one level (a period map), ``{"": number}`` of a constant; ``None`` for any other
    value."""
    def is_number(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    if is_number(value):
        return {"": float(value)}
    if not hasattr(value, "indexes"):
        return None
    entries = dict(zip(map(str, value.indexes), value.values))
    return {key: float(v) for key, v in entries.items()} if all(map(is_number, entries.values())) else None


# ---- of a database mapping ---------------------------------------------------------------------------------------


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


def delayed_units(db) -> set[str]:
    """The units with a ``delay``: a value other than the constant 0, which is no delay."""
    return {pv["entity_byname"][0] for pv in db.find_parameter_values(
        entity_class_name="unit", parameter_definition_name="delay") if pv["type"] is not None and pv["parsed_value"] != 0}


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


def _has_hit(pv, bad, numbers=_UNREAD) -> bool:
    """Whether ``bad`` holds for an element of ``pv``'s value: the
    numeric screen decides when it can read the value, and the value is parsed only when it cannot."""
    if numbers is _UNREAD:
        numbers = _raw_numbers(pv["value"], pv["type"])
    if numbers is not None:
        return any(arr.size and np.any(bad(arr)) for arr in numbers)
    return _first_bad(_parsed_then_evict(pv), bad) is not None


# ---- the messages -------------------------------------------------------------------------------------------------


def value_label(entity_class: str, parameter: str, value: StoredValue) -> str:
    """The value's class, entity, parameter and alternative, as the messages name them."""
    return f"{entity_class} '{', '.join(value.entity)}', parameter '{parameter}' (alternative '{value.alternative}')"


def _where(alt: str, key: str | None) -> str:
    return f"(alternative '{alt}'" + (f", at {key})" if key is not None else ")")
