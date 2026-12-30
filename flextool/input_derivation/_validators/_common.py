"""What the checks share to read values.

Of the run's :class:`~flextool.input_data.InputData`: the values of a parameter under the name the user gave it
(:func:`own_values`), the entities with a value (:func:`with_value`), texts (:func:`texts`), a method or its default
(:func:`with_default`; :func:`chosen` tells which of the two), the numbers of each value (:func:`numbers_of`), its first
bad one (:func:`first_bad`), the numbers of a period map (:func:`keyed_numbers`) and what an entity is linked to, as the
nodes of a unit (:func:`linked`).

Of the Provider: :func:`_process_methods`.  Of a database mapping: :func:`delayed_units`, for the process method.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from flextool.engine.input._storage_view import NODE_PARAMETERS
from flextool.input_data import NUMBER, SharedRows, ValueTable
from flextool.input_derivation._validators._time_facts import rows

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


def linked(data: InputData, cls: str) -> dict[str, list[str]]:
    """``{first name: the second names it is linked to}`` of a class with two dimensions: the nodes of each unit
    (``unit__inputNode``), the nodes of each group (``group__node``)."""
    out: dict[str, list[str]] = {}
    for first, second in data.entities(cls):
        out.setdefault(first, []).append(second)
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


# ---- of a database mapping and of the Provider -------------------------------------------------------------------


def delayed_units(db) -> set[str]:
    """The units with a ``delay``: a value other than the constant 0, which is no delay."""
    return {pv["entity_byname"][0] for pv in db.find_parameter_values(
        entity_class_name="unit", parameter_definition_name="delay") if pv["type"] is not None and pv["parsed_value"] != 0}


def _process_methods(provider) -> dict[str, str]:
    """``{process: method}`` from ``derive_process_method``'s output."""
    if provider is None or not provider.has("input/process_method"):
        return {}
    df = provider.get("input/process_method")
    if df is None or df.height == 0:
        return {}
    return dict(zip(df.get_column("process").to_list(),
                    df.get_column("method").to_list()))


# ---- the messages -------------------------------------------------------------------------------------------------


def value_label(entity_class: str, parameter: str, value: StoredValue) -> str:
    """The value's class, entity, parameter and alternative, as the messages name them."""
    return f"{entity_class} '{', '.join(value.entity)}', parameter '{parameter}' (alternative '{value.alternative}')"


def _where(alt: str, key: str | None) -> str:
    return f"(alternative '{alt}'" + (f", at {key})" if key is not None else ")")
