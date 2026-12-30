"""Read entities and parameter values from an open database mapping, for the tools that open a database themselves (the
representative-period tools, the solve list of the FlexTool window).  A run reads its input through
:mod:`flextool.input_data`.
"""
from __future__ import annotations

from collections import defaultdict
from enum import Enum

import spinedb_api as api


class DictMode(Enum):
    """Output container shape for :func:`params_to_dict`."""

    DICT = "dict"
    DEFAULTDICT = "defaultdict"


def without_nulls(value):
    """A parsed parameter value without its null entries, ``None`` when nothing is left of it.

    A null and an empty map or array are no value: a higher alternative of the scenario clears a lower one's value
    with them (``docs/excel_interface.md``, *(null)* and *(empty)*).  A null entry of a map, and an empty map inside
    a map, are no entry.  (Spine reads a null entry of an array as a text: ``validate_value_types`` refuses it.)"""
    if isinstance(value, api.Array):
        return value if len(value.values) else None
    if not isinstance(value, api.Map):
        return value
    items = [without_nulls(item) for item in value.values]
    kept = [i for i, item in enumerate(items) if item is not None]
    if not kept:
        return None
    if len(kept) == len(items) and not any(isinstance(item, api.Map) for item in items):
        return value
    return api.Map([value.indexes[i] for i in kept], [items[i] for i in kept], index_name=value.index_name)


def get_single_entities(db: api.DatabaseMapping, entity_class_name: str) -> list[str]:
    """Return a list of entity names for a single-dimension entity class."""
    return [entity["entity_byname"][0] for entity in db.find_entities(entity_class_name=entity_class_name)]


def params_to_dict(
    db: api.DatabaseMapping,
    cl: str,
    par: str,
    mode: DictMode,
) -> dict | defaultdict:
    """
    Read parameter values of *par* on entity class *cl* and return as a
    dict or defaultdict depending on *mode*.

    mode="defaultdict" → defaultdict(list)
    mode="dict"        → plain dict

    Value-type dispatch: Map of float / str → list of (index, value) tuples; Map of Map →
    :func:`spinedb_api.convert_map_to_table`; Array → ``values``; float scalar → its ``str``; str scalar → the
    string.  An entity whose value is null or empty is left out, and so is a null entry of a map
    (:func:`without_nulls`).
    """
    all_params = db.find_parameter_values(
        entity_class_name=cl, parameter_definition_name=par
    )
    result: dict | defaultdict = defaultdict(list) if mode == DictMode.DEFAULTDICT else {}
    for param in all_params:
        param_value = without_nulls(api.from_database(param["value"], param["type"]))
        if isinstance(param_value, api.Map):
            if isinstance(param_value.values[0], float):
                result[param["entity_name"]] = list(
                    zip(list(param_value.indexes), list(map(float, param_value.values)))
                )
            elif isinstance(param_value.values[0], str):
                result[param["entity_name"]] = list(
                    zip(list(param_value.indexes), param_value.values)
                )
            elif isinstance(param_value.values[0], api.Map):
                result[param["entity_name"]] = api.convert_map_to_table(param_value)
            else:
                raise TypeError(
                    "params_to_dict function does not handle other values than floats and strings"
                )
        elif isinstance(param_value, api.Array):
            result[param["entity_name"]] = param_value.values
        elif isinstance(param_value, float):
            result[param["entity_name"]] = str(param_value)
        elif isinstance(param_value, str):
            result[param["entity_name"]] = param_value
    return result
