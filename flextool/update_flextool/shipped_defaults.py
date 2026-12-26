"""The parameter defaults of a database compared with FlexTool's shipped ones (``schemas/spinedb_schema.json``).

:func:`default_differences` is the one comparison, over an open ``DatabaseMapping``: one read of all parameter
definitions, then memory only (never a query per parameter: Spine databases are slow when asked one by one).

Two defaults are the same when their :func:`normal_default` is: numbers as floats (``1`` is ``1.0``); SQL ``NULL`` and
JSON ``null`` are both "no default"; a list default by its member's text (the text stored in place of the member's
reference, ``list_default_repair``, reads as no default, as the engine reads it); a boolean is not a yes / no text;
anything else (map, array, duration) by its type and content.  Left out: ``model.version`` (the data version) and a
definition that only one side has (an extension that is not installed, a parameter of the user's own).
"""
from __future__ import annotations

import functools
import json
from typing import Any, NamedTuple

from flextool.update_flextool.extensions import shipped_definition_default, shipped_definitions
from flextool.update_flextool.shipped_schema import shipped_schema

#: The data version is stored in this definition's default.
VERSION_DEFINITION = ("model", "version")


class DefaultDifference(NamedTuple):
    """A definition whose default is not FlexTool's (``None``: no default)."""

    entity_class: str
    parameter: str
    value: Any
    shipped: Any


def normal_default(parsed: Any, value: bytes | None = None, type_: str | None = None) -> tuple:
    """The comparable form of a default: *parsed* as spinedb_api gives it; *value* and *type_*, its stored form, are
    read only for a value that is no scalar."""
    if parsed is None:
        return ("none",)
    if isinstance(parsed, bool):
        return ("bool", parsed)
    if isinstance(parsed, (int, float)):
        number = float(parsed)
        return ("number", number if number == number else "nan")
    if isinstance(parsed, str):
        return ("text", parsed)
    return ("other", type_, json.dumps(json.loads(value), sort_keys=True) if value is not None else repr(parsed))


@functools.cache
def _shipped() -> dict[tuple[str, str], tuple[Any, tuple]]:
    out = {}
    for key in shipped_definitions():
        default = shipped_definition_default(*key)
        out[key] = (default, normal_default(default))
    return out


@functools.cache
def shipped_method_defaults() -> dict[tuple[str, str], str]:
    """``{(class, parameter): member}``: FlexTool's default of each method parameter (a definition with a value list)
    that has one."""
    schema = shipped_schema()
    return {key: p.default for key, p in schema.parameters.items()
            if p.value_list and isinstance(p.default, str) and p.default in schema.value_lists.get(p.value_list, ())}


def default_differences(db) -> list[DefaultDifference]:
    """The definitions of the open *db* whose default is not FlexTool's, sorted by class and parameter."""
    shipped = _shipped()
    out = []
    for pdef in db.find_parameter_definitions():
        key = (pdef["entity_class_name"], pdef["name"])
        if key == VERSION_DEFINITION or key not in shipped:
            continue
        parsed = pdef["parsed_value"] if pdef["default_value"] is not None else None
        default, normal = shipped[key]
        if normal_default(parsed, pdef["default_value"], pdef["default_type"]) != normal:
            out.append(DefaultDifference(*key, parsed, default))
    return sorted(out, key=lambda d: d[:2])
