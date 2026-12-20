"""The parameters as this FlexTool defines them: the shipped ``schemas/spinedb_schema.json`` (P0-D9).

``describe_parameter``, the units and the notes read the shipped schema, not the user's database, so they describe
the parameters of the installed FlexTool even for a database that is older or newer.  The descriptions are those of a
database with every extension; ``extension`` names the extension a class or parameter belongs to (``None``: core).
"""
from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SchemaParameter:
    entity_class: str
    name: str
    default: object                  # as stored in the schema file (a number, a string or None)
    value_list: str | None
    description: str
    group: str | None
    extension: str | None = None     # the extension it belongs to (``extensions.shipped_tags``), None: core


@dataclass(frozen=True)
class SchemaClass:
    name: str
    dimensions: tuple[str, ...]
    description: str | None
    active_by_default: bool
    extension: str | None = None


@dataclass(frozen=True)
class ShippedSchema:
    classes: dict[str, SchemaClass]
    parameters: dict[tuple[str, str], SchemaParameter]           # (class, parameter)
    value_types: dict[tuple[str, str], tuple[tuple[str, int], ...]]  # (class, parameter) -> ((type, map rank), ...)
    value_lists: dict[str, tuple[str, ...]]

    def class_parameters(self, entity_class: str) -> list[SchemaParameter]:
        return [p for (c, _), p in self.parameters.items() if c == entity_class]


@functools.cache
def shipped_schema() -> ShippedSchema:
    from flextool._resources import package_data_path
    from flextool.update_flextool.extensions import resolve_description, shipped_tags

    with open(package_data_path("schemas/spinedb_schema.json"), encoding="utf-8") as f:
        data = json.load(f)
    tags = shipped_tags()
    classes = {row[0]: SchemaClass(row[0], tuple(row[1] or ()), resolve_description(row[2]), bool(row[4]),
                                   tags.classes.get(row[0]))
               for row in data["entity_classes"]}
    parameters = {(row[0], row[1]): SchemaParameter(row[0], row[1], row[2], row[3],
                                                    resolve_description(row[4]) or "", row[5],
                                                    tags.definitions.get((row[0], row[1])))
                  for row in data["parameter_definitions"]}
    types: dict[tuple[str, str], list[tuple[str, int]]] = {}
    for cls, name, type_name, rank in data["parameter_types"]:
        types.setdefault((cls, name), []).append((type_name, int(rank)))
    lists: dict[str, list[str]] = {}
    for name, value in data["parameter_value_lists"]:
        lists.setdefault(name, []).append(value)
    return ShippedSchema(
        classes=classes,
        parameters=parameters,
        value_types={k: tuple(v) for k, v in types.items()},
        value_lists={k: tuple(v) for k, v in lists.items()},
    )


#: The description's shape sentence: "Constant, period or time." / "Constant or period.".
SHAPE_SENTENCE_RE = re.compile(r"(?<![\w-])(Constant[^.]*\.)")


def shape_sentence(description: str) -> str | None:
    """The shape sentence of a parameter *description* ("Constant, period or time."), ``None`` without one."""
    hit = SHAPE_SENTENCE_RE.search(description)
    return hit.group(1) if hit else None


def shape_tokens(sentence: str) -> list[str]:
    """The shapes a shape sentence lists, lower case: "Constant, period or period+time." → ``["constant",
    "period", "period+time"]`` (a phrase that is not a shape name is a token of its own)."""
    return [t.strip().lower() for t in re.split(r",|\bor\b", sentence.rstrip(".")) if t.strip()]


def ranks_in_words(value_types: tuple[tuple[str, int], ...]) -> str:
    """What the schema's ``parameter_types`` allow, for a user: ``a constant, or a map with 1 or 3 index levels``."""
    parts: list[str] = []
    names = {t for t, _ in value_types}
    if names & {"float", "str", "bool"}:
        parts.append("a constant")
    if "array" in names:
        parts.append("a list of values (array)")
    if "time_series" in names:
        parts.append("a time series")
    map_ranks = sorted({r for t, r in value_types if t == "map"})
    if map_ranks:
        levels = " or ".join(str(r) for r in map_ranks)
        parts.append(f"a map with {levels} index level{'' if map_ranks == [1] else 's'}")
    return ", or ".join(parts) if parts else "any value"
