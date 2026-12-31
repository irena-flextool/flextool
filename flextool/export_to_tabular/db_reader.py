"""The contents of a FlexTool Spine DB as the sheet writers take them: :class:`DatabaseContents`, filled from the
input loader."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
from spinedb_api import Array, DateTime, Duration, Map, SpineDBAPIError, from_database

from flextool._errors import FlexToolConfigError
from flextool.input_data import ArrayValue, InputData, MapValue, SourceDetails, StoredValue, UnreadValue, load_input
from flextool.update_flextool.db_handle import chooses_values, url_filters


class UnexportableValueError(ValueError):
    """The database holds a value that the workbook has no place for, or that cannot be read; the message names it."""


@dataclass
class DatabaseContents:
    """All data extracted from a FlexTool Spine DB."""

    entity_classes: list[dict] = field(default_factory=list)
    """Each has 'name', 'dimension_name_list'."""

    entities: dict[str, list[dict]] = field(default_factory=dict)
    """Keyed by entity_class_name -> list of entity dicts ('name', 'entity_byname', 'description')."""

    parameter_definitions: dict[str, list] = field(default_factory=dict)
    """Keyed by entity_class_name -> list of param def dicts."""

    parameter_values: dict[tuple, Any] = field(default_factory=dict)
    """(class_name, entity_byname, param_name, alt_name) -> parsed Python value."""

    alternatives: list[str] = field(default_factory=list)
    """Alternative names."""

    alternative_descriptions: dict[str, str] = field(default_factory=dict)
    """Alternative name -> description (only the alternatives that have one)."""

    scenarios: list[dict] = field(default_factory=list)
    """Each: {'name': str, 'description': str | None, 'alternatives': [(alt_name, rank), ...]}, the ranks from 1 up."""

    entity_alternatives: dict[tuple, bool] = field(default_factory=dict)
    """(class_name, entity_byname, alt_name) -> active (bool)."""

    parameter_groups: dict[str, dict] = field(default_factory=dict)
    """group_name -> {'priority': int, 'color': str}."""

    param_to_group: dict[tuple, str] = field(default_factory=dict)
    """(class_name, param_name) -> group_name."""

    version: int | None = None
    """FlexTool data version (``None`` only for contents not read from a database)."""

    list_values: dict[str, list] = field(default_factory=dict)
    """value_list_name -> [allowed_values]."""

    metadata_rows: list[tuple[str, str]] = field(default_factory=list)
    """Database metadata ``(name, value)`` of the behaviour-change markers
    (``flextool_behaviour_change:<id>``) and the installed extensions
    (``flextool_extension:<name>``); carried through xlsx so an exported and
    re-imported model keeps its behaviour-change notices and its extensions."""

    @cached_property
    def held_types(self) -> dict[tuple[str, str], set[str]]:
        """(class_name, param_name) -> the types of its values, named as in a definition's type list; a null or an
        empty Map or Array has none."""
        held: dict[tuple[str, str], set[str]] = defaultdict(set)
        for (cls, _byname, pname, _alt), value in self.parameter_values.items():
            kind = value_type(value)
            if kind is not None:
                held[(cls, pname)].add(kind)
        return dict(held)

    @cached_property
    def number_like_texts(self) -> set[tuple[str, str]]:
        """The (class_name, param_name) whose maps hold texts that read as a number (a solver option ``10800``, a timeset
        named ``2030``) and no numbers."""
        texts: set[tuple[str, str]] = set()
        numbers: set[tuple[str, str]] = set()
        for (cls, _byname, pname, _alt), value in self.parameter_values.items():
            if isinstance(value, Map):
                for leaf in map_leaves(value):
                    if not isinstance(leaf, str):
                        numbers.add((cls, pname))
                    elif reads_as_number(leaf):
                        texts.add((cls, pname))
        return texts - numbers


def map_leaves(value: Map) -> Iterator[Any]:
    """The leaves of a (nested) Map without its nulls; of a series of numbers the first only."""
    if isinstance(value.values, np.ndarray) and value.values.dtype.kind == "f":
        yield from value.values[:1]
        return
    for leaf in value.values:
        if isinstance(leaf, Map):
            yield from map_leaves(leaf)
        elif leaf is not None:
            yield leaf


def reads_as_number(text: str) -> bool:
    """Whether the import takes the cell *text* for a number in a column that takes texts and numbers."""
    try:
        float(text)
    except ValueError:
        return False
    return True


def map_depth(value: Any) -> int:
    """The number of index levels of a (nested) Map, following its first values: 2 for period → time."""
    depth = 0
    while isinstance(value, Map):
        depth += 1
        value = value.values[0] if len(value.values) else None
    return depth


def value_type(value: Any) -> str | None:
    """The type-list name of a parsed *value* (``float``, ``str``, ``array``, ``2d_map``); None for a null, an empty
    Map or Array, and a value of a type no FlexTool parameter takes."""
    if isinstance(value, Map):
        return f"{map_depth(value)}d_map" if len(value.indexes) else None
    if isinstance(value, Array):
        return "array" if len(value.values) else None
    if isinstance(value, str):
        return "str"
    return "float" if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def read_database(db_url: str) -> DatabaseContents:
    """The contents of a FlexTool Spine DB: one load of every alternative (:func:`flextool.input_data.load_input`).

    Args:
        db_url: SQLAlchemy-style database URL, e.g. ``sqlite:///path/to/db.sqlite``.

    A Spine time series is the time map that FlexTool reads; one that repeats or ignores the year has no sheet form (no
    FlexTool parameter takes it): it is left out, and one warning line names such values.

    Raises ``FlexToolConfigError`` for a database that is not at this FlexTool's data version, for one whose parameter
    defaults were changed, and for an address with a scenario or alternative filter (a workbook holds the whole
    database); :class:`UnexportableValueError` for a value that cannot be read.
    """
    if chooses_values(url_filters(db_url)):
        raise FlexToolConfigError(
            "The address of the database has a scenario or alternative filter, and a workbook holds the whole database. "
            "Export without the filter.")
    data = load_input(db_url, alternatives="all", refuse_changed_defaults=True)
    details = data.whole.details
    classes = [cls for cls in data.classes.values() if cls.installed]
    problems: list[str] = []
    entity_names = {cls.name: details.entity_names.get(cls.name, {}) for cls in classes}
    descriptions = {cls.name: details.entity_descriptions.get(cls.name, {}) for cls in classes}
    dc = DatabaseContents(
        entity_classes=[{"name": cls.name, "dimension_name_list": cls.dimensions} for cls in classes],
        entities={
            cls.name: [
                {"name": entity_names[cls.name].get(byname, byname[0]), "entity_byname": byname,
                 "description": descriptions[cls.name].get(byname)}
                for byname in data.entities(cls.name)
            ]
            for cls in classes if data.entities(cls.name)
        },
        parameter_definitions=_parameter_definitions(data, problems),
        parameter_values=_parameter_values(data, problems),
        alternatives=list(data.alternatives),
        alternative_descriptions=dict(details.alternative_descriptions),
        scenarios=[
            {"name": name, "description": details.scenario_descriptions.get(name),
             "alternatives": [(alternative, rank) for rank, alternative in enumerate(ranked, start=1)]}
            for name, ranked in data.whole.scenarios.items()
        ],
        entity_alternatives={
            (cls, byname, alternative): active
            for cls, of_class in details.activity.items()
            for byname, stated in of_class.items()
            for alternative, active in stated.items()
        },
        parameter_groups={name: group._asdict() for name, group in details.parameter_groups.items()},
        param_to_group=dict(details.group_of),
        version=details.version,
        list_values={
            name: [_spine_value(member, None, problems) for member in members]
            for name, members in data.value_lists.items() if members
        },
        metadata_rows=_metadata_rows(details),
    )
    if problems:
        more = f"\n\nand {len(problems) - _PROBLEMS_SHOWN} more" if len(problems) > _PROBLEMS_SHOWN else ""
        raise UnexportableValueError(
            "The workbook is not written: the database has "
            f"{'a value' if len(problems) == 1 else f'{len(problems)} values'} that FlexTool cannot use.  Correct or "
            "remove what is named here and export again.\n\n" + "\n\n".join(problems[:_PROBLEMS_SHOWN]) + more)
    return dc


#: How many values that cannot be read a message names.
_PROBLEMS_SHOWN = 5


def _parameter_definitions(data: InputData, problems: list[str]) -> dict[str, list[dict]]:
    """The definitions that the database has, by class."""
    details = data.whole.details
    groups: dict[str, list[dict]] = defaultdict(list)
    for key, definition in data.definitions.items():
        if definition.installed:
            groups[definition.entity_class].append(
                {
                    "name": definition.name,
                    "description": definition.description,
                    "parameter_type_list": tuple(details.parameter_types.get(key, ())),
                    "parameter_value_list_name": definition.value_list,
                    "default_value": _spine_value(definition.default, definition.default_type, problems),
                    "default_type": definition.default_type,
                    "parameter_group_name": details.group_of.get(key),
                }
            )
    return dict(groups)


def _parameter_values(data: InputData, problems: list[str]) -> dict[tuple, Any]:
    """The values keyed by (class, entity_byname, param, alt), without the time series that no parameter takes."""
    values: dict[tuple, Any] = {}
    left_out: list[str] = []
    for (cls, name), table in data.tables.items():
        for value in table.stored():
            where = f"{cls} {'/'.join(value.entity)} {name} (alternative {value.alternative!r})"
            if isinstance(value.value, UnreadValue) and value.value.problem is None and _is_series(value):
                left_out.append(where)
                continue
            values[cls, value.entity, name, value.alternative] = _spine_value(value.value, value.type, problems, where)
    if left_out:
        print(f"Warning: {len(left_out)} value(s) stored as a Spine time series that repeats or ignores the year are "
              f"not exported (FlexTool cannot read them): {', '.join(left_out[:5])}"
              f"{' and more' if len(left_out) > 5 else ''}.")
    return values


#: A time series inside a map's database JSON.
_NESTED_SERIES = re.compile(rb'"type"\s*:\s*"time_series"')


def _is_series(value: StoredValue) -> bool:
    """Whether an unread value is a time series, or a map that holds one."""
    return value.type == "time_series" or value.type == "map" and bool(_NESTED_SERIES.search(value.value.stored))


def _metadata_rows(details: SourceDetails) -> list[tuple[str, str]]:
    """The behaviour-change markers and the installed extensions."""
    from flextool.update_flextool.db_migration import BEHAVIOUR_CHANGE_MARKER_PREFIX
    from flextool.update_flextool.extensions import METADATA_PREFIX

    return sorted(
        (str(name), str(value)) for name, value in details.metadata
        if str(name).startswith((BEHAVIOUR_CHANGE_MARKER_PREFIX, METADATA_PREFIX))
    )


# -- the form of the values that the sheet writers take: spinedb-api's ---------------------------------------


def _spine_value(value: Any, type_: str | None, problems: list[str], where: str = "") -> Any:
    """A value of the input as spinedb-api's ``Map`` or ``Array``; a number, a text and ``None`` as they are.  What
    cannot be read is added to the *problems*, *where* it is included."""
    if isinstance(value, MapValue):
        return _spine_map(value)
    if isinstance(value, ArrayValue):
        if value.value_type == "float" and None in value.values:
            problems.append(f"An array of numbers has an entry without a value: {where}")
            return None
        return Array(value.values, float if value.value_type == "float" else str, value.index_name)
    if isinstance(value, UnreadValue):
        try:
            decoded = from_database(value.stored, type_)
        except SpineDBAPIError as exc:
            problems.append(value.problem or f"{exc}: {where}")
            return None
        # A type that no parameter takes: the check of the workbook names it.  A map in which a key stands twice has a
        # row for each, so that the user sees both.
        if value.problem is None or isinstance(decoded, Map):
            return decoded
        problems.append(value.problem)
        return None
    return value


_INDEX_TYPES = {"str": str, "float": float, "date_time": DateTime, "duration": Duration}


def _spine_map(value: MapValue) -> Map:
    index_type = _INDEX_TYPES[value.key_type]
    indexes = value.indexes if value.key_type in ("str", "float") else [index_type(key) for key in value.indexes]
    leaves = [_spine_map(leaf) if isinstance(leaf, MapValue) else leaf for leaf in value.values]
    return Map(indexes, leaves, index_type, value.index_name)
