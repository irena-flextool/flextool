"""The contents of a FlexTool Spine DB as the sheet writers take them: :class:`DatabaseContents`, filled from the
input loader."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from flextool._child_python import quoted_for
from flextool._errors import FlexToolConfigError
from flextool.input_data import ArrayValue, InputData, MapValue, SourceDetails, UnreadValue, load_input
from flextool.sqlite_url import sqlite_file_path, sqlite_url_string
from flextool.update_flextool.db_handle import chooses_values, shown_url, url_filters


class UnexportableValueError(ValueError):
    """The database holds a value that the workbook has no place for, or that cannot be read; the message names it."""


@dataclass(frozen=True)
class OtherValue:
    """A value of a type that no FlexTool parameter takes, such as a date or a map that holds an array: it gets no cell,
    and the check of the workbook names it as *described*."""

    described: str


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
    """(class_name, entity_byname, param_name, alt_name) -> a number, a text, a boolean, ``None``, a ``MapValue``, an
    ``ArrayValue`` (:mod:`flextool.input_data`) or an :class:`OtherValue`.  The maps are read in place: ``indexes`` and
    ``values`` make a list at each use, ``size`` and ``at`` do not."""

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
        empty map or array has none."""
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
            if isinstance(value, MapValue):
                for leaf in map_leaves(value):
                    if not isinstance(leaf, str):
                        numbers.add((cls, pname))
                    elif reads_as_number(leaf):
                        texts.add((cls, pname))
        return texts - numbers


def map_leaves(value: MapValue) -> Iterator[Any]:
    """The leaves of a (nested) map without its nulls; of a series of numbers the first only."""
    leaves = value.values
    if set(map(type, leaves)) == {float}:
        yield leaves[0]
        return
    for leaf in leaves:
        if isinstance(leaf, MapValue):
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
    """The number of index levels of a (nested) map, following its first values: 2 for period → time."""
    depth = 0
    while isinstance(value, MapValue):
        depth += 1
        value = value.at(0) if value.size else None
    return depth


def value_type(value: Any) -> str | None:
    """The type-list name of a *value* (``float``, ``str``, ``array``, ``2d_map``); None for a null, an empty map or
    array, and a value of a type no FlexTool parameter takes."""
    if isinstance(value, MapValue):
        return f"{map_depth(value)}d_map" if value.size else None
    if isinstance(value, ArrayValue):
        return "array" if value.values else None
    if isinstance(value, str):
        return "str"
    return "float" if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _refuse_filters(db_url: str) -> None:
    """Refuse an address with a scenario or alternative filter; the message has the command without it, where no other
    filter of the address (a renamer, say) would be lost."""
    filters = url_filters(db_url)
    if not chooses_values(filters):
        return
    path = sqlite_file_path(db_url)
    whole = "."
    if path is not None and all(chooses_values([one]) for one in filters):
        whole = f":  flextool-export-to-tabular {quoted_for(sqlite_url_string(path.as_posix()))} MODEL.xlsx"
    raise FlexToolConfigError("Its address has a scenario or alternative filter, and a workbook holds the whole database.\n"
                              f"Export it without the filter{whole}")


def read_database(db_url: str) -> DatabaseContents:
    """The contents of a FlexTool Spine DB: one load of every alternative (:func:`flextool.input_data.load_input`).

    Args:
        db_url: SQLAlchemy-style database URL, e.g. ``sqlite:///path/to/db.sqlite``.

    A Spine time series is the time map that FlexTool reads; one that repeats or ignores the year has no sheet form (no
    FlexTool parameter takes it): it is left out, and one warning line names such values.

    Raises ``FlexToolConfigError``, which names the database as *db_url* does, for a database that is not at this
    FlexTool's data version, for one whose parameter defaults were changed, and for an address with a scenario or
    alternative filter (a workbook holds the whole database); :class:`UnexportableValueError` for a value that cannot be read.
    """
    try:
        _refuse_filters(db_url)
        data = load_input(db_url, alternatives="all", purpose="export")
    except FlexToolConfigError as exc:
        name = sqlite_file_path(db_url) or shown_url(db_url).partition("?")[0]
        raise FlexToolConfigError(f"{name} was not exported. {exc}") from exc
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
            name: [_usable(member, problems) for member in members]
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
    from flextool.input_data.spine import as_far_as_read

    details = data.whole.details
    groups: dict[str, list[dict]] = defaultdict(list)
    for key, definition in data.definitions.items():
        if definition.installed:
            where = f"the default of {definition.entity_class} {definition.name}"
            default = _usable(definition.default, problems, definition.default_type, where)
            if isinstance(default, UnreadValue):  # of a parameter of the user's own: the workbook shows it as a text
                default = as_far_as_read(default, definition.default_type)
            groups[definition.entity_class].append(
                {
                    "name": definition.name,
                    "description": definition.description,
                    "parameter_type_list": tuple(details.parameter_types.get(key, ())),
                    "parameter_value_list_name": definition.value_list,
                    "default_value": None if isinstance(default, UnreadValue) else default,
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
        for row, kind in enumerate(table.types):
            entity, alternative = table.entity_names[table.entity[row]], table.alternative_names[table.alternative[row]]
            where = f"{cls} {'/'.join(entity)} {name} (alternative {alternative!r})"
            value = _usable(table.held(row), problems, kind, where)
            if isinstance(value, UnreadValue):
                if _is_series(value, kind):
                    left_out.append(where)
                    continue
                value = OtherValue(_OTHER_TYPES[kind])
            values[cls, entity, name, alternative] = value
    if left_out:
        print(f"Warning: {len(left_out)} value(s) stored as a Spine time series that repeats or ignores the year are "
              f"not exported (FlexTool cannot read them): {', '.join(left_out[:5])}"
              f"{' and more' if len(left_out) > 5 else ''}.")
    return values


#: A time series inside a map's database JSON.
_NESTED_SERIES = re.compile(rb'"type"\s*:\s*"time_series"')


def _is_series(value: UnreadValue, kind: str | None) -> bool:
    """Whether an unread value of the stored type *kind* is a time series, or a map that holds one."""
    return kind == "time_series" or kind == "map" and bool(_NESTED_SERIES.search(value.stored))


#: The :attr:`OtherValue.described` of a value by its stored type.
_OTHER_TYPES = {
    "array": "an array of other values than numbers and texts",
    "map": "a map that holds other values than numbers, texts and maps",
    "date_time": "a DateTime value",
    "duration": "a Duration value",
    "time_pattern": "a TimePattern value",
}


def _usable(value: Any, problems: list[str], kind: str | None = None, where: str = "") -> Any:
    """The *value* of the stored type *kind*; ``None`` for one that cannot be used, which is added to the *problems*,
    *where* it is included.  An ``UnreadValue`` that comes back is of a type that no parameter takes.  A map in which a
    key stands twice has a row for each, so that the user sees both."""
    if isinstance(value, ArrayValue) and value.value_type == "float" and None in value.values:
        problems.append(f"An array of numbers has an entry without a value: {where}")
        return None
    if isinstance(value, UnreadValue) and value.problem is None and kind not in ("time_series", *_OTHER_TYPES):
        problems.append(f"A value does not have the form of its type '{kind}': {where}")
        return None
    if isinstance(value, UnreadValue) and value.problem is not None:
        from flextool.input_data.spine import map_with_repeats

        read = map_with_repeats(value) if kind == "map" else None
        if read is None:
            problems.append(value.problem)
        return read
    return value


def _metadata_rows(details: SourceDetails) -> list[tuple[str, str]]:
    """The behaviour-change markers and the installed extensions."""
    from flextool.update_flextool.db_migration import BEHAVIOUR_CHANGE_MARKER_PREFIX
    from flextool.update_flextool.extensions import METADATA_PREFIX

    return sorted(
        (str(name), str(value)) for name, value in details.metadata
        if str(name).startswith((BEHAVIOUR_CHANGE_MARKER_PREFIX, METADATA_PREFIX))
    )
