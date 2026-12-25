"""Read all data from a FlexTool Spine DB SQLite database into a DatabaseContents dataclass."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
from spinedb_api import Array, DatabaseMapping, Map, from_database

from flextool.update_flextool.data_version import db_data_version
from flextool.update_flextool.db_handle import database_mapping
from flextool.spinedb_backend._time_series_maps import read_time_series_as_maps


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
    """Each: {'name': str, 'description': str | None, 'alternatives': [(alt_name, rank), ...]}."""

    entity_alternatives: dict[tuple, bool] = field(default_factory=dict)
    """(class_name, entity_byname, alt_name) -> active (bool)."""

    parameter_groups: dict[str, dict] = field(default_factory=dict)
    """group_name -> {'priority': int, 'color': str}."""

    param_to_group: dict[tuple, str] = field(default_factory=dict)
    """(class_name, param_name) -> group_name."""

    version: int | None = None
    """FlexTool data version (:func:`~flextool.update_flextool.data_version.db_data_version`; ``None`` only for
    contents not read from a database)."""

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


def _convert_numpy(value: Any) -> Any:
    """Convert numpy scalar types to native Python types for openpyxl compatibility."""
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def read_database(db_url: str) -> DatabaseContents:
    """Read a FlexTool Spine DB and return all contents as a DatabaseContents dataclass.

    Args:
        db_url: SQLAlchemy-style database URL, e.g. ``sqlite:///path/to/db.sqlite``.

    Returns:
        A fully populated :class:`DatabaseContents` instance.

    Raises :class:`~flextool.update_flextool.data_version.DataVersionError` for a database without a readable
    FlexTool data version: a workbook needs one to be read back.
    """
    dc = DatabaseContents()
    db = database_mapping(db_url, create=False)
    try:
        read_time_series_as_maps(db)   # a Spine time series is written as the time map FlexTool reads
        db.fetch_all()
        _read_entity_classes(db, dc)
        _read_entities(db, dc)
        _read_parameter_definitions(db, dc)
        _read_parameter_values(db, dc)
        _read_alternatives(db, dc)
        _read_scenarios(db, dc)
        _read_entity_alternatives(db, dc)
        _read_parameter_groups(db, dc)
        _read_param_to_group(dc)
        dc.version = db_data_version(db, db_url)
        _read_list_values(db, dc)
        _read_metadata_rows(db, dc)
    finally:
        db.close()
    return dc


def _read_entity_classes(db: DatabaseMapping, dc: DatabaseContents) -> None:
    """Read entity classes: name and dimension_name_list."""
    for item in db.get_entity_class_items():
        dc.entity_classes.append(
            {
                "name": item["name"],
                "dimension_name_list": item["dimension_name_list"],
            }
        )


def _read_entities(db: DatabaseMapping, dc: DatabaseContents) -> None:
    """Read entities grouped by entity_class_name."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in db.get_entity_items():
        entity_byname = item["entity_byname"]  # always a tuple
        groups[item["entity_class_name"]].append(
            {
                "name": item["name"],
                "entity_byname": entity_byname,
                "description": item["description"] or None,
            }
        )
    dc.entities = dict(groups)


def _read_parameter_definitions(db: DatabaseMapping, dc: DatabaseContents) -> None:
    """Read parameter definitions grouped by entity_class_name."""
    groups: dict[str, list] = defaultdict(list)
    for item in db.get_parameter_definition_items():
        ext = item.extended()
        default_value = None
        if item["default_value"] is not None:
            default_value = from_database(item["default_value"], item["default_type"])
            default_value = _convert_numpy(default_value)
        groups[ext["entity_class_name"]].append(
            {
                "name": item["name"],
                "description": item["description"],
                "parameter_type_list": ext.get("parameter_type_list"),
                "parameter_value_list_name": ext.get("parameter_value_list_name"),
                "default_value": default_value,
                "default_type": item["default_type"],
                "parameter_group_name": ext.get("parameter_group_name"),
            }
        )
    dc.parameter_definitions = dict(groups)


#: A time series inside a map's database JSON.
_NESTED_SERIES = re.compile(rb'"type"\s*:\s*"time_series"')


def _read_parameter_values(db: DatabaseMapping, dc: DatabaseContents) -> None:
    """Read parameter values keyed by (class, entity_byname, param, alt).  A time series left as one (it repeats or
    ignores the year: no FlexTool parameter takes it, :mod:`flextool.spinedb_backend._time_series_maps`) has no sheet
    form: it is left out, and one warning line names such values."""
    left_out: list[str] = []
    for pv in db.get_parameter_value_items():
        if pv["type"] == "time_series" or pv["type"] == "map" and _NESTED_SERIES.search(pv["value"]):
            left_out.append(f"{pv['entity_class_name']} {'/'.join(pv['entity_byname'])} {pv['parameter_name']} "
                            f"(alternative {pv['alternative_name']!r})")
            continue
        value = from_database(pv["value"], pv["type"])
        value = _convert_numpy(value)
        key = (
            pv["entity_class_name"],
            pv["entity_byname"],
            pv["parameter_name"],
            pv["alternative_name"],
        )
        dc.parameter_values[key] = value
    if left_out:
        print(f"Warning: {len(left_out)} value(s) stored as a Spine time series that repeats or ignores the year are "
              f"not exported (FlexTool cannot read them): {', '.join(left_out[:5])}"
              f"{' and more' if len(left_out) > 5 else ''}.")


def _read_alternatives(db: DatabaseMapping, dc: DatabaseContents) -> None:
    """Read alternative names and descriptions."""
    items = db.get_alternative_items()
    dc.alternatives = [item["name"] for item in items]
    dc.alternative_descriptions = {item["name"]: item["description"] for item in items if item["description"]}


def _read_scenarios(db: DatabaseMapping, dc: DatabaseContents) -> None:
    """Read scenarios with their ranked alternatives."""
    scenario_alts: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for sa in db.get_scenario_alternative_items():
        scenario_alts[sa["scenario_name"]].append(
            (sa["alternative_name"], sa["rank"])
        )

    for sc in db.get_scenario_items():
        name = sc["name"]
        alts = sorted(scenario_alts.get(name, []), key=lambda x: x[1])
        dc.scenarios.append({"name": name, "description": sc["description"] or None, "alternatives": alts})


def _read_entity_alternatives(db: DatabaseMapping, dc: DatabaseContents) -> None:
    """Read entity alternatives: (class, entity_byname, alt) -> active."""
    for ea in db.get_entity_alternative_items():
        key = (
            ea["entity_class_name"],
            ea["entity_byname"],
            ea["alternative_name"],
        )
        dc.entity_alternatives[key] = bool(ea["active"])


def _read_parameter_groups(db: DatabaseMapping, dc: DatabaseContents) -> None:
    """Read parameter groups: group_name -> {priority, color}."""
    for pg in db.get_parameter_group_items():
        d = pg._asdict()
        dc.parameter_groups[d["name"]] = {
            "priority": d.get("priority"),
            "color": d.get("color"),
        }


def _read_param_to_group(dc: DatabaseContents) -> None:
    """Build param_to_group from parameter definitions that have parameter_group_name."""
    for class_name, pdefs in dc.parameter_definitions.items():
        for pdef in pdefs:
            group_name = pdef.get("parameter_group_name")
            if group_name:
                dc.param_to_group[(class_name, pdef["name"])] = group_name


def _read_metadata_rows(db: DatabaseMapping, dc: DatabaseContents) -> None:
    """Read the behaviour-change markers and the installed extensions from the database metadata."""
    from flextool.update_flextool.db_migration import BEHAVIOUR_CHANGE_MARKER_PREFIX
    from flextool.update_flextool.extensions import METADATA_PREFIX

    dc.metadata_rows = sorted(
        (str(md["name"]), str(md["value"])) for md in db.get_items("metadata")
        if str(md["name"]).startswith((BEHAVIOUR_CHANGE_MARKER_PREFIX, METADATA_PREFIX))
    )


def _read_list_values(db: DatabaseMapping, dc: DatabaseContents) -> None:
    """Read parameter value list contents: list_name -> [values]."""
    groups: dict[str, list] = defaultdict(list)
    for lv in db.get_list_value_items():
        val = from_database(lv["value"], lv["type"])
        val = _convert_numpy(val)
        groups[lv["parameter_value_list_name"]].append(val)
    dc.list_values = dict(groups)
