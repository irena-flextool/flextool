"""Data version 90: the definitions of an upgraded database get the value types, the parameter group and the limit
descriptions of a new one.

That a database upgraded from the oldest template has the whole shipped schema is
``test_migrate_from_oldest_template.py::test_the_oldest_template_ends_with_the_shipped_schema``.  Here: what the step
leaves alone.  The database is the shipped schema with these definitions as an upgraded database had them, or as a
user changed them:

* ``reserve_duration`` without a type list                      → float
* ``node.penalty_up`` float and 1d_map                          → and 2d_map, 3d_map
* ``group.co2_price`` float, 1d_map and the user's 4d_map       → and 2d_map; 4d_map stays
* ``group.new_stepduration`` in ``solve_advanced``, ``timeset.timeset_weights`` in no group → ``timeline``
* ``group.include_stochastics`` in the user's choice ``output`` → stays
* ``unit.availability`` deleted by the user                     → stays away
* a period map of ``penalty_up``                                → the same value
* ``group.inertia_limit`` and ``solve.rolling_duration`` with the text of FlexTool 4.8.1 → the shipped text
* ``unit.cumulative_max_capacity`` with a text of the user's     → stays
* ``price_method`` *price_ladder_cumulative* in some alternative of ``coal``, whose ladder has tiers, and of ``gas``,
  whose ladder is an empty map; ``oil`` has a ladder but its ``price_method`` is not set → the marker names coal
"""
from __future__ import annotations

import json
import shutil

import pytest
from spinedb_api import Map, to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration.common import BEHAVIOUR_CHANGE_MARKER_PREFIX
from flextool.update_flextool.db_migration.v90 import V90_LADDER_MARKER, V90_TEXTS, _migrate_v90_schema_batch

from tests.update_flextool._rerun import diff, snapshot

_RESERVE = "reserve__upDown__group"
_VALUE = Map(["p1"], [5.0], index_name="period")
_OLD_TEXTS = (("group", "inertia_limit"), ("solve", "rolling_duration"))


@pytest.fixture()
def path(schema_db_url, tmp_path):
    path = tmp_path / "db.sqlite"
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), path)
    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        def update(cls: str, name: str, **fields) -> None:
            db.update_parameter_definition(
                id=db.get_item("parameter_definition", entity_class_name=cls, name=name)["id"], **fields)

        update(_RESERVE, "reserve_duration", parameter_type_list=())
        update("node", "penalty_up", parameter_type_list=("float", "1d_map"))
        update("group", "co2_price", parameter_type_list=("float", "1d_map", "4d_map"))
        update("group", "co2_max_cumulative", parameter_type_list=("float",))
        update("group", "new_stepduration", parameter_group_name="solve_advanced")
        update("timeset", "timeset_weights", parameter_group_name=None)
        update("group", "include_stochastics", parameter_group_name="output")
        for cls, name in _OLD_TEXTS:
            update(cls, name, description=V90_TEXTS[(cls, name)][0])
        update("unit", "cumulative_max_capacity", description="[MW] The user's own text.")
        db.remove_parameter_definition(
            id=db.get_item("parameter_definition", entity_class_name="unit", name="availability")["id"])
        db.add_entity(entity_class_name="node", name="n")
        raw, kind = to_database(_VALUE)
        db.add_parameter_value(entity_class_name="node", entity_byname=("n",), parameter_definition_name="penalty_up",
                               alternative_name="base", value=raw, type=kind)
        db.add_alternative(name="ladder")
        for commodity in ("coal", "gas", "oil"):
            db.add_entity(entity_class_name="commodity", name=commodity)
        tiers = Map(["1"], [Map(["price", "quantity"], [10.0, 5.0])], index_name="tier")
        method = "price_ladder_cumulative"
        for commodity, name, value in (("coal", "price_method", method), ("coal", method, tiers),
                                       ("gas", "price_method", method), ("gas", method, Map([], [], index_type=str)),
                                       ("oil", method, tiers)):
            raw, kind = to_database(value)
            db.add_parameter_value(entity_class_name="commodity", entity_byname=(commodity,), type=kind, value=raw,
                                   parameter_definition_name=name, alternative_name="ladder")
        db.commit_session("an upgraded database")
    return path


def _step(path) -> dict:
    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        _migrate_v90_schema_batch(db)
    return snapshot(path)


def test_types_and_groups_of_the_shipped_schema(path) -> None:
    before, after = snapshot(path), _step(path)
    types = {key: set(row[0]) for key, row in after["definitions"].items()}
    groups = {key: row[4] for key, row in after["definitions"].items()}
    assert types[(_RESERVE, "reserve_duration")] == {"float"}
    assert types[("node", "penalty_up")] == {"float", "1d_map", "2d_map", "3d_map"}
    assert types[("group", "co2_price")] == {"float", "1d_map", "2d_map", "4d_map"}
    assert types[("group", "co2_max_cumulative")] == {"float", "1d_map"}
    assert groups[("group", "new_stepduration")] == groups[("timeset", "timeset_weights")] == "timeline"
    assert groups[("group", "include_stochastics")] == "output"
    assert {(part, key) for part, key, _old, _new in diff(before, after) if part != "metadata"} == {
        ("definitions", key) for key in ((_RESERVE, "reserve_duration"), ("node", "penalty_up"), ("group", "co2_price"),
                                         ("group", "co2_max_cumulative"),
                                         ("group", "new_stepduration"), ("timeset", "timeset_weights"), *_OLD_TEXTS)}


def test_the_marker_names_the_commodities_on_a_cumulative_ladder(path) -> None:
    _step(path)
    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        markers = {md["name"]: md["value"] for md in db.get_items("metadata")}
    assert json.loads(markers[BEHAVIOUR_CHANGE_MARKER_PREFIX + V90_LADDER_MARKER]) == {
        "since": 90, "commodities": ["coal"]}


def test_a_second_run_changes_nothing(path) -> None:
    first = _step(path)
    assert diff(first, _step(path)) == []


def test_the_texts_are_those_of_the_shipped_schema(path, schema_db_url) -> None:
    def texts(url: str) -> dict:
        with open_database_mapping(url) as db:
            return {(d["entity_class_name"], d["name"]): d["description"] for d in db.find_parameter_definitions()}

    _step(path)
    after, shipped = texts(f"sqlite:///{path.as_posix()}"), texts(schema_db_url)
    assert {key: shipped[key] for key in V90_TEXTS} == {key: new for key, (_old, new) in V90_TEXTS.items()}
    assert {key for key in V90_TEXTS if after[key] != shipped[key]} == {("unit", "cumulative_max_capacity")}
    assert after[("unit", "cumulative_max_capacity")] == "[MW] The user's own text."
