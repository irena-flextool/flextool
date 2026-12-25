"""Data version 90: the definitions of an upgraded database get the value types and the parameter group of a new one.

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
"""
from __future__ import annotations

import shutil

import pytest
from spinedb_api import Map, to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration.v90 import _migrate_v90_schema_batch

from tests.update_flextool._rerun import diff, snapshot

_RESERVE = "reserve__upDown__group"
_VALUE = Map(["p1"], [5.0], index_name="period")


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
        update("group", "new_stepduration", parameter_group_name="solve_advanced")
        update("timeset", "timeset_weights", parameter_group_name=None)
        update("group", "include_stochastics", parameter_group_name="output")
        db.remove_parameter_definition(
            id=db.get_item("parameter_definition", entity_class_name="unit", name="availability")["id"])
        db.add_entity(entity_class_name="node", name="n")
        raw, kind = to_database(_VALUE)
        db.add_parameter_value(entity_class_name="node", entity_byname=("n",), parameter_definition_name="penalty_up",
                               alternative_name="base", value=raw, type=kind)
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
    assert groups[("group", "new_stepduration")] == groups[("timeset", "timeset_weights")] == "timeline"
    assert groups[("group", "include_stochastics")] == "output"
    assert {(part, key) for part, key, _old, _new in diff(before, after)} == {
        ("definitions", key) for key in ((_RESERVE, "reserve_duration"), ("node", "penalty_up"), ("group", "co2_price"),
                                         ("group", "new_stepduration"), ("timeset", "timeset_weights"))}


def test_a_second_run_changes_nothing(path) -> None:
    first = _step(path)
    assert diff(first, _step(path)) == []
