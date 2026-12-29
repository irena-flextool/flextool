"""Data version 91: ``connection.capacity_integrality_method`` is new (no values are written), and
``group.candidate_precapacity_to_avoid_big_m``, which the model never used, goes with its values.

The database at 90: group g has 0.1 in alternative A and a null in B, group h nothing.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from spinedb_api import to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.extensions import remove_from_new
from tests.db_utils import b64, new_db, round_trip, stored_values
from tests.update_flextool._rerun import at_version, copy_db, diff, migrate, restamp_file, snapshot, url_of, version_of

NEW, OLD = "capacity_integrality_method", "candidate_precapacity_to_avoid_big_m"


@pytest.fixture(scope="module")
def v90(tmp_path_factory) -> Path:
    path = copy_db(at_version(tmp_path_factory, 90), tmp_path_factory.mktemp("v91i") / "v90.sqlite")
    with open_database_mapping(url_of(path)) as db:
        for alternative in ("A", "B"):
            db.add_alternative(name=alternative)
        for group in ("g", "h"):
            db.add_entity(entity_class_name="group", name=group)
        for alternative, value in (("A", 0.1), ("B", None)):
            raw, kind = to_database(value)
            db.add_parameter_value(entity_class_name="group", entity_byname=("g",), parameter_definition_name=OLD,
                                   alternative_name=alternative, value=raw, type=kind)
        db.commit_session("v90 test data")
    assert version_of(path) == 90
    return path


def _definition(db, cls: str, name: str):
    return db.get_item("parameter_definition", entity_class_name=cls, name=name)


def test_the_upgrade(v90, tmp_path, capsys) -> None:
    path = copy_db(v90, tmp_path / "db.sqlite")
    migrate_database(url_of(path), backup=False)
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("  group ")] == ["  group g [A]", "  group g [B]"]
    with open_database_mapping(url_of(path)) as db:
        assert not _definition(db, "group", OLD)
        new = _definition(db, "connection", NEW)
        assert (new["parsed_value"], new["parameter_value_list_name"], new["parameter_group_name"]) == (
            "linear", "capacity_integrality_methods", "investment")
        assert [lv["parsed_value"] for lv in sorted(db.get_items("list_value", parameter_value_list_name="capacity_integrality_methods"),
                                                    key=lambda lv: lv["index"])] == ["linear", "integer"]
        assert db.find_parameter_values(entity_class_name="connection", parameter_definition_name=NEW) == []
        assert f"`{NEW}` `integer`" in _definition(db, "connection", "virtual_unitsize")["description"]
        assert NEW not in _definition(db, "unit", "virtual_unitsize")["description"]


def test_a_second_run_changes_nothing(v90, tmp_path) -> None:
    path = copy_db(v90, tmp_path / "db.sqlite")
    migrate(path)
    with open_database_mapping(url_of(path)) as db:
        db.add_entity(entity_class_name="connection", name="link")
        raw, kind = to_database("integer")
        db.add_parameter_value(entity_class_name="connection", entity_byname=("link",), parameter_definition_name=NEW,
                               alternative_name="A", value=raw, type=kind)
        db.commit_session("a value")
    once = snapshot(path)
    restamp_file(path, 90)
    migrate(path)
    assert diff(once, snapshot(path)) == []


def test_a_database_without_extensions_has_it_too(tmp_path_factory, tmp_path) -> None:
    path = copy_db(at_version(tmp_path_factory, 90), tmp_path / "db.sqlite")
    with open_database_mapping(url_of(path)) as db:
        remove_from_new(db, ["transfer_physics", "complex_investments"])
        db.commit_session("core")
    migrate(path)
    with open_database_mapping(url_of(path)) as db:
        assert _definition(db, "connection", NEW)["parsed_value"] == "linear"
        assert not _definition(db, "group", OLD)


def test_the_value_goes_through_a_workbook(tmp_path) -> None:
    url = new_db(tmp_path / "db.sqlite", alternatives=["base"], entities=[["connection", "link", None]],
                 parameter_values=[["connection", "link", NEW, b64("integer"), "base"],
                                   ["connection", "link", "virtual_unitsize", b64(50.0), "base"]])
    before = {key: value for key, value in stored_values(url).items() if "link" in str(key)}
    assert len(before) == 2
    after = stored_values(round_trip(url, tmp_path))
    assert {key: value for key, value in after.items() if "link" in str(key)} == before
