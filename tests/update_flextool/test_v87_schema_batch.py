"""Data version 87 (FlexTool 4.8.0): the compliance fees of the priced limits (``constraint.fee_above`` /
``fee_below``).

A database at 86 with a constraint ``c`` (sense less_than, constant 5 in alternative A) migrated to 87:

* the two definitions exist with no default, the value types float and map ranks 1-3, the group ``constraint`` and
  the description of the shipped schema;
* no value is written (``c`` keeps its two values, and has no fee);
* the step run again changes nothing; a database at 88 (4.8.0) without a fee definition gets it back from the 4.8.0
  refresh that runs before step 89.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil

import pytest
from spinedb_api import to_database

from flextool._resources import package_data_path
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.runner import _stage_version
from flextool.update_flextool.db_migration.v87 import _migrate_v87_schema_batch

from tests.update_flextool._rerun import snapshot

_FEES = ("fee_above", "fee_below")


@pytest.fixture(scope="module")
def migrated(v86_schema_db_url, tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("v87") / "v87.sqlite"
    shutil.copy(v86_schema_db_url.removeprefix("sqlite:///"), path)
    url = f"sqlite:///{path}"
    with open_database_mapping(url) as db:
        db.add_item("alternative", name="A")
        db.add_item("entity", entity_class_name="constraint", name="c")
        for name, value in (("sense", "less_than"), ("constant", 5.0)):
            raw, typ = to_database(value)
            db.add_item("parameter_value", entity_class_name="constraint", entity_byname=("c",),
                        parameter_definition_name=name, alternative_name="A", value=raw, type=typ)
        db.commit_session("v86 test data")
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(url)
    return url


def test_fee_definitions_match_the_schema(migrated) -> None:
    schema = json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8"))
    rows = {(r[0], r[1]): r for r in schema["parameter_definitions"]}
    ranks = {(r[0], r[1], r[2], r[3]) for r in schema["parameter_types"]}
    with open_database_mapping(migrated) as db:
        for name in _FEES:
            pdef = db.get_item("parameter_definition", entity_class_name="constraint", name=name)
            assert pdef["default_value"] is None
            assert (None, pdef["parameter_value_list_name"], pdef["description"],
                    pdef["parameter_group_name"]) == (rows[("constraint", name)][2], *rows[("constraint", name)][3:6])
            assert {("constraint", name, "float", 0)} | {("constraint", name, "map", r) for r in (1, 2, 3)} <= ranks


def test_no_value_written(migrated) -> None:
    with open_database_mapping(migrated) as db:
        values = {pv["parameter_definition_name"] for pv in db.get_items("parameter_value")
                  if pv["entity_class_name"] == "constraint"}
    assert values == {"sense", "constant"}


def test_rerun_changes_nothing(migrated, tmp_path) -> None:
    copy = tmp_path / "rerun.sqlite"
    shutil.copy(migrated.removeprefix("sqlite:///"), copy)
    before = snapshot(copy)
    with open_database_mapping(f"sqlite:///{copy}") as db:
        _migrate_v87_schema_batch(db)
    assert snapshot(copy) == before


def test_the_release_refresh_adds_the_87_definitions(migrated, tmp_path) -> None:
    """A database stamped 88 by a 4.8.0 pre-release build without the fee definitions gets them when it migrates
    on (the walk from 88 runs only step 89, which the 4.8.0 refresh precedes)."""
    copy = tmp_path / "head.sqlite"
    shutil.copy(migrated.removeprefix("sqlite:///"), copy)
    with open_database_mapping(f"sqlite:///{copy}") as db:
        for name in _FEES:
            db.remove_item("parameter_definition",
                           db.get_item("parameter_definition", entity_class_name="constraint", name=name)["id"])
        _stage_version(db, 88)
        db.commit_session("drop the 87 additions, stamp 88")
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(f"sqlite:///{copy}", keep_copy=False)
    with open_database_mapping(f"sqlite:///{copy}") as db:
        for name in _FEES:
            assert db.get_item("parameter_definition", entity_class_name="constraint", name=name)
