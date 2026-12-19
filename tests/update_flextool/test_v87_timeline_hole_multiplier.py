"""Data version 87 removes ``solve.timeline_hole_multiplier``: FlexTool read it but applied it nowhere.

A database at 86 with a solve ``s`` holding ``timeline_hole_multiplier = 2`` (and ``solve_mode``) in alternative A,
migrated to 87: the definition and its value are gone, the solve keeps its other value, and the shipped schema
has no such definition.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil

from spinedb_api import to_database

from flextool._resources import package_data_path
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database

_HOLE = ("solve", "timeline_hole_multiplier")


def test_migration_removes_the_definition_and_its_values(v86_schema_db_url, tmp_path) -> None:
    path = tmp_path / "v86.sqlite"
    shutil.copy(v86_schema_db_url.removeprefix("sqlite:///"), path)
    url = f"sqlite:///{path}"
    with open_database_mapping(url) as db:
        assert db.get_item("parameter_definition", entity_class_name=_HOLE[0], name=_HOLE[1])
        db.add_item("alternative", name="A")
        db.add_item("entity", entity_class_name="solve", name="s")
        for name, value in (("timeline_hole_multiplier", 2.0), ("solve_mode", "single_solve")):
            raw, typ = to_database(value)
            db.add_item("parameter_value", entity_class_name="solve", entity_byname=("s",),
                        parameter_definition_name=name, alternative_name="A", value=raw, type=typ)
        db.commit_session("v86 test data")
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(url)
    with open_database_mapping(url) as db:
        assert not db.get_item("parameter_definition", entity_class_name=_HOLE[0], name=_HOLE[1])
        values = {pv["parameter_definition_name"] for pv in db.get_items("parameter_value")
                  if pv["entity_class_name"] == "solve"}
    assert values == {"solve_mode"}


def test_the_schema_has_no_timeline_hole_multiplier() -> None:
    schema = json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8"))
    assert _HOLE not in {(r[0], r[1]) for r in schema["parameter_definitions"]}
    assert _HOLE not in {(r[0], r[1]) for r in schema["parameter_types"]}
