"""Data version 87, the commodity price part: ``commodity.price`` also takes a stochastic-time map.

A database at 86 (the bundled v25 template migrated to 86) migrated to 87: the type list of ``commodity.price`` is
``float, 1d_map, 3d_map`` and its description is the shipped one (``spinedb_schema.json``); a description the user
edited keeps their text; the step run again changes nothing.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil

import pytest

from flextool._resources import package_data_path
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.v87 import _migrate_v87_schema_batch
from flextool.update_flextool.extensions import resolve_description
from flextool.update_flextool.initialize_database import initialize_database
from tests.update_flextool._rerun import snapshot


@pytest.fixture(scope="module")
def v86_url(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("v86") / "v86.sqlite"
    with contextlib.redirect_stdout(io.StringIO()):
        initialize_database(str(package_data_path("schemas/pre_v26/flextool_template_v25.json")), str(path))
        migrate_database(f"sqlite:///{path}", up_to=86)
    return f"sqlite:///{path}"


def _copy(url: str, tmp_path, name: str) -> str:
    path = tmp_path / name
    shutil.copy(url.removeprefix("sqlite:///"), path)
    return f"sqlite:///{path}"


def _price(url: str) -> dict:
    with open_database_mapping(url) as db:
        pdef = db.get_item("parameter_definition", entity_class_name="commodity", name="price")
        return {"parameter_type_list": tuple(pdef["parameter_type_list"]), "description": pdef["description"]}


def test_price_takes_stochastic_time(v86_url, tmp_path) -> None:
    before = _price(v86_url)
    assert tuple(before["parameter_type_list"]) == ("float", "1d_map")
    url = _copy(v86_url, tmp_path, "m.sqlite")
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(url)
    after = _price(url)
    assert tuple(after["parameter_type_list"]) == ("float", "1d_map", "3d_map")
    schema = json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8"))
    shipped = next(r for r in schema["parameter_definitions"] if r[:2] == ["commodity", "price"])
    assert after["description"] == resolve_description(shipped[4])  # an upgraded database has every extension
    ranks = sorted((kind, rank) for cls, name, kind, rank in schema["parameter_types"]
                   if (cls, name) == ("commodity", "price"))
    assert ranks == [("float", 0), ("map", 1), ("map", 3)]


def test_edited_description_is_kept(v86_url, tmp_path) -> None:
    url = _copy(v86_url, tmp_path, "edited.sqlite")
    with open_database_mapping(url) as db:
        pdef = db.get_item("parameter_definition", entity_class_name="commodity", name="price")
        db.update_parameter_definition(id=pdef["id"], description="Our fuel price.")
        db.commit_session("edit")
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(url)
    after = _price(url)
    assert after["description"] == "Our fuel price."
    assert "3d_map" in after["parameter_type_list"]


def test_rerun_changes_nothing(v86_url, tmp_path) -> None:
    url = _copy(v86_url, tmp_path, "rerun.sqlite")
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(url)
    before = snapshot(url.removeprefix("sqlite:///"))
    with contextlib.redirect_stdout(io.StringIO()), open_database_mapping(url) as db:
        _migrate_v87_schema_batch(db)
    assert snapshot(url.removeprefix("sqlite:///")) == before
