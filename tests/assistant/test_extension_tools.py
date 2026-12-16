"""The assistant's input tools and database extensions: a class or parameter of an extension the input source lacks
is reported as not installed, and ``describe_parameter`` names the extension a parameter belongs to.

Design: ``specs/extensions/design.md`` §7 (every reader of definitions falls back to the shipped default or reports
the parameter as not installed).  Spec: ``specs/release_4.8.0/ext3/spec.md``.

Hand-derived from ``extensions.EXTENSIONS``: user constraints (title "User constraints") holds the ``constraint``
class and ``unit.constraint_capacity_coeff``; ``unit.existing`` is core.  A database created with ``--core-only``
lacks them, one created with every extension has them.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import pytest

from flextool._resources import package_data_path
from flextool.assistant.inputs import _db
from flextool.assistant.registry import call_tool
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.extensions import FIRST_VERSION, METADATA_PREFIX
from flextool.update_flextool.initialize_database import initialize_database
from tests.assistant.conftest import make_project

UC_TITLE = "User constraints"


def test_the_assistant_copies_of_the_extension_constants_match() -> None:
    assert _db.EXTENSION_PREFIX == METADATA_PREFIX and _db.EXTENSIONS_FROM_VERSION == FIRST_VERSION


def _database(path: Path, extensions) -> Path:
    with contextlib.redirect_stdout(io.StringIO()):
        initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path), extensions=extensions)
    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        if not db.get_alternative_items(name="Base"):
            db.add_alternative(name="Base")
        db.add_scenario(name="s")
        db.add_scenario_alternative(scenario_name="s", alternative_name="Base", rank=1)
        db.add_entity(entity_class_name="unit", entity_byname=("u",))
        db.commit_session("data")
    return path


@pytest.fixture(params=["core", "full"])
def source(request, tmp_path):
    from flextool.assistant.context import make_context

    path = _database(tmp_path / "db.sqlite", () if request.param == "core" else None)
    return request.param, make_context(make_project(tmp_path / "p", path))


def test_classes_and_parameters_of_an_uninstalled_extension(source) -> None:
    kind, ctx = source
    listing = call_tool(ctx, "list_entities", {"entity_class": "constraint"})
    value = call_tool(ctx, "get_parameter", {"entity_class": "unit", "parameter": "constraint_capacity_coeff",
                                            "entity": ["u"], "scenario": "s"})
    batch = call_tool(ctx, "get_parameter", {"entity_class": "unit", "scenario": "s",
                                            "parameters": ["existing", "constraint_capacity_coeff"]})
    assert batch.ok
    unknown = json.loads(batch.text).get("unknown_parameters", [])
    if kind == "core":
        assert not listing.ok and not value.ok
        assert listing.message.startswith('The entity class "constraint" belongs to the extension User '
                                          "constraints, which this input database does not have")
        assert "flextool-extensions add DATABASE user_constraints" in listing.message
        assert value.message.startswith('The parameter "constraint_capacity_coeff" of "unit" belongs to the '
                                        "extension User constraints")
        assert unknown == [{"parameter": "constraint_capacity_coeff", "extension_not_installed": UC_TITLE}]
    else:
        assert listing.ok and value.ok and unknown == []


def test_describe_parameter_names_the_extension(source) -> None:
    kind, ctx = source
    plain = json.loads(call_tool(ctx, "describe_parameter", {"entity_class": "unit",
                                                             "parameter": "constraint_capacity_coeff"}).text)
    assert plain["extension"] == UC_TITLE and "installed" not in plain
    with_source = json.loads(call_tool(ctx, "describe_parameter", {
        "entity_class": "unit", "parameter": "constraint_capacity_coeff", "source": "tests.sqlite"}).text)
    assert with_source["installed"] is (kind == "full")
    core = json.loads(call_tool(ctx, "describe_parameter", {"entity_class": "unit", "parameter": "existing",
                                                            "source": "tests.sqlite"}).text)
    assert "extension" not in core and "installed" not in core
    units = json.loads(call_tool(ctx, "describe_parameter", {"entity_class": "unit"}).text)["parameters"]
    tagged = {p["parameter"] for p in units if p.get("extension") == UC_TITLE}
    assert "constraint_capacity_coeff" in tagged and "existing" not in tagged
    listed = {p["parameter"]: p for p in json.loads(call_tool(ctx, "describe_parameter", {
        "entity_class": "unit", "source": "tests.sqlite"}).text)["parameters"]}
    assert listed["constraint_capacity_coeff"]["installed"] is (kind == "full")
    assert "installed" not in listed["existing"]
    constraint = json.loads(call_tool(ctx, "describe_parameter", {"entity_class": "constraint",
                                                                  "source": "tests.sqlite"}).text)
    assert constraint["extension"] == UC_TITLE and constraint["installed"] is (kind == "full")
    # the class's own parameters are in its extension: not repeated per row
    assert not any("extension" in p for p in constraint["parameters"])


def test_a_newer_core_only_database_still_lacks_the_extension(tmp_path) -> None:
    """A core-only database at a later data version records its list too: the parameter is not installed (not
    "stored under another name", as for a parameter the versions may name differently)."""
    from spinedb_api import to_database

    from flextool.assistant.context import make_context
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    path = _database(tmp_path / "db.sqlite", ())
    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        pdef = db.get_item("parameter_definition", entity_class_name="model", name="version")
        value, type_ = to_database(float(FLEXTOOL_DB_VERSION + 1))
        db.update_item("parameter_definition", id=pdef["id"], default_value=value, default_type=type_)
        db.commit_session("newer")
    ctx = make_context(make_project(tmp_path / "p", path))
    out = call_tool(ctx, "get_parameter", {"entity_class": "unit", "parameter": "constraint_capacity_coeff",
                                          "entity": ["u"], "scenario": "s"})
    assert not out.ok and "belongs to the extension User constraints" in out.message
