"""A step that attaches a value list to a parameter that already has values: the values stay and the list is there.

spinedb_api refuses the change while the open session holds values of the parameter, so these tests run several steps
in one migration, as a user does: a test that migrates one step at a time has no values in memory and never sees it.

Expected values, by hand.  Step 53 only attaches the list: every stored value stays byte for byte.  Step 54 takes of an
array the method that comes first in its priority order (blended weights, intraperiod blocks, solve, period, timeset,
forward only); step 55 renames ``bind_within_timeset`` to ``bind_within_timeblock``, ``bind_using_blended_weights`` to
``bind_within_solve_blended_weights`` and ``bind_within_model`` to ``bind_within_solve``.  A null is a value and stays.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from spinedb_api import Array, to_database
from spinedb_api.exception import SpineDBAPIError
from spinedb_api.mapped_items import ParameterDefinitionItem

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database

from tests.update_flextool._rerun import TEMPLATES, at_version, copy_db, diff, migrate, quiet, snapshot, url_of

BINDING = ("node", "storage_binding_method")
#: ``(entity, alternative) -> value`` of ``node.storage_binding_method`` before step 53.
BINDING_VALUES = {
    ("lake", "low"): "bind_within_timeset",
    ("lake", "high"): None,
    ("battery", "low"): Array(["bind_forward_only", "bind_using_blended_weights"]),
    ("battery", "high"): "bind_within_period",
    ("tank", "low"): "bind_within_model",
    ("tank", "high"): Array(["bind_within_period", "bind_within_solve"]),
    ("cavern", "high"): "bind_forward_only",
}
#: The same values at the current version.
BINDING_AFTER = {
    ("lake", "low"): "bind_within_timeblock",
    ("lake", "high"): None,
    ("battery", "low"): "bind_within_solve_blended_weights",
    ("battery", "high"): "bind_within_period",
    ("tank", "low"): "bind_within_solve",
    ("tank", "high"): "bind_within_solve",
    ("cavern", "high"): "bind_forward_only",
}


def _fill(path: Path, cls: str, name: str, values: dict, *, unbind: bool = False) -> None:
    """*values* ``{(entity, alternative): value}`` of the definition *cls*.*name* in the database *path*; *unbind*:
    the definition is on no value list, as in the databases of old releases (the template puts it on one)."""
    with open_database_mapping(url_of(path)) as db:
        pdef = db.parameter_definition(entity_class_name=cls, name=name)
        if unbind:
            db.update_parameter_definition(id=pdef["id"], parameter_value_list_name=None)
        assert db.parameter_definition(entity_class_name=cls, name=name)["parameter_value_list_name"] is None
        for alternative in sorted({alternative for _, alternative in values}):
            db.add_alternative(name=alternative)
        for entity in dict.fromkeys(entity for entity, _ in values):
            db.add_entity(entity_class_name=cls, name=entity)
        for (entity, alternative), parsed in values.items():
            value, kind = to_database(parsed)
            db.add_parameter_value(entity_class_name=cls, entity_byname=(entity,), parameter_definition_name=name,
                                   alternative_name=alternative, value=value, type=kind)
        db.commit_session("values of a parameter without a value list")


def _stored(path: Path, cls: str, name: str) -> dict:
    """``{(entity, alternative): (value, type)}``: the stored bytes, a reference to a list member resolved."""
    with closing(sqlite3.connect(path)) as con:
        members = {str(i): (v, t) for i, v, t in con.execute("SELECT id, value, type FROM list_value")}
        rows = con.execute(
            "SELECT e.name, a.name, pv.value, pv.type FROM parameter_value pv "
            "JOIN parameter_definition d ON d.id = pv.parameter_definition_id "
            "JOIN entity_class c ON c.id = d.entity_class_id JOIN entity e ON e.id = pv.entity_id "
            "JOIN alternative a ON a.id = pv.alternative_id WHERE c.name = ? AND d.name = ?", (cls, name)).fetchall()
    return {(entity, alternative): members[value.decode()] if kind == "list_value_ref" else (value, kind)
            for entity, alternative, value, kind in rows}


def _definition(path: Path, cls: str, name: str) -> tuple:
    """The value list and the default of a definition."""
    with open_database_mapping(url_of(path)) as db:
        pdef = db.parameter_definition(entity_class_name=cls, name=name)
        return pdef["parameter_value_list_name"], pdef["parsed_value"]


def _raw(values: dict) -> dict:
    return {key: to_database(parsed) for key, parsed in values.items()}


@pytest.fixture(scope="module")
def v51_with_bindings(tmp_path_factory) -> Path:
    path = copy_db(at_version(tmp_path_factory, 51), tmp_path_factory.mktemp("v51") / "v51.sqlite")
    _fill(path, *BINDING, BINDING_VALUES, unbind=True)
    with open_database_mapping(url_of(path)) as db:
        storage, kind = to_database("storage")
        for node in dict.fromkeys(node for node, _ in BINDING_VALUES):
            db.add_parameter_value(entity_class_name="node", entity_byname=(node,), parameter_definition_name="node_type",
                                   alternative_name="low", value=storage, type=kind)
        db.commit_session("the nodes are storages")
    return path


def test_v53_attaches_the_list_and_keeps_every_value(v51_with_bindings, tmp_path):
    path = copy_db(v51_with_bindings, tmp_path / "db.sqlite")
    default = _definition(path, *BINDING)[1]
    migrate(path, up_to=53)
    assert _definition(path, *BINDING) == ("storage_binding_methods", default)
    assert _stored(path, *BINDING) == _raw(BINDING_VALUES)


def test_storage_bindings_of_v51_reach_the_current_version(v51_with_bindings, tmp_path):
    """Also the same database as one that stopped for a while at 52, from where the upgrade always worked."""
    path = copy_db(v51_with_bindings, tmp_path / "db.sqlite")
    migrate(path)
    assert _stored(path, "storage", "storage_binding_method") == _raw(BINDING_AFTER)
    assert _definition(path, "storage", "storage_binding_method")[0] == "storage_binding_methods"

    by_52 = copy_db(v51_with_bindings, tmp_path / "by_52.sqlite")
    migrate(by_52, up_to=52)
    migrate(by_52)
    assert diff(snapshot(by_52), snapshot(path)) == []


def test_v54_still_stops_at_an_array_of_unknown_methods(tmp_path_factory, tmp_path):
    path = copy_db(at_version(tmp_path_factory, 51), tmp_path / "db.sqlite")
    _fill(path, *BINDING, {("lake", "low"): Array(["bind_by_hand"])}, unbind=True)
    with pytest.raises(SpineDBAPIError, match=r"'lake'.*'low'.*contains only unknown methods \['bind_by_hand'\]"):
        migrate(path)


def test_v29_gives_the_transfer_method_of_a_group_its_list_and_default(tmp_path_factory, tmp_path):
    values = {("grid", "low"): "regular", ("grid", "high"): None, ("heat", "low"): "my_method"}
    path = copy_db(at_version(tmp_path_factory, 27), tmp_path / "db.sqlite")
    _fill(path, "group", "transfer_method", values)
    migrate(path, up_to=29)
    assert _definition(path, "group", "transfer_method") == ("transfer_methods_group", "use_connection_transfer_methods")
    assert _stored(path, "group", "transfer_method") == _raw(values)


def test_v42_gives_the_output_choices_of_a_group_their_list(tmp_path_factory, tmp_path):
    """``group.flow_aggregator`` is in the database before step 42 when its user made it."""
    values = {("grid", "low"): "yes", ("grid", "high"): None, ("heat", "low"): "no"}
    path = copy_db(at_version(tmp_path_factory, 41), tmp_path / "db.sqlite")
    with open_database_mapping(url_of(path)) as db:
        if not db.get_item("parameter_definition", entity_class_name="group", name="flow_aggregator"):
            db.add_parameter_definition(entity_class_name="group", name="flow_aggregator")
            db.commit_session("the parameter of step 42")
    _fill(path, "group", "flow_aggregator", values)
    migrate(path, up_to=42)
    assert _definition(path, "group", "flow_aggregator")[0] == "yes_no"
    assert _stored(path, "group", "flow_aggregator") == _raw(values)


@pytest.mark.parametrize(("before", "step", "cls", "name", "values"), [
    (2, 4, "connection", "is_DC", {("line", "low"): "yes", ("line", "high"): None}),
    (3, 5, "node", "storage_nested_fix_method", {("lake", "low"): "fix_quantity", ("lake", "high"): None}),
])
def test_early_steps_attach_their_lists(tmp_path, before, step, cls, name, values):
    """The lists of the definitions that the first template has without one.  The step before *step*
    commits, which reads every value into memory."""
    path = tmp_path / "db.sqlite"
    quiet(initialize_database, str(TEMPLATES / "flextool_template_v2.json"), str(path))
    migrate(path, up_to=before)
    _fill(path, cls, name, values)
    migrate(path, up_to=step)
    assert _definition(path, cls, name)[0] == name
    assert _stored(path, cls, name) == _raw(values)


def test_v56_keeps_the_nulls_of_its_yes_no_parameters(tmp_path_factory, tmp_path):
    values = {("line", "low"): "yes", ("line", "high"): None}
    path = copy_db(at_version(tmp_path_factory, 55), tmp_path / "db.sqlite")
    with open_database_mapping(url_of(path)) as db:
        for alternative in ("low", "high"):
            db.add_alternative(name=alternative)
        db.add_entity(entity_class_name="connection", name="line")
        for (entity, alternative), parsed in values.items():
            value, kind = to_database(parsed)
            db.add_parameter_value(entity_class_name="connection", entity_byname=(entity,), type=kind, value=value,
                                   parameter_definition_name="is_DC", alternative_name=alternative)
        db.commit_session("is_DC")
    migrate(path, up_to=56)
    assert _definition(path, "connection", "is_DC") == ("yes_no", "no")
    assert _stored(path, "connection", "is_DC") == _raw(values)


def test_no_step_is_refused_a_list_change(tmp_path, monkeypatch):
    """One migration of a database in which every parameter has a null, also those that a step adds: no step tries a
    change of a value list that spinedb_api refuses (``import_data`` and ``add_update_item`` hide the refusal), and
    none stops at a null."""
    from flextool.update_flextool.db_migration import runner

    #: Arrays that step 11 reads and replaces by parameters.
    arrays = {"enable_optional_outputs", "disable_optional_outputs"}

    def fill(db) -> None:
        dimensions = {c["name"]: c["dimension_name_list"] for c in db.get_items("entity_class")}

        def byname(cls: str) -> tuple:
            found = tuple(x for d in dimensions[cls] for x in byname(d)) if dimensions[cls] else (f"a_{cls}",)
            if not db.get_item("entity", entity_class_name=cls, entity_byname=found):
                db.add_entity(entity_class_name=cls, entity_byname=found)
            return found

        if not db.get_item("alternative", name="nulls"):
            db.add_alternative(name="nulls")
        held = {(v["entity_class_name"], v["parameter_definition_name"])
                for v in db.get_items("parameter_value", alternative_name="nulls")}
        added = False
        for pdef in db.get_items("parameter_definition"):
            key = (pdef["entity_class_name"], pdef["name"])
            if key not in held and key != ("model", "version") and pdef["name"] not in arrays:
                db.add_parameter_value(entity_class_name=key[0], entity_byname=byname(key[0]), value=b"null", type=None,
                                       parameter_definition_name=key[1], alternative_name="nulls")
                added = True
        if added:
            db.commit_session("a null for each new parameter")

    refused = []
    real_check = ParameterDefinitionItem._raise_if_update_invalidates_values
    real_step = runner._apply_step

    def check(self, key, other_value):
        try:
            real_check(self, key, other_value)
        except SpineDBAPIError:
            refused.append((steps[-1], self["entity_class_name"], self["name"], other_value))
            raise

    def step(db, version):
        fill(db)
        steps.append(version)
        real_step(db, version)

    steps: list[int] = []
    monkeypatch.setattr(ParameterDefinitionItem, "_raise_if_update_invalidates_values", check)
    monkeypatch.setattr(runner, "_apply_step", step)
    path = tmp_path / "db.sqlite"
    quiet(initialize_database, str(TEMPLATES / "flextool_template_v2.json"), str(path))
    migrate(path)
    assert steps[-1] == runner.FLEXTOOL_DB_VERSION and refused == []
