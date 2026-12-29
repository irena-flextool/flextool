"""Data version 91: DC power flow without outages is ``dc_power_flow_n_0``, and a solve leaves it out with
``reduce_network_detail_method`` (extension *transfer physics*), no longer with ``reduce_system_detail_method``.

The database at 90 (alternatives A, B; scenarios S = [A, B], SA = [A], lowest rank first).  ``reduce_system_detail_method``
of five solves, and what the two parameters are after the step (system / network; full =
``reserves_inertia_non_synchronous``):

=====  ==========================  =========  =======================  ================
solve  A before                    B before   A after                  B after
=====  ==========================  =========  =======================  ================
s1     full + ``_dc_power_flow``   none       full / dc_power_flow     none / **none**
s2     dc_power_flow               (no row)   none / dc_power_flow     (no rows)
s3     inertia                     none       inertia / (no row)       none / (no row)
s4     dc_power_flow               null       none / dc_power_flow     null / **null**
s5     dc_power_flow               inertia    none / dc_power_flow     inertia / **none**
=====  ==========================  =========  =======================  ================

Scenario S read s1, s4 and s5 with the DC power flow kept (the value of B had no DC part), so it must read the network
value of B, not *dc_power_flow* of A.  Group g has *dc_power_flow_with_angles* in A and *regular* in B.

In a database without *transfer physics* the DC part left nothing out: it goes, a printed line names each value, and there
is no network parameter.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest
from spinedb_api import Map, to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.extensions import remove_from_new
from tests.update_flextool._rerun import at_version, copy_db, diff, migrate, restamp_file, snapshot, url_of, version_of

FULL = "reserves_inertia_non_synchronous"
SYSTEM, NETWORK = "reduce_system_detail_method", "reduce_network_detail_method"
METHOD = "n_1_solve_method"
_BEFORE = {
    ("s1", "A"): FULL + "_dc_power_flow", ("s1", "B"): "none",
    ("s2", "A"): "dc_power_flow",
    ("s3", "A"): "inertia", ("s3", "B"): "none",
    ("s4", "A"): "dc_power_flow", ("s4", "B"): None,
    ("s5", "A"): "dc_power_flow", ("s5", "B"): "inertia",
}
_SYSTEM_AFTER = {
    ("s1", "A"): FULL, ("s1", "B"): "none",
    ("s2", "A"): "none",
    ("s3", "A"): "inertia", ("s3", "B"): "none",
    ("s4", "A"): "none", ("s4", "B"): None,
    ("s5", "A"): "none", ("s5", "B"): "inertia",
}
_NETWORK_AFTER = {
    ("s1", "A"): "dc_power_flow", ("s1", "B"): "none",
    ("s2", "A"): "dc_power_flow",
    ("s4", "A"): "dc_power_flow", ("s4", "B"): None,
    ("s5", "A"): "dc_power_flow", ("s5", "B"): "none",
}
_TRANSFER_LIST_AFTER = ["use_connection_transfer_methods", "no_losses_no_variable_cost", "regular", "exclusive_mip",
                        "variable_cost_only", "dc_power_flow_n_0", "unidirectional", "dc_power_flow_n_1"]


def _add(db, cls: str, entity: str, name: str, alternative: str, value) -> None:
    raw, kind = to_database(value)
    db.add_parameter_value(entity_class_name=cls, entity_byname=(entity,), parameter_definition_name=name,
                           alternative_name=alternative, value=raw, type=kind)


def _solve_rows(db) -> None:
    for alternative in ("A", "B"):
        db.add_alternative(name=alternative)
    for scenario, alternatives in {"S": ["A", "B"], "SA": ["A"]}.items():
        db.add_scenario(name=scenario)
        for rank, alternative in enumerate(alternatives, start=1):
            db.add_scenario_alternative(scenario_name=scenario, alternative_name=alternative, rank=rank)
    for solve in sorted({solve for solve, _alternative in _BEFORE}):
        db.add_entity(entity_class_name="solve", name=solve)
    for (solve, alternative), value in _BEFORE.items():
        _add(db, "solve", solve, SYSTEM, alternative, value)


@pytest.fixture(scope="module")
def v90(tmp_path_factory) -> Path:
    """The database of the module text, at data version 90, with every extension."""
    path = copy_db(at_version(tmp_path_factory, 90), tmp_path_factory.mktemp("v91") / "v90.sqlite")
    with open_database_mapping(url_of(path)) as db:
        _solve_rows(db)
        db.add_entity(entity_class_name="group", name="g")
        _add(db, "group", "g", "transfer_method", "A", "dc_power_flow_with_angles")
        _add(db, "group", "g", "transfer_method", "B", "regular")
        db.commit_session("v90 test data")
    assert version_of(path) == 90
    return path


def _upgrade(path: Path) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        migrate_database(url_of(path), backup=False)
    return out.getvalue()


def _values(db, cls: str, name: str) -> dict:
    return {(pv["entity_byname"][0], pv["alternative_name"]): pv["parsed_value"]
            for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name)}


def _members(db, name: str) -> list:
    return [lv["parsed_value"] for lv in sorted(db.get_items("list_value", parameter_value_list_name=name),
                                                key=lambda lv: lv["index"])]


def test_the_upgrade_keeps_what_each_scenario_leaves_out(v90, tmp_path) -> None:
    path = copy_db(v90, tmp_path / "db.sqlite")
    printed = _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        assert _values(db, "group", "transfer_method") == {("g", "A"): "dc_power_flow_n_0", ("g", "B"): "regular"}
        assert _values(db, "solve", SYSTEM) == _SYSTEM_AFTER
        assert _values(db, "solve", NETWORK) == _NETWORK_AFTER
        assert _members(db, "transfer_methods_group") == _TRANSFER_LIST_AFTER
        assert _members(db, "reduce_network_detail_methods") == ["none", "dc_power_flow", "n_1"]
        assert _members(db, "reduce_system_detail_methods") == [
            "none", "reserves", "inertia", "non_synchronous", "inertia_non_synchronous", FULL]
        definition = db.get_item("parameter_definition", entity_class_name="solve", name=NETWORK)
        assert definition["parsed_value"] == "none"
        assert definition["parameter_value_list_name"] == "reduce_network_detail_methods"
        assert _members(db, "n_1_solve_methods") == ["automatic", "all_constraints", "violated_constraints"]
        method = db.get_item("parameter_definition", entity_class_name="solve", name=METHOD)
        assert (method["parsed_value"], method["parameter_value_list_name"]) == ("automatic", "n_1_solve_methods")
        for cls, name in (("group", "transfer_method"), ("connection", "reactance"), ("connection", "startup_method")):
            text = db.get_item("parameter_definition", entity_class_name=cls, name=name)["description"]
            assert "`dc_power_flow_n_0`" in text and "with_angles" not in text, name
    assert ("v91: the dc_power_flow part of reduce_system_detail_method is now reduce_network_detail_method "
            "dc_power_flow of the same solve and alternative:") in printed
    assert f"  solve s1 [A]: {FULL}_dc_power_flow" in printed.splitlines()


def _own_default(path: Path) -> None:
    """A default of the user's own on ``reduce_system_detail_method``: *dc_power_flow*."""
    with open_database_mapping(url_of(path)) as db:
        pdef = db.get_item("parameter_definition", entity_class_name="solve", name=SYSTEM)
        value, kind = to_database("dc_power_flow")
        db.update_parameter_definition(id=pdef["id"], default_value=value, default_type=kind)
        db.commit_session("own default")


@pytest.mark.parametrize("own_default", [False, True])
def test_a_second_run_changes_nothing(v90, tmp_path, own_default) -> None:
    """Also with defaults of the user's own: the second run finds no DC part in the system default any more, so it must keep the
    network default that the first run made of it.  So do the default and the values of ``n_1_solve_method``."""
    path = copy_db(v90, tmp_path / "db.sqlite")
    if own_default:
        _own_default(path)
    _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        _add(db, "solve", "s1", METHOD, "A", "violated_constraints")
        if own_default:
            pdef = db.get_item("parameter_definition", entity_class_name="solve", name=METHOD)
            value, kind = to_database("all_constraints")
            db.update_parameter_definition(id=pdef["id"], default_value=value, default_type=kind)
        db.commit_session("n_1_solve_method")
    once = snapshot(path)
    restamp_file(path, 90)
    migrate(path)
    assert diff(once, snapshot(path)) == []


def test_a_default_with_the_dc_part_is_split_too(v90, tmp_path) -> None:
    """A default of the user's own: a solve without a value left DC power flow out, and s3, whose own values kept it,
    did not."""
    path = copy_db(v90, tmp_path / "db.sqlite")
    _own_default(path)
    _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        defaults = {name: db.get_item("parameter_definition", entity_class_name="solve", name=name)["parsed_value"]
                    for name in (SYSTEM, NETWORK)}
        assert defaults == {SYSTEM: "none", NETWORK: "dc_power_flow"}
        assert _values(db, "solve", NETWORK) == {**_NETWORK_AFTER, ("s3", "A"): "none", ("s3", "B"): "none"}


def test_a_value_that_is_no_choice_stays(v90, tmp_path) -> None:
    """A map on ``reduce_system_detail_method`` (its value list detached, no choice at all) is left as it is."""
    path = copy_db(v90, tmp_path / "db.sqlite")
    value = Map(["p2020"], ["dc_power_flow"], index_name="period")
    with open_database_mapping(url_of(path)) as db:
        for pv in db.find_parameter_values(entity_class_name="solve", parameter_definition_name=SYSTEM):
            db.remove_parameter_value(id=pv["id"])
        pdef = db.get_item("parameter_definition", entity_class_name="solve", name=SYSTEM)
        db.update_parameter_definition(id=pdef["id"], default_value=None, default_type=None)
        db.commit_session("no values")
        db.update_parameter_definition(id=pdef["id"], parameter_value_list_name=None, parameter_type_list=("str", "1d_map"))
        _add(db, "solve", "s1", SYSTEM, "A", value)
        _add(db, "solve", "s1", SYSTEM, "B", "dc_power_flow")
        db.commit_session("a map")
    _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        assert _values(db, "solve", SYSTEM) == {("s1", "A"): value, ("s1", "B"): "none"}
        assert _values(db, "solve", NETWORK) == {("s1", "A"): "none", ("s1", "B"): "dc_power_flow"}


def test_without_transfer_physics_the_dc_part_goes(tmp_path_factory, tmp_path) -> None:
    path = copy_db(at_version(tmp_path_factory, 90), tmp_path / "db.sqlite")
    with open_database_mapping(url_of(path)) as db:
        remove_from_new(db, ["transfer_physics"])
        # remove_from_new knows the choices of now; a release of version 90 left out the whole list.
        db.remove_item("parameter_value_list", db.get_item("parameter_value_list", name="transfer_methods_group")["id"])
        db.commit_session("no transfer physics")
    with open_database_mapping(url_of(path)) as db:
        _solve_rows(db)
        db.commit_session("v90 test data")
    printed = _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        assert _values(db, "solve", SYSTEM) == _SYSTEM_AFTER
        assert not db.get_item("parameter_definition", entity_class_name="solve", name=NETWORK)
        assert not db.get_item("parameter_definition", entity_class_name="solve", name=METHOD)
        for name in ("reduce_network_detail_methods", "n_1_solve_methods", "transfer_methods_group"):
            assert not db.get_item("parameter_value_list", name=name), name
    lines = printed.splitlines()
    assert ("v91: the dc_power_flow part of reduce_system_detail_method is gone (this database has no transfer physics, "
            "so it left nothing out):") in lines
    assert [line for line in lines if line.startswith("  solve ")] == [
        f"  solve s1 [A]: {FULL}_dc_power_flow", "  solve s2 [A]: dc_power_flow", "  solve s4 [A]: dc_power_flow",
        "  solve s5 [A]: dc_power_flow"]
