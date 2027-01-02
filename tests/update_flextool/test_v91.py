"""Data version 91, all in one module: the empty database of version 90 that the tests copy takes 20 s to make, on every system.

* ``group.candidate_precapacity_to_avoid_big_m``, which the model never used, goes with its values (group g: 0.1 in alternative A, a null in B; group h nothing).
* ``capacity_integrality_method``, ``large_failure_method`` (its default is the requirement of earlier versions, so the values of a plant of several units
  with a ``large_failure_ratio`` stay and nothing is said of it) and ``fixed_flow_share`` are new, without a value.
* DC power flow without outages is ``dc_power_flow_n_0``, and a solve leaves it out with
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

A database that lacks a part of the schema: its user deleted a definition, a value list or a class that the model does not use, or put the database together from
the classes that it needs (``test_large_database_migration`` has one).  Version 88 marks every extension installed all the same, so the list of extensions does not
tell what is missing.  After the upgrade, what version 91 adds is there where its class is, on its value list and in its parameter group; what was deleted stays away;
and the rest is as in the upgrade of the whole database.

Every parameter and value list of version 91 goes through an Excel workbook, and a workbook of version 90 (FlexTool 4.8.2 to 4.8.4) imports with the values of version 91.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import openpyxl
import pytest
from spinedb_api import Map, to_database
from spinedb_api.exception import NothingToCommit

from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.process_inputs import detect_excel_format, workbook_import
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.extensions import remove_from_new
from tests._support.older_workbook import as_workbook_of
from tests.db_utils import db_of_workbook, new_db, plain, stored_values
from tests.update_flextool._rerun import at_version, copy_db, diff, migrate, restamp_file, snapshot, url_of, version_of

INTEGRALITY, PRECAPACITY = "capacity_integrality_method", "candidate_precapacity_to_avoid_big_m"
LINK, RATIO = "reserve__upDown__unit__node", "large_failure_ratio"
PLANT = {("unit", ("gas",), "virtual_unitsize"): 100.0, ("unit", ("gas",), "existing"): 3.0, (LINK, ("rs", "up", "gas", "n"), RATIO): 1.0,
         ("reserve__upDown__group", ("rs", "up", "pool"), "reserve_method"): "large_failure_only"}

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


def _add(db, cls: str, entity: "str | tuple[str, ...]", name: str, alternative: str, value) -> None:
    raw, kind = to_database(value)
    db.add_parameter_value(entity_class_name=cls, entity_byname=(entity,) if isinstance(entity, str) else entity, parameter_definition_name=name,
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
        for cls, byname in [("group", ("g",)), ("group", ("h",)), ("reserve", ("rs",)), ("upDown", ("up",)), ("group", ("pool",)), ("node", ("n",)), ("unit", ("gas",)),
                            *dict.fromkeys((cls, byname) for cls, byname, _name in PLANT if len(byname) > 1)]:
            if not db.get_item("entity", entity_class_name=cls, entity_byname=byname):
                db.add_entity(entity_class_name=cls, entity_byname=byname)
        _add(db, "group", "g", "transfer_method", "A", "dc_power_flow_with_angles")
        _add(db, "group", "g", "transfer_method", "B", "regular")
        _add(db, "group", "g", PRECAPACITY, "A", 0.1)
        _add(db, "group", "g", PRECAPACITY, "B", None)
        for (cls, byname, name), value in PLANT.items():
            _add(db, cls, byname, name, "A", value)
        db.commit_session("v90 test data")
    assert version_of(path) == 90
    return path


def _upgrade(path: Path) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        migrate_database(url_of(path), backup=False)
    return out.getvalue()


@pytest.fixture(scope="module")
def upgraded(v90, tmp_path_factory) -> tuple[Path, str]:
    """The database of the module text after the upgrade, only to read, and what the upgrade printed."""
    path = copy_db(v90, tmp_path_factory.mktemp("v91u") / "v91.sqlite")
    printed = _upgrade(path)
    assert version_of(path) == 91
    return path, printed


def _definition(db, cls: str, name: str):
    return db.get_item("parameter_definition", entity_class_name=cls, name=name)


def _values(db, cls: str, name: str) -> dict:
    return {(pv["entity_byname"][0], pv["alternative_name"]): pv["parsed_value"]
            for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name)}


def _members(db, name: str) -> list:
    return [lv["parsed_value"] for lv in sorted(db.get_items("list_value", parameter_value_list_name=name),
                                                key=lambda lv: lv["index"])]


def test_whole_lines_are_a_choice_and_the_unused_parameter_goes(upgraded) -> None:
    path, printed = upgraded
    assert [line for line in printed.splitlines() if line.startswith("  group ")] == ["  group g [A]", "  group g [B]"]
    with open_database_mapping(url_of(path)) as db:
        assert not _definition(db, "group", PRECAPACITY)
        new = _definition(db, "connection", INTEGRALITY)
        assert (new["parsed_value"], new["parameter_value_list_name"], new["parameter_group_name"]) == ("linear", "capacity_integrality_methods", "investment")
        assert _members(db, "capacity_integrality_methods") == ["linear", "integer"]
        assert _values(db, "connection", INTEGRALITY) == {}
        assert f"`{INTEGRALITY}` `integer`" in _definition(db, "connection", "virtual_unitsize")["description"]
        assert INTEGRALITY not in _definition(db, "unit", "virtual_unitsize")["description"]


def test_a_plant_of_several_units_keeps_its_requirement(upgraded) -> None:
    path, printed = upgraded
    assert "gas" not in printed
    with open_database_mapping(url_of(path)) as db:
        kept = {(pv["entity_class_name"], pv["entity_byname"], pv["parameter_definition_name"]): pv["parsed_value"] for pv in db.find_parameter_values()
                if pv["entity_byname"][-1] in ("gas", "n", "pool")}
        assert kept == PLANT
        for cls in ("unit", "storage", "connection"):
            assert _definition(db, cls, "large_failure_method")["parsed_value"] == "whole_flow"
        assert "`large_failure_method` of the unit" in _definition(db, LINK, RATIO)["description"]


def test_the_shares_of_the_flows_are_constants_without_a_default(upgraded) -> None:
    with open_database_mapping(url_of(upgraded[0])) as db:
        for cls in ("unit__outputNode", "unit__inputNode"):
            new = _definition(db, cls, "fixed_flow_share")
            assert (new["parsed_value"], new["parameter_type_list"], new["parameter_group_name"]) == (None, ("float",), "basics")
            assert db.find_parameter_values(entity_class_name=cls, parameter_definition_name="fixed_flow_share") == []


def test_the_upgrade_keeps_what_each_scenario_leaves_out(upgraded) -> None:
    path, printed = upgraded
    with open_database_mapping(url_of(path)) as db:
        assert _values(db, "group", "transfer_method") == {("g", "A"): "dc_power_flow_n_0", ("g", "B"): "regular"}
        assert _values(db, "solve", SYSTEM) == _SYSTEM_AFTER
        assert _values(db, "solve", NETWORK) == _NETWORK_AFTER
        assert _members(db, "transfer_methods_group") == _TRANSFER_LIST_AFTER
        assert _members(db, "reduce_network_detail_methods") == ["none", "whole_units", "n_1", "whole_units_n_1", "dc_power_flow", "whole_units_dc_power_flow"]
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
    network default that the first run made of it.  So do the default and the values of ``n_1_solve_method``, and a value of the other new parameters."""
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
        db.add_entity(entity_class_name="connection", name="link")
        _add(db, "connection", "link", INTEGRALITY, "A", "integer")
        db.commit_session("values of version 91")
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
        remove_from_new(db, ["transfer_physics", "complex_investments"])
        db.commit_session("no transfer physics")
    with open_database_mapping(url_of(path)) as db:
        _solve_rows(db)
        db.commit_session("v90 test data")
    printed = _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        assert _values(db, "solve", SYSTEM) == _SYSTEM_AFTER
        assert not db.get_item("parameter_definition", entity_class_name="solve", name=NETWORK)
        assert not db.get_item("parameter_definition", entity_class_name="solve", name=METHOD)
        assert _definition(db, "connection", INTEGRALITY)["parsed_value"] == "linear" and not _definition(db, "group", PRECAPACITY)
        for name in ("reduce_network_detail_methods", "n_1_solve_methods", "transfer_methods_group"):
            assert not db.get_item("parameter_value_list", name=name), name
    lines = printed.splitlines()
    assert ("v91: the dc_power_flow part of reduce_system_detail_method is gone (this database has no transfer physics, "
            "so it left nothing out):") in lines
    assert [line for line in lines if line.startswith("  solve ")] == [
        f"  solve s1 [A]: {FULL}_dc_power_flow", "  solve s2 [A]: dc_power_flow", "  solve s4 [A]: dc_power_flow",
        "  solve s5 [A]: dc_power_flow"]


# -- a database without a part of the schema

YES_NO = ["yes", "no"]
#: ``{(class, name): (default, value list, members, parameter group, extension)}`` of what version 91 adds.
ADDED = {
    ("group", "n_1_monitored_lines"): ("no", "yes_no", YES_NO, "network", "transfer_physics"),
    ("group", "penalty_n_1_overload"): (5000.0, None, None, "network", "transfer_physics"),
    ("connection", "post_outage_rating_ratio"): (1.0, None, None, "network", "transfer_physics"),
    ("group", "n_1_outage_method"): ("lines_and_plants", "n_1_outage_methods", ["lines_and_plants", "lines"], "network", "transfer_physics"),
    ("connection", "capacity_integrality_method"): (
        "linear", "capacity_integrality_methods", ["linear", "integer"], "investment", None),
    ("unit", "large_failure_method"): (
        "whole_flow", "large_failure_methods_unit",
        ["whole_flow", "full_subunit_always", "full_subunit_when_online", "equal_subunit_share", "exact_subunit"], "reserve", "reserves"),
    ("storage", "large_failure_method"): (
        "whole_flow", "large_failure_methods_storage", ["whole_flow", "full_subunit_always", "equal_subunit_share"], "reserve", "reserves"),
    ("connection", "large_failure_method"): (
        "whole_flow", "large_failure_methods_connection", ["whole_flow", "equal_circuit_share"], "network", None),
    ("solve", "reduce_network_detail_method"): (
        "none", "reduce_network_detail_methods", ["none", "whole_units", "n_1", "whole_units_n_1", "dc_power_flow", "whole_units_dc_power_flow"], "solve_advanced", "transfer_physics"),
    ("solve", "n_1_solve_method"): (
        "automatic", "n_1_solve_methods", ["automatic", "all_constraints", "violated_constraints"], "solve_advanced", "transfer_physics"),
}
TRANSFER, TRANSFER_LIST = ("group", "transfer_method"), "transfer_methods_group"


def _without_definition(cls: str, name: str):
    return lambda db: db.remove_item("parameter_definition", db.item(db.mapped_table("parameter_definition"), entity_class_name=cls, name=name)["id"])


def _without_class(name: str):
    return lambda db: db.remove_item("entity_class", db.item(db.mapped_table("entity_class"), name=name)["id"])


def _without_list(name: str):
    """The value list deleted, and the definitions that used it left without one."""
    def delete(db) -> None:
        for pdef in db.get_items("parameter_definition"):
            if pdef["parameter_value_list_name"] == name:
                db.update_parameter_definition(id=pdef["id"], parameter_value_list_name=None)
        db.remove_item("parameter_value_list", db.item(db.mapped_table("parameter_value_list"), name=name)["id"])
    return delete


def _without_groups(db) -> None:
    for pdef in db.get_items("parameter_definition"):
        db.update_parameter_definition(id=pdef["id"], parameter_group_name=None)
    for group in db.get_items("parameter_group"):
        db.remove_item("parameter_group", group["id"])


DELETED = {
    "nothing": lambda db: None,
    "group.transfer_method": _without_definition(*TRANSFER),
    "connection.reactance": _without_definition("connection", "reactance"),
    "connection.virtual_unitsize": _without_definition("connection", "virtual_unitsize"),
    "class group": _without_class("group"),
    "class connection": _without_class("connection"),
    "class solve": _without_class("solve"),
    "class reserve": _without_class("reserve"),
    "list transfer_methods_group": _without_list(TRANSFER_LIST),
    "list yes_no": _without_list("yes_no"),
    "parameter groups": _without_groups,
}


#: Parts that version 91 handles as another one, which every run deletes.
_ALIKE = ("connection.reactance", "class reserve", "list yes_no")


def _after_a_change(tmp_path_factory, tmp_path, version: int, change) -> dict:
    """The database of data version *version* after *change* ``(db)``, upgraded: its classes, definitions ``{(class, name):
    (default, list, group)}`` and value lists."""
    path = copy_db(at_version(tmp_path_factory, version), tmp_path / "partial.sqlite")
    assert version_of(path) == version
    with open_database_mapping(url_of(path)) as db:
        change(db)
        with contextlib.suppress(NothingToCommit):
            db.commit_session("a part of the schema deleted")
    migrate(path)
    assert version_of(path) == 91
    with open_database_mapping(url_of(path)) as db:
        lists: dict[str, list] = {v["name"]: [] for v in db.get_items("parameter_value_list")}
        for item in sorted(db.get_items("list_value"), key=lambda x: x["index"]):
            lists[item["parameter_value_list_name"]].append(item["parsed_value"])
        return {"classes": {c["name"] for c in db.get_items("entity_class")}, "lists": lists,
                "definitions": {(d["entity_class_name"], d["name"]): (d["parsed_value"], d["parameter_value_list_name"], d["parameter_group_name"])
                                for d in db.get_items("parameter_definition")}}


def _check_added(got: dict, extensions: "set[str] | None" = None) -> None:
    """Every row of :data:`ADDED` whose class is there, and only those; *extensions*: the installed ones (None: all)."""
    for key, (default, value_list, members, group, extension) in ADDED.items():
        if key[0] in got["classes"] and (extension is None or extensions is None or extension in extensions):
            assert got["definitions"][key] == (default, value_list, group), key
            if value_list is not None:
                assert sorted(got["lists"][value_list]) == sorted(members), key
        else:
            assert key not in got["definitions"], key


@pytest.mark.parametrize(("version", "deleted"), [
    *((90, deleted) for deleted in DELETED if deleted not in _ALIKE), *(pytest.param(90, deleted, marks=pytest.mark.nightly_heavy) for deleted in _ALIKE),
    *(pytest.param(version, deleted, marks=pytest.mark.nightly_heavy) for version, parts in (
        (56, ("nothing", "group.transfer_method", "list transfer_methods_group", "list yes_no")), (84, DELETED)) for deleted in parts)])
def test_a_database_without_a_part_of_the_schema_is_upgraded(tmp_path_factory, tmp_path, version, deleted) -> None:
    got = _after_a_change(tmp_path_factory, tmp_path, version, DELETED[deleted])
    _check_added(got)
    kind, _, name = deleted.rpartition(" ")
    if kind == "class":
        assert name not in got["classes"]
    elif "." in deleted:
        assert tuple(deleted.split(".")) not in got["definitions"]
    if TRANSFER_LIST in got["lists"]:
        members = got["lists"][TRANSFER_LIST]
        assert {"dc_power_flow_n_0", "dc_power_flow_n_1"} <= set(members) and "dc_power_flow_with_angles" not in members


@pytest.mark.parametrize("version", [pytest.param(88, marks=pytest.mark.nightly_heavy), 90])
@pytest.mark.parametrize("removed", [{"transfer_physics"}, {"complex_solves"}, {"reserves"}, {"transfer_physics", "complex_solves", "reserves"}],
                         ids=lambda names: "_".join(sorted(names)))
def test_a_database_without_an_extension_does_not_get_its_parts(tmp_path_factory, tmp_path, version, removed) -> None:
    """The extensions that version 91 changes; also when the user deleted ``group.transfer_method`` of a database without the others."""
    def change(db) -> None:
        remove_from_new(db, removed)
        if "transfer_physics" not in removed:
            _without_definition(*TRANSFER)(db)
    got = _after_a_change(tmp_path_factory, tmp_path, version, change)
    _check_added(got, {"transfer_physics", "reserves"} - removed)
    assert TRANSFER not in got["definitions"]
    if "transfer_physics" in removed:
        assert not {"reduce_network_detail_methods", "n_1_solve_methods"} & set(got["lists"])


# -- workbooks

def _map(name: str, values: dict) -> Map:
    return Map(list(values), list(values.values()), index_name=name)


#: ``{(class, parameter): the members of its value list}``: the choices that version 91 adds or changes.
CHOICES = {
    ("connection", "capacity_integrality_method"): ["linear", "integer"],
    ("connection", "large_failure_method"): ["whole_flow", "equal_circuit_share"],
    ("group", "n_1_monitored_lines"): ["yes", "no"],
    ("group", "n_1_outage_method"): ["lines_and_plants", "lines"],
    ("group", "transfer_method"): ["use_connection_transfer_methods", "no_losses_no_variable_cost", "regular", "exclusive_mip", "variable_cost_only",
                                   "dc_power_flow_n_0", "unidirectional", "dc_power_flow_n_1"],
    ("solve", "n_1_solve_method"): ["automatic", "all_constraints", "violated_constraints"],
    ("solve", "reduce_network_detail_method"): ["none", "whole_units", "n_1", "whole_units_n_1", "dc_power_flow", "whole_units_dc_power_flow"],
    ("solve", "reduce_system_detail_method"): ["none", "reserves", "inertia", "non_synchronous", "inertia_non_synchronous",
                                               "reserves_inertia_non_synchronous"],
    ("storage", "large_failure_method"): ["whole_flow", "full_subunit_always", "equal_subunit_share"],
    ("unit", "large_failure_method"): ["whole_flow", "full_subunit_always", "full_subunit_when_online", "equal_subunit_share", "exact_subunit"],
}
_TIME = _map("time", {"t1": 1.2, "t2": 1.0, "t10": 1.35})
#: The numbers, one alternative each: a constant, a map over periods (with an empty entry), over time and over both.
NUMBERS = {
    ("group", "penalty_n_1_overload"): [700.0, _map("period", {"p2030": 900.0, "p2025": None}), None],
    ("connection", "post_outage_rating_ratio"): [
        1.2, _map("period", {"p2030": 1.1, "p2025": 1.3}), _TIME, _map("period", {"p2025": _TIME, "p2030": _map("time", {"t1": 1.5, "t2": None})}), None],
}
#: Where each parameter of version 91 stands: the sheets of a workbook with the values above.
SHEETS = {
    **{key: {f"{key[0]}_c"} for key in CHOICES if key[0] != "solve"}, **{key: {"solve"} for key in CHOICES if key[0] == "solve"},
    ("group", "penalty_n_1_overload"): {"group_c", "group_p"},
    ("connection", "post_outage_rating_ratio"): {"connection_c", "connection_p", "connection_t", "connection_s"},
}
#: The shares of the flows of one unit.
SHARES = {("unit__outputNode", ("U", "A")): 0.6, ("unit__outputNode", ("U", "B")): 0.4, ("unit__inputNode", ("U", "C")): 1.0}


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> tuple[str, dict]:
    """A database with an entity ``x`` per class and the value ``i`` of each parameter in alternative ``a<i>``, and those values;
    and the unit ``U`` with its shares in ``a0``."""
    expected = {(cls, ("x",), name, f"a{i}"): value for (cls, name), values in {**{k: [*v, None] for k, v in CHOICES.items()}, **NUMBERS}.items()
                for i, value in enumerate(values)}
    expected |= {(*arc, "fixed_flow_share", "a0"): share for arc, share in SHARES.items()}
    alternatives = sorted({alternative for *_rest, alternative in expected})
    path = tmp_path_factory.mktemp("v91w") / "source.sqlite"
    url = new_db(path, alternatives=alternatives, entities=[
        *([cls, "x", None] for cls in sorted({cls for cls, _name in SHEETS})), ["unit", "U", None], *(["node", n, None] for n in "ABC"), *([*arc, None] for arc in SHARES)])
    with open_database_mapping(url) as db:
        for (cls, byname, name, alternative), value in expected.items():
            _add(db, cls, byname, name, alternative, value)
        db.commit_session("the values of version 91")
    return url, {key: plain(value) for key, value in expected.items()}


def _given(url: str) -> dict:
    return {key: plain(value) for key, value in stored_values(url).items() if key[1] == ("x",) or key[2] == "fixed_flow_share"}


def _parameters(book) -> dict[tuple[str, str], set[str]]:
    """``{(class, parameter): sheets}`` of the columns of the workbook: a sheet of a class is ``<class>`` or ``<class>_<kind>``.  The names stand in the
    row with the label ``parameter``, or in a label ``parameter: <name> | data type: ...`` of a sheet of one parameter with time steps."""
    found: dict[tuple[str, str], set[str]] = {}
    for ws in book.worksheets:
        cls = ws.title[:-2] if ws.title[-2:] in ("_c", "_p", "_t", "_s") else ws.title
        for row in ws.iter_rows(max_row=8, values_only=True):
            cells = [str(cell) for cell in row if cell is not None]
            names = cells if "parameter" in cells else [c.removeprefix("parameter: ").split(" | ")[0] for c in cells if c.startswith("parameter: ")]
            for name in names:
                found.setdefault((cls, name), set()).add(ws.title)
    return found


@pytest.mark.parametrize("compact", [False, True], ids=["full", "compact"])
def test_the_parameters_of_version_91_go_through_a_workbook(source, tmp_path: Path, compact: bool) -> None:
    url, expected = source
    xlsx = tmp_path / "book.xlsx"
    export_to_excel(url, str(xlsx), omit_empty_columns=compact, omit_empty_sheets=compact, units_row=True, verbose=False)
    assert _given(db_of_workbook(xlsx, tmp_path / "back.sqlite")) == expected

    book = openpyxl.load_workbook(xlsx)
    columns = _parameters(book)
    assert {key: columns.get(key, set()) for key in SHEETS} == SHEETS
    assert PRECAPACITY not in {name for _cls, name in columns}
    listed = {cell for row in book["navigate"].iter_rows(values_only=True) for cell in row}
    assert set().union(*SHEETS.values()) <= listed


def test_the_shipped_schema_has_these_choices(source) -> None:
    """The choices above are all choices of the schema, in the order of the drop-down of a cell."""
    with open_database_mapping(source[0]) as db:
        for (cls, name), members in CHOICES.items():
            definition = db.get_item("parameter_definition", entity_class_name=cls, name=name)
            items = db.get_items("list_value", parameter_value_list_name=definition["parameter_value_list_name"])
            assert [item["parsed_value"] for item in sorted(items, key=lambda item: item["index"])] == members, (cls, name)


#: The values at version 90, one letter per alternative.
BEFORE = {
    ("group", "x", "transfer_method"): {"A": "dc_power_flow_with_angles", "B": "regular", "C": None},
    ("group", "x", PRECAPACITY): {"A": 0.1},
    ("group", "x", "base_MVA"): {"A": 100.0},
    ("solve", "x", "reduce_system_detail_method"): {"A": FULL + "_dc_power_flow", "B": "inertia", "C": None},
    ("solve", "y", "reduce_system_detail_method"): {"A": "dc_power_flow"},
    ("solve", "z", "reduce_system_detail_method"): {"A": "reserves", "B": "none"},
}
AFTER = {
    ("group", "x", "transfer_method"): {"A": "dc_power_flow_n_0", "B": "regular", "C": None},
    ("group", "x", "base_MVA"): {"A": 100.0},
    ("solve", "x", "reduce_system_detail_method"): {"A": FULL, "B": "inertia", "C": None},
    ("solve", "x", "reduce_network_detail_method"): {"A": "dc_power_flow", "B": "none", "C": None},
    ("solve", "y", "reduce_system_detail_method"): {"A": "none"},
    ("solve", "y", "reduce_network_detail_method"): {"A": "dc_power_flow"},
    ("solve", "z", "reduce_system_detail_method"): {"A": "reserves", "B": "none"},
}


def _flat(values: dict) -> dict:
    return {(cls, (entity,), name, alternative): value for (cls, entity, name), by_alternative in values.items() for alternative, value in by_alternative.items()}


def test_a_workbook_of_version_90_gets_the_values_of_version_91(tmp_path_factory, tmp_path: Path, monkeypatch) -> None:
    """With the sheets and columns that the model needs, as the window writes it; its import is the way of "Update to current version", but for the empty
    database of version 90, which is there already (``test_extension_workbooks`` has the import make its own).

    The export refuses a database of version 90: this one has the schema and the values of 90 and says that it is current, and its workbook gets the version
    90 afterwards."""
    def prepared(plan, db_path) -> None:
        assert (plan.template, plan.pre_migrate_to) == ("schemas/pre_v26/flextool_template_v25.json", 90)
        copy_db(at_version(tmp_path_factory, 90), db_path)
    monkeypatch.setattr(workbook_import, "prepare_import_database", prepared)
    path = copy_db(at_version(tmp_path_factory, 90), tmp_path / "v90.sqlite")
    with open_database_mapping(url_of(path)) as db:
        for alternative in "ABC":
            db.add_alternative(name=alternative)
        for cls, entity in sorted({(cls, entity) for cls, entity, _name in BEFORE}):
            db.add_entity(entity_class_name=cls, name=entity)
        for (cls, (entity,), name, alternative), value in _flat(BEFORE).items():
            _add(db, cls, entity, name, alternative, value)
        db.commit_session("a model of version 90")
    restamp_file(path, FLEXTOOL_DB_VERSION)
    export_to_excel(url_of(path), str(tmp_path / "stamped.xlsx"), omit_empty_columns=True, omit_empty_sheets=True, verbose=False)
    xlsx, target = as_workbook_of(90, tmp_path / "stamped.xlsx", tmp_path / "v90.xlsx"), tmp_path / "current.sqlite"
    assert detect_excel_format(xlsx).version == 90
    book = openpyxl.load_workbook(xlsx)
    assert {("group", PRECAPACITY), ("solve", SYSTEM)} <= set(_parameters(book)) and ("solve", NETWORK) not in _parameters(book)
    workbook_import.import_workbook(xlsx, target)
    values = {key: value for key, value in stored_values(url_of(target)).items() if key[1] in {("x",), ("y",), ("z",)}}
    assert values == _flat(AFTER)
