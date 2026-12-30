"""Data version 91 upgrades a database that lacks a part of the schema that the step touches.

Such a database is one whose user deleted a definition, a value list or a class that the model does not use, or put the
database together from the classes that it needs (``test_large_database_migration`` has one).  Version 88 marks every extension
installed all the same, so the list of extensions does not tell what is missing.  The databases are those of FlexTool at data
versions 56, 84 and 90, each with one part deleted.

After the upgrade: what version 91 adds is there where its class is, on its value list and in its parameter group; what was deleted
stays away; and the rest is as in the upgrade of the whole database.
"""
from __future__ import annotations

import contextlib

import pytest
from spinedb_api.exception import NothingToCommit

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.extensions import remove_from_new
from tests.update_flextool._rerun import at_version, copy_db, migrate, url_of, version_of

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


def _upgraded(tmp_path_factory, tmp_path, version: int, change) -> dict:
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
    *((56, deleted) for deleted in ("nothing", "group.transfer_method", "list transfer_methods_group", "list yes_no")),
    *((version, deleted) for version in (84, 90) for deleted in DELETED)])
def test_a_database_without_a_part_of_the_schema_is_upgraded(tmp_path_factory, tmp_path, version, deleted) -> None:
    got = _upgraded(tmp_path_factory, tmp_path, version, DELETED[deleted])
    _check_added(got)
    kind, _, name = deleted.rpartition(" ")
    if kind == "class":
        assert name not in got["classes"]
    elif "." in deleted:
        assert tuple(deleted.split(".")) not in got["definitions"]
    if TRANSFER_LIST in got["lists"]:
        members = got["lists"][TRANSFER_LIST]
        assert {"dc_power_flow_n_0", "dc_power_flow_n_1"} <= set(members) and "dc_power_flow_with_angles" not in members


@pytest.mark.parametrize("version", [88, 90])
@pytest.mark.parametrize("removed", [{"transfer_physics"}, {"complex_solves"}, {"reserves"}, {"transfer_physics", "complex_solves", "reserves"}],
                         ids=lambda names: "_".join(sorted(names)))
def test_a_database_without_an_extension_does_not_get_its_parts(tmp_path_factory, tmp_path, version, removed) -> None:
    """The extensions that version 91 changes; also when the user deleted ``group.transfer_method`` of a database without the others."""
    def change(db) -> None:
        remove_from_new(db, removed)
        if "transfer_physics" not in removed:
            _without_definition(*TRANSFER)(db)
    got = _upgraded(tmp_path_factory, tmp_path, version, change)
    _check_added(got, {"transfer_physics", "reserves"} - removed)
    assert TRANSFER not in got["definitions"]
    if "transfer_physics" in removed:
        assert not {"reduce_network_detail_methods", "n_1_solve_methods"} & set(got["lists"])
