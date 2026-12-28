"""Repair of the schema gaps that the example databases of FlexTool v3.41.0 - v4.1.1 carry.

The example and how-to databases shipped in those releases (the canonical JSONs and ``templates/examples.sqlite``)
were stamped past the steps that should have added some schema entries (v29 ``transfer_methods_group``, v56 the
``none`` members, their defaults and the ``yes_no`` list), so the migration never adds them.  (The v44
``solve.timeline_hole_multiplier`` they also lacked and ``unit__inputNode.is_non_synchronous`` are removed in
v87.)  A user database copied from one keeps the gaps: ``ramp_method`` / ``profile_method``
``none`` is refused as not in its list, and ``group.transfer_method`` takes any text.  :func:`repair_early_examples`
adds exactly the entries of the tables below where they are missing and nothing else: no generic schema copy.

Retirement: delete this module, its call in ``v87._migrate_v87_schema_batch`` and
``tests/update_flextool/test_repair_early_examples.py`` (with its ``data/early_examples`` seeds) when FlexTool stops
migrating databases of a data version below 87.  A database at 87 or later has these entries already (there is no
such migration floor yet: migration from any past version must work).
"""
from __future__ import annotations

from spinedb_api import from_database, to_database

from flextool.update_flextool.db_migration.common import (
    _append_list_members,
    _pdef_or_none,
    _renamed_later_members,
    write_former_default,
)

#: ``{value list: members}`` appended to an existing list that lacks them.
MEMBERS: dict[str, tuple[str, ...]] = {
    "transfer_methods_group": ("use_connection_transfer_methods", "no_losses_no_variable_cost", "regular",
                               "exclusive_mip", "variable_cost_only", "dc_power_flow_with_angles"),
    "profile_methods": ("none",),
    "ramp_methods": ("none",),
}
#: ``{(class, definition): value list}`` attached to a definition without a list, when every value it has is a member.
LISTS: dict[tuple[str, str], str] = {
    ("group", "transfer_method"): "transfer_methods_group",
    ("unit__outputNode", "is_non_synchronous"): "yes_no",
}
#: ``{(class, definition): default}`` set on a definition whose default is empty.
DEFAULTS: dict[tuple[str, str], str] = {
    ("unit__inputNode", "ramp_method"): "none",
    ("unit__outputNode", "ramp_method"): "none",
    ("connection__profile", "profile_method"): "none",
    ("storage__profile", "profile_method"): "none",
    ("unit__node__profile", "profile_method"): "upper_limit",
    ("group", "transfer_method"): "use_connection_transfer_methods",
    ("unit__outputNode", "is_non_synchronous"): "no",
}
#: ``{(class, definition): value}``: what a run read without a default, where that is not the value of :data:`DEFAULTS`:
#: a profile link of a unit had no limit (FlexTool 4.0 to 4.7).  Written where a scenario relied on it.
UNSET: dict[tuple[str, str], str] = {("unit__node__profile", "profile_method"): "none"}


def _members(db, list_name: str) -> set:
    return {lv["parsed_value"] for lv in db.find_list_values(parameter_value_list_name=list_name)}


def _attach_list(db, pdef, list_name: str) -> None:
    """Attach *list_name* to *pdef* when every value of it (and its default) is a member or null.  spinedb_api refuses
    a list change on a definition with values, so they are removed and written back unchanged around it (one
    commit)."""
    members = _members(db, list_name)
    values = list(db.find_parameter_values(entity_class_name=pdef["entity_class_name"],
                                           parameter_definition_name=pdef["name"]))
    default = from_database(pdef["default_value"], pdef["default_type"])
    held = [default, *(pv["parsed_value"] for pv in values)]
    if any(value is not None and value not in members for value in held):
        return
    saved = [(pv["entity_byname"], pv["alternative_name"], pv["value"], pv["type"]) for pv in values]
    for pv in values:
        db.remove_item("parameter_value", pv["id"])
    db.update_parameter_definition(id=pdef["id"], parameter_value_list_name=list_name)
    for byname, alternative, value, value_type in saved:
        db.add_parameter_value(entity_class_name=pdef["entity_class_name"], entity_byname=byname,
                    parameter_definition_name=pdef["name"], alternative_name=alternative, value=value,
                    type=value_type)


def repair_early_examples(db) -> None:
    """Add the entries of :data:`MEMBERS`, :data:`LISTS` and :data:`DEFAULTS` that *db* lacks (the caller commits).
    Idempotent."""
    for list_name, members in MEMBERS.items():
        if db.get_item("parameter_value_list", name=list_name):
            rows = _renamed_later_members(db, [(list_name, member) for member in members])
            _append_list_members(db, list_name, [member for _list, member in rows])
    for (cls, name), list_name in LISTS.items():
        pdef = _pdef_or_none(db, cls, name)
        if pdef is not None and pdef["parameter_value_list_name"] is None \
                and db.get_item("parameter_value_list", name=list_name):
            _attach_list(db, pdef, list_name)
    for (cls, name), default in DEFAULTS.items():  # an empty one read as this value, but for UNSET
        pdef = _pdef_or_none(db, cls, name)
        if pdef is None or from_database(pdef["default_value"], pdef["default_type"]) is not None:
            continue
        list_name = pdef["parameter_value_list_name"]
        if list_name is not None and default not in _members(db, list_name):
            continue
        if (cls, name) in UNSET:
            where = write_former_default(db, cls, name, UNSET[(cls, name)], 87)
            if where:
                print(f"v87: the empty default {name} of {cls} is now {default}; {UNSET[(cls, name)]} written where a "
                      f"scenario relied on the empty one (results unchanged): {where}")
        val, typ = to_database(default)
        db.update_parameter_definition(id=pdef["id"], default_value=val, default_type=typ)
