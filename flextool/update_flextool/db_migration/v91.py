"""Data version 91 (FlexTool 4.9.0): the DC power flow of a group is called N-0, N-1 security is new, and leaving the
network detail out of a solve is a parameter of the extension *transfer physics*, as is the way a solve finds the outages that
matter.

``group.transfer_method`` *dc_power_flow_with_angles* is *dc_power_flow_n_0* (:data:`V91_TRANSFER_CHOICES`), the same
model.  New is *dc_power_flow_n_1* (:data:`V91_TRANSFER_NEW`), with the parameters of :data:`V91_DEFINITIONS` and
``solve.n_1_solve_method`` (:data:`V91_N_1_SOLVE_METHODS`).

The ``dc_power_flow`` part of ``solve.reduce_system_detail_method`` (extension *complex solves*) is the new
``solve.reduce_network_detail_method`` (extension *transfer physics*), see :func:`_v91_network_detail`.  Every scenario
leaves out what it left out before.  A database without *transfer physics* has no DC power flow to leave out: there the part
is dropped, and a printed line names the solve.

New are ``unit.``, ``storage.`` and ``connection.large_failure_method`` (:data:`V91_FAILURE_METHODS`, extension *reserves*): how much of a plant
with a ``large_failure_ratio`` fails at once.  The default *whole_flow* is the requirement of the versions before.

New is ``connection.capacity_integrality_method`` (:data:`V91_INTEGRALITY_METHODS`, core): whether the capacity that a solve
decides comes in whole units.  ``group.candidate_precapacity_to_avoid_big_m``, which the model never used, goes with its values
(:func:`_v91_remove_unused`).

New is ``fixed_flow_share`` of the unit's outputs and inputs (:data:`V91_FLOW_SHARES`, core): a flow that is split over several nodes in fixed shares.

A database can lack a class, a definition or a value list: its user deleted it, or put the database together from the parts of the
schema that the model uses.  (Version 88 marks every extension installed all the same.)  The step then changes what is there, and adds a new
definition where its class is: :func:`_v91_definition`.

One step, :func:`_migrate_v91_schema_batch`, run by ``db_migration``; a further change of the same release is a row in a
table or a part of its own."""
from __future__ import annotations

from spinedb_api import to_database

from flextool.update_flextool.db_migration.common import (
    _append_list_members,
    _commit_step,
    _ensure_parameter_group,
    _pdef_or_none,
    _remove_items_bounded,
    _rename_choices,
    _upsert_definition,
    extension_installed,
)
from flextool.update_flextool.db_migration.v87_layout_connections import LAYOUT as _V87_CONNECTION
from flextool.update_flextool.db_migration.v88_separate_dispatch import CONNECTION_STARTUP_TEXT
from flextool.update_flextool.db_migration.v89 import V89_TEXTS
from flextool.update_flextool.extensions import read_installed, resolve_description

_TRANSFER_METHOD = ("group", "transfer_method")
V91_TRANSFER_LIST = "transfer_methods_group"
#: ``{old: new}``: the choice of ``group.transfer_method`` that version 91 renames.
V91_TRANSFER_CHOICES: dict[str, str] = {"dc_power_flow_with_angles": "dc_power_flow_n_0"}
#: The new choice.
V91_TRANSFER_NEW: tuple[str, ...] = ("dc_power_flow_n_1",)
_TO_PERIOD = ("float", "1d_map")
_TO_PERIOD_TIME = ("float", "1d_map", "2d_map")
_NETWORK_GROUP = ("network", "d9a8a0", 50)
#: ``(class, name, default, value list, value types, description)``: the N-1 parameters, in the group ``network``.
V91_DEFINITIONS: tuple[tuple[str, str, object, str | None, tuple[str, ...], str], ...] = (
    ("group", "n_1_monitored_lines", "no", "yes_no", ("str",),
     "[yes/no] Whether the connections of this group are the lines that N-1 security protects.\n"
     "- N-1 security limits their flow **after each outage**.\n"
     "- **Works only** for lines of a group with `transfer_method` `dc_power_flow_n_1`.\n"
     "- Without such a group, **every line** of the `dc_power_flow_n_1` group is protected."),
    ("group", "penalty_n_1_overload", 5000.0, None, _TO_PERIOD,
     "[CUR/MWh] Penalty for the flow of a line after an outage above its rating.\n"
     "- **Works only** with `transfer_method` `dc_power_flow_n_1`.\n"
     "- Any overload means that the network is **not N-1 secure**.\n"
     "- Constant or period."),
    ("connection", "post_outage_rating_ratio", 1.0, None, _TO_PERIOD_TIME,
     "[-] Rating of the line after an outage divided by its capacity, e.g. 1.2 (RATE B / RATE A).\n"
     "- **Works only** in a group with `transfer_method` `dc_power_flow_n_1`.\n"
     "- A value **below 1** is an input error.\n"
     "- Constant, period, time or period+time."),
)
_OUTAGES = ("group", "n_1_outage_method")
_OUTAGES_LIST = "n_1_outage_methods"
V91_OUTAGE_METHODS: tuple[str, ...] = ("lines_and_plants", "lines")
_OUTAGES_TEXT = (
    "[choice] What N-1 security takes as outages when the group has no outage list of its own.\n"
    "- `lines_and_plants` (default): every line, and each unit, storage and `is_DC` connection whose loss a **reserve** must cover.\n"
    "- `lines`: every line, and of the `is_DC` connections the ones **inside** the network. No units, storages or other connections.\n"
    "- **Works only** with `transfer_method` `dc_power_flow_n_1`.\n"
    "- **No effect** when the group has units, storages or connections as members: they are the outages.")

_SYSTEM = ("solve", "reduce_system_detail_method")
_SYSTEM_LIST = "reduce_system_detail_methods"
#: ``{old: new}``: the choices of ``solve.reduce_system_detail_method`` that left DC power flow out, and what is left of
#: them; the DC part is ``reduce_network_detail_method`` *dc_power_flow*.
V91_SYSTEM_CHOICES: dict[str, str] = {
    "dc_power_flow": "none",
    "reserves_inertia_non_synchronous_dc_power_flow": "reserves_inertia_non_synchronous",
}
_NETWORK = ("solve", "reduce_network_detail_method")
_NETWORK_LIST = "reduce_network_detail_methods"
V91_NETWORK_METHODS: tuple[str, ...] = (
    "none", "whole_units", "n_1", "whole_units_n_1", "dc_power_flow", "whole_units_dc_power_flow")
_NETWORK_TEXT = (
    "[choice] Network detail that this solve leaves out, to make it faster.\n"
    "- `none` (default): the solve keeps **all detail**.\n"
    "- `whole_units`: connections with `capacity_integrality_method` `integer` can get **any** capacity.\n"
    "- `n_1`: the solve has **no N-1 security**, and keeps the DC power flow.\n"
    "- `whole_units_n_1`: **both** of these are left out.\n"
    "- `dc_power_flow`: AC lines are **lossless transport** limited by their capacity, without angles or N-1 security.\n"
    "- `whole_units_dc_power_flow`: as `dc_power_flow`, and **any** capacity.")

_N_1_SOLVE = ("solve", "n_1_solve_method")
_N_1_SOLVE_LIST = "n_1_solve_methods"
V91_N_1_SOLVE_METHODS: tuple[str, ...] = ("automatic", "all_constraints", "violated_constraints")
_N_1_SOLVE_TEXT = (
    "[choice] How a solve with N-1 security finds the outages that matter.\n"
    "- `automatic` (default): as `all_constraints` for **small** problems and `violated_constraints` for large ones.\n"
    "- `all_constraints`: **one solve** with every outage.\n"
    "- `violated_constraints`: solved **several times**, each time with the outages that the last solution did not survive.\n"
    "- The cost is **the same**.\n- Among equally good dispatches the choice can differ.")

_INTEGRALITY = ("connection", "capacity_integrality_method")
_INTEGRALITY_LIST = "capacity_integrality_methods"
V91_INTEGRALITY_METHODS: tuple[str, ...] = ("linear", "integer")
_INTEGRALITY_TEXT = (
    "[choice] Whether the capacity that a solve decides for the connection comes in whole units.\n"
    "- `linear` (default): **any** capacity within the limits.\n"
    "- `integer`: the solve builds, retires and extends **whole units** of `virtual_unitsize`, which must be above 0.\n"
    "- A partial unit in `existing` **stays** until its lifetime ends.\n"
    "- `integer`: an AC line **without capacity** leaves the network, and a new AC line is **one unit** at most.\n"
    "- At present a solve with such a decision is an **integer problem**: slower, and without prices.")
#: The definition that version 91 removes.
V91_UNUSED = ("group", "candidate_precapacity_to_avoid_big_m")

_SYSTEM_HEAD = (
    "[choice] System detail that this solve leaves out, to make it faster.\n"
    "- `none` (default): the solve keeps **all detail**.\n"
    "- `reserves`: the solve has **no reserve** requirements.\n"
    "- `inertia`: the solve has **no inertia** limits.\n"
    "- `non_synchronous`: the solve has **no non-synchronous** share limits.\n")
_SYSTEM_TAIL = "- The other members leave out **each named part**, and the capacity margin is always kept."


def _renamed(text):
    """*text* (possibly with extension variants) with the new name of :data:`V91_TRANSFER_CHOICES`."""
    if isinstance(text, dict):
        return {"base": _renamed(text["base"]), "variants": {k: _renamed(v) for k, v in text["variants"].items()}}
    for old, new in V91_TRANSFER_CHOICES.items():
        text = text.replace(old, new)
    return text


def _edited(text: str, old: str, new: str) -> str:
    """*text* with *new* for *old*, which it must have."""
    if old not in text:
        raise ValueError(f"v91: {old!r} is not in the text {text!r}")
    return text.replace(old, new)


_UNITSIZE_TEXT = _V87_CONNECTION[("connection", "virtual_unitsize")][1]
_REACTANCE_TEXT = V89_TEXTS[("connection", "reactance")][1]
_REFERENCE_TEXT = V89_TEXTS[("group", "reference_node")][1]
#: ``{(class, name): (old shipped text, new text)}``, each possibly with extension variants (a description the user
#: edited is kept).
V91_TEXTS: dict[tuple[str, str], tuple[object, object]] = {
    _TRANSFER_METHOD: (V89_TEXTS[_TRANSFER_METHOD][1], _renamed(V89_TEXTS[_TRANSFER_METHOD][1]).replace(
        "- `is_DC` connections",
        "- `dc_power_flow_n_1`: as `dc_power_flow_n_0`, and the flows stay within the ratings **after each outage** too.\n"
        "- `is_DC` connections")),
    ("connection", "reactance"): (_REACTANCE_TEXT, _edited(
        _renamed(_REACTANCE_TEXT), "A DC power-flow line", "An AC line (modelled with the DC power flow)")),
    ("connection", "startup_method"): (CONNECTION_STARTUP_TEXT, _renamed(CONNECTION_STARTUP_TEXT)),
    ("connection", "virtual_unitsize"): (_UNITSIZE_TEXT, _edited(
        _UNITSIZE_TEXT, "stay **continuous**, and their limits are in MW.",
        "are **continuous**, or whole units with `capacity_integrality_method` `integer`.\n- Their limits are in MW.")),
    ("group", "reference_node"): (_REFERENCE_TEXT, _edited(
        _REFERENCE_TEXT, "DC power-flow lines", "AC lines")),
    _SYSTEM: (
        _SYSTEM_HEAD + "- `dc_power_flow`: DC power-flow lines are **lossless transport** limited by their capacity.\n"
        + _SYSTEM_TAIL,
        _SYSTEM_HEAD + _SYSTEM_TAIL),
}


#: ``{class: the values of large_failure_method, the default first}``; the value list of a class is ``large_failure_methods_<class>``.
V91_FAILURE_METHODS: dict[str, tuple[str, ...]] = {
    "unit": ("whole_flow", "full_subunit_always", "full_subunit_when_online", "equal_subunit_share", "exact_subunit"),
    "storage": ("whole_flow", "full_subunit_always", "equal_subunit_share"),
    "connection": ("whole_flow", "equal_circuit_share"),
}
_FAILURE = "large_failure_method"
_FAILURE_TEXTS: dict[str, str] = {
    "unit": (
        "[choice] How much of the unit fails at once, for the reserve of its `large_failure_ratio`.\n"
        "- `whole_flow` (default): **all of its flow**, which also covers a common cause such as the fuel supply.\n"
        "- `full_subunit_always`: one **full subunit**, whenever one is available, also when the unit stands still.\n"
        "- `full_subunit_when_online`: one full subunit while **any subunit is online**.\n"
        "- `full_subunit_when_online` needs `integer` start-ups, else it works as `full_subunit_always`.\n"
        "- `equal_subunit_share`: the flow divided by the subunits available, which is **too low at part load**.\n"
        "- `exact_subunit`: the flow, but at most one full subunit.\n"
        "- `exact_subunit` is **only for a few time steps or very small systems**.\n"
        "- `exact_subunit` makes the solve an integer problem, which is slow and has no prices.\n"
        "- In place of `exact_subunit` use `full_subunit_when_online` or `full_subunit_always`.\n"
        "- A subunit is one unit of `virtual_unitsize`, which all methods but `whole_flow` need."),
    "storage": (
        "[choice] How much of the storage fails at once, for the reserve of its `large_failure_ratio`.\n"
        "- `whole_flow` (default): **all of its flow**, which also covers a common cause such as the grid connection.\n"
        "- `full_subunit_always`: the full flow of **one subunit**, whenever one is available.\n"
        "- `equal_subunit_share`: the flow divided by the subunits available, **too low** when one runs alone.\n"
        "- The subunits are the `number_of_existing_storages`, each of `unit_size_flow`."),
    "connection": (
        "[choice] How much of the connection fails at once, for the large-failure reserve and for N-1 security.\n"
        "- `whole_flow` (default): **all of its flow**, which also covers a common cause such as shared towers.\n"
        "- `equal_circuit_share`: **one circuit**, the flow divided by the circuits available.\n"
        "- `whole_flow` with N-1 security: the circuits left after the outage of one are checked too.\n"
        "- A circuit is one of several parallel units of `virtual_unitsize`, also of a pipeline."),
}


#: ``{class: {name: FlexTool's member}}``: the methods of version 91, which a run without a stored default reads as these members.
V91_METHOD_DEFAULTS: dict[str, dict[str, str]] = {
    "connection": {_FAILURE: "whole_flow", _INTEGRALITY[1]: V91_INTEGRALITY_METHODS[0]},
    "group": {"n_1_monitored_lines": "no", _OUTAGES[1]: V91_OUTAGE_METHODS[0]},
    "solve": {_N_1_SOLVE[1]: V91_N_1_SOLVE_METHODS[0], _NETWORK[1]: V91_NETWORK_METHODS[0]},
    "storage": {_FAILURE: "whole_flow"},
    "unit": {_FAILURE: "whole_flow"},
}


def _failure_text(what: str, detail: str = "") -> tuple[str, str]:
    """The description of ``large_failure_ratio`` for *what* before and after version 91."""
    head = (f"[-] Share of the {what}'s flow whose loss the reserve must cover, e.g. 1.\n"
            f"- **Works only** with a `reserve_method` that has `large_failure`.\n{detail}")
    return (head + "- Its **own reserve** does not count.\n- Constant.",
            head + f"- `large_failure_method` of the {what} says **how much** of it fails at once.\n"
            "- The **own reserve** of what fails does not count.\n- Constant.")


V91_TEXTS.update({
    ("reserve__upDown__unit__node", "large_failure_ratio"): _failure_text("unit"),
    ("reserve__upDown__connection__node", "large_failure_ratio"): _failure_text("connection"),
    ("reserve__upDown__storage", "large_failure_ratio"): _failure_text(
        "storage", "- Upward reserve covers its **discharge**, downward reserve its **charging draw**.\n"),
})


def _v91_failure_methods(db) -> None:
    """``large_failure_method`` of units and storages, with the extension *reserves*, and of connections, which N-1 security reads too and every
    database has, with their value lists.  Idempotent."""
    for cls, members in V91_FAILURE_METHODS.items():
        if cls != "connection" and not extension_installed(db, "reserves"):
            continue
        _v91_definition(db, cls, _FAILURE, members[0], _NETWORK_GROUP if cls == "connection" else ("reserve", "7aaeb0", 40), (f"large_failure_methods_{cls}", members),
                        description=_FAILURE_TEXTS[cls], parameter_type_list=("str",))


def _v91_n_1_definitions(db) -> None:
    """The choice *dc_power_flow_n_1*, :data:`V91_DEFINITIONS` and ``group.n_1_outage_method``.  Idempotent."""
    if db.get_item("parameter_value_list", name=V91_TRANSFER_LIST):
        _append_list_members(db, V91_TRANSFER_LIST, V91_TRANSFER_NEW)
    for cls, name, default, value_list, types, text in V91_DEFINITIONS:
        _v91_definition(db, cls, name, default, _NETWORK_GROUP, (value_list, ("yes", "no")) if value_list else None,
                        description=text, parameter_type_list=types)
    _v91_definition(db, *_OUTAGES, V91_OUTAGE_METHODS[0], _NETWORK_GROUP, (_OUTAGES_LIST, V91_OUTAGE_METHODS), description=_OUTAGES_TEXT,
                    parameter_type_list=("str",))


def _v91_definition(db, cls: str, name: str, default, group: tuple[str, str, int], value_list: tuple[str, tuple[str, ...]] | None,
                    **fields) -> None:
    """The new definition *cls*.*name* with *fields* in the parameter group *group* ``(name, colour, priority)`` and on *value_list*
    ``(name, members)``, both added where the database lacks them; nothing without the class.  It gets *default* when the database does not have
    it yet: a second run keeps the default that is there (:func:`_v91_network_detail` may have set it from the user's own)."""
    if not db.get_item("entity_class", name=cls):
        return
    _ensure_parameter_group(db, *group)
    if value_list is not None:
        list_name, members = value_list
        if not db.get_item("parameter_value_list", name=list_name):
            db.add_parameter_value_list(name=list_name)
        _append_list_members(db, list_name, members)
        fields["parameter_value_list_name"] = list_name
    if _pdef_or_none(db, cls, name) is None:
        fields["default_value"], fields["default_type"] = to_database(default)
    _upsert_definition(db, 91, cls, name, parameter_group_name=group[0], **fields)


def _v91_integrality(db) -> None:
    """``connection.capacity_integrality_method`` with its value list.  Idempotent."""
    _v91_definition(db, *_INTEGRALITY, V91_INTEGRALITY_METHODS[0], ("investment", "7fb095", 20),
                    (_INTEGRALITY_LIST, V91_INTEGRALITY_METHODS), description=_INTEGRALITY_TEXT, parameter_type_list=("str",))


#: ``{class: description}`` of ``fixed_flow_share``.
V91_FLOW_SHARES: dict[str, str] = {
    f"unit__{side}Node": (
        f"[-] Fixed share of the unit's {side} that {flow} this node, e.g. 0.6.\n"
        f"- The {side}s with a share **always** keep these shares of their sum, and so does the reserve held there.\n"
        f"- The shares of a unit's {side}s must **sum to 1**. {side.capitalize()}s without a share stay free.\n"
        "- Limits that are a share of the capacity (profile, ramp, reserve) count **times the share**.\n"
        "- Constant.")
    for side, flow in (("output", "goes to"), ("input", "comes from"))}


def _v91_flow_shares(db) -> None:
    """``fixed_flow_share`` of :data:`V91_FLOW_SHARES`.  Idempotent."""
    for cls, text in V91_FLOW_SHARES.items():
        _v91_definition(db, cls, "fixed_flow_share", None, ("basics", "6fa8c7", 10), None, description=text, parameter_type_list=("float",))


def _v91_remove_unused(db) -> None:
    """Remove :data:`V91_UNUSED` with its values and print each value.  Idempotent."""
    pdef = _pdef_or_none(db, *V91_UNUSED)
    if pdef is None:
        return
    held = sorted((pv["entity_byname"][0], pv["alternative_name"]) for pv in db.find_parameter_values(
        entity_class_name=V91_UNUSED[0], parameter_definition_name=V91_UNUSED[1]))
    if held:
        print(f"v91: {V91_UNUSED[1]} is removed, it was never used by the model.  It had a value in:")
        print("\n".join(f"  {V91_UNUSED[0]} {group} [{alternative}]" for group, alternative in held))
    _remove_items_bounded(db, "parameter_definition", [pdef["id"]], f"v91: {V91_UNUSED[1]} is removed")


def _v91_solve_definitions(db) -> None:
    """``solve.reduce_network_detail_method`` and ``solve.n_1_solve_method`` with their value lists.  Idempotent."""
    for key, value_list, members, text in ((_NETWORK, _NETWORK_LIST, V91_NETWORK_METHODS, _NETWORK_TEXT),
                                           (_N_1_SOLVE, _N_1_SOLVE_LIST, V91_N_1_SOLVE_METHODS, _N_1_SOLVE_TEXT)):
        _v91_definition(db, *key, members[0], ("solve_advanced", "b56f6f", 87), (value_list, members), description=text,
                        parameter_type_list=("str",))


def _has_dc_part(value) -> bool:
    return isinstance(value, str) and value in V91_SYSTEM_CHOICES


def _v91_network_detail(db, has_network: bool) -> None:
    """The DC part of ``reduce_system_detail_method`` (:data:`V91_SYSTEM_CHOICES`) into
    ``reduce_network_detail_method`` (*has_network*: the database has it), and the choices with it out of the list.

    A solve with the DC part in some alternative gets a network value in each alternative where it has a system value:
    *dc_power_flow* for a choice with the part, a null for a null, *none* for every other choice, because a higher
    alternative without the part switched it off.  A default with the part (not FlexTool's) is split the same way, and
    then every solve with a system value gets the network values.  Idempotent: without a choice with the part nothing
    is done."""
    pdef = _pdef_or_none(db, *_SYSTEM)
    if pdef is None:
        return
    split_default = _has_dc_part(pdef["parsed_value"])
    by_solve: dict[str, list] = {}
    for pv in db.find_parameter_values(entity_class_name=_SYSTEM[0], parameter_definition_name=_SYSTEM[1]):
        by_solve.setdefault(pv["entity_byname"][0], []).append(pv)
    network, moved = [], []
    for solve, values in sorted(by_solve.items()):
        parts = [pv for pv in values if _has_dc_part(pv["parsed_value"])]
        moved += [f"  solve {solve} [{pv['alternative_name']}]: {pv['parsed_value']}"
                  for pv in sorted(parts, key=lambda pv: pv["alternative_name"])]
        if not parts and not split_default:
            continue
        for pv in values:
            if pv["parsed_value"] is None:
                value, kind = pv["value"], pv["type"]
            else:
                value, kind = to_database("dc_power_flow" if _has_dc_part(pv["parsed_value"]) else "none")
            network.append((solve, pv["alternative_name"], value, kind))
    if split_default:
        moved.append(f"  the default: {pdef['parsed_value']}")
    _rename_choices(db, 91, *_SYSTEM, _SYSTEM_LIST, V91_SYSTEM_CHOICES)
    if moved:
        print("v91: the dc_power_flow part of reduce_system_detail_method "
              + ("is now reduce_network_detail_method dc_power_flow of the same solve and alternative:" if has_network
                 else "is gone (this database has no transfer physics, so it left nothing out):"))
        print("\n".join(moved))
    if not has_network:
        return
    if split_default:
        default, kind = to_database("dc_power_flow")
        db.update_parameter_definition(id=_pdef_or_none(db, *_NETWORK)["id"], default_value=default, default_type=kind)
    for solve, alternative, value, kind in network:
        db.add_or_update_parameter_value(entity_class_name=_NETWORK[0], entity_byname=(solve,),
                                         parameter_definition_name=_NETWORK[1], alternative_name=alternative,
                                         value=value, type=kind)


def _v91_texts(db) -> None:
    """The descriptions :data:`V91_TEXTS` where the database has the old text in any of its extension variants, written in
    the variant of the extensions that it has."""
    installed = read_installed(db)
    for key, (old, new) in V91_TEXTS.items():
        pdef = _pdef_or_none(db, *key)
        known = [old["base"], *old["variants"].values()] if isinstance(old, dict) else [old]
        if pdef is not None and pdef["description"] in known:
            db.update_parameter_definition(id=pdef["id"], description=resolve_description(new, installed))


def _migrate_v91_schema_batch(db) -> None:
    """All schema changes of database version 90 -> 91, committed at the end.  Idempotent."""
    has_network = extension_installed(db, "transfer_physics")
    if has_network:
        _rename_choices(db, 91, *_TRANSFER_METHOD, V91_TRANSFER_LIST, V91_TRANSFER_CHOICES)
        _v91_n_1_definitions(db)
        _v91_solve_definitions(db)
    _v91_network_detail(db, has_network)
    _v91_integrality(db)
    _v91_failure_methods(db)
    _v91_flow_shares(db)
    _v91_remove_unused(db)
    _v91_texts(db)
    _commit_step(db, "v91: group.transfer_method dc_power_flow_with_angles is dc_power_flow_n_0; "
                     "dc_power_flow_n_1 with its parameters; solve.reduce_network_detail_method and solve.n_1_solve_method; "
                     "connection.capacity_integrality_method; large_failure_method of unit, storage and connection; fixed_flow_share of unit outputs and inputs; group.candidate_precapacity_to_avoid_big_m is removed")
