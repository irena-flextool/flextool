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

A ``large_failure_ratio`` now covers the failure of one unit of ``virtual_unitsize``, not of the whole plant.  No value changes, but
the reserve requirement of these plants does: printed lines name them (:func:`_v91_failing_units`).

New is ``connection.capacity_integrality_method`` (:data:`V91_INTEGRALITY_METHODS`, core): whether the capacity that a solve
decides comes in whole units.  ``group.candidate_precapacity_to_avoid_big_m``, which the model never used, goes with its values
(:func:`_v91_remove_unused`).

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
    numeric_leaves,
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
    ("connection", "circuits_fail_together", "no", "yes_no", ("str",),
     "[yes/no] Whether all circuits of a line or DC link can fail at once, e.g. two circuits on the same towers.\n"
     "- `no` (default): an outage is the outage of **one circuit** (one pole of a DC link).\n"
     "- `yes`: the outage of **all circuits** is an outage too.\n"
     "- **Works only** with `virtual_unitsize`: without it the line or link is one circuit."),
)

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
V91_NETWORK_METHODS: tuple[str, ...] = ("none", "dc_power_flow", "n_1")
_NETWORK_TEXT = (
    "[choice] Network detail that this solve leaves out, to make it faster.\n"
    "- `none` (default): the solve keeps **all detail**.\n"
    "- `n_1`: the solve has **no N-1 security**, and keeps the DC power flow.\n"
    "- `dc_power_flow`: AC lines are **lossless transport** limited by their capacity, without angles or N-1 security.")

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


def _failure_text(what: str, unit: str, detail: str = "", integer: bool = True) -> tuple[str, str]:
    """The description of ``large_failure_ratio`` for *what* before and after version 91; *unit* is what fails, *integer*: it can have
    *integer* start-ups."""
    head = (f"[-] Share of the {what}'s flow whose loss the reserve must cover, e.g. 1.\n"
            f"- **Works only** with a `reserve_method` that has `large_failure`.\n{detail}")
    return (head + "- Its **own reserve** does not count.\n- Constant.",
            head + f"- {unit}: flow / units available.\n"
            f"- That is too low at **part load**{', but not with `integer` start-ups' if integer else ''}. A higher ratio gives a margin.\n"
            "- The own reserve of the **failing unit** does not count.\n- Constant.")


V91_TEXTS.update({
    ("reserve__upDown__unit__node", "large_failure_ratio"): _failure_text(
        "unit", "With `virtual_unitsize`, **one unit** of that size fails"),
    ("reserve__upDown__connection__node", "large_failure_ratio"): _failure_text(
        "connection", "With `virtual_unitsize`, **one unit** of that size fails, e.g. one circuit"),
    ("reserve__upDown__storage", "large_failure_ratio"): _failure_text(
        "storage", "**One** of several storages fails",
        "- Upward reserve covers its **discharge**, downward reserve its **charging draw**.\n", integer=False),
})


def _v91_failing_units(db) -> None:
    """Print the plants whose large-failure reserve requirement can be smaller from this version on: units and connections with a
    ``large_failure_ratio``, a ``virtual_unitsize`` and more than one unit, and storages with more than one, in some alternative; a plant that
    can invest counts as more than one.  Only ratios of a reserve and direction with a large-failure method in some group."""
    def values(cls: str, name: str) -> list:
        return db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name) if _pdef_or_none(db, cls, name) else []

    def above(cls: str, name: str, limit: float) -> set[str]:
        """The entities of *cls* with a number above *limit* in some alternative."""
        return {pv["entity_byname"][0] for pv in values(cls, name) if any(v > limit for v in numeric_leaves(pv["parsed_value"]))}

    def can_invest(cls: str) -> set[str]:
        return {pv["entity_byname"][0] for pv in values(cls, "invest_method") if isinstance(pv["parsed_value"], str)
                and pv["parsed_value"].startswith(("invest", "cumulative"))}

    required = {pv["entity_byname"][:2] for pv in values("reserve__upDown__group", "reserve_method")
                if isinstance(pv["parsed_value"], str) and (pv["parsed_value"] == "all" or "large_failure" in pv["parsed_value"])}
    lines = []
    for cls, link, count in (("unit", "reserve__upDown__unit__node", "existing"), ("connection", "reserve__upDown__connection__node", "existing"),
                             ("storage", "reserve__upDown__storage", "number_of_existing_storages")):
        failing = {pv["entity_byname"][2] for pv in values(link, "large_failure_ratio")
                   if pv["entity_byname"][:2] in required and any(v > 0.0 for v in numeric_leaves(pv["parsed_value"]))}
        failing &= above(cls, count, 1.0) | can_invest(cls)
        if cls != "storage":
            failing &= above(cls, "virtual_unitsize", 0.0)
        lines += [f"  {cls} {name}" for name in sorted(failing)]
    if lines:
        print("v91: a large_failure_ratio now covers the failure of one unit (virtual_unitsize, one of several storages), before of the "
              "whole plant.  The reserve requirement of these is smaller than before:")
        print("\n".join(lines))
        print("  It is the flow divided by the units available in the time step.  That is right at full output and too low at part load, "
              "when one unit can run at full output beside others that stand still.  A higher large_failure_ratio gives a margin: "
              "1.2 asks for 20 % more.  With integer start-ups it is the flow, but at most one full unit, which is right at part load too; "
              "a solve that leaves out the integers (reduce_unit_detail_method) divides by the units and asks for less.")


def _v91_n_1_definitions(db) -> None:
    """The choice *dc_power_flow_n_1* and :data:`V91_DEFINITIONS`.  Idempotent."""
    if db.get_item("parameter_value_list", name=V91_TRANSFER_LIST):
        _append_list_members(db, V91_TRANSFER_LIST, V91_TRANSFER_NEW)
    for cls, name, default, value_list, types, text in V91_DEFINITIONS:
        _v91_definition(db, cls, name, default, _NETWORK_GROUP, (value_list, ("yes", "no")) if value_list else None,
                        description=text, parameter_type_list=types)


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
    _v91_remove_unused(db)
    _v91_texts(db)
    _v91_failing_units(db)
    _commit_step(db, "v91: group.transfer_method dc_power_flow_with_angles is dc_power_flow_n_0; "
                     "dc_power_flow_n_1 with its parameters; solve.reduce_network_detail_method and solve.n_1_solve_method; "
                     "connection.capacity_integrality_method; group.candidate_precapacity_to_avoid_big_m is removed")
