"""Data version 89 (FlexTool 4.8.1): ``storage.invest_forced`` removed.  The parameter was documented as forcing exactly
this much new storage capacity in a period but no part of the model read it.  One step,
:func:`_migrate_v89_schema_batch`: each value of ``invest_forced`` (a constant or a period map, as stored) is written
to ``invest_min_period`` and ``invest_max_period`` of the same storage and alternative, which say the same thing
(the storage's ``invest_method`` needs period limits for them to apply).  Where that alternative already has a value
of one of the two, the value there is kept and a printed notice names the storage.  Where a scenario holding the
alternative takes one of the two from an alternative ranked above it, the pair would mix the moved value with that
limit (a higher maximum below the moved minimum stops the run): nothing is moved for that storage and alternative, and
the notice names the scenarios and the alternatives (``invest_forced`` was read by nothing, so those scenarios keep
their results).  Then the definition is removed with its values.  The descriptions of ``connection.reactance``,
``group.reference_node`` and ``group.transfer_method`` state the DC power-flow input checks (:data:`V89_TEXTS`).  The
value lists no definition uses (:data:`V89_UNUSED_LISTS`) are removed.  The step is run by ``db_migration``."""
from __future__ import annotations

from flextool.update_flextool.db_migration.common import (
    _commit_step,
    _pdef_or_none,
    _remove_items_bounded,
    _replace_text_pairs,
    scenario_alternatives,
    scenarios_text,
    winning_alternative,
)

#: Value lists that no definition of the schema uses (earlier templates left them): removed where no definition of
#: the database is on them.
V89_UNUSED_LISTS: tuple[str, ...] = ("has_DC", "has_invest", "optional_output", "results")
#: The removed definition and the definitions that take its value.
V89_REMOVED = ("storage", "invest_forced")
V89_TARGETS: tuple[str, ...] = ("invest_min_period", "invest_max_period")

_TRANSFER_METHOD_HEAD = (
    "[choice] Transfer method of all connections between the group's nodes, over their own.\n"
    "- `use_connection_transfer_methods` (default): the group sets **no override**.\n"
    "- `regular`, `exclusive_mip`, `variable_cost_only`, `no_losses_no_variable_cost`: **every** member uses it.\n"
    "- `unidirectional`: every member flows **one way**, from the first node to the second.\n")
_REACTANCE_HEAD = (
    "[p.u.] Per-unit reactance of the line for DC power flow.\n"
    "- **Works only** in a group with `transfer_method` `dc_power_flow_with_angles`.\n"
    "- The susceptance in the flow equation is `base_MVA` **divided by** the reactance.\n")
_REFERENCE_NODE_HEAD = "[name] Reference node of DC power flow, whose angle is fixed to zero.\n"
#: The DC power-flow descriptions as the user docs state the input checks: ``{(class, name): (old shipped text, new
#: text)}`` (a description the user edited is kept).
V89_TEXTS: dict[tuple[str, str], tuple[str, str]] = {
    ("connection", "reactance"): (
        _REACTANCE_HEAD + "- Constant.",
        _REACTANCE_HEAD
        + "- A DC power-flow line needs a value **above 0**: no value, 0 or a negative value is an input error.\n"
          "- Constant."),
    ("group", "reference_node"): (
        _REFERENCE_NODE_HEAD
        + "- **No value** picks the node with the largest existing capacity in each connected part of the network.\n"
          "- Constant.",
        _REFERENCE_NODE_HEAD
        + "- Each **connected network** of DC power-flow lines has one reference node.\n"
          "- Groups that share a node are one network: two reference nodes named in one network are an error.\n"
          "- **No value** picks the node with the largest existing capacity in the network.\n"
          "- A node outside the group is ignored with a warning.\n"
          "- Constant."),
    ("group", "transfer_method"): (
        _TRANSFER_METHOD_HEAD
        + "- `dc_power_flow_with_angles`: the members use **DC power flow**, and each needs a `reactance`.",
        _TRANSFER_METHOD_HEAD
        + "- `dc_power_flow_with_angles`: the members use **DC power flow**, each with a `reactance` above 0.\n"
          "- `is_DC` connections keep their own method.\n"
          "- Groups that set different overrides for one connection are an input error."),
}


def _v89_invest_forced(db) -> None:
    """Move ``storage.invest_forced`` to ``invest_min_period`` / ``invest_max_period`` and remove it (see the module
    docstring).  Idempotent: without the definition nothing is done.  No commit."""
    cls, name = V89_REMOVED
    pdef = _pdef_or_none(db, cls, name)
    if pdef is None:
        return
    targets = [t for t in V89_TARGETS if _pdef_or_none(db, cls, t) is not None]
    held: dict[str, dict[tuple, set[str]]] = {target: {} for target in targets}
    for target in targets:
        for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=target):
            held[target].setdefault(tuple(pv["entity_byname"]), set()).add(pv["alternative_name"])
    scenarios = scenario_alternatives(db)
    moved: list[str] = []
    not_moved: list[str] = []
    for pv in sorted(db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name),
                     key=lambda pv: (pv["entity_byname"], pv["alternative_name"])):
        key = (tuple(pv["entity_byname"]), pv["alternative_name"])
        above = _v89_limits_above(key, held, scenarios)
        if above:
            not_moved.append(f"  storage {'/'.join(key[0])} [{key[1]}]: " + "; ".join(
                f"{scenarios_text(scens)} {'takes' if len(scens) == 1 else 'take'} {target} from {alt}"
                for (target, alt), scens in above.items()))
            continue
        notes = []
        for target in targets:
            if key[1] in held[target].get(key[0], ()):
                notes.append(f"its {target} kept")
                continue
            db.add_parameter_value(entity_class_name=cls, entity_byname=key[0], parameter_definition_name=target,
                                   alternative_name=key[1], value=pv["value"], type=pv["type"])
        moved.append(f"  storage {'/'.join(key[0])} [{key[1]}]" + (f": {', '.join(notes)}" if notes else ""))
    if moved:
        print("v89: storage invest_forced is removed (no part of the model read it); its value is now "
              "invest_min_period and invest_max_period (they apply with an invest_method that has period limits), "
              "except where the same alternative already had a value there, which is kept:")
        for line in moved:
            print(line)
    if not_moved:
        print("v89: storage invest_forced is removed; these values are not moved to invest_min_period and "
              "invest_max_period, because a higher alternative sets one of the two in these scenarios (the moved "
              "value would pair with that limit); set the limits yourself where the value should apply:")
        for line in not_moved:
            print(line)
    _remove_items_bounded(db, "parameter_definition", [pdef["id"]], "v89: removed storage.invest_forced")


def _v89_limits_above(key: tuple, held: dict, scenarios: dict) -> dict[tuple[str, str], list[str]]:
    """``{(target, alternative): [scenario, ...]}``: the scenarios holding the alternative of *key* ``(storage byname,
    alternative)`` that take a target of *held* ``{target: {byname: {alternative, ...}}}`` from an alternative ranked
    above it.  Pure."""
    byname, alternative = key
    out: dict[tuple[str, str], list[str]] = {}
    for scenario, alts in sorted(scenarios.items()):
        if alternative not in alts:
            continue
        for target, by_entity in held.items():
            winner = winning_alternative(alts, by_entity.get(byname, ()))
            if winner is not None and alts.index(winner) > alts.index(alternative):
                out.setdefault((target, winner), []).append(scenario)
    return out


def _v89_unused_value_lists(db) -> None:
    """Remove each value list of :data:`V89_UNUSED_LISTS` that no definition of *db* is on (one a user put a
    definition on stays).  Idempotent.  No commit."""
    used = {pd["parameter_value_list_name"] for pd in db.get_items("parameter_definition")}
    for name in V89_UNUSED_LISTS:
        item = db.get_item("parameter_value_list", name=name)
        if item and name not in used:
            db.remove_item("parameter_value_list", item["id"])


def _migrate_v89_schema_batch(db) -> None:
    """All schema changes of database version 88 -> 89, committed at the end: ``storage.invest_forced`` moved to
    ``invest_min_period`` / ``invest_max_period`` and removed (:func:`_v89_invest_forced`); the DC power-flow
    descriptions (:data:`V89_TEXTS`); the unused value lists removed (:func:`_v89_unused_value_lists`).
    Idempotent."""
    _v89_invest_forced(db)
    _replace_text_pairs(db, V89_TEXTS)
    _v89_unused_value_lists(db)
    _commit_step(db, "v89: storage.invest_forced moved to invest_min_period / invest_max_period and removed; "
                     "DC power-flow descriptions; unused value lists removed")
