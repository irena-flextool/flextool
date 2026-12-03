"""Data version 85 (FlexTool 4.8.0): storages get their own class.  Every node with ``node_type`` ``storage`` becomes
a storage of the same name with ``storage_method`` ``node_is_the_storage``, linked to its node by ``storage__node``;
the storage parameters move from ``node`` to ``storage``, ``node__profile`` becomes ``storage__profile`` and
``existing`` / ``virtual_unitsize`` become ``unit_size_energy`` / ``number_of_existing_storages``, checked per
scenario.  The connection and group ``transfer_method`` value ``exact`` becomes ``exclusive_mip``.  The step :func:`_migrate_v85_schema_batch` is run by ``db_migration``."""
from __future__ import annotations

import json

from spinedb_api import Map, from_database, to_database

from flextool.update_flextool.db_migration.common import (
    _DEFINITION_RENAMES,
    _already_applied,
    _attach_list_defaults,
    _commit_step,
    _detach_list_defaults,
    _ensure_parameter_group,
    _pdef_or_none,
    _remove_items_bounded,
    _same,
    _times,
    _values,
    _count_of,
)
from flextool.update_flextool.list_default_restore import V85_ORIGIN_PARAMETERS, V85_ORIGINS_KEY
from flextool.update_flextool.db_migration.v77 import (
    _V77_NO_SCENARIO,
    _scenario_alternatives,
    _v77_set_marker,
    _v77_winner,
)

#: The node parameters replaced by the storage's unit size and count.
V85_SIZE_PARAMETERS: tuple[str, ...] = ("existing", "virtual_unitsize")
#: The node parameters that move to ``storage``: ``{node name: storage name}`` (the v85 entries of
#: :data:`~.common._DEFINITION_RENAMES`, the size parameters aside).
V85_MOVED: dict[str, str] = {old: new for version, old_cls, old, _cls, new in _DEFINITION_RENAMES
                             if version == 85 and old_cls == "node" and old not in V85_SIZE_PARAMETERS}
#: The engine's unit size where neither ``virtual_unitsize`` nor a non-zero ``existing`` gives one
#: (``engine/preprocess/params/_derived/_unitsize.UNITSIZE_DEFAULT``).
V85_UNITSIZE_FALLBACK = 1000.0

V85_METHOD_LIST = "storage_methods"
#: The storage methods; the default is the built-in ``round_trip``.  The migration writes
#: :data:`V85_MIGRATED_METHOD` explicitly on every storage it creates, so no migrated storage takes the default.
V85_METHODS: tuple[str, ...] = ("node_is_the_storage", "round_trip", "separate")
V85_DEFAULT_METHOD = "round_trip"
V85_MIGRATED_METHOD = "node_is_the_storage"
#: ``{value list: members}`` of the lists v85 adds (the first member of each other list is its default).
V85_LISTS: dict[str, tuple[str, ...]] = {
    V85_METHOD_LIST: V85_METHODS,
    "charge_discharge_methods": ("combined_limit", "simultaneous_allowed", "exclusive_mip", "charge_only",
                                 "discharge_only"),
    "other_operational_cost_methods": ("discharge_only", "charge_only", "both_directions", "none"),
    "profile_targets": ("state", "charge", "discharge"),
    "tie_energy_power_ratio_methods": ("tie_by_unit_size", "not_tied"),
}

#: ``(name, dimensions, description, display_icon, active_by_default)`` of the new classes.
V85_CLASSES: tuple[tuple, ...] = (
    ("storage", (), "A storage: its energy capacity, state, investment and retirement. Linked to one balance node "
                    "by storage__node.", 280655732797997, False),
    ("storage__node", ("storage", "node"), "The balance node of a storage (exactly one per storage).", None, True),
    ("storage__profile", ("storage", "profile"), "A profile limit on the state of a storage, or on the charge or the "
                                                 "discharge of a built-in storage (profile_target).", 280798025740550,
     True),
    ("group__storage", ("group", "storage"), "Storages counted in the group's investment, retirement and "
                                             "cumulative capacity limits (in MWh).", None, True),
    ("reserve__upDown__storage__node", ("reserve", "upDown", "storage", "node"),
     "Reserve provided by a built-in storage at its node.", None, True),
)

#: ``{class: its earlier v85 descriptions}``: a database already at 85 gets the current text.
V85_FORMER_CLASS_TEXTS: dict[str, tuple[str, ...]] = {
    "storage__profile": ("A profile limit on the state of a storage.",)}

_UNIT_SIZE_TEXT = (
    "[MWh] Energy capacity of one unit of the storage (in the storage's unit_of_measure, else its node's). The "
    "existing capacity is number_of_existing_storages x unit_size_energy; investments and retirements are "
    "continuous and their limits are in MWh. Required, above 0. Constant.")
_COUNT_TEXT = (
    "[count] Number of existing units of the storage: the existing capacity is number_of_existing_storages x "
    "unit_size_energy. Default 0. Constant or period.")
#: The parameter of the representative-period storage bounds (RP-1).
RP_STORAGE_WINDOW = "representative_period_storage_window"
_RP_STORAGE_WINDOW_TEXT = (
    "[hours] Optional. With representative periods, a *_blended_weights storage stays within its capacity at every "
    "step of every base period through each representative block's highest and lowest level. Without this value "
    "they are taken over the whole block; with it, over consecutive windows of this duration from the block start "
    "(the last one may be shorter), aligned by their position in the block. The whole-block bound over-restricts a "
    "blend of blocks whose levels peak at different hours (e.g. daily-cycling batteries); a shorter window comes "
    "closer to the real level at the cost of a larger model, and one time step per window is exact.")
_METHOD_TEXT = (
    "[choice] How the storage is modelled. round_trip (default): FlexTool charges and discharges the storage "
    "from its node (storage__node) with round_trip_efficiency (the square root of it each way) and its own "
    "flow capacity unit_size_flow. separate: FlexTool charges the storage through a charging unit "
    "(unit_size_charge, charge_efficiency) and discharges it through a discharging unit (unit_size_discharge, "
    "discharge_efficiency), each with its own costs. node_is_the_storage: the node of storage__node holds the "
    "storage state; the units and connections attached to that node charge and discharge it, and their "
    "efficiencies carry the losses (databases from FlexTool 4.7 and earlier use it).")
_CHARGE_DISCHARGE_TEXT = (
    "[choice] How charging and discharging share the flow capacity (built-in). combined_limit (default): for "
    "round_trip, charge + discharge at most the flow capacity; for separate, charge / charging capacity + discharge / "
    "discharging capacity at most 1 (left out when a unit is invested on its own, note W-0316). "
    "simultaneous_allowed: charge and discharge each up to its own capacity (round_trip: each up to the flow "
    "capacity), so charging and discharging at once can burn energy through the losses. exclusive_mip: never both "
    "in one step (an integer variable per step). charge_only; discharge_only.")
#: The sentence of the flow invest-cost texts that names the method that overrides the cost rule.
_TIE_UNLESS = " (unless tie_energy_power_ratio_method says otherwise)"
_FLOW_PART_TEXT = {
    "flow": ("flow capacity", "round_trip: unit_size_flow per unit, the largest charge into the storage and the "
                              "largest discharge into the node", "the storage's unit per hour"),
    "charge": ("charging capacity", "separate: unit_size_charge per unit, measured into the storage",
               "the storage's unit per hour"),
    "discharge": ("discharging capacity", "separate: unit_size_discharge per unit, measured into the node",
                  "the node's unit per hour")}
#: The user-constraint coefficients of a built-in storage's flow capacities, as the energy's
#: ``constraint_capacity_coeff`` / ``_invested_`` / ``_retired_`` (in service, coming online, retired).
_FLOW_CAPACITY_COEFFS: tuple[tuple, ...] = tuple(
    (f"constraint_{part}{kind}_capacity_coeff", ("1d_map",), "constraint", None, None,
     f"[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the "
     f"storage's {what} {when} on the left side of the user constraint ({how}). Coefficient per MW ({unit} when "
     f"the storage has its own unit_of_measure).{extra}")
    for part, (what, how, unit) in _FLOW_PART_TEXT.items()
    for kind, when, extra in (
        ("", "in service in each period (existing plus investments still in service minus retirements)",
         " With the energy's constraint_capacity_coeff it can bound the duration: energy coefficient 1 and this one "
         "-8 in a less_than constraint with constant 0 keep the energy at most 8 times this capacity."),
        ("_invested", "that comes online in each period", ""),
        ("_retired", "retired in each period", "")))
#: ``(name, types, group, default, value list, description)`` of the built-in storage parameters (round_trip and
#: separate).
_V85_BUILT_IN: tuple[tuple, ...] = (
    ("round_trip_efficiency", ("float", "1d_map", "2d_map"), "basics", 1.0, None,
     "[-] e.g. 0.81. Share of the energy charged from the node that comes back to the node (built-in): the "
     "square root of it is lost on the way in and the square root on the way out. With separate, give it or "
     "charge_efficiency and discharge_efficiency, not both. Above 0, at most 1. Constant, period, time or "
     "period+time."),
    ("unit_size_flow", ("float",), "basics", None, None,
     "[MW] Flow capacity of one unit of the storage (round_trip), measured at the output of each direction: the "
     "largest charge into the storage and the largest discharge into the node. Charging at full power draws "
     "unit_size_flow / sqrt(round_trip_efficiency) from the node, discharging takes as much more from the storage. "
     "Required for round_trip, above 0. Constant."),
    ("charge_efficiency", ("float", "1d_map", "2d_map"), "basics", None, None,
     "[-] e.g. 0.8. Share of the energy drawn from the node that reaches the storage when charging (separate). "
     "Without it, the square root of round_trip_efficiency, else 1. Above 0, at most 1. Constant, period, time or "
     "period+time."),
    ("discharge_efficiency", ("float", "1d_map", "2d_map"), "basics", None, None,
     "[-] e.g. 0.75. Share of the energy taken from the storage that reaches the node when discharging (separate). "
     "Without it, the square root of round_trip_efficiency, else 1. Above 0, at most 1. Constant, period, time or "
     "period+time."),
    ("unit_size_charge", ("float",), "basics", None, None,
     "[MW] Charging capacity of one unit of the storage (separate), measured into the storage: charging at full "
     "power draws unit_size_charge / charge_efficiency from the node. Required for separate unless "
     "charge_discharge_method is discharge_only, above 0. Constant."),
    ("unit_size_discharge", ("float",), "basics", None, None,
     "[MW] Discharging capacity of one unit of the storage (separate), measured into the node: discharging at full "
     "power takes unit_size_discharge / discharge_efficiency from the storage. Required for separate unless "
     "charge_discharge_method is charge_only, above 0. Constant."),
    ("charge_discharge_method", ("str",), "storage", "combined_limit", "charge_discharge_methods",
     _CHARGE_DISCHARGE_TEXT),
    ("availability_flow", ("float", "1d_map", "2d_map"), "basics", 1.0, None,
     "[-] e.g. 0.9 means 90%. Share of the flow capacity usable for charging and discharging (built-in). "
     "Constant, period, time or period+time."),
    ("invest_cost_flow", ("float", "1d_map"), "investment", None, None,
     "[CUR/kW] Overnight investment cost of new flow capacity (round_trip), on top of invest_cost_energy. With "
     f"only one of the two invest costs, energy and flow are invested together; with both, separately{_TIE_UNLESS}. "
     "Constant or period."),
    ("fixed_cost_flow", ("float", "1d_map"), "investment", None, None,
     "[CUR/kW/a] Annual fixed cost of the flow capacity (round_trip). Constant or period."),
    ("invest_cost_charge", ("float", "1d_map"), "investment", None, None,
     "[CUR/kW] Overnight investment cost of new charging capacity (separate), per kW into the storage. With "
     "invest_cost_energy, the charging capacity is invested on its own; without invest_cost_energy, the storage "
     f"is one plant{_TIE_UNLESS}. Constant or period."),
    ("invest_cost_discharge", ("float", "1d_map"), "investment", None, None,
     "[CUR/kW] Overnight investment cost of new discharging capacity (separate), per kW into the node. With "
     "invest_cost_energy, the discharging capacity is invested on its own; without invest_cost_energy, the "
     f"storage is one plant{_TIE_UNLESS}. Constant or period."),
    ("fixed_cost_charge", ("float", "1d_map"), "investment", None, None,
     "[CUR/kW/a] Annual fixed cost of the charging capacity (separate). Constant or period."),
    ("fixed_cost_discharge", ("float", "1d_map"), "investment", None, None,
     "[CUR/kW/a] Annual fixed cost of the discharging capacity (separate). Constant or period."),
    ("other_operational_cost", ("float", "1d_map", "2d_map"), "basics", None, None,
     "[CUR/MWh] Variable cost of the flows other_operational_cost_method names (built-in): charge measured into "
     "the storage, discharge at the node. Constant, period, time or period+time."),
    ("other_operational_cost_method", ("str",), "basics", "discharge_only", "other_operational_cost_methods",
     "[choice] Which flows pay other_operational_cost (built-in): discharge_only (default), charge_only, "
     "both_directions or none."),
    ("inflow", ("float", "1d_map", "3d_map"), "basics", None, None,
     "[MWh] per time step. Energy flowing into the storage itself in each time step (built-in; e.g. natural "
     "inflow to a reservoir; negative is outflow). A storage with positive inflow can spill it (penalty_down), "
     "one with negative inflow can leave it unserved (penalty_up); a storage without inflow has neither. "
     "Constant, time or stochastic time."),
    ("penalty_up", ("float", "1d_map", "2d_map", "3d_map"), "basics", 10000.0, None,
     "[CUR/MWh] Cost of the storage's negative inflow left unserved (built-in). Constant, period, time, "
     "period+time, or stochastic time."),
    ("penalty_down", ("float", "1d_map", "2d_map", "3d_map"), "basics", 0.0, None,
     "[CUR/MWh] Cost of spilling the storage's positive inflow (built-in). Constant, period, time, "
     "period+time, or stochastic time."),
    ("is_non_synchronous", ("str",), "network", "no", "yes_no",
     "[yes/no] Whether the discharge counts as non-synchronous in the non-synchronous limit of the groups of the "
     "storage's node (built-in). Default no."),
    ("unit_of_measure", ("str",), "basics", None, None,
     "[text] Unit of measure of the storage's amounts, e.g. kg (default: its node's). A label: the built-in storage's "
     "energy size, state, inflow and limits are in this unit, its flows into the storage in this unit per hour, "
     "its prices and penalties per this unit (per-kWh costs per 0.001 of it); unit_conversion converts to the "
     "node's unit. A node_is_the_storage storage is in its node's unit: a different unit is an error."),
    ("constraint_charge_coeff", ("1d_map",), "constraint", None, None,
     "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient) to represent "
     "the participation of the charge (built-in; measured into the storage, in the storage's unit per hour) in "
     "user-defined constraints. [charge x coefficient] will be on the left side of the equation."),
    ("constraint_discharge_coeff", ("1d_map",), "constraint", None, None,
     "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient) to represent "
     "the participation of the discharge (built-in; measured at the node) in user-defined constraints. [discharge x "
     "coefficient] will be on the left side of the equation."),
    *_FLOW_CAPACITY_COEFFS,
    ("tie_energy_power_ratio_method", ("str",), "investment", None, "tie_energy_power_ratio_methods",
     "[choice] Whether a built-in storage's energy and flow capacities are invested and retired together. "
     "tie_by_unit_size: together, in the ratio of the unit sizes (one storage unit is unit_size_energy with "
     "unit_size_flow, or with unit_size_charge and unit_size_discharge), also when each part has its own invest cost "
     "(each cost then applies to its part of the tied unit). not_tied: each part on its own (a part without an "
     "invest cost is then built at no investment cost). No value: the invest costs decide: without "
     "invest_cost_energy every part is tied (one plant); with it, a flow part is invested on its own only when it "
     "has its own invest cost. Retirement follows the tie. Note W-0314 says which applies."),
    ("unit_conversion", ("float",), "basics", None, None,
     "[node unit per storage unit] e.g. 0.0333 MWh/kg for a hydrogen storage on an electricity node (built-in). "
     "Lossless: one storage unit is this many node units; the efficiencies stay dimensionless losses. Needed only "
     "when unit_of_measure differs from the node's. Default 1. Above 0. Constant."),
)
_PROFILE_TARGET_TEXT = (
    "[choice] What the profile limits. state (default): the storage state, as a share of the energy capacity. charge "
    "(built-in): the charge, measured into the storage, as a share of the charging capacity x availability_flow. "
    "discharge (built-in): the discharge, measured at the node, as a share of the discharging capacity x "
    "availability_flow.")
#: ``(name, types, default, value list, description)`` of the ``reserve__upDown__storage__node`` parameters (group
#: reserve), as the unit version's.
_V85_STORAGE_RESERVE: tuple[tuple, ...] = (
    ("increase_reserve_ratio", ("float",), None, None,
     "[-] The reserve requirement grows by this ratio times the storage's flows at the node (its discharge and its "
     "charging draw), for upward and downward reserve alike. Constant."),
    ("is_enabled", ("str",), "yes", "yes_no",
     "[yes/no] Whether the entity is enabled. Set to 'no' to disable without deleting the entity. Constant."),
    ("large_failure_ratio", ("float",), None, None,
     "[-] With a large_failure method, the reserve must cover the loss of the storage's discharge into the node "
     "(upward reserve) or of its charging draw (downward reserve) times this ratio. Its own reserve does not count "
     "(for separate, that of the failing unit). Constant."),
    ("max_share", ("float",), None, None,
     "[-] Largest share of the storage's flow capacity at the node that can be held as this reserve: of "
     "unit_size_flow (round_trip), or of each unit (separate: the discharging capacity and the charging unit's "
     "full-load draw). Without a value the storage offers no reserve. Constant."),
    ("reliability", ("float",), 1.0, None,
     "[-] The share of the reservation that is counted to reserves (sometimes reserve sources are not fully "
     "trusted). Constant."),
)
_NODE_TYPE_TEXT = (
    "[choice] Role of this node in the LP.  'commodity' = price-exposed source/sink with no balance constraint "
    "(e.g. fuel imports); 'balance' = energy balance maintained every timestep (default; a storage is linked to a "
    "balance node with storage__node); 'balance_within_period' = balance aggregated over the whole period (e.g. "
    "an annual gas budget).")
_OLD_NODE_TYPE_TEXT = (
    "[choice] Role of this node in the LP.  'commodity' = price-exposed source/sink with no balance constraint (e.g. "
    "fuel imports, no storage); 'balance' = energy balance maintained every timestep (default); 'storage' = balance "
    "plus a state variable (battery, reservoir); 'balance_within_period' = balance aggregated over the whole period "
    "(e.g. an annual gas budget).")
#: Words of the moved descriptions that named the node.
_TEXT_EDITS: tuple[tuple[str, str], ...] = (
    ("the node's storage capacity", "the storage capacity"),
    ("when the node invests or retires", "when the storage invests or retires"),
)


def _v85_new_definitions() -> dict[tuple[str, str], dict]:
    """The definitions v85 adds that have no node original (``storage_method`` defaults to its list member)."""
    return {
        ("storage", "storage_method"): {"parameter_type_list": ("str",), "parameter_value_list_name": V85_METHOD_LIST,
                                        "parameter_group_name": "basics", "description": _METHOD_TEXT},
        ("storage", "unit_size_energy"): {"parameter_type_list": ("float",), "parameter_group_name": "basics",
                                          "description": _UNIT_SIZE_TEXT},
        ("storage", "number_of_existing_storages"): {"parameter_type_list": ("float", "1d_map"),
                                                     "parameter_group_name": "basics", "description": _COUNT_TEXT},
        **{("storage", name): {"parameter_type_list": types, "parameter_group_name": group, "description": text,
                               **({"parameter_value_list_name": vlist} if vlist else {})}
           for name, types, group, _default, vlist, text in _V85_BUILT_IN},
        ("solve", RP_STORAGE_WINDOW): {"parameter_type_list": ("float",), "parameter_group_name": "solve_advanced",
                                       "description": _RP_STORAGE_WINDOW_TEXT},
        ("storage__profile", "profile_target"): {
            "parameter_type_list": ("str",), "parameter_value_list_name": "profile_targets",
            "parameter_group_name": "basics", "description": _PROFILE_TARGET_TEXT},
        **{("reserve__upDown__storage__node", name): {
            "parameter_type_list": types, "parameter_group_name": "reserve", "description": text,
            **({"parameter_value_list_name": vlist} if vlist else {}),
            **({"_default": default} if default is not None else {})}
           for name, types, default, vlist, text in _V85_STORAGE_RESERVE},
    }


#: ``{parameter: default}`` of the v85 definitions that have one.
V85_NEW_DEFAULTS: dict[str, object] = {"storage_method": V85_DEFAULT_METHOD, "number_of_existing_storages": 0.0,
                                       "profile_target": "state",
                                       **{name: default for name, _t, _g, default, _l, _d in _V85_BUILT_IN
                                          if default is not None}}


def _v85_classes(db) -> None:
    """The v85 classes a database lacks; a link class only where the classes it links exist (a database without
    ``profile`` or ``group`` gets no ``storage__profile`` / ``group__storage``)."""
    for name, dims, description, icon, by_default in V85_CLASSES:
        existing = db.get_item("entity_class", name=name)
        if existing:
            if existing["description"] in V85_FORMER_CLASS_TEXTS.get(name, ()):
                db.update_entity_class(id=existing["id"], description=description)
            continue
        if all(dim == "storage" or db.get_item("entity_class", name=dim) for dim in dims):
            db.add_entity_class(name=name, dimension_name_list=dims, description=description, display_icon=icon,
                                active_by_default=by_default)


def _moved_text(text: str | None) -> str | None:
    if text is None:
        return None
    for old, new in _TEXT_EDITS:
        text = text.replace(old, new)
    return text


def _shipped_definition(db, cls: str, name: str) -> dict | None:
    """The fields of definition *cls*.*name* in the shipped schema (``schemas/spinedb_schema.json``), for a database
    at 85 that lacks it; ``None`` when the schema has no such definition.  Its parameter group and value list are
    added to *db* where missing, as the schema has them (a database built without them, such as a minimal test
    database, never had the node original either)."""
    from flextool._resources import package_data_path
    from flextool.update_flextool.db_migration.common import _append_list_members

    schema = json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8"))
    for row in schema["parameter_definitions"]:
        if row[0] == cls and row[1] == name:
            fields = {"description": row[4],
                      "parameter_type_list": tuple(t[2] if t[2] != "map" else f"{t[3]}d_map"
                                                   for t in schema["parameter_types"] if t[0] == cls and t[1] == name)}
            if row[5]:
                _ensure_parameter_group(db, *next(g for g in schema["parameter_groups"] if g[0] == row[5]))
                fields["parameter_group_name"] = row[5]
            if row[3]:
                if not db.get_item("parameter_value_list", name=row[3]):
                    db.add_parameter_value_list(name=row[3])
                _append_list_members(db, row[3], [m for lst, m in schema["parameter_value_lists"] if lst == row[3]])
                fields["parameter_value_list_name"] = row[3]
            if row[2] is not None:
                fields["default_value"], fields["default_type"] = to_database(row[2])
            return fields
    return None


def _v85_definitions(db) -> None:
    """The ``storage_methods`` list and every ``storage`` / ``storage__profile`` definition that is missing: a moved
    one copies its node original (default, list, types, group, description), a new one takes
    :func:`_v85_new_definitions`.  An existing definition keeps its fields.  Idempotent."""
    from flextool.update_flextool.db_migration.common import _append_list_members

    for name, members in V85_LISTS.items():
        if not db.get_item("parameter_value_list", name=name):
            db.add_parameter_value_list(name=name)
        _append_list_members(db, name, members)
    if not db.get_item("parameter_value_list", name="yes_no"):
        db.add_parameter_value_list(name="yes_no")
        _append_list_members(db, "yes_no", ("yes", "no"))
    for group, color, priority in (("basics", "6fa8c7", 10), ("investment", "7fb095", 20), ("storage", "a598c7", 30),
                                   ("reserve", "7aaeb0", 40), ("network", "d9a8a0", 50),
                                   ("constraint", "a36784", 70), ("solve_advanced", "b56f6f", 87)):
        _ensure_parameter_group(db, group, color, priority)
    copies = [("node", old, "storage", new) for old, new in V85_MOVED.items()]
    copies.append(("node__profile", "profile_method", "storage__profile", "profile_method"))
    for old_cls, old, cls, new in copies:
        if _pdef_or_none(db, cls, new) is not None or not db.get_item("entity_class", name=cls):
            continue
        src = _pdef_or_none(db, old_cls, old)
        if src is None:
            # A database at 85 (the head refresh): the shipped definition.
            shipped = _shipped_definition(db, cls, new)
            if shipped is not None:
                db.add_parameter_definition(entity_class_name=cls, name=new, **shipped)
            continue
        fields = {"parameter_type_list": tuple(src["parameter_type_list"] or ()),
                  "description": _moved_text(src["description"])}
        if src["parameter_group_name"]:
            fields["parameter_group_name"] = src["parameter_group_name"]
        if src["parameter_value_list_name"]:
            fields["parameter_value_list_name"] = src["parameter_value_list_name"]
        if src["default_value"] is not None:
            # A list default is stored as a member reference: write it by value.
            val, typ = to_database(from_database(src["default_value"], src["default_type"])
                                   if src["default_type"] != "list_value_ref" else src["parsed_value"])
            fields.update(default_value=val, default_type=typ)
        db.add_parameter_definition(entity_class_name=cls, name=new, **fields)
    for (cls, name), fields in _v85_new_definitions().items():
        if _pdef_or_none(db, cls, name) is None and db.get_item("entity_class", name=cls):
            fields = dict(fields)
            default = fields.pop("_default", V85_NEW_DEFAULTS.get(name))
            extra = {}
            if default is not None:
                extra["default_value"], extra["default_type"] = to_database(default)
            db.add_parameter_definition(entity_class_name=cls, name=name, **fields, **extra)


# --- sizes ------------------------------------------------------------------------------------------------------

def _capacity_form(e) -> tuple[float, object]:
    """``(unit size, count)`` of an ``existing`` read as a capacity: the unit size is its largest value (the
    fallback when that is 0), the count each value's share of it."""
    u = max(_values(e))
    if u == 0.0:
        u = V85_UNITSIZE_FALLBACK
    if isinstance(e, Map):
        return u, Map(list(e.indexes), [_count_of(float(x), u) for x in e.values], index_name=e.index_name)
    return u, _count_of(float(e), u)


def _old_size(scenario, vu: dict, ex: dict):
    """``(unit size, existing capacity or None)`` of a storage node before v85 in a scenario (its alternatives)."""
    v_alt, e_alt = _v77_winner(scenario, vu, None), _v77_winner(scenario, ex, None)
    if v_alt is not None:
        unit = vu[(None, v_alt)]
        return unit, (_times(ex[(None, e_alt)], unit) if e_alt is not None else None)
    if e_alt is not None:
        u = max(_values(ex[(None, e_alt)]))
        return (u if u != 0.0 else V85_UNITSIZE_FALLBACK), ex[(None, e_alt)]
    return V85_UNITSIZE_FALLBACK, None


def _new_size(scenario, u: dict, n: dict):
    u_alt, n_alt = _v77_winner(scenario, u, None), _v77_winner(scenario, n, None)
    unit = u[(None, u_alt)] if u_alt is not None else None
    if n_alt is None:
        return unit, None
    count = n[(None, n_alt)]
    return unit, (_times(count, unit) if unit is not None else count)


def _keyed(table: dict) -> dict:
    """``{(None, alternative): value}``: a per-alternative table in the keys :func:`_v77_winner` looks up."""
    return {(None, a): v for a, v in table.items()}


def v85_sizes(vu: dict, ex: dict, storage_alts: list[str], scenarios: dict[str, list[str]]):
    """The unit sizes and counts of one storage node, per alternative.

    *vu* and *ex*: ``{alternative: parsed value}`` of its ``virtual_unitsize`` (only those above 0: a smaller one is
    ignored, as by the engine) and ``existing``.  *storage_alts*: the alternatives where its ``node_type`` is
    storage.  *scenarios*: ``{scenario: [alternative, ...]}`` (lowest rank first) in which it is a storage.

    Returns ``(u, n, changed)``: ``{alternative: unit_size_energy}``, ``{alternative: number_of_existing_storages}``
    and ``[(scenario, (old unit size, old capacity), (new unit size, new capacity))]`` for each scenario whose LP
    changes.  The rules: a ``virtual_unitsize`` is the unit size; an ``existing`` is a count where a
    ``virtual_unitsize`` resolves with it in every scenario it wins, else a capacity (unit size its largest value,
    count its share of it); a ``virtual_unitsize`` above a capacity-form ``existing`` also writes that ``existing``
    as its count; where nothing gives a unit size, 1000 goes to the alternative that makes the node a storage."""
    kvu, kex = _keyed(vu), _keyed(ex)
    u: dict = dict(vu)
    n: dict = {}
    for alt, e in ex.items():
        forms = {_v77_winner(s, kvu, None) is not None
                 for s in scenarios.values() if _v77_winner(s, kex, None) == alt}
        if alt in vu or forms == {True}:
            n[alt] = e
        else:
            u_cap, n[alt] = _capacity_form(e)
            u[alt] = u_cap
    for alt in vu:
        if alt in ex:
            continue
        below = set()
        for s in scenarios.values():
            if alt not in s or _v77_winner(s, kvu, None) != alt:
                continue
            e_win = _v77_winner(s, kex, None)
            if e_win is not None and s.index(e_win) < s.index(alt) and not _same(n[e_win], ex[e_win]):
                below.add(e_win)
        if len(below) == 1:
            n[alt] = ex[below.pop()]
    for s in scenarios.values():
        if _v77_winner(s, _keyed(u), None) is None:
            t = _v77_winner(s, _keyed({a: True for a in storage_alts}), None)
            if t is not None:
                u.setdefault(t, V85_UNITSIZE_FALLBACK)
    changed = []
    for name, s in scenarios.items():
        old, new = _old_size(s, kvu, kex), _new_size(s, _keyed(u), _keyed(n))
        if not (_same(old[0], new[0]) and _same(old[1], new[1])):
            changed.append((name, old, new))
    return u, n, changed


def v85_activity(node_types: dict[str, str], node_active: dict[str, bool]) -> dict[str, bool]:
    """The ``entity_alternative`` rows of the storage of one node: active in an alternative whose ``node_type`` is
    storage, inactive in one whose ``node_type`` is another value or where the node itself is inactive (so the
    storage is off wherever its node is, and a migrated database gets no W-0313).  An alternative where only the
    node is switched on writes nothing (the storage follows ``node_type`` there).  *node_types*: ``{alternative:
    node_type}``; *node_active*: the node's ``{alternative: active}``."""
    rows = {alt: value == "storage" for alt, value in node_types.items()}
    for alt, active in node_active.items():
        if not active:
            rows[alt] = False
    return rows


# --- the data -----------------------------------------------------------------------------------------------------

def _by_alt(db, cls: str, name: str) -> dict[str, dict[str, object]]:
    """``{entity: {alternative: parameter_value item}}`` of *cls*.*name* (empty without the definition)."""
    if _pdef_or_none(db, cls, name) is None:
        return {}
    out: dict[str, dict] = {}
    for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name):
        out.setdefault(pv["entity_byname"][0], {})[pv["alternative_name"]] = pv
    return out


def _active(db, cls: str) -> tuple[bool, dict]:
    klass = db.get_item("entity_class", name=cls)
    by_default = bool(klass["active_by_default"]) if klass else True
    rows = {(ea["entity_byname"], ea["alternative_name"]): bool(ea["active"])
            for ea in db.get_items("entity_alternative", entity_class_name=cls)}
    return by_default, rows


def _is_active(scenario, by_default: bool, rows: dict, byname: tuple) -> bool:
    keyed = {(None, a): v for (b, a), v in rows.items() if tuple(b) == byname}
    win = _v77_winner(scenario, keyed, None)
    return keyed[(None, win)] if win is not None else by_default


def _fmt(x) -> str:
    """A parsed value for a message: numbers ``:g``, Maps as ``{index: value, ...}`` (nested too)."""
    if isinstance(x, Map):
        return "{" + ", ".join(f"{i}: {_fmt(v)}" for i, v in zip(x.indexes, x.values)) + "}"
    if x is None:
        return "none"
    return f"{x:g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def _scenarios_text(names) -> str:
    names = list(names)
    if names == [_V77_NO_SCENARIO]:
        return "the database"
    return f"scenario{'s' if len(names) > 1 else ''} {', '.join(names)}"


def _add_value(db, cls: str, byname: tuple, name: str, alternative: str, parsed=None, *, pv=None) -> None:
    if pv is not None:
        val, typ = pv["value"], pv["type"]
    else:
        val, typ = to_database(parsed)
    db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                           alternative_name=alternative, value=val, type=typ)


def _v85_storages(db, *, rerun: bool) -> None:
    """Part 2 of v85: the storages, their values and profiles (see the module docstring).  Without the node
    definition ``storage_binding_method`` nothing is done: on a *rerun* (the ``storage`` class was there before the
    step) that is recorded as already applied; a database that never had the definition (a minimal one) has no
    storage data to move.  No commit."""
    if _pdef_or_none(db, "node", "storage_binding_method") is None:
        if rerun:
            _already_applied(85, "node storage parameters already moved to storage")
        return
    types = _by_alt(db, "node", "node_type")
    tdef = _pdef_or_none(db, "node", "node_type")
    default_type = tdef["parsed_value"] if tdef is not None and tdef["default_value"] is not None else "balance"
    storage_alts = {node: sorted(a for a, pv in alts.items() if pv["parsed_value"] == "storage")
                    for node, alts in types.items()}
    storage_alts = {node: alts for node, alts in storage_alts.items() if alts}
    scenarios = _scenario_alternatives(db)
    node_default, node_rows = _active(db, "node")
    moved = {old: _by_alt(db, "node", old) for old in V85_MOVED}
    vu_rows, ex_rows = _by_alt(db, "node", "virtual_unitsize"), _by_alt(db, "node", "existing")
    if default_type == "storage":
        print("v85: the default node_type was storage; it is now balance (a storage is its own entity). Nodes that "
              "took the default are balance nodes now: give them a storage if they need one.")
    notes: list[str] = []
    # The node rows' database ids and commits, for the repair tool (spinedb_api ids are TempIds resolved to them).
    origins = [[node, V85_MOVED[old], alt, getattr(pv["id"], "db_id", pv["id"]),
                getattr(pv["commit_id"], "db_id", pv["commit_id"])] for old in V85_ORIGIN_PARAMETERS
               for node in sorted(storage_alts) for alt, pv in sorted(moved[old].get(node, {}).items())]
    if origins:
        db.add_item("metadata", name=V85_ORIGINS_KEY, value=json.dumps(origins))
    for node in sorted(storage_alts):
        byname = (node,)
        db.add_entity(entity_class_name="storage", name=node)
        db.add_entity(entity_class_name="storage__node", entity_byname=(node, node))
        activity = v85_activity({a: pv["parsed_value"] for a, pv in types[node].items()},
                                {a: v for (b, a), v in node_rows.items() if tuple(b) == byname})
        for alt, active in sorted(activity.items()):
            db.add_entity_alternative(entity_class_name="storage", entity_byname=byname, alternative_name=alt,
                                      active=active)
        for alt in storage_alts[node]:
            _add_value(db, "storage", byname, "storage_method", alt, V85_MIGRATED_METHOD)
        for old, new in V85_MOVED.items():
            for alt, pv in sorted(moved[old].get(node, {}).items()):
                _add_value(db, "storage", byname, new, alt, pv=pv)
        vu = {a: pv["parsed_value"] for a, pv in vu_rows.get(node, {}).items()
              if isinstance(pv["parsed_value"], (int, float)) and pv["parsed_value"] > 0}
        ex = {a: pv["parsed_value"] for a, pv in ex_rows.get(node, {}).items() if pv["parsed_value"] is not None}
        here = {s: alts for s, alts in scenarios.items()
                if _is_active(alts, node_default, node_rows, byname)
                and (types[node][w]["parsed_value"] if (w := _v77_winner(
                    alts, {(None, a): True for a in types[node]}, None)) else default_type) == "storage"}
        off = sorted(name for name, alts in scenarios.items()
                     if (name in here) != _is_active(alts, False, {(byname, a): v for a, v in activity.items()},
                                                     byname))
        if off:
            notes.append(f"  storage {node} in {_scenarios_text(off)}: active where it was not, or the reverse "
                         "(node_type and the node's own activity sit in alternatives no single list reproduces)")
        u, n, changed = v85_sizes(vu, ex, storage_alts[node], here)
        for alt, value in sorted(u.items()):
            _add_value(db, "storage", byname, "unit_size_energy", alt, float(value))
        for alt, value in sorted(n.items()):
            _add_value(db, "storage", byname, "number_of_existing_storages", alt, value)
        for scen, old, new in changed:
            notes.append(f"  storage {node} in {_scenarios_text([scen])}: unit size {_fmt(old[0])} -> {_fmt(new[0])}, "
                         f"existing capacity {_fmt(old[1])} -> {_fmt(new[1])}")
    if storage_alts:
        print("v85: storage nodes became storages of the same name (storage_method node_is_the_storage, linked to "
              f"their node by storage__node): {', '.join(sorted(storage_alts))}")
    if notes:
        print("v85: the alternatives of these storages cannot give every scenario its old size or activity; check "
              "unit_size_energy, number_of_existing_storages and the storage's alternatives for:")
        for line in notes:
            print(line)
    dropped: dict[str, list[str]] = {}
    for old in (*V85_MOVED, *V85_SIZE_PARAMETERS):
        rows = moved.get(old) or _by_alt(db, "node", old)
        for node in rows:
            if node not in storage_alts:
                dropped.setdefault(node, []).append(old)
    if dropped:
        print("v85: removed the storage parameters of nodes that are never storage nodes (they could only change "
              "group cumulative capacity limits and the fixed cost of existing capacity): "
              + "; ".join(f"node {node} ({', '.join(names)})" for node, names in sorted(dropped.items())))
    _v85_profiles(db, set(storage_alts))


def _v85_profiles(db, storages: set[str]) -> None:
    """``node__profile(X, p)`` of each storage node X becomes ``storage__profile(X, p)`` with its values and its
    ``entity_alternative`` rows; those of other nodes are dropped (a state profile does nothing there)."""
    if not db.get_item("entity_class", name="node__profile"):
        return
    actives: dict[tuple, list] = {}
    for ea in db.get_items("entity_alternative", entity_class_name="node__profile"):
        actives.setdefault(tuple(ea["entity_byname"]), []).append(ea)
    dropped = []
    for ent in db.get_items("entity", entity_class_name="node__profile"):
        byname = tuple(ent["entity_byname"])
        if byname[0] not in storages:
            dropped.append("/".join(byname))
            continue
        db.add_entity(entity_class_name="storage__profile", entity_byname=byname)
        for ea in actives.get(byname, ()):
            db.add_entity_alternative(entity_class_name="storage__profile", entity_byname=byname,
                                      alternative_name=ea["alternative_name"], active=bool(ea["active"]))
    for pv in db.find_parameter_values(entity_class_name="node__profile"):
        if pv["entity_byname"][0] in storages:
            _add_value(db, "storage__profile", tuple(pv["entity_byname"]), pv["parameter_definition_name"],
                       pv["alternative_name"], pv=pv)
    if dropped:
        print("v85: removed the state profiles of nodes that are never storage nodes (they had no effect): "
              + ", ".join(sorted(dropped)))


def _v85_node_cleanup(db) -> None:
    """Part 3 of v85: ``node_type`` storage → balance (values and a default), the member ``storage`` removed, the
    moved and replaced node definitions and the class ``node__profile`` removed with their values.  Idempotent."""
    for pv in db.find_parameter_values(entity_class_name="node", parameter_definition_name="node_type") \
            if _pdef_or_none(db, "node", "node_type") else ():
        if pv["parsed_value"] == "storage":
            val, typ = to_database("balance")
            db.update_parameter_value(id=pv["id"], value=val, type=typ)
    if db.get_item("parameter_value_list", name="node_type"):
        pending = _detach_list_defaults(db, "node_type", {"storage": "balance"})
        for lv in db.get_items("list_value", parameter_value_list_name="node_type"):
            if lv["parsed_value"] == "storage":
                db.remove_item("list_value", lv["id"])
        _attach_list_defaults(db, pending)
    tdef = _pdef_or_none(db, "node", "node_type")
    if tdef is not None and (tdef["description"] or "") == _OLD_NODE_TYPE_TEXT:
        db.update_parameter_definition(id=tdef["id"], description=_NODE_TYPE_TEXT)
    ids = [pdef["id"] for name in (*V85_MOVED, *V85_SIZE_PARAMETERS)
           if (pdef := _pdef_or_none(db, "node", name)) is not None]
    _remove_items_bounded(db, "parameter_definition", ids, "v85: removed the node storage parameters")
    klass = db.get_item("entity_class", name="node__profile")
    if klass:
        db.remove_item("entity_class", klass["id"])


#: ``{value list: (class, parameter)}`` of the lists whose member ``exact`` becomes ``exclusive_mip``.
V85_TRANSFER_LISTS: dict[str, tuple[str, str]] = {"transfer_methods": ("connection", "transfer_method"),
                                                   "transfer_methods_group": ("group", "transfer_method")}
V85_TRANSFER_RENAME: dict[str, str] = {"exact": "exclusive_mip"}


#: The storage texts that came from the node (or the unit) and named ``invest_cost`` or the generic investment
#: methods, and the flow invest-cost texts without the tie method (FlexTool 4.8.0 testers).
_INVEST_COSTS = "the invest costs (invest_cost_energy and a built-in storage's flow invest costs)"
_STORAGE_TEXT_EDITS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("storage", "invest_cost_energy"): (
        ("Overnight investment cost of new storage capacity.",
         "Overnight investment cost of new energy capacity of the storage."),
        ("each replacement at the invest_cost of the period", "each replacement at the invest_cost_energy of the "
                                                              "period"),
        ("comes online) is used.", "comes online) is used. A built-in storage's flow capacity has its own invest cost "
                                   "(invest_cost_flow, or invest_cost_charge and invest_cost_discharge); "
                                   "tie_energy_power_ratio_method, else the invest costs given, decides whether the "
                                   "parts are invested together.")),
    ("storage", "lifetime_technical"): (
        ("Without payback_time, invest_cost is annualized over it.",
         f"Without payback_time, {_INVEST_COSTS} are annualized over it."),
        ("with a cost (invest_cost, net_salvage_value)", "with a cost (an invest cost, net_salvage_value)"),
        ("for existing storage capacity that of the first period.",
         "for existing storage capacity that of the first period. A built-in storage's flow capacity has the same "
         "lifetime (one lifecycle for the whole storage).")),
    ("storage", "payback_time"): (
        ("Years over which invest_cost is annualized", f"Years over which {_INVEST_COSTS} are annualized"),),
    ("storage", "discount_rate"): (
        ("yearly payments are worth invest_cost at this rate", "yearly payments are worth the invest cost at this "
                                                               "rate"),
        ("annuity = invest_cost x r", "annuity = invest cost x r"),
        ("straight-line annuity invest_cost / payback_time", "straight-line annuity invest cost / payback_time")),
    ("storage", "lifetime_method"): (
        ("by a plant at the invest_cost, discount_rate", f"by a plant at {_INVEST_COSTS}, discount_rate"),
        ("free without an invest_cost", "free without an invest cost")),
    ("storage", "invest_method"): (
        ("[choice] Choice of investment method: either not_allowed or then a combination of 1) investment or "
         "retirement and 2) investment limits per period, all periods (total) or no_limits.",
         "[choice] Whether the storage may invest and retire: not_allowed, or a combination of 1) investment, "
         "retirement or both and 2) limits per period, over all periods (total), both, none (no_limit) or "
         "cumulative_limits. The limits (invest_max_period ... cumulative_max_capacity) count the energy capacity. "
         "A built-in storage's flow capacity invests and retires under the same method and has no limits of its own: "
         "tied to the energy it follows the energy's limits (tie_energy_power_ratio_method, else the invest "
         "costs)."),),
    ("storage", "storage_state_reference_value"): (
        ("Requires 'use_reference_value' in 'storage_solve_horizon_method'.",
         "Requires 'use_reference_value' in 'storage_solve_horizon_method' (without it the value is not used, note "
         "W-0319)."),),
    **{("storage", f"invest_cost_{part}"): ((old, old + _TIE_UNLESS),) for part, old in (
        ("flow", "with both, separately"), ("charge", "the storage is one plant"),
        ("discharge", "the storage is one plant"))},
}


#: ``{(class, parameter): ((old text, new text), ...)}``: the parts of the shipped descriptions that name ``exact``,
#: of the built-in storage texts that named only ``round_trip`` before ``separate``, and of the unit ``availability``
#: text that described the derating of the units online (FlexTool 4.7.3 derates the built capacity instead).
V85_TEXT_EDITS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("unit", "availability"): (
        ("For online units, the online variable is multiplied by the availability.",
         "For a unit with online variables, availability derates its capacity, not the units online: a unit online "
         "keeps its full capacity and min_load."),),
    ("connection", "transfer_method"): (
        ("variable_cost_only, exact, unidirectional", "variable_cost_only, exclusive_mip, unidirectional"),
        ("'regular'/'exact'/'variable_cost_only'", "'regular'/'exclusive_mip'/'variable_cost_only'"),
        ("two-variable variants;", "two-variable variants (exclusive_mip: never both directions in one step, an "
                                   "integer variable per step);")),
    ("group", "transfer_method"): (("regular, exact, variable_cost_only", "regular, exclusive_mip, variable_cost_only"),),
    ("solve", "reduce_unit_detail_method"): (("and exact connections behave as regular",
                                              "and exclusive_mip connections behave as regular"),),
    ("storage", "storage_method"): (
        ("flow capacity unit_size_flow. node_is_the_storage",
         "flow capacity unit_size_flow. separate: FlexTool charges the storage through a charging unit "
         "(unit_size_charge, charge_efficiency) and discharges it through a discharging unit (unit_size_discharge, "
         "discharge_efficiency), each with its own costs. node_is_the_storage"),),
    ("storage", "round_trip_efficiency"): (
        ("back to the node (round_trip): the", "back to the node (built-in): the"),
        ("on the way out. Above 0", "on the way out. With separate, give it or charge_efficiency and "
                                    "discharge_efficiency, not both. Above 0")),
    ("storage", "charge_discharge_method"): (
        ("the flow capacity (round_trip). combined_limit (default): charge + discharge at most the flow capacity; "
         "simultaneous_allowed: each up to the flow capacity",
         "the flow capacity (built-in). combined_limit (default): charge / its capacity + discharge / its capacity "
         "at most 1; simultaneous_allowed: each up to its capacity"),
        ("combined_limit (default): charge / its capacity + discharge / its capacity at most 1; simultaneous_allowed: "
         "each up to its capacity (charging and discharging at once can burn energy through the losses); "
         "exclusive_mip: never both in one step (an integer variable per step); charge_only; discharge_only.",
         _CHARGE_DISCHARGE_TEXT.split("(built-in). ", 1)[1])),
    **{("storage", name): ((" (round_trip)", " (built-in)"), ("(round_trip;", "(built-in;"))
       for name in ("availability_flow", "other_operational_cost", "other_operational_cost_method", "inflow",
                    "penalty_up", "penalty_down", "is_non_synchronous")},
    **_STORAGE_TEXT_EDITS,
}


def v85_edited_text(key: tuple[str, str], text: str) -> str:
    """*text* of the definition *key* (its class and name at data version 85) with the parts of
    :data:`V85_TEXT_EDITS` replaced where it has them (an edited description keeps its other text)."""
    for old, replacement in V85_TEXT_EDITS.get(key, ()):
        if old in text and replacement not in text:
            text = text.replace(old, replacement)
    return text


def _v85_text_edits(db) -> None:
    """The descriptions of :data:`V85_TEXT_EDITS` (:func:`v85_edited_text`).  Idempotent."""
    for cls, name in V85_TEXT_EDITS:
        pdef = _pdef_or_none(db, cls, name)
        if pdef is None:
            continue
        text = pdef["description"] or ""
        new = v85_edited_text((cls, name), text)
        if new != text:
            db.update_parameter_definition(id=pdef["id"], description=new)


def _v85_transfer_method_rename(db) -> None:
    """The connection and group ``transfer_method`` member ``exact`` becomes ``exclusive_mip``, the name the built-in
    storages' ``charge_discharge_method`` uses: the authored values first (while the old member exists), then the
    list member in place (by id), the list defaults detached and re-attached around it.  Idempotent."""
    old, new = next(iter(V85_TRANSFER_RENAME.items()))
    new_raw, new_type = to_database(new)
    for list_name, (cls, name) in V85_TRANSFER_LISTS.items():
        if not db.get_item("parameter_value_list", name=list_name):
            continue
        for pv in list(db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name)):
            if pv["parsed_value"] == old:
                db.update_item("parameter_value", id=pv["id"], value=new_raw, type=new_type)
        members = {lv["parsed_value"]: lv for lv in db.find_list_values(parameter_value_list_name=list_name)}
        if old not in members:
            continue
        if new in members:
            db.remove_item("list_value", members[old]["id"])
            continue
        pending = _detach_list_defaults(db, list_name, V85_TRANSFER_RENAME)
        db.update_item("list_value", id=members[old]["id"], value=new_raw, type=new_type)
        _attach_list_defaults(db, pending)


def _v85_rp_envelope_marker(db) -> None:
    """The behaviour-change marker ``rp_storage_block_envelope`` (``{"since": 85, "storages": [...]}``) when a
    timeset has ``representative_period_weights`` and a storage has a ``*_blended_weights``
    ``storage_binding_method`` (in some alternative): the level of every base period now stays within the storage
    capacity at every step (each block's path bounded through the base-period level).  No value is rewritten;
    idempotent.  Broader than the change (alternatives are not combined into scenarios); a run names the storages
    whose rows change."""
    if not (db.get_item("entity_class", name="storage") and db.get_item("entity_class", name="timeset")):
        return
    if not any(from_database(pv["value"], pv["type"]) is not None for pv in db.find_parameter_values(
            entity_class_name="timeset", parameter_definition_name="representative_period_weights")):
        return
    storages = sorted({pv["entity_byname"][0] for pv in db.find_parameter_values(
        entity_class_name="storage", parameter_definition_name="storage_binding_method")
        if str(from_database(pv["value"], pv["type"])).endswith("_blended_weights")})
    if storages:
        _v77_set_marker(db, "rp_storage_block_envelope", json.dumps({"since": 85, "storages": storages}))


def _migrate_v85_schema_batch(db) -> None:
    """All schema changes of database version 85 (v84 -> v85), in one step committed at the end; each part is
    idempotent: the classes and definitions, the storages with their values and profiles, the behaviour-change
    marker of the representative-period storage bounds, the node cleanup."""
    if not db.get_item("entity_class", name="node"):
        return
    rerun = bool(db.get_item("entity_class", name="storage"))
    _v85_classes(db)
    _v85_definitions(db)
    _v85_storages(db, rerun=rerun)
    _v85_rp_envelope_marker(db)
    _v85_node_cleanup(db)
    _v85_transfer_method_rename(db)
    _v85_text_edits(db)
    _commit_step(db, "v85: storages get their own class (storage, storage__node, storage__profile, group__storage); "
                     "transfer_method exact is exclusive_mip")
