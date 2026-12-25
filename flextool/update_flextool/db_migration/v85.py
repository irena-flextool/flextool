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
    _apply_text_edits,
    _attach_list_defaults,
    _commit_step,
    _detach_list_defaults,
    _ensure_parameter_group,
    _pdef_or_none,
    _remove_items_bounded,
    _same,
    _scaled,
    _times,
    _values,
    _count_of,
    edited_text,
    entity_activity,
    scenario_alternatives,
    scenarios_text,
    winning_alternative,
    winning_value,
)
from flextool.update_flextool.list_default_restore import V85_ORIGIN_PARAMETERS, V85_ORIGINS_KEY
from flextool.update_flextool.db_migration.v77 import _v77_set_marker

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
#: The storage methods; the default is the built-in ``round_trip_combined_limit``.  The migration writes
#: :data:`V85_MIGRATED_METHOD` explicitly on every storage it creates, so no migrated storage takes the default.
V85_METHODS: tuple[str, ...] = ("node_is_the_storage", "round_trip_combined_limit", "round_trip_simultaneous_allowed",
                                "round_trip_exclusive_mip", "charge_only", "discharge_only")
V85_DEFAULT_METHOD = "round_trip_combined_limit"
V85_MIGRATED_METHOD = "node_is_the_storage"
#: ``{value list: members}`` of the lists v85 adds (the first member of each other list is its default).
V85_LISTS: dict[str, tuple[str, ...]] = {
    V85_METHOD_LIST: V85_METHODS,
    "other_operational_cost_methods": ("discharge_only", "charge_only", "both_directions", "none"),
    "profile_targets": ("state", "charge", "discharge"),
    "tie_energy_power_ratio_methods": ("tie_by_unit_size", "not_tied"),
}

#: ``(name, dimensions, description, display_icon, active_by_default)`` of the new classes.
V85_CLASSES: tuple[tuple, ...] = (
    ("storage", (), "A storage: its energy capacity, state, investment and retirement. Linked to one balance node "
                    "by storage__node.", 281007824631263, False),
    ("storage__node", ("storage", "node"), "The balance node of a storage (exactly one per storage).", None, True),
    ("storage__profile", ("storage", "profile"), "A profile limit on the state of a storage, or on the charge or the "
                                                 "discharge of a built-in storage (profile_target).", 280798025740550,
     True),
    ("group__storage", ("group", "storage"), "Storages counted in the group's investment, retirement and "
                                             "cumulative capacity limits (in MWh).", None, True),
    ("reserve__upDown__storage", ("reserve", "upDown", "storage"),
     "Reserve provided by a built-in storage at its node (the node of storage__node).", None, True),
    ("flowGroup__storage", ("flowGroup", "storage"),
     "Makes the net flow of a built-in storage at its node a member of a flowGroup (discharge positive, charge "
     "negative).", None, True),
)

_UNIT_SIZE_TEXT = (
    "[MWh] Energy capacity of one unit of the storage.\n"
    "- The existing capacity is `number_of_existing_storages` times this.\n"
    "- The value is **required** and must be above 0.\n"
    "- Constant.")
_COUNT_TEXT = (
    "[count] Number of existing units of the storage: the existing capacity is number_of_existing_storages x "
    "unit_size_energy. Default 0. Constant or period.")
#: The parameter of the representative-period storage bounds (RP-1).
RP_STORAGE_WINDOW = "representative_period_storage_window"
_RP_STORAGE_WINDOW_TEXT = (
    "[hours] Window over which a `_blended_weights` storage stays within its capacity in representative periods.\n"
    "- **No value** means the whole representative block.\n"
    "- A shorter window comes **closer** to the real level, at the cost of a larger model.\n"
    "- One time step per window is **exact**.\n"
    "- Constant.")
_METHOD_TEXT = (
    "[choice] How the storage charges and discharges from its node.\n"
    "- `round_trip_combined_limit` (default): charge plus discharge stay **within the flow capacity**.\n"
    "- `round_trip_simultaneous_allowed`: charge and discharge **each** go up to the flow capacity.\n"
    "- `round_trip_exclusive_mip`: the storage **never** charges and discharges in the same step.\n"
    "- `charge_only`: the storage **only charges**, e.g. a demand that must be stored first.\n"
    "- `discharge_only`: the storage **only discharges**, e.g. a reservoir with an inflow.\n"
    "- `node_is_the_storage`: the **node** holds the state, and its units and connections charge and discharge it.")
#: The sentence of the flow invest-cost texts that names the method that overrides the cost rule.
_TIE_UNLESS = " (unless tie_energy_power_ratio_method says otherwise)"
#: The user-constraint coefficients of a built-in storage's flow capacity, as the energy's (in service, coming
#: online, retired).
_FLOW_CAPACITY_COEFFS: tuple[tuple, ...] = (
    ("constraint_flow_capacity_coeff", ("1d_map",), "constraint", None, None,
     "[unit of the constraint per MW] Coefficient of the flow capacity in service in user constraints.\n"
     "- **Duration limit**: energy 1 and flow -8 in a `less_than` constraint with constant 0 give at most 8 hours.\n"
     "- Index: constraint name, value: coefficient."),
    ("constraint_flow_invested_capacity_coeff", ("1d_map",), "constraint", None, None,
     "[unit of the constraint per MW] Coefficient of the flow capacity coming online in user constraints.\n"
     "- Index: constraint name, value: coefficient."),
    ("constraint_flow_retired_capacity_coeff", ("1d_map",), "constraint", None, None,
     "[unit of the constraint per MW] Coefficient of the flow capacity retired in user constraints.\n"
     "- Index: constraint name, value: coefficient."),
)
#: ``(name, types, group, default, value list, description)`` of the built-in storage parameters.
_V85_BUILT_IN: tuple[tuple, ...] = (
    ("efficiency", ("float", "1d_map", "2d_map"), "basics", 1.0, None,
     "[-] Round-trip efficiency of the storage, e.g. 0.81.\n"
     "- **Round-trip** methods use it as the round-trip efficiency (0.81 will use 0.9 in both directions).\n"
     "- `charge_only` and `discharge_only` use it as the **one-way** efficiency.\n"
     "- Constant, period, time or period+time."),
    ("unit_size_flow", ("float",), "basics", None, None,
     "[MW] Flow capacity of one unit of the storage.\n"
     "- It is the largest **charge** into the storage and the largest **discharge** into the node.\n"
     "- It is **required** for every `storage_method` except `node_is_the_storage`, and must be above 0.\n"
     "- Constant."),
    ("invest_cost_flow", ("float", "1d_map"), "investment", None, None,
     "[CUR/kW] Overnight investment cost of new flow capacity (built-in), on top of invest_cost_energy. With "
     f"only one of the two invest costs, energy and flow are invested together; with both, separately{_TIE_UNLESS}. "
     "Constant or period."),
    ("fixed_cost_flow", ("float", "1d_map"), "investment", None, None,
     "[CUR/kW/a] Annual fixed cost of the flow capacity.\n"
     "- Constant or period."),
    ("other_operational_cost", ("float", "1d_map", "2d_map"), "basics", None, None,
     "[CUR/MWh] Variable cost of the flows that `other_operational_cost_method` names.\n"
     "- The charge is **measured into the storage**, the discharge **at the node**.\n"
     "- Constant, period, time or period+time."),
    ("other_operational_cost_method", ("str",), "basics", "discharge_only", "other_operational_cost_methods",
     "[choice] Which flows pay `other_operational_cost`.\n"
     "- `discharge_only` (default): the **discharge** pays.\n"
     "- `charge_only`: the **charge** pays.\n"
     "- `both_directions`: **both** the charge and the discharge pay.\n"
     "- `none`: **no flow** pays."),
    ("inflow", ("float", "1d_map", "3d_map"), "basics", None, None,
     "[MWh] per time step. Energy flowing into the storage, such as natural inflow to a reservoir.\n"
     "- A **negative** value is an outflow.\n"
     "- **Spilled** inflow costs `penalty_down`, and **unserved** outflow costs `penalty_up`.\n"
     "- Constant, time or stochastic time."),
    ("penalty_up", ("float", "1d_map", "2d_map", "3d_map"), "basics", 10000.0, None,
     "[CUR/MWh] Cost of the storage's negative inflow left unserved.\n"
     "- Constant, period, time, period+time, or stochastic time."),
    ("penalty_down", ("float", "1d_map", "2d_map", "3d_map"), "basics", 0.0, None,
     "[CUR/MWh] Cost of spilling the storage's positive inflow.\n"
     "- Constant, period, time, period+time, or stochastic time."),
    ("is_non_synchronous", ("str",), "network", "no", "yes_no",
     "[yes/no] Whether the discharge counts as non-synchronous generation.\n"
     "- It counts in the **non-synchronous limit** of the groups of the storage's node."),
    ("unit_of_measure", ("str",), "basics", None, None,
     "[text] Unit of the storage's amounts, e.g. kg.\n"
     "- **No value** means the unit of the storage's node.\n"
     "- Set **`unit_conversion`** with it.\n"
     "- It does **not work** with `node_is_the_storage`."),
    ("constraint_charge_coeff", ("1d_map",), "constraint", None, None,
     "[unit of the constraint per MW] Coefficient of the charge in user constraints.\n"
     "- The charge is **measured into the storage**.\n"
     "- Index: constraint name, value: coefficient."),
    ("constraint_discharge_coeff", ("1d_map",), "constraint", None, None,
     "[unit of the constraint per MW] Coefficient of the discharge in user constraints.\n"
     "- The discharge is **measured at the node**.\n"
     "- Index: constraint name, value: coefficient."),
    *_FLOW_CAPACITY_COEFFS,
    ("tie_energy_power_ratio_method", ("str",), "investment", None, "tie_energy_power_ratio_methods",
     "[choice] Whether the energy and flow capacities are invested and retired together.\n"
     "- `tie_by_unit_size`: they go **together**, in the ratio of `unit_size_energy` to `unit_size_flow`.\n"
     "- `not_tied`: each goes **on its own**.\n"
     "- **No value**: they are tied unless both `invest_cost_energy` and `invest_cost_flow` are given."),
    ("unit_conversion", ("float",), "basics", None, None,
     "[node unit per storage unit] How many node units one storage unit is, e.g. 0.0333 MWh/kg for hydrogen.\n"
     "- It is needed **only** when `unit_of_measure` differs from the node's.\n"
     "- The conversion is **lossless**, and `efficiency` holds the losses.\n"
     "- Constant."),
)
_PROFILE_TARGET_TEXT = (
    "[choice] What the profile limits.\n"
    "- `state` (default): the **storage state**, as a share of the energy capacity.\n"
    "- `charge`: the **charge** into the storage, as a share of the flow capacity times availability.\n"
    "- `discharge`: the **discharge** at the node, as a share of the flow capacity times availability.\n"
    "- `charge` and `discharge` work **only** for the built-in storage methods.")
#: ``(name, types, default, value list, description)`` of the ``reserve__upDown__storage`` parameters (group
#: reserve), as the unit version's.
_V85_STORAGE_RESERVE: tuple[tuple, ...] = (
    ("increase_reserve_ratio", ("float",), None, None,
     "[-] Share of the storage's flows at the node added to the reserve requirement, e.g. 0.05.\n"
     "- The flows are its **discharge** and its **charging draw**.\n"
     "- It counts for **upward and downward** reserve alike.\n"
     "- Constant."),
    ("is_enabled", ("str",), "yes", "yes_no",
     "[yes/no] Whether the entity is in the model.\n"
     "- `no` **leaves it out** without deleting the entity."),
    ("large_failure_ratio", ("float",), None, None,
     "[-] Share of the storage's flow whose loss the reserve must cover, e.g. 1.\n"
     "- **Works only** with a `reserve_method` that has `large_failure`.\n"
     "- Upward reserve covers its **discharge**, downward reserve its **charging draw**.\n"
     "- Its **own reserve** does not count.\n"
     "- Constant."),
    ("max_share", ("float",), None, None,
     "[-] Largest share of the storage's flow capacity at the node held as this reserve, e.g. 0.1.\n"
     "- **No value** means the storage offers no reserve.\n"
     "- Constant."),
    ("reliability", ("float",), 1.0, None,
     "[-] Share of the reserve that counts toward the requirement, e.g. 0.9.\n"
     "- Use it for reserve sources that are **not fully trusted**.\n"
     "- Constant."),
)
_NODE_TYPE_TEXT = (
    "[choice] Role of the node.\n"
    "- `balance` (default): the node **balances** in every time step, and storages link to it.\n"
    "- `balance_within_period`: the node balances **over each period**, e.g. an annual gas budget.\n"
    "- `commodity`: the node is a **priced source or sink** without a balance, e.g. fuel imports.")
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
        **{("reserve__upDown__storage", name): {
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
    from flextool.update_flextool.extensions import resolve_description

    schema = json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8"))
    for row in schema["parameter_definitions"]:
        if row[0] == cls and row[1] == name:
            fields = {"description": resolve_description(row[4]),  # a database at 85 has every extension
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
            # A database without the old definition: the shipped definition.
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
    u = max(_values(e)) or V85_UNITSIZE_FALLBACK
    return u, _scaled(e, lambda x: _count_of(x, u))


def _cancels(value) -> bool:
    """Whether a parsed value only cancels the one of a lower alternative: null, or a Map without entries."""
    return value is None or (isinstance(value, Map) and not len(value.indexes))


def given_unit_sizes(rows: dict) -> dict:
    """``{alternative: virtual_unitsize}`` of the parsed *rows*, ``None`` where the row gives no unit size (null, 0 or
    less): the engine ignored such a value, but the row still hid the one of a lower alternative."""
    return {alt: v if isinstance(v, (int, float)) and v > 0 else None for alt, v in rows.items()}


def given_existing(rows: dict) -> dict:
    """The parsed ``existing`` *rows* ``{alternative: value}`` with the null entries of a period map as FlexTool 4.7 read
    them: 0.  A map of null entries only is the constant 0: 4.7 read 0 in the periods it leaves out too, which a map
    must name since 4.8.0."""
    out = {}
    for alt, value in rows.items():
        if isinstance(value, Map) and any(x is None for x in value.values):
            value = 0.0 if all(x is None for x in value.values) else Map(
                list(value.indexes), [0.0 if x is None else x for x in value.values], index_name=value.index_name)
        out[alt] = value
    return out


def _old_size(scenario, vu: dict, ex: dict):
    """``(unit size, existing capacity or None)`` of a storage node before v85 in a scenario (its alternatives); *vu*
    as :func:`given_unit_sizes`, *ex* as :func:`given_existing`."""
    unit, existing = winning_value(scenario, vu), winning_value(scenario, ex)
    if unit is not None:
        return unit, _times(existing, unit)
    return _capacity_form(existing)[0], existing


def _new_size(scenario, u: dict, n: dict):
    unit, count = winning_value(scenario, u), winning_value(scenario, n)
    return unit, (_times(count, unit) if unit is not None else count)


def _hiding_alternative(scenario, vu: dict) -> str | None:
    """The alternative whose ``virtual_unitsize`` row gives none (:func:`given_unit_sizes`) and hides the unit size of a
    lower alternative in *scenario*; ``None`` without one."""
    alt = winning_alternative(scenario, vu)
    if alt is None or vu[alt] is not None:
        return None
    return alt if any(vu.get(a) is not None for a in scenario[:scenario.index(alt)]) else None


def _hidden_unit_size(alt: str, vu: dict, ex: dict, scenarios) -> tuple | None:
    """The unit size and count to write in *alt* where it is a :func:`_hiding_alternative`: the capacity form of the
    ``existing`` read there.  ``None`` when it hides nothing, or when the scenarios whose ``virtual_unitsize`` row is
    this one need different values (they are reported)."""
    wanted, hides = [], False
    for s in scenarios:
        if winning_alternative(s, vu) != alt:
            continue
        e_alt = winning_alternative(s, ex)
        if e_alt is not None and s.index(e_alt) > s.index(alt):
            continue  # the capacity form in the higher alternative wins
        hides = hides or _hiding_alternative(s, vu) is not None
        wanted.append(_capacity_form(ex.get(e_alt)))
    if hides and all(_same(u, wanted[0][0]) and _same(n, wanted[0][1]) for u, n in wanted):
        return wanted[0]
    return None


def v85_sizes(vu: dict, ex: dict, storage_alts: list[str], scenarios: dict[str, list[str]]):
    """The unit sizes and counts of one storage node, per alternative.

    *vu* and *ex*: ``{alternative: value}`` of its ``virtual_unitsize`` (:func:`given_unit_sizes`) and ``existing``
    (:func:`given_existing`; a null or an empty Map cancels a lower alternative's value and stays as it is).
    *storage_alts*: the alternatives where its ``node_type`` is storage.  *scenarios*: ``{scenario: [alternative,
    ...]}`` (lowest rank first) in which it is a storage.

    Returns ``(u, n, changed)``: ``{alternative: unit_size_energy}``, ``{alternative: number_of_existing_storages}``
    and ``[(scenario, (old unit size, old capacity), (new unit size, new capacity))]`` for each scenario whose LP
    changes.  The rules: a ``virtual_unitsize`` is the unit size; an ``existing`` is a count where a
    ``virtual_unitsize`` resolves with it in every scenario it wins, else a capacity (unit size its largest value,
    count its share of it); a ``virtual_unitsize`` above a capacity-form ``existing`` also writes that ``existing``
    as its count; a ``virtual_unitsize`` without a unit size (null, 0) above one with it gets the capacity form of the
    ``existing`` read there; where nothing gives a unit size, 1000 goes to the alternative that makes the node a storage."""
    u: dict = {alt: v for alt, v in vu.items() if v is not None}
    n: dict = {}
    for alt, e in ex.items():
        # A higher row that hides the unit size gets this capacity itself (below): its scenarios do not count here.
        forms = {winning_value(s, vu) is not None for s in scenarios.values() if winning_alternative(s, ex) == alt
                 and _hiding_alternative(s, vu) not in s[s.index(alt) + 1:]}
        if vu.get(alt) is not None or forms == {True}:
            n[alt] = e
        else:
            u_cap, n[alt] = _capacity_form(e)
            # A cancelled existing hides no unit size of a lower alternative.
            if not _cancels(e) or all(winning_value(s[:s.index(alt) + 1], vu) is None
                                      for s in scenarios.values() if alt in s):
                u[alt] = u_cap
    for alt, v in vu.items():
        if v is None and alt not in ex and (size := _hidden_unit_size(alt, vu, ex, scenarios.values())) is not None:
            u[alt], n[alt] = size
    for alt, v in vu.items():
        if v is None or alt in ex:
            continue
        below = set()
        for s in scenarios.values():
            if alt not in s or winning_alternative(s, vu) != alt:
                continue
            e_win = winning_alternative(s, ex)
            if e_win is not None and s.index(e_win) < s.index(alt) and not _same(winning_value(s, n), ex[e_win]):
                below.add(e_win)
        if len(below) == 1:
            n[alt] = ex[below.pop()]
    for s in scenarios.values():
        if winning_alternative(s, u) is None:
            t = winning_alternative(s, storage_alts)
            if t is not None:
                u.setdefault(t, V85_UNITSIZE_FALLBACK)
    changed = []
    for name, s in scenarios.items():
        old, new = _old_size(s, vu, ex), _new_size(s, u, n)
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


def _fmt(x) -> str:
    """A parsed value for a message: numbers ``:g``, Maps as ``{index: value, ...}`` (nested too)."""
    if isinstance(x, Map):
        return "{" + ", ".join(f"{i}: {_fmt(v)}" for i, v in zip(x.indexes, x.values)) + "}"
    if x is None:
        return "none"
    return f"{x:g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def _add_value(db, cls: str, byname: tuple, name: str, alternative: str, parsed=None, *, pv=None) -> None:
    if pv is not None:
        val, typ = pv["value"], pv["type"]
    else:
        val, typ = to_database(parsed)
    db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                           alternative_name=alternative, value=val, type=typ)


def _changed_places(changed) -> list[tuple[str, tuple, tuple]]:
    """``[(place, old, new)]`` of the *changed* of :func:`v85_sizes` for the note: a scenario, or the scenarios to which an
    alternative in no scenario could be added (keys ``(scenario, alternative)``), those that change without it left
    out and those with the same change on one line."""
    out = [(f"in {scenarios_text([key])}", old, new) for key, old, new in changed if not isinstance(key, tuple)]
    real = {key for key, _old, _new in changed if not isinstance(key, tuple)}
    added: dict[tuple, tuple] = {}
    for key, old, new in changed:
        if isinstance(key, tuple) and key[0] not in real:
            _old, _new, names = added.setdefault((key[1], *map(_fmt, (*old, *new))), (old, new, []))
            names.append(key[0])
    return out + [(f"if alternative {alt} (in no scenario now) is added to {scenarios_text(names)}", old, new)
                  for (alt, *_texts), (old, new, names) in added.items()]


def _v85_storages(db, *, rerun: bool) -> None:
    """Part 2 of v85: the storages, their values and profiles (see the module docstring).  An alternative with a size
    that no scenario of the storage has is planned as the highest one of each scenario it could be added to.  Without
    the node definition ``storage_binding_method`` nothing is done: on a *rerun* (the ``storage`` class was there
    before the step) that is recorded as already applied; a database that never had the definition (a minimal one) has
    no storage data to move.  No commit."""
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
    scenarios = scenario_alternatives(db)
    node_default, node_rows = entity_activity(db, "node")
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
                                node_rows.get(byname, {}))
        for alt, active in sorted(activity.items()):
            db.add_entity_alternative(entity_class_name="storage", entity_byname=byname, alternative_name=alt,
                                      active=active)
        for alt in storage_alts[node]:
            _add_value(db, "storage", byname, "storage_method", alt, V85_MIGRATED_METHOD)
        for old, new in V85_MOVED.items():
            for alt, pv in sorted(moved[old].get(node, {}).items()):
                _add_value(db, "storage", byname, new, alt, pv=pv)
        vu = given_unit_sizes({a: pv["parsed_value"] for a, pv in vu_rows.get(node, {}).items()})
        ex = given_existing({a: pv["parsed_value"] for a, pv in ex_rows.get(node, {}).items()})
        node_type = {a: pv["parsed_value"] for a, pv in types[node].items()}

        def is_storage(alts) -> bool:
            return (winning_value(alts, node_rows.get(byname, {}), node_default)
                    and winning_value(alts, node_type, default_type) == "storage")

        here = {s: alts for s, alts in scenarios.items() if is_storage(alts)}
        added = {(s, a): [*alts, a] for a in {**vu, **ex} if not any(a in alts for alts in here.values())
                 for s, alts in scenarios.items() if a not in alts and is_storage([*alts, a])}
        off = sorted(name for name, alts in scenarios.items()
                     if (name in here) != winning_value(alts, activity, False))
        if off:
            notes.append(f"  storage {node} in {scenarios_text(off)}: active where it was not, or the reverse "
                         "(node_type and the node's own activity sit in alternatives no single list reproduces)")
        u, n, changed = v85_sizes(vu, ex, storage_alts[node], {**here, **added})
        for alt, value in sorted(u.items()):
            _add_value(db, "storage", byname, "unit_size_energy", alt, float(value))
        for alt, value in sorted(n.items()):
            _add_value(db, "storage", byname, "number_of_existing_storages", alt, value)
        for where, old, new in _changed_places(changed):
            notes.append(f"  storage {node} {where}: unit size {_fmt(old[0])} -> {_fmt(new[0])}, "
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


#: The storage texts that came from the node and named ``invest_cost``, the generic investment methods or the node's
#: availability.
_INVEST_COSTS = "the invest costs (invest_cost_energy and a built-in storage's invest_cost_flow)"
_STORAGE_TEXT_EDITS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("storage", "invest_cost_energy"): (
        ("Overnight investment cost of new storage capacity.",
         "Overnight investment cost of new energy capacity of the storage."),
        ("each replacement at the invest_cost of the period", "each replacement at the invest_cost_energy of the "
                                                              "period"),
        ("comes online) is used.", "comes online) is used. A built-in storage's flow capacity has its own invest cost "
                                   "(invest_cost_flow); tie_energy_power_ratio_method, else the invest costs given, "
                                   "decides whether the parts are invested together.")),
    ("storage", "availability"): (
        ("Fraction of capacity available for storage. Constant, period, time, period+time or stochastic time.",
         "Availability of the flow (power) capacity in each step. A built-in storage's flow limits use availability "
         "x the flow capacity (round_trip_combined_limit: charge + discharge together at most that; the other "
         "methods: each direction), and its charge and discharge profiles are shares of it; "
         "node_is_the_storage flows through its units and connections, which have their own availability. It does "
         "not limit the energy capacity: stored energy stays stored while the storage cannot charge or discharge. "
         "It also scales the state profiles (storage__profile with profile_target state: a share of the energy "
         "capacity x availability). Constant, period, time or period+time; stochastic time for node_is_the_storage "
         "only (a built-in storage's flow capacity takes none)."),),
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
         "[choice] Whether the storage may invest and retire, and with which limits.\n"
         "- `not_allowed` (default): the storage **cannot** invest or retire.\n"
         "- `invest_...`, `retire_...`, `invest_retire_...`: the storage may **invest**, **retire** or both.\n"
         "- `..._period`, `..._total`, `..._period_total`: the **limits** apply per period, in total or both.\n"
         "- `..._no_limit`: the storage invests or retires **without limits**.\n"
         "- `cumulative_limits`: `cumulative_min_capacity` and `cumulative_max_capacity` **bound** the capacity in service.\n"
         "- The limits count the **energy capacity**, and the flow capacity follows the same method."),),
    ("storage", "storage_state_reference_value"): (
        ("Requires 'use_reference_value' in 'storage_solve_horizon_method'.",
         "Requires 'use_reference_value' in 'storage_solve_horizon_method' (without it the value is not used, note "
         "W-0319)."),),
}


#: ``{(class, parameter): ((old text, new text), ...)}``: the parts of the shipped descriptions that name ``exact``,
#: of the unit ``availability`` text that described the derating of the units online (FlexTool 4.7.3 derates the
#: built capacity instead) and of the storage texts that came from the node (:data:`_STORAGE_TEXT_EDITS`).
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
    **_STORAGE_TEXT_EDITS,
}


def v85_edited_text(key: tuple[str, str], text: str) -> str:
    """*text* of the definition *key* (its class and name at data version 85) with the parts of
    :data:`V85_TEXT_EDITS` replaced where it has them (:func:`~.common.edited_text`)."""
    return edited_text(V85_TEXT_EDITS.get(key, ()), text)


def _v85_text_edits(db) -> None:
    """The descriptions of :data:`V85_TEXT_EDITS` (:func:`~.common._apply_text_edits`).  Idempotent."""
    _apply_text_edits(db, V85_TEXT_EDITS)


def _v85_transfer_method_rename(db) -> None:
    """The connection and group ``transfer_method`` member ``exact`` becomes ``exclusive_mip``, the name the built-in
    ``storage_method`` ``round_trip_exclusive_mip`` uses: the authored values first (while the old member exists), then the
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
