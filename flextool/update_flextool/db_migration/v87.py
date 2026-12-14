"""Data version 87 (FlexTool 4.8.0, after data versions 85 and 86): one step, :func:`_migrate_v87_schema_batch`, made
of one part per feature.  The parts: the compliance fees of the priced limits on user constraints
(``constraint.fee_above`` / ``fee_below``), on profiles (``unit__node__profile``, ``connection__profile``,
``storage__profile``), on flow-group limits (``flowGroup.fee_above_max_cumulative_flow`` …) and on the CO2 caps
(``group.fee_above_co2_max_period`` / ``fee_above_co2_max_total``), the stochastic commodity price
(``commodity.price`` takes a stochastic-time map), the storage balance windows (``storage.storage_balance_window``,
``group.storage_balance_window``), the window limits (``flowGroup.flow_window`` / ``max_window_flow`` /
``min_window_flow``, ``constraint_period_method`` window_total with ``constraint.constraint_window``) and the max
holding time (``storage_max_advance_time``, ``storage_max_delay_time`` on storage and group); last, the long
descriptions laid out as a summary line with bullet lines and paragraphs (:mod:`.v87_layout`).  The step is run by
``db_migration``."""
from __future__ import annotations

from flextool.update_flextool.db_migration.common import (
    _append_list_members,
    _apply_text_edits,
    _commit_step,
    _ensure_parameter_group,
    _pdef_or_none,
    _replace_text_pairs,
)
from flextool.update_flextool.db_migration._repair_early_examples import repair_early_examples
from flextool.update_flextool.db_migration.v77 import _v77_union_types
from flextool.update_flextool.db_migration.v87_layout import V87_DESCRIPTION_LAYOUT


# --- compliance fees on user constraints --------------------------------------------------------------------------

#: The fee value types: a constant, a period or time map, a period + time map or a tier ladder (a map over ``tier``
#: of price and quantity), a period + tier ladder.
_FEE_TYPES: tuple[str, ...] = ("float", "1d_map", "2d_map", "3d_map")

#: The end of the fee texts of the user constraints: the fee values, then the shapes (one paragraph).
_FEE_SHAPES = (
    "\n\n"
    "- Not set or inf: no fee.\n"
    "- 0: free (on a hard side, with a warning).\n"
    "- A negative fee is an error.\n"
    "\n"
    "Constant, period, time or period + time (time only on a constraint with a row per time step), or a fee "
    "ladder: a map over 'tier' of price and quantity, optionally under 'period'. A ladder's prices must not "
    "decrease from one tier to the next; each tier's quantity is in the constraint's own unit (per year on a period "
    "row); beyond a finite last tier the side is hard.")
_FEE_ABOVE_TEXT = (
    "[CUR per unit of the constraint] Compliance fee for the left side of the user constraint going above its "
    "constant: the row may exceed the constant at this price per unit of excess.\n"
    "\n"
    "The fee is per hour on a row per time step and per year on a period row.\n"
    "\n"
    "- less_than or equal constraint: it makes the limit soft.\n"
    "- greater_than constraint: it prices going above the target." + _FEE_SHAPES)
_FEE_BELOW_TEXT = (
    "[CUR per unit of the constraint] Compliance fee for the left side of the user constraint staying below its "
    "constant: the row may fall short of the constant at this price per unit of shortfall.\n"
    "\n"
    "The fee is per hour on a row per time step and per year on a period row (e.g. an alternative compliance "
    "payment of a renewable portfolio standard).\n"
    "\n"
    "- greater_than or equal constraint: it makes the limit soft.\n"
    "- less_than constraint: it prices staying below the target." + _FEE_SHAPES)

#: ``(class, name, description, parameter group, group colour, group priority)`` of each fee definition.
V87_FEE_DEFINITIONS: tuple[tuple[str, str, str, str, str, int], ...] = (
    ("constraint", "fee_above", _FEE_ABOVE_TEXT, "constraint", "a36784", 70),
    ("constraint", "fee_below", _FEE_BELOW_TEXT, "constraint", "a36784", 70),
)


def _v87_priced_limits_definitions(db) -> None:
    """The fee definitions of the priced limits (no default, no value written; results unchanged without a fee).  An
    existing definition keeps its fields.  Idempotent; no commit."""
    for cls, name, text, group, colour, priority in V87_FEE_DEFINITIONS:
        if not db.get_item("entity_class", name=cls) or _pdef_or_none(db, cls, name) is not None:
            continue
        _ensure_parameter_group(db, group, colour, priority)
        db.add_parameter_definition(entity_class_name=cls, name=name, parameter_type_list=_FEE_TYPES,
                                    parameter_group_name=group, description=text)


# --- compliance fees on profiles ----------------------------------------------------------------------------------

#: The end of the profile fee texts: the fee values, then the shapes (one paragraph).
_PROFILE_FEE_SHAPES = (
    "\n\n"
    "- Not set or inf: no fee.\n"
    "- 0: free (on a hard side, with a warning).\n"
    "- A negative fee is an error.\n"
    "\n"
    "Constant, period, time or period + time, or a fee ladder: a map over 'tier' of price and quantity, optionally "
    "under 'period'. A ladder's prices must not decrease from one tier to the next; beyond a finite last tier the "
    "side is hard.")
_FLOW_FEE_ABOVE_TEXT = (
    "[CUR/MWh] Compliance fee for the flow going above the profile (profile × availability × capacity): the flow "
    "may exceed it at this price per MWh. Tier quantities in MW.\n"
    "\n"
    "- upper_limit or fixed profile: it makes the limit soft (reserve held above the profile counts too).\n"
    "- lower_limit or none profile: it prices going above the target." + _PROFILE_FEE_SHAPES)
_FLOW_FEE_BELOW_TEXT = (
    "[CUR/MWh] Compliance fee for the flow staying below the profile (profile × availability × capacity): the flow "
    "may fall short at this price per MWh. Tier quantities in MW.\n"
    "\n"
    "- upper_limit profile: it is a curtailment cost (it scales with the invested capacity, and reserve held in the "
    "headroom counts as curtailment).\n"
    "- lower_limit or fixed profile: it makes the limit soft.\n"
    "- none profile: it prices staying below the target." + _PROFILE_FEE_SHAPES)
_STORAGE_FEE_ABOVE_TEXT = (
    "[CUR/MWh per hour (state) or CUR/MWh (charge, discharge)] Compliance fee for going above the profile: per MWh "
    "of storage level above the profile held for an hour (profile_target state), or per MWh of charge or discharge "
    "above it.\n"
    "\n"
    "Tier quantities in MWh (state) or MW.\n"
    "\n"
    "- upper_limit or fixed profile: it makes the limit soft.\n"
    "- lower_limit or none profile: it prices going above the target (e.g. a rule curve)." + _PROFILE_FEE_SHAPES)
_STORAGE_FEE_BELOW_TEXT = (
    "[CUR/MWh per hour (state) or CUR/MWh (charge, discharge)] Compliance fee for staying below the profile: per "
    "MWh of storage level below the profile held for an hour (profile_target state), or per MWh of charge or "
    "discharge below it.\n"
    "\n"
    "Tier quantities in MWh (state) or MW.\n"
    "\n"
    "- lower_limit or fixed profile: it makes the limit soft.\n"
    "- upper_limit or none profile: it prices staying below the target (e.g. a rule curve)." + _PROFILE_FEE_SHAPES)

#: ``(class, name, description)`` of each profile fee definition (in the group ``basics`` of ``profile_method``).
V87_PROFILE_FEE_DEFINITIONS: tuple[tuple[str, str, str], ...] = tuple(
    (cls, f"fee_{side}", text)
    for cls, above, below in (("unit__node__profile", _FLOW_FEE_ABOVE_TEXT, _FLOW_FEE_BELOW_TEXT),
                              ("connection__profile", _FLOW_FEE_ABOVE_TEXT, _FLOW_FEE_BELOW_TEXT),
                              ("storage__profile", _STORAGE_FEE_ABOVE_TEXT, _STORAGE_FEE_BELOW_TEXT))
    for side, text in (("above", above), ("below", below)))


def _v87_plb_profile_fee_definitions(db) -> None:
    """The compliance fee definitions of the profile links (no default, no value written; results unchanged
    without a fee).  An existing definition keeps its fields.  Idempotent; no commit."""
    for cls, name, text in V87_PROFILE_FEE_DEFINITIONS:
        if not db.get_item("entity_class", name=cls) or _pdef_or_none(db, cls, name) is not None:
            continue
        _ensure_parameter_group(db, "basics", "6fa8c7", 10)
        db.add_parameter_definition(entity_class_name=cls, name=name, parameter_type_list=_FEE_TYPES,
                                    parameter_group_name="basics", description=text)


# --- compliance fees on flow-group limits ------------------------------------------------------------------------

_FEE_MAX_CUMULATIVE_TEXT = (
    "[CUR/MWh] Fee for each MWh of net flow into the group above `max_cumulative_flow`, instead of a hard limit.\n"
    "- **No value** or `inf` keeps the limit hard, and 0 removes the limit.\n"
    "- The fee is paid on the **realized** excess of each period.\n"
    "- A **fee ladder** prices each tier, and its prices must not decrease.\n"
    "- Constant, period, or a ladder: a map over tier of price and quantity, optionally under period.")
_FEE_MIN_CUMULATIVE_TEXT = (
    "[CUR/MWh] Fee for each MWh of net flow into the group below `min_cumulative_flow`, e.g. a take-or-pay payment.\n"
    "- **No value** or `inf` keeps the limit hard, and 0 removes the limit.\n"
    "- The fee is paid on the **realized** shortfall of each period.\n"
    "- A **fee ladder** prices each tier, and its prices must not decrease.\n"
    "- Constant, period, or a ladder: a map over tier of price and quantity, optionally under period.")
_FEE_MAX_INSTANT_TEXT = (
    "[CUR/MWh] Fee for each MWh of net flow into the group above `max_instant_flow`, e.g. a soft import cap.\n"
    "- **No value** or `inf` keeps the limit hard, and 0 removes the limit.\n"
    "- The fee is paid on the excess **in each time step**.\n"
    "- A **fee ladder** prices each tier, and its prices must not decrease.\n"
    "- Constant, period, time, period+time, or a ladder over tier of price and quantity, optionally under period.")
_FEE_MIN_INSTANT_TEXT = (
    "[CUR/MWh] Fee for each MWh of net flow into the group below `min_instant_flow`, instead of a hard limit.\n"
    "- **No value** or `inf` keeps the limit hard, and 0 removes the limit.\n"
    "- The fee is paid on the shortfall **in each time step**.\n"
    "- A **fee ladder** prices each tier, and its prices must not decrease.\n"
    "- Constant, period, time, period+time, or a ladder over tier of price and quantity, optionally under period.")

#: ``(class, name, description, parameter group, group colour, group priority)`` of each flow-group fee definition.
V87_FLOWGROUP_FEE_DEFINITIONS: tuple[tuple[str, str, str, str, str, int], ...] = (
    ("flowGroup", "fee_above_max_cumulative_flow", _FEE_MAX_CUMULATIVE_TEXT, "flow_limit", "d9bf96", 55),
    ("flowGroup", "fee_below_min_cumulative_flow", _FEE_MIN_CUMULATIVE_TEXT, "flow_limit", "d9bf96", 55),
    ("flowGroup", "fee_above_max_instant_flow", _FEE_MAX_INSTANT_TEXT, "flow_limit", "d9bf96", 55),
    ("flowGroup", "fee_below_min_instant_flow", _FEE_MIN_INSTANT_TEXT, "flow_limit", "d9bf96", 55),
)


def _v87_flowgroup_fee_definitions(db) -> None:
    """The flow-group fee definitions of the priced limits (no default, no value written; results unchanged without a
    fee).  An existing definition keeps its fields.  Idempotent; no commit."""
    for cls, name, text, group, colour, priority in V87_FLOWGROUP_FEE_DEFINITIONS:
        if not db.get_item("entity_class", name=cls) or _pdef_or_none(db, cls, name) is not None:
            continue
        _ensure_parameter_group(db, group, colour, priority)
        db.add_parameter_definition(entity_class_name=cls, name=name, parameter_type_list=_FEE_TYPES,
                                    parameter_group_name=group, description=text)


# --- compliance fees on the CO2 caps -----------------------------------------------------------------------------

_CO2_FEE_PERIOD_TEXT = (
    "[CUR/tCO2] Fee for each tonne of the group's CO2 above `co2_max_period`, instead of a hard cap.\n"
    "- **No value** or `inf` keeps the cap hard, and 0 removes the cap.\n"
    "- The CO2 price of the cap is **at most** the fee.\n"
    "- A **fee ladder** prices each tier, and its prices must not decrease.\n"
    "- Constant, period, or a ladder: a map over tier of price and quantity, optionally under period.")
_CO2_FEE_TOTAL_TEXT = (
    "[CUR/tCO2] Fee for each tonne of the group's CO2 above `co2_max_total`, instead of a hard cap.\n"
    "- **No value** or `inf` keeps the cap hard, and 0 removes the cap.\n"
    "- The CO2 price of the cap is **at most** the fee.\n"
    "- A **fee ladder** prices each tier, and its prices must not decrease.\n"
    "- Constant, or a ladder: a map over tier of price and quantity.")

#: ``(class, name, description, type list)`` of each CO2-cap fee definition (in the group ``emission``).
V87_CO2_FEE_DEFINITIONS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("group", "fee_above_co2_max_period", _CO2_FEE_PERIOD_TEXT, _FEE_TYPES),
    ("group", "fee_above_co2_max_total", _CO2_FEE_TOTAL_TEXT, ("float", "2d_map")),
)


def _v87_pld_co2_fee_definitions(db) -> None:
    """The compliance fee definitions of the CO2 caps (no default, no value written; results unchanged without a
    fee).  An existing definition keeps its fields.  Idempotent; no commit."""
    for cls, name, text, types in V87_CO2_FEE_DEFINITIONS:
        if not db.get_item("entity_class", name=cls) or _pdef_or_none(db, cls, name) is not None:
            continue
        _ensure_parameter_group(db, "emission", "8cbb8a", 45)
        db.add_parameter_definition(entity_class_name=cls, name=name, parameter_type_list=types,
                                    parameter_group_name="emission", description=text)


# --- stochastic commodity price ----------------------------------------------------------------------------------

#: The type list ``commodity.price`` is widened to (a union: a type the database already allows stays).
V87_COMMODITY_PRICE_TYPES: tuple[str, ...] = ("float", "1d_map", "3d_map")

_V87_COMMODITY_PRICE_TEXT_EDITS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("commodity", "price"): (
        ("Price of the commodity. Constant, period or time.",
         "Price of the commodity. Constant, period, time or stochastic time. A stochastic-time price is read "
         "per forecast when a node of the commodity is in a group with include_stochastics; otherwise every "
         "forecast reads the price of the realized branch."),),
    ("group", "include_stochastics"): (
        ("Includes the stochastic branches to be used for the nodes/units/connections in this group",
         "Includes the stochastic branches to be used for the nodes/units/connections in this group (a node of a "
         "commodity in the group also makes the commodity's stochastic-time price per forecast)"),),
}


def _v87_scp_commodity_price(db) -> None:
    """``commodity.price``: the type list gains ``3d_map`` (stochastic time) and the description says so; the
    description of ``group.include_stochastics`` names the commodity price (a description the user edited keeps its
    other text).  No value is rewritten; results unchanged: no marker.  Idempotent; no commit."""
    pdef = _pdef_or_none(db, "commodity", "price")
    if pdef is not None:
        union = _v77_union_types(pdef["parameter_type_list"], V87_COMMODITY_PRICE_TYPES)
        if tuple(pdef["parameter_type_list"] or ()) != union:
            db.update_parameter_definition(id=pdef["id"], parameter_type_list=union)
    _apply_text_edits(db, _V87_COMMODITY_PRICE_TEXT_EDITS)


# --- time windows: storage balance window ------------------------------------------------------------------------

#: The end of the window-length texts: where windows run, then the shapes.
_WINDOW_RULES = (
    "\n\n"
    "- Windows run from the first step of the timeline or, on a timeline of date-time steps, from midnight (a "
    "multiple of 24 h) or Monday 00:00 (a multiple of 168 h).\n"
    "- A gap in the timeline ends a window.\n"
    "- A window boundary inside a time step is an error.\n"
    "\n"
    "Constant or period. Not set: no window.")
_BALANCE_WINDOW_STORAGE_TEXT = (
    "[hours] Length of a storage balance window: the storage ends each window where it started.\n"
    "- **No value** means no window.\n"
    "- It does **not work** with `bind_intraperiod_blocks`.\n"
    "- Constant or period.")
_BALANCE_WINDOW_GROUP_TEXT = (
    "[hours] Length of a balance window of the group's storages together: their summed state ends where it started.\n"
    "- One storage may end a window **lower** and another higher.\n"
    "- **No value** means no window.\n"
    "- It does **not work** with `bind_intraperiod_blocks`.\n"
    "- Constant or period.")

#: ``(class, name, description, parameter group, group colour, group priority)`` of the window definitions.
V87_WINDOW_DEFINITIONS: tuple[tuple[str, str, str, str, str, int], ...] = (
    ("storage", "storage_balance_window", _BALANCE_WINDOW_STORAGE_TEXT, "storage", "a598c7", 30),
    ("group", "storage_balance_window", _BALANCE_WINDOW_GROUP_TEXT, "storage", "a598c7", 30),
)


def _v87_twa_window_definitions(db) -> None:
    """The time-window definitions (``storage_balance_window`` on storage and group; no default, no value written:
    results unchanged without a window).  An existing definition keeps its fields.  Idempotent; no commit."""
    for cls, name, text, group, colour, priority in V87_WINDOW_DEFINITIONS:
        if not db.get_item("entity_class", name=cls) or _pdef_or_none(db, cls, name) is not None:
            continue
        _ensure_parameter_group(db, group, colour, priority)
        db.add_parameter_definition(entity_class_name=cls, name=name, parameter_type_list=("float", "1d_map"),
                                    parameter_group_name=group, description=text)


# --- time windows: window flow limits and window_total user constraints ------------------------------------------

_FLOW_WINDOW_TEXT = (
    "[hours] Length of the windows of `max_window_flow` and `min_window_flow`.\n"
    "- The average net flow into the group over **each window** is limited.\n"
    "- **Needs** `max_window_flow` or `min_window_flow`.\n"
    "- Windows run from the first step, or on a date-time timeline from **midnight** (24 h) or Monday (168 h "
    "multiples).\n"
    "- **No value** means no window.\n"
    "- Constant or period.")
_MAX_WINDOW_FLOW_TEXT = (
    "[MW] Largest average net flow into the group over each window of `flow_window` hours.\n"
    "- **Needs** `flow_window`.\n"
    "- The value at a window's **first time step** applies to the whole window.\n"
    "- It works **together with** `max_cumulative_flow` and `max_instant_flow`.\n"
    "- `inf` means **no limit** for that window.\n"
    "- Constant, period, time or period+time.")
_MIN_WINDOW_FLOW_TEXT = (
    "[MW] Smallest average net flow into the group over each window of `flow_window` hours.\n"
    "- **Needs** `flow_window`.\n"
    "- The value at a window's **first time step** applies to the whole window.\n"
    "- It works **together with** `min_cumulative_flow` and `min_instant_flow`.\n"
    "- `-inf` means **no limit** for that window.\n"
    "- Constant, period, time or period+time.")
_CONSTRAINT_WINDOW_TEXT = (
    "[hours] Window length of a user constraint with constraint_period_method window_total: one row per window over "
    "the window's total." + _WINDOW_RULES)

#: ``(class, name, description, type list)`` of the window-limit definitions (parameter groups: flow_limit and
#: constraint, which the schema has).
V87_WINDOW_LIMIT_DEFINITIONS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("flowGroup", "flow_window", _FLOW_WINDOW_TEXT, ("float", "1d_map")),
    ("flowGroup", "max_window_flow", _MAX_WINDOW_FLOW_TEXT,
     ("float", "1d_map", "2d_map")),
    ("flowGroup", "min_window_flow", _MIN_WINDOW_FLOW_TEXT,
     ("float", "1d_map", "2d_map")),
    ("constraint", "constraint_window", _CONSTRAINT_WINDOW_TEXT, ("float", "1d_map")),
)
_WINDOW_LIMIT_GROUPS = {"flowGroup": ("flow_limit", "d9bf96", 55), "constraint": ("constraint", "a36784", 70)}
#: The value list members the window_total part adds.
V87_WINDOW_LIST_MEMBERS: dict[str, tuple[str, ...]] = {"constraint_period_methods": ("window_total",)}
#: ``constraint.constant`` takes a period + time map (a window_total constraint's constant per window).
V87_CONSTANT_TYPES: tuple[str, ...] = ("float", "1d_map", "2d_map")


def _v87_twc_window_limits(db) -> None:
    """The window flow limits (``flowGroup.flow_window``, ``max_window_flow``, ``min_window_flow``) and the window
    user constraints (``constraint_period_methods`` member ``window_total``, ``constraint.constraint_window``,
    ``constraint.constant`` taking a period + time map); no default, no value written: results unchanged without a
    window.  An existing definition keeps its fields.  The descriptions of ``constraint_period_method`` and
    ``constant`` that name the windows are in :data:`.v87_layout.V87_DESCRIPTION_LAYOUT`.  Idempotent; no commit."""
    _v87_window_limit_definitions(db)
    pdef = _pdef_or_none(db, "constraint", "constant")
    if pdef is not None:
        union = _v77_union_types(pdef["parameter_type_list"], V87_CONSTANT_TYPES)
        if tuple(pdef["parameter_type_list"] or ()) != union:
            db.update_parameter_definition(id=pdef["id"], parameter_type_list=union)


def _v87_window_limit_definitions(db) -> None:
    """The window-limit definitions and the ``window_total`` list member a database lacks (an existing definition
    keeps its fields).  Idempotent; no commit."""
    for cls, name, text, types in V87_WINDOW_LIMIT_DEFINITIONS:
        if not db.get_item("entity_class", name=cls) or _pdef_or_none(db, cls, name) is not None:
            continue
        _ensure_parameter_group(db, *_WINDOW_LIMIT_GROUPS[cls])
        db.add_parameter_definition(entity_class_name=cls, name=name, parameter_type_list=types,
                                    parameter_group_name=_WINDOW_LIMIT_GROUPS[cls][0], description=text)
    for name, members in V87_WINDOW_LIST_MEMBERS.items():
        if db.get_item("parameter_value_list", name=name):
            _append_list_members(db, name, members)


# --- time windows: max holding time -----------------------------------------------------------------------------

_ADVANCE_STORAGE_TEXT = (
    "[hours] Longest time energy can be stored above the baseline (load moved earlier).\n"
    "- The **baseline** is `storage_state_reference_value` times the energy capacity.\n"
    "- **No value** means no limit.\n"
    "- Constant or period.")
_DELAY_STORAGE_TEXT = (
    "[hours] Longest time energy can be taken out below the baseline (load moved later).\n"
    "- The **baseline** is `storage_state_reference_value` times the energy capacity.\n"
    "- **No value** means no limit.\n"
    "- Constant or period.")
_ADVANCE_GROUP_TEXT = (
    "[hours] Longest time the group's storages together can hold energy above their baselines (load moved earlier).\n"
    "- The storages need the **same** `storage_binding_method`.\n"
    "- The **baseline** is `storage_state_reference_value` times the energy capacity.\n"
    "- **No value** means no limit.\n"
    "- Constant or period.")
_DELAY_GROUP_TEXT = (
    "[hours] Longest time the group's storages together can stay below their baselines (load moved later).\n"
    "- The storages need the **same** `storage_binding_method`.\n"
    "- The **baseline** is `storage_state_reference_value` times the energy capacity.\n"
    "- **No value** means no limit.\n"
    "- Constant or period.")

#: ``(class, name, description, parameter group, group colour, group priority)`` of the holding-time definitions.
V87_HOLDING_DEFINITIONS: tuple[tuple[str, str, str, str, str, int], ...] = (
    ("storage", "storage_max_advance_time", _ADVANCE_STORAGE_TEXT, "storage", "a598c7", 30),
    ("storage", "storage_max_delay_time", _DELAY_STORAGE_TEXT, "storage", "a598c7", 30),
    ("group", "storage_max_advance_time", _ADVANCE_GROUP_TEXT, "storage", "a598c7", 30),
    ("group", "storage_max_delay_time", _DELAY_GROUP_TEXT, "storage", "a598c7", 30),
)


def _v87_twb_holding_definitions(db) -> None:
    """The max holding time definitions (``storage_max_advance_time``, ``storage_max_delay_time`` on storage and
    group; no default, no value written: results unchanged without one).  The description of
    ``storage.storage_state_reference_value`` that names its use as their baseline is in
    :data:`.v87_layout.V87_DESCRIPTION_LAYOUT`.  An existing definition keeps its fields.  Idempotent; no commit."""
    for cls, name, text, group, colour, priority in V87_HOLDING_DEFINITIONS:
        if not db.get_item("entity_class", name=cls) or _pdef_or_none(db, cls, name) is not None:
            continue
        _ensure_parameter_group(db, group, colour, priority)
        db.add_parameter_definition(entity_class_name=cls, name=name, parameter_type_list=("float", "1d_map"),
                                    parameter_group_name=group, description=text)


# --- the step ---------------------------------------------------------------------------------------------------

def v87_head_additions() -> tuple[set[tuple[str, str]], dict[str, tuple[str, ...]]]:
    """``(definitions, list members)`` the v87 step adds: what a database at 87 must have (on the classes it has).
    The commodity price part adds none (it widens a type list); the window_total part adds a list member."""
    return ({(cls, name) for cls, name, *_rest in (*V87_FEE_DEFINITIONS, *V87_PROFILE_FEE_DEFINITIONS,
                                                   *V87_FLOWGROUP_FEE_DEFINITIONS, *V87_CO2_FEE_DEFINITIONS,
                                                   *V87_WINDOW_DEFINITIONS, *V87_WINDOW_LIMIT_DEFINITIONS,
                                                   *V87_HOLDING_DEFINITIONS)},
            dict(V87_WINDOW_LIST_MEMBERS))


def _v87_definitions(db) -> None:
    """The v87 definitions a database at 87 lacks (``head._refresh_head_schema``); an existing definition keeps its
    fields, no value is written.  Idempotent."""
    _v87_priced_limits_definitions(db)
    _v87_plb_profile_fee_definitions(db)
    _v87_flowgroup_fee_definitions(db)
    _v87_pld_co2_fee_definitions(db)
    _v87_twa_window_definitions(db)
    _v87_window_limit_definitions(db)
    _v87_twb_holding_definitions(db)


def _migrate_v87_schema_batch(db) -> None:
    """All schema changes of database version 87 (v86 -> v87), in one step committed at the end; each part is
    idempotent: the compliance fees on user constraints, on profiles, on flow-group limits and on the CO2 caps,
    ``commodity.price`` taking a stochastic-time map, the storage balance windows, the window flow limits, the
    window_total user constraints and the max holding time; last, the descriptions laid out (by text alone: a
    description the user edited is kept)."""
    _v87_priced_limits_definitions(db)
    _v87_plb_profile_fee_definitions(db)
    _v87_flowgroup_fee_definitions(db)
    _v87_pld_co2_fee_definitions(db)
    _v87_scp_commodity_price(db)
    _v87_twa_window_definitions(db)
    _v87_twc_window_limits(db)
    _v87_twb_holding_definitions(db)
    _replace_text_pairs(db, V87_DESCRIPTION_LAYOUT)
    repair_early_examples(db)
    _commit_step(db, "v87: compliance fees fee_above / fee_below on user constraints, profiles, flow-group limits "
                     "and CO2 caps; commodity.price takes a stochastic-time map; storage_balance_window; window flow "
                     "limits and window_total user constraints; storage_max_advance_time, storage_max_delay_time; "
                     "descriptions laid out in lines")
