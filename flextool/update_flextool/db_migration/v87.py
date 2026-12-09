"""Data version 87 (FlexTool 4.8.0, after data versions 85 and 86): one step, :func:`_migrate_v87_schema_batch`, made
of one part per feature.  The parts: the compliance fees of the priced limits on user constraints
(``constraint.fee_above`` / ``fee_below``), on profiles (``unit__node__profile``, ``connection__profile``,
``storage__profile``), on flow-group limits (``flowGroup.fee_above_max_cumulative_flow`` …) and on the CO2 caps
(``group.fee_above_co2_max_period`` / ``fee_above_co2_max_total``), the stochastic commodity price
(``commodity.price`` takes a stochastic-time map), the storage balance windows (``storage.storage_balance_window``,
``group.storage_balance_window``), the window limits (``flowGroup.flow_window`` / ``max_window_flow`` /
``min_window_flow``, ``constraint_period_method`` window_total with ``constraint.constraint_window``) and the max
holding time (``storage_max_advance_time``, ``storage_max_delay_time`` on storage and group).  The step is run by
``db_migration``."""
from __future__ import annotations

from flextool.update_flextool.db_migration.common import (
    _append_list_members,
    _apply_text_edits,
    _commit_step,
    _ensure_parameter_group,
    _pdef_or_none,
)
from flextool.update_flextool.db_migration.v77 import _v77_union_types


# --- compliance fees on user constraints --------------------------------------------------------------------------

#: The fee value types: a constant, a period or time map, a period + time map or a tier ladder (a map over ``tier``
#: of price and quantity), a period + tier ladder.
_FEE_TYPES: tuple[str, ...] = ("float", "1d_map", "2d_map", "3d_map")

_FEE_SHAPES = (
    "Constant, period, time or period + time (time only on a constraint with a row per time step), or a fee "
    "ladder: a map over 'tier' of price and quantity, optionally under 'period'. A ladder's prices must not "
    "decrease from one tier to the next; each tier's quantity is in the constraint's own unit (per year on a period "
    "row); beyond a finite last tier the side is hard. Not set or inf: no fee. 0: free (on a hard side, with a "
    "warning). A negative fee is an error.")
_FEE_ABOVE_TEXT = (
    "[CUR per unit of the constraint] Compliance fee for the left side of the user constraint going above its "
    "constant: the row may exceed the constant at this price per unit of excess, per hour on a row per time step and "
    "per year on a period row. On a less_than or equal constraint it makes the limit soft; on a greater_than "
    "constraint it prices going above the target. " + _FEE_SHAPES)
_FEE_BELOW_TEXT = (
    "[CUR per unit of the constraint] Compliance fee for the left side of the user constraint staying below its "
    "constant: the row may fall short of the constant at this price per unit of shortfall, per hour on a row per "
    "time step and per year on a period row (e.g. an alternative compliance payment of a renewable portfolio "
    "standard). On a greater_than or equal constraint it makes the limit soft; on a less_than constraint it prices "
    "staying below the target. " + _FEE_SHAPES)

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

_PROFILE_FEE_SHAPES = (
    "Constant, period, time or period + time, or a fee ladder: a map over 'tier' of price and quantity, optionally "
    "under 'period'. A ladder's prices must not decrease from one tier to the next; beyond a finite last tier the "
    "side is hard. Not set or inf: no fee. 0: free (on a hard side, with a warning). A negative fee is an error.")
_FLOW_FEE_ABOVE_TEXT = (
    "[CUR/MWh] Compliance fee for the flow going above the profile (profile × availability × capacity): the flow "
    "may exceed it at this price per MWh. On an upper_limit or fixed profile it makes the limit soft (reserve held "
    "above the profile counts too); on a lower_limit or none profile it prices going above the target. Tier "
    "quantities in MW. " + _PROFILE_FEE_SHAPES)
_FLOW_FEE_BELOW_TEXT = (
    "[CUR/MWh] Compliance fee for the flow staying below the profile (profile × availability × capacity): the flow "
    "may fall short at this price per MWh. On an upper_limit profile it is a curtailment cost (it scales with the "
    "invested capacity, and reserve held in the headroom counts as curtailment); on a lower_limit or fixed profile "
    "it makes the limit soft; on a none profile it prices staying below the target. Tier quantities in MW. "
    + _PROFILE_FEE_SHAPES)
_STORAGE_FEE_ABOVE_TEXT = (
    "[CUR/MWh per hour (state) or CUR/MWh (charge, discharge)] Compliance fee for going above the profile: per MWh "
    "of storage level above the profile held for an hour (profile_target state), or per MWh of charge or discharge "
    "above it. On an upper_limit or fixed profile it makes the limit soft; on a lower_limit or none profile it "
    "prices going above the target (e.g. a rule curve). Tier quantities in MWh (state) or MW. " + _PROFILE_FEE_SHAPES)
_STORAGE_FEE_BELOW_TEXT = (
    "[CUR/MWh per hour (state) or CUR/MWh (charge, discharge)] Compliance fee for staying below the profile: per "
    "MWh of storage level below the profile held for an hour (profile_target state), or per MWh of charge or "
    "discharge below it. On a lower_limit or fixed profile it makes the limit soft; on an upper_limit or none "
    "profile it prices staying below the target (e.g. a rule curve). Tier quantities in MWh (state) or MW. "
    + _PROFILE_FEE_SHAPES)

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

_FLOWGROUP_FEE_SHAPES = (
    "A fee ladder is a map over 'tier' of price and quantity, optionally under 'period'; a ladder's prices must not "
    "decrease from one tier to the next, each tier's quantity is in MW{quantity}, and beyond a finite last tier the "
    "limit is hard. Not set or inf: no fee (the limit stays hard). 0: no limit (with a warning). A negative fee is an "
    "error.")
_FLOWGROUP_CUMULATIVE_TEXT = (
    "[CUR/MWh] Compliance fee for the net flow into the group {going} its {limit}_cumulative_flow: the realized "
    "{gap} of each period costs this fee per MWh{example}, instead of the limit being hard. In a rolling solve or a "
    "chain of solves the fee is settled once from the realized flow of the period. Constant, period or ladder (no "
    "time series). " + _FLOWGROUP_FEE_SHAPES.format(quantity=" of average flow over the period"))
_FLOWGROUP_INSTANT_TEXT = (
    "[CUR/MWh] Compliance fee for the net flow into the group {going} its {limit}_instant_flow: the {gap} costs "
    "this fee per MWh in each time step{example}, instead of the limit being hard. Constant, period, time, "
    "period + time or ladder. " + _FLOWGROUP_FEE_SHAPES.format(quantity=""))

#: ``(class, name, description, parameter group, group colour, group priority)`` of each flow-group fee definition.
V87_FLOWGROUP_FEE_DEFINITIONS: tuple[tuple[str, str, str, str, str, int], ...] = (
    ("flowGroup", "fee_above_max_cumulative_flow",
     _FLOWGROUP_CUMULATIVE_TEXT.format(going="going above", limit="max", gap="excess", example=""),
     "flow_limit", "d9bf96", 55),
    ("flowGroup", "fee_below_min_cumulative_flow",
     _FLOWGROUP_CUMULATIVE_TEXT.format(going="staying below", limit="min", gap="shortfall",
                                       example=" (e.g. the payment of a take-or-pay contract)"),
     "flow_limit", "d9bf96", 55),
    ("flowGroup", "fee_above_max_instant_flow",
     _FLOWGROUP_INSTANT_TEXT.format(going="going above", limit="max", gap="excess", example=" (e.g. a soft import cap)"),
     "flow_limit", "d9bf96", 55),
    ("flowGroup", "fee_below_min_instant_flow",
     _FLOWGROUP_INSTANT_TEXT.format(going="staying below", limit="min", gap="shortfall", example=""),
     "flow_limit", "d9bf96", 55),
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

_CO2_FEE_LADDER = (
    "a fee ladder: a map over 'tier' of price and quantity{period}; a ladder's prices must not decrease from one tier "
    "to the next, each tier's quantity is in {unit}, and beyond a finite last tier the cap is hard. Not set or inf: no "
    "fee (the cap stays hard). 0: no cap (with a warning). A negative fee is an error. The CO2 price of the cap is then "
    "at most the fee.")
_CO2_FEE_PERIOD_TEXT = (
    "[CUR/tCO2] Compliance fee for the group's CO2 emissions going above co2_max_period: each tonne above the cap costs "
    "this fee (e.g. the excess-emission penalty of an emission trading system), instead of the cap being hard. In a "
    "rolling solve or a chain of solves the fee is settled once from the realized emissions of the period. Constant, "
    "period or " + _CO2_FEE_LADDER.format(period=", optionally under 'period'", unit="tCO2/a") + " No time series.")
_CO2_FEE_TOTAL_TEXT = (
    "[CUR/tCO2] Compliance fee for the group's CO2 emissions going above co2_max_total: each tonne above the cap over the "
    "model horizon costs this fee, instead of the cap being hard. In a rolling solve or a chain of solves the fee is "
    "settled once from the realized emissions. Constant or " + _CO2_FEE_LADDER.format(period="", unit="tCO2"))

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

_WINDOW_RULES = (
    " Windows run from the first step of the timeline or, on a timeline of date-time steps, from midnight (a "
    "multiple of 24 h) or Monday 00:00 (a multiple of 168 h); a gap in the timeline ends a window; a window boundary "
    "inside a time step is an error. Constant or period. Not set: no window.")
_BALANCE_WINDOW_STORAGE_TEXT = (
    "[hours] Storage balance window: the storage state at the end of each window of this many hours equals its state "
    "at the start of the window (a cycle per window, on top of storage_binding_method). Not with "
    "bind_intraperiod_blocks." + _WINDOW_RULES)
_BALANCE_WINDOW_GROUP_TEXT = (
    "[hours] Storage balance window of the group: the summed state of the group's storages (group__storage) at the end "
    "of each window of this many hours equals the sum at the start of the window; a storage may end a window lower "
    "and another higher. Not with bind_intraperiod_blocks." + _WINDOW_RULES)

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

_WINDOW_VALUE_RULE = (
    " The value at a window's first time step applies to the whole window (a time series gives each window its own "
    "value, e.g. weekdays only)")
_FLOW_WINDOW_TEXT = (
    "[hours] Window length of the group's max_window_flow and min_window_flow: the average net flow into the group "
    "over each window of this many hours is limited." + _WINDOW_RULES + " Needs max_window_flow or min_window_flow.")
_WINDOW_FLOW_TEXT = (
    "[MW] {Largest} allowed average net flow into the group over each window of flow_window hours (the energy limit is "
    "this times the window's hours, plain hours without time-step weights). Works together with "
    "{limit}_cumulative_flow and {limit}_instant_flow." + _WINDOW_VALUE_RULE + ". Constant, period, time or "
    "period+time. {inf} means no limit for that window. Needs flow_window.")
_CONSTRAINT_WINDOW_TEXT = (
    "[hours] Window length of a user constraint with constraint_period_method window_total: one row per window over "
    "the window's total." + _WINDOW_RULES)

#: ``(class, name, description, type list)`` of the window-limit definitions (parameter groups: flow_limit and
#: constraint, which the schema has).
V87_WINDOW_LIMIT_DEFINITIONS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("flowGroup", "flow_window", _FLOW_WINDOW_TEXT, ("float", "1d_map")),
    ("flowGroup", "max_window_flow", _WINDOW_FLOW_TEXT.format(Largest="Largest", limit="max", inf="inf"),
     ("float", "1d_map", "2d_map")),
    ("flowGroup", "min_window_flow", _WINDOW_FLOW_TEXT.format(Largest="Smallest", limit="min", inf="-inf"),
     ("float", "1d_map", "2d_map")),
    ("constraint", "constraint_window", _CONSTRAINT_WINDOW_TEXT, ("float", "1d_map")),
)
_WINDOW_LIMIT_GROUPS = {"flowGroup": ("flow_limit", "d9bf96", 55), "constraint": ("constraint", "a36784", 70)}
#: The value list members the window_total part adds.
V87_WINDOW_LIST_MEMBERS: dict[str, tuple[str, ...]] = {"constraint_period_methods": ("window_total",)}
#: ``constraint.constant`` takes a period + time map (a window_total constraint's constant per window).
V87_CONSTANT_TYPES: tuple[str, ...] = ("float", "1d_map", "2d_map")
_V87_WINDOW_TEXT_EDITS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("constraint", "constraint_period_method"): (
        ("A state coefficient is not allowed. In a rolling solve the row is written only in a roll that realizes the "
         "whole period; otherwise the solve leaves it out with a warning.",
         "A state coefficient is not allowed. In a rolling solve the row is written only in a roll that realizes the "
         "whole period; otherwise the solve leaves it out with a warning. window_total: one row per window of "
         "constraint_window hours over the window's total, each step's terms times its duration (plain hours, not "
         "annualised): flows in MWh and units online in unit-hours; capacity terms and their existing capacity are "
         "multiplied by the window's hours, and constant is per window (a time series gives each window the value "
         "at its first step). A state coefficient is not allowed."),),
    ("constraint", "constant"): (
        ("Constant or period. inf (sense less_than) or -inf (greater_than) means no constraint in that period.",
         "Constant or period; with constraint_period_method window_total also time or period+time (the value at "
         "each window's first step). inf (sense less_than) or -inf (greater_than) means no constraint in that period "
         "(window)."),),
}


def _v87_twc_window_limits(db) -> None:
    """The window flow limits (``flowGroup.flow_window``, ``max_window_flow``, ``min_window_flow``) and the window
    user constraints (``constraint_period_methods`` member ``window_total``, ``constraint.constraint_window``,
    ``constraint.constant`` taking a period + time map); no default, no value written: results unchanged without a
    window.  An existing definition keeps its fields.  Idempotent; no commit."""
    _v87_window_limit_definitions(db)
    pdef = _pdef_or_none(db, "constraint", "constant")
    if pdef is not None:
        union = _v77_union_types(pdef["parameter_type_list"], V87_CONSTANT_TYPES)
        if tuple(pdef["parameter_type_list"] or ()) != union:
            db.update_parameter_definition(id=pdef["id"], parameter_type_list=union)
    _apply_text_edits(db, _V87_WINDOW_TEXT_EDITS)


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

_HOLDING_RULES = (
    " The baseline is storage_state_reference_value x the energy capacity (constant or period, whatever the "
    "storage_solve_horizon_method); the storage starts at the baseline and ends at it at the end of each cycle of its "
    "storage_binding_method. Not with bind_intraperiod_blocks or the *_blended_weights methods, nor with a "
    "storage_start_end_method that fixes the start or the end. At least one time step long. Constant or period. "
    "Not set: no limit in that direction.")
_ADVANCE_STORAGE_TEXT = (
    "[hours] Max holding time of load moved earlier: the storage state above its baseline is at most what entered the "
    "storage in the last this many hours (each unit of energy stored above the baseline is taken out within this "
    "time)." + _HOLDING_RULES)
_DELAY_STORAGE_TEXT = (
    "[hours] Max holding time of load moved later: the storage state below its baseline is at most what left the "
    "storage in the last this many hours (each unit of energy taken out below the baseline is put back within this "
    "time)." + _HOLDING_RULES)
_ADVANCE_GROUP_TEXT = (
    "[hours] Max holding time of load moved earlier, for the group's storages together (group__storage): their summed "
    "state above their summed baselines is at most what entered them in the last this many hours. The storages need "
    "the same storage_binding_method." + _HOLDING_RULES)
_DELAY_GROUP_TEXT = (
    "[hours] Max holding time of load moved later, for the group's storages together (group__storage): their summed "
    "state below their summed baselines is at most what left them in the last this many hours. The storages need "
    "the same storage_binding_method." + _HOLDING_RULES)

#: ``(class, name, description, parameter group, group colour, group priority)`` of the holding-time definitions.
V87_HOLDING_DEFINITIONS: tuple[tuple[str, str, str, str, str, int], ...] = (
    ("storage", "storage_max_advance_time", _ADVANCE_STORAGE_TEXT, "storage", "a598c7", 30),
    ("storage", "storage_max_delay_time", _DELAY_STORAGE_TEXT, "storage", "a598c7", 30),
    ("group", "storage_max_advance_time", _ADVANCE_GROUP_TEXT, "storage", "a598c7", 30),
    ("group", "storage_max_delay_time", _DELAY_GROUP_TEXT, "storage", "a598c7", 30),
)
_V87_HOLDING_TEXT_EDITS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("storage", "storage_state_reference_value"): (
        ("Requires 'use_reference_value' in 'storage_solve_horizon_method' (without it the value is not used, note "
         "W-0319).",
         "Requires 'use_reference_value' in 'storage_solve_horizon_method' (without it the value is not used, note "
         "W-0319), except that it is also the baseline of storage_max_advance_time and storage_max_delay_time "
         "(constant or period there)."),),
}


def _v87_twb_holding_definitions(db) -> None:
    """The max holding time definitions (``storage_max_advance_time``, ``storage_max_delay_time`` on storage and
    group; no default, no value written: results unchanged without one) and the description of
    ``storage.storage_state_reference_value`` naming its use as their baseline.  An existing definition keeps its
    fields.  Idempotent; no commit."""
    for cls, name, text, group, colour, priority in V87_HOLDING_DEFINITIONS:
        if not db.get_item("entity_class", name=cls) or _pdef_or_none(db, cls, name) is not None:
            continue
        _ensure_parameter_group(db, group, colour, priority)
        db.add_parameter_definition(entity_class_name=cls, name=name, parameter_type_list=("float", "1d_map"),
                                    parameter_group_name=group, description=text)
    _apply_text_edits(db, _V87_HOLDING_TEXT_EDITS)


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
    window_total user constraints and the max holding time."""
    _v87_priced_limits_definitions(db)
    _v87_plb_profile_fee_definitions(db)
    _v87_flowgroup_fee_definitions(db)
    _v87_pld_co2_fee_definitions(db)
    _v87_scp_commodity_price(db)
    _v87_twa_window_definitions(db)
    _v87_twc_window_limits(db)
    _v87_twb_holding_definitions(db)
    _commit_step(db, "v87: compliance fees fee_above / fee_below on user constraints, profiles, flow-group limits "
                     "and CO2 caps; commodity.price takes a stochastic-time map; storage_balance_window; window flow "
                     "limits and window_total user constraints; storage_max_advance_time, storage_max_delay_time")
