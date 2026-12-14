"""Data version 87 (FlexTool 4.8.0, after data versions 85 and 86): one step, :func:`_migrate_v87_schema_batch`, made
of one part per feature.  The parts: the compliance fees of the priced limits on user constraints
(``constraint.fee_above`` / ``fee_below``), on profiles (``unit__node__profile``, ``connection__profile``,
``storage__profile``), on flow-group limits (``flowGroup.fee_above_max_cumulative_flow`` …) and on the CO2 caps
(``group.fee_above_co2_max_period`` / ``fee_above_co2_max_total``), the stochastic commodity price
(``commodity.price`` takes a stochastic-time map), the storage balance windows (``storage.storage_balance_window``,
``group.storage_balance_window``), the window limits (``flowGroup.flow_window`` / ``max_window_flow`` /
``min_window_flow``, ``constraint_period_method`` window_total with ``constraint.constraint_window``) and the max
holding time (``storage_max_advance_time``, ``storage_max_delay_time`` on storage and group); the long
descriptions laid out as a summary line with bullet lines and paragraphs (:mod:`.v87_layout`); last, the removal of
``solve.timeline_hole_multiplier`` (read but applied nowhere), of ``is_enabled`` (its values become entity
alternatives, the one on/off switch), of ``unit__inputNode.is_non_synchronous`` (read nowhere) and of
``group.share_loss_of_load`` with its value list ``load_share_type`` (read nowhere: each node keeps its own loss
of load).  The step is run by ``db_migration``."""
from __future__ import annotations

from flextool.update_flextool.db_migration.common import (
    _append_list_members,
    _apply_text_edits,
    _commit_step,
    _ensure_parameter_group,
    _pdef_or_none,
    _remove_items_bounded,
    _replace_text_pairs,
)
from flextool.update_flextool.db_migration._repair_early_examples import repair_early_examples
from flextool.update_flextool.db_migration.v77 import _v77_union_types
from flextool.update_flextool.db_migration.v87_layout import V87_DESCRIPTION_LAYOUT


# --- compliance fees on user constraints --------------------------------------------------------------------------

#: The fee value types: a constant, a period or time map, a period + time map or a tier ladder (a map over ``tier``
#: of price and quantity), a period + tier ladder.
_FEE_TYPES: tuple[str, ...] = ("float", "1d_map", "2d_map", "3d_map")

_FEE_ABOVE_TEXT = (
    "[CUR per unit of the constraint] Fee per unit of the left side above the constant.\n"
    "- It **softens** a `less_than` or `equal` limit, and **prices** going above a `greater_than` one.\n"
    "- It is **per hour** on a time-step row, and per year on a period row.\n"
    "- **No value** or `inf` means no fee, and `window_total` takes **no** fees.\n"
    "- Constant, period, time, period+time, or a tier ladder of price and quantity, optionally per period.")
_FEE_BELOW_TEXT = (
    "[CUR per unit of the constraint] Fee per unit of the left side below the constant.\n"
    "- It **softens** a `greater_than` or `equal` limit, and **prices** a shortfall on `less_than`.\n"
    "- It is **per hour** on a time-step row, and per year on a period row.\n"
    "- **No value** or `inf` means no fee, and `window_total` takes **no** fees.\n"
    "- Constant, period, time, period+time, or a tier ladder of price and quantity, optionally per period.")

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

_FLOW_FEE_ABOVE_TEXT = (
    "[CUR/MWh] Fee per MWh of flow above the profile times availability times capacity.\n"
    "- It makes an `upper_limit` or `fixed` profile **soft**, and on `lower_limit` or `none` it **prices** going "
    "above.\n"
    "- **No value** or `inf` means no fee.\n"
    "- Constant, period, time, period+time, or a tier ladder of price and quantity (MW), optionally per period.")
_FLOW_FEE_BELOW_TEXT = (
    "[CUR/MWh] Fee per MWh of flow below the profile times availability times capacity.\n"
    "- On an `upper_limit` profile it is a **curtailment cost**, scaling with the invested capacity.\n"
    "- It makes a `lower_limit` or `fixed` profile **soft**, and on `none` it **prices** staying below.\n"
    "- **No value** or `inf` means no fee.\n"
    "- Constant, period, time, period+time, or a tier ladder of price and quantity (MW), optionally per period.")
_STORAGE_FEE_ABOVE_TEXT = (
    "[CUR/MWh per hour (state) or CUR/MWh (charge, discharge)] Fee for going above the profile.\n"
    "- For `state` it is **per MWh-hour** of level above the profile, else per MWh of flow.\n"
    "- It **softens** an `upper_limit` or `fixed` profile, and **prices** going above the others.\n"
    "- **No value** or `inf` means no fee.\n"
    "- Constant, period, time, period+time, or a tier ladder of price and quantity, optionally per period.")
_STORAGE_FEE_BELOW_TEXT = (
    "[CUR/MWh per hour (state) or CUR/MWh (charge, discharge)] Fee for staying below the profile.\n"
    "- For `state` it is **per MWh-hour** of level below the profile, else per MWh of flow.\n"
    "- It **softens** a `lower_limit` or `fixed` profile, and **prices** staying below the others.\n"
    "- **No value** or `inf` means no fee.\n"
    "- Constant, period, time, period+time, or a tier ladder of price and quantity, optionally per period.")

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
    "[hours] Length of the windows of a user constraint.\n"
    "- **Works only** with `constraint_period_method` `window_total`.\n"
    "- Windows run from the first step, or on a date-time timeline from **midnight** (24 h) or Monday (168 h "
    "multiples).\n"
    "- **No value** means no window.\n"
    "- Constant or period.")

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


def _v87_remove_timeline_hole_multiplier(db) -> None:
    """Remove ``solve.timeline_hole_multiplier`` with its values: FlexTool read it but applied it nowhere, so no
    result changes.  Idempotent."""
    pdef = _pdef_or_none(db, "solve", "timeline_hole_multiplier")
    if pdef is not None:
        _remove_items_bounded(db, "parameter_definition", [pdef["id"]], "v87: removed solve.timeline_hole_multiplier")


# --- one on/off switch: entity alternatives -----------------------------------------------------------------------

#: The classes that carried ``is_enabled`` (v56; the storage class since v85): entity alternatives switch them now.
V87_IS_ENABLED_CLASSES: tuple[str, ...] = ("constraint", "reserve__upDown__unit__node",
                                           "reserve__upDown__connection__node", "reserve__upDown__storage__node")


def _v87_scenario_ranks(db) -> dict[str, list[str]]:
    """``{scenario: [alternative, ...]}`` lowest rank first (the last one wins)."""
    ranks: dict[str, list[tuple[int, str]]] = {}
    for sa in db.get_items("scenario_alternative"):
        ranks.setdefault(sa["scenario_name"], []).append((sa["rank"], sa["alternative_name"]))
    return {scen: [alt for _r, alt in sorted(rows)] for scen, rows in ranks.items()}


def _v87_winner(alternatives: list[str], by_alt: dict[str, bool], default: bool) -> bool:
    """The setting of the highest-ranked alternative of *alternatives* that has one, else *default*."""
    for alt in reversed(alternatives):
        if alt in by_alt:
            return by_alt[alt]
    return default


def v87_switch_conflicts(enabled: dict[str, bool], rows: dict[str, bool], by_default: bool,
                         scenarios: dict[str, list[str]]) -> list[tuple[str, str, list[str]]]:
    """``[(is_enabled alternative, entity-alternative alternative, [scenario, ...])]`` of one entity whose on/off
    changes in some scenario when its ``is_enabled`` values (*enabled*, ``{alternative: yes}``) merge into its
    entity alternatives (*rows*, ``{alternative: active}``; the class default *by_default*).  Before, the entity was
    on where both its entity alternatives and ``is_enabled`` (default yes) said so; after, the merged rows decide
    (in a shared alternative inactive wins; the class active by default).  Each changed scenario is named under the
    pair of alternatives that decided it before (an absent decider is ``-``)."""
    merged = dict(rows)
    for alt, on in enabled.items():
        merged[alt] = on and merged.get(alt, True)
    out: dict[tuple[str, str], list[str]] = {}
    for scen, alts in sorted(scenarios.items()):
        before = _v87_winner(alts, rows, by_default) and _v87_winner(alts, enabled, True)
        if before == _v87_winner(alts, merged, True):
            continue
        ie = next((a for a in reversed(alts) if a in enabled), "-")
        ea = next((a for a in reversed(alts) if a in rows), "-")
        out.setdefault((ie, ea), []).append(scen)
    return [(ie, ea, scens) for (ie, ea), scens in out.items()]


def _v87_is_enabled_to_entity_alternatives(db) -> None:
    """Replace ``is_enabled`` by entity alternatives: each value becomes the ``entity_alternative`` row of its entity
    in its alternative (yes active, no inactive), then the definition goes with its values and the class stays
    active by default (an entity without a row is in the model, as with the default yes).

    A row already in that alternative that disagrees: inactive wins.  Before, an entity was in the model only when
    both its entity alternatives and ``is_enabled`` let it, so the stricter of the two is what the alternative did.
    Where the two switches disagree in different alternatives, the entity's on/off can change in a scenario: the
    step prints one warning naming each such entity, both alternatives and the scenarios
    (:func:`v87_switch_conflicts`); the migration goes on.  Rerun-safe: a rerun finds the rows it wrote, and a value
    other than yes / no is dropped with the definition.  No commit."""
    scenarios = _v87_scenario_ranks(db)
    conflicts: list[str] = []
    for cls in V87_IS_ENABLED_CLASSES:
        ec = db.get_item("entity_class", name=cls)
        if not ec:
            continue
        by_default = bool(ec["active_by_default"])
        if not by_default:
            db.update_entity_class(id=ec["id"], active_by_default=True)
        pdef = _pdef_or_none(db, cls, "is_enabled")
        if pdef is None:
            continue
        rows = {(tuple(ea["entity_byname"]), ea["alternative_name"]): ea
                for ea in db.find_entity_alternatives(entity_class_name=cls)}
        enabled: dict[tuple, dict[str, bool]] = {}
        for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name="is_enabled"):
            if pv["parsed_value"] in ("yes", "no"):
                enabled.setdefault(tuple(pv["entity_byname"]), {})[pv["alternative_name"]] = pv["parsed_value"] == "yes"
        for byname, by_alt in sorted(enabled.items()):
            own_rows = {alt: bool(row["active"]) for (b, alt), row in rows.items() if b == byname}
            for ie, ea, scens in v87_switch_conflicts(by_alt, own_rows, by_default, scenarios):
                said = (f"is_enabled {'yes' if by_alt[ie] else 'no'} in alternative {ie}" if ie != "-"
                        else "no is_enabled value")
                row = (f"{'active' if own_rows[ea] else 'inactive'} in alternative {ea}" if ea != "-"
                       else f"no entity alternative ({'active' if by_default else 'inactive'} by default)")
                conflicts.append(f"  {cls} {'/'.join(byname)}: {said}, {row}; on/off changes in scenario(s) "
                                 f"{', '.join(scens)}")
            for alt, active in by_alt.items():
                row = rows.get((byname, alt))
                if row is None:
                    rows[(byname, alt)] = db.add_entity_alternative(entity_class_name=cls, entity_byname=byname,
                                                                    alternative_name=alt, active=active)
                elif row["active"] and not active:
                    db.update_entity_alternative(id=row["id"], active=False)
        _remove_items_bounded(db, "parameter_definition", [pdef["id"]], f"v87: removed {cls}.is_enabled")
    if conflicts:
        print("v87: WARNING: is_enabled is now an entity alternative. These entities had is_enabled and an entity "
              "alternative set in different alternatives that disagree, so they are on in a scenario where they "
              "were off, or off where they were on; check the entity alternatives of:")
        for line in conflicts:
            print(line)


def _v87_remove_input_non_synchronous(db) -> None:
    """Remove ``unit__inputNode.is_non_synchronous`` with its values: no code read it (every unit input counts as
    demand in the non-synchronous limit; a synchronous load gives ``unit__inputNode.inertia_constant``), so no
    result changes.  Idempotent."""
    pdef = _pdef_or_none(db, "unit__inputNode", "is_non_synchronous")
    if pdef is not None:
        _remove_items_bounded(db, "parameter_definition", [pdef["id"]],
                              "v87: removed unit__inputNode.is_non_synchronous")


def _v87_remove_share_loss_of_load(db) -> None:
    """Remove ``group.share_loss_of_load`` with its values, and its value list ``load_share_type`` when no other
    definition uses it: no code read it (each node kept its own loss of load), so no result changes.  The groups that
    asked for *equal* or *inflow_weighted* sharing are named.  Idempotent."""
    pdef = _pdef_or_none(db, "group", "share_loss_of_load")
    if pdef is not None:
        asked = sorted({(pv["entity_byname"][0], pv["alternative_name"], str(pv["parsed_value"]))
                        for pv in db.find_parameter_values(entity_class_name="group",
                                                           parameter_definition_name="share_loss_of_load")
                        if pv["parsed_value"] not in (None, "no")})
        if asked:
            print("v87: group.share_loss_of_load is removed; it had no effect. Where nodes have the same "
                  "penalty_up, the solver may place loss of load on any of them; give them different penalty_up "
                  "values to steer it. Groups that had a value: "
                  + ", ".join(f"{g} [{alt}] {value}" for g, alt, value in asked))
        _remove_items_bounded(db, "parameter_definition", [pdef["id"]], "v87: removed group.share_loss_of_load")
    vlist = db.get_item("parameter_value_list", name="load_share_type")
    if vlist and not any(pd["parameter_value_list_name"] == "load_share_type"
                         for pd in db.get_items("parameter_definition")):
        db.remove_item("parameter_value_list", vlist["id"])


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
    window_total user constraints and the max holding time; the descriptions laid out (by text alone: a
    description the user edited is kept); last, ``solve.timeline_hole_multiplier`` removed, the ``is_enabled`` values
    made entity alternatives and the definitions removed, ``unit__inputNode.is_non_synchronous`` and
    ``group.share_loss_of_load`` removed."""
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
    _v87_remove_timeline_hole_multiplier(db)
    _v87_is_enabled_to_entity_alternatives(db)
    _v87_remove_input_non_synchronous(db)
    _v87_remove_share_loss_of_load(db)
    _commit_step(db, "v87: compliance fees fee_above / fee_below on user constraints, profiles, flow-group limits "
                     "and CO2 caps; commodity.price takes a stochastic-time map; storage_balance_window; window flow "
                     "limits and window_total user constraints; storage_max_advance_time, storage_max_delay_time; "
                     "descriptions laid out in lines; solve.timeline_hole_multiplier removed; is_enabled values "
                     "made entity alternatives and removed; unit__inputNode.is_non_synchronous and "
                     "group.share_loss_of_load removed")
