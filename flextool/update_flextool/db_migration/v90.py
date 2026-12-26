"""Data version 90 (the release after FlexTool 4.8.1): the definitions of an upgraded database get the value types and
the parameter group of the shipped schema, and the descriptions of the limits say what 0 and no value mean.

Several steps added a definition without its type list, or widened the shipped schema without widening the definitions
of the databases, so an upgraded database had definitions that a new one has not.  The effect: Spine Toolbox marked a
legal value (a period + time ``penalty_up``) as a wrong type, and the Excel export of FlexTool 4.8.1 and older left a
value out whose type list was empty.  One step, :func:`_migrate_v90_schema_batch`, made of one part per table; a
further change of the same release is a row in a table or a part of its own.  No value is rewritten.  The step is run
by ``db_migration``.

``commodity.price_ladder_cumulative`` takes a ladder per period too (:data:`V90_TYPES`), and its quantity is one total
over the periods that a scenario solves: results change, marker ``cumulative_ladder_one_total``.  ``group.co2_max_total``
takes a period map too, the total up to the end of each period.

The descriptions (:data:`V90_TEXTS`) follow the input checks: a 0 is a value, a cumulative maximum and a switched-on
group limit must be given, ``rolling_duration`` is above 0."""
from __future__ import annotations

import json

from flextool.update_flextool.db_migration.common import (
    _commit_step,
    _ensure_parameter_group,
    _pdef_or_none,
    _replace_text_pairs,
    numeric_leaves,
)
from flextool.update_flextool.db_migration.v77 import _v77_set_marker, _v77_union_types

_PRE_BUILT = "constraint_cumulative_pre_built_capacity_coeff"
_TO_PERIOD_TIME = ("float", "1d_map", "2d_map")
_TO_STOCHASTIC = ("float", "1d_map", "2d_map", "3d_map")
#: ``{(class, name): value types}``: the shipped type lists that an upgraded database lacks in whole (the first six) or
#: in part.  A union: a type the database already allows stays.
V90_TYPES: dict[tuple[str, str], tuple[str, ...]] = {
    ("group", "use_for_representative_periods"): ("str",),
    ("reserve__upDown__group", "reserve_duration"): ("float",),
    ("timeset", "timeset_weights"): ("1d_map",),
    ("unit", _PRE_BUILT): ("1d_map",),
    ("connection", _PRE_BUILT): ("1d_map",),
    ("storage", "constraint_energy_cumulative_pre_built_capacity_coeff"): ("1d_map",),
    ("connection", "availability"): _TO_PERIOD_TIME,
    ("connection", "other_operational_cost"): _TO_PERIOD_TIME,
    ("group", "co2_price"): _TO_PERIOD_TIME,
    ("storage", "storage_state_reference_value"): _TO_PERIOD_TIME,
    ("node", "penalty_up"): _TO_STOCHASTIC,
    ("node", "penalty_down"): _TO_STOCHASTIC,
    ("unit", "availability"): _TO_STOCHASTIC,
    ("storage", "availability"): _TO_STOCHASTIC,
    ("reserve__upDown__group", "reservation"): _TO_STOCHASTIC,
    ("unit__inputNode", "other_operational_cost"): _TO_STOCHASTIC,
    ("unit__outputNode", "other_operational_cost"): _TO_STOCHASTIC,
    ("commodity", "price_ladder_cumulative"): ("2d_map", "3d_map"),
    ("group", "co2_max_total"): ("float", "1d_map"),
}

#: The behaviour-change marker of the cumulative price ladders (W-0657): the quantity is one total.
V90_LADDER_MARKER = "cumulative_ladder_one_total"

#: The parameter group these definitions had in an upgraded database.
V90_OLD_GROUP = "solve_advanced"
#: ``{(class, name): its group in the shipped schema}``.
V90_GROUPS: dict[tuple[str, str], str] = {
    ("group", "include_stochastics"): "model",
    ("group", "new_stepduration"): "timeline",
    ("timeset", "timeset_weights"): "timeline",
}
_GROUP_LOOKS: dict[str, tuple[str, int]] = {"model": ("a3a3a3", 80), "timeline": ("c2b870", 90)}


def _bullet(head: str, old: str, new: str, tail: str) -> tuple[str, str]:
    """``(old text, new text)`` of a description whose bullets *old* become *new*."""
    return head + old + tail, head + new + tail


_AVERAGE = ("- A **constant** limits each period and the whole model, a **period map** each period.\n"
            "- The energy limit is the average flow times the **weighted hours**.\n")
_WINDOW = "- **Needs** `flow_window`.\n- The value at a window's **first time step** applies to the whole window.\n"
_ALL_SHAPES = "- Constant, period, time or period+time."
_ZERO_LIMIT = "- **0** is a limit of 0 MW.\n"


def _cumulative_maximum(head: str) -> tuple[str, str]:
    return _bullet(head + "\n",
                   "- **Works only** with `invest_method` `cumulative_limits`.\n"
                   "- `inf` means **no limit** in that period.\n",
                   "- **Needed** with `invest_method` `cumulative_limits`, and used only with it.\n"
                   "- 0 allows **no capacity**, and `inf` means **no limit** in that period.\n",
                   "- Constant or period.")


#: ``{(class, name): (old shipped text, new text)}`` (a description the user edited is kept).
V90_TEXTS: dict[tuple[str, str], tuple[str, str]] = {
    ("flowGroup", "max_cumulative_flow"): _bullet(
        "[MW] Largest average net flow into the group over a solve or a period.\n" + _AVERAGE,
        "- `inf` means **no limit** in that period.\n",
        _ZERO_LIMIT + "- `inf` in a period, or no value at all, means **no limit**.\n",
        "- Constant or period."),
    ("flowGroup", "min_cumulative_flow"): _bullet(
        "[MW] Smallest average net flow into the group over a solve or a period.\n" + _AVERAGE,
        "- `-inf` means **no limit** in that period.\n",
        _ZERO_LIMIT + "- `-inf` in a period, or no value at all, means **no limit**.\n",
        "- Constant or period."),
    ("flowGroup", "max_instant_flow"): _bullet(
        "[MW] Largest net flow into the group in each time step.\n",
        "- `inf` means **no limit** in that period or time step.\n",
        _ZERO_LIMIT + "- `inf` in a period or time step, or no value at all, means **no limit**.\n",
        _ALL_SHAPES),
    ("flowGroup", "min_instant_flow"): _bullet(
        "[MW] Smallest net flow into the group in each time step.\n",
        "- `-inf` means **no limit** in that period or time step.\n",
        _ZERO_LIMIT + "- `-inf` in a period or time step, or no value at all, means **no limit**.\n",
        _ALL_SHAPES),
    ("flowGroup", "max_window_flow"): _bullet(
        "[MW] Largest average net flow into the group over each window of `flow_window` hours.\n" + _WINDOW,
        "- It works **together with** `max_cumulative_flow` and `max_instant_flow`.\n"
        "- `inf` means **no limit** for that window.\n",
        "- It works **together with** `max_cumulative_flow` and `max_instant_flow`.\n"
        "- 0 is a **limit of 0**, and `inf` for a window, or no value at all, means **no limit**.\n",
        _ALL_SHAPES),
    ("flowGroup", "min_window_flow"): _bullet(
        "[MW] Smallest average net flow into the group over each window of `flow_window` hours.\n" + _WINDOW,
        "- It works **together with** `min_cumulative_flow` and `min_instant_flow`.\n"
        "- `-inf` means **no limit** for that window.\n",
        "- It works **together with** `min_cumulative_flow` and `min_instant_flow`.\n"
        "- 0 is a **limit of 0**, and `-inf` for a window, or no value at all, means **no limit**.\n",
        _ALL_SHAPES),
    ("unit", "cumulative_max_capacity"): _cumulative_maximum(
        "[MW] Largest capacity in service (existing, invested and retired) in each period."),
    ("connection", "cumulative_max_capacity"): _cumulative_maximum(
        "[MW] Largest capacity in service (existing, invested and retired) in each period."),
    ("storage", "cumulative_max_capacity"): _cumulative_maximum(
        "[MWh] Largest energy capacity in service (existing, invested and retired) in each period."),
    ("group", "cumulative_max_capacity"): _cumulative_maximum(
        "[MW or MWh] Largest capacity in service of the group's members in each period."),
    ("group", "capacity_margin_absolute"): _bullet(
        "[MW] Capacity the group needs above its demand in each time step of an investment period.\n",
        "- **Works only** with `capacity_margin_method` `absolute`.\n"
        "- **No value** means 0: the demand must still be covered.\n",
        "- **Needed** with `capacity_margin_method` `absolute`, and used only with it.\n"
        "- **0** means that the demand must still be covered.\n",
        "- `-inf` means **no requirement** in that period.\n"
        "- Constant or period."),
    ("group", "capacity_margin_relative"): _bullet(
        "[-] Capacity margin as a share of the group's peak demand, e.g. 0.15 for 15%.\n",
        "- **Works only** with `capacity_margin_method` `relative_of_peak_demand`.\n"
        "- The peak comes from the **full time series**, before representative periods.\n"
        "- **No value** means 0, and `-inf` means no requirement in that period.\n",
        "- **Needed** with `capacity_margin_method` `relative_of_peak_demand`, and used only with it.\n"
        "- The peak comes from the **full time series**, before representative periods.\n"
        "- **0** means that the demand must still be covered, and `-inf` means no requirement in that period.\n",
        "- Constant or period."),
    ("group", "inertia_limit"): _bullet(
        "[MWs] Smallest synchronous inertia in the group.\n",
        "- **Works only** with `has_inertia` `yes`.\n"
        "- **No value**, 0 or `-inf` means no requirement.\n",
        "- **Needed** with `has_inertia` `yes`, and used only with it.\n"
        "- **0** or `-inf` means no requirement.\n",
        "- A time map must give **every time step** of the solve.\n" + _ALL_SHAPES),
    ("group", "non_synchronous_limit"): _bullet(
        "[-] Largest share of non-synchronous supply in the group, e.g. 0.8 for 80%.\n",
        "- **Works only** with `has_non_synchronous` `yes`.\n"
        "- It is a share of the **real demand**: flows between the group's nodes do not count.\n"
        "- **No value** means 0, and `inf` means no limit.\n",
        "- **Needed** with `has_non_synchronous` `yes`, and used only with it.\n"
        "- It is a share of the **real demand**: flows between the group's nodes do not count.\n"
        "- **0** allows none without the penalty, and `inf` means no limit.\n",
        _ALL_SHAPES),
    ("commodity", "price_ladder_cumulative"): (
        "[CUR/MWh; MWh] Stepped supply curve of the commodity, with a quantity over the whole model for each tier.\n"
        "- **Works only** with `price_method` `price_ladder_cumulative`.\n"
        "- Quantity `inf` marks an **unlimited** last tier.\n"
        "- Rolling solves **carry** the remaining quantities on.\n"
        "- Index: tier, value: price and quantity.",
        "[CUR/MWh; MWh] Stepped supply curve, with one total quantity per tier over all solved periods.\n"
        "- **Works only** with `price_method` `price_ladder_cumulative`.\n"
        "- A purchase counts for the **years** it represents.\n"
        "- Solves **share** the quantity by years, and what is unused moves on.\n"
        "- Per period, it is the total **up to its end**.\n"
        "- `inf` means no limit.\n"
        "- Index: tier, value: price and quantity, optionally under period."),
    ("group", "co2_max_total"): (
        "[tCO2] Largest CO2 emissions of the group over the whole model horizon.\n"
        "- **Works only** with a `co2_method` that has `total`.\n"
        "- Each period counts its annual emissions times its **`years_represented`**.\n"
        "- Rolling solves and chains **pass the remaining budget** on (`co2_max_nested_method`).\n"
        "- Constant.",
        "[tCO2] Largest CO2 emissions of the group over all the periods that the scenario solves.\n"
        "- **Works only** with a `co2_method` that has `total`.\n"
        "- Each period counts its annual emissions times its **`years_represented`**.\n"
        "- Solves **share** the limit by years, and what is unused moves on.\n"
        "- Per period, it is the total **up to its end**, and `inf` means no limit there.\n"
        "- Constant or period."),
    ("solve", "rolling_duration"): _bullet(
        "[hours] Length of the rolling solve.\n- **No value** means the whole timeline of the solve.\n",
        "", "- A value must be **above 0**.\n", "- Constant."),
}


def _v90_types(db) -> None:
    """The type lists of :data:`V90_TYPES`.  A definition the database lacks (of an extension that is not installed, or
    deleted by the user) stays away.  Idempotent; no commit."""
    for (cls, name), types in V90_TYPES.items():
        pdef = _pdef_or_none(db, cls, name)
        if pdef is None:
            continue
        union = _v77_union_types(pdef["parameter_type_list"], types)
        if set(pdef["parameter_type_list"] or ()) != set(union):
            db.update_parameter_definition(id=pdef["id"], parameter_type_list=union)


def _v90_groups(db) -> None:
    """The parameter groups of :data:`V90_GROUPS`, where the definition is in the old one or in none (a group the user
    chose stays).  Idempotent; no commit."""
    for (cls, name), group in V90_GROUPS.items():
        pdef = _pdef_or_none(db, cls, name)
        if pdef is not None and pdef["parameter_group_name"] in (V90_OLD_GROUP, None):
            _ensure_parameter_group(db, group, *_GROUP_LOOKS[group])
            db.update_parameter_definition(id=pdef["id"], parameter_group_name=group)


def _v90_ladder_marker(db) -> None:
    """The marker :data:`V90_LADDER_MARKER` (``{"since": 90, "commodities": [...]}``): the commodities with a
    ``price_ladder_cumulative`` whose ``price_method`` selects it in some alternative, or by the parameter's default.
    A run names those whose results can differ.  No value is rewritten; idempotent, no commit."""
    method = _pdef_or_none(db, "commodity", "price_method")
    if method is None or _pdef_or_none(db, "commodity", "price_ladder_cumulative") is None:
        return
    named = "price_ladder_cumulative"
    chosen = {pv["entity_byname"][0] for pv in db.find_parameter_values(
        entity_class_name="commodity", parameter_definition_name="price_method") if pv["parsed_value"] == named}
    commodities = sorted({pv["entity_byname"][0] for pv in db.find_parameter_values(
        entity_class_name="commodity", parameter_definition_name=named)
        if numeric_leaves(pv["parsed_value"]) and (method["parsed_value"] == named or pv["entity_byname"][0] in chosen)})
    if commodities:
        _v77_set_marker(db, V90_LADDER_MARKER, json.dumps({"since": 90, "commodities": commodities}))


def _migrate_v90_schema_batch(db) -> None:
    """All schema changes of database version 89 -> 90, committed at the end: the value types (:func:`_v90_types`) and
    the parameter groups (:func:`_v90_groups`) of the shipped schema, the descriptions of the limits and the cumulative
    price ladder (:data:`V90_TEXTS`) and the marker of that ladder (:func:`_v90_ladder_marker`).  Idempotent.

    The types come last: when an earlier step of the same migration created the definition, spinedb_api puts its first
    type list back at the next update of another field (``price_ladder_cumulative``, a database older than 40)."""
    _v90_groups(db)
    _replace_text_pairs(db, V90_TEXTS)
    _v90_types(db)
    _v90_ladder_marker(db)
    _commit_step(db, "v90: value types and parameter groups of an upgraded database as in the shipped schema; "
                     "descriptions of the limits and the cumulative price ladder")
