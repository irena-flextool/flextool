"""Data version 90 (the release after FlexTool 4.8.1): the definitions of an upgraded database get the value types and
the parameter group of the shipped schema, and the descriptions of the limits say what 0 and no value mean.

Several steps added a definition without its type list, or widened the shipped schema without widening the definitions
of the databases, so an upgraded database had definitions that a new one has not.  The effect: Spine Toolbox marked a
legal value (a period + time ``penalty_up``) as a wrong type, and the Excel export of FlexTool 4.8.1 and older left a
value out whose type list was empty.  One step, :func:`_migrate_v90_schema_batch`, made of one part per table; a
further change of the same release is a row in a table or a part of its own.  No value is rewritten.  The step is run
by ``db_migration``.

``commodity.price_ladder_cumulative`` takes a ladder per period too (:data:`V90_TYPES`), and its quantity is one total
over the periods that a scenario solves: results change, marker ``cumulative_ladder_one_total``.  The cumulative CO2 limit
takes a period map too, the total up to the end of each period.

New names of parameters and choices: :mod:`.v90_names`.

The descriptions (:data:`V90_TEXTS`) follow the input checks: a 0 is a value, a cumulative maximum and a switched-on
group limit must be given, ``rolling_duration`` is above 0.

Defaults, results unchanged: ``profile_method`` of ``connection__profile`` and
``storage__profile`` becomes *upper_limit* and ``max_share`` of the reserve links 1 (:data:`V90_CHANGED_DEFAULTS`: each
link gets what a run read for it until now), and the method defaults that an old Spine library or an example of
FlexTool 3.23 to 4.1.1 left empty are put back (:data:`V90_METHOD_DEFAULTS`).  With other results: a default
``storage_nested_method`` of *fix_usage*, which a run ignored, is written on the storages (:func:`_v90_nested_usage`).  Any
other default that is not FlexTool's stays as it is."""
from __future__ import annotations

import json
from typing import NamedTuple

from spinedb_api import to_database

from flextool.update_flextool.db_migration.common import (
    _commit_step,
    _ensure_parameter_group,
    _pdef_or_none,
    _replace_text_pairs,
    _staged_version,
    inactive_in_scenarios,
    numeric_leaves,
    scenarios_or_all,
    scenarios_text,
    winning_value,
    write_former_default,
)
from flextool.update_flextool.db_migration.v77 import (
    _v77_set_marker,
    _v77_storage_inputs,
    _v77_union_types,
    classify_storage_default,
)
from flextool.update_flextool.db_migration.v90_names import rename_v90
from flextool.update_flextool.value_list_history import V85_ORIGINS_KEY, value_origins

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
    ("group", "co2_max_cumulative"): ("float", "1d_map"),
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


class ChangedDefault(NamedTuple):
    """A default that version 90 sets to *new*, and what a run read until now for a link without a value: *unset* when
    the database has no default, or always when a run never read it (*applied* false); else the database's default.
    *only_empty*: only an empty default is changed (one that the user chose stays)."""

    new: str | float
    unset: str | float
    applied: bool = True
    only_empty: bool = False


#: ``{(class, name): change}``.  The two of ``only_empty`` are here because a run did not take an empty default as
#: FlexTool's, unlike those of :data:`V90_METHOD_DEFAULTS`: a unit's profile link then had no limit (version 87 fills
#: that default in older databases, with the same writes), and a storage was *node_is_the_storage*.
V90_CHANGED_DEFAULTS: dict[tuple[str, str], ChangedDefault] = {
    ("connection__profile", "profile_method"): ChangedDefault("upper_limit", unset="none"),
    ("storage__profile", "profile_method"): ChangedDefault("upper_limit", unset="none"),
    ("unit__node__profile", "profile_method"): ChangedDefault("upper_limit", unset="none", only_empty=True),
    ("storage", "storage_method"): ChangedDefault("round_trip_combined_limit", unset="node_is_the_storage",
                                                  only_empty=True),
    ("reserve__upDown__unit__node", "max_share"): ChangedDefault(1.0, unset=0.0, applied=False),
    ("reserve__upDown__connection__node", "max_share"): ChangedDefault(1.0, unset=0.0, applied=False),
    ("reserve__upDown__storage", "max_share"): ChangedDefault(1.0, unset=0.0, applied=False),
}

#: ``{class: {name: FlexTool's member}}``: the method defaults that are put back where they are empty.  A run already
#: used these members when none was stored (up to FlexTool 4.8.1), but for :data:`SENSE`.
V90_METHOD_DEFAULTS: dict[str, dict[str, str]] = {
    "commodity": {
        "price_method": "price"},
    "connection": {
        "end_of_life_method": "closest_seam", "invest_method": "not_allowed", "is_DC": "no",
        "lifetime_method": "reinvest_choice", "startup_method": "no_startup", "transfer_method": "regular"},
    "constraint": {
        "constraint_period_method": "per_timestep", "sense": "equal"},
    "flowGroup": {
        "flow_aggregator": "none"},
    "group": {
        "capacity_margin_method": "none", "co2_max_nested_method": "evenly_over_time", "co2_method": "none",
        "decomposition_method": "none", "has_inertia": "no", "has_non_synchronous": "no", "include_stochastics": "no",
        "invest_method": "not_active", "transfer_method": "use_connection_transfer_methods",
        "use_for_representative_periods": "no"},
    "model": {
        "output_horizon": "no"},
    "node": {
        "energy_margin_method": "none", "inflow_method": "use_original", "node_type": "balance",
        "penalty_method": "regular"},
    "reserve": {
        "realization_release_method": "keep"},
    "reserve__upDown__group": {
        "reserve_method": "no_reserve"},
    "solve": {
        "decomposition": "none", "dispatch_realization_method": "deterministic",
        "invest_solve_branching_method": "operations_only", "reduce_system_detail_method": "none",
        "reduce_unit_detail_method": "none", "scaling": "full", "solve_mode": "single_solve", "solver": "highs"},
    "storage": {
        "end_of_life_method": "closest_seam", "invest_method": "not_allowed", "is_non_synchronous": "no",
        "lifetime_method": "reinvest_choice", "other_operational_cost_method": "discharge_only",
        "storage_binding_method": "bind_forward_only", "storage_nested_method": "fix_nothing",
        "storage_solve_horizon_method": "free", "storage_start_end_method": "fix_nothing"},
    "storage__profile": {
        "profile_target": "state"},
    "unit": {
        "conversion_method": "constant_efficiency", "end_of_life_method": "closest_seam",
        "invest_method": "not_allowed", "lifetime_method": "reinvest_choice", "startup_method": "no_startup"},
    "unit__inputNode": {
        "ramp_method": "none", "startup_input_method": "just_input"},
    "unit__outputNode": {
        "is_non_synchronous": "no", "ramp_method": "none"},
}
#: Without this default a constraint without a sense of its own was not enforced, and no member means that: the default
#: is put back and the constraints that now apply are printed (:func:`_v90_constraints_that_now_apply`).
SENSE = ("constraint", "sense")
_NESTED = ("storage", "storage_nested_method")
_STORAGE_START = ("storage", "storage_start_end_method")
#: The FlexTool 3.x step after which list defaults could be stored in a form that a later Spine library lost, its first
#: date, the start of the version 77 commit, and the default that step wrote on the storages that relied on it.
_LOST_DEFAULTS_COMMIT = ("Added cumulative investments and parameter value types", "2024-08-28")
_V77_COMMIT = "v77:"
_OLD_STORAGE_START = "fix_start"


def _bullet(head: str, old: str, new: str, tail: str) -> tuple[str, str]:
    """``(old text, new text)`` of a description whose bullets *old* become *new*."""
    return head + old + tail, head + new + tail


_AVERAGE = ("- A **constant** limits each period and the whole model, a **period map** each period.\n"
            "- The energy limit is the average flow times the **weighted hours**.\n")
_WINDOW = "- **Needs** `flow_window`.\n- The value at a window's **first time step** applies to the whole window.\n"
_ALL_SHAPES = "- Constant, period, time or period+time."
_SHARE_DEFAULT = "- 1 (default) is the **whole capacity**, and 0 means **no reserve**.\n"
_ZERO_LIMIT = "- **0** is a limit of 0 MW.\n"


def _cumulative_maximum(head: str) -> tuple[str, str]:
    return _bullet(head + "\n",
                   "- **Works only** with `invest_method` `cumulative_limits`.\n"
                   "- `inf` means **no limit** in that period.\n",
                   "- **Needed** with `invest_method` `cumulative_limits`, and used only with it.\n"
                   "- 0 allows **no capacity**, and `inf` means **no limit** in that period.\n",
                   "- Constant or period.")


def _upper_limit_is_default(head: str) -> tuple[str, str]:
    tail = "- The profile values may be **negative**."
    middle = "- `lower_limit`: it is **at least** the profile.\n- `fixed`: it **equals** the profile.\n"
    end = "the profile sets **no limit**, and only its fees apply.\n"
    return (f"{head}\n- `upper_limit`: it is **at most** the profile.\n{middle}- `none` (default): {end}{tail}",
            f"{head}\n- `upper_limit` (default): it is **at most** the profile.\n{middle}- `none`: {end}{tail}")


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
    ("connection__profile", "profile_method"): _upper_limit_is_default(
        "[choice] How the profile limits the flow of the connection."),
    ("storage__profile", "profile_method"): _upper_limit_is_default("[choice] How the profile limits the storage."),
    ("reserve__upDown__unit__node", "max_share"): _bullet(
        "[-] Largest share of the unit's built capacity at this node held as this reserve, e.g. 0.1.\n"
        "- At an input node, the capacity is the unit's **full-load input** there.\n",
        "- **No value** means the unit offers no reserve.\n", _SHARE_DEFAULT, "- Constant."),
    ("reserve__upDown__connection__node", "max_share"): _bullet(
        "[-] Largest share of the connection's built capacity held as this reserve at this node, e.g. 0.1.\n",
        "", _SHARE_DEFAULT, "- Constant."),
    ("reserve__upDown__storage", "max_share"): _bullet(
        "[-] Largest share of the storage's flow capacity at the node held as this reserve, e.g. 0.1.\n",
        "- **No value** means the storage offers no reserve.\n", _SHARE_DEFAULT, "- Constant."),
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


def _v90_changed_defaults(db) -> None:
    """The defaults of :data:`V90_CHANGED_DEFAULTS`: each link that a run read without a value gets what it read
    (:func:`~.common.write_former_default`), then the definition gets the new default, so no result changes.  Nothing is
    written in a database already at 90 (the template sync runs the step again).  Idempotent; no commit."""
    before = _staged_version(db) < 90
    for (cls, name), change in V90_CHANGED_DEFAULTS.items():
        pdef = _pdef_or_none(db, cls, name)
        if pdef is None:
            continue
        default = pdef["parsed_value"] if pdef["default_value"] is not None else None
        if change.only_empty and default is not None:
            continue
        old = default if change.applied and default is not None else change.unset
        if before and old != change.new:
            where = write_former_default(db, cls, name, old, 90)
            if where:
                print(f"v90: the default {name} of {cls} is now {change.new}; {old} written where a scenario relied on "
                      f"the old one (results unchanged): {where}")
        if default != change.new:
            value, type_ = to_database(change.new)
            db.update_parameter_definition(id=pdef["id"], default_value=value, default_type=type_)


def _v90_nested_usage(db) -> None:
    """A default ``storage_nested_method`` of *fix_usage* (the ``howto_stochastics`` example of FlexTool 3.41.3 to 4.1.1
    had it): written on the storages that relied on it, then *fix_nothing* is the default.  A run ignored that default,
    so results can change: the storages and the consequences are printed.  Nothing in a database already at 90.
    Idempotent; no commit."""
    cls, name = _NESTED
    pdef = _pdef_or_none(db, cls, name)
    if pdef is None or _staged_version(db) >= 90 or pdef["parsed_value"] != "fix_usage":
        return

    def valued() -> set[tuple[str, str]]:
        return {(pv["entity_byname"][0], pv["alternative_name"])
                for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name)
                if pv["parsed_value"] is not None}

    before = valued()
    where = write_former_default(db, cls, name, "fix_usage", 90)
    storages = sorted({storage for storage, _alternative in valued() - before})
    value, type_ = to_database("fix_nothing")
    db.update_parameter_definition(id=pdef["id"], default_value=value, default_type=type_)
    head = f"v90: the default {name} of {cls} was fix_usage and is fix_nothing again.  "
    if not storages:
        print(head + "No value written: no storage relied on it.")
        return
    count = "1 storage" if len(storages) == 1 else f"{len(storages)} storages"
    print(f"{head}Until now a run ignored that default; fix_usage is now written on the {count} that relied on it: "
          f"{', '.join(storages)}.\n"
          "  Results of nested solves can change: their storages get usage limits that they did not have.\n"
          "  A run stops with an input error if a solve on representative periods hands its plans to such a storage in a "
          "lower solve.\n"
          f"  To keep the old behaviour, set {name} of these storages to fix_nothing.\n"
          f"  Written: {where}")


def _v90_method_defaults(db) -> None:
    """The empty method defaults of :data:`V90_METHOD_DEFAULTS` put back; nothing is written on entities, since a run
    used the same member when none was stored.  The exception, ``constraint.sense``, and the storages to check when
    ``storage_start_end_method`` is put back are printed (:func:`_v90_constraints_that_now_apply`,
    :func:`_v90_free_starts`).  A default that is not empty stays.  Idempotent; no commit."""
    definitions = {(d["entity_class_name"], d["name"]): d for d in db.find_parameter_definitions()}
    restored = []
    for cls, methods in V90_METHOD_DEFAULTS.items():
        for name, member in methods.items():
            pdef = definitions.get((cls, name))
            if pdef is None or (pdef["default_value"] is not None and pdef["parsed_value"] is not None):
                continue
            if (cls, name) == _STORAGE_START:
                _v90_free_starts(db)
            if (cls, name) == SENSE:
                _v90_constraints_that_now_apply(db, member)
            value, type_ = to_database(member)
            db.update_parameter_definition(id=pdef["id"], default_value=value, default_type=type_)
            if (cls, name) != SENSE:
                restored.append(f"{cls}.{name}")
    if restored:
        print(f"v90: {len(restored)} empty method default(s) put back to FlexTool's (results unchanged): "
              f"{', '.join(restored)}")


def constraints_without_sense(db) -> list[str]:
    """``constraint <name> (<scenarios>)`` for each constraint that an active scenario reads without a ``sense``: with an
    empty default they are not enforced, and with FlexTool's they are."""
    scenarios = scenarios_or_all(db)
    senses: dict[str, dict[str, object]] = {}
    for pv in db.find_parameter_values(entity_class_name=SENSE[0], parameter_definition_name=SENSE[1]):
        senses.setdefault(pv["entity_byname"][0], {})[pv["alternative_name"]] = pv["parsed_value"]
    names = sorted(e["entity_byname"][0] for e in db.find_entities(entity_class_name=SENSE[0]))
    off = inactive_in_scenarios(db, SENSE[0], names, scenarios)
    lines = []
    for name in names:
        using = [s for s, alts in scenarios.items()
                 if (s, name) not in off and winning_value(alts, senses.get(name, {})) is None]
        if using:
            lines.append(f"constraint {name} ({scenarios_text(using)})")
    return lines


def _v90_constraints_that_now_apply(db, member: str) -> None:
    """Print :func:`constraints_without_sense`: until now they were not enforced, and the default *member* that is put
    back enforces them."""
    lines = constraints_without_sense(db)
    print(f"v90: the default sense of constraint was empty and is {member} again.")
    if lines:
        print("v90: these constraints have no sense of their own.  Until now they were not enforced; now they apply as "
              f"{member} (results can change).  Give them the sense you mean, or remove them:")
        print("\n".join(f"  {line}" for line in lines))


def _v90_free_starts(db) -> None:
    """Print the storages whose start the version 77 upgrade would have kept fixed, had an old Spine library not lost
    the default ``storage_start_end_method``: they have a start value from before that upgrade and no method, so their
    start is free.  Nothing is written: many models bind their storages in another way."""
    commits = {getattr(c["id"], "db_id", c["id"]): (str(c["date"] or "")[:10], c["comment"] or "")
               for c in db.get_items("commit")}
    name, since = _LOST_DEFAULTS_COMMIT
    v77 = [i for i, (_date, comment) in commits.items() if comment.startswith(_V77_COMMIT) and i is not None]
    if not v77 or not any(comment == name and date >= since for date, comment in commits.values()):
        return
    methods, starts, ends, scenarios, inactive = _v77_storage_inputs(db, _STORAGE_START[0])
    origins = value_origins(next(
        (md["value"] for md in db.get_items("metadata") if md["name"] == V85_ORIGINS_KEY), None))
    set_in = {(pv["entity_byname"][0], pv["alternative_name"]): getattr(pv["commit_id"], "db_id", pv["commit_id"])
              for pv in db.find_parameter_values(entity_class_name=_STORAGE_START[0],
                                                 parameter_definition_name="storage_state_start")}
    lines = []
    for key in classify_storage_default(methods, starts, ends, scenarios, _OLD_STORAGE_START, inactive):
        storage, alternative = key
        commit = origins.get((storage, "storage_state_start", alternative), (None, set_in.get(key)))[1]
        if commit is None or commit < min(v77):
            using = [s for s, alts in scenarios.items() if alternative in alts]
            where = scenarios_text(using) if using else "in no scenario"
            lines.append(f"  storage {storage} [{alternative}] ({where})")
    if lines:
        print("v90: an old Spine library had lost the default storage_start_end_method (fix_start) of this database, "
              "so these storages start free although they have a start value.  Give them storage_start_end_method "
              "fix_start if the start should be fixed (results then change):")
        print("\n".join(lines))


def _migrate_v90_schema_batch(db) -> None:
    """All schema changes of database version 89 -> 90, committed at the end: the new names
    (:func:`~.v90_names.rename_v90`, first: the other parts know the new ones), the value types (:func:`_v90_types`) and
    the parameter groups (:func:`_v90_groups`) of the shipped schema, the descriptions of the limits and the cumulative
    price ladder (:data:`V90_TEXTS`), the marker of that ladder (:func:`_v90_ladder_marker`) and the defaults
    (:func:`_v90_changed_defaults`, :func:`_v90_nested_usage`, :func:`_v90_method_defaults`).  Idempotent.

    The types come last: when an earlier step of the same migration created the definition, spinedb_api puts its first
    type list back at the next update of another field (``price_ladder_cumulative``, a database older than 40)."""
    rename_v90(db)
    _v90_groups(db)
    _replace_text_pairs(db, V90_TEXTS)
    _v90_changed_defaults(db)
    _v90_nested_usage(db)
    _v90_method_defaults(db)
    _v90_types(db)
    _v90_ladder_marker(db)
    _commit_step(db, "v90: new names; value types and parameter groups of an upgraded database as in the shipped schema; "
                     "descriptions of the limits and the cumulative price ladder; the shipped defaults")
