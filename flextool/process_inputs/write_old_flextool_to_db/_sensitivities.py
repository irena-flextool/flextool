"""Sensitivity import: :func:`write_sensitivities_to_db` and the per-sheet ``_apply_*_override`` functions.

Part of :mod:`flextool.process_inputs.write_old_flextool_to_db` (see the package docstring)."""

from __future__ import annotations

from typing import Any
from spinedb_api import Array, DatabaseMapping, SpineDBAPIError
from flextool.update_flextool.db_handle import open_database_mapping
from spinedb_api.exception import NothingToCommit

from flextool.process_inputs.read_old_flextool import (
    OldFlexToolData,
    SensitivityOverride,
    UnitInstance,
)
from flextool.process_inputs.write_old_flextool_to_db._report import (
    UnmappedItem,
    _Counters,
)
from flextool.process_inputs.write_old_flextool_to_db._helpers import (
    _add_item,
    _add_param,
    _find_inflow_profile,
    _ft2_capacity,
    _ft2_has_storage,
    _ft2_max_invest,
    _get_master_param,
    _get_reserve_method,
    _get_unit_name,
    _get_unit_node_name,
    _get_unit_type_param,
    _inflow_storage_node,
    _make_time_map,
    _needs_charger_discharger,
    _norm_key,
    _positive,
    _add_scenario,
    logger,
)
from flextool.process_inputs.write_old_flextool_to_db._units import (
    _ONLINE_COLUMNS,
    _online_in_invest_note,
    _write_charge_limit,
    _write_online_params,
    _write_ramps,
    RAMP_COLUMNS,
)
from flextool.process_inputs.write_old_flextool_to_db._unmapped import (
    _UNMAPPED,
    _is_cosmetic,
    _sensitivity_invested_capacity_items,
)
from flextool.process_inputs.write_old_flextool_to_db._network import (
    NO_STORAGE_MEMBER,
    _constraint_groups,
    _node_group_name,
    unit_group_storage_clashes,
    unit_group_storage_name,
    write_group_invest_limits,
)
from flextool.process_inputs.write_old_flextool_to_db._version import (
    _require_import_version,
)


# ---------------------------------------------------------------------------
# Sensitivity import
# ---------------------------------------------------------------------------


def _unknown_sensitivity(
    counters: _Counters,
    scenario: str,
    section: str,
    param: str,
    entity: str | None,
) -> None:
    """Report a sensitivity override the importer does not translate."""
    if _is_cosmetic(_norm_key(param)):
        return
    entities = [f"{entity} [{scenario}]" if entity else f"[{scenario}]"]
    logger.warning("Sensitivity %s: %s '%s' is not translated", scenario,
                   section, param)
    column = _norm_key(param)
    reason = _UNMAPPED.get((section, column))
    if reason is None:
        reason = (
            "the sensitivity import does not translate this column (the base "
            "import may). Set the FlexTool 4 value by hand in alternative "
            f"'{scenario}'."
        )
    counters.unmapped.append(UnmappedItem(
        f"Sensitivity definitions / {section}", param, entities, reason,
    ))


def _build_existing_entity_set(db: DatabaseMapping) -> set[tuple[str, tuple[str, ...]]]:
    """Build a lookup set of (class_name, entity_byname) for all entities in the DB."""
    existing: set[tuple[str, tuple[str, ...]]] = set()
    for item in db.get_entity_items():
        class_name = item["entity_class_name"]
        byname = tuple(item["entity_byname"])
        existing.add((class_name, byname))
    return existing


def _entity_exists(
    existing_entities: set[tuple[str, tuple[str, ...]]],
    class_name: str,
    entity_byname: tuple[str, ...],
) -> bool:
    """Check if an entity exists in the lookup set."""
    return (class_name, entity_byname) in existing_entities


def _get_effective_master_params(
    data: OldFlexToolData,
    overrides: list[SensitivityOverride],
) -> dict[str, float]:
    """Merge base master params with all master overrides for a scenario.

    Returns a dict of all master params with overrides applied on top.
    """
    params = dict(data.master.params)
    for ov in overrides:
        if ov.section == "master" and isinstance(ov.value, (int, float)):
            params[ov.param_name] = float(ov.value)
    return params


def _apply_master_override(
    ov: SensitivityOverride,
    data: OldFlexToolData,
    effective_master: dict[str, float],
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
) -> None:
    """Apply a single master-section sensitivity override."""
    param = ov.param_name.lower().replace("_", " ")
    value = ov.value

    if "co2" in param and "cost" in param:
        # co2_cost -> group.co2_price on the co2_price group
        if _entity_exists(existing_entities, "group", ("co2_price",)):
            _add_param(db, "group", ("co2_price",), "co2_price", value, alt_name, counters)
        else:
            logger.warning("co2_price group not found; skipping co2_cost override.")

    elif "loss of load penalty" in param or "loss_of_load_penalty" in ov.param_name.lower():
        # Set penalty_up and penalty_down on ALL balance nodes
        for gn in data.grid_nodes:
            if _entity_exists(existing_entities, "node", (gn.node,)):
                _add_param(db, "node", (gn.node,), "penalty_up", value, alt_name, counters)
                _add_param(db, "node", (gn.node,), "penalty_down", value, alt_name, counters)

    elif "loss of reserves penalty" in param or "loss_of_reserves_penalty" in ov.param_name.lower():
        # Set penalty_reserve on all reserve groups
        for ng in data.node_groups:
            reserve_method = _get_reserve_method(ng.use_ts_reserve, ng.use_dynamic_reserve)
            if reserve_method is not None:
                rel = ("primary", "up", ng.name)
                if _entity_exists(existing_entities, "reserve__upDown__group", rel):
                    _add_param(db, "reserve__upDown__group", rel,
                               "penalty_reserve", value, alt_name, counters)

    elif "lack of inertia penalty" in param or "lack_of_inertia_penalty" in ov.param_name.lower():
        for ng in data.node_groups:
            if ng.inertia_limit_mws is not None and ng.inertia_limit_mws > 0:
                if _entity_exists(existing_entities, "group", (ng.name,)):
                    _add_param(db, "group", (ng.name,), "penalty_inertia",
                               value, alt_name, counters)

    elif "lack of capacity penalty" in param or "lack_of_capacity_penalty" in ov.param_name.lower():
        for group in _constraint_groups(data):
            if _positive(group.capacity_margin):
                if _entity_exists(existing_entities, "group", (group.name,)):
                    _add_param(db, "group", (group.name,), "penalty_capacity_margin",
                               value, alt_name, counters)

    elif "use capacity margin" in param or "use_capacity_margin" in ov.param_name.lower():
        enabled = float(value) == 1 if isinstance(value, (int, float)) else False
        for group in _constraint_groups(data):
            if _positive(group.capacity_margin):
                if _entity_exists(existing_entities, "group", (group.name,)):
                    if enabled:
                        _add_param(db, "group", (group.name,), "has_capacity_margin",
                                   "yes", alt_name, counters)
                        _add_param(db, "group", (group.name,), "capacity_margin",
                                   group.capacity_margin, alt_name, counters)
                    else:
                        _add_param(db, "group", (group.name,), "has_capacity_margin",
                                   "no", alt_name, counters)

    elif "use online" in param or "use_online" in ov.param_name.lower():
        pass  # with the units' online parameters, in _apply_online_overrides

    elif "use ramps" in param or "use_ramps" in ov.param_name.lower():
        pass  # with the units' ramp limits, in _apply_ramp_overrides

    elif "use non synchronous" in param or "use_non_synchronous" in ov.param_name.lower():
        enabled = float(value) == 1 if isinstance(value, (int, float)) else False
        for group in _constraint_groups(data):
            if _positive(group.non_synchronous_share):
                if _entity_exists(existing_entities, "group", (group.name,)):
                    if enabled:
                        _add_param(db, "group", (group.name,), "has_non_synchronous",
                                   "yes", alt_name, counters)
                        _add_param(db, "group", (group.name,), "non_synchronous_limit",
                                   group.non_synchronous_share, alt_name, counters)
                    else:
                        _add_param(db, "group", (group.name,), "has_non_synchronous",
                                   "no", alt_name, counters)

    elif "use inertia limit" in param or "use_inertia_limit" in ov.param_name.lower():
        enabled = float(value) == 1 if isinstance(value, (int, float)) else False
        for ng in data.node_groups:
            if ng.inertia_limit_mws is not None and ng.inertia_limit_mws > 0:
                if _entity_exists(existing_entities, "group", (ng.name,)):
                    if enabled:
                        _add_param(db, "group", (ng.name,), "has_inertia",
                                   "yes", alt_name, counters)
                        _add_param(db, "group", (ng.name,), "inertia_limit",
                                   ng.inertia_limit_mws, alt_name, counters)
                    else:
                        _add_param(db, "group", (ng.name,), "has_inertia",
                                   "no", alt_name, counters)

    elif "mode invest" in param or "mode dispatch" in param:
        # Handled separately in _apply_mode_overrides
        pass

    else:
        _unknown_sensitivity(counters, alt_name, "master", ov.param_name, None)


def _apply_mode_overrides(
    effective_master: dict[str, float],
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
) -> None:
    """Apply mode_invest / mode_dispatch overrides by computing effective mode."""
    mode_invest = False
    mode_dispatch = False
    for key, val in effective_master.items():
        key_lower = key.lower().replace("_", " ")
        if "mode invest" in key_lower and val == 1:
            mode_invest = True
        if "mode dispatch" in key_lower and val == 1:
            mode_dispatch = True

    if mode_invest and mode_dispatch:
        model_solves = Array(["invest"])
        if _entity_exists(existing_entities, "model", ("flexTool",)):
            _add_param(db, "model", ("flexTool",), "solves", model_solves, alt_name, counters)
        if _entity_exists(existing_entities, "solve", ("invest",)):
            _add_param(db, "solve", ("invest",), "contains_solves", "dispatch",
                       alt_name, counters)
    elif mode_invest:
        model_solves = Array(["invest"])
        if _entity_exists(existing_entities, "model", ("flexTool",)):
            _add_param(db, "model", ("flexTool",), "solves", model_solves, alt_name, counters)
    elif mode_dispatch:
        model_solves = Array(["dispatch"])
        if _entity_exists(existing_entities, "model", ("flexTool",)):
            _add_param(db, "model", ("flexTool",), "solves", model_solves, alt_name, counters)


def _apply_node_group_override(
    ov: SensitivityOverride,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
) -> None:
    """Apply a nodeGroup-section sensitivity override."""
    group_name = ov.entity_ids.get("nodeGroup")
    if not group_name:
        logger.warning("nodeGroup override missing 'nodeGroup' identifier; skipping.")
        return

    if not _entity_exists(existing_entities, "group", (group_name,)):
        logger.warning("Group '%s' not found in DB; skipping nodeGroup override.", group_name)
        return

    param_lower = ov.param_name.lower()
    value = ov.value

    if "capacity margin" in param_lower:
        _add_param(db, "group", (group_name,), "capacity_margin", value, alt_name, counters)
        _add_param(db, "group", (group_name,), "has_capacity_margin", "yes", alt_name, counters)
    elif "non synchronous" in param_lower:
        _add_param(db, "group", (group_name,), "non_synchronous_limit", value, alt_name, counters)
        _add_param(db, "group", (group_name,), "has_non_synchronous", "yes", alt_name, counters)
    elif "inertia limit" in param_lower:
        _add_param(db, "group", (group_name,), "inertia_limit", value, alt_name, counters)
        _add_param(db, "group", (group_name,), "has_inertia", "yes", alt_name, counters)
    elif "use ts_reserve" in param_lower or "use dynamic reserve" in param_lower:
        # Need both flags to determine reserve method; just set the one we have
        # The reserve_method logic needs both flags, so we compute from the override
        use_ts = None
        use_dyn = None
        if "ts_reserve" in param_lower:
            use_ts = float(value) if isinstance(value, (int, float)) else None
        if "dynamic reserve" in param_lower:
            use_dyn = float(value) if isinstance(value, (int, float)) else None
        reserve_method = _get_reserve_method(use_ts, use_dyn)
        if reserve_method is not None:
            rel = ("primary", "up", group_name)
            if _entity_exists(existing_entities, "reserve__upDown__group", rel):
                _add_param(db, "reserve__upDown__group", rel,
                           "reserve_method", reserve_method, alt_name, counters)
    else:
        _unknown_sensitivity(counters, alt_name, "nodeGroup", ov.param_name,
                             ov.entity_ids.get("nodeGroup"))


def _apply_online_overrides(
    overrides: list[SensitivityOverride],
    data: OldFlexToolData,
    effective_master: dict[str, float],
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
) -> None:
    """A scenario's ``use online`` and unit_type :data:`_ONLINE_COLUMNS` overrides (and the units-section ``min
    load`` / ``efficiency``, which the import gives the unit) → the online parameters of each unit they touch,
    from the scenario's values (units, else unit_type, else base) and its ``use online``
    (:func:`_write_online_params` with the base values, so every choice is explicit)."""
    # The last 'use online' key wins: an override's key follows the base's.
    use_online = [value for key, value in effective_master.items() if _norm_key(key) == "use online"][-1:] == [1]
    touches_all = any(ov.section == "master" and _norm_key(ov.param_name) == "use online" for ov in overrides)
    for unit in data.units:
        if unit.output_node is None:
            continue
        typed = {_norm_key(ov.param_name): ov.value for ov in overrides
                 if ov.section == "unit_type" and ov.entity_ids.get("unit type") == unit.unit_type
                 and _norm_key(ov.param_name) in _ONLINE_COLUMNS}
        own = {_norm_key(ov.param_name): ov.value for ov in overrides
               if ov.section == "units" and ov.entity_ids.get("unittype") == unit.unit_type
               and ov.entity_ids.get("output node") == unit.output_node
               and _norm_key(ov.param_name) in ("min load", "efficiency")}
        if not (touches_all or typed or own):
            continue
        name = _get_unit_name(unit)
        if _needs_charger_discharger(unit, data):
            name = f"{name}_discharger"
        if not _entity_exists(existing_entities, "unit", (name,)):
            continue

        def base(column: str, unit: UnitInstance = unit) -> Any:
            return _get_unit_type_param(data, unit, column)

        def scenario(column: str, typed: dict = typed, own: dict = own, base=base) -> Any:
            return own.get(column, typed.get(column, base(column)))

        if not any(isinstance(get(column), (int, float)) and get(column) > 0 for get in (base, scenario)
                   for column in ("min load", "startup cost", "min uptime (h)", "min downtime (h)")):
            continue  # no online variables in the base or the scenario: nothing to write
        _write_online_params(db, name, alt_name, counters, scenario, use_online=use_online,
                             has_cf=unit.cf_profile is not None, base=base)


def _apply_ramp_overrides(
    overrides: list[SensitivityOverride],
    data: OldFlexToolData,
    effective_master: dict[str, float],
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
) -> None:
    """A scenario's ``use ramps`` and unit_type ramp overrides → the ramp limits of each unit they touch, from the
    scenario's speeds (unit_type override, else base) and its ``use ramps`` (FT2 has no ramp limit without it,
    ``flexModel.mod`` 240-241), written over what the base wrote (:func:`_write_ramps` with the base's speeds).
    A storage unit's charger and discharger arcs both get them, as in the base."""
    use_ramps = [value for key, value in effective_master.items() if _norm_key(key) == "use ramps"][-1:] == [1]
    base_use_ramps = _get_master_param(data, "use ramps") == 1
    touches_all = any(ov.section == "master" and _norm_key(ov.param_name) == "use ramps" for ov in overrides)
    for unit in data.units:
        if unit.output_node is None:
            continue
        typed: dict[int, Any] = {}
        for ov in overrides:
            key = _norm_key(ov.param_name)
            if ov.section == "unit_type" and ov.entity_ids.get("unit type") == unit.unit_type:
                if "ramp up" in key:
                    typed[0] = ov.value
                elif "ramp down" in key:
                    typed[1] = ov.value
        if not (touches_all or typed):
            continue
        base = tuple(_get_unit_type_param(data, unit, column) for column in RAMP_COLUMNS)
        scenario = tuple(typed.get(i, value) for i, value in enumerate(base))
        if not any(_positive(speed) for speed in base + scenario):
            continue  # no ramp limit in the base or the scenario: nothing to write
        speeds = scenario if use_ramps else (None, None)
        name = _get_unit_name(unit)
        arcs = ([(f"{name}_charger", f"{name}_storage"), (f"{name}_discharger", unit.output_node)]
                if _needs_charger_discharger(unit, data) else [(name, unit.output_node)])
        for arc in arcs:
            if _entity_exists(existing_entities, "unit__outputNode", arc):
                _write_ramps(db, arc, speeds, alt_name, counters,
                             base=base if base_use_ramps else (None, None))


def _write_invest_limit(db: DatabaseMapping, class_name: str, targets: tuple[str, ...], limit: float,
                        alt_name: str, counters: _Counters) -> None:
    """``invest_max_total`` *limit* on *targets*, with ``invest_method invest_total`` when it is above 0 (0 forbids
    the investment, whatever method the base gave)."""
    for target in targets:
        _add_param(db, class_name, (target,), "invest_max_total", limit, alt_name, counters)
        if limit > 0:
            _add_param(db, class_name, (target,), "invest_method", "invest_total", alt_name, counters)


def _scenario_group_max(data: OldFlexToolData, overrides: list[SensitivityOverride],
                        group: str | None) -> tuple[float | None, float | None]:
    """The scenario's (max invest MW, max invest MWh) of unitGroup *group*: its override, else the workbook's."""
    base = next((ug for ug in data.unit_groups if group and ug.name == group), None)
    limits = {False: None if base is None else base.max_invest_mw,
              True: None if base is None else base.max_invest_mwh}
    for ov in overrides:
        kind = _unit_group_limit(ov) if ov.section == "unitGroup" and ov.entity_ids.get("unitGroup") == group else None
        if kind is not None and kind[1]:
            limits[kind[0]] = float(ov.value) if isinstance(ov.value, (int, float)) else None
    return limits[False], limits[True]


def _apply_invest_limit_overrides(
    overrides: list[SensitivityOverride],
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
) -> None:
    """A scenario's units ``max invest (MW)`` / ``max invest (MWh)`` and unitGroup maximum overrides → the (MW, MWh)
    investment limits of each unit they touch (the group's members for a group override), from the scenario's
    values (:func:`_ft2_max_invest`: the own limit, else through the kW/kWh ratio, else no limit under a unitGroup
    maximum); MW on the unit (charger and discharger), MWh on its storage node while it has a storage."""
    groups = {ov.entity_ids.get("unitGroup") for ov in overrides
              if ov.section == "unitGroup" and (_unit_group_limit(ov) or (False, False))[1]}
    for unit in data.units:
        if unit.output_node is None:
            continue
        ids = {"unittype": unit.unit_type, "output node": unit.output_node}
        own = any(ov.section == "units" and all(ov.entity_ids.get(k) == v for k, v in ids.items())
                  and _units_override_kind(ov.param_name.lower()) in ("max_invest_mw", "max_invest_mwh")
                  for ov in overrides)
        if not own and not (unit.unit_group and unit.unit_group in groups):
            continue
        max_mw, _ = _scenario_override(overrides, ids, "max_invest_mw", unit.max_invest_mw)
        max_mwh, _ = _scenario_override(overrides, ids, "max_invest_mwh", unit.max_invest_mwh)
        storage, _ = _scenario_override(overrides, ids, "storage_mwh", unit.storage_mwh)
        invested, _ = _scenario_override(overrides, ids, "invested_mwh", unit.invested_storage_mwh)
        ratio = _get_unit_type_param(data, unit, "fixed kw/kwh ratio")
        group_mw, group_mwh = _scenario_group_max(data, overrides, unit.unit_group)
        limit_mw, limit_mwh = _ft2_max_invest(max_mw, max_mwh, ratio, group_max_mw=group_mw, group_max_mwh=group_mwh)
        if not _ft2_has_storage(_ft2_capacity(storage, invested), None, max_mw, max_mwh, ratio):
            limit_mwh = 0.0
        name = _get_unit_name(unit)
        if _needs_charger_discharger(unit, data):
            units, node = (f"{name}_charger", f"{name}_discharger"), f"{name}_storage"
        else:
            units, node = (name,), (_get_unit_node_name(unit, data) if unit.inflow_profile else None)
        _write_invest_limit(db, "unit", tuple(u for u in units if _entity_exists(existing_entities, "unit", (u,))),
                            limit_mw, alt_name, counters)
        if node is not None and _entity_exists(existing_entities, "node", (node,)):
            _write_invest_limit(db, "node", (node,), limit_mwh, alt_name, counters)


def _apply_unit_type_override(
    ov: SensitivityOverride,
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
) -> None:
    """Apply a unit_type-section override to ALL units of that type."""
    type_name = ov.entity_ids.get("unit type")
    if not type_name:
        logger.warning("unit_type override missing 'unit type' identifier; skipping.")
        return

    param_lower = ov.param_name.lower()
    value = ov.value

    # Find all units with this unit_type
    matching_units = [u for u in data.units if u.unit_type == type_name and u.output_node]

    if not matching_units:
        logger.warning("No units found for unit_type '%s'; skipping override.", type_name)
        return

    for unit in matching_units:
        unit_name = _get_unit_name(unit)
        is_storage = _needs_charger_discharger(unit, data)

        if is_storage:
            charger = f"{unit_name}_charger"
            discharger = f"{unit_name}_discharger"
            if not _entity_exists(existing_entities, "unit", (discharger,)):
                logger.warning("Unit '%s' (discharger) not found in DB; skipping.", discharger)
                continue
        else:
            if not _entity_exists(existing_entities, "unit", (unit_name,)):
                logger.warning("Unit '%s' not found in DB; skipping.", unit_name)
                continue
        storage_node = f"{unit_name}_storage" if is_storage else _inflow_storage_node(data, unit)

        if "efficiency" == param_lower:
            if is_storage:
                _add_param(db, "unit", (discharger,), "efficiency", value, alt_name, counters)
            else:
                _add_param(db, "unit", (unit_name,), "efficiency", value, alt_name, counters)
        elif "eff charge" in param_lower:
            if is_storage:
                _add_param(db, "unit", (charger,), "efficiency", value, alt_name, counters)
                _write_charge_limit(db, charger, f"{unit_name}_storage", value, alt_name, counters,
                                    sensitivity=True)
        elif _norm_key(param_lower) in _ONLINE_COLUMNS:
            pass  # min load, eff at min load, start-up cost, min times: _apply_online_overrides
        elif "availability" == param_lower:
            # Capacity margin only in FT2; not FT4 unit.availability.
            counters.unmapped.append(UnmappedItem(
                "Sensitivity definitions / unit_type", ov.param_name,
                [f"{unit_name} [{alt_name}]"],
                _UNMAPPED[("unit_type", "availability")],
            ))
        elif "inv.cost/kwh" in param_lower:
            # The storage cost: on the storage node, as in the base import.
            if storage_node is not None:
                _add_param(db, "node", (storage_node,), "invest_cost",
                           value, alt_name, counters)
            else:
                _unknown_sensitivity(counters, alt_name, "unit_type",
                                     ov.param_name, unit_name)
        elif "inv.cost/kw" in param_lower or "inv cost" in param_lower:
            target = discharger if is_storage else unit_name
            _add_param(db, "unit", (target,), "invest_cost", value, alt_name, counters)
        elif "fixed cost" in param_lower:
            target = discharger if is_storage else unit_name
            _add_param(db, "unit", (target,), "fixed_cost", value, alt_name, counters)
        elif "lifetime" == param_lower or "interest" == param_lower:
            # On every entity the base gives them: the unit (charger and discharger) and its storage.
            key = "lifetime" if param_lower == "lifetime" else "discount_rate"
            for target in ((charger, discharger) if is_storage else (unit_name,)):
                _add_param(db, "unit", (target,), key, value, alt_name, counters)
            if storage_node is not None:
                _add_param(db, "node", (storage_node,), key, value, alt_name, counters)
        elif "o&m cost" in param_lower:
            if is_storage:
                rel = (discharger, unit.output_node)
            else:
                rel = (unit_name, unit.output_node)
            if _entity_exists(existing_entities, "unit__outputNode", rel):
                _add_param(db, "unit__outputNode", rel,
                           "other_operational_cost", value, alt_name, counters)
        elif "ramp up" in param_lower or "ramp down" in param_lower:
            pass  # with use_ramps, in _apply_ramp_overrides
        elif "self discharge" in param_lower:
            storage_node = f"{unit_name}_storage"
            if _entity_exists(existing_entities, "node", (storage_node,)):
                _add_param(db, "node", (storage_node,), "self_discharge_loss",
                           value, alt_name, counters)
        elif "non synchronous" in param_lower:
            is_ns = "yes" if (isinstance(value, (int, float)) and float(value) == 1) else "no"
            if is_storage:
                for sub, node in ((charger, unit.output_node), (discharger, unit.output_node)):
                    rel = (sub, node)
                    if _entity_exists(existing_entities, "unit__outputNode", rel):
                        _add_param(db, "unit__outputNode", rel,
                                   "is_non_synchronous", is_ns, alt_name, counters)
            else:
                rel = (unit_name, unit.output_node)
                if _entity_exists(existing_entities, "unit__outputNode", rel):
                    _add_param(db, "unit__outputNode", rel,
                               "is_non_synchronous", is_ns, alt_name, counters)
        elif "inertia constant" in param_lower:
            if is_storage:
                for sub, node in ((charger, unit.output_node), (discharger, unit.output_node)):
                    rel = (sub, node)
                    if _entity_exists(existing_entities, "unit__outputNode", rel):
                        _add_param(db, "unit__outputNode", rel,
                                   "inertia_constant", value, alt_name, counters)
            else:
                rel = (unit_name, unit.output_node)
                if _entity_exists(existing_entities, "unit__outputNode", rel):
                    _add_param(db, "unit__outputNode", rel,
                               "inertia_constant", value, alt_name, counters)
        else:
            _unknown_sensitivity(counters, alt_name, "unit_type", ov.param_name,
                                 type_name)


def _apply_fuel_override(
    ov: SensitivityOverride,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
) -> None:
    """Apply a fuel-section sensitivity override."""
    fuel_name = ov.entity_ids.get("fuel")
    if not fuel_name:
        logger.warning("fuel override missing 'fuel' identifier; skipping.")
        return

    if not _entity_exists(existing_entities, "commodity", (fuel_name,)):
        logger.warning("Commodity '%s' not found in DB; skipping fuel override.", fuel_name)
        return

    param_lower = ov.param_name.lower()
    value = ov.value

    if "price" in param_lower:
        _add_param(db, "commodity", (fuel_name,), "price", value, alt_name, counters)
    elif "co2" in param_lower:
        _add_param(db, "commodity", (fuel_name,), "co2_content", value, alt_name, counters)
    else:
        _unknown_sensitivity(counters, alt_name, "fuel", ov.param_name,
                             ov.entity_ids.get("fuel"))


def _unit_group_limit(ov: SensitivityOverride) -> tuple[bool, bool] | None:
    """(MWh, maximum) of a unitGroup ``max/min invest MW(h)`` override, else ``None``."""
    param_lower = ov.param_name.lower()
    if "invest" not in param_lower or not ("max" in param_lower or "min" in param_lower):
        return None
    return "mwh" in param_lower, "max" in param_lower


def _apply_unit_group_override(
    ov: SensitivityOverride,
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
    scenario_overrides: list[SensitivityOverride],
) -> None:
    """Apply a unitGroup-section sensitivity override: the scenario's MW (or MWh) limits of the group, the
    base's where the scenario has no override, written once with the first override of the pair."""
    group_name = ov.entity_ids.get("unitGroup")
    if not group_name:
        logger.warning("unitGroup override missing 'unitGroup' identifier; skipping.")
        return

    if not _entity_exists(existing_entities, "group", (group_name,)):
        logger.warning("Group '%s' not found in DB; skipping unitGroup override.", group_name)
        return

    kind = _unit_group_limit(ov)
    if kind is None:
        _unknown_sensitivity(counters, alt_name, "unitGroup", ov.param_name, group_name)
        return
    mwh = kind[0]
    target = unit_group_storage_name(group_name) if mwh else group_name
    if mwh and unit_group_storage_clashes(data, group_name):
        counters.unmapped.append(UnmappedItem(
            "Sensitivity definitions / unitGroup", ov.param_name, [f"{group_name} [{alt_name}]"],
            f"FlexTool 4 gives the MWh limits to a group '{unit_group_storage_name(group_name)}' of the unit "
            "group's storages, but the workbook already has a group of that name, so the value was not carried "
            "over. Rename that group and import again, or set it on a group of the storages by hand."))
        return
    if not _entity_exists(existing_entities, "group", (target,)):
        counters.unmapped.append(UnmappedItem(
            "Sensitivity definitions / unitGroup", ov.param_name, [f"{group_name} [{alt_name}]"],
            NO_STORAGE_MEMBER))
        return
    pair = [o for o in scenario_overrides
            if o.section == "unitGroup" and o.entity_ids.get("unitGroup") == group_name
            and (_unit_group_limit(o) or (None,))[0] == mwh]
    if pair[0] is not ov:
        return
    base = next((ug for ug in data.unit_groups if ug.name == group_name), None)
    limits = {True: None, False: None}
    if base is not None:
        limits = ({True: base.max_invest_mwh, False: base.min_invest_mwh} if mwh
                  else {True: base.max_invest_mw, False: base.min_invest_mw})
    for other in pair:
        limits[_unit_group_limit(other)[1]] = (
            float(other.value) if isinstance(other.value, (int, float)) else None)
    write_group_invest_limits(db, target, limits[True], limits[False], alt_name, counters, scenario=True)


def _units_override_kind(param_lower: str) -> str | None:
    """The capacity or investment-limit column a units override sets (the
    order of the :func:`_apply_units_override` branches), else ``None``."""
    if param_lower in ("capacity (mw)", "capacity"):
        return "capacity"
    if "invested capacity" in param_lower:
        return "invested_mw"
    if "max invest (mw)" in param_lower and "mwh" not in param_lower:
        return "max_invest_mw"
    if "invested storage" in param_lower:
        return "invested_mwh"
    if "max invest (mwh)" in param_lower:
        return "max_invest_mwh"
    if "storage (mwh)" in param_lower or (
        "storage" in param_lower and "invest" not in param_lower
        and "start" not in param_lower and "finish" not in param_lower
    ):
        return "storage_mwh"
    return None


def _scenario_override(
    overrides: list[SensitivityOverride], ids: dict[str, str | None],
    kind: str, base: float | None,
) -> tuple[float | None, bool]:
    """(value, overridden) of a units capacity column in one scenario: its
    override for the unit with ``ids`` (unittype, output node), else ``base``."""
    for other in reversed(overrides):
        if (other.section == "units"
                and all(other.entity_ids.get(k) == v for k, v in ids.items())
                and _units_override_kind(other.param_name.lower()) == kind
                and isinstance(other.value, (int, float))):
            return float(other.value), True
    return base, False


def _apply_units_override(
    ov: SensitivityOverride,
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
    scenario_overrides: list[SensitivityOverride] | None = None,
) -> None:
    """Apply a units-section sensitivity override.

    ``capacity`` and ``invested capacity`` (``storage`` and ``invested
    storage``) are one FT4 ``existing`` (:func:`_ft2_capacity`): each takes
    the other from the scenario's own override, else from the base workbook,
    and the pair is written once.
    """
    unit_type = ov.entity_ids.get("unittype")
    output_node = ov.entity_ids.get("output node")

    if not unit_type or not output_node:
        logger.warning(
            "units override missing 'unittype' or 'output node'; skipping. IDs: %s",
            ov.entity_ids,
        )
        return

    unit_name = f"{unit_type}_{output_node}"

    # Identify the base unit and whether it's a pure storage pattern
    base_unit = next(
        (u for u in data.units
         if u.unit_type == unit_type and u.output_node == output_node),
        None,
    )
    is_storage = base_unit is not None and _needs_charger_discharger(base_unit, data)

    if is_storage:
        charger = f"{unit_name}_charger"
        discharger = f"{unit_name}_discharger"
        storage_node = f"{unit_name}_storage"
        if not _entity_exists(existing_entities, "unit", (discharger,)):
            logger.warning("Unit '%s' (discharger) not found in DB; skipping.", discharger)
            return
    else:
        if not _entity_exists(existing_entities, "unit", (unit_name,)):
            logger.warning("Unit '%s' not found in DB; skipping units override.", unit_name)
            return

    param_lower = ov.param_name.lower()
    value = ov.value
    ids = {"unittype": unit_type, "output node": output_node}
    overrides = scenario_overrides if scenario_overrides is not None else [ov]

    def capacity_pair(kind: str, other: str, base_other: float | None) -> float | None:
        """FT4 existing for a capacity / invested capacity override; None when
        the scenario's override of ``other`` writes it instead (it is later
        in the order of the branches: the capacity branch writes)."""
        other_value, other_overridden = _scenario_override(overrides, ids, other, base_other)
        if other_overridden and kind in ("invested_mw", "invested_mwh"):
            return None
        mine = float(value) if isinstance(value, (int, float)) else None
        return _ft2_capacity(mine, other_value)

    def base_of(attr: str) -> float | None:
        return None if base_unit is None else getattr(base_unit, attr)

    ratio = (None if base_unit is None
             else _get_unit_type_param(data, base_unit, "fixed kw/kwh ratio"))

    def write_node_type(storage_target: str) -> None:
        """``storage`` while the node has capacity or can invest in it, else
        ``balance`` (no state variable).  Written once per scenario, by the
        last of its storage / invested storage / max invest (MWh) overrides."""
        last = None
        for other in overrides:
            if (other.section == "units"
                    and all(other.entity_ids.get(k) == v for k, v in ids.items())
                    and _units_override_kind(other.param_name.lower())
                    in ("storage_mwh", "invested_mwh", "max_invest_mwh")):
                last = other
        if last is not ov:
            return
        storage, _ = _scenario_override(overrides, ids, "storage_mwh",
                                        base_of("storage_mwh"))
        invested, _ = _scenario_override(overrides, ids, "invested_mwh",
                                         base_of("invested_storage_mwh"))
        max_mw, _ = _scenario_override(overrides, ids, "max_invest_mw", base_of("max_invest_mw"))
        max_mwh, _ = _scenario_override(overrides, ids, "max_invest_mwh", base_of("max_invest_mwh"))
        has_storage = _ft2_has_storage(_ft2_capacity(storage, invested), None, max_mw, max_mwh, ratio)
        _add_param(db, "node", (storage_target,), "node_type",
                   "storage" if has_storage else "balance", alt_name, counters)

    if "capacity (mw)" == param_lower or param_lower == "capacity" or (
        "invested capacity" in param_lower
    ):
        kind = "capacity" if "invested" not in param_lower else "invested_mw"
        other = "invested_mw" if kind == "capacity" else "capacity"
        base_other = (None if base_unit is None else
                      base_unit.invested_capacity_mw if kind == "capacity"
                      else base_unit.capacity_mw)
        existing = capacity_pair(kind, other, base_other)
        if existing is not None:
            for target in ((charger, discharger) if is_storage else (unit_name,)):
                _add_param(db, "unit", (target,), "existing", existing, alt_name, counters)
    elif "max invest (mw)" in param_lower and "mwh" not in param_lower:
        pass  # with the unit's other investment limits, in _apply_invest_limit_overrides
    elif "invested storage" in param_lower:
        storage_target = storage_node if is_storage else _get_unit_node_name(base_unit, data)
        existing = capacity_pair(
            "invested_mwh", "storage_mwh",
            None if base_unit is None else base_unit.storage_mwh)
        if _entity_exists(existing_entities, "node", (storage_target,)):
            if existing is not None:
                _add_param(db, "node", (storage_target,), "existing", existing,
                           alt_name, counters)
            write_node_type(storage_target)
    elif "max invest (mwh)" in param_lower:
        # The limits with the unit's others, in _apply_invest_limit_overrides; here whether it stays a storage.
        storage_target = storage_node if is_storage else _get_unit_node_name(base_unit, data)
        if _entity_exists(existing_entities, "node", (storage_target,)):
            write_node_type(storage_target)
    elif "storage (mwh)" in param_lower or (
        "storage" in param_lower and "invest" not in param_lower and "start" not in param_lower and "finish" not in param_lower
    ):
        storage_target = storage_node if is_storage else _get_unit_node_name(base_unit, data)
        existing = capacity_pair(
            "storage_mwh", "invested_mwh",
            None if base_unit is None else base_unit.invested_storage_mwh)
        if _entity_exists(existing_entities, "node", (storage_target,)):
            _add_param(db, "node", (storage_target,), "existing", existing,
                       alt_name, counters)
            write_node_type(storage_target)
    elif "inv.cost/kw" in param_lower or "inv cost" in param_lower:
        target = discharger if is_storage else unit_name
        _add_param(db, "unit", (target,), "invest_cost", value, alt_name, counters)
    elif "efficiency" == param_lower:
        target = discharger if is_storage else unit_name
        _add_param(db, "unit", (target,), "efficiency", value, alt_name, counters)
    elif "eff charge" in param_lower:
        if is_storage:
            _add_param(db, "unit", (charger,), "efficiency", value, alt_name, counters)
            _write_charge_limit(db, charger, storage_node, value, alt_name, counters, sensitivity=True)
    elif "min load" in param_lower:
        pass  # with the unit's other online parameters, in _apply_online_overrides
    elif "inflow multiplier" in param_lower:
        # Re-read the original inflow profile, apply the new multiplier,
        # and write to the unit's inflow node under this alternative
        multiplier = float(value) if value else 0.0
        if base_unit and base_unit.inflow_profile:
            inflow_ts = _find_inflow_profile(data, base_unit.inflow_profile)
            if inflow_ts and inflow_ts.data:
                scaled = {k: v * multiplier for k, v in inflow_ts.data.items()}
                inflow_map = _make_time_map(scaled)
                inflow_node = _get_unit_node_name(base_unit, data)
                if _entity_exists(existing_entities, "node", (inflow_node,)):
                    _add_param(db, "node", (inflow_node,), "inflow",
                               inflow_map, alt_name, counters)
                else:
                    logger.warning(
                        "Inflow node '%s' not found; cannot apply inflow multiplier.",
                        inflow_node,
                    )
            else:
                logger.warning(
                    "Inflow profile '%s' not found for unit '%s'; cannot apply multiplier.",
                    base_unit.inflow_profile, unit_name,
                )
        else:
            logger.warning(
                "No inflow profile for unit '%s'; cannot apply inflow multiplier.",
                unit_name,
            )
    else:
        _unknown_sensitivity(counters, alt_name, "units", ov.param_name,
                             unit_name)


def _apply_grid_node_override(
    ov: SensitivityOverride,
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
) -> None:
    """Apply a gridNode-section sensitivity override."""
    node_name = ov.entity_ids.get("node")
    if not node_name:
        logger.warning("gridNode override missing 'node' identifier; skipping.")
        return

    if not _entity_exists(existing_entities, "node", (node_name,)):
        logger.warning("Node '%s' not found in DB; skipping gridNode override.", node_name)
        return

    param_lower = ov.param_name.lower()
    value = ov.value

    if "demand" in param_lower:
        _add_param(db, "node", (node_name,), "annual_flow", value, alt_name, counters)
    elif "capacity margin" in param_lower or "non synchronous" in param_lower:
        # FT2's node-level margin / share: the node's own group (_constraint_groups).
        group = _node_group_name(node_name)
        margin = "capacity margin" in param_lower
        if _entity_exists(existing_entities, "group", (group,)):
            _add_param(db, "group", (group,), "capacity_margin" if margin else "non_synchronous_limit",
                       value, alt_name, counters)
            _add_param(db, "group", (group,), "has_capacity_margin" if margin else "has_non_synchronous",
                       "yes", alt_name, counters)
        else:
            counters.unmapped.append(UnmappedItem(
                "Sensitivity definitions / gridNode", ov.param_name, [f"{node_name} [{alt_name}]"],
                f"FlexTool 4 gives a node's own {'capacity margin' if margin else 'non-synchronous share'} to a "
                f"group '{group}' of the node, which the import makes only for a node with a value in the "
                f"workbook. Not carried over: add the group (with the node) by hand and set the value in "
                f"alternative '{alt_name}'."))
    elif "use ts_reserve" in param_lower or "use dynamic reserve" in param_lower:
        use_ts = None
        use_dyn = None
        if "ts_reserve" in param_lower:
            use_ts = float(value) if isinstance(value, (int, float)) else None
        if "dynamic reserve" in param_lower:
            use_dyn = float(value) if isinstance(value, (int, float)) else None
        reserve_method = _get_reserve_method(use_ts, use_dyn)
        if reserve_method is not None:
            # Find the reserve group for this node
            for gn in data.grid_nodes:
                if gn.node == node_name:
                    for ng_name in gn.node_groups:
                        rel = ("primary", "up", ng_name)
                        if _entity_exists(existing_entities, "reserve__upDown__group", rel):
                            _add_param(db, "reserve__upDown__group", rel,
                                       "reserve_method", reserve_method, alt_name, counters)
    else:
        _unknown_sensitivity(counters, alt_name, "gridNode", ov.param_name,
                             ov.entity_ids.get("node"))


def _apply_node_node_override(
    ov: SensitivityOverride,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    existing_entities: set[tuple[str, tuple[str, ...]]],
    data: OldFlexToolData | None = None,
    overrides: list[SensitivityOverride] | None = None,
) -> None:
    """Apply a nodeNode-section sensitivity override."""
    node1 = ov.entity_ids.get("node1")
    node2 = ov.entity_ids.get("node2")

    if not node1 or not node2:
        logger.warning("nodeNode override missing 'node1' or 'node2'; skipping.")
        return

    conn_name = f"{node1}_{node2}"
    if not _entity_exists(existing_entities, "connection", (conn_name,)):
        logger.warning("Connection '%s' not found in DB; skipping nodeNode override.", conn_name)
        return

    param_lower = ov.param_name.lower()
    value = ov.value

    if "invested capacity" in param_lower or "cap.rightward" in param_lower or (
        "cap.leftward" in param_lower
    ):
        # One FT4 existing: the larger direction + invested capacity
        # (_ft2_capacity), each from the scenario's override, else the base.
        base = next((c for c in (data.connections if data else [])
                     if c.node1 == node1 and c.node2 == node2), None)
        values = {"cap.rightward": None if base is None else base.cap_rightward_mw,
                  "cap.leftward": None if base is None else base.cap_leftward_mw,
                  "invested capacity": None if base is None else base.invested_capacity_mw}
        last = None
        for other in overrides or [ov]:
            if other.section != "nodeNode" or other.entity_ids.get("node1") != node1 \
                    or other.entity_ids.get("node2") != node2:
                continue
            for key in values:
                if key in other.param_name.lower() and isinstance(other.value, (int, float)):
                    values[key] = float(other.value)
                    last = other
        if last is ov or last is None:
            directions = [v for v in (values["cap.rightward"], values["cap.leftward"])
                          if v is not None]
            _add_param(db, "connection", (conn_name,), "existing",
                       _ft2_capacity(max(directions) if directions else None,
                                     values["invested capacity"]),
                       alt_name, counters)
    elif "max invest" in param_lower:
        _add_param(db, "connection", (conn_name,), "invest_max_total", value, alt_name, counters)
        if isinstance(value, (int, float)) and float(value) > 0:
            _add_param(db, "connection", (conn_name,), "invest_method", "invest_total",
                       alt_name, counters)
    elif "loss" == param_lower:
        eff = 1.0 - float(value) if isinstance(value, (int, float)) else 1.0
        _add_param(db, "connection", (conn_name,), "efficiency", eff, alt_name, counters)
    elif "inv.cost/kw" in param_lower or "inv cost" in param_lower:
        _add_param(db, "connection", (conn_name,), "invest_cost", value, alt_name, counters)
    elif "lifetime" == param_lower:
        _add_param(db, "connection", (conn_name,), "lifetime", value, alt_name, counters)
    elif "interest" == param_lower:
        _add_param(db, "connection", (conn_name,), "discount_rate", value, alt_name, counters)
    else:
        _unknown_sensitivity(counters, alt_name, "nodeNode", ov.param_name,
                             conn_name)


def write_sensitivities_to_db(
    sensitivities: dict[str, list[SensitivityOverride]],
    data: OldFlexToolData,
    db_url: str,
    base_alternative: str = "base",
    *,
    strict: bool = False,
) -> _Counters:
    """Write sensitivity alternatives and scenarios on top of an already-imported DB.

    This does NOT purge the database. It layers sensitivity alternatives on top
    of the base import.  The database must still be at the import schema
    version (56): the overrides use v56 names and values, and only migration
    may carry them forward (:func:`import_old_flextool_xlsm` with ``master=``
    does both in order).

    Args:
        sensitivities: Dict mapping scenario_name -> list of SensitivityOverride.
        data: The base OldFlexToolData (needed for unit_type->unit mapping, etc.).
        db_url: Spine database URL.
        base_alternative: Name of the base alternative already in the DB.
        strict: Raise on the first parameter value the database refuses.

    Returns:
        The counters (written, failed writes, untranslated overrides).

    Raises:
        ValueError: the database is not at the import schema version.
    """
    counters = _Counters(strict=strict)
    _require_import_version(db_url)
    if not sensitivities:
        logger.info("No sensitivities to write.")
        return counters

    logger.info(
        "Writing %d sensitivity scenarios to: %s",
        len(sensitivities), db_url,
    )

    with open_database_mapping(db_url, create=False, upgrade=True) as db:
        entity_alts_added: set[tuple[str, tuple[str, ...], str]] = set()

        # Build entity existence lookup from DB
        existing_entities = _build_existing_entity_set(db)

        # Ensure base alternative exists
        _add_item(db, "alternative", counters, name=base_alternative)

        # Create a "base" scenario with just the base alternative
        _add_scenario(db, "base", [base_alternative], counters)

        for scenario_name, overrides in sensitivities.items():
            logger.info("Processing sensitivity scenario: '%s' (%d overrides)",
                        scenario_name, len(overrides))

            # 1. Create alternative for this scenario
            _add_item(db, "alternative", counters, name=scenario_name)

            # 2. Compute effective master params (base + all master overrides)
            effective_master = _get_effective_master_params(data, overrides)

            # 3. Check if mode overrides are present
            has_mode_override = any(
                ov.section == "master"
                and ("mode invest" in ov.param_name.lower().replace("_", " ")
                     or "mode dispatch" in ov.param_name.lower().replace("_", " "))
                for ov in overrides
            )

            # 4. Process each override
            for ov in overrides:
                if ov.section == "master":
                    _apply_master_override(
                        ov, data, effective_master, db, scenario_name,
                        counters, existing_entities,
                    )
                elif ov.section == "nodeGroup":
                    _apply_node_group_override(
                        ov, db, scenario_name, counters, existing_entities,
                    )
                elif ov.section == "gridNode":
                    _apply_grid_node_override(
                        ov, data, db, scenario_name, counters, existing_entities,
                    )
                elif ov.section == "unit_type":
                    _apply_unit_type_override(
                        ov, data, db, scenario_name, counters, existing_entities,
                    )
                elif ov.section == "fuel":
                    _apply_fuel_override(
                        ov, db, scenario_name, counters, existing_entities,
                    )
                elif ov.section == "unitGroup":
                    _apply_unit_group_override(
                        ov, data, db, scenario_name, counters, existing_entities, overrides,
                    )
                elif ov.section == "units":
                    _apply_units_override(
                        ov, data, db, scenario_name, counters, existing_entities,
                        entity_alts_added, overrides,
                    )
                elif ov.section == "nodeNode":
                    _apply_node_node_override(
                        ov, db, scenario_name, counters, existing_entities,
                        data, overrides,
                    )
                else:
                    _unknown_sensitivity(counters, scenario_name, ov.section,
                                         ov.param_name, None)

            # 4b. The online parameters, ramp limits and investment limits of the units the scenario changes
            _apply_online_overrides(overrides, data, effective_master, db, scenario_name,
                                    counters, existing_entities)
            _apply_ramp_overrides(overrides, data, effective_master, db, scenario_name,
                                  counters, existing_entities)
            _apply_invest_limit_overrides(overrides, data, db, scenario_name, counters, existing_entities)

            # 5. Apply mode overrides if present
            if has_mode_override:
                _apply_mode_overrides(
                    effective_master, db, scenario_name, counters, existing_entities,
                )

            # 6. Create scenario with base + sensitivity alternatives
            _add_scenario(db, scenario_name, [base_alternative, scenario_name], counters)

            logger.info("Created scenario '%s' with alternatives: [%s, %s]",
                        scenario_name, base_alternative, scenario_name)

        counters.unmapped.extend(
            _sensitivity_invested_capacity_items(sensitivities, data))
        unit_only = sorted({f"{ov.entity_ids.get('unittype')}_{ov.entity_ids.get('output node')} "
                            f"'{ov.param_name}' [{name}]"
                            for name, overrides in sensitivities.items() for ov in overrides
                            if ov.section == "units" and _norm_key(ov.param_name) in ("min load", "efficiency")})
        if unit_only:
            counters.assumptions.append(
                f"Sensitivities of 'min load' or 'efficiency' on the units sheet ({', '.join(unit_only)}): "
                "FlexTool 2 reads these only from unit_type, so it ignored them; FlexTool 4 applies them to the "
                "unit (a min load with its online variables and start-ups, as a unit_type min load).")
        if _get_master_param(data, "mode invest") != 1:
            invest_scenarios = [name for name, overrides in sensitivities.items()
                                if any(ov.section == "master" and _norm_key(ov.param_name) == "mode invest"
                                       and ov.value == 1 for ov in overrides)]
            if invest_scenarios:
                counters.assumptions.extend(_online_in_invest_note(data, invest_scenarios))

        # Commit everything
        try:
            db.commit_session("Import sensitivity overrides")
            logger.info(
                "Successfully committed sensitivity data. Summary: %s",
                counters.summary(),
            )
        except NothingToCommit:
            logger.info("No new sensitivity data to commit.")
        except SpineDBAPIError as exc:
            raise RuntimeError(
                f"Failed to commit sensitivity data: {exc}"
            ) from exc
    return counters
