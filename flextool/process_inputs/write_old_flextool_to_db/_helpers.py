"""Shared helpers: add entities, relationships and parameter values (counted), and look up unit types, master
parameters, time series and FT2 flags.

Part of :mod:`flextool.process_inputs.write_old_flextool_to_db` (see the package docstring)."""

from __future__ import annotations

import logging
from typing import Any
import spinedb_api as api
from spinedb_api import DatabaseMapping, Map, SpineDBAPIError

from flextool.process_inputs.read_old_flextool import (
    DemandTimeSeries,
    OldFlexToolData,
    TimeSeriesData,
    UnitInstance,
    UnitTimeSeries,
    UnitType,
)
from flextool.process_inputs.write_to_input_db import add_or_report
from flextool.process_inputs.write_old_flextool_to_db._report import (
    ImportStrictError,
    _Counters,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _refused(counters: _Counters, what: str, exc: SpineDBAPIError | None) -> None:
    """A write the database refused (*what*, with the reason *exc* unless it is in *what*): listed in the report
    (a ``strict`` import stops at the first)."""
    message = what if exc is None else f"{what}: {exc}"
    if counters.strict:
        raise ImportStrictError(f"Could not add {message}") from exc
    logger.warning("Could not add %s", message)
    counters.failed.append(message)


def _add_item(
    db: DatabaseMapping,
    item_type: str,
    counters: _Counters,
    lookup: dict[str, Any] | None = None,
    **fields: Any,
) -> None:
    """Add an ``alternative``, ``scenario`` or ``scenario_alternative`` item with *fields*.  One the database has
    already (found by *lookup*, else by *fields*) is used; any other refusal is listed (:func:`_refused`)."""
    problems: list[str] = []
    add_or_report(problems, lambda: getattr(db, f"add_{item_type}")(**fields),
                  lambda: bool(db.get_item(item_type, **(lookup if lookup is not None else fields))),
                  f"{item_type} {', '.join(str(v) for v in fields.values())}")
    for problem in problems:
        _refused(counters, problem, None)


def _add_scenario(db: DatabaseMapping, name: str, alternatives: list[str], counters: _Counters) -> None:
    """Add the scenario *name* with *alternatives* in rank order 1, 2, ... (:func:`_add_item`)."""
    _add_item(db, "scenario", counters, name=name)
    for rank, alternative in enumerate(alternatives, start=1):
        _add_item(db, "scenario_alternative", counters,
                  lookup={"scenario_name": name, "alternative_name": alternative},
                  scenario_name=name, alternative_name=alternative, rank=rank)


def _add_entity_and_activity(
    db: DatabaseMapping,
    class_name: str,
    byname: tuple[str, ...],
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
    active: bool = True,
) -> bool:
    """Add the entity *byname* of *class_name* (unless this import or the database has it) and its activity
    *active* in *alt_name*; a refused write is listed (:func:`_refused`).  Whether the entity was added now."""
    added = False
    named = f"{class_name} {'/'.join(byname)}"
    key = (class_name, byname)
    if key not in entities_added:
        entities_added.add(key)
        try:
            db.add_entity(entity_class_name=class_name, entity_byname=byname)
            added = True
        except SpineDBAPIError as exc:
            if not db.get_item("entity", entity_class_name=class_name, entity_byname=byname):
                _refused(counters, named, exc)

    ea_key = (class_name, byname, alt_name)
    if ea_key not in entity_alts_added:
        entity_alts_added.add(ea_key)
        try:
            db.add_entity_alternative(
                entity_class_name=class_name,
                entity_byname=byname,
                alternative_name=alt_name,
                active=active,
            )
            counters.entity_alternatives += 1
        except SpineDBAPIError as exc:
            if not db.get_item("entity_alternative", entity_class_name=class_name, entity_byname=byname,
                               alternative_name=alt_name):
                _refused(counters, f"activity of {named} [{alt_name}]", exc)
    return added


def _add_entity(
    db: DatabaseMapping,
    class_name: str,
    name: str,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Add a 0-dimensional entity and its entity_alternative."""
    if _add_entity_and_activity(db, class_name, (name,), alt_name, counters, entities_added, entity_alts_added):
        counters.entities += 1


def _add_relationship(
    db: DatabaseMapping,
    class_name: str,
    elements: tuple[str, ...],
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Add a multi-dimensional entity (relationship) and its entity_alternative."""
    if _add_entity_and_activity(db, class_name, elements, alt_name, counters, entities_added, entity_alts_added):
        counters.relationships += 1


def _add_param(
    db: DatabaseMapping,
    class_name: str,
    entity_byname: tuple[str, ...],
    param_name: str,
    value: Any,
    alt_name: str,
    counters: _Counters,
) -> None:
    """Add a parameter value, converting via api.to_database()."""
    if value is None:
        return
    db_value, db_type = api.to_database(value)
    try:
        db.add_parameter_value(
            entity_class_name=class_name,
            entity_byname=entity_byname,
            parameter_definition_name=param_name,
            alternative_name=alt_name,
            value=db_value,
            type=db_type,
        )
        counters.parameters += 1
    except SpineDBAPIError as exc:
        what = f"{class_name}.{param_name} {'/'.join(entity_byname)} [{alt_name}]"
        if db.get_item("parameter_value", entity_class_name=class_name, entity_byname=entity_byname,
                       parameter_definition_name=param_name, alternative_name=alt_name):
            # An import with --no-purge into a database that has the value: kept.
            logger.warning("The database already has %s: kept, the workbook's value is not imported.", what)
        else:
            _refused(counters, what, exc)


def _add_param_if_set(
    db: DatabaseMapping,
    class_name: str,
    entity_byname: tuple[str, ...],
    param_name: str,
    value: Any,
    alt_name: str,
    counters: _Counters,
    skip_zero: bool = True,
) -> None:
    """Add a parameter value only if it is not None and (optionally) not zero."""
    if value is None:
        return
    if skip_zero and isinstance(value, (int, float)) and value == 0:
        return
    _add_param(db, class_name, entity_byname, param_name, value, alt_name, counters)


def _make_time_map(
    ts_data: dict[str, float],
    index_name: str = "time",
) -> Map:
    """Convert a {time_id: value} dict to a spinedb_api.Map."""
    indexes = list(ts_data.keys())
    values = list(ts_data.values())
    return Map(indexes, values, index_name=index_name)


def _get_unit_type(data: OldFlexToolData, unit: UnitInstance) -> UnitType | None:
    """Look up the UnitType matching a unit's unit_type field."""
    for ut in data.unit_types:
        if ut.name == unit.unit_type:
            return ut
    return None


def _get_unit_type_param(
    data: OldFlexToolData,
    unit: UnitInstance,
    param_key: str,
) -> float | None:
    """Look up a parameter value from the unit's unit_type template."""
    ut = _get_unit_type(data, unit)
    if ut is None:
        return None
    return ut.params.get(param_key)


def _get_unit_name(unit: UnitInstance) -> str:
    """Generate a unique unit name: {unit_type}_{output_node}."""
    return f"{unit.unit_type}_{unit.output_node}"


def _ft2_has_storage(storage: float | None, invested: float | None, max_mw: float | None,
                     max_mwh: float | None, ratio: float | None) -> bool:
    """FT2 ``unit_storage`` (``flexModel.mod`` 190-195): a storage, invested storage or ``max invest (MWh)``, or a
    ``max invest (MW)`` with a ``fixed kW/kWh ratio``.  A unitGroup MWh limit does not make one."""
    return (bool(storage) or _positive(invested) or _positive(max_mwh)
            or (_positive(max_mw) and _positive(ratio)))


def _unit_has_storage(unit: UnitInstance, data: OldFlexToolData) -> bool:
    """Whether *unit* has a storage in FlexTool 2 (:func:`_ft2_has_storage`)."""
    return _ft2_has_storage(unit.storage_mwh, unit.invested_storage_mwh, unit.max_invest_mw, unit.max_invest_mwh,
                            _get_unit_type_param(data, unit, "fixed kw/kwh ratio"))


def _ft2_capacity(capacity: float | None, invested: float | None) -> float | None:
    """FT4 ``existing`` of an FT2 capacity: ``capacity`` + ``invested capacity``.

    FT2 ``invested capacity (MW)`` / ``invested storage (MWh)`` is a parameter
    (``flexModel.mod``: C = capacity + invested capacity + v_invest), capacity
    already built, not a decision: it is in every capacity limit in every mode,
    and outside ``v_invest`` (the kW/kWh ratio and the unitGroup invest limits
    count v_invest only).  So it is FT4 existing capacity, not a forced
    investment (which a dispatch-only solve, or an entity without an
    investment cost, would never make).  ``None`` when both are empty.
    """
    if capacity is None and invested is None:
        return None
    return (capacity or 0.0) + (invested or 0.0)


def _ft2_max_invest(
    max_mw: float | None, max_mwh: float | None, ratio: float | None, *,
    group_max_mw: float | None = None, group_max_mwh: float | None = None,
) -> tuple[float, float]:
    """(MW, MWh) investment limits of an FT2 unit, ``inf`` for no limit and 0 for no investment.

    ``flexModel.mod`` ``p_unit_max_invest_MW`` / ``p_unit_max_invest_MWh`` (247-266): each is the unit's own
    ``max invest`` when given, else the other one through the ``fixed kW/kWh ratio`` (MW = ratio x MWh), else no
    limit (``10e100``) when the unit's unitGroup has a maximum of that kind (``maximum_MW_unitGroup`` /
    ``maximum_MWh_unitGroup`` then bound the members together), else 0.  The MWh limit is for a unit with a storage
    (:func:`_ft2_has_storage`) only; the caller decides that.
    """
    mw = max_mw if _positive(max_mw) else 0.0
    mwh = max_mwh if _positive(max_mwh) else 0.0
    has_ratio = _positive(ratio)
    out_mw = (mw if mw > 0 else mwh * ratio if has_ratio and mwh > 0
              else float("inf") if _positive(group_max_mw) else 0.0)
    out_mwh = (mwh if mwh > 0 else mw / ratio if has_ratio and mw > 0
               else float("inf") if _positive(group_max_mwh) else 0.0)
    return out_mw, out_mwh


def _unit_group_max(data: OldFlexToolData, unit: UnitInstance) -> tuple[float | None, float | None]:
    """(max invest MW, max invest MWh) of *unit*'s unitGroup, (None, None) without one."""
    group = next((ug for ug in data.unit_groups if unit.unit_group and ug.name == unit.unit_group), None)
    return (None, None) if group is None else (group.max_invest_mw, group.max_invest_mwh)


def _unit_max_invest(data: OldFlexToolData, unit: UnitInstance) -> tuple[float, float]:
    """The workbook's (MW, MWh) investment limits of *unit* (:func:`_ft2_max_invest`); MWh 0 without a storage."""
    group_mw, group_mwh = _unit_group_max(data, unit)
    mw, mwh = _ft2_max_invest(unit.max_invest_mw, unit.max_invest_mwh,
                              _get_unit_type_param(data, unit, "fixed kw/kwh ratio"),
                              group_max_mw=group_mw, group_max_mwh=group_mwh)
    return mw, mwh if _unit_has_storage(unit, data) else 0.0


def _get_unit_node_name(unit: UnitInstance, data: OldFlexToolData) -> str:
    """Generate the input node name for a non-charger/discharger unit.

    Uses '_storage' if the unit has a storage (:func:`_unit_has_storage`),
    '_node' otherwise (pure inflow / run-of-river).
    """
    suffix = "_storage" if _unit_has_storage(unit, data) else "_node"
    return f"{_get_unit_name(unit)}{suffix}"


def _inflow_storage_node(data: OldFlexToolData, unit: UnitInstance) -> str | None:
    """The storage node of an inflow unit (a reservoir: an inflow, a storage, no ``eff charge``), the node
    ``_write_inflow_units`` writes for it; None for any other unit."""
    if not (unit.inflow_profile and unit.output_node) or _has_eff_charge(unit, data):
        return None
    inflow = _find_inflow_profile(data, unit.inflow_profile)
    if inflow is None or not inflow.data or not _unit_has_storage(unit, data):
        return None
    return _get_unit_node_name(unit, data)


def _get_master_param(data: OldFlexToolData, key: str, default: float = 0.0) -> float:
    """Get a master parameter with a default fallback.

    Tries the key as-is first, then with underscores replaced by spaces
    and vice versa, to handle naming variations between files.
    """
    if key in data.master.params:
        return data.master.params[key]
    alt_key = key.replace(" ", "_")
    if alt_key in data.master.params:
        return data.master.params[alt_key]
    alt_key = key.replace("_", " ")
    if alt_key in data.master.params:
        return data.master.params[alt_key]
    return default


def _find_demand_ts(
    data: OldFlexToolData, grid: str, node: str,
) -> DemandTimeSeries | None:
    """Find the demand time series for a given grid/node pair."""
    for dts in data.demand_ts:
        if dts.grid == grid and dts.node == node:
            return dts
    return None


def _find_inflow_profile(
    data: OldFlexToolData, profile_name: str,
) -> TimeSeriesData | None:
    """Find an inflow profile by name."""
    for ip in data.inflow_profiles:
        if ip.name == profile_name:
            return ip
    return None


def _find_cf_profile(
    data: OldFlexToolData, profile_name: str,
) -> TimeSeriesData | None:
    """Find a capacity factor profile by name."""
    for cp in data.cf_profiles:
        if cp.name == profile_name:
            return cp
    return None


def _find_unit_ts(
    data: OldFlexToolData,
    unit: UnitInstance,
    param_name: str,
) -> UnitTimeSeries | None:
    """Find a unit time series by grid/node/unit/param match."""
    for uts in data.unit_ts:
        if (
            uts.grid == unit.output_grid
            and uts.node == unit.output_node
            and uts.unit == unit.unit_type
            and uts.param_name == param_name
        ):
            return uts
    return None


def _fuel_market_name(fuel_name: str) -> str:
    """Return the market node name for a fuel."""
    return f"{fuel_name}_market"


def _unit_flag(unit: UnitInstance, column: str) -> float | None:
    """Value of a ``units`` column kept in ``extra_params`` (header case-insensitive)."""
    for header, value in unit.extra_params.items():
        if _norm_key(header) == column:
            return value
    return None


def _norm_key(key: str) -> str:
    """FT2 header normalisation: lower case, underscores as spaces."""
    return " ".join(str(key).strip().lower().replace("_", " ").split())


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and value > 0


def _has_eff_charge(unit: UnitInstance, data: OldFlexToolData) -> bool:
    """Return True if the unit's unit_type has an eff_charge parameter."""
    ut = _get_unit_type(data, unit)
    if ut is None:
        return False
    ec = ut.params.get("eff charge")
    return ec is not None and ec > 0


def _needs_charger_discharger(unit: UnitInstance, data: OldFlexToolData) -> bool:
    """Return True if the unit should be split into charger + discharger.

    Based on the existence of ``eff_charge`` in the unit_type, which indicates
    the unit has a charging/storage dimension (battery, pumped hydro, etc.).
    """
    return _has_eff_charge(unit, data)


def _get_reserve_method(
    use_ts_reserve: float | None,
    use_dynamic_reserve: float | None,
) -> str | None:
    """Map old boolean flags to the new reserve_method string.

    Returns None for "no_reserve" (both flags off) to signal the caller
    should skip creating this reserve.
    """
    ts = use_ts_reserve is not None and use_ts_reserve == 1
    dyn = use_dynamic_reserve is not None and use_dynamic_reserve == 1
    if ts and dyn:
        return "timeseries_and_dynamic"
    if ts:
        return "timeseries_only"
    if dyn:
        return "dynamic_only"
    return None  # no_reserve — skip
