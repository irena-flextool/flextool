"""Section writers for units: generation limits, online parameters, storage units (charger / discharger pairs),
units, cf profiles and inflow units.

Part of :mod:`flextool.process_inputs.write_old_flextool_to_db` (see the package docstring)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from spinedb_api import DatabaseMapping, Map

from flextool.process_inputs.read_old_flextool import (
    OldFlexToolData,
    UnitInstance,
)
from flextool.process_inputs.write_old_flextool_to_db._report import (
    UnmappedItem,
    _Counters,
)
from flextool.process_inputs.write_old_flextool_to_db._helpers import (
    _add_entity_and_activity,
    _add_entity,
    _add_param,
    _add_param_if_set,
    _add_relationship,
    _find_inflow_profile,
    _find_unit_ts,
    _ft2_capacity,
    _fuel_market_name,
    _get_master_param,
    _get_reserve_method,
    _get_unit_name,
    _get_unit_node_name,
    _get_unit_type,
    _get_unit_type_param,
    _has_eff_charge,
    _make_time_map,
    _needs_charger_discharger,
    _positive,
    _inflow_storage_node,
    _unit_flag,
    _unit_max_invest,
    logger,
)


#: FT2 ``units`` flag column → (``ts_unit`` parameter, FT4 ``profile_method``).
#: FT2 ``flexModel.mod`` (``fix_unit_generation``, ``min_generation_ts``,
#: ``upwardLimitNotOnline``) bounds the generation by the ts value times the
#: unit's capacity (existing + invested), and the IRENA FlexTool methodology
#: guide says so too: "fix_generation, min generation, max_generation (these
#: fix or limit the generation. Use values from 0-1 as a share of max
#: generation)".  An FT4 profile on ``unit__node__profile`` is the same bound:
#: profile × capacity on the flow to the node.
_GENERATION_LIMITS: tuple[tuple[str, str, str], ...] = (
    ("fix unit generation", "fix_generation", "fixed"),
    ("use min generation", "min_generation", "lower_limit"),
    ("use max generation", "max_generation", "upper_limit"),
)


def _write_generation_limits(
    data: OldFlexToolData,
    db: DatabaseMapping,
    unit: UnitInstance,
    process: str,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """FT2 fix / min / max generation → a profile on the primary output.

    A flag of 1 in ``units`` uses the ``ts_unit`` series of the same
    grid/node/unit; the profile ``<process>_<param>`` gets that series and
    ``unit__node__profile(process, output node, profile)`` gets the method
    (see :data:`_GENERATION_LIMITS`).  Only the primary output: an output2
    follows through the CHP eq / gt / lt constraints.  A flag of 0 ignores
    the series, as FT2 does; a flag of 1 without a series is reported.
    """
    output_node = unit.output_node
    for column, ts_param, method in _GENERATION_LIMITS:
        if not _unit_flag(unit, column):
            continue
        if unit.input_grid and unit.input_node:
            # FT2 bounds v_convert, the INPUT flow of a conversion unit, and
            # its capacity is on the input side; fix_unit_generation is not
            # defined for conversion units at all.
            counters.unmapped.append(UnmappedItem(
                "units", column, [process], _CONVERSION_UNIT_LIMIT[column],
            ))
            continue
        if method == "upper_limit" and unit.cf_profile:
            counters.unmapped.append(UnmappedItem(
                "units", column, [process],
                "FlexTool 2 ignores the maximum generation of a unit with a "
                "capacity factor profile (the profile is its upper limit), so "
                "the import ignores it too. Nothing to do.",
            ))
            continue
        uts = _find_unit_ts(data, unit, ts_param)
        if uts is None or not uts.data:
            counters.unmapped.append(UnmappedItem(
                "units", column, [process],
                f"the column is 1, but sheet ts_unit has no '{ts_param}' "
                f"series for {unit.output_grid}/{output_node}/"
                f"{unit.unit_type}, so the unit got no limit. Add the series "
                "to the workbook and import again, or give the FlexTool 4 "
                "unit a profile by hand.",
            ))
            continue
        profile = f"{process}_{ts_param}"
        _add_entity(db, "profile", profile, alt_name, counters,
                    entities_added, entity_alts_added)
        _add_param(db, "profile", (profile,), "profile",
                   _make_time_map(uts.data), alt_name, counters)
        link = (process, output_node, profile)
        _add_relationship(db, "unit__node__profile", link, alt_name, counters,
                          entities_added, entity_alts_added)
        _add_param(db, "unit__node__profile", link, "profile_method", method,
                   alt_name, counters)
        if method == "upper_limit" and _unit_has_online(data, unit):
            counters.assumptions.append(
                f"{process}: FlexTool 2 also limits the online capacity by "
                "'max_generation'; FlexTool 4 limits only the generation. The "
                "minimum load, start-ups and reserves of the unit can differ "
                "a little where the series is below 1."
            )


def _unit_has_online(data: OldFlexToolData, unit: UnitInstance) -> bool:
    """FT2 ``unit_online`` (``flexModel.mod`` 189): master ``use_online`` and a min load, min up / down time or
    ``use min online`` on the unit.  FT2 also leaves them out of its investment run (``not mode_invest``); the
    import keeps them in the investment solve too (FlexTool 4 invests more accurately with them), and the report
    says so (:func:`_online_in_invest_note`)."""
    if _get_master_param(data, "use online") != 1:
        return False
    return any(
        (_get_unit_type_param(data, unit, key) or 0) > 0
        for key in ("min load", "min uptime (h)", "min downtime (h)")
    ) or bool(_unit_flag(unit, "use min online"))


def _online_in_invest_note(data: OldFlexToolData, scenarios: list[str] | None) -> list[str]:
    """FT2 leaves online variables, min load, start-ups (``flexModel.mod`` 187-189) and reserves (131-132, 233) out
    of its investment run; the import keeps them in the investment solve (owner decision).  One note naming the
    units and reserve groups this concerns, none when there are none; ``scenarios`` are the sensitivities that
    turn the investment on (None: the base does)."""
    use_online = _get_master_param(data, "use online") == 1
    units = sorted({_get_unit_name(u) for u in data.units if u.output_node and use_online and (
        _unit_has_online(data, u) or (_get_unit_type_param(data, u, "startup cost") or 0) > 0)})
    reserves = sorted({g.name for g in data.node_groups
                       if _get_reserve_method(g.use_ts_reserve, g.use_dynamic_reserve) is not None}
                      | {g.node for g in data.grid_nodes
                         if _get_reserve_method(g.use_ts_reserve, g.use_dynamic_reserve) is not None})
    if not units and not reserves:
        return []
    where = "" if scenarios is None else f" (scenarios {', '.join(scenarios)})"
    what = "; ".join(part for part in (
        f"online variables, minimum load or start-ups of {', '.join(units)}" if units else "",
        f"reserves of {', '.join(reserves)}" if reserves else "") if part)
    return [f"The investment solve{where} keeps the {what}. FlexTool 2 leaves them out of its investment run; "
            "FlexTool 4 keeps them, so the investments take them into account and can differ from FlexTool 2."]


#: unit_type columns that decide a unit's online parameters (``flexModel.mod`` 103, 187-189).
_ONLINE_COLUMNS = frozenset({"min load", "eff at min load", "efficiency", "startup cost", "min uptime (h)",
                             "min downtime (h)"})


def _write_online_params(db: DatabaseMapping, name: str, alt_name: str, counters: _Counters,
                         param: Callable[[str], Any], *, use_online: bool, has_cf: bool,
                         base: Callable[[str], Any] | None = None) -> None:
    """A unit's FT2 online variables (``flexModel.mod`` 187-189: ``use_online`` and a min load, start-up cost or
    min up / down time) as FT4 parameters of unit ``name``; ``param(column)`` gives the unit_type value.

    Online: ``startup_method linear``, its ``startup_cost``, ``min_load`` (whatever ``eff at min load`` is) and
    ``minimum_time_method``; ``conversion_method min_load_efficiency`` with ``efficiency_at_min_load`` only for an
    ``eff at min load`` other than ``efficiency`` (103: FT2's fuel use then has a section), else
    ``constant_efficiency`` (``none`` stays the caller's for a cf unit).  Without ``use_online`` FT2 has none of
    these and ignores ``eff at min load`` (103), so neither does the unit; its min up / down times get an explicit
    ``minimum_time_method none`` (no W-0231 at every run).  ``base`` (a sensitivity's base values) makes every
    choice explicit, so the alternative overrides what the base wrote: ``no_startup``, ``min_load`` /
    ``startup_cost`` 0 and ``minimum_time_method none`` where the base has them."""
    def positive(column: str) -> bool:
        value = param(column)
        return isinstance(value, (int, float)) and value > 0

    up, down = positive("min uptime (h)"), positive("min downtime (h)")
    times = "both" if up and down else "min_uptime" if up else "min_downtime" if down else None
    online = use_online and (positive("min load") or positive("startup cost") or times is not None)
    eff, eff_at_min = param("efficiency"), param("eff at min load")
    curve = (online and positive("min load") and isinstance(eff, (int, float)) and isinstance(eff_at_min, (int, float))
             and eff_at_min > 0 and eff_at_min != eff)
    write = lambda key, value: _add_param(db, "unit", (name,), key, value, alt_name, counters)  # noqa: E731
    if not has_cf:
        write("conversion_method", "min_load_efficiency" if curve else "constant_efficiency")
    if online:
        write("startup_method", "linear")
    elif base is not None:
        write("startup_method", "no_startup")
    for column, key in (("min load", "min_load"), ("startup cost", "startup_cost")):
        if online and positive(column):
            write(key, param(column))
        elif base is not None and (base(column) or 0) > 0:
            write(key, 0.0)
    if curve:
        write("efficiency_at_min_load", eff_at_min)
    for column, key in (("min uptime (h)", "min_uptime"), ("min downtime (h)", "min_downtime")):
        if positive(column):
            write(key, param(column))
    if times is not None:
        write("minimum_time_method", times if online else "none")
    elif base is not None and any((base(column) or 0) > 0 for column in ("min uptime (h)", "min downtime (h)")):
        write("minimum_time_method", "none")


#: The generation-limit columns on a conversion unit (input from a node):
#: FT2 bounds v_convert, the INPUT flow, there, and its capacity is on the
#: input side; ``fix_unit_generation`` is not defined for conversion units.
_CONVERSION_UNIT_LIMIT: dict[str, str] = {
    "fix unit generation": (
        "FlexTool 2 has no fixed generation for a unit that takes its input "
        "from a node (a conversion unit such as a heat pump), so the column "
        "had no effect there and the import ignores it. Nothing to do."
    ),
    "use min generation": (
        "on a unit that takes its input from a node, FlexTool 2 sets the "
        "minimum on the input flow, not on the output. Not carried over: to "
        "keep it, give the FlexTool 4 unit a lower_limit profile on its input "
        "node by hand."
    ),
    "use max generation": (
        "on a unit that takes its input from a node, FlexTool 2 sets the "
        "maximum on the input flow, not on the output. Not carried over: to "
        "keep it, give the FlexTool 4 unit an upper_limit profile on its "
        "input node by hand."
    ),
}


def _write_storage_start_end(
    db: DatabaseMapping,
    node: str,
    unit: UnitInstance,
    alt_name: str,
    counters: _Counters,
) -> None:
    """Storage start / finish of an FT2 unit → the FT4 storage node's methods.

    FlexTool 2 (``flexModel.mod``: ``stateStart``, ``stateEnd``,
    ``storageBalance``): a non-zero ``storage start`` / ``storage finish``
    fixes the state at the first / last step to that share of the storage
    capacity; 0 or empty fixes nothing.  The storage balance wraps from the
    last step to the first, except when both are set.  So:

    * both set → ``fix_start_end``, no wrap (``bind_forward_only``);
    * one set → ``fix_start`` / ``fix_end``, wrap (``bind_within_solve``);
    * none → ``fix_nothing``, wrap (``bind_within_solve``).

    The method is always written: the v56 default (``fix_start``) became
    ``fix_nothing`` at v77, so leaving it to the default would change what
    the FT2 input means after migration.
    """
    start = unit.storage_start if unit.storage_start else None
    finish = unit.storage_finish if unit.storage_finish else None
    if start is not None and finish is not None:
        method, binding = "fix_start_end", "bind_forward_only"
    elif start is not None:
        method, binding = "fix_start", "bind_within_solve"
    elif finish is not None:
        method, binding = "fix_end", "bind_within_solve"
    else:
        method, binding = "fix_nothing", "bind_within_solve"
    _add_param(db, "node", (node,), "storage_binding_method", binding,
               alt_name, counters)
    _add_param(db, "node", (node,), "storage_start_end_method", method,
               alt_name, counters)
    _add_param(db, "node", (node,), "storage_state_start", start,
               alt_name, counters)
    _add_param(db, "node", (node,), "storage_state_end", finish,
               alt_name, counters)


#: FT2 ``unit_type`` ramp columns, (up, down).
RAMP_COLUMNS = ("ramp up (p.u. per min)", "ramp down (p.u. per min)")

#: A ramp speed that never binds (1 p.u. per minute over a step of a minute or longer): FT2's "no limit" in one
#: direction of a ramp-limited arc (``flexModel.mod`` 109-110, 240-241: a speed of 0, or one of 1 / step or more).
_NO_RAMP_LIMIT = 1.0


def _write_ramps(db: DatabaseMapping, arc: tuple[str, str], speeds: tuple[Any, Any], alt_name: str,
                 counters: _Counters, *, base: tuple[Any, Any] | None = None) -> None:
    """FT2 ramp limits (up, down) *speeds* on the ``unit__outputNode`` *arc*: ``ramp_method ramp_limit`` when either
    is above 0 (FT2 ``unit_rampUp`` / ``unit_rampDown`` are separate sets, ``flexModel.mod`` 240-241), and each
    speed above 0.  *base* (a sensitivity: the speeds the base alternative wrote, None where it wrote none) makes
    the scenario's choice explicit over the base: an arc without a limit gets ``ramp_method none``, and a direction
    the base limits and the scenario does not a speed that never binds."""
    limited = [_positive(speed) for speed in speeds]
    written = [_positive(speed) for speed in (base or (None, None))]
    if not any(limited):
        if base is not None:
            _add_param(db, "unit__outputNode", arc, "ramp_method", "none", alt_name, counters)
        return
    _add_param(db, "unit__outputNode", arc, "ramp_method", "ramp_limit", alt_name, counters)
    for key, speed, on, was in zip(("ramp_speed_up", "ramp_speed_down"), speeds, limited, written):
        if on:
            _add_param(db, "unit__outputNode", arc, key, speed, alt_name, counters)
        elif was:
            _add_param(db, "unit__outputNode", arc, key, _NO_RAMP_LIMIT, alt_name, counters)


def _write_charge_limit(db: DatabaseMapping, charger: str, storage_node: str, eff_charge: Any, alt_name: str,
                        counters: _Counters, *, sensitivity: bool = False) -> None:
    """FT2 limits the grid-side charge to the unit capacity (``flexModel.mod`` 639-645, ``v_charge <= capacity``); a
    FlexTool unit's capacity is on its output (storage) side, so the charger's output gets ``capacity_max_coeff`` =
    ``eff charge`` (below or above 1): storage-side flow <= eff charge x capacity, grid-side <= capacity.  Its ramp
    limit is then on the grid side too, as FT2's (680-698).  An ``eff charge`` of 1 needs none, but a
    ``sensitivity`` writes it over the base's coefficient."""
    if not isinstance(eff_charge, (int, float)) or eff_charge <= 0:
        return
    if eff_charge != 1 or sensitivity:
        _add_param(db, "unit__outputNode", (charger, storage_node), "capacity_max_coeff", float(eff_charge),
                   alt_name, counters)


def _write_storage_units(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Write storage nodes with charger/discharger units (Section 3).

    For pure storage units (no fuel, no cf_profile, no inflow), creates:
    - A storage node with node_type='storage'
    - A charger unit: output_node → storage_node
    - A discharger unit: storage_node → output_node
    - Investment constraint linking charger and discharger capacities
    - Optional kW/kWh constraint linking discharger and storage node capacities
    """
    use_online = _get_master_param(data, "use online") == 1
    use_ramps = _get_master_param(data, "use ramps") == 1
    lolp = _get_master_param(data, "loss of load penalty")
    count = 0

    for unit in data.units:
        if not _needs_charger_discharger(unit, data):
            continue

        unit_name = _get_unit_name(unit)
        _get_unit_type(data, unit)
        ramps = tuple(_get_unit_type_param(data, unit, column) for column in RAMP_COLUMNS)
        storage_node = f"{unit_name}_storage"
        charger_name = f"{unit_name}_charger"
        discharger_name = f"{unit_name}_discharger"
        output_node = unit.output_node

        if output_node is None:
            logger.warning("Unit '%s' has no output node; skipping storage.", unit_name)
            continue

        capacity = _ft2_capacity(unit.capacity_mw, unit.invested_capacity_mw) or 0.0

        # ── Storage node ──────────────────────────────────────────
        _add_entity(db, "node", storage_node, alt_name, counters,
                     entities_added, entity_alts_added)
        _add_param(db, "node", (storage_node,), "node_type", "storage",
                   alt_name, counters)
        _add_param_if_set(db, "node", (storage_node,), "existing",
                          _ft2_capacity(unit.storage_mwh, unit.invested_storage_mwh),
                          alt_name, counters, skip_zero=False)
        _write_storage_start_end(db, storage_node, unit, alt_name, counters)

        # FT2 spills only from a storage with an inflow (flexModel.mod 212
        # gnu_spill): penalty_down 0 there (below), else the penalty of the
        # balance nodes.
        inflow_ts = _find_inflow_profile(data, unit.inflow_profile) if unit.inflow_profile else None
        has_inflow = inflow_ts is not None and bool(inflow_ts.data)
        if lolp > 0:
            _add_param(db, "node", (storage_node,), "penalty_up", lolp,
                       alt_name, counters)
        if has_inflow or lolp > 0:
            _add_param(db, "node", (storage_node,), "penalty_down",
                       0.0 if has_inflow else lolp, alt_name, counters)

        self_discharge = _get_unit_type_param(data, unit, "self discharge loss")
        _add_param_if_set(db, "node", (storage_node,), "self_discharge_loss",
                          self_discharge, alt_name, counters)

        # Storage node investment (inv.cost/kWh)
        inv_cost_kwh = _get_unit_type_param(data, unit, "inv.cost/kwh")
        _add_param_if_set(db, "node", (storage_node,), "invest_cost",
                          inv_cost_kwh, alt_name, counters)
        # invest_method / invest_max_total of the storage node are written
        # below with the unit's investment ('invested storage (MWh)' is in
        # existing, see _ft2_capacity).

        # Inflow on storage node (pumped hydro pattern)
        if has_inflow:
            ts_data = inflow_ts.data
            if unit.inflow_multiplier is not None and unit.inflow_multiplier != 0:
                ts_data = {k: v * unit.inflow_multiplier for k, v in ts_data.items()}
            inflow_map = _make_time_map(ts_data)
            _add_param(db, "node", (storage_node,), "inflow",
                       inflow_map, alt_name, counters)
            _add_param(db, "node", (storage_node,), "inflow_method",
                       "use_original", alt_name, counters)

        # ── Charger unit ──────────────────────────────────────────
        _add_entity(db, "unit", charger_name, alt_name, counters,
                     entities_added, entity_alts_added)
        _add_param(db, "unit", (charger_name,), "conversion_method",
                   "constant_efficiency", alt_name, counters)
        _add_param(db, "unit", (charger_name,), "existing", capacity,
                   alt_name, counters)

        eff_charge = _get_unit_type_param(data, unit, "eff charge")
        _add_param(db, "unit", (charger_name,), "efficiency",
                   eff_charge if eff_charge is not None else 1.0, alt_name, counters)

        # FT2 'availability' enters only the capacity margin; it is reported,
        # not written as FT4 unit.availability (which derates every flow).

        # Charger relationships
        _add_relationship(db, "unit__inputNode", (charger_name, output_node),
                          alt_name, counters, entities_added, entity_alts_added)
        _add_relationship(db, "unit__outputNode", (charger_name, storage_node),
                          alt_name, counters, entities_added, entity_alts_added)
        _write_charge_limit(db, charger_name, storage_node, eff_charge, alt_name, counters)

        # Charger ramps
        if use_ramps:
            _write_ramps(db, (charger_name, storage_node), ramps, alt_name, counters)

        # Charger inertia on inputNode (the grid side); an input always counts as demand in the non-synchronous
        # limit, so only the discharger gets is_non_synchronous.
        non_sync = _get_unit_type_param(data, unit, "non synchronous")
        inertia_const = _get_unit_type_param(data, unit, "inertia constant (mws/mw)")
        _add_param_if_set(db, "unit__inputNode",
                          (charger_name, output_node),
                          "inertia_constant", inertia_const, alt_name, counters)

        # ── Discharger unit ───────────────────────────────────────
        _add_entity(db, "unit", discharger_name, alt_name, counters,
                     entities_added, entity_alts_added)
        _add_param(db, "unit", (discharger_name,), "existing", capacity,
                   alt_name, counters)

        eff_val = _get_unit_type_param(data, unit, "efficiency")
        _add_param(db, "unit", (discharger_name,), "efficiency",
                   eff_val if eff_val is not None else 1.0, alt_name, counters)
        # Online variables, min load and start-ups only on the discharger.
        _write_online_params(db, discharger_name, alt_name, counters,
                             lambda column, unit=unit: _get_unit_type_param(data, unit, column),
                             use_online=use_online, has_cf=False)

        # Discharger relationships
        _add_relationship(db, "unit__inputNode", (discharger_name, storage_node),
                          alt_name, counters, entities_added, entity_alts_added)
        _add_relationship(db, "unit__outputNode", (discharger_name, output_node),
                          alt_name, counters, entities_added, entity_alts_added)
        _write_generation_limits(data, db, unit, discharger_name, alt_name,
                                 counters, entities_added, entity_alts_added)

        # Discharger O&M cost (only on discharger output)
        om_cost = _get_unit_type_param(data, unit, "o&m cost/mwh")
        _add_param_if_set(db, "unit__outputNode",
                          (discharger_name, output_node),
                          "other_operational_cost", om_cost, alt_name, counters)

        # Discharger non-synchronous / inertia on outputNode (the grid side)
        if non_sync is not None and non_sync == 1:
            _add_param(db, "unit__outputNode",
                       (discharger_name, output_node),
                       "is_non_synchronous", "yes", alt_name, counters)
        _add_param_if_set(db, "unit__outputNode",
                          (discharger_name, output_node),
                          "inertia_constant", inertia_const, alt_name, counters)

        # Discharger ramps
        if use_ramps:
            _write_ramps(db, (discharger_name, output_node), ramps, alt_name, counters)

        # ── Investment params ──────────────────────────────────────
        inv_cost_kw = _get_unit_type_param(data, unit, "inv.cost/kw")
        lifetime = _get_unit_type_param(data, unit, "lifetime")
        interest = _get_unit_type_param(data, unit, "interest")

        # Cost on discharger only; lifetime and interest on all three
        # (always set so sensitivities can enable investment later).  An
        # interest of 0 is written: FlexTool reads 0 as 0 % (straight-line
        # annuity), while no value is the 5 % default.
        _add_param_if_set(db, "unit", (discharger_name,), "invest_cost",
                          inv_cost_kw, alt_name, counters)
        # FT2 charges the fixed cost per kW of the unit's capacity and v_invest
        # (flexModel.mod 393-394): the discharger's existing and investment.
        _add_param_if_set(db, "unit", (discharger_name,), "fixed_cost",
                          _get_unit_type_param(data, unit, "fixed cost/kw/year"),
                          alt_name, counters)
        _add_param_if_set(db, "unit", (discharger_name,), "lifetime",
                          lifetime, alt_name, counters)
        _add_param_if_set(db, "unit", (discharger_name,), "discount_rate",
                          interest, alt_name, counters, skip_zero=False)
        _add_param_if_set(db, "unit", (charger_name,), "lifetime",
                          lifetime, alt_name, counters)
        _add_param_if_set(db, "unit", (charger_name,), "discount_rate",
                          interest, alt_name, counters, skip_zero=False)
        _add_param_if_set(db, "node", (storage_node,), "lifetime",
                          lifetime, alt_name, counters)
        _add_param_if_set(db, "node", (storage_node,), "discount_rate",
                          interest, alt_name, counters, skip_zero=False)

        # 'invested capacity (MW)' / 'invested storage (MWh)' are in existing
        # (_ft2_capacity); 'max invest' is the FT2 v_invest limit, the one
        # not given derived through the kW/kWh ratio, else no limit under a
        # unitGroup maximum (_ft2_max_invest).
        kw_kwh_ratio = _get_unit_type_param(data, unit, "fixed kw/kwh ratio")
        max_mw, max_mwh = _unit_max_invest(data, unit)
        if max_mw > 0:
            for target in (discharger_name, charger_name):
                _add_param(db, "unit", (target,), "invest_method",
                           "invest_total", alt_name, counters)
                _add_param(db, "unit", (target,), "invest_max_total",
                           max_mw, alt_name, counters)
        if max_mwh > 0:
            _add_param(db, "node", (storage_node,), "invest_method",
                       "invest_total", alt_name, counters)
            _add_param(db, "node", (storage_node,), "invest_max_total",
                       max_mwh, alt_name, counters)

        # ── Charger ↔ Discharger investment constraint ────────────
        # FT2 has one unit, so one v_invest: the charger invests what the
        # discharger invests.  Only v_invest (constraint_invested_capacity_coeff):
        # the existing capacities are equal already.
        charger_link = f"{unit_name}_charger_link"
        _add_entity(db, "constraint", charger_link, alt_name, counters,
                     entities_added, entity_alts_added)
        _add_param(db, "constraint", (charger_link,), "sense", "equal",
                   alt_name, counters)
        _add_param(db, "constraint", (charger_link,), "constant", 0.0,
                   alt_name, counters)
        _add_param(db, "unit", (charger_name,),
                   "constraint_invested_capacity_coeff",
                   Map([charger_link], [-1.0], index_name="constraint"),
                   alt_name, counters)
        discharger_coeff_indexes = [charger_link]
        discharger_coeff_values = [1.0]

        # ── kW/kWh constraint (discharger ↔ storage node) ────────
        # FT2 investStorage_kW_per_kWh: v_invest (MW) = ratio × v_investStorage
        # (MWh), on v_invest only ('invested ...' capacities are existing).
        if kw_kwh_ratio is not None and kw_kwh_ratio > 0:
            storage_link = f"{unit_name}_storage_link"
            _add_entity(db, "constraint", storage_link, alt_name, counters,
                         entities_added, entity_alts_added)
            _add_param(db, "constraint", (storage_link,), "sense", "equal",
                       alt_name, counters)
            _add_param(db, "constraint", (storage_link,), "constant", 0.0,
                       alt_name, counters)
            _add_param(db, "node", (storage_node,),
                       "constraint_invested_capacity_coeff",
                       Map([storage_link], [-kw_kwh_ratio], index_name="constraint"),
                       alt_name, counters)
            discharger_coeff_indexes.append(storage_link)
            discharger_coeff_values.append(1.0)

        _add_param(db, "unit", (discharger_name,),
                   "constraint_invested_capacity_coeff",
                   Map(discharger_coeff_indexes, discharger_coeff_values,
                       index_name="constraint"),
                   alt_name, counters)

        count += 1

    logger.info("Wrote %d storage charger/discharger pairs.", count)


def _write_units(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Write unit entities and their relationships (Section 4)."""
    use_online = _get_master_param(data, "use online") == 1
    use_ramps = _get_master_param(data, "use ramps") == 1

    for unit in data.units:
        if unit.output_node is None:
            logger.warning("Unit type '%s' has no output node; skipping.", unit.unit_type)
            continue

        # Pure storage units are handled by _write_storage_units (charger/discharger)
        if _needs_charger_discharger(unit, data):
            continue

        unit_name = _get_unit_name(unit)

        # Create unit entity
        _add_entity(db, "unit", unit_name, alt_name, counters,
                     entities_added, entity_alts_added)

        # -- conversion_method: none for a cf unit, else with the online parameters below --
        has_cf = unit.cf_profile is not None
        if has_cf:
            _add_param(db, "unit", (unit_name,), "conversion_method", "none",
                       alt_name, counters)

        # -- existing capacity: ``capacity (MW)`` + ``invested capacity (MW)``
        # (see _ft2_capacity); ``max invest (MW)`` is the investment below. --
        _add_param_if_set(db, "unit", (unit_name,), "existing",
                          _ft2_capacity(unit.capacity_mw, unit.invested_capacity_mw),
                          alt_name, counters)

        # -- efficiency --
        # Check for time-varying efficiency first
        eff_ts = _find_unit_ts(data, unit, "efficiency")
        if eff_ts and eff_ts.data:
            eff_map = _make_time_map(eff_ts.data)
            _add_param(db, "unit", (unit_name,), "efficiency", eff_map,
                       alt_name, counters)
        else:
            eff_val = _get_unit_type_param(data, unit, "efficiency")
            _add_param_if_set(db, "unit", (unit_name,), "efficiency", eff_val,
                              alt_name, counters)

        # -- availability: FT2 uses it only in the capacity margin
        # (flexModel.mod capacityMarginNode / ...NodeGroup); FT4
        # unit.availability would derate dispatch, so it is reported instead
        # (_availability_item). --

        # -- online variables: min load, start-ups, min up / down times --
        _write_online_params(db, unit_name, alt_name, counters,
                             lambda column, unit=unit: _get_unit_type_param(data, unit, column),
                             use_online=use_online, has_cf=has_cf)

        # -- fixed_cost, invest_cost, lifetime, interest_rate --
        fixed_cost = _get_unit_type_param(data, unit, "fixed cost/kw/year")
        _add_param_if_set(db, "unit", (unit_name,), "fixed_cost", fixed_cost,
                          alt_name, counters)

        invest_cost = _get_unit_type_param(data, unit, "inv.cost/kw")
        _add_param_if_set(db, "unit", (unit_name,), "invest_cost", invest_cost,
                          alt_name, counters)

        lifetime = _get_unit_type_param(data, unit, "lifetime")
        _add_param_if_set(db, "unit", (unit_name,), "lifetime", lifetime,
                          alt_name, counters)

        interest_rate = _get_unit_type_param(data, unit, "interest")
        _add_param_if_set(db, "unit", (unit_name,), "discount_rate", interest_rate,
                          alt_name, counters, skip_zero=False)

        # -- investment: FT2 v_invest <= p_unit_max_invest_MW (_ft2_max_invest: the own max invest (MW), else
        # through the kW/kWh ratio, else no limit under a unitGroup maximum) --
        max_mw, _ = _unit_max_invest(data, unit)
        if max_mw > 0:
            _add_param(db, "unit", (unit_name,), "invest_method", "invest_total",
                       alt_name, counters)
            _add_param(db, "unit", (unit_name,), "invest_max_total",
                       max_mw, alt_name, counters)

        # -- Unit relationships --

        # a) Fuel input
        if unit.fuel:
            fuel_market = _fuel_market_name(unit.fuel)
            _add_relationship(db, "unit__inputNode", (unit_name, fuel_market),
                              alt_name, counters, entities_added, entity_alts_added)

        # b) Conversion input (e.g. heat pump)
        if unit.input_grid and unit.input_node:
            _add_relationship(db, "unit__inputNode", (unit_name, unit.input_node),
                              alt_name, counters, entities_added, entity_alts_added)

        # c) Primary output
        _add_relationship(db, "unit__outputNode", (unit_name, unit.output_node),
                          alt_name, counters, entities_added, entity_alts_added)
        _write_generation_limits(data, db, unit, unit_name, alt_name, counters,
                                 entities_added, entity_alts_added)

        # d) Secondary output (CHP, output2)
        if unit.output2_node:
            _add_relationship(db, "unit__outputNode", (unit_name, unit.output2_node),
                              alt_name, counters, entities_added, entity_alts_added)
            # FT2 output2 (flexModel.mod): it has no fuel (the fueluse
            # equation has only the primary v_gen), is not in the unit's
            # capacity limit, min load, ramps or reserves, and is tied to the
            # primary output only by the eq / gt / lt rows and the
            # output2_max_capacity_ratio cap (_write_chp_constraints).  FT4
            # conversion_flow_coeff = 0 is that edge: out of the conversion
            # equation and of the capacity, ramp and min-load constraints.
            _add_param(db, "unit__outputNode", (unit_name, unit.output2_node),
                       "conversion_flow_coeff", 0.0, alt_name, counters)

        # -- unit__outputNode parameters (on primary output) --
        om_cost = _get_unit_type_param(data, unit, "o&m cost/mwh")
        _add_param_if_set(db, "unit__outputNode",
                          (unit_name, unit.output_node),
                          "other_operational_cost", om_cost, alt_name, counters)

        non_sync = _get_unit_type_param(data, unit, "non synchronous")
        if non_sync is not None and non_sync == 1:
            _add_param(db, "unit__outputNode",
                       (unit_name, unit.output_node),
                       "is_non_synchronous", "yes", alt_name, counters)

        inertia_const = _get_unit_type_param(data, unit, "inertia constant (mws/mw)")
        _add_param_if_set(db, "unit__outputNode",
                          (unit_name, unit.output_node),
                          "inertia_constant", inertia_const, alt_name, counters)

        # Ramp parameters
        ramps = tuple(_get_unit_type_param(data, unit, column) for column in RAMP_COLUMNS)
        if use_ramps:
            _write_ramps(db, (unit_name, unit.output_node), ramps, alt_name, counters)

    logger.info("Wrote %d units.", len(data.units))


def _write_profiles(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Write CF profiles and link them to units (Section 5)."""
    count = 0
    for profile_ts in data.cf_profiles:
        if not profile_ts.data:
            continue

        profile_name = profile_ts.name
        _add_entity(db, "profile", profile_name, alt_name, counters,
                     entities_added, entity_alts_added)

        profile_map = _make_time_map(profile_ts.data)
        _add_param(db, "profile", (profile_name,), "profile", profile_map,
                   alt_name, counters)

        # Find units that reference this profile
        for unit in data.units:
            if unit.cf_profile == profile_name and unit.output_node:
                unit_name = _get_unit_name(unit)
                _add_relationship(
                    db, "unit__node__profile",
                    (unit_name, unit.output_node, profile_name),
                    alt_name, counters, entities_added, entity_alts_added,
                )
                _add_param(
                    db, "unit__node__profile",
                    (unit_name, unit.output_node, profile_name),
                    "profile_method", "upper_limit", alt_name, counters,
                )
        count += 1

    logger.info("Wrote %d CF profiles.", count)


def _write_inflow_storage_invest(
    data: OldFlexToolData,
    db: DatabaseMapping,
    unit: UnitInstance,
    unit_name: str,
    node: str,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """The storage investment of an inflow unit (a reservoir) on its storage *node*, as FT2 has it for every unit
    with a storage: ``v_investStorage <= p_unit_max_invest_MWh`` (``flexModel.mod`` 257-266, 316), at
    ``inv.cost/kWh`` with the unit type's annuity (397), in the storage limit (576-602), tied to ``v_invest`` by the
    ``fixed kW/kWh ratio`` (673-677: ``<unit>_storage_link``, as for a storage unit) and counted in the unitGroup MWh
    limits (928-939: the node is in ``<unitGroup>_storage``).  Lifetime and interest are always written, so that a
    sensitivity can turn the investment on."""
    _add_param_if_set(db, "node", (node,), "invest_cost",
                      _get_unit_type_param(data, unit, "inv.cost/kwh"), alt_name, counters)
    _add_param_if_set(db, "node", (node,), "lifetime",
                      _get_unit_type_param(data, unit, "lifetime"), alt_name, counters)
    _add_param_if_set(db, "node", (node,), "discount_rate",
                      _get_unit_type_param(data, unit, "interest"), alt_name, counters, skip_zero=False)
    _, max_mwh = _unit_max_invest(data, unit)
    if max_mwh > 0:
        _add_param(db, "node", (node,), "invest_method", "invest_total", alt_name, counters)
        _add_param(db, "node", (node,), "invest_max_total", max_mwh, alt_name, counters)
    ratio = _get_unit_type_param(data, unit, "fixed kw/kwh ratio")
    if not _positive(ratio):
        return
    link = f"{unit_name}_storage_link"
    _add_entity(db, "constraint", link, alt_name, counters, entities_added, entity_alts_added)
    _add_param(db, "constraint", (link,), "sense", "equal", alt_name, counters)
    _add_param(db, "constraint", (link,), "constant", 0.0, alt_name, counters)
    _add_param(db, "unit", (unit_name,), "constraint_invested_capacity_coeff",
               Map([link], [1.0], index_name="constraint"), alt_name, counters)
    _add_param(db, "node", (node,), "constraint_invested_capacity_coeff",
               Map([link], [-ratio], index_name="constraint"), alt_name, counters)


def _write_inflow_units(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Create dedicated inflow nodes for hydro/inflow units (Section 6).

    For each unit with an inflow profile, creates a dedicated input node:
    - Hydro_RES (has storage): node with node_type='storage' + existing
    - Hydro_ROR (no storage): node with node_type='balance' (use-it-or-lose-it)

    The inflow time series is set on this node and the unit draws from it
    via a unit__inputNode relationship.
    """
    lolp = _get_master_param(data, "loss of load penalty")
    count = 0
    for unit in data.units:
        if not unit.inflow_profile or not unit.output_node:
            continue

        # Units with eff_charge get their inflow on the storage node
        # via _write_storage_units (pumped hydro pattern)
        if _has_eff_charge(unit, data):
            continue

        inflow_ts = _find_inflow_profile(data, unit.inflow_profile)
        if inflow_ts is None or not inflow_ts.data:
            logger.warning(
                "Inflow profile '%s' not found for unit '%s'.",
                unit.inflow_profile, _get_unit_name(unit),
            )
            continue

        unit_name = _get_unit_name(unit)
        inflow_node = _get_unit_node_name(unit, data)

        # Apply inflow multiplier if set
        ts_data = inflow_ts.data
        if unit.inflow_multiplier is not None and unit.inflow_multiplier != 0:
            ts_data = {k: v * unit.inflow_multiplier for k, v in ts_data.items()}
        inflow_map = _make_time_map(ts_data)

        # Create the inflow node.  Always 'storage' — even with 0 capacity this
        # just creates an unused state variable but allows sensitivities to add
        # storage capacity later without needing to also change node_type.
        _add_entity(db, "node", inflow_node, alt_name, counters,
                     entities_added, entity_alts_added)
        _add_param(db, "node", (inflow_node,), "node_type", "storage",
                   alt_name, counters)
        if lolp > 0:
            _add_param(db, "node", (inflow_node,), "penalty_up", lolp,
                       alt_name, counters)
        _add_param(db, "node", (inflow_node,), "penalty_down", 0.0,
                   alt_name, counters)
        _add_param_if_set(db, "node", (inflow_node,), "existing",
                          _ft2_capacity(unit.storage_mwh, unit.invested_storage_mwh),
                          alt_name, counters, skip_zero=False)
        _write_storage_start_end(db, inflow_node, unit, alt_name, counters)
        # Self-discharge loss from unit_type
        self_discharge = _get_unit_type_param(data, unit, "self discharge loss")
        _add_param_if_set(db, "node", (inflow_node,), "self_discharge_loss",
                          self_discharge, alt_name, counters)

        # Set inflow time series on the node
        _add_param(db, "node", (inflow_node,), "inflow", inflow_map,
                   alt_name, counters)
        _add_param(db, "node", (inflow_node,), "inflow_method",
                   "use_original", alt_name, counters)

        # Connect as unit__inputNode
        _add_relationship(db, "unit__inputNode", (unit_name, inflow_node),
                          alt_name, counters, entities_added, entity_alts_added)

        if _inflow_storage_node(data, unit) == inflow_node:
            _write_inflow_storage_invest(data, db, unit, unit_name, inflow_node, alt_name, counters,
                                         entities_added, entity_alts_added)

        count += 1

    # Create standalone inflow nodes for profiles not referenced by any unit
    used_profiles = {unit.inflow_profile for unit in data.units if unit.inflow_profile}
    for inflow_ts in data.inflow_profiles:
        if inflow_ts.name in used_profiles:
            continue
        if not inflow_ts.data:
            continue

        node_name = f"{inflow_ts.name}_node"
        inflow_map = _make_time_map(inflow_ts.data)

        # Create the entity but set it inactive — it's not connected to any
        # unit, so having it active would cause infeasibilities/penalties.
        if _add_entity_and_activity(db, "node", (node_name,), alt_name, counters, entities_added,
                                    entity_alts_added, active=False):
            counters.entities += 1

        _add_param(db, "node", (node_name,), "node_type", "storage",
                   alt_name, counters)
        if lolp > 0:
            _add_param(db, "node", (node_name,), "penalty_up", lolp,
                       alt_name, counters)
        _add_param(db, "node", (node_name,), "penalty_down", 0.0,
                   alt_name, counters)
        _add_param(db, "node", (node_name,), "storage_binding_method",
                   "bind_within_solve", alt_name, counters)
        _add_param(db, "node", (node_name,), "storage_start_end_method",
                   "fix_nothing", alt_name, counters)
        _add_param(db, "node", (node_name,), "inflow", inflow_map,
                   alt_name, counters)
        _add_param(db, "node", (node_name,), "inflow_method",
                   "use_original", alt_name, counters)
        count += 1
        logger.info("Created standalone inflow node '%s' (inactive — not connected to any unit).", node_name)

    logger.info("Wrote %d inflow nodes total.", count)
