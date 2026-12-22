"""Section writers for commodities, balance nodes, connections, groups (capacity margin, non-synchronous share,
inertia, CO2), reserves and CHP (output2) constraints.

Part of :mod:`flextool.process_inputs.write_old_flextool_to_db` (see the package docstring)."""

from __future__ import annotations

from dataclasses import dataclass
from spinedb_api import DatabaseMapping, Map

from flextool.process_inputs.read_old_flextool import (
    OldFlexToolData,
    TimeSeriesData,
    UnitInstance,
)
from flextool.process_inputs.write_old_flextool_to_db._report import (
    UnmappedItem,
    _Counters,
)
from flextool.process_inputs.write_old_flextool_to_db._helpers import (
    _add_entity,
    _add_param,
    _add_param_if_set,
    _add_relationship,
    _find_demand_ts,
    _ft2_capacity,
    _fuel_market_name,
    _get_master_param,
    _get_reserve_method,
    _get_unit_name,
    _get_unit_type_param,
    _inflow_storage_node,
    _make_time_map,
    _needs_charger_discharger,
    _positive,
    logger,
)


# ---------------------------------------------------------------------------
# Section writers
# ---------------------------------------------------------------------------


def _write_commodities(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Write commodity entities and fuel market nodes (Section 1)."""
    # Determine which fuels are actually used by units
    used_fuels: set[str] = set()
    for unit in data.units:
        if unit.fuel:
            used_fuels.add(unit.fuel)

    for fuel in data.fuels:
        if fuel.name not in used_fuels:
            continue

        # Create commodity entity
        _add_entity(db, "commodity", fuel.name, alt_name, counters,
                     entities_added, entity_alts_added)

        # Create fuel market node. It is a commodity source, so node_type
        # MUST be set to "commodity" — an unset node_type defaults to
        # "balance" in the engine (_mid_sets.py "default 'balance'"),
        # which would give the market no supply and starve the fuel.
        market_name = _fuel_market_name(fuel.name)
        _add_entity(db, "node", market_name, alt_name, counters,
                     entities_added, entity_alts_added)
        _add_param(db, "node", (market_name,), "node_type", "commodity",
                   alt_name, counters)

        # Create commodity__node relationship
        _add_relationship(db, "commodity__node", (fuel.name, market_name),
                          alt_name, counters, entities_added, entity_alts_added)

        # Set commodity parameters
        _add_param(db, "commodity", (fuel.name,), "price", fuel.price_per_mwh,
                   alt_name, counters)
        _add_param_if_set(db, "commodity", (fuel.name,), "co2_content",
                          fuel.co2_content, alt_name, counters)

    logger.info("Wrote %d commodity/fuel-market entities.", len(used_fuels))


def _write_balance_nodes(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Write balance nodes from grid_nodes (Section 2)."""
    lolp = _get_master_param(data, "loss of load penalty")

    for gn in data.grid_nodes:
        _add_entity(db, "node", gn.node, alt_name, counters,
                     entities_added, entity_alts_added)
        _add_param(db, "node", (gn.node,), "node_type", "balance",
                   alt_name, counters)

        if lolp > 0:
            _add_param(db, "node", (gn.node,), "penalty_up", lolp,
                       alt_name, counters)
            _add_param(db, "node", (gn.node,), "penalty_down", lolp,
                       alt_name, counters)

        # Demand as negative inflow
        demand_ts = _find_demand_ts(data, gn.grid, gn.node)
        if demand_ts and demand_ts.data:
            neg_data = {k: -v for k, v in demand_ts.data.items()}
            inflow_map = _make_time_map(neg_data)
            _add_param(db, "node", (gn.node,), "inflow", inflow_map,
                       alt_name, counters)

        if gn.demand_mwh is not None and gn.demand_mwh != 0:
            _add_param(db, "node", (gn.node,), "inflow_method",
                       "scale_to_annual_flow", alt_name, counters)
            _add_param(db, "node", (gn.node,), "annual_flow",
                       gn.demand_mwh, alt_name, counters)

    logger.info("Wrote %d balance nodes.", len(data.grid_nodes))


def _write_connections(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Write nodeNode connections (Section 7)."""
    for conn in data.connections:
        conn_name = f"{conn.node1}_{conn.node2}"

        _add_entity(db, "connection", conn_name, alt_name, counters,
                     entities_added, entity_alts_added)

        # existing capacity: the larger direction + invested capacity
        # (see _ft2_capacity)
        cap = conn.cap_rightward_mw or 0.0
        if conn.cap_leftward_mw is not None:
            cap = max(cap, conn.cap_leftward_mw)
        _add_param_if_set(db, "connection", (conn_name,), "existing",
                          _ft2_capacity(cap, conn.invested_capacity_mw),
                          alt_name, counters)

        # efficiency = 1 - loss
        if conn.loss is not None:
            eff = 1.0 - conn.loss
            _add_param(db, "connection", (conn_name,), "efficiency", eff,
                       alt_name, counters)

        _add_param(db, "connection", (conn_name,), "transfer_method",
                   "regular", alt_name, counters)

        _add_param_if_set(db, "connection", (conn_name,), "invest_cost",
                          conn.invest_cost_per_kw, alt_name, counters)
        _add_param_if_set(db, "connection", (conn_name,), "lifetime",
                          conn.lifetime, alt_name, counters)
        _add_param_if_set(db, "connection", (conn_name,), "discount_rate",
                          conn.interest, alt_name, counters, skip_zero=False)

        has_max_invest = (
            conn.max_invest_mw is not None and conn.max_invest_mw > 0
        )
        if has_max_invest:
            _add_param(db, "connection", (conn_name,), "invest_method",
                       "invest_total", alt_name, counters)
            _add_param(db, "connection", (conn_name,), "invest_max_total",
                       conn.max_invest_mw, alt_name, counters)

        if conn.is_hvdc:
            _add_param(db, "connection", (conn_name,), "is_DC", "yes",
                       alt_name, counters)

        # connection__node__node relationship
        _add_relationship(db, "connection__node__node",
                          (conn_name, conn.node1, conn.node2),
                          alt_name, counters, entities_added, entity_alts_added)

    logger.info("Wrote %d connections.", len(data.connections))


@dataclass
class _ConstraintGroup:
    """A FlexTool group with FT2's capacity margin / non-synchronous share / inertia limit."""
    name: str
    nodes: list[str]
    capacity_margin: float | None
    non_synchronous_share: float | None
    inertia_limit: float | None


def _node_group_name(node: str) -> str:
    """The group of an FT2 node-level capacity margin / non-synchronous share."""
    return f"{node}_group"


def _constraint_groups(data: OldFlexToolData, counters: _Counters | None = None) -> list[_ConstraintGroup]:
    """The nodeGroups with a capacity margin, non-synchronous share or inertia limit, and a one-node group
    (:func:`_node_group_name`) for each gridNode with its own margin or share: FT2's node equations
    (``flexModel.mod`` 780, 944) are its nodeGroup equations (802, 966) over that one node.  A node group whose
    name is taken by a grid or nodeGroup is left out, and reported (with ``counters``)."""
    members: dict[str, list[str]] = {}
    for gn in data.grid_nodes:
        for ng_name in gn.node_groups:
            members.setdefault(ng_name, []).append(gn.node)
    groups = [_ConstraintGroup(ng.name, members.get(ng.name, []), ng.capacity_margin_mw, ng.non_synchronous_share,
                               ng.inertia_limit_mws)
              for ng in data.node_groups
              if _positive(ng.capacity_margin_mw) or _positive(ng.non_synchronous_share)
              or _positive(ng.inertia_limit_mws)]
    taken = {ng.name for ng in data.node_groups} | {gn.grid for gn in data.grid_nodes}
    for gn in data.grid_nodes:
        if not (_positive(gn.capacity_margin_mw) or _positive(gn.non_synchronous_share)):
            continue
        name = _node_group_name(gn.node)
        if name in taken:
            if counters is not None:
                counters.unmapped.append(UnmappedItem(
                    "gridNode", "capacity margin (MW) / non synchronous share", [gn.node],
                    f"FlexTool 4 gives these to a group '{name}' of the node, but the workbook already has a "
                    "grid or nodeGroup of that name, so they were not carried over. Rename that nodeGroup and "
                    "import again, or set them on a group of the node by hand."))
            continue
        groups.append(_ConstraintGroup(name, [gn.node], gn.capacity_margin_mw, gn.non_synchronous_share, None))
    return groups


#: Report text for unitGroup MWh limits without a storage member.
NO_STORAGE_MEMBER = ("the unit group has no unit with a storage (a unit type with 'eff charge', or an inflow unit with "
                     "a storage), so FlexTool 4 has no storage investment for the limit to apply to.")


def unit_group_storage_name(unit_group: str) -> str:
    """The group that holds a FlexTool 2 unitGroup's MWh investment limits."""
    return f"{unit_group}_storage"


def unit_group_storage_clashes(data: OldFlexToolData, unit_group: str) -> bool:
    """Whether another group the import writes (a grid, nodeGroup, unitGroup, node-level, reserve or CO2 group)
    has the name of *unit_group*'s storage group."""
    taken = ({gn.grid for gn in data.grid_nodes} | {ng.name for ng in data.node_groups}
             | {ug.name for ug in data.unit_groups} | {_node_group_name(gn.node) for gn in data.grid_nodes}
             | {f"reserve_{gn.node}" for gn in data.grid_nodes} | {"co2_price"})
    return unit_group_storage_name(unit_group) in taken


def _write_unit_group_storage(
    db: DatabaseMapping,
    unit_group: str,
    storage_nodes: list[str],
    max_mwh: float | None,
    min_mwh: float | None,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """The group :func:`unit_group_storage_name` over *storage_nodes* with the MWh investment limits."""
    name = unit_group_storage_name(unit_group)
    _add_entity(db, "group", name, alt_name, counters, entities_added, entity_alts_added)
    for node in storage_nodes:
        _add_relationship(db, "group__node", (name, node), alt_name, counters,
                          entities_added, entity_alts_added)
    write_group_invest_limits(db, name, max_mwh, min_mwh, alt_name, counters)


def write_group_invest_limits(
    db: DatabaseMapping,
    group: str,
    max_invest: float | None,
    min_invest: float | None,
    alt_name: str,
    counters: _Counters,
    *,
    scenario: bool = False,
) -> None:
    """A FlexTool 2 unitGroup's investment limits on *group*: ``invest_method invest_total`` with
    ``invest_max_total`` (FT2: 0 or empty is no limit, ``inf`` in FlexTool 4, which needs the maximum of the
    method) and ``invest_min_total``.  Nothing without a limit, unless *scenario*: a sensitivity writes all three,
    so a 0 there replaces the base limit."""
    if not scenario and not (_positive(max_invest) or _positive(min_invest)):
        return
    _add_param(db, "group", (group,), "invest_method", "invest_total", alt_name, counters)
    _add_param(db, "group", (group,), "invest_max_total",
               max_invest if _positive(max_invest) else float("inf"), alt_name, counters)
    if scenario or _positive(min_invest):
        _add_param(db, "group", (group,), "invest_min_total",
                   min_invest if _positive(min_invest) else 0.0, alt_name, counters)


def _write_groups(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Write groups: grid groups, node groups, unit groups, CO2 group (Section 8)."""
    use_cap_margin = _get_master_param(data, "use capacity margin") == 1
    use_non_sync = _get_master_param(data, "use non synchronous") == 1
    use_inertia = _get_master_param(data, "use inertia limit") == 1
    lack_cap_penalty = _get_master_param(data, "lack of capacity penalty")
    lack_inertia_penalty = _get_master_param(data, "lack of inertia penalty")
    loss_reserves_penalty = _get_master_param(data, "loss of reserves penalty")

    # -- Grid groups --
    grids: dict[str, list[str]] = {}
    for gn in data.grid_nodes:
        grids.setdefault(gn.grid, []).append(gn.node)

    for grid_name, nodes in grids.items():
        _add_entity(db, "group", grid_name, alt_name, counters,
                     entities_added, entity_alts_added)
        _add_param(db, "group", (grid_name,), "output_nodeGroup_indicators", "yes",
                   alt_name, counters)
        _add_param(db, "group", (grid_name,), "output_nodeGroup_dispatch", "yes",
                   alt_name, counters)
        for node_name in nodes:
            _add_relationship(db, "group__node", (grid_name, node_name),
                              alt_name, counters, entities_added, entity_alts_added)

    logger.info("Wrote %d grid groups.", len(grids))

    # -- Node groups, and one group per node with a node-level margin or share --
    for group in _constraint_groups(data, counters):
        _add_entity(db, "group", group.name, alt_name, counters,
                     entities_added, entity_alts_added)

        if use_cap_margin and _positive(group.capacity_margin):
            _add_param(db, "group", (group.name,), "capacity_margin",
                       group.capacity_margin, alt_name, counters)
            _add_param(db, "group", (group.name,), "has_capacity_margin", "yes",
                       alt_name, counters)
            if lack_cap_penalty > 0:
                _add_param(db, "group", (group.name,), "penalty_capacity_margin",
                           lack_cap_penalty, alt_name, counters)

        if use_non_sync and _positive(group.non_synchronous_share):
            _add_param(db, "group", (group.name,), "non_synchronous_limit",
                       group.non_synchronous_share, alt_name, counters)
            _add_param(db, "group", (group.name,), "has_non_synchronous", "yes",
                       alt_name, counters)
            if loss_reserves_penalty > 0:
                _add_param(db, "group", (group.name,), "penalty_non_synchronous",
                           loss_reserves_penalty, alt_name, counters)

        if use_inertia and _positive(group.inertia_limit):
            _add_param(db, "group", (group.name,), "inertia_limit",
                       group.inertia_limit, alt_name, counters)
            _add_param(db, "group", (group.name,), "has_inertia", "yes",
                       alt_name, counters)
            if lack_inertia_penalty > 0:
                _add_param(db, "group", (group.name,), "penalty_inertia",
                           lack_inertia_penalty, alt_name, counters)

        for node_name in group.nodes:
            _add_relationship(db, "group__node", (group.name, node_name),
                              alt_name, counters, entities_added, entity_alts_added)

    logger.info("Wrote %d node groups.", len(data.node_groups))

    # -- Unit groups --
    # Build lookup: group_name -> list of UnitInstance
    ug_units: dict[str, list[UnitInstance]] = {}
    for unit in data.units:
        if unit.unit_group:
            ug_units.setdefault(unit.unit_group, []).append(unit)

    for ug in data.unit_groups:
        _add_entity(db, "group", ug.name, alt_name, counters,
                     entities_added, entity_alts_added)

        # FT2 maximum_MW_unitGroup / minimum_MW_unitGroup: sum of v_invest of the members, a storage unit once
        # (its discharger; the charger invests the same through <unit>_charger_link).
        write_group_invest_limits(db, ug.name, ug.max_invest_mw, ug.min_invest_mw, alt_name, counters)

        _add_param(db, "group", (ug.name,), "flow_aggregator", "yes",
                   alt_name, counters)

        # Link units to this group
        storage_nodes: list[str] = []
        for unit in ug_units.get(ug.name, []):
            if unit.output_node is None:
                continue
            unit_name = _get_unit_name(unit)
            if _needs_charger_discharger(unit, data):
                # Storage units are represented as charger + discharger
                charger = f"{unit_name}_charger"
                discharger = f"{unit_name}_discharger"
                _add_relationship(db, "group__unit", (ug.name, discharger),
                                  alt_name, counters, entities_added, entity_alts_added)
                for part in (charger, discharger):
                    _add_relationship(db, "group__unit__node",
                                      (ug.name, part, unit.output_node),
                                      alt_name, counters, entities_added, entity_alts_added)
                storage_nodes.append(f"{unit_name}_storage")
            else:
                _add_relationship(db, "group__unit", (ug.name, unit_name),
                                  alt_name, counters, entities_added, entity_alts_added)
                _add_relationship(db, "group__unit__node",
                                  (ug.name, unit_name, unit.output_node),
                                  alt_name, counters, entities_added, entity_alts_added)
                reservoir = _inflow_storage_node(data, unit)
                if reservoir is not None:
                    storage_nodes.append(reservoir)

        # FT2 maximum_MWh_unitGroup / minimum_MWh_unitGroup: sum of v_investStorage of the members (storage units
        # and inflow units with a storage).  A FlexTool group has one investment limit for its units and storages
        # alike, so the MWh limits get a group of their own over the storage nodes (a sensitivity may set them
        # later).
        has_mwh = _positive(ug.max_invest_mwh) or _positive(ug.min_invest_mwh)
        if storage_nodes and unit_group_storage_clashes(data, ug.name):
            if has_mwh:
                counters.unmapped.append(UnmappedItem(
                    "unitGroup", "max invest MWh / min invest MWh", [ug.name],
                    f"FlexTool 4 gives these to a group '{unit_group_storage_name(ug.name)}' of the unit group's "
                    "storages, but the workbook already has a group of that name, so they were not carried over. "
                    "Rename that group and import again, or set them on a group of the storages by hand."))
        elif storage_nodes:
            _write_unit_group_storage(db, ug.name, storage_nodes, ug.max_invest_mwh, ug.min_invest_mwh,
                                      alt_name, counters, entities_added, entity_alts_added)
        elif has_mwh:
            counters.unmapped.append(UnmappedItem(
                "unitGroup", "max invest MWh / min invest MWh", [ug.name],
                NO_STORAGE_MEMBER))

    logger.info("Wrote %d unit groups.", len(data.unit_groups))

    # -- CO2 group --
    co2_cost = _get_master_param(data, "co2 cost")
    if co2_cost > 0:
        _add_entity(db, "group", "co2_price", alt_name, counters,
                     entities_added, entity_alts_added)
        _add_param(db, "group", ("co2_price",), "co2_method", "price",
                   alt_name, counters)
        _add_param(db, "group", ("co2_price",), "co2_price", co2_cost,
                   alt_name, counters)

        # Link all fuel market nodes
        used_fuels: set[str] = set()
        for unit in data.units:
            if unit.fuel:
                used_fuels.add(unit.fuel)
        for fuel_name in used_fuels:
            market_name = _fuel_market_name(fuel_name)
            _add_relationship(db, "group__node", ("co2_price", market_name),
                              alt_name, counters, entities_added, entity_alts_added)

        logger.info("Wrote CO2 group with cost=%.2f.", co2_cost)


def _find_reserve_node_ts(
    data: OldFlexToolData, node_name: str,
) -> TimeSeriesData | None:
    """Find a reserve time series for a specific node."""
    for ts in data.reserve_node_ts:
        if ts.name == node_name:
            return ts
    return None


def _find_reserve_group_ts(
    data: OldFlexToolData, group_name: str,
) -> TimeSeriesData | None:
    """Find a reserve time series for a specific group."""
    for ts in data.reserve_group_ts:
        if ts.name == group_name:
            return ts
    return None


def _write_reserves(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Write reserve entities, relationships, and parameters (Section 8b).

    Creates the "primary" reserve entity and builds reserve__upDown__group
    and reserve__upDown__unit__node relationships from old FlexTool reserve
    data (node groups, grid nodes, unit types, and reserve time series).
    """
    penalty_reserve = _get_master_param(data, "loss of reserves penalty")

    # 1. Create the "primary" reserve and "up" upDown entities
    #    (both exist in the template but are removed by purge)
    _add_entity(db, "reserve", "primary", alt_name, counters,
                entities_added, entity_alts_added)
    _add_entity(db, "upDown", "up", alt_name, counters,
                entities_added, entity_alts_added)

    # Build lookup: node_group_name -> list of node names (from gridNode)
    ng_nodes: dict[str, list[str]] = {}
    for gn in data.grid_nodes:
        for ng_name in gn.node_groups:
            ng_nodes.setdefault(ng_name, []).append(gn.node)

    # Track which nodes are covered by a group-level reserve
    # and which group each node belongs to (for unit matching)
    nodes_with_reserves: set[str] = set()
    node_to_reserve_group: dict[str, str] = {}
    reserve_count = 0

    # 2. Node groups with reserves
    for ng in data.node_groups:
        reserve_method = _get_reserve_method(ng.use_ts_reserve, ng.use_dynamic_reserve)
        if reserve_method is None:
            continue

        group_name = ng.name

        # The group entity may not exist yet (if it had no capacity/inertia
        # constraints, _write_groups would have skipped it).
        _add_entity(db, "group", group_name, alt_name, counters,
                    entities_added, entity_alts_added)

        # Ensure group__node links exist for this group
        for node_name in ng_nodes.get(group_name, []):
            _add_relationship(db, "group__node", (group_name, node_name),
                              alt_name, counters, entities_added, entity_alts_added)

        # Create reserve__upDown__group relationship
        rel_elements = ("primary", "up", group_name)
        _add_relationship(db, "reserve__upDown__group", rel_elements,
                          alt_name, counters, entities_added, entity_alts_added)

        # Set reserve_method
        _add_param(db, "reserve__upDown__group", rel_elements,
                   "reserve_method", reserve_method, alt_name, counters)

        # Set penalty_reserve from master params
        _add_param_if_set(db, "reserve__upDown__group", rel_elements,
                          "penalty_reserve", penalty_reserve, alt_name, counters)

        # Reserve time series for this group
        group_ts = _find_reserve_group_ts(data, group_name)
        if group_ts and group_ts.data:
            reservation_map = _make_time_map(group_ts.data)
            _add_param(db, "reserve__upDown__group", rel_elements,
                       "reservation", reservation_map, alt_name, counters)

        # Record which nodes are covered
        for node_name in ng_nodes.get(group_name, []):
            nodes_with_reserves.add(node_name)
            node_to_reserve_group[node_name] = group_name

        reserve_count += 1

    logger.info("Wrote %d node-group reserves.", reserve_count)

    # 3. Grid nodes with reserves (only if not already covered by a nodeGroup)
    node_reserve_count = 0
    for gn in data.grid_nodes:
        # Skip if this node is already in a reserve-enabled group
        if gn.node in nodes_with_reserves:
            continue

        reserve_method = _get_reserve_method(gn.use_ts_reserve, gn.use_dynamic_reserve)
        if reserve_method is None:
            continue

        # Create a single-node reserve group
        reserve_group_name = f"reserve_{gn.node}"

        _add_entity(db, "group", reserve_group_name, alt_name, counters,
                    entities_added, entity_alts_added)

        # Link node to the new group
        _add_relationship(db, "group__node", (reserve_group_name, gn.node),
                          alt_name, counters, entities_added, entity_alts_added)

        # Create reserve__upDown__group relationship
        rel_elements = ("primary", "up", reserve_group_name)
        _add_relationship(db, "reserve__upDown__group", rel_elements,
                          alt_name, counters, entities_added, entity_alts_added)

        # Set reserve_method
        _add_param(db, "reserve__upDown__group", rel_elements,
                   "reserve_method", reserve_method, alt_name, counters)

        # Set penalty_reserve
        _add_param_if_set(db, "reserve__upDown__group", rel_elements,
                          "penalty_reserve", penalty_reserve, alt_name, counters)

        # Reserve time series for this node
        node_ts = _find_reserve_node_ts(data, gn.node)
        if node_ts and node_ts.data:
            reservation_map = _make_time_map(node_ts.data)
            _add_param(db, "reserve__upDown__group", rel_elements,
                       "reservation", reservation_map, alt_name, counters)

        # Record this node as having reserves
        nodes_with_reserves.add(gn.node)
        node_to_reserve_group[gn.node] = reserve_group_name
        node_reserve_count += 1

    logger.info("Wrote %d single-node reserve groups.", node_reserve_count)

    # 5. Unit reserve participation
    unit_reserve_count = 0
    for unit in data.units:
        if unit.output_node is None:
            continue

        # Look up max_reserve from unit_type
        max_reserve = _get_unit_type_param(data, unit, "max reserve")
        if max_reserve is None or max_reserve == 0:
            continue

        # Determine which node to use: check output_node first, then input_node
        # (skip output2 — reserves are electrical grid only)
        reserve_node: str | None = None
        if unit.output_node in nodes_with_reserves:
            reserve_node = unit.output_node
        elif unit.input_node is not None and unit.input_node in nodes_with_reserves:
            reserve_node = unit.input_node

        if reserve_node is None:
            continue

        unit_name = _get_unit_name(unit)

        if _needs_charger_discharger(unit, data):
            # Both charger and discharger participate in reserves
            for sub_name in (f"{unit_name}_charger", f"{unit_name}_discharger"):
                rel_elements = ("primary", "up", sub_name, reserve_node)
                _add_relationship(db, "reserve__upDown__unit__node", rel_elements,
                                  alt_name, counters, entities_added, entity_alts_added)
                _add_param(db, "reserve__upDown__unit__node", rel_elements,
                           "max_share", max_reserve, alt_name, counters)
                _add_param_if_set(db, "reserve__upDown__unit__node", rel_elements,
                                  "increase_reserve_ratio",
                                  unit.reserve_increase_ratio, alt_name, counters)
                unit_reserve_count += 1
        else:
            rel_elements = ("primary", "up", unit_name, reserve_node)
            _add_relationship(db, "reserve__upDown__unit__node", rel_elements,
                              alt_name, counters, entities_added, entity_alts_added)
            _add_param(db, "reserve__upDown__unit__node", rel_elements,
                       "max_share", max_reserve, alt_name, counters)
            _add_param_if_set(db, "reserve__upDown__unit__node", rel_elements,
                              "increase_reserve_ratio",
                              unit.reserve_increase_ratio, alt_name, counters)
            unit_reserve_count += 1

    logger.info("Wrote %d unit reserve participations.", unit_reserve_count)


def _write_chp_constraints(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """FT2 output2 rows → FT4 user constraints (Section 9).

    FT2 (``flexModel.mod`` ``output2_equals_output1_times_x``,
    ``output2_greater_than_output1_times_x``, ``output2_less_than_...``,
    ``upwardLimitOutput2``), with C = capacity + invested capacity +
    v_invest of the primary output::

        output2  =, >=, <=  coeff × output1 + constant × C
        output2  <=         output2_max_capacity_ratio × C

    A row exists when its coeff or its constant is non-zero.  In FT4 the row
    is ``output2 − coeff × output1 − constant × C  {sense}  0``, with C the
    capacity in service in the solve: ``constraint_cumulative_pre_built_capacity_coeff``
    (existing capacity, including what an earlier solve of the chain
    invested) plus ``constraint_invested_capacity_coeff`` (what this solve
    invests), both −constant on the unit.  FT2 has no retirements, so the
    two are all of C.  Not ``constraint_invested_capacity_coeff`` alone: in
    the dispatch solve after the invest solve the invested MW are pre-built,
    and the row would lose them.

    Older workbooks (header ``output2 max capacity (MW)``, see
    ``UnitInstance.output2_constants_mw``) give the constants in MW:
    ``output2 − coeff × output1  {sense}  constant``, no capacity term, and
    ``output2 max capacity (MW)`` is a plain cap.  All coefficients of a unit
    go into one Map per edge.
    """
    count = 0
    mw_units: list[str] = []
    for unit in data.units:
        if not unit.output2_node or not unit.output_node:
            continue
        if _needs_charger_discharger(unit, data):
            continue

        unit_name = _get_unit_name(unit)
        constants_mw = unit.output2_constants_mw
        if constants_mw and any((unit.output2_eq_constant, unit.output2_gt_constant,
                                 unit.output2_lt_constant)):
            mw_units.append(unit_name)
        if not any((unit.output2_eq_coeff, unit.output2_eq_constant,
                    unit.output2_gt_coeff, unit.output2_gt_constant,
                    unit.output2_lt_coeff, unit.output2_lt_constant,
                    unit.output2_max_capacity_ratio, unit.output2_max_capacity)):
            counters.unmapped.append(UnmappedItem(
                "units", "output2 grid / node", [unit_name],
                "the unit has an output2 but no 'output2 eq / gt / lt' row and "
                "no output2 maximum, so its output2 is free: it uses no fuel and "
                f"has no limit (in FlexTool 4 only {unit.output2_node}'s "
                "balance and the solver's upper bound for flows limit it). "
                "FlexTool 2 behaves the same. If the unit should tie its "
                "output2 to its main output, add the rows in the workbook and "
                "import again.",
            ))
        primary_coeffs: dict[str, float] = {}
        secondary_coeffs: dict[str, float] = {}
        capacity_coeffs: dict[str, float] = {}

        def row(cname: str, sense: str, coeff: float, per_capacity: float,
                constant: float = 0.0) -> None:
            _add_entity(db, "constraint", cname, alt_name, counters,
                        entities_added, entity_alts_added)
            _add_param(db, "constraint", (cname,), "sense", sense,
                       alt_name, counters)
            _add_param(db, "constraint", (cname,), "constant", constant,
                       alt_name, counters)
            secondary_coeffs[cname] = 1.0
            if coeff:
                primary_coeffs[cname] = -coeff
            if per_capacity:
                capacity_coeffs[cname] = -per_capacity

        for suffix, sense, coeff, constant in (
            ("eq", "equal", unit.output2_eq_coeff, unit.output2_eq_constant),
            ("gt", "greater_than", unit.output2_gt_coeff, unit.output2_gt_constant),
            ("lt", "less_than", unit.output2_lt_coeff, unit.output2_lt_constant),
        ):
            if not coeff and not constant:
                continue
            if constants_mw:
                row(f"{unit_name}_{suffix}", sense, coeff or 0.0, 0.0,
                    constant=constant or 0.0)
            else:
                row(f"{unit_name}_{suffix}", sense, coeff or 0.0, constant or 0.0)
            count += 1
        if unit.output2_max_capacity_ratio:
            row(f"{unit_name}_output2_max", "less_than", 0.0,
                unit.output2_max_capacity_ratio)
            count += 1
        elif unit.output2_max_capacity:
            row(f"{unit_name}_output2_max", "less_than", 0.0, 0.0,
                constant=unit.output2_max_capacity)
            count += 1

        for cls, edge, param, coeffs in (
            ("unit__outputNode", (unit_name, unit.output_node),
             "constraint_flow_coeff", primary_coeffs),
            ("unit__outputNode", (unit_name, unit.output2_node),
             "constraint_flow_coeff", secondary_coeffs),
            ("unit", (unit_name,),
             "constraint_cumulative_pre_built_capacity_coeff", capacity_coeffs),
            ("unit", (unit_name,),
             "constraint_invested_capacity_coeff", capacity_coeffs),
        ):
            if not coeffs:
                continue
            names = list(coeffs)
            _add_param(db, cls, edge, param,
                       Map(names, [coeffs[n] for n in names], index_name="constraint"),
                       alt_name, counters)

    if mw_units:
        counters.assumptions.append(
            "This workbook has the older column 'output2 max capacity (MW)', so "
            "the 'output2 eq / gt / lt constant' values were read as MW (not as "
            f"shares of the unit's capacity): {', '.join(mw_units)}.")
    logger.info("Wrote %d CHP constraints.", count)
