"""Checks of groups, nodes and connections: capacity-margin groups, group limit flags, one-variable connections
across a non-synchronous group, ladder methods, group and connection memberships, node connections, units of
measure, unit and connection delay, connection start-up, reserves.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._storage_view import STORAGE_STATE_NODE
from flextool.engine.preprocess._co2_methods import CO2_MAX_ANNUAL_METHODS, CO2_MAX_CUMULATIVE_METHODS
from flextool.engine.preprocess._reserve_methods import EQUAL_SHARE_METHODS, WHOLE_FLOW
from flextool import run_warnings
from flextool import units_of_measure as uom
from flextool.input_derivation._method_constants import METHOD_2WAY_1VAR, METHOD_INDIRECT
from flextool.input_derivation._validators._common import (
    _process_methods,
    _where,
    first_bad,
    linked,
    numbers_of,
    texts,
    with_default,
    with_value,
)
from flextool.input_derivation._validators._limits import GROUP_LIMITS, given_limit
from flextool.input_derivation._validators._processes import startup_only_arcs
from flextool.input_derivation._validators._time_facts import rows

if TYPE_CHECKING:
    from flextool.engine.input._storage_view import StorageView
    from flextool.input_data import InputData


def validate_capacity_margin_groups(modelled: InputData) -> None:
    """The nodes of a capacity-margin group (``capacity_margin_method`` absolute or relative_of_peak_demand).

    Storage nodes are left out of the group's demand, and the units fed from them count by their flow, so a group
    of storage nodes only has no demand to cover: an error.  A storage node of the group with demand (a negative
    inflow, e.g. a heat node with a tank) has that demand left out of the margin: a warning.  A
    ``balance_within_period`` node balances its energy over the period, not at each time step, so the per-step
    margin cannot hold for it: an error.  The errors of every group come in one message.  *modelled*: the input after
    ``with_storages`` (a node with a storage is a storage node).
    """
    margin_groups = [group for group, method in texts(modelled.values("group", "capacity_margin_method")).items()
                     if method in ("absolute", "relative_of_peak_demand")]
    if not margin_groups:
        return
    group_nodes = linked(modelled, "group__node")
    node_type = with_default(modelled, "node", "node_type")
    demand = {hit.entity for hit in first_bad(modelled.values("node", "inflow"), lambda v: v < 0.0)}
    errors: list[str] = []
    for (g,) in sorted(margin_groups):
        nodes = group_nodes.get(g, [])
        storage_in_group = [n for n in nodes if node_type.get((n,)) == "storage"]
        if storage_in_group and len(storage_in_group) == len(nodes):
            errors.append(
                f"Capacity margin group '{g}' contains only storage nodes "
                f"({', '.join(storage_in_group)}). The capacity margin covers the demand of the group's "
                f"other nodes, so this group has none. Add the nodes whose demand the margin is for."
            )
        with_demand = sorted(n for n in storage_in_group if (n,) in demand)
        if with_demand:
            run_warnings.warn("W-0100", g, details={g: f"storage nodes with demand: {', '.join(with_demand)}"})
        period_nodes = sorted(n for n in nodes if node_type.get((n,)) == "balance_within_period")
        if period_nodes:
            errors.append(
                f"Capacity margin group '{g}' contains balance_within_period nodes "
                f"({', '.join(period_nodes)}). Their energy balances over the period, not at each time step, "
                f"so the capacity margin, which holds at each time step, cannot apply to them. Leave them out "
                f"of the group."
            )
    if errors:
        raise FlexToolConfigError("\n".join(errors))


def validate_group_limit_flags(data: InputData) -> None:
    """Warn about group limits and their method / flag that do not go together.

    The capacity margin, inertia and non-synchronous constraints (:data:`GROUP_LIMITS`) are built for the groups whose
    ``capacity_margin_method`` is ``absolute`` (``capacity_margin_absolute``) or ``relative_of_peak_demand``
    (``capacity_margin_relative``) / ``has_inertia`` is ``yes`` / ``has_non_synchronous`` is ``yes``, and
    nowhere else.  Warnings:

    * a limit on a group whose method / flag is not set at all (a forgotten switch, W-0101): the limit is
      ignored.  A 0 counts where it would limit something (``zero_acts``: not an inertia limit).  A method /
      flag set explicitly to another value is a choice and is not reported;
    * a switched-on limit that is 0 throughout (W-0112, log only): the limit applies as given.  A 0 among other
      values is a period or time step without a requirement and is not reported.  A switched-on limit without a value
      is an error (``_limits.missing_limits``);
    * ``co2_max_annual`` / ``co2_max_cumulative`` (any value, 0 included: a cap of 0 is a limit) on a group without a
      ``co2_method`` value, whose default has no annual / cumulative cap: the limit is ignored.  An explicit
      ``co2_method`` without that cap is a choice and is not reported.  The reverse (a capping method without
      the value) is an error of the parameter read (``params/_direct.require_co2_cap_values``).
    """
    for row in GROUP_LIMITS:
        switches = texts(data.values("group", row.switch))
        # (A value without a number, an empty map that cancels the value of a lower alternative, is no limit.)
        for (g,), numbers in sorted(numbers_of(data.values("group", row.limit)).items()):
            zero = all(v == 0.0 for v in numbers)
            if switches.get((g,)) == row.on:
                if zero:
                    run_warnings.warn("W-0112", g, limit=row.limit,
                                      details={g: f"{row.switch} {row.on}: 0 {row.zero}"})
            elif (g,) not in switches and (row.zero_acts or not zero):
                run_warnings.warn("W-0101", g, limit=row.limit, details={g: f"{row.switch} is not set"})
    methods = texts(data.values("group", "co2_method"))
    method = str(data.definition("group", "co2_method").default or "none")
    for limit, capping, kind in (("co2_max_annual", CO2_MAX_ANNUAL_METHODS, "annual"),
                                 ("co2_max_cumulative", CO2_MAX_CUMULATIVE_METHODS, "cumulative")):
        if method in capping:
            continue
        for g, alt in sorted((group[0], alternative) for group, alternative, _ in rows(data.values("group", limit))):
            if (g,) not in methods:    # (an explicit co2_method is a choice)
                run_warnings.warn("W-0103", g, limit=limit,
                                  details={g: f"{limit} {_where(alt, None)}, co2_method '{method}' (no {kind} cap)"})


def validate_non_sync_one_variable_connections(modelled: InputData, provider) -> None:
    """Warn about one-variable connections across the boundary of a group with a non-synchronous limit.

    The non-synchronous limit counts the flows of a connection with one node in the group both ways: the
    flow into the group as infeed, the flow out of it as supply.  A one-variable connection
    (``no_losses_no_variable_cost``, and the lines of a ``dc_power_flow_n_0`` group, which use it
    internally) can flow both ways at once at no cost, so the optimiser can raise the group's supply side by
    up to the line capacity and loosen the limit.  Warnings, one per connection
    and group, for groups with ``has_non_synchronous = yes``: the connection is classified ``2way_1var`` and
    exactly one of its nodes is in the group.  ``is_DC`` connections are left out: their infeed into the
    group counts as non-synchronous, so flowing both ways tightens the limit instead.  The same loophole
    exists for a ``regular`` connection (documented); ``exact`` closes it.  *modelled*: the input after
    ``with_storages`` (the connection of a built-in storage counts too).
    """
    groups = sorted(g for (g,), flag in texts(modelled.values("group", "has_non_synchronous")).items() if flag == "yes")
    if not groups:
        return
    methods = _process_methods(provider)
    one_var = {c for c, m in methods.items() if m in METHOD_2WAY_1VAR}
    if not one_var:
        return
    is_dc = {c for (c,), flag in texts(modelled.values("connection", "is_DC")).items() if flag == "yes"}
    dc_pf: set[str] = set()
    if provider is not None and provider.has("input/connection_dc_power_flow"):
        frame = provider.get("input/connection_dc_power_flow")
        if frame is not None and frame.height > 0:
            dc_pf = set(frame.get_column(frame.columns[0]).cast(str).to_list())
    group_nodes = linked(modelled, "group__node")
    for conn, n1, n2 in sorted(modelled.entities("connection__node__node")):
        if conn not in one_var or conn in is_dc:
            continue
        for g in groups:
            nodes = group_nodes.get(g, ())
            if (n1 in nodes) == (n2 in nodes):
                continue
            run_warnings.warn("W-0104", (conn, g), details={
                (conn, g): "an AC line modelled with the DC power flow" if conn in dc_pf else "use transfer_method exclusive_mip"})


def validate_ladder_methods(data: InputData) -> None:
    """Raise FlexToolConfigError listing every commodity whose ``price_method`` is a price ladder but whose ladder,
    the parameter of the same name, gives no tier: no value, or an empty map (which cancels the ladder of a lower
    alternative).  Runs before the ladder writers so errors name the offending commodity and expected parameter.
    """
    ladders = ("price_ladder_annual", "price_ladder_cumulative")
    needed = {c: m for (c,), m in texts(data.values("commodity", "price_method")).items() if m in ladders}
    if not needed:
        return
    given = {ladder: given_limit(data, "commodity", ladder).own for ladder in ladders}
    errors = [f"commodity '{commodity}' has price_method='{method}' but no '{method}' value is set.  Add either a 2d "
              "Map(tier -> {price, quantity}) or a 3d Map(period -> Map(tier -> {price, quantity}))."
              for commodity, method in sorted(needed.items()) if commodity not in given[method]]
    if errors:
        raise FlexToolConfigError("\n".join(errors))


def validate_group_output_memberships(modelled: InputData, view: StorageView) -> None:
    """Warn when a group-level output flag is set but the group lacks
    the membership class required for that output to produce any data.

    Three silent-no-op cases are detected (v58 vocabulary):

    * ``group.print_dispatch: yes`` with no ``group__node`` row
    * ``group.print_indicators: yes`` with no ``group__node`` row
    * ``flowGroup.flow_aggregator`` set to a non-``none`` method with no
      ``flowGroup__unit__node``, ``flowGroup__connection__node`` or ``flowGroup__storage`` row (a storage's is
      its connection's ``flowGroup__connection__node``, the storage view)

    Additionally, a double-counting guard warns when a single flow arc
    ``(process, node)`` belongs to two or more *dispatch-bound* flowGroups
    (``flow_aggregator`` in ``{dispatch_plots_only, both}``): the arc would
    be summed once per such flowGroup into the nodeGroup dispatch table.

    Only warnings are emitted — a user may deliberately stage a partial
    configuration.  Each case is one coded line naming how many entities and
    the first (W-0001, W-0002, W-0003; :mod:`flextool.run_warnings`); the
    full list goes to the debug log.  *modelled*, *view*: the input after
    ``with_storages`` and the view it was made by.
    """
    # nodeGroup output flags: "yes" on the ``group`` class, need group__node.
    with_nodes = {group for group, _node in modelled.entities("group__node")}
    for flag in ("print_dispatch", "print_indicators"):
        no_members = sorted(g for (g,), value in texts(modelled.values("group", flag)).items()
                            if value == "yes" and g not in with_nodes)
        if no_members:
            run_warnings.warn_grouped("W-0002", no_members, parameter=flag)

    # flow_aggregator: an enum METHOD on the ``flowGroup`` class.  Any value
    # other than ``none`` requests dispatch bands and/or standalone
    # indicators, both of which need flowGroup__*__node members to produce
    # any data.
    #
    # We also record which flowGroups request dispatch *bands* — the values
    # ``dispatch_plots_only`` and ``both`` — for the overlap check below.
    flows = [flow for cls in ("flowGroup__unit__node", "flowGroup__connection__node") for flow in modelled.entities(cls)]
    with_flows = {flowgroup for flowgroup, _process, _node in flows}
    dispatch_bound_flowgroups: set[str] = set()
    without_flows: dict[str, str] = {}
    for (g,), method in texts(modelled.values("flowGroup", "flow_aggregator")).items():
        if method == "none":
            continue
        if method in ("dispatch_plots_only", "both"):
            dispatch_bound_flowgroups.add(g)
        if g not in with_flows:
            without_flows[g] = f"flow_aggregator: {method}"
    if without_flows:
        run_warnings.warn_grouped("W-0001", sorted(without_flows), details=dict(sorted(without_flows.items())))

    # Double-counting guard: a single flow arc ``(process, node)`` that
    # belongs to two (or more) dispatch-bound flowGroups (flow_aggregator in
    # {dispatch_plots_only, both}) contributes its flow as a band in the
    # nodeGroup dispatch table once per such flowGroup, so the dispatch
    # balance double-counts that arc.  Standalone-only overlap is legitimate
    # (separate aggregator series), so it is excluded here.  Only a warning
    # is emitted — the user may have intended overlapping membership.
    # A built-in storage's membership (flowGroup__storage) is its internal connection's arc at its node (the storage
    # view); the warning names the storage.
    storage_of = view.storage_of()
    pn_to_aggregators: dict[tuple[str, str], list[str]] = {}
    for flowgroup, process, node in flows:
        if flowgroup in dispatch_bound_flowgroups:
            pn_to_aggregators.setdefault((storage_of.get(process, process), node), []).append(flowgroup)
    overlapping = {arc: ", ".join(sorted(fgs)) for arc, fgs in pn_to_aggregators.items() if len(fgs) >= 2}
    if overlapping:
        run_warnings.warn_grouped("W-0003", list(overlapping),
                                  details={arc: f"in flowGroups {fgs}" for arc, fgs in overlapping.items()})


def validate_connection_node_memberships(data: InputData) -> None:
    """Warn when a ``connection`` entity has no ``connection__node__node``
    relationship defining its two endpoints.

    A connection's purpose is to transfer between two nodes; without a
    ``connection__node__node`` member it carries no source/sink rows, never
    enters ``process_source_sink``, and contributes nothing to any node
    balance.  If it nonetheless has an ``invest_method`` it still becomes a
    (degenerate, always-zero) investment variable in the LP, surfacing as a
    ``v_invest`` column the output post-processor has to tolerate (see
    ``read_parameters._entity_universe``).  *data* holds what is active in
    the scenario, so this fires either because the connection was
    never wired to its nodes, or because one of its endpoint nodes is not
    active in the current scenario (so the ``connection__node__node`` row
    is filtered out while the connection itself survives).  We cannot tell
    the two apart from the filtered set — the connection→node mapping
    lived only in the now-absent ``connection__node__node`` row — so the
    warning names both possibilities and tells the user to check the data.

    Only a warning is emitted: the solve proceeds, treating the connection
    as a no-op.
    """
    connected = {pair[0] for pair in data.entities("connection__node__node")}
    for (name,) in data.entities("connection"):
        if name not in connected:
            run_warnings.warn("W-0219", name)


def validate_connection_nodes(data: InputData) -> None:
    """:class:`FlexToolConfigError` listing every connection with more than one ``connection__node__node`` row in the
    scenario, and every ``connection__node`` whose node is not a node of its connection.
    A connection transfers between two nodes (``connections.md``); a second pair made it a forked process the model
    has no method for, left out of the methods without an error.  A ``connection__node`` holds the connection's flow
    coefficients in user constraints (``constraint_flow_coeff``) at that node; at another node the connection has no
    flow, so the coefficient was dropped without a word.  A connection without any pair in the scenario is W-0219's
    (:func:`validate_connection_node_memberships`)."""
    pairs: dict[str, list[tuple[str, str]]] = {}
    for conn, n1, n2 in data.entities("connection__node__node"):
        pairs.setdefault(conn, []).append((n1, n2))
    errors = []
    forked = [f"connection '{conn}': " + ", ".join(f"({a}, {b})" for a, b in sorted(nodes))
              for conn, nodes in sorted(pairs.items()) if len(nodes) > 1]
    if forked:
        errors.append(
            "Connections with more than one pair of nodes (connection__node__node); a connection transfers between "
            "two nodes: keep one pair and model each other path as a connection of its own:\n  " + "\n  ".join(forked))
    stray = sorted(f"connection__node ({conn}, {node}): '{node}' is not a node of connection '{conn}' (its nodes: "
                   + ", ".join(sorted({n for pair in pairs[conn] for n in pair})) + ")"
                   for conn, node in data.entities("connection__node")
                   if conn in pairs and not any(node in pair for pair in pairs[conn]))
    if stray:
        errors.append("Connection flow links at a node the connection does not connect (their constraint_flow_coeff "
                      "would be left out of the model):\n  " + "\n  ".join(stray))
    if errors:
        raise FlexToolConfigError("\n".join(errors))


def _node_flow_sides(modelled: InputData) -> tuple[set[str], set[str]]:
    """``(supplied, drained)``: the nodes a unit / connection of the scenario can bring energy into, and take
    energy out of.

    * A ``unit__outputNode`` supplies its node and a ``unit__inputNode`` drains it.  An anti-energy unit (a
      negative ``existing`` in some alternative / period of the scenario) runs its flows the other way; its links
      count on both sides instead of reversed, since it may also invest or have a positive ``existing`` in another
      period (a false negative rather than a new false positive).
    * A ``connection__node__node`` (connection, source, sink) whose effective ``transfer_method`` is
      ``unidirectional`` drains its source and supplies its sink; any other connection flows both ways and counts
      as both sides at both nodes.  The effective method is the connection's own (or the default), overridden by
      the ``transfer_method`` of a group (``group__node``) holding both endpoints, as the model does
      (``_dc_power_flow.derive_dc_power_flow``); groups that set different overrides (an error of the model) count
      as both ways.
    """
    supplied: set[str] = set()
    drained: set[str] = set()
    anti_energy = {hit.entity[0] for hit in first_bad(modelled.values("unit", "existing"), lambda v: v < 0.0)}
    for cls, side in (("unit__outputNode", supplied), ("unit__inputNode", drained)):
        for unit, node in modelled.entities(cls):
            side.add(node)
            if unit in anti_energy:
                supplied.add(node)
                drained.add(node)
    transfer = with_default(modelled, "connection", "transfer_method")
    group_methods = {g: v for (g,), v in texts(modelled.values("group", "transfer_method")).items()
                     if v != "use_connection_transfer_methods"}
    group_nodes = {g: set(nodes) for g, nodes in linked(modelled, "group__node").items() if g in group_methods}
    for conn, source, sink in modelled.entities("connection__node__node"):
        overrides = {m for g, m in group_methods.items() if {source, sink} <= group_nodes.get(g, set())}
        method = (overrides.pop() if len(overrides) == 1 else "regular") if overrides else transfer.get((conn,))
        if method == "unidirectional":
            drained.add(source)
            supplied.add(sink)
        else:
            supplied.update((source, sink))
            drained.update((source, sink))
    return supplied, drained


def warn_node_connections(modelled: InputData) -> None:
    """Warn about a node whose balance has nothing to work with (#276).  *modelled*: the input after
    ``with_storages``; called once per run from ``input_derivation.run``; coded warnings W-0300..W-0303
    (:mod:`flextool.run_warnings`).  ``commodity`` nodes have no balance and are skipped.

    * A node without any unit (``unit__inputNode`` / ``unit__outputNode``) or connection
      (``connection__node__node``): with a non-zero ``inflow`` (and ``inflow_method`` other than ``no_inflow``)
      only the penalty slack can meet the inflow; without one the node does nothing.
    * A ``balance`` / ``balance_within_period`` node whose units and connections only bring energy in, or only
      take energy out (:func:`_node_flow_sides`), and whose inflow does not provide the other side: its flows can
      only be balanced by the penalty slack.  ``inflow`` is energy into the node, negative for a demand
      (``annual_flow`` is always positive; the scaling methods keep the sign of ``inflow``), so a positive inflow
      (in some step or period) is a supply and a negative one a demand: a node with only draining links needs a
      positive inflow, one with only supplying links a negative inflow (or an ``energy_margin_method``
      *inflow_adder*, extra demand in the investment solve).  A demand-only node with only a negative inflow is
      still one-sided (nothing supplies the demand nor the flows out).  ``storage`` nodes are exempt (the
      storage state is the other side).  When in doubt the check stays silent: a missed warning is better than a
      wrong one.
    """
    node_types = with_default(modelled, "node", "node_type")
    methods = with_default(modelled, "node", "inflow_method")
    inflow = modelled.values("node", "inflow")
    # The alternative of the inflow of the nodes with a positive inflow somewhere (it supplies the node), and of those
    # with a negative one (it drains the node).
    inflow_in, inflow_out = ({hit.entity[0]: hit.alternative for hit in first_bad(inflow, sign)
                              if methods.get(hit.entity) != "no_inflow"}
                             for sign in (lambda v: v > 0.0, lambda v: v < 0.0))
    inflow_alt = inflow_in | inflow_out
    with_adder = {node for (node,), method in texts(modelled.values("node", "energy_margin_method")).items()
                  if method == "inflow_adder"}
    supplied, drained = _node_flow_sides(modelled)
    for (node,) in sorted(modelled.entities("node")):
        node_type = node_types.get((node,))
        if node_type == "commodity":
            continue
        if node not in supplied and node not in drained:
            if node in inflow_alt:
                run_warnings.warn("W-0300", node, details={node: f"inflow in alternative '{inflow_alt[node]}'"})
            else:
                run_warnings.warn("W-0301", node)
            continue
        if node_type not in ("balance", "balance_within_period"):
            continue
        if node not in supplied and node not in inflow_in:
            run_warnings.warn("W-0302", node, details={node: f"node_type {node_type}"})
        elif node not in drained and node not in inflow_out and node not in with_adder:
            run_warnings.warn("W-0303", node, details={node: f"node_type {node_type}"})


#: Group parameters that limit the capacity of the group's members as one sum (invest, retire, cumulative).
_GROUP_CAPACITY_LIMITS: tuple[str, ...] = (
    "invest_max_period", "invest_max_total", "invest_min_period", "invest_min_total",
    "retire_max_period", "retire_max_total", "retire_min_period", "retire_min_total",
    "cumulative_max_capacity", "cumulative_min_capacity",
)


def node_units_of_measure(modelled: InputData) -> dict[str, str]:
    """``{node: amount unit}`` of the nodes with a non-default ``unit_of_measure``."""
    return uom.node_units_from_rows((node, unit) for (node,), unit in texts(modelled.values("node", "unit_of_measure")).items())


def _named_units(nodes, node_units: dict[str, str]) -> str:
    """``a (MWh), b (m3), c (t) and 2 more``: the nodes with their units, at most three named."""
    named = [f"{n} ({uom.node_unit(n, node_units)})" for n in nodes[:3]]
    more = f" and {len(nodes) - 3} more" if len(nodes) > 3 else ""
    return ", ".join(named) + more


def _nodes_by_unit(nodes, node_units: dict[str, str]) -> str:
    """``MWh: east, elec; MWh_th: heat; m3: water``: the nodes grouped by their unit (units in the order of
    first appearance), at most three named per unit, so the node that makes a set mixed is always named."""
    by_unit: dict[str, list[str]] = {}
    for n in nodes:
        by_unit.setdefault(uom.node_unit(n, node_units), []).append(n)
    parts = []
    for unit, members in by_unit.items():
        more = f" and {len(members) - 3} more" if len(members) > 3 else ""
        parts.append(f"{unit}: {', '.join(members[:3])}{more}")
    return "; ".join(parts)


def _unit_capacity_nodes(data: InputData) -> dict[str, list[str]]:
    """``{unit: [capacity-side nodes]}``: the output nodes whose ``conversion_flow_coeff`` is not 0 everywhere
    (a 0 output is not in the capacity constraints), else the input nodes."""
    outputs, inputs = linked(data, "unit__outputNode"), linked(data, "unit__inputNode")
    coeffs = numbers_of(data.values("unit__outputNode", "conversion_flow_coeff"))
    out: dict[str, list[str]] = {}
    for unit in sorted(set(outputs) | set(inputs)):
        capped = [n for n in outputs.get(unit, []) if any(v != 0.0 for v in coeffs.get((unit, n), [1.0]))]
        out[unit] = capped or outputs.get(unit, []) or inputs.get(unit, [])
    return out


def validate_units_of_measure(data: InputData, modelled: InputData) -> None:
    """Warn about ``node.unit_of_measure`` values that make a result label (or a model feature) mixed.

    ``unit_of_measure`` is a label only (FlexTool converts nothing), so these are warnings, one per entity (the
    nodes named, at most three):

    1. a connection whose two nodes have different units: its flow, losses and capacity are labelled
       ``Mixed units of measure!``;
    2. a commodity whose ``commodity__node`` nodes have different units (its price and ``co2_content`` are per
       the node's unit);
    3. a nodeGroup whose member nodes, or a flowGroup whose arc nodes, have different units: its sums are labelled
       ``Mixed units of measure!``;
    4. a reserve, inertia, non-synchronous or capacity-margin group with a member node whose unit is not MWh (or
       ``MWh_<suffix>``): these features are in MW and assume power nodes;
    5. a group with a capacity limit (``invest_*``, ``retire_*``, ``cumulative_*``) over members whose capacities
       are in different units: the limit sums them;
    6. a value that names a rate (``m3/h``, ``MW``): ``unit_of_measure`` is the amount unit.

    A unit whose outputs have different units gets no warning: its capacity label shows how the capacity is used
    (``MW + MW_th`` or ``MW; MW_th``).  *data*: the input as loaded, for the units that the user gave; *modelled*: the
    one after ``with_storages``, for the rest.
    """
    node_units = node_units_of_measure(modelled)
    # (A built-in storage's internal state node carries a unit too: its storage's is checked and named instead.)
    own_units = {cls: {name: unit for (name,), unit in texts(data.values(cls, "unit_of_measure")).items()}
                 for cls in ("node", "storage")}
    for name, value in sorted((*own_units["node"].items(), *own_units["storage"].items()), key=lambda own: own[0]):
        if uom.looks_like_rate(value):
            run_warnings.warn("W-0305", name, details={name: (
                f"unit_of_measure '{value}': flows would be labelled '{uom.rate_of(uom.normalise(value))}'; "
                f"set '{uom.amount_of_rate(value)}'")})
    if not node_units:
        return

    def mixed(nodes) -> bool:
        return uom.units_of(nodes, node_units) == uom.MIXED_UOM

    for conn, *ends in sorted(modelled.entities("connection__node__node")):
        if mixed(ends):
            run_warnings.warn("W-0221", conn, details={conn: _nodes_by_unit(ends, node_units)})

    for commodity, nodes in sorted(linked(modelled, "commodity__node").items()):
        if mixed(nodes):
            run_warnings.warn("W-0401", commodity, details={commodity: _nodes_by_unit(sorted(nodes), node_units)})

    group_nodes = linked(modelled, "group__node")
    power_groups: dict[str, list[str]] = {}
    for _reserve, _up_down, group in modelled.entities("reserve__upDown__group"):
        power_groups.setdefault(group, []).append("reserves")
    for flag, on, feature in (("has_inertia", {"yes"}, "inertia"),
                              ("has_non_synchronous", {"yes"}, "the non-synchronous limit"),
                              ("capacity_margin_method", {"absolute", "relative_of_peak_demand"}, "the capacity margin")):
        for (name,), value in texts(modelled.values("group", flag)).items():
            if value in on:
                power_groups.setdefault(name, []).append(feature)
    unit_capacity = _unit_capacity_nodes(modelled)
    member_capacity: dict[str, list[tuple[str, str]]] = {}
    for cls in ("unit", "connection"):
        for group, member in modelled.entities(f"group__{cls}"):
            member_capacity.setdefault(group, []).append((cls, member))
    connection_ends = {conn: ends for conn, *ends in modelled.entities("connection__node__node")}
    node_types = with_default(modelled, "node", "node_type")
    limited = {group for limit in _GROUP_CAPACITY_LIMITS for (group,) in with_value(modelled.values("group", limit))}
    # The storages in investment limits (group__storage; the storage view's group__storage_node holds the node of
    # each), each counted in its own unit: its unit_of_measure, else its state node's (its node's).
    state_of = dict(modelled.entities(STORAGE_STATE_NODE))
    storage_units = {name: uom.normalise(value) for name, value in own_units["storage"].items()}
    storage_members = linked(modelled, "group__storage")
    for g in sorted(set(group_nodes) | set(power_groups) | limited):
        nodes = sorted(group_nodes.get(g, []))
        if mixed(nodes):
            run_warnings.warn("W-0105", g, details={g: _nodes_by_unit(nodes, node_units)})
        features = sorted(set(power_groups.get(g, [])))
        not_power = [n for n in nodes if not re.fullmatch(r"MWh(_.*)?", uom.node_unit(n, node_units))]
        if features and not_power:
            run_warnings.warn("W-0106", g, details={
                g: f"{' and '.join(features)}; not in MWh: {_named_units(not_power, node_units)}"})
        if g in limited:
            capacity_units: dict[str, list[str]] = {}
            storages = sorted(st for st in storage_members.get(g, ()) if st in state_of)
            counted = {state_of[st] for st in storages}
            for n in sorted(set(nodes) - counted):
                if node_types.get((n,)) == "storage":  # only storage nodes have capacity
                    capacity_units.setdefault(uom.node_unit(n, node_units), []).append(n)
            for st in storages:
                unit = storage_units.get(st) or uom.node_unit(state_of[st], node_units)
                capacity_units.setdefault(unit, []).append(st)
            for cls, member in sorted(member_capacity.get(g, [])):
                side = unit_capacity.get(member, []) if cls == "unit" else connection_ends.get(member, [])
                capacity_units.setdefault(uom.units_of(side, node_units), []).append(member)
            if len(capacity_units) > 1:
                parts = ", ".join(f"{', '.join(members[:3])}{' ...' if len(members) > 3 else ''} ({unit})"
                                  for unit, members in capacity_units.items())
                run_warnings.warn("W-0107", g, details={g: parts})

    flow_group_nodes: dict[str, list[str]] = {}
    for cls in ("flowGroup__unit__node", "flowGroup__connection__node"):
        for g, _process, node in modelled.entities(cls):
            nodes = flow_group_nodes.setdefault(g, [])
            if node not in nodes:
                nodes.append(node)
    for g, nodes in sorted(flow_group_nodes.items()):
        if mixed(nodes):
            run_warnings.warn("W-0108", g, details={g: _nodes_by_unit(sorted(nodes), node_units)})


def validate_connection_delay(data: InputData) -> None:
    """Warn once per connection that has a non-zero ``delay``.

    Connection delay is not implemented: no connection term shifts the
    flow in time (the delayed input term exists only in the indirect
    conversion of units).  The delay is therefore ignored everywhere
    (``_specs`` delay tables, ``_process_method`` and the engine readers
    read ``unit.delay`` only), so the connection is modelled exactly as
    without a delay.  Before, the delay still marked the connection
    delayed, which dropped its efficiency losses and made a ``regular``
    connection one-way.  A delay of 0 (or a map of zeros) changes nothing
    and is not reported.
    """
    for hit in first_bad(data.values("connection", "delay"), lambda v: v != 0.0):
        run_warnings.warn("W-0220", hit.entity[0])


def validate_unit_delay(data: InputData) -> None:
    """Raise :class:`FlexToolConfigError` for a unit whose constant ``delay`` is below 0 (0 is no delay)."""
    errors = [f"unit '{hit.entity[0]}': delay is {hit.number:g} h" for hit in first_bad(data.values("unit", "delay"), lambda v: v < 0.0)
              if hit.key is None]
    if errors:
        raise FlexToolConfigError("; ".join(errors) + ". A delay cannot be negative: it is the time in hours from the input of the unit to its "
                                  "output. Give 0 or no value for a unit without a delay.")


def validate_connection_startup(data: InputData, provider) -> None:
    """Raise when a connection in a ``dc_power_flow_n_0`` group has a ``startup_method``.

    A DC power-flow line's flow is set by the voltage angles (``dc_flow_eq``); an offline line would still tie
    the angles, and switching it needs line-switching constraints FlexTool does not have.  Reads the DC line
    set from the Provider (``input/connection_dc_power_flow``, after :func:`derive_dc_power_flow`).  The model
    builder raises the same error for data built without the input derivation
    (``model.core._prepare._validate_no_online_dc_lines``).
    """
    from flextool.engine.model.core import DC_ONLINE_MESSAGE

    if not provider.has("input/connection_dc_power_flow"):
        return
    dc_frame = provider.get("input/connection_dc_power_flow")
    if dc_frame is None or dc_frame.height == 0:
        return
    dc = {str(x) for x in dc_frame.get_column(dc_frame.columns[0]).to_list()}
    hit = sorted(conn for (conn,), method in texts(data.values("connection", "startup_method")).items()
                 if method != "no_startup" and conn in dc)
    if hit:
        raise FlexToolConfigError(DC_ONLINE_MESSAGE.format(names=", ".join(hit)))


def validate_large_failure_methods(modelled: InputData, provider) -> None:
    """Stop the run, with all errors in one :class:`FlexToolConfigError`, on a ``large_failure_ratio`` above 0 of

    * a unit or connection with a ``large_failure_method`` that needs the size of one subunit but no ``virtual_unitsize`` above 0.  (A built-in
      storage always has its ``unit_size_flow``; a *node_is_the_storage* storage has no failure of its own, and the storage view refuses
      any other method than the default.)
    * a unit's flow that the size of the unit does not limit (:func:`_flows_without_limit`), with a method of a full subunit: there is no
      full subunit of such a flow.  Upward the outputs count, downward the inputs; a ratio on the others has no effect.

    Reads ``input/process_method``.  *modelled*: the input after ``with_storages`` (a storage's ratios are its connection's)."""
    errors: list[str] = []
    for cls, subunit in (("unit", "subunit"), ("connection", "circuit")):
        flows = sorted({hit.entity[1:] for hit in first_bad(
            modelled.values(f"reserve__upDown__{cls}__node", "large_failure_ratio"), lambda v: v > 0.0)})
        failing = {entity for _ud, entity, _node in flows}
        sized = {hit.entity[0] for hit in first_bad(modelled.values(cls, "virtual_unitsize"), lambda v: v > 0.0)}
        methods = {entity: method for (entity,), method in sorted(with_default(modelled, cls, "large_failure_method").items())
                   if method != WHOLE_FLOW and entity in failing}
        for entity, method in methods.items():
            if entity not in sized:
                errors.append(f"{cls} '{entity}' has large_failure_method {method}, which needs the size of one {subunit}: give it a virtual_unitsize "
                              f"above 0 (existing is then a number of {subunit}s), or use {WHOLE_FLOW}.")
        if cls == "connection":
            continue
        free = _flows_without_limit(modelled, provider)
        for direction, unit, node in flows:
            zero = free.get(("unit__outputNode" if direction == "up" else "unit__inputNode", unit, node))
            if zero is not None and methods.get(unit, WHOLE_FLOW) not in (WHOLE_FLOW, *EQUAL_SHARE_METHODS):
                errors.append(f"unit '{unit}' has large_failure_method {methods[unit]} and a large_failure_ratio ({direction}) on its flow at node '{node}', which "
                              f"the size of the unit does not limit, because conversion_flow_coeff is 0 at node '{zero}': a full subunit has no part of such "
                              f"a flow.  Use {WHOLE_FLOW} for the unit, or leave the ratio out at this node.")
    if errors:
        raise FlexToolConfigError("Reserve for a large failure:\n  " + "\n  ".join(errors))


def _flows_without_limit(data: InputData, provider) -> dict[tuple[str, str, str], str]:
    """``{(class of the flow, unit, node): the node with the coefficient}``: the unit flows without a capacity limit, because their ``conversion_flow_coeff`` is
    0.  In a direct unit an input and an output are one flow variable, so a 0 at either end takes the limit from both."""
    ends = ("unit__inputNode", "unit__outputNode")
    only = startup_only_arcs(data)
    zero = {cls: {arc for arc, values in numbers_of(data.values(cls, "conversion_flow_coeff")).items() if all(v == 0.0 for v in values)}
            for cls in ends}
    zero["unit__inputNode"] -= only
    out = {(cls, *arc): arc[1] for cls in ends for arc in zero[cls]}
    if not out:
        return out
    methods = _process_methods(provider)
    for cls, other in (ends, ends[::-1]):
        nodes = linked(data, cls)
        for unit, at in sorted(zero[other]):
            if methods.get(unit) not in METHOD_INDIRECT:
                for node in nodes.get(unit, ()):
                    if (unit, node) not in only or cls == "unit__outputNode":
                        out.setdefault((cls, unit, node), at)
    return out


def validate_group_increase_reserve_ratio(data: InputData) -> None:
    """Warn once per reserve group with an ``increase_reserve_ratio`` but no ``reserve_method`` value.

    The group ratio adds the demand of the group's nodes to the dynamic requirement only
    (``model._reserve.group_demand_requirement``); with any other method it is ignored.  A ``reserve_method`` set
    explicitly is a choice and is not reported; without one (the ratio's switch forgotten) the run warns.
    A ratio of 0 changes nothing and is not reported.
    """
    chosen_methods = with_value(data.values("reserve__upDown__group", "reserve_method"))
    for hit in first_bad(data.values("reserve__upDown__group", "increase_reserve_ratio"), lambda v: v != 0.0):
        if hit.entity not in chosen_methods:
            run_warnings.warn("W-0109", hit.entity, details={hit.entity: "reserve_method is not set"})
