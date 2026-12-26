"""Checks of groups, nodes and connections: capacity-margin groups, group limit flags, one-variable connections
across a non-synchronous group, ladder methods, group and connection memberships, node connections, units of
measure, connection delay and start-up, reserves.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import logging
import re

from flextool.engine.input._db_reader import parameter_definition_default
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._co2_methods import CO2_MAX_ANNUAL_METHODS, CO2_MAX_CUMULATIVE_METHODS
from flextool import run_warnings
from flextool import units_of_measure as uom
from flextool.input_derivation._method_constants import METHOD_2WAY_1VAR
from flextool.spinedb_backend._storage_view_mapping import is_projected
from flextool.input_derivation._validators._common import (
    _arc_values,
    _arcs,
    _effective_values,
    _has_hit,
    _entities_with_value,
    _entity_names,
    _explicit_values,
    _numeric_values,
    _process_methods,
    _pv_rows,
    _raw_numbers,
    _str_values,
    _where,
)
from flextool.input_derivation._validators._limits import GROUP_LIMITS, given_limit


def _get_commodity_price_methods(db) -> dict[str, str]:
    """Return ``{commodity: price_method}`` for every commodity whose
    ``price_method`` is set.  Commodities without the param default to
    ``'price'`` in the mod (and do not appear here).
    """
    out: dict[str, str] = {}
    for pv in db.find_parameter_values(
        entity_class_name="commodity",
        parameter_definition_name="price_method",
    ):
        if pv["type"] is None:
            continue
        out[pv["entity_byname"][0]] = str(pv["parsed_value"])
    return out


def validate_capacity_margin_groups(db, logger: logging.Logger) -> None:
    """The nodes of a capacity-margin group (``capacity_margin_method`` absolute or relative_of_peak_demand).

    Storage nodes are left out of the group's demand, and the units fed from them count by their flow, so a group
    of storage nodes only has no demand to cover: an error.  A storage node of the group with demand (a negative
    inflow, e.g. a heat node with a tank) has that demand left out of the margin: a warning.  A
    ``balance_within_period`` node balances its energy over the period, not at each time step, so the per-step
    margin cannot hold for it: an error.  The errors of every group come in one message.
    """
    capacity_margin_groups: dict[str, list[str]] = {}
    for pv in db.find_parameter_values(
        entity_class_name="group", parameter_definition_name="capacity_margin_method",
    ):
        if pv["parsed_value"] in ("absolute", "relative_of_peak_demand"):
            capacity_margin_groups[pv["entity_byname"][0]] = []
    if not capacity_margin_groups:
        return
    for ent in db.find_entities(entity_class_name="group__node"):
        g, n = ent["entity_byname"][0], ent["entity_byname"][1]
        if g in capacity_margin_groups:
            capacity_margin_groups[g].append(n)
    node_type: dict[str, str] = {}
    for pv in db.find_parameter_values(
        entity_class_name="node", parameter_definition_name="node_type",
    ):
        node_type[pv["entity_byname"][0]] = pv["parsed_value"]
    inflow = _explicit_values(db, "node", "inflow")
    errors: list[str] = []
    for g, nodes in sorted(capacity_margin_groups.items()):
        storage_in_group = [n for n in nodes if node_type.get(n) == "storage"]
        if storage_in_group and len(storage_in_group) == len(nodes):
            errors.append(
                f"Capacity margin group '{g}' contains only storage nodes "
                f"({', '.join(storage_in_group)}). The capacity margin covers the demand of the group's "
                f"other nodes, so this group has none. Add the nodes whose demand the margin is for."
            )
        with_demand = sorted(n for n in storage_in_group if any(v < 0.0 for v in inflow.get(n, ())))
        if with_demand:
            run_warnings.warn("W-0100", g, details={g: f"storage nodes with demand: {', '.join(with_demand)}"})
        period_nodes = sorted(n for n in nodes if node_type.get(n) == "balance_within_period")
        if period_nodes:
            errors.append(
                f"Capacity margin group '{g}' contains balance_within_period nodes "
                f"({', '.join(period_nodes)}). Their energy balances over the period, not at each time step, "
                f"so the capacity margin, which holds at each time step, cannot apply to them. Leave them out "
                f"of the group."
            )
    if errors:
        raise FlexToolConfigError("\n".join(errors))


def _explicit_value_alternatives(db, entity_class: str, parameter: str) -> dict[str, str]:
    """``{entity: alternative}`` of the scenario's explicit values of a one-dimensional class's ``parameter``:
    the alternative each value comes from (the scenario filter leaves the top-ranked one), for messages in the
    style of :func:`_where`."""
    return {pv["entity_byname"][0]: pv["alternative_name"]
            for pv in db.find_parameter_values(entity_class_name=entity_class, parameter_definition_name=parameter)
            if pv["type"] is not None}


def validate_group_limit_flags(db, logger: logging.Logger) -> None:
    """Warn about group limits and their method / flag that do not go together.

    The capacity margin, inertia and non-synchronous constraints (:data:`GROUP_LIMITS`) are built for the groups whose
    ``capacity_margin_method`` is ``absolute`` (``capacity_margin_absolute``) or ``relative_of_peak_demand``
    (``capacity_margin_relative``) / ``has_inertia`` is ``yes`` / ``has_non_synchronous`` is ``yes``, and
    nowhere else.  Warnings (``db`` is scenario-filtered):

    * a limit on a group whose method / flag is not set at all and not on by the parameter's default (a forgotten
      switch, W-0101): the limit is ignored.  A 0 counts where it would limit something (``zero_acts``: not an inertia
      limit).  A method / flag set explicitly to another value is a choice and is not reported;
    * a switched-on limit that is 0 throughout (W-0112, log only): the limit applies as given.  A 0 among other
      values is a period or time step without a requirement and is not reported.  A switched-on limit without a value
      is an error (``_limits.missing_limits``);
    * ``co2_max_annual`` / ``co2_max_cumulative`` (any value, 0 included: a cap of 0 is a limit) on a group without a
      ``co2_method`` value, whose default has no annual / cumulative cap: the limit is ignored.  An explicit
      ``co2_method`` without that cap is a choice and is not reported.  The reverse (a capping method without
      the value) is an error of the parameter read (``params/_direct.require_co2_cap_values``).
    """
    for row in GROUP_LIMITS:
        switches = _effective_values(db, "group", row.switch)
        # A value without a number (an empty map cancels the value of a lower alternative) is no limit.
        values = {g: v for g, v in _explicit_values(db, "group", row.limit).items() if v}
        default_limit = given_limit(db, "group", row.limit).default
        for g in sorted(set(values) | (set(switches) if default_limit is not None else set())):
            value, default = switches.get(g, (None, True))
            zero = all(v == 0.0 for v in values.get(g, [default_limit]))
            if value == row.on:
                if zero:
                    run_warnings.warn("W-0112", g, limit=row.limit,
                                      details={g: f"{row.switch} {row.on}: 0 {row.zero}"})
            elif default and g in values and (row.zero_acts or not zero):
                run_warnings.warn("W-0101", g, limit=row.limit, details={g: f"{row.switch} is not set"})
    default = parameter_definition_default(db, "group", "co2_method")
    methods = {pv["entity_byname"][0]: str(pv["parsed_value"])
               for pv in db.find_parameter_values(entity_class_name="group", parameter_definition_name="co2_method")
               if pv["type"] is not None}
    for limit, capping, kind in (("co2_max_annual", CO2_MAX_ANNUAL_METHODS, "annual"),
                                 ("co2_max_cumulative", CO2_MAX_CUMULATIVE_METHODS, "cumulative")):
        for g, alt in sorted(_explicit_value_alternatives(db, "group", limit).items()):
            if g in methods:
                continue    # an explicit co2_method: a choice
            method = "none" if default is None else str(default)
            if method not in capping:
                run_warnings.warn("W-0103", g, limit=limit,
                                  details={g: f"{limit} {_where(alt, None)}, co2_method '{method}' (no {kind} cap)"})


def validate_non_sync_one_variable_connections(db, provider, logger: logging.Logger) -> None:
    """Warn about one-variable connections across the boundary of a group with a non-synchronous limit.

    The non-synchronous limit counts the flows of a connection with one node in the group both ways: the
    flow into the group as infeed, the flow out of it as supply.  A one-variable connection
    (``no_losses_no_variable_cost``, and the lines of a ``dc_power_flow_with_angles`` group, which use it
    internally) can flow both ways at once at no cost, so the optimiser can raise the group's supply side by
    up to the line capacity and loosen the limit.  Warnings (``db`` is scenario-filtered), one per connection
    and group, for groups with ``has_non_synchronous = yes``: the connection is classified ``2way_1var`` and
    exactly one of its nodes is in the group.  ``is_DC`` connections are left out: their infeed into the
    group counts as non-synchronous, so flowing both ways tightens the limit instead.  The same loophole
    exists for a ``regular`` connection (documented); ``exact`` closes it.
    """
    groups = _entities_with_value(db, "group", "has_non_synchronous", "yes")
    if not groups:
        return
    methods = _process_methods(provider)
    one_var = {c for c, m in methods.items() if m in METHOD_2WAY_1VAR}
    if not one_var:
        return
    is_dc = _entities_with_value(db, "connection", "is_DC", "yes")
    dc_pf: set[str] = set()
    if provider is not None and provider.has("input/connection_dc_power_flow"):
        frame = provider.get("input/connection_dc_power_flow")
        if frame is not None and frame.height > 0:
            dc_pf = set(frame.get_column(frame.columns[0]).cast(str).to_list())
    group_nodes: dict[str, set[str]] = {}
    for ent in db.find_entities(entity_class_name="group__node"):
        group_nodes.setdefault(ent["entity_byname"][0], set()).add(ent["entity_byname"][1])
    for ent in sorted(db.find_entities(entity_class_name="connection__node__node"),
                      key=lambda e: tuple(e["entity_byname"])):
        conn, n1, n2 = ent["entity_byname"][:3]
        if conn not in one_var or conn in is_dc:
            continue
        for g in sorted(groups):
            nodes = group_nodes.get(g, set())
            if (n1 in nodes) == (n2 in nodes):
                continue
            run_warnings.warn("W-0104", (conn, g), details={
                (conn, g): "a DC power-flow line" if conn in dc_pf else "use transfer_method exclusive_mip"})


def validate_ladder_methods(db, logger: logging.Logger) -> None:
    """Raise FlexToolConfigError listing every commodity whose ``price_method`` is a price ladder but whose ladder,
    the parameter of the same name, gives no tier: no value, or an empty map (which cancels the ladder of a lower
    alternative).  Runs before the ladder writers so errors name the offending commodity and expected parameter.
    """
    ladders = ("price_ladder_annual", "price_ladder_cumulative")
    needed = {c: m for c, m in _get_commodity_price_methods(db).items() if m in ladders}
    if not needed:
        return
    given = {(ladder, pv["entity_byname"][0]) for ladder in ladders
             for pv in db.find_parameter_values(entity_class_name="commodity", parameter_definition_name=ladder)
             if pv["type"] is not None and (pv["type"] != "map" or _has_hit(pv, lambda v: v == v))}
    errors = [f"commodity '{commodity}' has price_method='{method}' but no '{method}' value is set.  Add either a 2d "
              "Map(tier -> {price, quantity}) or a 3d Map(period -> Map(tier -> {price, quantity}))."
              for commodity, method in sorted(needed.items()) if (method, commodity) not in given]
    if errors:
        raise FlexToolConfigError("\n".join(errors))


def validate_group_output_memberships(db, logger: logging.Logger) -> None:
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
    full list goes to the debug log.  *logger* is not used any more (the
    lines go to the ``flextool.warnings`` logger); the parameter stays for
    the callers.
    """
    from flextool import run_warnings

    # Collect groups that are members of the relevant entity classes.
    groups_with_node_members: set[str] = set()
    for ent in db.find_entities(entity_class_name="group__node"):
        byname = ent["entity_byname"]
        if byname:
            groups_with_node_members.add(byname[0])

    flowgroups_with_flow_members: set[str] = set()
    for cls in ("flowGroup__unit__node", "flowGroup__connection__node"):
        for ent in db.find_entities(entity_class_name=cls):
            byname = ent["entity_byname"]
            if byname:
                flowgroups_with_flow_members.add(byname[0])

    # nodeGroup output flags: "yes" on the ``group`` class, need group__node.
    node_checks: list[tuple[str, str, set[str]]] = [
        ("print_dispatch", "group__node", groups_with_node_members),
        ("print_indicators", "group__node", groups_with_node_members),
    ]
    for param_name, _required_members, membership_set in node_checks:
        no_members: list[str] = []
        for pv in db.find_parameter_values(
            entity_class_name="group", parameter_definition_name=param_name
        ):
            if pv["type"] is None:
                continue
            if pv["parsed_value"] != "yes":
                continue
            group_name = pv["entity_byname"][0]
            if group_name not in membership_set:
                no_members.append(group_name)
        if no_members:
            run_warnings.warn_grouped("W-0002", sorted(no_members), parameter=param_name)

    # flow_aggregator: an enum METHOD on the ``flowGroup`` class.  Any value
    # other than ``none`` requests dispatch bands and/or standalone
    # indicators, both of which need flowGroup__*__node members to produce
    # any data.
    #
    # We also record which flowGroups request dispatch *bands* — the values
    # ``dispatch_plots_only`` and ``both`` — for the overlap check below.
    _DISPATCH_BOUND = {"dispatch_plots_only", "both"}
    dispatch_bound_flowgroups: set[str] = set()
    without_flows: dict[str, str] = {}
    for pv in db.find_parameter_values(
        entity_class_name="flowGroup", parameter_definition_name="flow_aggregator"
    ):
        if pv["type"] is None:
            continue
        if pv["parsed_value"] in (None, "none"):
            continue
        group_name = pv["entity_byname"][0]
        if pv["parsed_value"] in _DISPATCH_BOUND:
            dispatch_bound_flowgroups.add(group_name)
        if group_name not in flowgroups_with_flow_members:
            without_flows[group_name] = f"flow_aggregator: {pv['parsed_value']}"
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
    view = getattr(db, "storage_view", None)
    storage_of = view.storage_of() if view is not None else {}
    pn_to_aggregators: dict[tuple[str, str], list[str]] = {}
    for cls in ("flowGroup__unit__node", "flowGroup__connection__node"):
        for ent in db.find_entities(entity_class_name=cls):
            byname = ent["entity_byname"]
            if not byname or len(byname) < 3:
                continue
            flowgroup, process, node = byname[0], storage_of.get(byname[1], byname[1]), byname[2]
            if flowgroup not in dispatch_bound_flowgroups:
                continue
            pn_to_aggregators.setdefault((process, node), []).append(flowgroup)
    overlapping = {arc: ", ".join(sorted(fgs)) for arc, fgs in pn_to_aggregators.items() if len(fgs) >= 2}
    if overlapping:
        run_warnings.warn_grouped("W-0003", list(overlapping),
                                  details={arc: f"in flowGroups {fgs}" for arc, fgs in overlapping.items()})


def validate_connection_node_memberships(db, logger: logging.Logger) -> None:
    """Warn when a ``connection`` entity has no ``connection__node__node``
    relationship defining its two endpoints.

    A connection's purpose is to transfer between two nodes; without a
    ``connection__node__node`` member it carries no source/sink rows, never
    enters ``process_source_sink``, and contributes nothing to any node
    balance.  If it nonetheless has an ``invest_method`` it still becomes a
    (degenerate, always-zero) investment variable in the LP, surfacing as a
    ``v_invest`` column the output post-processor has to tolerate (see
    ``read_parameters._entity_universe``).  ``db`` here is already
    scenario-filtered, so this fires either because the connection was
    never wired to its nodes, or because one of its endpoint nodes is not
    active in the current scenario (so the ``connection__node__node`` row
    is filtered out while the connection itself survives).  We cannot tell
    the two apart from the filtered set — the connection→node mapping
    lived only in the now-absent ``connection__node__node`` row — so the
    warning names both possibilities and tells the user to check the data.

    Only a warning is emitted: the solve proceeds, treating the connection
    as a no-op.
    """
    connected: set[str] = set()
    for ent in db.find_entities(entity_class_name="connection__node__node"):
        byname = ent["entity_byname"]
        if byname:
            connected.add(byname[0])
    for ent in db.find_entities(entity_class_name="connection"):
        byname = ent["entity_byname"]
        if not byname:
            continue
        name = byname[0]
        if name not in connected:
            run_warnings.warn("W-0219", name)


def validate_connection_nodes(db) -> None:
    """:class:`FlexToolConfigError` listing every connection with more than one ``connection__node__node`` row in the
    scenario (``db``: the names as stored), and every ``connection__node`` whose node is not a node of its connection.
    A connection transfers between two nodes (``connections.md``); a second pair made it a forked process the model
    has no method for, left out of the methods without an error.  A ``connection__node`` holds the connection's flow
    coefficients in user constraints (``constraint_flow_coeff``) at that node; at another node the connection has no
    flow, so the coefficient was dropped without a word.  A connection without any pair in the scenario is W-0219's
    (:func:`validate_connection_node_memberships`)."""
    pairs: dict[str, list[tuple[str, str]]] = {}
    for ent in db.find_entities(entity_class_name="connection__node__node"):
        conn, n1, n2 = tuple(ent["entity_byname"])[:3]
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
                   for conn, node in (tuple(ent["entity_byname"])[:2]
                                      for ent in db.find_entities(entity_class_name="connection__node"))
                   if conn in pairs and not any(node in pair for pair in pairs[conn]))
    if stray:
        errors.append("Connection flow links at a node the connection does not connect (their constraint_flow_coeff "
                      "would be left out of the model):\n  " + "\n  ".join(stray))
    if errors:
        raise FlexToolConfigError("\n".join(errors))


def _node_flow_sides(db) -> tuple[set[str], set[str]]:
    """``(supplied, drained)``: the nodes a unit / connection of the scenario can bring energy into, and take
    energy out of (``db`` scenario-filtered).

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
    anti_energy = {pv["entity_byname"][0] for pv in _pv_rows(db, "unit", "existing")
                   if pv["type"] is not None and _has_hit(pv, lambda v: v < 0.0)}
    for cls, side in (("unit__outputNode", supplied), ("unit__inputNode", drained)):
        for ent in db.find_entities(entity_class_name=cls):
            byname = ent["entity_byname"]
            if byname and len(byname) >= 2:
                side.add(byname[1])
                if byname[0] in anti_energy:
                    supplied.add(byname[1])
                    drained.add(byname[1])
    default_transfer = str(parameter_definition_default(db, "connection", "transfer_method") or "regular")
    transfer = {k[0]: v for k, v in _str_values(db, "connection", "transfer_method").items()}
    group_methods = {k[0]: v for k, v in _str_values(db, "group", "transfer_method").items()
                     if v != "use_connection_transfer_methods"}
    group_nodes: dict[str, set[str]] = {}
    if group_methods:
        for ent in db.find_entities(entity_class_name="group__node"):
            byname = ent["entity_byname"]
            if byname and len(byname) >= 2 and byname[0] in group_methods:
                group_nodes.setdefault(byname[0], set()).add(byname[1])
    for ent in db.find_entities(entity_class_name="connection__node__node"):
        byname = ent["entity_byname"]
        if not byname or len(byname) < 3:
            continue
        conn, source, sink = byname[0], byname[1], byname[2]
        overrides = {m for g, m in group_methods.items() if {source, sink} <= group_nodes.get(g, set())}
        method = (overrides.pop() if len(overrides) == 1 else "regular") if overrides else transfer.get(
            conn, default_transfer)
        if method == "unidirectional":
            drained.add(source)
            supplied.add(sink)
        else:
            supplied.update((source, sink))
            drained.update((source, sink))
    return supplied, drained


def warn_node_connections(db) -> None:
    """Warn about a node whose balance has nothing to work with (#276).  ``db`` is scenario-filtered; called once
    per run from ``input_derivation.run``; coded warnings W-0300..W-0303 (:mod:`flextool.run_warnings`).  ``commodity`` nodes have no
    balance and are skipped.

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
    default_type = str(parameter_definition_default(db, "node", "node_type") or "balance")
    node_types = {k[0]: v for k, v in _str_values(db, "node", "node_type").items()}
    default_method = str(parameter_definition_default(db, "node", "inflow_method") or "use_original")
    methods = {k[0]: v for k, v in _str_values(db, "node", "inflow_method").items()}
    inflow_alt: dict[str, str] = {}
    inflow_in: set[str] = set()   # a positive inflow somewhere: the inflow supplies the node
    inflow_out: set[str] = set()  # a negative inflow somewhere: the inflow drains the node
    for pv in _pv_rows(db, "node", "inflow"):
        if pv["type"] is None:
            continue
        name = pv["entity_byname"][0]
        if methods.get(name, default_method) == "no_inflow":
            continue
        numbers = _raw_numbers(pv["value"], pv["type"])
        if _has_hit(pv, lambda v: v > 0.0, numbers):
            inflow_in.add(name)
            inflow_alt.setdefault(name, pv["alternative_name"])
        if _has_hit(pv, lambda v: v < 0.0, numbers):
            inflow_out.add(name)
            inflow_alt.setdefault(name, pv["alternative_name"])
    for (name, *_rest), method in _str_values(db, "node", "energy_margin_method").items():
        if method == "inflow_adder":
            inflow_out.add(name)
    supplied, drained = _node_flow_sides(db)
    for node in sorted(_entity_names(db, "node")):
        node_type = node_types.get(node, default_type)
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
        elif node not in drained and node not in inflow_out:
            run_warnings.warn("W-0303", node, details={node: f"node_type {node_type}"})


#: Group parameters that limit the capacity of the group's members as one sum (invest, retire, cumulative).
_GROUP_CAPACITY_LIMITS: tuple[str, ...] = (
    "invest_max_period", "invest_max_total", "invest_min_period", "invest_min_total",
    "retire_max_period", "retire_max_total", "retire_min_period", "retire_min_total",
    "cumulative_max_capacity", "cumulative_min_capacity",
)


def node_units_of_measure(db) -> dict[str, str]:
    """``{node: amount unit}`` of the nodes with a non-default ``unit_of_measure`` (``db`` scenario-filtered).
    Empty on a database without the definition (every node is MWh)."""
    return uom.node_units_from_rows((k[0], v) for k, v in _str_values(db, "node", "unit_of_measure").items())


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


def _unit_capacity_nodes(db) -> dict[str, list[str]]:
    """``{unit: [capacity-side nodes]}``: the output nodes whose ``conversion_flow_coeff`` is not 0 everywhere
    (a 0 output is not in the capacity constraints), else the input nodes."""
    outputs = _arcs(db, "unit__outputNode")
    inputs = _arcs(db, "unit__inputNode")
    coeffs = _arc_values(db, "unit__outputNode", "conversion_flow_coeff")
    out: dict[str, list[str]] = {}
    for unit in sorted(set(outputs) | set(inputs)):
        capped = [n for n in outputs.get(unit, []) if any(v != 0.0 for v in coeffs.get((unit, n), [1.0]))]
        out[unit] = capped or outputs.get(unit, []) or inputs.get(unit, [])
    return out


def validate_units_of_measure(db, logger: logging.Logger) -> None:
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
    (``MW + MW_th`` or ``MW; MW_th``).  ``db`` is scenario-filtered; a database without the definition gives no
    warning (every node is MWh).
    """
    node_units = node_units_of_measure(db)
    # A built-in storage's internal state node carries a unit (the projection's): its storage's row is checked and
    # named instead.
    own_units = {(cls, tuple(pv["entity_byname"])[0]): str(pv["parsed_value"])
                 for cls in ("node", "storage") for pv in _pv_rows(db, cls, "unit_of_measure")
                 if pv["type"] is not None and not is_projected(pv)}
    for (_cls, name), value in sorted(own_units.items(), key=lambda kv: kv[0][1]):
        if uom.looks_like_rate(value):
            run_warnings.warn("W-0305", name, details={name: (
                f"unit_of_measure '{value}': flows would be labelled '{uom.rate_of(uom.normalise(value))}'; "
                f"set '{uom.amount_of_rate(value)}'")})
    if not node_units:
        return

    def mixed(nodes) -> bool:
        return uom.units_of(nodes, node_units) == uom.MIXED_UOM

    for ent in sorted(db.find_entities(entity_class_name="connection__node__node"),
                      key=lambda e: tuple(e["entity_byname"])):
        conn, *ends = ent["entity_byname"]
        if mixed(ends):
            run_warnings.warn("W-0221", conn, details={conn: _nodes_by_unit(ends, node_units)})

    commodity_nodes: dict[str, list[str]] = {}
    for ent in db.find_entities(entity_class_name="commodity__node"):
        commodity_nodes.setdefault(ent["entity_byname"][0], []).append(ent["entity_byname"][1])
    for commodity, nodes in sorted(commodity_nodes.items()):
        if mixed(nodes):
            run_warnings.warn("W-0401", commodity, details={commodity: _nodes_by_unit(sorted(nodes), node_units)})

    group_nodes: dict[str, list[str]] = {}
    for ent in db.find_entities(entity_class_name="group__node"):
        group_nodes.setdefault(ent["entity_byname"][0], []).append(ent["entity_byname"][1])
    power_groups: dict[str, list[str]] = {}
    for ent in db.find_entities(entity_class_name="reserve__upDown__group"):
        power_groups.setdefault(ent["entity_byname"][2], []).append("reserves")
    for flag, on, feature in (("has_inertia", {"yes"}, "inertia"),
                              ("has_non_synchronous", {"yes"}, "the non-synchronous limit"),
                              ("capacity_margin_method", {"absolute", "relative_of_peak_demand"}, "the capacity margin")):
        for value in sorted(on):
            for name in _entities_with_value(db, "group", flag, value):
                power_groups.setdefault(name, []).append(feature)
    unit_capacity = _unit_capacity_nodes(db)
    member_capacity: dict[str, list[tuple[str, str]]] = {}
    for cls in ("group__unit", "group__connection"):
        for ent in db.find_entities(entity_class_name=cls):
            member_capacity.setdefault(ent["entity_byname"][0], []).append((cls[7:], ent["entity_byname"][1]))
    connection_ends = {ent["entity_byname"][0]: list(ent["entity_byname"][1:])
                       for ent in db.find_entities(entity_class_name="connection__node__node")}
    default_node_type = str(parameter_definition_default(db, "node", "node_type") or "balance")
    node_types = {k[0]: v for k, v in _str_values(db, "node", "node_type").items()}
    limited = {pv["entity_byname"][0] for limit in _GROUP_CAPACITY_LIMITS
               for pv in db.find_parameter_values(entity_class_name="group", parameter_definition_name=limit)
               if pv["type"] is not None}
    # The storages in investment limits (group__storage; the storage view's group__storage_node holds the node of
    # each), each counted in its own unit: its unit_of_measure, else its state node's (its node's).
    state_of = {ent["entity_byname"][0]: ent["entity_byname"][1]
                for ent in db.find_entities(entity_class_name="storage__state_node")}
    storage_units = {name: uom.normalise(value) for (cls, name), value in own_units.items() if cls == "storage"}
    storage_members: dict[str, set[str]] = {}
    for ent in db.find_entities(entity_class_name="group__storage"):
        storage_members.setdefault(ent["entity_byname"][0], set()).add(ent["entity_byname"][1])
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
            storages = sorted(st for st in storage_members.get(g, set()) if st in state_of)
            counted = {state_of[st] for st in storages}
            for n in sorted(set(nodes) - counted):
                if node_types.get(n, default_node_type) == "storage":  # only storage nodes have capacity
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
        for ent in db.find_entities(entity_class_name=cls):
            nodes = flow_group_nodes.setdefault(ent["entity_byname"][0], [])
            if ent["entity_byname"][2] not in nodes:
                nodes.append(ent["entity_byname"][2])
    for g, nodes in sorted(flow_group_nodes.items()):
        if mixed(nodes):
            run_warnings.warn("W-0108", g, details={g: _nodes_by_unit(sorted(nodes), node_units)})


def validate_connection_delay(db, logger: logging.Logger) -> None:
    """Warn once per connection that has a non-zero ``delay``.

    Connection delay is not implemented: no connection term shifts the
    flow in time (the delayed input term exists only in the indirect
    conversion of units).  The delay is therefore ignored everywhere
    (``_specs`` delay tables, ``_process_method`` and the engine readers
    read ``unit.delay`` only), so the connection is modelled exactly as
    without a delay.  Before, the delay still marked the connection
    delayed, which dropped its efficiency losses and made a ``regular``
    connection one-way.  ``db`` is scenario-filtered; a delay of 0 (or a
    map of zeros) changes nothing and is not reported.
    """
    for pv in db.find_parameter_values(
        entity_class_name="connection", parameter_definition_name="delay",
    ):
        if pv["type"] is None:
            continue
        if not any(v != 0.0 for v in _numeric_values(pv["parsed_value"])):
            continue
        run_warnings.warn("W-0220", pv["entity_byname"][0])


def validate_connection_startup(db, provider) -> None:
    """Raise when a connection in a ``dc_power_flow_with_angles`` group has a ``startup_method``.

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
    hit = sorted(
        pv["entity_byname"][0]
        for pv in db.find_parameter_values(entity_class_name="connection",
                                           parameter_definition_name="startup_method")
        if pv["type"] is not None and str(pv["parsed_value"]) != "no_startup" and pv["entity_byname"][0] in dc)
    if hit:
        raise FlexToolConfigError(DC_ONLINE_MESSAGE.format(names=", ".join(hit)))


def validate_group_increase_reserve_ratio(db, logger: logging.Logger) -> None:
    """Warn once per reserve group with an ``increase_reserve_ratio`` but no ``reserve_method`` value.

    The group ratio adds the demand of the group's nodes to the dynamic requirement only
    (``model._reserve.group_demand_requirement``); with any other method it is ignored.  A ``reserve_method`` set
    explicitly is a choice and is not reported; without one (the ratio's switch forgotten) the run warns.
    ``db`` is scenario-filtered; a ratio of 0 changes nothing and is not reported.
    """

    methods = {
        tuple(pv["entity_byname"]): pv["parsed_value"]
        for pv in db.find_parameter_values(
            entity_class_name="reserve__upDown__group", parameter_definition_name="reserve_method",
        )
        if pv["type"] is not None
    }
    for pv in db.find_parameter_values(
        entity_class_name="reserve__upDown__group", parameter_definition_name="increase_reserve_ratio",
    ):
        if pv["type"] is None:
            continue
        if not any(v != 0.0 for v in _numeric_values(pv["parsed_value"])):
            continue
        key = tuple(pv["entity_byname"])
        if key in methods:
            continue    # an explicit reserve_method: a choice
        run_warnings.warn("W-0109", key, details={key: "reserve_method is not set"})


def validate_reserve_links_without_max_share(db) -> None:
    """Warn once per active reserve link (unit, connection or storage) without a ``max_share``: it holds no reserve
    (``model._reserve``: the ``reserve_process_*`` rows cap it at 0).  ``db`` is scenario-filtered; an explicit 0 is
    a deliberate input and is not reported."""
    missing: list[tuple] = []
    for cls in ("reserve__upDown__unit__node", "reserve__upDown__connection__node",
                "reserve__upDown__storage"):
        given = {tuple(pv["entity_byname"]) for pv in db.find_parameter_values(
            entity_class_name=cls, parameter_definition_name="max_share") if pv["type"] is not None}
        for ent in db.find_entities(entity_class_name=cls):
            key = tuple(ent["entity_byname"])
            if key not in given:
                missing.append(key)
    run_warnings.warn_grouped("W-0110", sorted(missing))


def validate_reserve_links_on_fixed_profiles(db) -> None:
    """Warn once per active reserve link with a ``max_share`` above 0 whose flow has a *fixed* profile without a fee: a fixed
    flow has no headroom, so the link holds no reserve (``model.core._profiles``).  A profile on the only energy input of a
    unit ties its outputs too, and with one output the output ties the input (not with a ``delay``); a storage has two flows,
    unless it only charges or only discharges.  ``db`` is scenario-filtered; the links that the storage view makes of a storage's are not the user's."""
    def fixed(cls: str) -> "dict[tuple, set[str]]":
        """``{the link without its profile: the profile_targets}`` of the fixed links of *cls* without a fee."""
        fees = {tuple(pv["entity_byname"]) for side in ("fee_above", "fee_below")
                for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=side)
                if pv["type"] is not None and pv["parsed_value"] != float("inf")}
        targets = _str_values(db, cls, "profile_target") if cls == "storage__profile" else {}
        out: dict[tuple, set[str]] = {}
        for link, method in _str_values(db, cls, "profile_method").items():
            if method == "fixed" and link not in fees:
                out.setdefault(link[:-1], set()).add(targets.get(link, "state"))
        return out

    units, connections, storages = (fixed(c) for c in ("unit__node__profile", "connection__profile", "storage__profile"))
    if not (units or connections or storages):
        return
    inputs, outputs = _arcs(db, "unit__inputNode"), _arcs(db, "unit__outputNode")
    delayed = _explicit_values(db, "unit", "delay")
    no_energy = {arc for arc, values in _arc_values(db, "unit__inputNode", "conversion_flow_coeff").items() if not any(values)}
    one_way = {(s,): {"charge_only": {"charge"}, "discharge_only": {"discharge"}}.get(m, {"charge", "discharge"})
               for s, (m, _default) in _effective_values(db, "storage", "storage_method").items()}

    def held(cls: str, link: tuple) -> bool:
        if cls == "reserve__upDown__connection__node":
            return (link[2],) in connections
        if cls == "reserve__upDown__storage":
            return one_way.get((link[2],), {"charge", "discharge"}) <= storages.get((link[2],), set())
        unit, node = link[2:]
        fuels, products = [n for n in inputs.get(unit, ()) if (unit, n) not in no_energy], outputs.get(unit, [])
        ties = [node]
        if len(fuels) == 1 and unit not in delayed:
            ties += fuels if node in products else products if len(products) == 1 else []
        return any((unit, n) in units for n in ties)

    dead = [link for cls in ("reserve__upDown__unit__node", "reserve__upDown__connection__node", "reserve__upDown__storage")
            for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name="max_share")
            if pv["type"] is not None and pv["parsed_value"] and not is_projected(pv)
            and held(cls, link := tuple(pv["entity_byname"]))]
    run_warnings.warn_grouped("W-0113", sorted(dead))
