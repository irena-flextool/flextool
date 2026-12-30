"""DC power flow input-derivation — BFS reference-node + susceptance.

Reads the run's :class:`~flextool.input_data.InputData`, performs the
reference-node selection + susceptance computation, and emits five
canonical frames into the :class:`FlexDataProvider`:

* ``input/node_dc_power_flow``        single-column ``node``
* ``input/connection_dc_power_flow``  single-column ``process``
* ``input/node_reference_angle``      single-column ``node``
* ``input/node_reference_order``      ``node, order``
* ``input/p_connection_susceptance``  ``process, p_connection_susceptance``

It returns the ct_method overrides (connection_name → overridden ct_method, for the group-level
``transfer_method`` mechanism that DC PF activates), which the caller passes to
:func:`flextool.input_derivation._process_method.derive_process_method`.

This module replaces the on-disk emission and the
``input_writer._write_dc_power_flow_data`` call site.  No CSV touches
disk here; the cascade consumer (:mod:`flextool.engine.model._dc_power_flow`)
reads the frames from the Provider.

See ``specs/step_2_5_audit.md`` Section 7 item 9 for the migration
plan and Section 1 for the input/output contract.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import polars as pl

from flextool import run_warnings

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._line_graph import network_of
from flextool.engine.preprocess.params._existing import INVEST_NOT_ALLOWED
from flextool.input_derivation._n_1_security import DcNetworkInput, derive_n_1_security
from flextool.input_derivation._validators._common import by_name, linked, numbers_of
from flextool.input_derivation._validators._whole_units import validate_one_new_unit, whole_unit_entities
from flextool.input_derivation._validators._time_facts import TimeFacts

if TYPE_CHECKING:
    from flextool.input_data import InputData


#: The ``group.transfer_method`` choices with the DC power flow.
DC_POWER_FLOW_METHODS: tuple[str, ...] = ("dc_power_flow_n_0", "dc_power_flow_n_1")


def group_override_conflicts(override_sources: "dict[str, dict[str, str]]") -> "dict[str, dict[str, str]]":
    """The connections whose matching groups set different ``transfer_method`` overrides
    (``{connection: {group: method}}`` of the input, restricted to the conflicting connections)."""
    return {c: g for c, g in sorted(override_sources.items()) if len(set(g.values())) > 1}


def conflicting_overrides_message(conflicts: "dict[str, dict[str, str]]") -> str:
    """The error for connections with conflicting group ``transfer_method`` overrides."""
    parts = [f"{c} ({', '.join(f'{g}: {m}' for g, m in sorted(gm.items()))})" for c, gm in conflicts.items()]
    return ("Connection(s) with both endpoints in several groups that set different transfer_method overrides: "
            + "; ".join(parts) + ".  A connection can take its transfer_method from one group only: set the same "
            "transfer_method on these groups, or use_connection_transfer_methods on all but one of them.")


def derive_dc_power_flow(
    data: InputData,
    facts: TimeFacts,
    provider,
    logger: logging.Logger,
    backend,
) -> dict[str, str]:
    """Run the DC power flow derivation.

    Parameters
    ----------
    data : InputData
        The run's input with its storages and without the hidden start-up arcs.
    facts : TimeFacts
        The time facts of the run's input (the periods in which a solve invests).
    provider : FlexDataProvider
        The cascade-input Provider; receives the output frames.
    logger : logging.Logger
        Routed to the same logger as the legacy helper (DC PF warnings
        about missing reactance, zero existing capacity, and the
        auto-selected reference-node info messages).
    backend : SpineDBBackend
        The opened backend, for :func:`derive_n_1_security`.

    Returns
    -------
    dict[str, str]
        ``ct_method_overrides`` — connection_name → overridden
        ct_method, passed by the caller to
        :func:`flextool.input_derivation._process_method.derive_process_method`.

    Emits to the Provider via ``provider.put(key, frame)``.  The
    output frames use the canonical CSV column headers as their
    polars columns so downstream byte-parity is preserved when the
    Provider is snapshotted to disk.
    """
    ct_method_overrides: dict[str, str] = {}

    group_transfer_methods = {group: str(method) for group, method in by_name(data, "group", "transfer_method").items()}
    group_nodes = {group: set(nodes) for group, nodes in linked(data, "group__node").items()}

    # --- connection -> its (node1, node2) pairs from connection__node__node (every row: a group matches a
    # connection when one of its pairs has both nodes in the group) ---
    connection_endpoints: dict[str, list[tuple[str, str]]] = {}
    for conn_name, node1, node2 in data.entities("connection__node__node"):
        connection_endpoints.setdefault(conn_name, []).append((node1, node2))

    is_dc_connections = {c for c, value in by_name(data, "connection", "is_DC").items() if str(value) == "yes"}

    # --- Apply group transfer_method overrides for ALL groups ---
    dc_pf_groups: list[str] = []
    override_sources: dict[str, dict[str, str]] = {}  # connection -> {group: method}
    for group_name, method in group_transfer_methods.items():
        if method == "use_connection_transfer_methods":
            continue
        nodes_in_group = group_nodes.get(group_name, set())
        if not nodes_in_group:
            continue

        is_dc_pf = method in DC_POWER_FLOW_METHODS
        if is_dc_pf:
            dc_pf_groups.append(group_name)

        # Find connections where BOTH endpoints are in the group's node set
        for conn_name, pairs in connection_endpoints.items():
            if any(n1 in nodes_in_group and n2 in nodes_in_group for n1, n2 in pairs):
                # For DC power flow: exclude is_DC=yes connections
                if is_dc_pf and conn_name in is_dc_connections:
                    continue
                override_sources.setdefault(conn_name, {})[group_name] = method
                if is_dc_pf:
                    # DC PF connections use no_losses_no_variable_cost internally
                    ct_method_overrides[conn_name] = "no_losses_no_variable_cost"
                else:
                    ct_method_overrides[conn_name] = method

    conflicts = group_override_conflicts(override_sources)
    if conflicts:
        raise FlexToolConfigError(conflicting_overrides_message(conflicts))

    # --- DC power flow specific processing ---
    dc_pf_nodes: set[str] = set()
    dc_pf_connections: set[str] = set()
    susceptance_map: dict[str, float] = {}
    no_reactance: dict[str, str] = {}  # line -> what is wrong
    line_base_mva: dict[str, dict[str, float]] = {}  # line -> {group: its base_MVA}
    explicit_refs: dict[str, str] = {}  # group -> its reference_node (a member)
    outside_refs: dict[str, str] = {}   # group -> a reference_node that is not one of its members

    group_ref_nodes = {group: str(node) for group, node in by_name(data, "group", "reference_node").items()}
    group_base_mva = by_name(data, "group", "base_MVA")
    reactances = by_name(data, "connection", "reactance")

    for group_name in dc_pf_groups:
        nodes_in_group = group_nodes.get(group_name, set())
        dc_pf_nodes.update(nodes_in_group)

        # Collect DC PF connections for this group
        group_dc_connections: set[str] = set()
        for conn_name, pairs in connection_endpoints.items():
            if any(n1 in nodes_in_group and n2 in nodes_in_group for n1, n2 in pairs):
                if conn_name not in is_dc_connections:
                    group_dc_connections.add(conn_name)
        dc_pf_connections.update(group_dc_connections)

        # --- Explicit reference node (the network's reference: :func:`_network_references`) ---
        ref_node = group_ref_nodes.get(group_name)
        if ref_node is not None:
            if ref_node in nodes_in_group:
                explicit_refs[group_name] = ref_node
            else:
                outside_refs[group_name] = ref_node

        # --- Susceptance computation ---
        base_mva = float(group_base_mva.get(group_name, 100.0))

        # Compute susceptance (accumulated across groups); a line without a positive reactance is an input error
        for conn_name in group_dc_connections:
            reactance = float(reactances[conn_name]) if conn_name in reactances else None
            if reactance is None:
                no_reactance[conn_name] = "no reactance"
            elif reactance <= 0.0:
                no_reactance[conn_name] = f"reactance {reactance:g}"
            else:
                susceptance_map[conn_name] = base_mva / reactance
            line_base_mva.setdefault(conn_name, {})[group_name] = base_mva

    errors: list[str] = []
    if outside_refs:
        errors.append(
            "The reference_node of a DC power-flow group must be one of its member nodes: "
            + ", ".join(f"group '{g}' has reference_node '{n}'" for g, n in sorted(outside_refs.items()))
            + ".  Choose a member node (group__node) of the group, or leave reference_node out (FlexTool then "
            "picks one).")
    if no_reactance:
        errors.append(
            "AC lines (modelled with the DC power flow) need a reactance above 0 (their susceptance is base_MVA / "
            "reactance): " + ", ".join(f"'{c}' ({why})" for c, why in sorted(no_reactance.items()))
            + ".  Give these connections a positive reactance, or take their nodes out of the group.")
    mixed_base = {c: g for c, g in sorted(line_base_mva.items()) if len(set(g.values())) > 1}
    if mixed_base:
        errors.append(
            "AC lines in several DC power-flow groups with different base_MVA (their susceptance is "
            "base_MVA / reactance): " + "; ".join(
                f"'{c}' (" + ", ".join(f"{g}: {v:g}" for g, v in sorted(gm.items())) + ")"
                for c, gm in mixed_base.items())
            + ".  Give these groups the same base_MVA.")
    if errors:
        raise FlexToolConfigError("\n\n".join(errors))

    # A line that has no capacity and that no solve can build is in no network; one that a solve can build is in it.
    with_existing, buildable = _lines_with_capacity(data, dc_pf_connections)
    whole = dc_pf_connections.intersection(whole_unit_entities(data, "connection"))
    validate_one_new_unit(data, facts, "connection", (whole & buildable) - with_existing)
    # In whole units a line that is not built is not in the network either (preprocess/flex_data/_dc_network.py).
    for conn_name in sorted(dc_pf_connections - with_existing - (whole & buildable)):
        run_warnings.warn("W-0405", conn_name, details={
            conn_name: "a solve can build it" if conn_name in buildable else "no solve can build it"})
    capacities = _node_capacities(data, dc_pf_nodes)
    reference_nodes = _network_references(dc_pf_nodes, with_existing | buildable, connection_endpoints, group_nodes,
                                          dc_pf_groups, explicit_refs, capacities)

    links_with_capacity = set().union(*_lines_with_capacity(data, is_dc_connections))
    derive_n_1_security(backend, provider, DcNetworkInput(
        n_1_groups=[g for g in dc_pf_groups if group_transfer_methods[g] == "dc_power_flow_n_1"],
        group_nodes=group_nodes, endpoints=connection_endpoints, lines=dc_pf_connections, dc_links=is_dc_connections,
        with_capacity=with_existing | buildable | links_with_capacity))

    # --- Build canonical frames and place them on the Provider ---
    # node_dc_power_flow — single-column ``node``, sorted (matches the
    # legacy CSV emission order).
    node_dc_frame = pl.DataFrame(
        {"node": sorted(dc_pf_nodes)},
        schema={"node": pl.Utf8},
    )
    provider.put("input/node_dc_power_flow", node_dc_frame)

    # connection_dc_power_flow — single-column ``process``, sorted.
    # Note: the canonical CSV column is ``process`` (matches the
    # ``connection_dc_power_flow`` set declaration).
    conn_dc_frame = pl.DataFrame(
        {"process": sorted(dc_pf_connections)},
        schema={"process": pl.Utf8},
    )
    provider.put("input/connection_dc_power_flow", conn_dc_frame)

    # node_reference_angle — single-column ``node``, one per connected network, in the order of each network's
    # first node by name.
    ref_angle_frame = pl.DataFrame(
        {"node": list(reference_nodes)},
        schema={"node": pl.Utf8},
    )
    provider.put("input/node_reference_angle", ref_angle_frame)

    # node_reference_order — ``node, order``: which node is the reference of a network that has none of the above,
    # when the lines of a period leave a part of the network on its own (``preprocess/flex_data/_dc_network.py``).
    by_capacity = sorted(dc_pf_nodes, key=lambda n: (-capacities.get(n, 0.0), n))
    provider.put("input/node_reference_order", pl.DataFrame(
        {"node": by_capacity, "order": list(range(len(by_capacity)))}, schema={"node": pl.Utf8, "order": pl.Int64}))

    # Before, any is_DC connection replaced these lines and the reference node of a DC power-flow model.
    if dc_pf_nodes and is_dc_connections:
        from flextool.engine import _behaviour_changes
        _behaviour_changes.notice("dc_power_flow_lines_beside_dc_links", "groups", sorted(dc_pf_groups))

    # p_connection_susceptance — two columns ``process,
    # p_connection_susceptance``, sorted by process.  The legacy
    # ``open(..., "w").write(f"{conn},{susceptance_map[conn]}\n")`` emits
    # float values as their Python str repr; preserve byte-parity by
    # casting to Utf8 with the same str() coercion (avoids polars'
    # default float-formatting which adds a trailing decimal).
    sorted_conns = sorted(susceptance_map.keys())
    susceptance_frame = pl.DataFrame(
        {
            "process": sorted_conns,
            "p_connection_susceptance": [
                str(susceptance_map[c]) for c in sorted_conns
            ],
        },
        schema={
            "process": pl.Utf8,
            "p_connection_susceptance": pl.Utf8,
        },
    )
    provider.put("input/p_connection_susceptance", susceptance_frame)

    return ct_method_overrides


def _node_capacities(data: InputData, nodes: set[str]) -> dict[str, float]:
    """Existing capacity of *nodes*: existing × virtual_unitsize when that is above 0 (existing is then the number
    of units), else existing (a virtual_unitsize of 0 or below is ignored)."""
    unit_sizes = {node: float(size) for node, size in by_name(data, "node", "virtual_unitsize").items()
                  if isinstance(size, (int, float)) and size > 0.0}
    return {node: float(existing) * unit_sizes.get(node, 1.0) for node, existing in by_name(data, "node", "existing").items()
            if node in nodes and isinstance(existing, (int, float))}


def _lines_with_capacity(data: InputData, lines: set[str]) -> tuple[set[str], set[str]]:
    """``(with existing capacity, buildable)`` of the DC power-flow *lines* (or ``is_DC`` links): an ``existing`` above 0
    (a constant, or in some period), and an ``invest_method`` that allows investment."""
    existing = {line for (line,), numbers in numbers_of(data.values("connection", "existing")).items()
                if any(number > 0.0 for number in numbers)}
    buildable = {line for line, method in by_name(data, "connection", "invest_method").items()
                 if str(method) not in INVEST_NOT_ALLOWED}
    return existing & lines, buildable & lines


def _network_references(nodes: set[str], lines: set[str], connection_endpoints: dict[str, list[tuple[str, str]]],
                        group_nodes: dict[str, set[str]], dc_pf_groups: list[str], explicit_refs: dict[str, str],
                        capacities: dict[str, float]) -> list[str]:
    """One reference node (voltage angle 0) per connected network of the DC power-flow ``nodes`` and ``lines``:
    groups that share a node are one network (a second reference would fix the angle difference of two nodes of
    one network at 0).  The network's reference is the ``reference_node`` of a group in it (``explicit_refs``,
    members only); two groups naming different nodes in one network is an error.  Without one, the node with the
    largest existing capacity (then the first by name), with note W-0403 naming the network's groups.  In the order
    of each network's first node by name."""
    members: dict[str, set[str]] = {}
    for node, network in network_of(nodes, [ends for line in lines for ends in connection_endpoints[line]]).items():
        members.setdefault(network, set()).add(node)
    references: list[str] = []
    conflicts: list[str] = []
    for _first, component in sorted(members.items()):
        groups = sorted(g for g in dc_pf_groups if group_nodes.get(g, set()) & component)
        named = {g: explicit_refs[g] for g in groups if g in explicit_refs and explicit_refs[g] in component}
        if len(set(named.values())) > 1:
            conflicts.append(", ".join(f"group '{g}' names '{n}'" for g, n in named.items()))
            continue
        if named:
            references.append(next(iter(named.values())))
            continue
        best = min(component, key=lambda n: (-capacities.get(n, 0.0), n))
        references.append(best)
        label = ", ".join(groups)
        run_warnings.note("W-0403", [(label, best)],
                          details={(label, best): f"existing capacity {capacities.get(best, 0.0):.1f}"})
    if conflicts:
        raise FlexToolConfigError(
            "DC power-flow groups that share nodes form one network, which has one reference node, but these "
            "groups name different reference_node values in one network: " + "; ".join(conflicts)
            + ".  Name the same reference_node in these groups, or remove it from all but one.")
    return references


__all__ = ["derive_dc_power_flow"]
