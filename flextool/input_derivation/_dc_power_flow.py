"""DC power flow input-derivation — BFS reference-node + susceptance.

Reads raw input through
:class:`flextool.spinedb_backend.SpineDBBackend`, performs the
BFS reference-node selection + susceptance computation, and emits four
canonical frames into the :class:`FlexDataProvider`:

* ``input/node_dc_power_flow``        single-column ``node``
* ``input/connection_dc_power_flow``  single-column ``process``
* ``input/node_reference_angle``      single-column ``node``
* ``input/p_connection_susceptance``  ``process, p_connection_susceptance``

Plus a small carrier under ``derived/ct_method_overrides`` consumed by
the next derivation (:mod:`flextool.input_derivation._process_method`,
Phase C) — maps connection_name → overridden ct_method (necessary for
the group-level ``transfer_method`` mechanism that DC PF activates).

This module replaces the on-disk emission and the
``input_writer._write_dc_power_flow_data`` call site.  No CSV touches
disk here; the cascade consumer (:mod:`flextool.engine.model._dc_power_flow`)
reads the four frames from the Provider.

See ``specs/step_2_5_audit.md`` Section 7 item 9 for the migration
plan and Section 1 for the input/output contract.
"""
from __future__ import annotations

import logging

import polars as pl

from flextool import run_warnings

from flextool.engine.input._solve_state import FlexToolConfigError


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
    backend,
    provider,
    logger: logging.Logger,
) -> dict[str, str]:
    """Run the DC power flow derivation.

    Parameters
    ----------
    backend : SpineDBBackend
        The opened backend.  Used for raw EAV reads via
        :meth:`SpineDBBackend.find_entities` and
        :meth:`SpineDBBackend.find_parameter_values`.
    provider : FlexDataProvider
        The cascade-input Provider; receives the four output frames
        plus the ``derived/ct_method_overrides`` carrier.
    logger : logging.Logger
        Routed to the same logger as the legacy helper (DC PF warnings
        about missing reactance, zero existing capacity, and the
        auto-selected reference-node info messages).

    Returns
    -------
    dict[str, str]
        ``ct_method_overrides`` — connection_name → overridden
        ct_method.  Returned for the immediate-caller orchestration
        convenience (``write_input`` passes it to
        :func:`_write_process_method` today), but the canonical
        cross-derivation channel is the Provider's
        ``derived/ct_method_overrides`` key.

    Reads via ``backend.find_entities`` / ``backend.find_parameter_values``
    and emits to the Provider via ``provider.put(key, frame)``.  The
    four output frames use the canonical CSV column headers as their
    polars columns so downstream byte-parity is preserved when the
    Provider is snapshotted to disk.
    """
    ct_method_overrides: dict[str, str] = {}

    # --- Read group transfer_method parameters ---
    group_transfer_methods: dict[str, str] = {}
    for pv in backend.find_parameter_values(
        entity_class_name="group",
        parameter_definition_name="transfer_method",
    ):
        if pv["type"] is None:
            continue
        group_name = pv["entity_byname"][0]
        group_transfer_methods[group_name] = str(pv["parsed_value"])

    # --- Build group -> member_nodes mapping ---
    group_nodes: dict[str, set[str]] = {}
    for entity in backend.find_entities(entity_class_name="group__node"):
        group_name = entity["entity_byname"][0]
        node_name = entity["entity_byname"][1]
        group_nodes.setdefault(group_name, set()).add(node_name)

    # --- Build connection -> (node1, node2) mapping from connection__node__node ---
    connection_endpoints: dict[str, tuple[str, str]] = {}
    for entity in backend.find_entities(entity_class_name="connection__node__node"):
        conn_name = entity["entity_byname"][0]
        node1 = entity["entity_byname"][1]
        node2 = entity["entity_byname"][2]
        connection_endpoints[conn_name] = (node1, node2)

    # --- Read is_DC parameter for connections ---
    is_dc_connections: set[str] = set()
    for pv in backend.find_parameter_values(
        entity_class_name="connection",
        parameter_definition_name="is_DC",
    ):
        if pv["type"] is None:
            continue
        if str(pv["parsed_value"]) == "yes":
            is_dc_connections.add(pv["entity_byname"][0])

    # --- Apply group transfer_method overrides for ALL groups ---
    dc_pf_groups: list[str] = []
    override_sources: dict[str, dict[str, str]] = {}  # connection -> {group: method}
    for group_name, method in group_transfer_methods.items():
        if method == "use_connection_transfer_methods":
            continue
        nodes_in_group = group_nodes.get(group_name, set())
        if not nodes_in_group:
            continue

        is_dc_pf = method == "dc_power_flow_with_angles"
        if is_dc_pf:
            dc_pf_groups.append(group_name)

        # Find connections where BOTH endpoints are in the group's node set
        for conn_name, (n1, n2) in connection_endpoints.items():
            if n1 in nodes_in_group and n2 in nodes_in_group:
                # For dc_power_flow_with_angles: exclude is_DC=yes connections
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

    group_ref_nodes: dict[str, str] = {}
    for pv in backend.find_parameter_values(
        entity_class_name="group",
        parameter_definition_name="reference_node",
    ):
        if pv["type"] is None:
            continue
        group_ref_nodes[pv["entity_byname"][0]] = str(pv["parsed_value"])

    for group_name in dc_pf_groups:
        nodes_in_group = group_nodes.get(group_name, set())
        dc_pf_nodes.update(nodes_in_group)

        # Collect DC PF connections for this group
        group_dc_connections: set[str] = set()
        for conn_name, (n1, n2) in connection_endpoints.items():
            if n1 in nodes_in_group and n2 in nodes_in_group:
                if conn_name not in is_dc_connections:
                    group_dc_connections.add(conn_name)
        dc_pf_connections.update(group_dc_connections)

        # --- Explicit reference node (the network's reference: :func:`_network_references`) ---
        ref_node = group_ref_nodes.get(group_name)
        if ref_node is not None:
            if ref_node in nodes_in_group:
                explicit_refs[group_name] = ref_node
            else:
                run_warnings.warn("W-0402", (group_name, ref_node))

        # --- Susceptance computation ---
        base_mva = 100.0
        for pv in backend.find_parameter_values(
            entity_class_name="group",
            parameter_definition_name="base_MVA",
        ):
            if pv["type"] is None:
                continue
            if pv["entity_byname"][0] == group_name:
                base_mva = float(pv["parsed_value"])
                break

        # Read reactance for DC PF connections
        reactance_map: dict[str, float] = {}
        for pv in backend.find_parameter_values(
            entity_class_name="connection",
            parameter_definition_name="reactance",
        ):
            if pv["type"] is None:
                continue
            conn_name = pv["entity_byname"][0]
            if conn_name in group_dc_connections:
                reactance_map[conn_name] = float(pv["parsed_value"])

        # Compute susceptance (accumulated across groups); a line without a positive reactance is an input error
        for conn_name in group_dc_connections:
            reactance = reactance_map.get(conn_name)
            if reactance is None:
                no_reactance[conn_name] = "no reactance"
            elif reactance <= 0.0:
                no_reactance[conn_name] = f"reactance {reactance:g}"
            else:
                susceptance_map[conn_name] = base_mva / reactance
            line_base_mva.setdefault(conn_name, {})[group_name] = base_mva

        # --- Candidate pre-capacity warning ---
        precapacity = 0.1
        for pv in backend.find_parameter_values(
            entity_class_name="group",
            parameter_definition_name="candidate_precapacity_to_avoid_big_m",
        ):
            if pv["type"] is None:
                continue
            if pv["entity_byname"][0] == group_name:
                precapacity = float(pv["parsed_value"])
                break

        # Existing of the connections, for the zero check only: the capacity (existing × virtual_unitsize when
        # that is above 0) is zero exactly when existing is.
        conn_existing: dict[str, float] = {}
        for pv in backend.find_parameter_values(
            entity_class_name="connection",
            parameter_definition_name="existing",
        ):
            if pv["type"] is None:
                continue
            conn_name = pv["entity_byname"][0]
            if conn_name in group_dc_connections:
                val = pv["parsed_value"]
                if isinstance(val, (int, float)):
                    conn_existing[conn_name] = float(val)

        for conn_name in group_dc_connections:
            existing = conn_existing.get(conn_name, 0.0)
            if existing == 0.0:
                run_warnings.warn("W-0405", conn_name, details={
                    conn_name: f"group '{group_name}', candidate_precapacity_to_avoid_big_m {precapacity:.3f} MW"})

    errors: list[str] = []
    if no_reactance:
        errors.append(
            "Lines of a dc_power_flow_with_angles group need a reactance above 0 (their susceptance is base_MVA / "
            "reactance): " + ", ".join(f"'{c}' ({why})" for c, why in sorted(no_reactance.items()))
            + ".  Give these connections a positive reactance, or take their nodes out of the group.")
    mixed_base = {c: g for c, g in sorted(line_base_mva.items()) if len(set(g.values())) > 1}
    if mixed_base:
        errors.append(
            "Lines in several dc_power_flow_with_angles groups with different base_MVA (their susceptance is "
            "base_MVA / reactance): " + "; ".join(
                f"'{c}' (" + ", ".join(f"{g}: {v:g}" for g, v in sorted(gm.items())) + ")"
                for c, gm in mixed_base.items())
            + ".  Give these groups the same base_MVA.")
    if errors:
        raise FlexToolConfigError("\n\n".join(errors))

    reference_nodes = _network_references(backend, dc_pf_nodes, dc_pf_connections, connection_endpoints,
                                          group_nodes, dc_pf_groups, explicit_refs)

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

    # derived/ct_method_overrides — cross-derivation carrier for
    # :func:`flextool.input_derivation._process_method.derive_process_method`.
    # Stored as a two-column (process, ct_method) frame so the Provider
    # holds it under the same in-memory contract as every other frame.
    overrides_frame = pl.DataFrame(
        {
            "process": list(ct_method_overrides.keys()),
            "ct_method": list(ct_method_overrides.values()),
        },
        schema={"process": pl.Utf8, "ct_method": pl.Utf8},
    )
    provider.put("derived/ct_method_overrides", overrides_frame)

    return ct_method_overrides


def _node_capacities(backend, nodes: set[str]) -> dict[str, float]:
    """Existing capacity of *nodes*: existing × virtual_unitsize when that is above 0 (existing is then the number
    of units), else existing (a virtual_unitsize of 0 or below is ignored)."""
    node_vu: dict[str, float] = {}
    for pv in backend.find_parameter_values(entity_class_name="node", parameter_definition_name="virtual_unitsize"):
        if pv["type"] is None:
            continue
        val = pv["parsed_value"]
        if isinstance(val, (int, float)) and float(val) > 0.0:
            node_vu[pv["entity_byname"][0]] = float(val)
    out: dict[str, float] = {}
    for pv in backend.find_parameter_values(entity_class_name="node", parameter_definition_name="existing"):
        if pv["type"] is None:
            continue
        node_name = pv["entity_byname"][0]
        val = pv["parsed_value"]
        if node_name in nodes and isinstance(val, (int, float)):
            out[node_name] = float(val) * node_vu.get(node_name, 1.0)
    return out


def _network_references(backend, nodes: set[str], lines: set[str],
                        connection_endpoints: dict[str, tuple[str, str]], group_nodes: dict[str, set[str]],
                        dc_pf_groups: list[str], explicit_refs: dict[str, str]) -> list[str]:
    """One reference node (voltage angle 0) per connected network of the DC power-flow ``nodes`` and ``lines``:
    groups that share a node are one network (a second reference would fix the angle difference of two nodes of
    one network at 0).  The network's reference is the ``reference_node`` of a group in it (``explicit_refs``,
    members only); two groups naming different nodes in one network is an error.  Without one, the node with the
    largest existing capacity (then the first by name), with note W-0403 naming the network's groups.  In the order
    of each network's first node by name."""
    adjacency: dict[str, set[str]] = {n: set() for n in nodes}
    for conn_name in lines:
        n1, n2 = connection_endpoints[conn_name]
        adjacency[n1].add(n2)
        adjacency[n2].add(n1)
    capacities: dict[str, float] | None = None
    references: list[str] = []
    conflicts: list[str] = []
    visited: set[str] = set()
    for start in sorted(adjacency):
        if start in visited:
            continue
        component: set[str] = {start}
        queue = [start]
        visited.add(start)
        while queue:
            current = queue.pop()
            for neighbour in adjacency[current]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    component.add(neighbour)
                    queue.append(neighbour)
        groups = sorted(g for g in dc_pf_groups if group_nodes.get(g, set()) & component)
        named = {g: explicit_refs[g] for g in groups if g in explicit_refs and explicit_refs[g] in component}
        if len(set(named.values())) > 1:
            conflicts.append(", ".join(f"group '{g}' names '{n}'" for g, n in named.items()))
            continue
        if named:
            references.append(next(iter(named.values())))
            continue
        if capacities is None:
            capacities = _node_capacities(backend, nodes)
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
