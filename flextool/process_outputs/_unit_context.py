"""Build the :class:`~flextool.process_outputs._output_meta.UnitContext` of one run from its sets.

The node units come from the provider frame ``input/node__unit_of_measure`` (the explicit, non-MWh values of
``node.unit_of_measure``).  The maps that say which nodes a result column (or row) carries are built once per run
from the post-processing sets ``s`` and the conversion coefficients in ``par``, also when every node is MWh (then
only ``entity_annuity_d_p`` uses them, to tell its storage nodes from its units and connections):

* a unit's capacity side: its output nodes (``s.process_sink``, in arc order) whose ``conversion_flow_coeff``
  is not 0 (a 0 output is not in the capacity constraints), else its input nodes (``s.process_source``);
* the units whose outputs share the capacity (the provider frame ``input/process_method``, the method the
  model is built with, :func:`~flextool.units_of_measure.shares_capacity`; ``s.process_method`` is only a
  1var / 2way seed); a unit without a method does not share;
* a connection's two ends (its source and sink arcs);
* a nodeGroup's member nodes (``s.group_node``) and a flowGroup's arc nodes (``s.group_process_node``, after
  ``_backfill_group_indicator_sets``).
"""
from __future__ import annotations

import polars as pl

from flextool import units_of_measure as uom
from flextool.process_outputs._output_meta import UnitContext


def _pairs(members: "pl.DataFrame | None") -> list[tuple[str, str]]:
    """The first and second level of each row of a set, in its order (``[]`` when absent)."""
    return [] if members is None or members.width < 2 else members.select(pl.nth(0, 1)).rows()


def _zero_outputs(par) -> set[tuple[str, str]]:
    """The ``(unit, sink)`` arcs whose ``conversion_flow_coeff`` is 0 (not in the capacity constraints)."""
    coeff = getattr(par, "process_sink_conversion_flow_coeff", None) if par is not None else None
    if coeff is None or not coeff.is_total or coeff.rows.width < 2:
        return set()
    # An arc is left out only when its coefficient is 0 everywhere (a time- or period-varying value counts, and one without a value).
    arcs = coeff.rows.select(pl.nth(0).alias("p"), pl.nth(1).alias("n")).with_columns(zero=coeff.values["c0"].fill_null(1.0) == 0.0)
    return set(arcs.group_by("p", "n").agg(pl.col("zero").all()).filter("zero").select("p", "n").rows())


def _members(members: "pl.DataFrame | None", *, node_level: int) -> dict[str, tuple[str, ...]]:
    """``{group: (node, ...)}`` of a set whose first level is the group and level *node_level* the node."""
    if members is None or members.width <= node_level:
        return {}
    pairs = members.select(pl.nth(0).alias("g"), pl.nth(node_level).alias("n")).unique(maintain_order=True)
    return {g: tuple(nodes) for g, nodes in pairs.group_by("g", maintain_order=True).agg("n").rows()}


def _methods(provider) -> list[tuple[str, str]]:
    """``(process, method)`` of the provider frame ``input/process_method`` (``[]`` without it)."""
    if provider is None or not provider.has("input/process_method"):
        return []
    frame = provider.get("input/process_method")
    if frame is None or frame.height == 0 or not {"process", "method"} <= set(frame.columns):
        return []
    return [(str(p), str(m)) for p, m in frame.select("process", "method").iter_rows()]


def unit_context_from(s, par=None, provider=None) -> UnitContext:
    """The :class:`UnitContext` of a run: its node units (from *provider*; none when every node is MWh, when
    there is no provider or when the database has no ``unit_of_measure`` definition) and the capacity sides,
    shared-capacity units, connection ends and group members from the sets *s* (frames of labels; see the module docstring)."""
    node_units = uom.read_node_units(provider)
    units, connections = (set() if (names := getattr(s, kind, None)) is None else set(names.to_series()) for kind in ("process_unit", "process_connection"))
    sinks = _pairs(getattr(s, "process_sink", None))
    sources = _pairs(getattr(s, "process_source", None))
    zero = _zero_outputs(par)
    outputs: dict[str, list[str]] = {}
    inputs: dict[str, list[str]] = {}
    for p, n in sinks:
        if p in units and (p, n) not in zero and n not in outputs.setdefault(p, []):
            outputs[p].append(n)
    for p, n in sources:
        if p in units and n not in inputs.setdefault(p, []):
            inputs[p].append(n)
    all_outputs = {p for p, _n in sinks if p in units}
    capacity_nodes = {}
    for u in sorted(units):
        side = outputs.get(u) or ([n for p, n in sinks if p == u] if u in all_outputs else []) or inputs.get(u, [])
        capacity_nodes[u] = tuple(side)
    connection_nodes: dict[str, list[str]] = {}
    for p, n in sources + sinks:
        if p in connections and n not in connection_nodes.setdefault(p, []):
            connection_nodes[p].append(n)
    shared = frozenset(p for p, m in _methods(provider) if p in units and uom.shares_capacity(m))
    return UnitContext(
        node_units=node_units,
        capacity_nodes=capacity_nodes,
        shared_capacity=shared,
        group_nodes=_members(getattr(s, "group_node", None), node_level=1),
        connection_nodes={c: tuple(nodes) for c, nodes in connection_nodes.items()},
        flowgroup_nodes=_members(getattr(s, "group_process_node", None), node_level=2),
        storage_nodes=_storage_nodes(s),
        storage_units=uom.read_storage_units(provider),
    )


def _storage_nodes(s) -> dict[str, tuple[str]]:
    """``{storage: (its node,)}``: the node a built-in storage charges from and discharges to, the node that holds
    the state of a ``node_is_the_storage`` storage."""
    from flextool.process_outputs.out_storage import built_in_storages, storage_flows

    out = {storage: (node,) for storage, node in _pairs(getattr(s, "storage_state_node", None))}
    if storage_flows(s).height:
        out.update({storage: (node,) for storage, node in built_in_storages(s).select("storage", "node").iter_rows()})
    return out
