"""The regions of a Benders decomposition: the :class:`HalfFlow` / :class:`RegionSplit` records, the region membership
read from the solve's frames, the region of a process by its nodes and the
master-hosted nodes; the module logger."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import polars as pl

from flextool.engine.preprocess.flex_data import FlexData, structural_group_node


_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class HalfFlow:
    """One half-flow arc replacing one direction of a cross-region pipe.

    A bi-directional cross-region pipe ``pipe(A→B, B→A)`` produces FOUR
    HalfFlows: ``pipe(A→B)`` becomes an export in A and an import in B;
    ``pipe(B→A)`` becomes an export in B and an import in A.  Each
    coupling pair shares the same ``(original_p, original_source,
    original_sink)`` triple — the :mod:`flextool.engine.solve._benders`
    coordinator pairs export and import on that key.
    """
    region: str
    side: str  # "export" or "import"
    # Original cross-region arc identity (the pairing key).
    original_p: str
    original_source: str
    original_sink: str
    # In-region terminal node — appears in the regional flow_to_n /
    # flow_from_n alongside the half-flow.  For an export this is the
    # original source; for an import it is the original sink.
    in_region_node: str
    # Virtual entities introduced by this half-flow.
    virtual_node: str
    # Virtual connection: the (p, source, sink) row that replaces the
    # original cross-region arc inside the region's frames.
    virtual_p: str
    virtual_arc_source: str
    virtual_arc_sink: str
    # The original arc is a one-variable connection's (process_source_sink_2way_1var): the virtual arc is one
    # too, so its reverse direction is a v_flow_back column coupled like v_flow (item 301).
    one_var: bool = False


@dataclass
class RegionSplit:
    """One region's filtered :class:`FlexData` plus coupling metadata."""
    region: str
    data: FlexData
    half_flows: list[HalfFlow] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Region membership
# ---------------------------------------------------------------------------


def benders_regions(provider) -> list[str]:
    """The regions of a Benders solve: the groups whose ``decomposition_method`` is ``benders_regional`` in the
    scenario, sorted by name.

    Read from the input provider's ``input/p_group_decomposition`` frame, which the input derivation fills from the
    scenario's alternatives: a value set in two alternatives is one row (the higher alternative's), a value in an
    alternative the scenario does not use is absent, and ``none`` in a higher alternative switches a region off."""
    frame = provider.get("input/p_group_decomposition") if provider is not None else None
    if frame is None or frame.height == 0:
        return []
    rows = frame.filter((pl.col("groupParam") == "decomposition_method")
                        & (pl.col("p_group").cast(pl.Utf8) == "benders_regional"))
    return sorted(set(rows["group"].cast(pl.Utf8).to_list()))


def load_region_membership(
    data: FlexData, regions: list[str],
) -> dict[str, dict[str, set[str]]]:
    """Return ``{region: {"nodes": set, "processes": set}}`` for the given regions.

    The nodes are the region group's ``group__node`` members (a built-in storage's state node with its node).  The
    processes are the units and connections the group lists (``group__unit`` / ``group__connection``) and those that
    no region lists whose nodes are in this region only (:func:`process_region_by_nodes`): listing them is optional,
    a process is in the region of its nodes.  A process with nodes in two regions is in none (the split cuts it or
    the master holds it), and so is one without a region node.

    Falls back to empty sets when the relevant frames are absent (a same-shape stub useful in unit tests).
    """
    out: dict[str, dict[str, set[str]]] = {}
    nodes_by_g: dict[str, set[str]] = {}
    procs_by_g: dict[str, set[str]] = {}
    # A built-in storage's state node is in its node's region (structural_group_node).
    group_node = structural_group_node(data)
    if group_node is not None and group_node.height > 0:
        for r in group_node.iter_rows(named=True):
            nodes_by_g.setdefault(r["g"], set()).add(r["n"])
    if data.group_entity is not None and data.group_entity.height > 0:
        # group_entity is the union (g, e) — to get processes we'd need
        # to know which e's are processes.  process_unit + connections
        # set is everything in process_source_sink["p"].
        all_procs: set[str] = set()
        if data.process_source_sink is not None:
            all_procs |= set(data.process_source_sink["p"].unique().to_list())
        if data.process_indirect is not None:
            all_procs |= set(data.process_indirect["p"].unique().to_list())
        for r in data.group_entity.iter_rows(named=True):
            if r["e"] in all_procs:
                procs_by_g.setdefault(r["g"], set()).add(r["e"])
    for g in regions:
        out[g] = {
            "nodes": set(nodes_by_g.get(g, set())),
            "processes": set(procs_by_g.get(g, set())),
        }
    listed = {p for m in out.values() for p in m["processes"]}
    by_nodes = process_region_by_nodes(data.process_source_sink, {g: m["nodes"] for g, m in out.items()})
    for p, g in by_nodes.items():
        if p not in listed:
            out[g]["processes"].add(p)
    return out


def process_regions(
    pss: pl.DataFrame | None, region_nodes: dict[str, set[str]],
) -> dict[str, set[str]]:
    """``{process: regions}``: the regions of the region nodes at the ends of each process's
    ``process_source_sink`` arcs (other tokens: the unit itself, shared or master-hosted nodes, are ignored).  A
    process with no region node is left out."""
    if pss is None or pss.height == 0:
        return {}
    node_region = {n: r for r, ns in region_nodes.items() for n in ns}
    regions_of: dict[str, set[str]] = {}
    for p, source, sink in pss.select(pl.col("p", "source", "sink").cast(pl.Utf8)).iter_rows():
        for n in (source, sink):
            if n in node_region:
                regions_of.setdefault(p, set()).add(node_region[n])
    return regions_of


def process_region_by_nodes(
    pss: pl.DataFrame | None, region_nodes: dict[str, set[str]],
) -> dict[str, str]:
    """``{process: region}`` for each process whose arcs touch region nodes of exactly ONE region
    (:func:`process_regions`).  A cross-region connection, a unit with nodes in two regions and a process with no
    region node (master-local, shared only) are left out.  :func:`load_region_membership` puts the processes no
    region lists in the region this gives (the documented setup lists nodes only)."""
    return {p: next(iter(rs)) for p, rs in process_regions(pss, region_nodes).items() if len(rs) == 1}


def compute_master_hosted_nodes(
    data: FlexData,
    region_membership: dict[str, dict[str, set[str]]],
) -> set[str]:
    """Return the master-hosted node set: every node carrying a balance
    or state row (``data.nodeBalance`` ∪ ``data.nodeState``) that is in
    NO region's membership.

    Nodes with no balance/state row (pure commodity/market nodes) are
    deliberately NOT included — they keep today's shared-replicate
    semantics (replication is safe for them: there is no balance row to
    duplicate), pinned by the existing region-filter tests.
    """
    balance_state: set[str] = set()
    if data.nodeBalance is not None and data.nodeBalance.height > 0:
        balance_state |= set(data.nodeBalance["n"].to_list())
    if data.nodeState is not None and data.nodeState.height > 0:
        balance_state |= set(data.nodeState["n"].to_list())
    region_all: set[str] = set()
    for m in region_membership.values():
        region_all |= m["nodes"]
    return balance_state - region_all
