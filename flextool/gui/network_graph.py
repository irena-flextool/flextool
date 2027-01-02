"""The result viewer's network graph: the nodes of the input database at their coordinates, with units and
connections (:func:`build_network_figure`)."""

from __future__ import annotations

import logging
from pathlib import Path

from matplotlib.figure import Figure

from flextool.gui import input_facts

logger = logging.getLogger(__name__)

#: How many nodes without a location the message names.
_NAMED_NODES = 10


class NetworkGraphUnavailable(Exception):
    """Why the network graph cannot be drawn, as the sentence the result viewer shows."""


def build_network_figure(db_path: Path) -> Figure:
    """The network graph *Figure* of the input database *db_path*.

    Raises :class:`NetworkGraphUnavailable` saying why there is none: ``networkx`` is not installed, the database
    cannot be read, or no node has a location (the nodes without one are named).
    """
    try:
        import networkx  # noqa: F401  (drawn with in _render_network)
    except ImportError:
        raise NetworkGraphUnavailable(
            "The network view needs the Python package networkx, which is not installed. Install it with "
            "pip install networkx (or the viewer extra: pip install \"flextool[viewer]\")."
        ) from None
    try:
        network = input_facts.network(db_path)
    except Exception as exc:  # noqa: BLE001 — any reason the database is not read is said in the window
        logger.warning("The network view could not read %s", db_path, exc_info=True)
        raise NetworkGraphUnavailable(f"The input database {db_path.name} could not be read: {exc}") from exc
    if not network.located:
        raise NetworkGraphUnavailable(_no_location_text(db_path.name, sorted(network.nodes)))
    return _render_network(network)


def _no_location_text(db_name: str, unplaced: list[str]) -> str:
    """The message for a database none of whose nodes has a location; *unplaced* are its node names."""
    if not unplaced:
        return f"The input database {db_name} has no nodes to draw."
    named = ", ".join(unplaced[:_NAMED_NODES])
    more = f" and {len(unplaced) - _NAMED_NODES} more" if len(unplaced) > _NAMED_NODES else ""
    return (f"No node of {db_name} has a location, so the network cannot be drawn. The network view places each "
            "node by its parameters latitude and longitude (or lat and lon), which FlexTool's input data does not "
            f"define. Nodes without a location: {named}{more}.")


def _render_network(network: input_facts.Network) -> Figure:
    """The networkx graph of the located nodes of *network*, drawn as a matplotlib *Figure*."""
    import networkx as nx

    G = nx.Graph()

    unit_inputs: dict[str, list[str]] = {}
    for unit, node in network.unit_inputs:
        unit_inputs.setdefault(unit, []).append(node)
    unit_outputs: dict[str, list[str]] = {}
    for unit, node in network.unit_outputs:
        unit_outputs.setdefault(unit, []).append(node)

    # Add nodes at lat/lon positions
    pos: dict[str, tuple[float, float]] = {}
    for name, (latitude, longitude) in network.located.items():
        G.add_node(name, node_type="node")
        pos[name] = (longitude, latitude)  # x=lon, y=lat

    # Add units -- position at midpoint of connected nodes
    for unit in network.units:
        connected = unit_inputs.get(unit, []) + unit_outputs.get(unit, [])
        connected_positioned = [n for n in connected if n in pos]
        if not connected_positioned:
            continue  # skip units with no positioned nodes
        avg_lon = sum(pos[n][0] for n in connected_positioned) / len(
            connected_positioned
        )
        avg_lat = sum(pos[n][1] for n in connected_positioned) / len(
            connected_positioned
        )
        G.add_node(unit, node_type="unit")
        pos[unit] = (avg_lon, avg_lat)

    # Add connection edges (node -- node arcs)
    for conn, n1, n2 in network.connections:
        if n1 in pos and n2 in pos:
            G.add_edge(n1, n2, edge_type="connection", label=conn)

    # Add unit edges (unit -- node arcs)
    for unit, input_nodes in unit_inputs.items():
        for node in input_nodes:
            if unit in pos and node in pos:
                G.add_edge(node, unit, edge_type="unit_input")

    for unit, output_nodes in unit_outputs.items():
        for node in output_nodes:
            if unit in pos and node in pos:
                G.add_edge(unit, node, edge_type="unit_output")

    # Render to Figure
    fig = Figure(figsize=(12, 8))
    ax = fig.add_subplot(111)

    # Draw nodes by type with different styles
    node_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "node"]
    unit_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "unit"]

    nx.draw_networkx_nodes(
        G, pos, nodelist=node_nodes, ax=ax,
        node_color="steelblue", node_size=300, node_shape="o",
    )
    nx.draw_networkx_nodes(
        G, pos, nodelist=unit_nodes, ax=ax,
        node_color="coral", node_size=200, node_shape="s",
    )

    # Draw edges by type
    conn_edges = [
        (u, v)
        for u, v, d in G.edges(data=True)
        if d.get("edge_type") == "connection"
    ]
    unit_edges = [
        (u, v)
        for u, v, d in G.edges(data=True)
        if d.get("edge_type") in ("unit_input", "unit_output")
    ]

    nx.draw_networkx_edges(
        G, pos, edgelist=conn_edges, ax=ax,
        width=2, edge_color="gray",
        connectionstyle="arc3,rad=0.1",
        arrows=True,
    )
    nx.draw_networkx_edges(
        G, pos, edgelist=unit_edges, ax=ax,
        width=1, edge_color="lightgray", style="dashed",
    )

    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    fig.tight_layout()

    return fig
