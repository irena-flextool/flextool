"""The result viewer's network graph: the nodes of the input database at their coordinates, with units and
connections (:func:`build_network_figure`)."""

from __future__ import annotations

import logging
from typing import Any

from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

#: The node parameters that hold a node's location (either name of each pair).
_LATITUDE = ("latitude", "lat")
_LONGITUDE = ("longitude", "lon")
#: How many nodes without a location the message names.
_NAMED_NODES = 10


class NetworkGraphUnavailable(Exception):
    """Why the network graph cannot be drawn, as the sentence the result viewer shows."""


def build_network_figure(db_url: str, db_name: str) -> Figure:
    """The network graph *Figure* of the Spine database at *db_url* (*db_name* names it in messages).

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
    import spinedb_api as api

    from flextool.update_flextool.db_handle import database_mapping

    try:
        db = database_mapping(db_url)
    except Exception as exc:  # noqa: BLE001 — any reason the database does not open is said in the window
        logger.warning("The network view could not open %s", db_url, exc_info=True)
        raise NetworkGraphUnavailable(f"The input database {db_name} could not be read: {exc}") from exc

    try:
        nodes: dict[str, dict[str, float | None]] = {}
        for entity in db.find_entities(entity_class_name="node"):
            nodes[entity["entity_byname"][0]] = {"lat": None, "lon": None}

        for pv in db.find_parameter_values(entity_class_name="node"):
            param = pv["parameter_definition_name"]
            name = pv["entity_byname"][0]
            # The name first: only a coordinate is decoded (a node's inflow series is not).
            if name not in nodes or param not in _LATITUDE + _LONGITUDE:
                continue
            value = float(api.from_database(pv["value"], pv["type"]))
            nodes[name]["lat" if param in _LATITUDE else "lon"] = value

        positioned_nodes = {k: v for k, v in nodes.items() if v["lat"] is not None and v["lon"] is not None}
        if not positioned_nodes:
            raise NetworkGraphUnavailable(_no_location_text(db_name, sorted(nodes)))

        units = [e["entity_byname"][0] for e in db.find_entities(entity_class_name="unit")]
        unit_inputs: dict[str, list[str]] = {}
        for e in db.find_entities(entity_class_name="unit__inputNode"):
            unit, node = e["entity_byname"]
            unit_inputs.setdefault(unit, []).append(node)
        unit_outputs: dict[str, list[str]] = {}
        for e in db.find_entities(entity_class_name="unit__outputNode"):
            unit, node = e["entity_byname"]
            unit_outputs.setdefault(unit, []).append(node)
        conn_endpoints: dict[str, tuple[str, str]] = {}
        for e in db.find_entities(entity_class_name="connection__node__node"):
            conn, n1, n2 = e["entity_byname"]
            conn_endpoints[conn] = (n1, n2)
    except NetworkGraphUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 — a database that opens but does not read is said in the window
        logger.warning("The network view could not read %s", db_url, exc_info=True)
        raise NetworkGraphUnavailable(f"The input database {db_name} could not be read: {exc}") from exc
    finally:
        db.close()
    return _render_network(positioned_nodes, units, unit_inputs, unit_outputs, conn_endpoints)


def _no_location_text(db_name: str, unplaced: list[str]) -> str:
    """The message for a database none of whose nodes has a location; *unplaced* are its node names."""
    if not unplaced:
        return f"The input database {db_name} has no nodes to draw."
    named = ", ".join(unplaced[:_NAMED_NODES])
    more = f" and {len(unplaced) - _NAMED_NODES} more" if len(unplaced) > _NAMED_NODES else ""
    return (f"No node of {db_name} has a location, so the network cannot be drawn. The network view places each "
            "node by its parameters latitude and longitude (or lat and lon), which FlexTool's input data does not "
            f"define. Nodes without a location: {named}{more}.")


def _render_network(
    positioned_nodes: dict[str, dict[str, Any]],
    units: list[str],
    unit_inputs: dict[str, list[str]],
    unit_outputs: dict[str, list[str]],
    conn_endpoints: dict[str, tuple[str, str]],
) -> Figure:
    """Build a networkx graph and render it to a matplotlib *Figure*.

    This function is separated from the database layer so it can be
    tested independently with mock data.

    Parameters
    ----------
    positioned_nodes
        ``{node_name: {"lat": float, "lon": float}}``
    units
        List of unit entity names.
    unit_inputs
        ``{unit_name: [input_node, ...]}``
    unit_outputs
        ``{unit_name: [output_node, ...]}``
    conn_endpoints
        ``{connection_name: (node1, node2)}``
    """
    import networkx as nx

    G = nx.Graph()

    # Add nodes at lat/lon positions
    pos: dict[str, tuple[float, float]] = {}
    for name, coords in positioned_nodes.items():
        G.add_node(name, node_type="node")
        pos[name] = (coords["lon"], coords["lat"])  # x=lon, y=lat

    # Add units -- position at midpoint of connected nodes
    for unit in units:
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
    for conn, (n1, n2) in conn_endpoints.items():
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
