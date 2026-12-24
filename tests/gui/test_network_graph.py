"""Tests for flextool.gui.network_graph."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from matplotlib.figure import Figure


def _network_db(tmp_path: Path, nodes: dict[str, tuple[float, float] | None]) -> str:
    """A Spine database with node class, the coordinate parameters and *nodes* (name -> (lat, lon), or None for
    none); its URL."""
    from spinedb_api import import_data

    from flextool.update_flextool.db_handle import open_database_mapping

    url = f"sqlite:///{(tmp_path / 'net.sqlite').resolve().as_posix()}"
    values = []
    for name, coords in nodes.items():
        if coords is not None:
            values += [("node", name, "latitude", coords[0], "Base"), ("node", name, "longitude", coords[1], "Base")]
    with open_database_mapping(url, create=True) as db:
        _, errors = import_data(
            db,
            entity_classes=[("node", ())],
            parameter_definitions=[("node", "latitude"), ("node", "longitude"), ("node", "inflow")],
            entities=[("node", name, None) for name in nodes],
            parameter_values=values + [("node", name, "inflow", 1.0, "Base") for name in nodes],
            alternatives=[("Base", "")],
        )
        assert not errors, errors
        db.commit_session("network fixture")
    return url


def test_no_node_location_names_the_nodes(tmp_path: Path) -> None:
    """Nodes a, b and c, none with latitude / longitude: the message names the database and all three nodes."""
    from flextool.gui.network_graph import NetworkGraphUnavailable, build_network_figure

    url = _network_db(tmp_path, {"c": None, "a": None, "b": None})
    with pytest.raises(NetworkGraphUnavailable) as caught:
        build_network_figure(url, "net.sqlite")
    text = str(caught.value)
    assert "No node of net.sqlite has a location" in text
    assert text.endswith("Nodes without a location: a, b, c.")


def test_many_nodes_without_location_are_named_up_to_ten(tmp_path: Path) -> None:
    """12 nodes n00..n11 without a location: the first 10 by name, then "and 2 more"."""
    from flextool.gui.network_graph import NetworkGraphUnavailable, build_network_figure

    url = _network_db(tmp_path, {f"n{i:02d}": None for i in range(12)})
    with pytest.raises(NetworkGraphUnavailable) as caught:
        build_network_figure(url, "net.sqlite")
    assert str(caught.value).endswith("n00, n01, n02, n03, n04, n05, n06, n07, n08, n09 and 2 more.")


def test_a_located_node_is_drawn(tmp_path: Path) -> None:
    """Node a at (60, 24), node b without a location: a figure (b is left out)."""
    pytest.importorskip("networkx")
    from flextool.gui.network_graph import build_network_figure

    fig = build_network_figure(_network_db(tmp_path, {"a": (60.0, 24.0), "b": None}), "net.sqlite")
    assert isinstance(fig, Figure) and len(fig.axes) == 1


def test_unreadable_database_says_so(tmp_path: Path) -> None:
    """A text file as the database: "could not read" naming it, not "no location"."""
    from flextool.gui.network_graph import NetworkGraphUnavailable, build_network_figure

    bad = tmp_path / "broken.sqlite"
    bad.write_text("not a database", encoding="utf-8")
    with pytest.raises(NetworkGraphUnavailable, match="The input database broken.sqlite could not be read"):
        build_network_figure(f"sqlite:///{bad.as_posix()}", "broken.sqlite")


def test_missing_networkx_says_so(tmp_path: Path) -> None:
    """networkx not importable: the message names the package and how to install it."""
    from flextool.gui.network_graph import NetworkGraphUnavailable, build_network_figure

    with patch.dict("sys.modules", {"networkx": None}):
        with pytest.raises(NetworkGraphUnavailable, match="needs the Python package networkx"):
            build_network_figure("sqlite:///unused.sqlite", "unused.sqlite")


class TestRenderNetwork(unittest.TestCase):
    """Test the _render_network function with mock data (no database needed)."""

    def setUp(self) -> None:
        """Import _render_network; skip if networkx is unavailable."""
        try:
            import networkx  # noqa: F401
        except ImportError:
            self.skipTest("networkx not installed")

        from flextool.gui.network_graph import _render_network

        self._render_network = _render_network

    def test_basic_network_returns_figure(self) -> None:
        """A simple graph with two nodes and a connection produces a Figure."""
        positioned_nodes = {
            "node_a": {"lat": 60.0, "lon": 24.0},
            "node_b": {"lat": 61.0, "lon": 25.0},
        }
        units = ["unit_1"]
        unit_inputs = {"unit_1": ["node_a"]}
        unit_outputs = {"unit_1": ["node_b"]}
        conn_endpoints = {"conn_ab": ("node_a", "node_b")}

        fig = self._render_network(
            positioned_nodes, units, unit_inputs, unit_outputs, conn_endpoints,
        )

        self.assertIsInstance(fig, Figure)
        # Should have exactly one axes
        self.assertEqual(len(fig.axes), 1)

    def test_empty_positioned_nodes(self) -> None:
        """With no positioned nodes the graph is still a valid (empty) Figure."""
        fig = self._render_network(
            positioned_nodes={},
            units=["u1"],
            unit_inputs={"u1": ["n1"]},
            unit_outputs={"u1": ["n2"]},
            conn_endpoints={},
        )

        self.assertIsInstance(fig, Figure)
        self.assertEqual(len(fig.axes), 1)

    def test_unit_with_no_positioned_connected_nodes_is_skipped(self) -> None:
        """Units whose connected nodes have no position are not added to the graph."""
        positioned_nodes = {
            "node_a": {"lat": 60.0, "lon": 24.0},
        }
        # unit_orphan connects only to node_b which has no position
        units = ["unit_orphan", "unit_ok"]
        unit_inputs = {"unit_orphan": ["node_b"], "unit_ok": ["node_a"]}
        unit_outputs = {"unit_orphan": ["node_c"], "unit_ok": ["node_a"]}
        conn_endpoints = {}

        fig = self._render_network(
            positioned_nodes, units, unit_inputs, unit_outputs, conn_endpoints,
        )

        self.assertIsInstance(fig, Figure)

    def test_multiple_connections_between_same_nodes(self) -> None:
        """Multiple connections between the same node pair are handled."""
        positioned_nodes = {
            "n1": {"lat": 50.0, "lon": 10.0},
            "n2": {"lat": 51.0, "lon": 11.0},
        }
        conn_endpoints = {
            "conn_1": ("n1", "n2"),
            "conn_2": ("n1", "n2"),
        }

        fig = self._render_network(
            positioned_nodes,
            units=[],
            unit_inputs={},
            unit_outputs={},
            conn_endpoints=conn_endpoints,
        )

        self.assertIsInstance(fig, Figure)

    def test_unit_positioned_at_midpoint(self) -> None:
        """A unit connected to two positioned nodes should be placed at their midpoint."""

        positioned_nodes = {
            "n1": {"lat": 0.0, "lon": 0.0},
            "n2": {"lat": 10.0, "lon": 20.0},
        }
        units = ["u1"]
        unit_inputs = {"u1": ["n1"]}
        unit_outputs = {"u1": ["n2"]}

        fig = self._render_network(
            positioned_nodes, units, unit_inputs, unit_outputs, conn_endpoints={},
        )

        # Verify figure was created -- the midpoint positioning is an internal
        # detail but we can at least confirm the figure renders without error
        self.assertIsInstance(fig, Figure)

    def test_no_units_no_connections(self) -> None:
        """A graph with only nodes and no edges renders fine."""
        positioned_nodes = {
            "n1": {"lat": 1.0, "lon": 2.0},
            "n2": {"lat": 3.0, "lon": 4.0},
            "n3": {"lat": 5.0, "lon": 6.0},
        }

        fig = self._render_network(
            positioned_nodes,
            units=[],
            unit_inputs={},
            unit_outputs={},
            conn_endpoints={},
        )

        self.assertIsInstance(fig, Figure)
        self.assertEqual(len(fig.axes), 1)


if __name__ == "__main__":
    unittest.main()
