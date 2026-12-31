"""Tests for flextool.gui.network_graph."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from matplotlib.figure import Figure

from tests.db_utils import new_db


def _network_db(tmp_path: Path, nodes: dict[str, tuple[float, float] | None]) -> Path:
    """An input database with *nodes* (name -> (lat, lon), or None for none).  The coordinate parameters, which
    FlexTool does not define, are there when a node has them."""
    located = {name: at for name, at in nodes.items() if at is not None}
    path = tmp_path / "net.sqlite"
    new_db(path, alternatives=[("Base", "")], entities=[("node", name, None) for name in nodes],
           parameter_definitions=[("node", "latitude"), ("node", "longitude")] if located else [],
           parameter_values=[("node", name, parameter, value, "Base") for name, at in located.items()
                             for parameter, value in zip(("latitude", "longitude"), at, strict=True)])
    return path


def test_no_node_location_names_the_nodes(tmp_path: Path) -> None:
    """Nodes a, b and c, none with latitude / longitude: the message names the database and all three nodes."""
    from flextool.gui.network_graph import NetworkGraphUnavailable, build_network_figure

    path = _network_db(tmp_path, {"c": None, "a": None, "b": None})
    with pytest.raises(NetworkGraphUnavailable) as caught:
        build_network_figure(path)
    text = str(caught.value)
    assert "No node of net.sqlite has a location" in text
    assert text.endswith("Nodes without a location: a, b, c.")


def test_many_nodes_without_location_are_named_up_to_ten(tmp_path: Path) -> None:
    """12 nodes n00..n11 without a location: the first 10 by name, then "and 2 more"."""
    from flextool.gui.network_graph import NetworkGraphUnavailable, build_network_figure

    path = _network_db(tmp_path, {f"n{i:02d}": None for i in range(12)})
    with pytest.raises(NetworkGraphUnavailable) as caught:
        build_network_figure(path)
    assert str(caught.value).endswith("n00, n01, n02, n03, n04, n05, n06, n07, n08, n09 and 2 more.")


def test_a_located_node_is_drawn(tmp_path: Path) -> None:
    """Node a at (60, 24), node b without a location: a figure (b is left out)."""
    pytest.importorskip("networkx")
    from flextool.gui.network_graph import build_network_figure

    fig = build_network_figure(_network_db(tmp_path, {"a": (60.0, 24.0), "b": None}))
    assert isinstance(fig, Figure) and len(fig.axes) == 1


def test_unreadable_database_says_so(tmp_path: Path) -> None:
    """A text file as the database: "could not read" naming it, not "no location"."""
    from flextool.gui.network_graph import NetworkGraphUnavailable, build_network_figure

    bad = tmp_path / "broken.sqlite"
    bad.write_text("not a database", encoding="utf-8")
    with pytest.raises(NetworkGraphUnavailable, match="The input database broken.sqlite could not be read"):
        build_network_figure(bad)


def test_missing_networkx_says_so(tmp_path: Path) -> None:
    """networkx not importable: the message names the package and how to install it."""
    from flextool.gui.network_graph import NetworkGraphUnavailable, build_network_figure

    with patch.dict("sys.modules", {"networkx": None}):
        with pytest.raises(NetworkGraphUnavailable, match="needs the Python package networkx"):
            build_network_figure(Path("unused.sqlite"))


def test_a_unit_is_drawn_between_its_nodes() -> None:
    """n1 at latitude 0, longitude 0 and n2 at latitude 10, longitude 20; unit u1 takes from n1 and gives to n2,
    connection c joins them.  x is the longitude and y the latitude: n1 (0, 0), n2 (20, 10), u1 halfway at (10, 5).  Two
    unit edges, n1 to u1 and u1 to n2 (dashed lines), and one connection (an arrow).  Unit u2 has no node with a
    location: it is not drawn."""
    pytest.importorskip("networkx")
    from matplotlib.collections import LineCollection
    from matplotlib.patches import FancyArrowPatch

    from flextool.gui.input_facts import Network
    from flextool.gui.network_graph import _render_network

    fig = _render_network(
        Network(("n1", "n2", "nowhere"), {"n1": (0.0, 0.0), "n2": (10.0, 20.0)}, units=("u1", "u2"),
                unit_inputs=(("u1", "n1"), ("u2", "nowhere")), unit_outputs=(("u1", "n2"),),
                connections=(("c", "n1", "n2"),)))
    (ax,) = fig.axes
    assert {text.get_text(): text.get_position() for text in ax.texts} == {
        "n1": (0.0, 0.0), "n2": (20.0, 10.0), "u1": (10.0, 5.0)}
    (lines,) = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert sorted(sorted(map(tuple, segment.tolist())) for segment in lines.get_segments()) == [
        [(0.0, 0.0), (10.0, 5.0)], [(10.0, 5.0), (20.0, 10.0)]]
    assert len([patch for patch in ax.patches if isinstance(patch, FancyArrowPatch)]) == 1
