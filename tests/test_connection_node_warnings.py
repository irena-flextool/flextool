"""Tests for the warning emitted when a ``connection`` entity has no
``connection__node__node`` relationship defining its endpoints.

The warning is emitted by
``flextool.input_derivation._validators.validate_connection_node_memberships``.
Such a connection cannot transfer between nodes; if it also carries an
``invest_method`` it still becomes a degenerate (always-zero) ``v_invest``
column, which is the input shape that previously crashed the output post-
processor with ``KeyError: ['L1'] not in index``.
"""
from __future__ import annotations

from flextool.input_data import InputBuilder, InputData
from flextool.input_derivation._validators import (
    validate_connection_node_memberships,
)
from tests._support.coded_warnings import capture_coded


def _input(connections: list[str], cnn_rows: list[tuple[str, str, str]]) -> InputData:
    """An input with the *connections*, and the *cnn_rows* of ``connection__node__node`` with their nodes."""
    builder = InputBuilder(["base"], {"s": ["base"]}, "s")
    builder.add_class("node")
    builder.add_class("connection")
    builder.add_class("connection__node__node", ("connection", "node", "node"))
    for node in sorted({node for _, *ends in cnn_rows for node in ends}):
        builder.add_entity("node", (node,))
    for connection in connections:
        builder.add_entity("connection", (connection,))
    for row in cnn_rows:
        builder.add_entity("connection__node__node", row)
    return builder.build()


def _named(data: InputData) -> list[str]:
    """The connections W-0219 names."""
    with capture_coded() as got:
        validate_connection_node_memberships(data)
    return got.names("W-0219")


def test_connection_without_endpoints_warns() -> None:
    """A connection with no connection__node__node row must warn — this is
    a connection with no endpoint relationship."""
    data = _input(
        connections=["L1", "L2"],
        cnn_rows=[("L2", "N1", "N2")],
    )
    # The well-formed connection must NOT warn.
    assert _named(data) == ["L1"]


def test_all_connections_wired_is_silent() -> None:
    data = _input(
        connections=["L2", "L3"],
        cnn_rows=[("L2", "N1", "N2"), ("L3", "N2", "N3")],
    )
    assert _named(data) == []
