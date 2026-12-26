"""The node sets of the database path read a node without ``node_type`` as its default, ``balance``.

``params/_projection.node_type_effective`` feeds ``nodeBalance`` (balance and storage nodes), ``nodeState``
(storage nodes) and ``nodeBalancePeriod`` (balance_within_period nodes).  Nodes ``b`` (balance), ``s`` (storage),
``w`` (balance_within_period) and ``c`` (commodity) have a value; ``x`` has none.
"""
from __future__ import annotations

import polars as pl

from flextool.engine.input._inmemory_reader import InMemoryReader
from flextool.engine.preprocess.params._projection import nodeBalance, nodeBalancePeriod, nodeState


def _source(typed: bool = True) -> InMemoryReader:
    parameters = {("node", "node_type"): pl.DataFrame({"name": ["b", "c", "s", "w"],
                                                       "value": ["balance", "commodity", "storage",
                                                                 "balance_within_period"]})} if typed else {}
    return InMemoryReader(entities={"node": pl.DataFrame({"name": ["b", "c", "s", "w", "x"]})},
                          parameters=parameters)


def _names(frame: pl.DataFrame) -> list[str]:
    return frame["n"].cast(pl.Utf8).to_list()


def test_a_node_without_node_type_is_a_balance_node() -> None:
    source = _source()
    assert (_names(nodeBalance(source)), _names(nodeState(source)), _names(nodeBalancePeriod(source))) == (
        ["b", "s", "x"], ["s"], ["w"])


def test_without_any_node_type_value_every_node_is_a_balance_node() -> None:
    source = _source(typed=False)
    assert _names(nodeBalance(source)) == ["b", "c", "s", "w", "x"]
    assert _names(nodeState(source)) == [] and _names(nodeBalancePeriod(source)) == []
