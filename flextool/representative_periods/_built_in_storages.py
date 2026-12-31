"""Built-in storages in the representative-period selection.

A built-in storage keeps its state on an internal node (the storage view,
:mod:`flextool.engine.input._storage_view`) and carries its own ``inflow``.  The selection counts that inflow
exactly as it counts the inflow of the equivalent ``node_is_the_storage`` node: as the series of the internal state
node, which is its own aggregation unit and is in every group of the storage's node.  Messages name the storage,
never the internal node (:attr:`BuiltInStorages.labels`).
"""
from __future__ import annotations

from typing import NamedTuple

from flextool.engine.input._input_steps import plain_values
from flextool.engine.input._storage_step import with_storages
from flextool.engine.input._storage_view import (
    HOLDING_PARAMETERS,
    PROFILE_CLASS,
    STORAGE_FLOW_GROUP_CLASS,
    STORAGE_RESERVE_CLASS,
)
from flextool.input_data import InputData

#: What the storage view is made of, for ``load_input``: the classes whose entities it takes (a unit and a connection:
#: an internal entity may not have the name of one) and the parameters whose values it takes.
STORAGE_CLASSES: tuple[str, ...] = (
    "node", "unit", "connection", "group", "group__node", "storage", "storage__node", "group__storage", PROFILE_CLASS[0],
    STORAGE_RESERVE_CLASS, STORAGE_FLOW_GROUP_CLASS)
STORAGE_PARAMETERS: tuple[str | tuple[str, str], ...] = (
    "storage", PROFILE_CLASS[0], STORAGE_RESERVE_CLASS, ("node", "node_type"),
    ("node", "unit_of_measure"), *(("group", name) for name in HOLDING_PARAMETERS))


class BuiltInStorages(NamedTuple):
    """The built-in storages of a scenario as the representative-period selection sees them."""

    #: ``{state node: the storage's inflow}`` in the form ``plain_values`` gives a node's ``inflow``.
    inflows: dict[str, object]
    #: ``{node: the state nodes of its built-in storages}``.
    state_nodes_of: dict[str, list[str]]
    #: ``{state node: "storage '<name>'"}``: how a message names it.
    labels: dict[str, str]


def built_in_storages(data: InputData) -> BuiltInStorages:
    """The :class:`BuiltInStorages` of the scenario in *data*, with the warnings of the storage view (W-0313 for a storage
    without an active node, and the others): called once for a selection.  An input error of a storage raises
    ``FlexToolConfigError``."""
    built_in = with_storages(data, warn=True)[1].built_in
    state_nodes_of: dict[str, list[str]] = {}
    for part in built_in.values():
        state_nodes_of.setdefault(part.node, []).append(part.state)
    raw = plain_values(data, "storage", "inflow") if built_in else {}
    return BuiltInStorages(
        inflows={part.state: raw[name] for name, part in built_in.items() if name in raw},
        state_nodes_of=state_nodes_of,
        labels={part.state: f"storage '{name}'" for name, part in built_in.items()})


def node_label(node: str, labels: dict[str, str]) -> str:
    """How a message names *node*: ``node '<node>'``, or the storage of a built-in storage's state node."""
    return labels.get(node, f"node '{node}'")
