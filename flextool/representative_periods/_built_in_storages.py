"""Built-in storages in the representative-period selection.

A built-in storage keeps its state on an internal node (the storage view,
:mod:`flextool.engine.input._storage_view`) and carries its own ``inflow``.  The selection counts that inflow
exactly as it counts the inflow of the equivalent ``node_is_the_storage`` node: as the series of the internal state
node, which is its own aggregation unit and is in every group of the storage's node.  As in the model, it counts in
the unit of the storage's node: a storage in a unit of its own has its inflow × ``unit_conversion`` there.  The losses of
the storage (``efficiency``) are not counted, as those of a connection to a storage node are not.  Messages name the
storage, never the internal node (:attr:`BuiltInStorages.labels`).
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
    """The built-in storages of a scenario and every inflow, as the representative-period selection sees them."""

    #: ``{node: its inflow}`` as ``plain_values`` gives it: of the nodes and, in the unit of their nodes, of the built-in
    #: storages under their state nodes.
    inflows: dict[str, object]
    #: ``{node: the state nodes of its built-in storages}``.
    state_nodes_of: dict[str, list[str]]
    #: ``{state node: "storage '<name>'"}``: how a message names it.
    labels: dict[str, str]


def built_in_storages(data: InputData) -> BuiltInStorages:
    """The :class:`BuiltInStorages` of the scenario in *data*, with the warnings of the storage view (W-0313 for a storage
    without an active node, and the others): called once for a selection.  An input error of a storage raises
    ``FlexToolConfigError``."""
    as_nodes, view = with_storages(data, warn=True)
    built_in = view.built_in
    state_nodes_of: dict[str, list[str]] = {}
    for part in built_in.values():
        state_nodes_of.setdefault(part.node, []).append(part.state)
    return BuiltInStorages(
        inflows=plain_values(as_nodes, "node", "inflow"),
        state_nodes_of=state_nodes_of,
        labels={part.state: f"storage '{name}'" for name, part in built_in.items()})


def node_label(node: str, labels: dict[str, str]) -> str:
    """How a message names *node*: ``node '<node>'``, or the storage of a built-in storage's state node."""
    return labels.get(node, f"node '{node}'")
