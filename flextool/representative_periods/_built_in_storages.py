"""Built-in storages in the representative-period selection.

A built-in storage (``round_trip``) keeps its state on an internal node (the storage view,
:mod:`flextool.engine.input._storage_view`) and carries its own ``inflow``.  The selection counts that inflow
exactly as it counts the inflow of the equivalent ``node_is_the_storage`` node: as the series of the internal state
node, which is its own aggregation unit and is in every group of the storage's node.  Messages name the storage,
never the internal node (:attr:`BuiltInStorages.labels`).
"""
from __future__ import annotations

from typing import NamedTuple

from spinedb_api import DatabaseMapping

from flextool.engine.input._db_reader import DictMode, params_to_dict


class BuiltInStorages(NamedTuple):
    """The built-in storages of a scenario as the representative-period selection sees them."""

    #: ``{state node: the storage's inflow}`` in the form ``params_to_dict`` gives a node's ``inflow``.
    inflows: dict[str, object]
    #: ``{node: the state nodes of its built-in storages}``.
    state_nodes_of: dict[str, list[str]]
    #: ``{state node: "storage '<name>'"}``: how a message names it.
    labels: dict[str, str]


def built_in_storages(db: DatabaseMapping) -> BuiltInStorages:
    """The :class:`BuiltInStorages` of the scenario-filtered *db*."""
    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping

    view = StorageViewMapping(db).storage_view
    if not view.built_in:
        return BuiltInStorages({}, {}, {})
    state_nodes_of: dict[str, list[str]] = {}
    for part in view.built_in.values():
        state_nodes_of.setdefault(part.node, []).append(part.state)
    labels = {part.state: f"storage '{name}'" for name, part in view.built_in.items()}
    if not db.get_parameter_definition_item(entity_class_name="storage", name="inflow"):
        return BuiltInStorages({}, state_nodes_of, labels)
    raw = params_to_dict(db=db, cl="storage", par="inflow", mode=DictMode.DICT)
    inflows = {part.state: raw[name] for name, part in view.built_in.items() if name in raw}
    return BuiltInStorages(inflows, state_nodes_of, labels)


def node_label(node: str, labels: dict[str, str]) -> str:
    """How a message names *node*: ``node '<node>'``, or the storage of a built-in storage's state node."""
    return labels.get(node, f"node '{node}'")
