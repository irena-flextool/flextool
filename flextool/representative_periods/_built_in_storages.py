"""Built-in storages in the representative-period selection.

A built-in storage (``round_trip``) keeps its state on an internal node (the storage view,
:mod:`flextool.engine.input._storage_view`) and carries its own ``inflow``.  The selection counts that inflow
exactly as it counts the inflow of the equivalent ``node_is_the_storage`` node: as the series of the internal state
node, which is its own aggregation unit and is in every group of the storage's node.
"""
from __future__ import annotations

from spinedb_api import DatabaseMapping

from flextool.engine.input._db_reader import DictMode, params_to_dict


def built_in_storage_inflows(db: DatabaseMapping) -> tuple[dict[str, object], dict[str, list[str]]]:
    """``(inflows, state_nodes_of)``: the ``inflow`` of each built-in storage under its state node's name, in the
    form ``params_to_dict`` gives a node's ``inflow``; and ``{node: the state nodes of its built-in storages}``."""
    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping

    view = StorageViewMapping(db).storage_view
    if not view.built_in:
        return {}, {}
    state_nodes_of: dict[str, list[str]] = {}
    for part in view.built_in.values():
        state_nodes_of.setdefault(part.node, []).append(part.state)
    if not db.get_parameter_definition_item(entity_class_name="storage", name="inflow"):
        return {}, state_nodes_of
    raw = params_to_dict(db=db, cl="storage", par="inflow", mode=DictMode.DICT)
    inflows = {part.state: raw[name] for name, part in view.built_in.items() if name in raw}
    return inflows, state_nodes_of
