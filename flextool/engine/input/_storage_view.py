"""The storage view: how the engine sees the ``storage`` class (data version 85).

The engine models a storage through the classes it has always had: a node in ``nodeState`` holds the state, and
the node's parameters carry the capacity, the investment and the state options.  This module is the one place that
turns the scenario-resolved ``storage`` data into that vocabulary; both input routes apply it at load time, so
everything below (sets, ``_param_shapes``, cohorts, handoff, rolling, representative periods, stochastics) is
unchanged:

* the DB reader of the cascade (:class:`~flextool.engine.input._spinedb_reader.SpineDbReader`, its caches);
* the input derivation (``flextool.input_derivation.run``, through :class:`StorageViewMapping`, a proxy of the
  scenario-filtered ``DatabaseMapping`` that the backend and the validators read).

A storage with ``storage_method`` ``node_is_the_storage`` and node X (``storage__node``) becomes:

* ``node_type`` storage on X;
* each storage parameter on X under its node name (:data:`NODE_PARAMETERS`), with the same parsed value (Map index
  names kept, so the shape checks are unchanged): ``unit_size_energy`` is the node's ``virtual_unitsize`` and
  ``number_of_existing_storages`` its ``existing`` (a count, explicit values only);
* ``storage__profile(S, p)`` → ``node__profile(X, p)``;
* ``group__storage(g, S)`` → ``group__storage_node(g, X)``: X counted in g's investment, retirement and cumulative
  capacity limits (``group_entity``), once even when ``group__node(g, X)`` also exists.

Storage names never become engine axis values: for ``node_is_the_storage`` the LP keeps the node's name.  The
in-memory test reader (``InMemoryReader``) is below the view: unit tests write the node vocabulary.  A built-in
storage method plugs in as another branch of :func:`build_storage_view` (its state node and charge / discharge
entities).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

#: The storage method whose node is the storage.
NODE_IS_THE_STORAGE = "node_is_the_storage"

#: ``{storage parameter: the node parameter the engine reads}`` for ``node_is_the_storage``.
NODE_PARAMETERS: dict[str, str] = {name: name for name in (
    "age_at_model_start", "availability", "build_year", "constraint_capacity_coeff",
    "constraint_cumulative_pre_built_capacity_coeff", "constraint_in_construction_capacity_coeff",
    "constraint_invested_capacity_coeff", "constraint_retired_capacity_coeff", "constraint_state_coeff",
    "construction_lead_time", "construction_lead_time_method", "cumulative_max_capacity", "cumulative_min_capacity",
    "discount_rate", "end_of_life_method", "invest_forced", "invest_max_period", "invest_max_total", "invest_method",
    "invest_min_period", "invest_min_total", "life_extension_cost", "life_extension_years", "lifetime_method",
    "lifetime_technical", "net_salvage_value", "payback_time", "retire_max_period", "retire_max_total",
    "retire_min_period", "retire_min_total", "self_discharge_loss", "storage_binding_method",
    "storage_nested_fix_method", "storage_solve_horizon_method", "storage_start_end_method", "storage_state_end",
    "storage_state_reference_price", "storage_state_reference_value", "storage_state_start")}
NODE_PARAMETERS.update({"invest_cost_energy": "invest_cost", "fixed_cost_energy": "fixed_cost",
                        "unit_size_energy": "virtual_unitsize", "number_of_existing_storages": "existing"})
#: Node parameters that take only the storage's explicit values, never its default (the engine reads an
#: ``existing`` row as an explicit capacity; the storage's default count 0 is no existing capacity).
EXPLICIT_ONLY: frozenset[str] = frozenset({"existing"})
#: ``(storage class, its parameter)`` → ``(engine class, its parameter)`` of the profile links.
PROFILE_CLASS = ("storage__profile", "node__profile")
#: The engine's class of the storages' group memberships (investment, retirement and cumulative limits only).
GROUP_STORAGE_NODE = "group__storage_node"
#: The engine's class ``(storage, node)`` of the node that holds each storage's state: the outputs report that
#: node's state, capacity and costs under the storage's name (``process_outputs.out_storage``).
STORAGE_STATE_NODE = "storage__state_node"
#: The engine's class ``(storage, entity)`` of the internal parts of a built-in storage (its state node, connection
#: or units, reserved names): the outputs hide them from the node, unit and connection tables.  None for
#: ``node_is_the_storage``, whose node is the user's own.
STORAGE_INTERNAL_ENTITY = "storage__internal_entity"


@dataclass(frozen=True)
class StorageView:
    """The storages of one scenario as the engine sees them.

    ``node_of``: ``{storage: node}`` of the ``node_is_the_storage`` storages (their state is on that node).
    ``internal_of``: ``{storage: its internal entities}`` of the built-in storages (none yet)."""
    node_of: Mapping[str, str] = field(default_factory=dict)
    internal_of: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def storage_nodes(self) -> set[str]:
        return set(self.node_of.values())

    def state_node_of(self) -> dict[str, str]:
        """``{storage: the node that holds its state}`` (:data:`STORAGE_STATE_NODE`): for ``node_is_the_storage``
        its node."""
        return dict(self.node_of)


def build_storage_view(*, storages: Iterable[str], links: Iterable[tuple[str, str]], methods: Mapping[str, str],
                       node_types: Mapping[str, str], unit_sizes: Mapping[str, Any],
                       label_paths: Mapping[str, Mapping[str, tuple]] | None = None,
                       warn: bool) -> StorageView:
    """The :class:`StorageView` of the active *storages*, their active ``storage__node`` *links* ``(storage,
    node)``, their resolved ``storage_method`` (*methods*), the resolved ``node_type`` of every node
    (*node_types*), their explicit ``unit_size_energy`` (*unit_sizes*) and the raw ``index_name`` path of each
    explicit storage value (*label_paths*: ``{parameter: {storage: path}}``, ``()`` for a constant).

    Raises :class:`FlexToolConfigError` (all errors in one message) for a storage linked to more than one node, a
    storage on a node that is not a ``balance`` node, more than one ``node_is_the_storage`` storage on a node, a
    storage without a ``unit_size_energy`` above 0, and a storage value whose shape its ``PARAM_ALLOWED_SHAPES``
    entry does not allow (the same message as the node and unit checks; a map deeper than period × time of a
    stochastic-time parameter, ``availability``, is left to the reader's stochastic-time check).  A storage with no
    active node is left out with warning W-0313 when *warn* (the input derivation warns; the cascade reader, which
    reads the same scenario, does not)."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    from flextool.engine.input._param_shapes import (
        PARAM_ALLOWED_SHAPES,
        STOCHASTIC_TIME_PARAMS,
        entity_label_path_error,
    )

    errors: list[str] = []
    misshaped: set[tuple[str, str]] = set()
    for name, paths in sorted((label_paths or {}).items()):
        if ("storage", name) not in PARAM_ALLOWED_SHAPES or not paths:
            continue
        stochastic = ("node", NODE_PARAMETERS.get(name, name)) in STOCHASTIC_TIME_PARAMS
        for storage, path in sorted(paths.items()):
            if stochastic and len(path) > 2:
                continue  # a stochastic-time map: the reader checks its labels on the node (stochastic_time_entities)
            message = entity_label_path_error("storage", name, {(storage,): tuple(path)})
            if message is not None:
                errors.append(message)
                misshaped.add((storage, name))
    linked: dict[str, list[str]] = {}
    for storage, node in links:
        linked.setdefault(storage, []).append(node)
    unlinked: list[str] = []
    node_of: dict[str, str] = {}
    for storage in sorted(set(storages)):
        nodes = sorted(linked.get(storage, ()))
        if not nodes:
            unlinked.append(storage)
            continue
        if len(nodes) > 1:
            errors.append(f"storage {storage} is linked to more than one node by storage__node ({', '.join(nodes)}); "
                          "a storage has exactly one node.")
            continue
        node = nodes[0]
        node_type = node_types.get(node, "balance")
        if node_type != "balance":
            errors.append(f"storage {storage} is linked to node {node}, whose node_type is {node_type}; a storage "
                          "needs a balance node.")
            continue
        size = unit_sizes.get(storage)
        if (storage, "unit_size_energy") in misshaped:
            continue
        if not isinstance(size, (int, float)) or isinstance(size, bool) or not size > 0.0:
            errors.append(f"storage {storage} has no unit_size_energy above 0 (the energy capacity of one unit, "
                          "MWh); give it one.")
            continue
        method = methods.get(storage, NODE_IS_THE_STORAGE)
        if method != NODE_IS_THE_STORAGE:
            errors.append(f"storage {storage} has storage_method {method}, which this FlexTool does not know.")
            continue
        node_of[storage] = node
    by_node: dict[str, list[str]] = {}
    for storage, node in node_of.items():
        by_node.setdefault(node, []).append(storage)
    for node, names in sorted(by_node.items()):
        if len(names) > 1:
            errors.append(f"node {node} has more than one node_is_the_storage storage ({', '.join(sorted(names))}); "
                          "a node holds at most one storage state.")
    if errors:
        raise FlexToolConfigError("Storage input errors:\n" + "\n".join(f"  - {e}" for e in errors))
    if warn and unlinked:
        from flextool import run_warnings

        for storage in unlinked:
            run_warnings.warn("W-0313", storage)
    return StorageView(node_of=dict(sorted(node_of.items())))
