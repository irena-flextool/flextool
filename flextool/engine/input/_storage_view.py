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

A ``round_trip`` storage S on node X becomes two internal entities with reserved names (:func:`state_node_name`,
:func:`flow_connection_name`; D16):

* node ``S|state`` (``node_type`` storage) takes S's parameters as above, its ``inflow`` and penalties, and a
  ``penalty_method`` from the sign of the inflow (a slack only on the side the inflow needs);
* connection ``S|flow`` X → ``S|state`` (``S|state`` → X for ``discharge_only``) charges and discharges it: efficiency
  √``round_trip_efficiency``, unit size the flow size, the ``*_flow`` costs, ``other_operational_cost``, the
  lifecycle values of S and an ``invest_method`` without limits (the limits are the energy side's).  A
  ``simultaneous_allowed`` storage with ``round_trip_efficiency`` 1 and no variable cost gets one signed flow instead
  (``no_losses_no_variable_cost``, :func:`_signed_flow`).

For each ``group__node(g, X)``, ``group__follow_node(g, S|state)`` (:data:`GROUP_FOLLOW_NODE`): the state node
is in X's stochastic branches, coarse step and decomposition region, and in no other role of g.

A connection measures an arc at its receiving end, so the charge is measured into the storage and the discharge at
the node (D46).  Three internal classes carry what the connection and node vocabulary cannot: the energy / flow
investment tie (``storage__tie``), the combined charge + discharge limit (``storage__combined_limit``) and the arcs
that pay the variable cost (``connection__cost_sink``).

Storage names never become engine axis values: for ``node_is_the_storage`` the LP keeps the node's name.  The
in-memory test reader (``InMemoryReader``) is below the view: unit tests write the node vocabulary.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

#: The storage method whose node is the storage.
NODE_IS_THE_STORAGE = "node_is_the_storage"
#: The built-in storage method with one round-trip efficiency (an internal state node and connection).
ROUND_TRIP = "round_trip"
#: The separator of the reserved names of the internal entities (``S|state``).
SEPARATOR = "|"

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
#: The engine's class ``(group, node)`` that puts a built-in storage's state node in each group of its node, read only
#: by the group roles that place a node in the model's structure: stochastic branches, the coarse step (blocks) and
#: the decomposition region (``structural_group_node``).  Every other role reads ``group__node`` and sees only the
#: storage's node.
GROUP_FOLLOW_NODE = "group__follow_node"
#: The membership classes the structural group roles read (each as ``<class>.csv`` on the emit route).
STRUCTURAL_GROUP_NODE_CLASSES: tuple[str, ...] = ("group__node", GROUP_FOLLOW_NODE)
#: The engine's class ``(storage, node)`` of the node that holds each storage's state: the outputs report that
#: node's state, capacity and costs under the storage's name (``process_outputs.out_storage``).
STORAGE_STATE_NODE = "storage__state_node"
#: The engine's class ``(storage, entity)`` of the internal parts of a built-in storage (its state node, connection
#: or units, reserved names): the outputs hide them from the node, unit and connection tables.  None for
#: ``node_is_the_storage``, whose node is the user's own.
STORAGE_INTERNAL_ENTITY = "storage__internal_entity"
#: The engine's class ``(connection, node)`` of a built-in storage whose energy (state node) and flow (connection)
#: capacities are invested and retired together (``model/_storage_ties.py``).
STORAGE_TIE = "storage__tie"
#: The engine's class ``(storage, connection)`` of the built-in storages with ``combined_limit``: charge +
#: discharge share the connection's capacity (``model/_storage_ties.py``, combinedFlowLimit).
STORAGE_COMBINED_LIMIT = "storage__combined_limit"
#: The engine's class ``(connection, node)``: the arcs of the connection into *node* pay its
#: ``other_operational_cost``; a connection without a row pays it on every arc (``params/_direct.py``).
CONNECTION_COST_SINK = "connection__cost_sink"

#: The parameters of the built-in methods only (an explicit value on a ``node_is_the_storage`` storage is an error).
BUILT_IN_PARAMETERS: tuple[str, ...] = (
    "round_trip_efficiency", "unit_size_flow", "charge_discharge_method", "availability_flow",
    "invest_cost_flow", "fixed_cost_flow", "other_operational_cost", "other_operational_cost_method", "inflow",
    "penalty_up", "penalty_down", "is_non_synchronous")
#: ``{built-in storage parameter: (engine class, parameter)}``: the value the engine reads it as (on the internal
#: connection or state node; shapes, quantity types and time aggregation follow that parameter).
#: ``round_trip_efficiency`` becomes the connection's efficiency through a square root.
BUILT_IN_ENGINE_PARAMETERS: dict[str, tuple[str, str]] = {
    "round_trip_efficiency": ("connection", "efficiency"), "availability_flow": ("connection", "availability"),
    "unit_size_flow": ("connection", "virtual_unitsize"), "invest_cost_flow": ("connection", "invest_cost"),
    "fixed_cost_flow": ("connection", "fixed_cost"), "other_operational_cost": ("connection", "other_operational_cost"),
    "charge_discharge_method": ("connection", "transfer_method"), "is_non_synchronous": ("connection", "is_DC"),
    "inflow": ("node", "inflow"), "penalty_up": ("node", "penalty_up"), "penalty_down": ("node", "penalty_down")}
#: The lifecycle parameters of a built-in storage that its connection copies (the plant has one lifecycle, §7).
#: ``life_extension_years`` only when energy and flow are tied: an extension extends the whole plant (the connection
#: gets ``life_extension_cost`` 0: the energy part's cost prices the extension).
CONNECTION_LIFECYCLE: tuple[str, ...] = (
    "discount_rate", "payback_time", "lifetime_technical", "lifetime_method", "end_of_life_method",
    "construction_lead_time", "construction_lead_time_method", "age_at_model_start", "build_year")
#: The connection's ``transfer_method`` of a loss-free storage without variable cost: one signed flow
#: (:func:`_signed_flow`).
SIGNED_FLOW = "no_losses_no_variable_cost"
#: ``charge_discharge_method`` → the connection's ``transfer_method``.
TRANSFER_METHOD: dict[str, str] = {
    "combined_limit": "regular", "simultaneous_allowed": "regular", "exclusive_mip": "exclusive_mip",
    "charge_only": "unidirectional", "discharge_only": "unidirectional"}


def state_node_name(storage: str) -> str:
    """The reserved name of the internal node that holds a built-in storage's state."""
    return f"{storage}{SEPARATOR}state"


def flow_connection_name(storage: str) -> str:
    """The reserved name of the internal connection that charges and discharges a built-in storage."""
    return f"{storage}{SEPARATOR}flow"


@dataclass(frozen=True)
class BuiltInStorage:
    """The internal parts of one built-in storage (see the module docstring).

    ``elements``: the ``connection__node__node`` of the connection; ``node_values`` / ``connection_values``: the
    parameter values (parsed) the view writes on the state node (beside the storage parameters it maps by
    :data:`NODE_PARAMETERS`) and on the connection; ``cost_sinks``: the receiving nodes of the arcs that pay
    ``other_operational_cost`` (``None``: every arc).  ``unit_size_energy`` / ``flow_ref`` are the energy size and the
    flow size the connection's capacity is counted in (MWh, MW)."""
    storage: str
    node: str
    state: str
    flow: str
    elements: tuple[str, str, str]
    unit_size_energy: float
    flow_ref: float
    tied: bool
    tie_reason: str
    combined_limit: bool
    node_values: Mapping[str, Any]
    connection_values: Mapping[str, Any]
    cost_sinks: tuple[str, ...] | None


@dataclass(frozen=True)
class StorageView:
    """The storages of one scenario as the engine sees them.

    ``node_of``: ``{storage: node}`` of the ``node_is_the_storage`` storages (their state is on that node).
    ``built_in``: ``{storage: its internal parts}`` of the built-in storages."""
    node_of: Mapping[str, str] = field(default_factory=dict)
    built_in: Mapping[str, BuiltInStorage] = field(default_factory=dict)

    @property
    def internal_of(self) -> dict[str, tuple[str, ...]]:
        """``{storage: its internal entities}`` of the built-in storages (hidden by the outputs)."""
        return {s: (b.state, b.flow) for s, b in self.built_in.items()}

    def storage_nodes(self) -> set[str]:
        return set(self.node_of.values())

    def state_node_of(self) -> dict[str, str]:
        """``{storage: the node that holds its state}`` (:data:`STORAGE_STATE_NODE`): for ``node_is_the_storage``
        its node, for a built-in storage its internal state node.  The storage parameters, profiles and group
        memberships go to that node."""
        return dict(sorted({**self.node_of, **{s: b.state for s, b in self.built_in.items()}}.items()))


# -- values: constants and Spine maps ------------------------------------------------------------------------------


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _leaves(value) -> list[float]:
    """The numbers of a constant or a (nested) Spine ``Map``."""
    from spinedb_api import Map

    if isinstance(value, Map):
        return [x for v in value.values for x in _leaves(v)]
    return [float(value)] if _is_number(value) else []


def _apply(value, fn):
    """*fn* of every number of *value* (a constant or a nested ``Map``; keys and index names kept)."""
    from spinedb_api import Map

    if isinstance(value, Map):
        return Map(list(value.indexes), [_apply(v, fn) for v in value.values], index_name=value.index_name)
    return fn(float(value))


def investment_tie(given: Mapping[str, Any]) -> tuple[bool, str]:
    """``(tied, why)``: whether a built-in storage invests and retires its energy and flow capacity together, from
    the parameters *given* (explicit values; D48, for ``round_trip`` the same as D24): an energy part without
    ``invest_cost_energy`` ties every part (one plant, priced by the flow costs); with it, the flow part is invested
    on its own only with its own ``invest_cost_flow``.  Fixed costs do not decide: each part pays its own on its
    own capacity.  Retirement follows the tie (D21)."""
    energy, flow = given.get("invest_cost_energy") is not None, given.get("invest_cost_flow") is not None
    if energy and flow:
        return False, "invest_cost_energy and invest_cost_flow: each part on its own"
    if energy:
        return True, "no invest_cost_flow: the flow follows the energy"
    if flow:
        return True, "no invest_cost_energy: one plant, priced by invest_cost_flow"
    return True, "no invest cost: one plant"


def _signed_flow(method: str, rte: list[float], cost, cost_method: str) -> bool:
    """Whether a ``round_trip`` storage's connection is one signed flow (:data:`SIGNED_FLOW`): *method*
    ``simultaneous_allowed``, a ``round_trip_efficiency`` of 1 in every value (*rte*: its numbers) and no variable
    cost (*cost* absent or 0 in every value, or *cost_method* none).  Only then is the signed flow the same model:
    its forward and back parts may both be positive in a step, as the two flows of ``simultaneous_allowed`` may at
    no loss; ``combined_limit`` and ``exclusive_mip`` limit them together, which rows that count each direction
    (a non-synchronous limit) would see."""
    if method != "simultaneous_allowed" or any(x != 1.0 for x in rte):
        return False
    return cost is None or cost_method == "none" or all(x == 0.0 for x in _leaves(cost))


def _flow_invest_method(method: str | None) -> str | None:
    """The connection's ``invest_method`` for the storage's *method*: what it allows, without limits (the energy
    side's limits bind the storage)."""
    if method is None or method == "not_allowed":
        return method
    invest = method.startswith("invest") or method == "cumulative_limits"
    retire = "retire" in method or method == "cumulative_limits"
    return "invest_retire_no_limit" if invest and retire else "invest_no_limit" if invest else "retire_no_limit"


def _round_trip(storage: str, node: str, given: Mapping[str, Any], value, errors: list[str]) -> BuiltInStorage | None:
    """The internal parts of the ``round_trip`` storage *storage* on *node*; *given*: its explicit values, *value*:
    ``name -> resolved value`` (explicit, else the storage default).  Appends to *errors* and returns ``None`` on an
    input error."""
    sizes = {k: given.get(k) for k in ("unit_size_energy", "unit_size_flow")}
    bad = [k for k, v in sizes.items() if not _is_number(v) or not v > 0.0]
    if bad:
        errors.append(f"storage {storage} (round_trip) has no {' and no '.join(bad)} above 0: it needs both its energy "
                      "size unit_size_energy (MWh) and its flow size unit_size_flow (MW).")
        return None
    rte = value("round_trip_efficiency")
    rte = 1.0 if rte is None else rte
    leaves = _leaves(rte)
    if not leaves or any(not 0.0 < x <= 1.0 for x in leaves):
        errors.append(f"storage {storage}: round_trip_efficiency must be in (0, 1] in every period and step.")
        return None
    eta = _apply(rte, math.sqrt)
    energy, flow_ref = float(sizes["unit_size_energy"]), float(sizes["unit_size_flow"])
    tied, why = investment_tie(given)
    if not tied and given.get("life_extension_years") is not None:
        errors.append(f"storage {storage}: life_extension_years extends the whole storage, so its energy and flow "
                      "must be invested together (give only one of invest_cost_energy and invest_cost_flow).")
        return None
    method = str(value("charge_discharge_method") or "combined_limit")
    if method not in TRANSFER_METHOD:
        errors.append(f"storage {storage} has charge_discharge_method {method}, which this FlexTool does not know.")
        return None
    state, flow = state_node_name(storage), flow_connection_name(storage)
    elements = (flow, state, node) if method == "discharge_only" else (flow, node, state)
    avail = value("availability_flow")
    avail = 1.0 if avail is None else avail
    cost_method = str(value("other_operational_cost_method") or "discharge_only")
    signed = _signed_flow(method, leaves, given.get("other_operational_cost"), cost_method)
    conn: dict[str, Any] = {"efficiency": eta, "virtual_unitsize": flow_ref, "availability": avail,
                            "transfer_method": SIGNED_FLOW if signed else TRANSFER_METHOD[method],
                            "is_DC": str(value("is_non_synchronous") or "no")}
    count = given.get("number_of_existing_storages")
    if count is not None:
        conn["existing"] = count
    for src, dst in (("invest_cost_flow", "invest_cost"), ("fixed_cost_flow", "fixed_cost")):
        if given.get(src) is not None:
            conn[dst] = given[src]
    invest_method = _flow_invest_method(value("invest_method"))
    if invest_method is not None:
        conn["invest_method"] = invest_method
    for name in CONNECTION_LIFECYCLE + (("life_extension_years",) if tied else ()):
        if value(name) is not None:
            conn[name] = value(name)
    if "life_extension_years" in conn:
        # The extension is priced on the energy part (life_extension_cost per kWh); the flow follows it at no cost
        # of its own (storageExtendTie).
        conn["life_extension_cost"] = 0.0
    sinks = {"discharge_only": (node,), "charge_only": (state,), "both_directions": None, "none": ()}[cost_method]
    if given.get("other_operational_cost") is not None and cost_method != "none":
        conn["other_operational_cost"] = given["other_operational_cost"]
    node_values: dict[str, Any] = {}
    inflow = given.get("inflow")
    signs = _leaves(inflow) if inflow is not None else []
    up, down = any(x < 0.0 for x in signs), any(x > 0.0 for x in signs)
    node_values["penalty_method"] = {(True, True): "regular", (True, False): "up_only", (False, True): "down_only",
                                     (False, False): "off"}[(up, down)]
    if inflow is not None:
        node_values["inflow"] = inflow
    for name in ("penalty_up", "penalty_down"):
        if value(name) is not None:
            node_values[name] = value(name)
    return BuiltInStorage(
        storage=storage, node=node, state=state, flow=flow, elements=elements, unit_size_energy=energy,
        flow_ref=flow_ref, tied=tied, tie_reason=why, combined_limit=method == "combined_limit" and not signed,
        node_values=node_values, connection_values=conn,
        cost_sinks=None if sinks is None or "other_operational_cost" not in conn else tuple(sinks))


def build_storage_view(*, storages: Iterable[str], links: Iterable[tuple[str, str]], methods: Mapping[str, str],
                       node_types: Mapping[str, str], unit_sizes: Mapping[str, Any],
                       label_paths: Mapping[str, Mapping[str, tuple]] | None = None,
                       values: Mapping[str, Mapping[str, Any]] | None = None,
                       defaults: Mapping[str, Any] | None = None, entity_names: Iterable[str] = (),
                       warn: bool) -> StorageView:
    """The :class:`StorageView` of the active *storages*, their active ``storage__node`` *links* ``(storage,
    node)``, their resolved ``storage_method`` (*methods*), the resolved ``node_type`` of every node
    (*node_types*), their explicit ``unit_size_energy`` (*unit_sizes*), the raw ``index_name`` path of each
    explicit storage value (*label_paths*: ``{parameter: {storage: path}}``, ``()`` for a constant), the explicit
    storage values (*values*: ``{parameter: {storage: parsed value}}``), the storage definitions' defaults
    (*defaults*) and the names of the user's nodes, units and connections (*entity_names*, for the reserved names).

    Raises :class:`FlexToolConfigError` (all errors in one message) for a storage linked to more than one node, a
    storage on a node that is not a ``balance`` node, more than one ``node_is_the_storage`` storage on a node, a
    ``node_is_the_storage`` storage without a ``unit_size_energy`` above 0 or with a built-in parameter, a built-in
    storage whose sizes or efficiency are not valid (:func:`_round_trip`) or whose internal name a user entity has,
    and a storage value whose shape its ``PARAM_ALLOWED_SHAPES`` entry does not allow (the same message as the node
    and unit checks; a map deeper than period × time of a stochastic-time parameter is left to the reader's
    stochastic-time check).  A storage with no active node is left out with warning W-0313 when *warn* (the input
    derivation warns; the cascade reader, which reads the same scenario, does not); so is note W-0314 (how a
    built-in storage invests) and warning W-0315 (a cost on a direction the storage does not have)."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    from flextool.engine.input._param_shapes import (
        PARAM_ALLOWED_SHAPES,
        STOCHASTIC_TIME_PARAMS,
        entity_label_path_error,
    )

    values = values or {}
    defaults = defaults or {}
    taken = set(entity_names)
    errors: list[str] = []
    misshaped: set[tuple[str, str]] = set()
    for name, paths in sorted((label_paths or {}).items()):
        if ("storage", name) not in PARAM_ALLOWED_SHAPES or not paths:
            continue
        stochastic = (("node", NODE_PARAMETERS.get(name, name)) in STOCHASTIC_TIME_PARAMS
                      or BUILT_IN_ENGINE_PARAMETERS.get(name) in STOCHASTIC_TIME_PARAMS)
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
    built_in: dict[str, BuiltInStorage] = {}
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
        if any((storage, name) in misshaped for name in ("unit_size_energy", "unit_size_flow")):
            continue
        given = {name: by[storage] for name, by in values.items() if storage in by}
        method = methods.get(storage, NODE_IS_THE_STORAGE)
        if method == ROUND_TRIP:
            for name in (state_node_name(storage), flow_connection_name(storage)):
                if name in taken:
                    errors.append(f"storage {storage}: the name {name} of its internal part is taken by a node, unit "
                                  "or connection of the database; rename that entity or the storage.")
            part = _round_trip(storage, node, {**given, "unit_size_energy": unit_sizes.get(storage)}, lambda n: (
                given[n] if n in given else defaults.get(n)), errors)
            if part is not None:
                built_in[storage] = part
            continue
        if method != NODE_IS_THE_STORAGE:
            errors.append(f"storage {storage} has storage_method {method}, which this FlexTool does not know.")
            continue
        extra = sorted(name for name in BUILT_IN_PARAMETERS if name in given)
        if extra:
            errors.append(f"storage {storage} is node_is_the_storage, which takes no {', '.join(extra)} (they belong "
                          "to the built-in storage methods; its node's units and connections charge and discharge "
                          "it).")
            continue
        size = unit_sizes.get(storage)
        if not _is_number(size) or not size > 0.0:
            errors.append(f"storage {storage} has no unit_size_energy above 0 (the energy capacity of one unit, "
                          "MWh); give it one.")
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
    if warn:
        from flextool import run_warnings

        for storage in unlinked:
            run_warnings.warn("W-0313", storage)
        for storage, part in built_in.items():
            method = part.connection_values.get("invest_method")
            if method not in (None, "not_allowed"):
                how = ("invested together" if part.tied else "invested separately") + f" ({part.tie_reason})"
                run_warnings.note("W-0314", [storage], how=how)
            if part.cost_sinks is not None and part.connection_values["transfer_method"] == "unidirectional" and \
                    part.elements[2] not in part.cost_sinks:
                run_warnings.warn("W-0315", storage)
    return StorageView(node_of=dict(sorted(node_of.items())), built_in=dict(sorted(built_in.items())))
