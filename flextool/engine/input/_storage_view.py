"""The storage view: how the engine sees the ``storage`` class (data version 85).

The engine models a storage through the classes it has always had: a node in ``nodeState`` holds the state, and
the node's parameters carry the capacity, the investment and the state options.  This module is the one place that
turns the scenario-resolved ``storage`` data into that vocabulary; every reader of the input applies it first, so
everything below (sets, ``_param_shapes``, cohorts, handoff, rolling, representative periods, stochastics) is
unchanged:

* a run (:func:`~flextool.engine.input._storage_step.with_storages`: the input object that the input derivation
  (``flextool.input_derivation.run``), :class:`~flextool.engine.input._spinedb_reader.SpineDbReader` and the axis names
  read is one with the storages as nodes);
* the representative-period tools (``spinedb_backend._storage_view_mapping.storage_view_of``: the view of the
  scenario-filtered ``DatabaseMapping`` that they read).

A storage with ``storage_method`` ``node_is_the_storage`` and node X (``storage__node``) becomes:

* ``node_type`` storage on X;
* each storage parameter on X under its node name (:data:`NODE_PARAMETERS`), with the same parsed value (Map index
  names kept, so the shape checks are unchanged): ``unit_size_energy`` is the node's ``virtual_unitsize`` and
  ``number_of_existing_storages`` its ``existing`` (a count, explicit values only);
* ``storage__profile(S, p)`` (``profile_target`` state) → ``node__profile(X, p)``, its ``profile_method`` and
  compliance fees (:data:`PROFILE_FEES`) with it;
* ``group__storage(g, S)`` → ``group__storage_node(g, X)``: X counted in g's investment, retirement and cumulative
  capacity limits (``group_entity``), once even when ``group__node(g, X)`` also exists.

A built-in storage S on node X (``storage_method`` ``round_trip_combined_limit``, ``round_trip_simultaneous_allowed``,
``round_trip_exclusive_mip``, ``charge_only`` or ``discharge_only``; :data:`BUILT_IN_METHODS`) becomes internal
entities with reserved names (:func:`state_node_name`, :func:`flow_connection_name`):

* node ``S|state`` (``node_type`` storage) takes S's parameters as above, its ``inflow`` and penalties, and a
  ``penalty_method`` from the sign of the inflow (a slack only on the side the inflow needs; the upward one also
  with ``storage_nested_method`` follow_quantity, whose hard floor it fills where the floor cannot be reached);
* connection ``S|flow`` X → ``S|state`` (``S|state`` → X for ``discharge_only``) charges and discharges it: its
  efficiency is √``efficiency`` each way for the ``round_trip_*`` methods (``efficiency`` is the round trip's) and
  ``efficiency`` itself for ``charge_only`` / ``discharge_only`` (one way); unit size the flow size, the storage's
  ``availability`` (the same share as the state node's), the ``*_flow`` costs, ``other_operational_cost``, the
  lifecycle values of S and an ``invest_method`` without limits (the limits are the energy side's).  Its
  ``transfer_method`` is :data:`TRANSFER_METHOD` of the method: ``regular`` (``round_trip_combined_limit`` adds
  the combined limit, ``storage__combined_limit``), ``exclusive_mip`` (one direction binary per step,
  ``model/_exact.py``) or ``unidirectional``.  A ``round_trip_simultaneous_allowed`` storage with ``efficiency`` 1
  and no variable cost gets one signed flow instead (``no_losses_no_variable_cost``, :func:`_signed_flow`), unless a
  max holding time acts on it (:data:`HOLDING_PARAMETERS`, its own or a group's: its rows count the charge and the
  discharge apart).

A built-in storage's charge and discharge (measured into the storage and at the node) take profiles and
user constraint coefficients on its connection: a ``storage__profile`` link with ``profile_target`` charge or
discharge becomes ``connection__profile`` kept to the arc into ``S|state`` or X by :data:`CONNECTION_PROFILE_SINK`
(:attr:`StorageView.profile_links`), with the link's ``profile_method`` and compliance fees;
``constraint_charge_coeff`` / ``constraint_discharge_coeff`` become the ``constraint_flow_coeff`` of
``connection__node(S|flow, S|state)`` / ``(S|flow, X)`` with :data:`CONNECTION_COEFF_SINK`.  Either turns off the
signed-flow shortcut (it has no arc of its own for each direction).  The flow capacity takes user-constraint
coefficients as the energy does (:data:`FLOW_CAPACITY_COEFFS`: in service, coming online, retired): they become the
connection's ``constraint_capacity_coeff`` / ``_invested_`` / ``_retired_``.

Energy and flow capacities are invested and retired together (``storage__tie``) as :func:`investment_tie` decides:
``tie_energy_power_ratio_method`` when given, else the invest costs.

A built-in storage may be in its own ``unit_of_measure`` (e.g. kg on an electricity node in MWh) with
``unit_conversion`` c (node units per storage unit, lossless, default 1): ``S|state`` is in the node's unit
(one connection has one efficiency for both directions, so it cannot convert): the storage's amounts are × c and its
prices per storage unit ÷ c (:data:`ROUND_TRIP_CONVERTED`, :func:`to_state_unit`), on the state node and on the
connection; the outputs divide them back, and a group's investment, retirement and cumulative limits count the state
node's capacity ÷ c (``storage_group_scale``).  ``S|state`` takes its node's ``unit_of_measure`` when the node has
one, so that the unit checks see the right unit.

A ``flowGroup__storage(g, S)`` link becomes ``flowGroup__connection__node(g, S|flow, X)``: the storage's net flow at
X is a flow-group member as a connection's is (discharge into X positive, the charging draw from X negative), with
every limit and fee of the group (:attr:`StorageView.flow_group_links`).

For each ``group__node(g, X)``, ``group__follow_node(g, S|state)`` (:data:`GROUP_FOLLOW_NODE`): the state node
is in X's stochastic branches, coarse step and decomposition region, and in no other role of g.

A connection measures an arc at its receiving end, so the charge is measured into the storage and the discharge at
the node.  Internal classes carry what the node and connection vocabulary cannot: the energy / flow investment
tie (``storage__tie``), the combined charge + discharge limit (``storage__combined_limit``) and the arcs of a
connection that pay its variable cost (``connection__cost_sink``).

Storage names never become engine axis values: for ``node_is_the_storage`` the LP keeps the node's name.  The
in-memory test reader (``InMemoryReader``) is below the view: unit tests write the node vocabulary.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from flextool.engine.preprocess._reserve_methods import WHOLE_FLOW
from flextool.input_data import MapValue, MapView

#: The storage method whose node is the storage.
NODE_IS_THE_STORAGE = "node_is_the_storage"
#: The built-in storage methods (an internal state node and a connection with one flow capacity and the efficiency
#: √``efficiency`` each way, or ``efficiency`` on the one direction of a one-way storage): charge and discharge share
#: the flow capacity (the default), each up to it, never both in one step, or one direction only.
ROUND_TRIP_COMBINED_LIMIT = "round_trip_combined_limit"
ROUND_TRIP_SIMULTANEOUS_ALLOWED = "round_trip_simultaneous_allowed"
ROUND_TRIP_EXCLUSIVE_MIP = "round_trip_exclusive_mip"
CHARGE_ONLY = "charge_only"
DISCHARGE_ONLY = "discharge_only"
#: ``{built-in storage_method: the connection's transfer_method}``.
TRANSFER_METHOD: dict[str, str] = {
    ROUND_TRIP_COMBINED_LIMIT: "regular", ROUND_TRIP_SIMULTANEOUS_ALLOWED: "regular",
    ROUND_TRIP_EXCLUSIVE_MIP: "exclusive_mip", CHARGE_ONLY: "unidirectional", DISCHARGE_ONLY: "unidirectional"}
#: The built-in storage methods.
BUILT_IN_METHODS: tuple[str, ...] = tuple(TRANSFER_METHOD)
#: The separator of the reserved names of the internal entities (``S|state``).
SEPARATOR = "|"

#: ``{storage parameter: the node parameter the engine reads}`` for ``node_is_the_storage``.
NODE_PARAMETERS: dict[str, str] = {name: name for name in (
    "age_at_model_start", "availability", "build_year", "constraint_state_coeff", "construction_lead_time", "construction_lead_time_method", "cumulative_max_capacity", "cumulative_min_capacity",
    "discount_rate", "end_of_life_method", "invest_max_period", "invest_max_total", "invest_method",
    "invest_min_period", "invest_min_total", "life_extension_cost", "life_extension_years", "lifetime_method",
    "lifetime_technical", "net_salvage_value", "payback_time", "retire_max_period", "retire_max_total",
    "retire_min_period", "retire_min_total", "self_discharge_loss", "storage_balance_window", "storage_binding_method",
    "storage_max_advance_time", "storage_max_delay_time", "storage_nested_method", "storage_nested_shortfall_penalty", "storage_solve_horizon_method", "storage_start_end_method", "storage_state_end",
    "storage_state_reference_price", "storage_state_reference_value", "storage_state_start")}
NODE_PARAMETERS.update({"invest_cost_energy": "invest_cost", "fixed_cost_energy": "fixed_cost",
                        "unit_size_energy": "virtual_unitsize", "number_of_existing_storages": "existing"})
#: ``{storage parameter: node parameter}`` of the user-constraint coefficients of the energy capacity (in service,
#: before the model, in construction, coming online, retired), named for the energy beside the flow's
#: (:data:`FLOW_CAPACITY_COEFFS`).
ENERGY_CAPACITY_COEFFS: dict[str, str] = {
    f"constraint_energy{kind}_capacity_coeff": f"constraint{kind}_capacity_coeff"
    for kind in ("", "_cumulative_pre_built", "_in_construction", "_invested", "_retired")}
NODE_PARAMETERS.update(ENERGY_CAPACITY_COEFFS)
#: Node parameters that take only the storage's explicit values, never its default (the engine reads an
#: ``existing`` row as an explicit capacity; the storage's default count 0 is no existing capacity).
EXPLICIT_ONLY: frozenset[str] = frozenset({"existing"})
#: ``(storage class, its parameter)`` → ``(engine class, its parameter)`` of the profile links.
PROFILE_CLASS = ("storage__profile", "node__profile")
#: The ``storage__profile`` parameter that says what the link limits (:data:`PROFILE_TARGETS`); the view reads it, the
#: engine never does.
PROFILE_TARGET = "profile_target"
#: What a ``storage__profile`` link may limit: the state (every method), the charge or the discharge (built-in).
PROFILE_TARGETS: tuple[str, ...] = ("state", "charge", "discharge")
#: The compliance fees of a ``storage__profile`` link (priced limits): they go with the link to ``node__profile``
#: (state) or to the internal unit's or connection's profile (charge, discharge), as its explicit values.
PROFILE_FEES: tuple[str, ...] = ("fee_above", "fee_below")
#: The engine's class ``(connection, node, profile)``: the ``connection__profile(connection, profile)`` acts only on the
#: arcs of the connection into *node* (a built-in storage's charge or discharge profile); a connection profile
#: without a row acts on every arc (``emit/_arc_unions``, ``params/_projection._profile_method_arc``).
CONNECTION_PROFILE_SINK = "connection__profile_sink"
#: The class of a built-in storage's reserves ``(reserve, upDown, storage)``, at the storage's ``storage__node`` node:
#: the view writes each link on the internal connection, as :data:`CONNECTION_RESERVE_CLASS`
#: (:attr:`StorageView.reserve_links`).
STORAGE_RESERVE_CLASS = "reserve__upDown__storage"
CONNECTION_RESERVE_CLASS = "reserve__upDown__connection__node"
#: The class of a built-in storage's flow-group memberships ``(flowGroup, storage)``: its net flow at its
#: ``storage__node`` node.  The view writes each link as :data:`CONNECTION_FLOW_GROUP_CLASS` of the storage's
#: connection at that node (:attr:`StorageView.flow_group_links`): the connection's net flow there, discharge into the
#: node positive and the charging draw from it negative, as every connection member counts.
STORAGE_FLOW_GROUP_CLASS = "flowGroup__storage"
CONNECTION_FLOW_GROUP_CLASS = "flowGroup__connection__node"
#: The engine's class ``(connection)``: a ``connection__node(connection, node)`` ``constraint_flow_coeff`` of the
#: connection lands only on its arcs into *node* (a built-in storage's charge or discharge coefficient); for
#: another connection it lands on both arcs (``params/_derived/_process_flows.p_flow_constraint_coef_from_source``).
CONNECTION_COEFF_SINK = "connection__coeff_sink"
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
#: The engine's class ``(storage, entity)`` of the internal parts of a built-in storage (its state node and
#: connection, reserved names): the outputs hide them from the node, unit and connection tables.  None for
#: ``node_is_the_storage``, whose node is the user's own.
STORAGE_INTERNAL_ENTITY = "storage__internal_entity"
#: The engine's class ``(process, node)`` of the internal connection of a built-in storage whose flow capacity is
#: invested and retired together with its energy (state node) (``model/_storage_ties.py``).
STORAGE_TIE = "storage__tie"
#: The engine's class ``(storage, process)`` of the built-in storages with ``combined_limit``: charge + discharge
#: share the flow capacity (``model/core/_flows.py``, combinedFlowLimit), on the internal connection.
STORAGE_COMBINED_LIMIT = "storage__combined_limit"
#: The engine's class ``(connection, node)``: the arcs of the connection into *node* pay its
#: ``other_operational_cost``; a connection without a row pays it on every arc (``params/_direct/_process.py``).
CONNECTION_COST_SINK = "connection__cost_sink"

#: ``{storage parameter: the connection parameter it becomes}`` of the user-constraint coefficients of the flow
#: capacity (in service, coming online, retired), as the energy's coefficients (in service, coming online,
#: retired).
FLOW_CAPACITY_COEFFS: dict[str, str] = {f"constraint_flow{kind}_capacity_coeff": f"constraint{kind}_capacity_coeff"
                                        for kind in ("", "_invested", "_retired")}
#: The storage parameter that overrides the investment tie rule (:func:`investment_tie`) and its values.
TIE_METHOD = "tie_energy_power_ratio_method"
TIE_BY_UNIT_SIZE = "tie_by_unit_size"
NOT_TIED = "not_tied"
#: The parameters of the built-in methods only (an explicit value on a ``node_is_the_storage`` storage is an error).
BUILT_IN_PARAMETERS: tuple[str, ...] = (
    "efficiency", "other_operational_cost", "other_operational_cost_method",
    "inflow", "penalty_up", "penalty_down", "is_non_synchronous", "unit_conversion", "constraint_charge_coeff",
    "constraint_discharge_coeff", TIE_METHOD, "unit_size_flow", "invest_cost_flow", "fixed_cost_flow", "large_failure_method",
    *FLOW_CAPACITY_COEFFS)
#: The values of :data:`BUILT_IN_PARAMETERS` that a ``node_is_the_storage`` storage may have, as they ask for nothing: the default, written out.
SAME_AS_NONE: dict[str, str] = {"large_failure_method": WHOLE_FLOW}
#: ``{storage parameter: power of unit_conversion}`` of a built-in storage in its own unit of measure: its state
#: node is in the node's unit, so its amounts are × c (1) and its prices per storage unit ÷ c (-1).  Shares, counts,
#: years, choices and efficiencies are unchanged.
ROUND_TRIP_CONVERTED: dict[str, int] = {
    **{name: 1 for name in (
        "unit_size_energy", "unit_size_flow", "inflow", "invest_max_period", "invest_max_total",
        "invest_min_period", "invest_min_total", "retire_max_period", "retire_max_total", "retire_min_period",
        "retire_min_total", "cumulative_max_capacity", "cumulative_min_capacity")},
    **{name: -1 for name in (
        "invest_cost_energy", "fixed_cost_energy", "invest_cost_flow", "fixed_cost_flow", "life_extension_cost",
        "net_salvage_value", "other_operational_cost", "penalty_up", "penalty_down", "storage_state_reference_price",
        "storage_nested_shortfall_penalty",
        *ENERGY_CAPACITY_COEFFS, "constraint_state_coeff", "constraint_charge_coeff", *FLOW_CAPACITY_COEFFS)}}
#: ``{built-in storage parameter: (engine class, parameter)}``: the value the engine reads it as (on the internal
#: connection or state node; shapes, quantity types and time aggregation follow that parameter).
#: ``efficiency`` becomes the connection's efficiency (through a square root for a round trip).  (``availability`` is a node
#: parameter, :data:`NODE_PARAMETERS`; the connection takes the same value.)
BUILT_IN_ENGINE_PARAMETERS: dict[str, tuple[str, str]] = {
    "efficiency": ("connection", "efficiency"),
    "unit_size_flow": ("connection", "virtual_unitsize"), "invest_cost_flow": ("connection", "invest_cost"),
    "fixed_cost_flow": ("connection", "fixed_cost"), "other_operational_cost": ("connection", "other_operational_cost"),
    "is_non_synchronous": ("connection", "is_DC"), "large_failure_method": ("connection", "large_failure_method"),
    "inflow": ("node", "inflow"), "penalty_up": ("node", "penalty_up"), "penalty_down": ("node", "penalty_down"),
    "constraint_charge_coeff": ("connection__node", "constraint_flow_coeff"),
    "constraint_discharge_coeff": ("connection__node", "constraint_flow_coeff"),
    **{name: ("connection", engine) for name, engine in FLOW_CAPACITY_COEFFS.items()}}
#: The lifecycle parameters of a built-in storage that its connection copies (the plant has one lifecycle, §7).
#: ``life_extension_years`` only when the flow is tied: an extension extends the whole plant (the connection gets
#: ``life_extension_cost`` 0: the energy part's cost prices the extension).
CONNECTION_LIFECYCLE: tuple[str, ...] = (
    "discount_rate", "payback_time", "lifetime_technical", "lifetime_method", "end_of_life_method",
    "construction_lead_time", "construction_lead_time_method", "age_at_model_start", "build_year")
#: The connection's ``transfer_method`` of a loss-free storage without variable cost: one signed flow
#: (:func:`_signed_flow`).
SIGNED_FLOW = "no_losses_no_variable_cost"
#: The max holding time parameters (on the storage, or on a group of its ``group__storage``): a storage they act on
#: keeps two flows (no :data:`SIGNED_FLOW`) and uses its ``storage_state_reference_value`` as their baseline (no note
#: W-0319).
HOLDING_PARAMETERS: tuple[str, ...] = ("storage_max_advance_time", "storage_max_delay_time")


def held_storages(group_storage: Iterable[tuple[str, str]], holding_groups: Iterable[str]) -> set[str]:
    """The storages of the ``group__storage`` links ``(group, storage)`` whose group is one of *holding_groups* (the
    groups with a :data:`HOLDING_PARAMETERS` value): the *held* storages of :func:`build_storage_view`."""
    groups = set(holding_groups)
    return {storage for group, storage in group_storage if group in groups}


def state_node_name(storage: str) -> str:
    """The reserved name of the internal node that holds a built-in storage's state."""
    return f"{storage}{SEPARATOR}state"


def flow_connection_name(storage: str) -> str:
    """The reserved name of the internal connection that charges and discharges a built-in storage."""
    return f"{storage}{SEPARATOR}flow"


#: ``(class, element names)`` of an internal entity; ``(class, element names, parameter, value)`` of its value.
Entity = tuple[str, tuple[str, ...]]
Value = tuple[str, tuple[str, ...], str, Any]


@dataclass(frozen=True)
class BuiltInStorage:
    """The internal parts of one built-in storage (see the module docstring).

    ``flow``: its internal connection; ``entities`` / ``values``: the internal entities beside the state node (the
    connection and its arcs) and their parameter values (parsed); ``node_values``: the values the view writes on the
    state node (beside the storage parameters it maps by :data:`NODE_PARAMETERS`).  ``tied``: the flow capacity is
    invested and retired with the energy, ``tie_why`` why (W-0314); ``combined``: charge + discharge share the flow
    capacity (``combined_limit``); ``cost_sinks``: ``(connection, node)`` rows of :data:`CONNECTION_COST_SINK`;
    ``cost_unpaid``: the variable cost is only on a direction the storage does not have (W-0315);
    ``invest_method``: the connection's ``invest_method``.  ``directions``: the flows it has (``charge``,
    ``discharge``); ``coeff_sink``: its connection's ``constraint_flow_coeff`` lands only on the arc into each node
    (:data:`CONNECTION_COEFF_SINK`).  ``unit_size_energy``: the energy size in the state node's unit.
    ``state_conversion``: the factor c the storage's own values take on the state node (:func:`to_state_unit`): its
    ``unit_conversion``."""
    storage: str
    node: str
    state: str
    flow: str
    entities: tuple[Entity, ...]
    values: tuple[Value, ...]
    node_values: Mapping[str, Any]
    unit_size_energy: float
    tied: bool
    tie_why: str
    combined: bool
    cost_sinks: tuple[tuple[str, str], ...]
    cost_unpaid: bool
    invest_method: str | None
    directions: frozenset[str] = frozenset({"charge", "discharge"})
    coeff_sink: bool = False
    state_conversion: float = 1.0

    def profile_link(self, target: str, profile: str) -> tuple[str, tuple[str, ...], str | None]:
        """``(engine class, its elements, the node the arcs end in or None)`` of a ``storage__profile`` link with
        *profile_target* *target* (a direction the storage has; the state otherwise): the charge measured into the
        storage, the discharge at the node, each on the connection's arc into that node only
        (:data:`CONNECTION_PROFILE_SINK`)."""
        if target == "state":
            return ("node__profile", (self.state, profile), None)
        return ("connection__profile", (self.flow, profile), self.state if target == "charge" else self.node)


@dataclass(frozen=True)
class StorageView:
    """The storages of one scenario as the engine sees them.

    ``node_of``: ``{storage: node}`` of the ``node_is_the_storage`` storages (their state is on that node).
    ``built_in``: ``{storage: its internal parts}`` of the built-in storages.  ``profile_links``: ``{(storage,
    profile): (engine class, its elements, profile_method, sink node or None)}`` of the ``storage__profile`` links
    of these storages (:meth:`BuiltInStorage.profile_link`).  ``reserve_links``: ``{(reserve, upDown, storage):
    (reserve, upDown, connection, node)}`` of the ``reserve__upDown__storage`` links: the
    ``reserve__upDown__connection__node`` of the storage's connection at its node (:func:`_reserve_links`).
    ``flow_group_links``: ``{(flowGroup, storage): (flowGroup, connection, node)}`` of the ``flowGroup__storage``
    links: the ``flowGroup__connection__node`` of the storage's connection at its node (:func:`_flow_group_links`)."""
    node_of: Mapping[str, str] = field(default_factory=dict)
    built_in: Mapping[str, BuiltInStorage] = field(default_factory=dict)
    profile_links: Mapping[tuple[str, str], tuple[str, tuple[str, ...], str, str | None]] = field(
        default_factory=dict)
    reserve_links: Mapping[tuple[str, str, str], tuple[str, str, str, str]] = field(default_factory=dict)
    flow_group_links: Mapping[tuple[str, str], tuple[str, str, str]] = field(default_factory=dict)

    @property
    def internal_of(self) -> dict[str, tuple[str, ...]]:
        """``{storage: its internal entities}`` of the built-in storages (hidden by the outputs)."""
        return {s: (b.state, b.flow) for s, b in self.built_in.items()}

    def storage_nodes(self) -> set[str]:
        return set(self.node_of.values())

    def storage_of(self) -> dict[str, str]:
        """``{engine entity: storage}``: the node of a ``node_is_the_storage`` storage, and the state node and
        connection of a built-in storage, each to its storage (the name a message about the storage gives)."""
        out = {node: s for s, node in self.node_of.items()}
        for s, b in self.built_in.items():
            out.update(dict.fromkeys((b.state, b.flow), s))
        return out

    def state_node_of(self) -> dict[str, str]:
        """``{storage: the node that holds its state}`` (:data:`STORAGE_STATE_NODE`): for ``node_is_the_storage``
        its node, for a built-in storage its internal state node.  The storage parameters, profiles and group
        memberships go to that node."""
        return dict(sorted({**self.node_of, **{s: b.state for s, b in self.built_in.items()}}.items()))


# -- values: constants and maps ------------------------------------------------------------------------------------


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_map(value) -> bool:
    """Whether *value* is a map: the input object's (the engine reader) or Spine's (the input derivation)."""
    from spinedb_api import Map

    return isinstance(value, (MapValue, Map))


def _with_values(value, values: list):
    """The map *value* with other *values*; its keys and index name are kept (a map of the input object keeps the key
    list too, and its new numbers are in a table: :meth:`~flextool.input_data.MapView.with_values`)."""
    if isinstance(value, MapView):
        return value.with_values(values)
    if isinstance(value, MapValue):
        return MapValue(value.index_name, value.key_type, value.indexes, values)
    return type(value)(list(value.indexes), values, index_name=value.index_name)


def _leaves(value) -> list[float]:
    """The numbers of a constant or a (nested) map."""
    if _is_map(value):
        return [x for v in value.values for x in _leaves(v)]
    return [float(value)] if _is_number(value) else []


def map_depth(value) -> int:
    """The number of index levels of *value* (0 for a constant)."""
    return 1 + max((map_depth(v) for v in value.values), default=0) if _is_map(value) else 0


def _apply(value, fn):
    """*fn* of every number of *value* (a constant or a nested map; keys and index names kept)."""
    if _is_map(value):
        return _with_values(value, [_apply(v, fn) for v in value.values])
    return fn(float(value))


def takes_stochastic_time(name: str) -> bool:
    """Whether the storage parameter *name* takes a stochastic-time map: one the state node reads as a node parameter
    that takes it (availability, inflow, penalties).  The built-in connection's own parameters do not (it is in no
    ``include_stochastics`` group), and a built-in storage's availability, which its connection takes too, does not
    (:func:`_shared`)."""
    from flextool.engine.input._param_shapes import STOCHASTIC_TIME_PARAMS

    return ("node", NODE_PARAMETERS.get(name, name)) in STOCHASTIC_TIME_PARAMS


def to_state_unit(name: str, value, conversion: float):
    """The storage parameter *name*'s *value* in its state node's unit: × or ÷ *conversion*
    (:data:`ROUND_TRIP_CONVERTED`; a ``BuiltInStorage.state_conversion``), else unchanged."""
    power = ROUND_TRIP_CONVERTED.get(name)
    if conversion == 1.0 or power is None or value is None or isinstance(value, str):
        return value
    return _apply(value, (lambda x: x * conversion) if power > 0 else (lambda x: x / conversion))


def fee_to_state_unit(value, conversion: float):
    """A ``storage__profile`` compliance fee (:data:`PROFILE_FEES`) of a built-in storage's state or charge, from
    the storage's unit to its state node's (the node's) unit: a price ÷ *conversion*; in a fee ladder (a map level
    named ``tier``) the tiers' ``quantity`` × *conversion* and their ``price`` ÷ *conversion*."""
    if conversion == 1.0 or value is None or isinstance(value, str):
        return value

    def convert(v, in_ladder: bool, key):
        if _is_map(v):
            inner = in_ladder or v.index_name == "tier"
            return _with_values(v, [convert(x, inner, k) for k, x in zip(v.indexes, v.values)])
        x = float(v)
        return x * conversion if in_ladder and key == "quantity" else x / conversion

    return convert(value, False, None)


def investment_tie(given: Mapping[str, Any]) -> tuple[bool, str]:
    """``(tied, why)``: whether the flow capacity of a built-in storage is invested and retired together with its
    energy, from the parameters *given* (explicit values).  ``tie_energy_power_ratio_method`` decides when given:
    ``tie_by_unit_size`` ties them (each invest cost then applies to its part of the tied unit), ``not_tied``
    does not.  Without it, an energy part without ``invest_cost_energy`` ties the flow (one plant,
    priced by ``invest_cost_flow``); with it, the flow is invested on its own only with its own
    ``invest_cost_flow``.  Fixed costs do not decide: each part pays its own on its own capacity.  Retirement follows
    the tie."""
    method = given.get(TIE_METHOD)
    if method == TIE_BY_UNIT_SIZE:
        return True, f"{TIE_METHOD} {TIE_BY_UNIT_SIZE}: in the ratio of the unit sizes"
    if method == NOT_TIED:
        return False, f"{TIE_METHOD} {NOT_TIED}: each part on its own"
    energy, own = given.get("invest_cost_energy") is not None, given.get("invest_cost_flow") is not None
    if energy and own:
        return False, "invest_cost_energy and invest_cost_flow: each part on its own"
    if energy:
        return True, "no invest_cost_flow: the flow follows the energy"
    if own:
        return True, "no invest_cost_energy: one plant, priced by invest_cost_flow"
    return True, "no invest cost: one plant"


def _known_tie(storage: str, given: Mapping[str, Any], errors: list[str]) -> bool:
    """Whether ``tie_energy_power_ratio_method`` is absent or a value this FlexTool knows (else an error)."""
    tie = given.get(TIE_METHOD)
    if tie is not None and tie not in (TIE_BY_UNIT_SIZE, NOT_TIED):
        errors.append(f"storage {storage} has {TIE_METHOD} {tie}, which this FlexTool does not know.")
        return False
    return True


def _tie_advice(given: Mapping[str, Any], flow_costs: str) -> str:
    """How to invest every part together, for the life-extension error."""
    if given.get(TIE_METHOD) == NOT_TIED:
        return f"set {TIE_METHOD} {TIE_BY_UNIT_SIZE} instead of {NOT_TIED}"
    return f"set {TIE_METHOD} {TIE_BY_UNIT_SIZE}, or give no {flow_costs} beside invest_cost_energy"


def _signed_flow(method: str, rte: list[float], cost, cost_method: str) -> bool:
    """Whether a built-in storage's connection is one signed flow (:data:`SIGNED_FLOW`): *method*
    ``round_trip_simultaneous_allowed``, an ``efficiency`` of 1 in every value (*rte*: its numbers) and no
    variable cost (*cost* absent or 0 in every value, or *cost_method* none).  Only then is the signed flow the same
    model: its forward and back parts may both be positive in a step, as the two flows of
    ``round_trip_simultaneous_allowed`` may at no loss; ``round_trip_combined_limit`` and ``round_trip_exclusive_mip``
    limit them together, which rows that count each direction (a non-synchronous limit) would see."""
    if method != ROUND_TRIP_SIMULTANEOUS_ALLOWED or any(x != 1.0 for x in rte):
        return False
    return cost is None or cost_method == "none" or all(x == 0.0 for x in _leaves(cost))


def _flow_invest_method(method: str | None) -> str | None:
    """The connection's ``invest_method`` for the storage's *method*: what it allows, without limits (the
    energy side's limits bind the storage)."""
    if method is None or method == "not_allowed":
        return method
    invest = method.startswith("invest") or method == "cumulative_limits"
    retire = "retire" in method or method == "cumulative_limits"
    return "invest_retire_no_limit" if invest and retire else "invest_no_limit" if invest else "retire_no_limit"


#: The directions each built-in ``storage_method`` has, and the directions each ``other_operational_cost_method``
#: charges.
DIRECTIONS: dict[str, frozenset[str]] = {
    **dict.fromkeys((ROUND_TRIP_COMBINED_LIMIT, ROUND_TRIP_SIMULTANEOUS_ALLOWED, ROUND_TRIP_EXCLUSIVE_MIP),
                    frozenset({"charge", "discharge"})),
    CHARGE_ONLY: frozenset({"charge"}), DISCHARGE_ONLY: frozenset({"discharge"})}
PAYING: dict[str, frozenset[str]] = {
    "discharge_only": frozenset({"discharge"}), "charge_only": frozenset({"charge"}),
    "both_directions": frozenset({"charge", "discharge"}), "none": frozenset()}


def _shared(storage: str, method: str, given: Mapping[str, Any], value, errors: list[str]) -> dict[str, Any] | None:
    """The built-in storage's (*method*, a :data:`BUILT_IN_METHODS` member) choices and shared values:
    ``cost_method``, the paying directions
    ``paying`` (∩ the ones the storage has), ``cost_unpaid``, ``availability`` (the storage's: the connection takes
    the share the state node takes), the connection's ``invest_method`` and ``lifecycle`` values
    (``life_extension_years`` added by the caller when the flow is tied), and the state node's ``node_values``."""
    if not _known_tie(storage, given, errors):
        return None
    lacking = [f"constraint_{p}_coeff" for p in ("charge", "discharge")
               if p not in DIRECTIONS[method] and given.get(f"constraint_{p}_coeff") is not None]
    if lacking:
        errors.append(f"storage {storage} is {method}, which has no "
                      f"{'charge' if 'charge' not in DIRECTIONS[method] else 'discharge'}: remove "
                      f"{', '.join(lacking)}.")
        return None
    cost_method = str(value("other_operational_cost_method") or "discharge_only")
    paying = PAYING[cost_method] & DIRECTIONS[method]
    cost_given = given.get("other_operational_cost") is not None and cost_method != "none"
    avail = value("availability")
    if map_depth(avail) > 2:
        errors.append(f"storage {storage}: a built-in storage's availability takes a constant, period, time or "
                      "period+time value (it also scales the flow capacity, which takes no stochastic time).")
        return None
    lifecycle = {name: value(name) for name in CONNECTION_LIFECYCLE if value(name) is not None}
    node_values: dict[str, Any] = {}
    inflow = given.get("inflow")
    signs = _leaves(inflow) if inflow is not None else []
    up, down = any(x < 0.0 for x in signs), any(x > 0.0 for x in signs)
    # follow_quantity needs the upward slack: it fills a hard floor the storage cannot reach.
    up = up or value("storage_nested_method") == "follow_quantity"
    node_values["penalty_method"] = {(True, True): "regular", (True, False): "up_only", (False, True): "down_only",
                                     (False, False): "off"}[(up, down)]
    if inflow is not None:
        node_values["inflow"] = inflow
    for name in ("penalty_up", "penalty_down"):
        if value(name) is not None:
            node_values[name] = value(name)
    return {"cost_method": cost_method, "paying": paying, "cost_given": cost_given,
            "cost_unpaid": cost_given and not paying, "availability": 1.0 if avail is None else avail,
            "invest_method": _flow_invest_method(value("invest_method")), "lifecycle": lifecycle,
            "node_values": node_values}


def _built_in(storage: str, method: str, node: str, given: Mapping[str, Any], value, errors: list[str],
              conversion: float = 1.0, flow_profiles: bool = False, holding: bool = False) -> BuiltInStorage | None:
    """The internal parts of the built-in storage *storage* (``storage_method`` *method*) on *node*; *given*: its
    explicit values, *value*:
    ``name -> resolved value`` (explicit, else the storage default), both in the storage's unit; *conversion*: its
    ``unit_conversion`` (the parts are in the node's unit, :func:`to_state_unit`); *flow_profiles*: a profile limits
    its charge or discharge; *holding*: a max holding time acts on it (two flows, never the signed flow).  Appends to
    *errors* and returns ``None`` on an input error."""
    raw_value = value
    given = {name: to_state_unit(name, v, conversion) for name, v in given.items()}

    def value(name: str):
        return to_state_unit(name, raw_value(name), conversion)

    sizes = {k: given.get(k) for k in ("unit_size_energy", "unit_size_flow")}
    bad = [k for k, v in sizes.items() if not _is_number(v) or not v > 0.0]
    if bad:
        errors.append(f"storage {storage} ({method}) has no {' and no '.join(bad)} above 0: it needs both its energy "
                      "size unit_size_energy (MWh) and its flow size unit_size_flow (MW).")
        return None
    if not _known_tie(storage, given, errors):
        return None
    eff = value("efficiency")
    eff = 1.0 if eff is None else eff
    leaves = _leaves(eff)
    if not leaves or any(not 0.0 < x <= 1.0 for x in leaves):
        errors.append(f"storage {storage}: efficiency must be in (0, 1] in every period and step.")
        return None
    tied, why = investment_tie(given)
    if not tied and given.get("life_extension_years") is not None:
        errors.append(f"storage {storage}: life_extension_years extends the whole storage, so its energy and flow "
                      f"must be invested together ({_tie_advice(given, 'invest_cost_flow')}).")
        return None
    shared = _shared(storage, method, given, value, errors)
    if shared is None:
        return None
    state, flow = state_node_name(storage), flow_connection_name(storage)
    elements = (flow, state, node) if method == DISCHARGE_ONLY else (flow, node, state)
    coeffs = {p: given.get(f"constraint_{p}_coeff") for p in ("charge", "discharge")
              if given.get(f"constraint_{p}_coeff") is not None}
    # A profile, a coefficient on one direction or a max holding time needs each direction's own arc.
    signed = (not flow_profiles and not coeffs and not holding
              and _signed_flow(method, leaves, given.get("other_operational_cost"), shared["cost_method"]))
    # A round trip loses √efficiency each way; a one-way storage loses efficiency on its one direction.
    one_way = len(DIRECTIONS[method]) == 1
    conn: dict[str, Any] = {"efficiency": eff if one_way else _apply(eff, math.sqrt),
                            "virtual_unitsize": float(sizes["unit_size_flow"]),
                            "availability": shared["availability"],
                            "transfer_method": SIGNED_FLOW if signed else TRANSFER_METHOD[method],
                            "is_DC": str(value("is_non_synchronous") or "no")}
    if (failure := value("large_failure_method")) is not None:
        conn["large_failure_method"] = str(failure)
    count = given.get("number_of_existing_storages")
    if count is not None:
        conn["existing"] = count
    for src, dst in (("invest_cost_flow", "invest_cost"), ("fixed_cost_flow", "fixed_cost"),
                     *FLOW_CAPACITY_COEFFS.items()):
        if given.get(src) is not None:
            conn[dst] = given[src]
    if shared["invest_method"] is not None:
        conn["invest_method"] = shared["invest_method"]
    conn.update(shared["lifecycle"])
    if tied and value("life_extension_years") is not None:
        # The extension is priced on the energy part (life_extension_cost per kWh); the flow follows it at no cost
        # of its own (storageExtendTie).
        conn["life_extension_years"] = value("life_extension_years")
        conn["life_extension_cost"] = 0.0
    sinks: tuple[tuple[str, str], ...] = ()
    if shared["cost_given"]:
        conn["other_operational_cost"] = given["other_operational_cost"]
        if shared["cost_method"] != "both_directions":
            sinks = ((flow, {"discharge_only": node, "charge_only": state}[shared["cost_method"]]),)
    # A coefficient of the charge on the connection's end at the state node, of the discharge on its end at the node;
    # each lands only on the arc into that end (CONNECTION_COEFF_SINK).
    ends = {p: (flow, state if p == "charge" else node) for p in coeffs}
    return BuiltInStorage(
        storage=storage, node=node, state=state, flow=flow,
        entities=(("connection", (flow,)), ("connection__node__node", elements),
                  *(("connection__node", ends[p]) for p in coeffs)),
        values=(*(("connection", (flow,), name, v) for name, v in conn.items()),
                *(("connection__node", ends[p], "constraint_flow_coeff", v) for p, v in coeffs.items())),
        node_values=shared["node_values"], unit_size_energy=float(sizes["unit_size_energy"]),
        tied=tied, tie_why=why, combined=method == ROUND_TRIP_COMBINED_LIMIT and not signed, cost_sinks=sinks,
        cost_unpaid=shared["cost_unpaid"], invest_method=shared["invest_method"], directions=DIRECTIONS[method],
        coeff_sink=bool(coeffs), state_conversion=conversion)


def build_storage_view(*, storages: Iterable[str], links: Iterable[tuple[str, str]], methods: Mapping[str, str],
                       node_types: Mapping[str, str], unit_sizes: Mapping[str, Any],
                       label_paths: Mapping[str, Mapping[str, tuple]] | None = None,
                       values: Mapping[str, Mapping[str, Any]] | None = None,
                       defaults: Mapping[str, Any] | None = None, entity_names: Iterable[str] = (),
                       node_units: Mapping[str, Any] | None = None,
                       profile_links: Mapping[tuple[str, str], tuple[str, str]] | None = None,
                       reserve_links: Iterable[tuple[str, str, str]] = (),
                       flow_group_links: Iterable[tuple[str, str]] = (),
                       held: Iterable[str] = (), warn: bool) -> StorageView:
    """The :class:`StorageView` of the active *storages*, their active ``storage__node`` *links* ``(storage,
    node)``, their resolved ``storage_method`` (*methods*), the resolved ``node_type`` of every node
    (*node_types*), their explicit ``unit_size_energy`` (*unit_sizes*), the raw ``index_name`` path of each
    explicit storage value (*label_paths*: ``{parameter: {storage: path}}``, ``()`` for a constant), the explicit
    storage values (*values*: ``{parameter: {storage: parsed value}}``), the storage definitions' defaults
    (*defaults*), the names of the user's nodes, units and connections (*entity_names*, for the reserved names),
    the explicit ``unit_of_measure`` of the nodes (*node_units*; none: MWh) and the active ``storage__profile``
    links with their resolved ``profile_target`` and ``profile_method`` (*profile_links*: ``{(storage, profile):
    (target, method)}``), the active ``reserve__upDown__storage`` links (*reserve_links*), the active
    ``flowGroup__storage`` links (*flow_group_links*) and the storages a
    group's max holding time acts on (*held*: in a ``group__storage`` of a group with a :data:`HOLDING_PARAMETERS`
    value).

    Raises :class:`FlexToolConfigError` (all errors in one message) for a storage linked to more than one node, a
    storage on a node that is not a ``balance`` node, more than one ``node_is_the_storage`` storage on a node, a
    ``node_is_the_storage`` storage without a ``unit_size_energy`` above 0 or with a built-in parameter, a built-in
    storage whose sizes, efficiency or availability are not valid (:func:`_built_in`) or whose internal name a
    user entity has, a ``unit_conversion`` not above 0, a
    ``node_is_the_storage`` storage whose ``unit_of_measure`` is not its node's, a ``storage__profile`` link
    whose ``profile_target`` is unknown, is the charge or discharge of a ``node_is_the_storage`` storage or is a
    direction the storage does not have, a charge or discharge coefficient of a direction the storage does not have,
    a reserve or a flow-group membership of a ``node_is_the_storage`` storage,
    and a storage value whose shape its ``PARAM_ALLOWED_SHAPES`` entry does not allow (the same message as the node
    and unit checks; a map deeper than period × time of a stochastic-time parameter is left to the reader's
    stochastic-time check).  A storage with no active node is left out with warning W-0313 when *warn* (the input
    derivation warns; the cascade reader, which reads the same scenario, does not); so is note W-0314 (how a
    built-in storage invests), warning W-0315 (a cost on a direction the storage does not have), warning W-0317 (a built-in storage in another unit than its node's without a
    ``unit_conversion``, or with a ``unit_conversion`` other than 1 but no ``unit_of_measure``) and note W-0319 (a
    ``storage_state_reference_value`` the engine does not use: another ``storage_solve_horizon_method``, or an end fixed
    by ``storage_start_end_method`` or tied to the start by ``storage_binding_method``; not for a storage a max holding
    time acts on, whose baseline it is)."""
    from flextool import units_of_measure as uom
    from flextool.engine.input._solve_state import FlexToolConfigError

    from flextool.engine.input._param_shapes import (
        PARAM_ALLOWED_SHAPES,
        entity_label_path_error,
    )

    values = values or {}
    defaults = defaults or {}
    profile_links = profile_links or {}
    flow_profiles = {storage for (storage, _f), (target, _m) in profile_links.items() if target != "state"}
    held = set(held)
    taken = set(entity_names)
    errors: list[str] = []
    misshaped: set[tuple[str, str]] = set()
    for name, paths in sorted((label_paths or {}).items()):
        if ("storage", name) not in PARAM_ALLOWED_SHAPES or not paths:
            continue
        stochastic = takes_stochastic_time(name)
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
    unconverted: dict[str, str] = {}
    reference_unused: dict[str, tuple[str, str]] = {}
    node_units = node_units or {}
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
        holding = storage in held or any(given.get(name) is not None for name in HOLDING_PARAMETERS)
        if given.get("storage_state_reference_value") is not None and not holding:
            why = _reference_unused_why(lambda n: given.get(n, defaults.get(n)))
            if why is not None:
                reference_unused[storage] = why
        method = methods.get(storage, NODE_IS_THE_STORAGE)
        own_unit = given.get("unit_of_measure")
        node_unit = uom.normalise(node_units.get(node))
        other_unit = own_unit is not None and uom.normalise(own_unit) != node_unit
        if method in BUILT_IN_METHODS:
            conversion = given.get("unit_conversion")
            if conversion is not None and (not _is_number(conversion) or not conversion > 0.0):
                errors.append(f"storage {storage}: unit_conversion must be above 0 (units of node {node} per unit of "
                              "the storage).")
                continue
            if conversion is None and other_unit:
                unconverted[storage] = f"unit_of_measure {uom.normalise(own_unit)} on node {node} in {node_unit}"
            elif own_unit is None and conversion not in (None, 1.0):
                unconverted[storage] = f"unit_conversion {conversion:g} without a unit_of_measure"
            for name in (state_node_name(storage), flow_connection_name(storage)):
                if name in taken:
                    errors.append(f"storage {storage}: the name {name} of its internal part is taken by a node, unit "
                                  "or connection of the database; rename that entity or the storage.")
            part = _built_in(storage, method, node, {**given, "unit_size_energy": unit_sizes.get(storage)}, lambda n: (
                given[n] if n in given else defaults.get(n)), errors, 1.0 if conversion is None else float(conversion),
                flow_profiles=storage in flow_profiles, holding=holding)
            if part is None:
                continue
            # The state node is in its node's unit; none written when the node has none (MWh).
            state_unit = node_units.get(node)
            if state_unit is not None:
                part = replace(part, node_values={**part.node_values, "unit_of_measure": state_unit})
            built_in[storage] = part
            continue
        if method != NODE_IS_THE_STORAGE:
            errors.append(f"storage {storage} has storage_method {method}, which this FlexTool does not know.")
            continue
        extra = sorted(name for name in BUILT_IN_PARAMETERS if name in given and (name, given[name]) not in SAME_AS_NONE.items())
        if extra:
            errors.append(f"storage {storage} is node_is_the_storage, which takes no {', '.join(extra)} (they belong "
                          "to the built-in storage methods; its node's units and connections charge and discharge "
                          "it).")
            continue
        if other_unit:
            errors.append(f"storage {storage} has unit_of_measure {uom.normalise(own_unit)}, but its node {node} is in "
                          f"{node_unit}: a node_is_the_storage storage is in its node's unit (set unit_of_measure on "
                          "the node, or remove it from the storage).")
            continue
        size = unit_sizes.get(storage)
        if not _is_number(size) or not size > 0.0:
            errors.append(f"storage {storage} has no unit_size_energy above 0 (the energy capacity of one unit, "
                          "MWh); give it one.")
            continue
        node_of[storage] = node
    links = _profile_links(profile_links, node_of, built_in, errors)
    reserves = _reserve_links(reserve_links, node_of, built_in, errors)
    flow_groups = _flow_group_links(flow_group_links, node_of, built_in, errors)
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
            if part.invest_method not in (None, "not_allowed"):
                how = ("invested together" if part.tied else "invested separately") + f" ({part.tie_why})"
                run_warnings.note("W-0314", [storage], how=how)
            if part.cost_unpaid:
                run_warnings.warn("W-0315", storage)
        for storage, detail in unconverted.items():
            run_warnings.warn("W-0317", storage, details={storage: detail})
        for method in sorted({method for method, _why in reference_unused.values()}):
            group = {s: why for s, (m, why) in reference_unused.items() if m == method}
            run_warnings.note("W-0319", sorted(group), method=method, details=group)
    return StorageView(node_of=dict(sorted(node_of.items())), built_in=dict(sorted(built_in.items())),
                       profile_links=links, reserve_links=reserves, flow_group_links=flow_groups)


#: ``storage_start_end_method`` values that fix the end of the model, and ``storage_binding_method`` values that tie
#: the end to the start: the engine drops the use_reference_value end pin of such a storage
#: (``preprocess.params._derived._storage.storage_use_reference_value_from_source``; in a solve with representative
#: periods only the forward chain takes it, ``model.core._rp_storage``).
_END_FIXED = ("fix_end", "fix_start_end")
_END_TIED = ("bind_within_solve", "bind_within_period", "bind_within_timeblock", "bind_within_solve_blended_weights",
             "bind_within_period_blended_weights", "bind_intraperiod_blocks")


def _reference_unused_why(value: Callable[[str], Any]) -> tuple[str, str] | None:
    """``(method, why)``: the method that makes the engine not use the ``storage_state_reference_value`` of a storage
    whose parameter values (its own, else the class default) *value* gives, and why, for note W-0319; ``None`` when it
    uses it."""
    horizon = value("storage_solve_horizon_method") or "free"
    if horizon != "use_reference_value":
        return horizon, f"storage_solve_horizon_method {horizon} is not use_reference_value"
    start_end = value("storage_start_end_method")
    if start_end in _END_FIXED:
        return start_end, f"storage_start_end_method {start_end} fixes the end of the model"
    binding = value("storage_binding_method")
    if binding in _END_TIED:
        return binding, f"storage_binding_method {binding} ties the end to the start" + (
            " (except where a rolling_window solve holds the last period in part)"
            if binding == "bind_intraperiod_blocks" else "")
    return None


def _reserve_links(reserve_links: Iterable[tuple[str, str, str]], node_of: Mapping[str, str],
                   built_in: Mapping[str, BuiltInStorage], errors: list[str]
                   ) -> dict[tuple[str, str, str], tuple[str, str, str, str]]:
    """Where each ``reserve__upDown__storage`` link of the storages in the view goes
    (:attr:`StorageView.reserve_links`), appending the errors of a link on a ``node_is_the_storage`` storage (its
    node's units and connections provide its reserves).

    The link is :data:`CONNECTION_RESERVE_CLASS` of the storage's connection at the storage's node (its
    ``storage__node``), with every parameter (the connection's net position: the free capacity towards the node plus
    the flow it can stop)."""
    out: dict[tuple[str, str, str], tuple[str, str, str, str]] = {}
    for link in sorted(set(reserve_links)):
        reserve, ud, storage = link
        shown = f"{STORAGE_RESERVE_CLASS} ({', '.join(link)})"
        if storage in node_of:
            errors.append(f"{shown}: storage {storage} is node_is_the_storage, whose reserves come from the units and "
                          "connections of its node (give them the reserve).")
            continue
        part = built_in.get(storage)
        if part is None:
            continue
        out[link] = (reserve, ud, part.flow, part.node)
    return out


def _flow_group_links(flow_group_links: Iterable[tuple[str, str]], node_of: Mapping[str, str],
                      built_in: Mapping[str, BuiltInStorage], errors: list[str]
                      ) -> dict[tuple[str, str], tuple[str, str, str]]:
    """Where each ``flowGroup__storage`` link of the storages in the view goes (:attr:`StorageView.flow_group_links`):
    :data:`CONNECTION_FLOW_GROUP_CLASS` of the storage's connection at its node.  A link on a ``node_is_the_storage``
    storage is an error: that storage has no flows of its own."""
    out: dict[tuple[str, str], tuple[str, str, str]] = {}
    for link in sorted(set(flow_group_links)):
        group, storage = link
        if storage in node_of:
            errors.append(f"{STORAGE_FLOW_GROUP_CLASS} ({group}, {storage}): storage {storage} is node_is_the_storage, "
                          "which has no flows of its own; put the flows of its units and connections in the group "
                          "instead (flowGroup__unit__node, flowGroup__connection__node), e.g. a hydro reservoir's "
                          "turbine as (turbine, electricity node).")
            continue
        part = built_in.get(storage)
        if part is None:
            continue
        out[link] = (group, part.flow, part.node)
    return out


def _profile_links(profile_links: Mapping[tuple[str, str], tuple[str, str]], node_of: Mapping[str, str],
                   built_in: Mapping[str, BuiltInStorage], errors: list[str]
                   ) -> dict[tuple[str, str], tuple[str, tuple[str, ...], str, str | None]]:
    """``{(storage, profile): (engine class, its elements, profile_method, sink node or None)}`` of the
    ``storage__profile`` links of the storages in the view (:attr:`StorageView.profile_links`); appends the errors
    of a link whose target the storage cannot take."""
    out: dict[tuple[str, str], tuple[str, tuple[str, ...], str, str | None]] = {}
    for (storage, profile), (target, method) in sorted(profile_links.items()):
        shown = f"storage__profile ({storage}, {profile})"
        if target not in PROFILE_TARGETS:
            errors.append(f"{shown} has profile_target {target}, which this FlexTool does not know.")
            continue
        if storage in node_of:
            if target != "state":
                errors.append(f"{shown} has profile_target {target}, but storage {storage} is node_is_the_storage: "
                              "the units and connections of its node charge and discharge it (give them the "
                              "profile).")
                continue
            out[(storage, profile)] = ("node__profile", (node_of[storage], profile), method, None)
            continue
        part = built_in.get(storage)
        if part is None:
            continue
        if target != "state" and target not in part.directions:
            kind = CHARGE_ONLY if "charge" in part.directions else DISCHARGE_ONLY
            errors.append(f"{shown} has profile_target {target}, but storage {storage} is {kind} (it does not "
                          f"{target}).")
            continue
        cls, elements, sink = part.profile_link(target, profile)
        out[(storage, profile)] = (cls, elements, method, sink)
    return out
