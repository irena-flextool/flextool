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
* ``storage__profile(S, p)`` (``profile_target`` state) → ``node__profile(X, p)``, its ``profile_method`` and
  compliance fees (:data:`PROFILE_FEES`) with it;
* ``group__storage(g, S)`` → ``group__storage_node(g, X)``: X counted in g's investment, retirement and cumulative
  capacity limits (``group_entity``), once even when ``group__node(g, X)`` also exists.

A built-in storage S on node X becomes internal entities with reserved names (:func:`state_node_name`,
:func:`flow_connection_name`, :func:`charge_unit_name`, :func:`discharge_unit_name`; D16):

* node ``S|state`` (``node_type`` storage) takes S's parameters as above, its ``inflow`` and penalties, and a
  ``penalty_method`` from the sign of the inflow (a slack only on the side the inflow needs; the upward one also
  with ``storage_nested_method`` follow_quantity, whose hard floor it fills where the floor cannot be reached);
* ``round_trip``: connection ``S|flow`` X → ``S|state`` (``S|state`` → X for ``discharge_only``) charges and
  discharges it: efficiency √``round_trip_efficiency``, unit size the flow size, the ``*_flow`` costs,
  ``other_operational_cost``, the lifecycle values of S and an ``invest_method`` without limits (the limits are the
  energy side's).  A ``simultaneous_allowed`` storage with ``round_trip_efficiency`` 1 and no variable cost gets one
  signed flow instead (``no_losses_no_variable_cost``, :func:`_signed_flow`), unless a max holding time acts on it
  (:data:`HOLDING_PARAMETERS`, its own or a group's: its rows count the charge and the discharge apart);
* ``separate``: unit ``S|charge`` (input X, output ``S|state``; ``charge_efficiency``, ``unit_size_charge``, the
  ``*_charge`` costs) and unit ``S|discharge`` (input ``S|state``, output X; ``discharge_efficiency``,
  ``unit_size_discharge``, the ``*_discharge`` costs), each with the lifecycle of S and an ``invest_method`` without
  limits; ``other_operational_cost`` on the output arc of each paying unit.  ``charge_only`` / ``discharge_only``
  build one of them.

A built-in storage's charge and discharge (measured into the storage and at the node, D46) take profiles and user
constraint coefficients on its internal parts: a ``storage__profile`` link with ``profile_target`` charge or
discharge becomes ``unit__node__profile`` on the unit's output arc (``separate``), or ``connection__profile`` kept
to the arc into ``S|state`` or X by :data:`CONNECTION_PROFILE_SINK` (``round_trip``; :attr:`StorageView.profile_links`),
with the link's ``profile_method`` and compliance fees; ``constraint_charge_coeff`` / ``constraint_discharge_coeff`` become the ``constraint_flow_coeff`` of that output arc,
or of ``connection__node(S|flow, S|state)`` / ``(S|flow, X)`` with :data:`CONNECTION_COEFF_SINK`.  Either turns off
the signed-flow shortcut (it has no arc of its own for each direction).  The flow capacities take user-constraint
coefficients as the energy does (:data:`FLOW_CAPACITY_COEFFS`: in service, coming online, retired): they become the
``constraint_capacity_coeff`` / ``_invested_`` / ``_retired_`` of the connection or of each unit.

Energy and flow capacities are invested and retired together (``storage__tie``) as :func:`investment_tie` decides:
``tie_energy_power_ratio_method`` when given, else the invest costs (D48).

A built-in storage may be in its own ``unit_of_measure`` (e.g. kg on an electricity node in MWh) with
``unit_conversion`` c (node units per storage unit, lossless, default 1; D26, D49):

* ``separate``: ``S|state`` is in the storage's unit and the units carry c: ``S|charge`` has efficiency η_c / c
  (storage units out per node unit in), ``S|discharge`` η_d · c (node units out per storage unit in); the
  ``other_operational_cost`` per storage unit is ÷ c on the discharging unit's output (in the node's unit);
* ``round_trip``: ``S|state`` is in the node's unit (one connection has one efficiency for both directions, so it
  cannot convert): the storage's amounts are × c and its prices per storage unit ÷ c (:data:`ROUND_TRIP_CONVERTED`,
  :func:`to_state_unit`), on the state node and on the connection; the outputs divide them back, and a group's
  investment, retirement and cumulative limits count the state node's capacity ÷ c (``storage_group_scale``).

``S|state`` takes the unit it is in as its ``unit_of_measure`` (the node's for ``round_trip``, the storage's for
``separate``) when one is given, so that the unit checks see the right unit.

For each ``group__node(g, X)``, ``group__follow_node(g, S|state)`` (:data:`GROUP_FOLLOW_NODE`): the state node
is in X's stochastic branches, coarse step and decomposition region, and in no other role of g.

A connection measures an arc at its receiving end and a unit at its output, so the charge is measured into the
storage and the discharge at the node (D46).  Internal classes carry what the node, unit and connection vocabulary
cannot: the energy / flow investment tie (``storage__tie``), the combined charge + discharge limit
(``storage__combined_limit``), the exclusive charge or discharge of a ``separate`` storage (``storage__exclusive``)
and the arcs of a connection that pay its variable cost (``connection__cost_sink``).

Storage names never become engine axis values: for ``node_is_the_storage`` the LP keeps the node's name.  The
in-memory test reader (``InMemoryReader``) is below the view: unit tests write the node vocabulary.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

#: The storage method whose node is the storage.
NODE_IS_THE_STORAGE = "node_is_the_storage"
#: The built-in storage method with one round-trip efficiency (an internal state node and connection).
ROUND_TRIP = "round_trip"
#: The built-in storage method with its own charging and discharging units (an internal state node and two units).
SEPARATE = "separate"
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
    "retire_min_period", "retire_min_total", "self_discharge_loss", "storage_balance_window", "storage_binding_method",
    "storage_max_advance_time", "storage_max_delay_time", "storage_nested_method", "storage_nested_shortfall_penalty", "storage_solve_horizon_method", "storage_start_end_method", "storage_state_end",
    "storage_state_reference_price", "storage_state_reference_value", "storage_state_start")}
NODE_PARAMETERS.update({"invest_cost_energy": "invest_cost", "fixed_cost_energy": "fixed_cost",
                        "unit_size_energy": "virtual_unitsize", "number_of_existing_storages": "existing"})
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
#: arcs of the connection into *node* (a ``round_trip`` storage's charge or discharge profile); a connection profile
#: without a row acts on every arc (``emit/_arc_unions``, ``params/_projection._profile_method_arc``).
CONNECTION_PROFILE_SINK = "connection__profile_sink"
#: The class of a built-in storage's reserves ``(reserve, upDown, storage, node)``: the view writes each link on the
#: internal connection or units (:attr:`StorageView.reserve_links`).
STORAGE_RESERVE_CLASS = "reserve__upDown__storage__node"
#: The engine's class ``(connection)``: a ``connection__node(connection, node)`` ``constraint_flow_coeff`` of the
#: connection lands only on its arcs into *node* (a ``round_trip`` storage's charge or discharge coefficient); for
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
#: The engine's class ``(storage, entity)`` of the internal parts of a built-in storage (its state node, connection
#: or units, reserved names): the outputs hide them from the node, unit and connection tables.  None for
#: ``node_is_the_storage``, whose node is the user's own.
STORAGE_INTERNAL_ENTITY = "storage__internal_entity"
#: The engine's class ``(process, node)`` of the internal processes (connection or units) of a built-in storage
#: whose flow capacity is invested and retired together with its energy (state node) (``model/_storage_ties.py``).
STORAGE_TIE = "storage__tie"
#: The engine's class ``(storage, process)`` of the built-in storages with ``combined_limit``: charge + discharge
#: share the flow capacity (``model/core/_flows.py``, combinedFlowLimit): the internal connection, or both units.
STORAGE_COMBINED_LIMIT = "storage__combined_limit"
#: The engine's class ``(storage, process)`` of the ``separate`` storages with ``exclusive_mip``: their two units
#: never run in the same step (``model/_exact.py``, one direction binary per storage).
STORAGE_EXCLUSIVE = "storage__exclusive"
#: The engine's class ``(connection, node)``: the arcs of the connection into *node* pay its
#: ``other_operational_cost``; a connection without a row pays it on every arc (``params/_direct.py``).
CONNECTION_COST_SINK = "connection__cost_sink"

#: ``{storage parameter: the process parameter it becomes}`` of the user-constraint coefficients of each flow part's
#: capacity (in service, coming online, retired), as the energy's ``constraint_capacity_coeff`` / ``_invested_`` /
#: ``_retired_``: ``flow`` on a ``round_trip`` storage's connection, ``charge`` / ``discharge`` on a ``separate``
#: storage's units.
FLOW_CAPACITY_COEFFS: dict[str, dict[str, str]] = {
    part: {f"constraint_{part}{kind}_capacity_coeff": f"constraint{kind}_capacity_coeff"
           for kind in ("", "_invested", "_retired")}
    for part in ("flow", "charge", "discharge")}
#: The storage parameter that overrides the investment tie rule (:func:`investment_tie`) and its values.
TIE_METHOD = "tie_energy_power_ratio_method"
TIE_BY_UNIT_SIZE = "tie_by_unit_size"
NOT_TIED = "not_tied"
#: The parameters of ``round_trip`` only, and of ``separate`` only (an explicit value on a storage of another method is
#: an error).
ROUND_TRIP_PARAMETERS: tuple[str, ...] = ("unit_size_flow", "invest_cost_flow", "fixed_cost_flow",
                                          *FLOW_CAPACITY_COEFFS["flow"])
SEPARATE_PARAMETERS: tuple[str, ...] = (
    "charge_efficiency", "discharge_efficiency", "unit_size_charge", "unit_size_discharge", "invest_cost_charge",
    "invest_cost_discharge", "fixed_cost_charge", "fixed_cost_discharge", *FLOW_CAPACITY_COEFFS["charge"],
    *FLOW_CAPACITY_COEFFS["discharge"])
#: The parameters of the built-in methods only (an explicit value on a ``node_is_the_storage`` storage is an error).
BUILT_IN_PARAMETERS: tuple[str, ...] = (
    "round_trip_efficiency", "charge_discharge_method", "availability_flow", "other_operational_cost",
    "other_operational_cost_method", "inflow", "penalty_up", "penalty_down", "is_non_synchronous", "unit_conversion",
    "constraint_charge_coeff", "constraint_discharge_coeff", TIE_METHOD, *ROUND_TRIP_PARAMETERS,
    *SEPARATE_PARAMETERS)
#: ``{storage parameter: power of unit_conversion}`` of a ``round_trip`` storage in its own unit of measure: its state
#: node is in the node's unit, so its amounts are × c (1) and its prices per storage unit ÷ c (-1).  Shares, counts,
#: years, choices and efficiencies are unchanged.
ROUND_TRIP_CONVERTED: dict[str, int] = {
    **{name: 1 for name in (
        "unit_size_energy", "unit_size_flow", "inflow", "invest_forced", "invest_max_period", "invest_max_total",
        "invest_min_period", "invest_min_total", "retire_max_period", "retire_max_total", "retire_min_period",
        "retire_min_total", "cumulative_max_capacity", "cumulative_min_capacity")},
    **{name: -1 for name in (
        "invest_cost_energy", "fixed_cost_energy", "invest_cost_flow", "fixed_cost_flow", "life_extension_cost",
        "net_salvage_value", "other_operational_cost", "penalty_up", "penalty_down", "storage_state_reference_price",
        "storage_nested_shortfall_penalty",
        "constraint_capacity_coeff", "constraint_cumulative_pre_built_capacity_coeff",
        "constraint_in_construction_capacity_coeff", "constraint_invested_capacity_coeff",
        "constraint_retired_capacity_coeff", "constraint_state_coeff", "constraint_charge_coeff",
        *FLOW_CAPACITY_COEFFS["flow"])}}
#: ``{built-in storage parameter: (engine class, parameter)}``: the value the engine reads it as (on the internal
#: connection, units or state node; shapes, quantity types and time aggregation follow that parameter).
#: ``round_trip_efficiency`` becomes the connection's efficiency through a square root.
BUILT_IN_ENGINE_PARAMETERS: dict[str, tuple[str, str]] = {
    "round_trip_efficiency": ("connection", "efficiency"), "availability_flow": ("connection", "availability"),
    "unit_size_flow": ("connection", "virtual_unitsize"), "invest_cost_flow": ("connection", "invest_cost"),
    "fixed_cost_flow": ("connection", "fixed_cost"), "other_operational_cost": ("connection", "other_operational_cost"),
    "charge_discharge_method": ("connection", "transfer_method"), "is_non_synchronous": ("connection", "is_DC"),
    "inflow": ("node", "inflow"), "penalty_up": ("node", "penalty_up"), "penalty_down": ("node", "penalty_down"),
    **{f"{name}_{part}": ("unit", engine) for part in ("charge", "discharge") for name, engine in (
        ("unit_size", "virtual_unitsize"), ("invest_cost", "invest_cost"), ("fixed_cost", "fixed_cost"))},
    "charge_efficiency": ("unit", "efficiency"), "discharge_efficiency": ("unit", "efficiency"),
    "constraint_charge_coeff": ("unit__outputNode", "constraint_flow_coeff"),
    "constraint_discharge_coeff": ("unit__outputNode", "constraint_flow_coeff"),
    **{name: ("connection" if part == "flow" else "unit", engine)
       for part, names in FLOW_CAPACITY_COEFFS.items() for name, engine in names.items()}}
#: The lifecycle parameters of a built-in storage that its connection or units copy (the plant has one lifecycle,
#: §7).  ``life_extension_years`` only when every part is tied: an extension extends the whole plant (the flow parts
#: get ``life_extension_cost`` 0: the energy part's cost prices the extension).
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
#: ``charge_discharge_method`` → the connection's ``transfer_method``.
TRANSFER_METHOD: dict[str, str] = {
    "combined_limit": "regular", "simultaneous_allowed": "regular", "exclusive_mip": "exclusive_mip",
    "charge_only": "unidirectional", "discharge_only": "unidirectional"}


def held_storages(group_storage: Iterable[tuple[str, str]], holding_groups: Iterable[str]) -> set[str]:
    """The storages of the ``group__storage`` links ``(group, storage)`` whose group is one of *holding_groups* (the
    groups with a :data:`HOLDING_PARAMETERS` value): the *held* storages of :func:`build_storage_view`."""
    groups = set(holding_groups)
    return {storage for group, storage in group_storage if group in groups}


def state_node_name(storage: str) -> str:
    """The reserved name of the internal node that holds a built-in storage's state."""
    return f"{storage}{SEPARATOR}state"


def flow_connection_name(storage: str) -> str:
    """The reserved name of the internal connection that charges and discharges a ``round_trip`` storage."""
    return f"{storage}{SEPARATOR}flow"


def charge_unit_name(storage: str) -> str:
    """The reserved name of the internal unit that charges a ``separate`` storage."""
    return f"{storage}{SEPARATOR}charge"


def discharge_unit_name(storage: str) -> str:
    """The reserved name of the internal unit that discharges a ``separate`` storage."""
    return f"{storage}{SEPARATOR}discharge"


#: ``(class, element names)`` of an internal entity; ``(class, element names, parameter, value)`` of its value.
Entity = tuple[str, tuple[str, ...]]
Value = tuple[str, tuple[str, ...], str, Any]


@dataclass(frozen=True)
class BuiltInStorage:
    """The internal parts of one built-in storage (see the module docstring).

    ``processes``: its internal connection, or its units (charge first); ``entities`` / ``values``: the internal
    entities beside the state node (processes and their arcs) and their parameter values (parsed);
    ``node_values``: the values the view writes on the state node (beside the storage parameters it maps by
    :data:`NODE_PARAMETERS`).  ``tied``: the processes invested and retired with the energy; ``ties``: ``(part,
    tied, why)`` of each flow part (W-0314); ``combined``: the processes whose charge + discharge share the flow
    capacity (``combined_limit``); ``combined_dropped``: a ``combined_limit`` ``separate`` storage whose row is left
    out (:func:`combined_limit_applies`); ``exclusive``: the two units of an ``exclusive_mip`` ``separate`` storage;
    ``cost_sinks``: ``(connection, node)`` rows of :data:`CONNECTION_COST_SINK`; ``cost_unpaid``: the variable cost
    is only on a direction the storage does not have (W-0315); ``invest_method``: the processes' ``invest_method``.
    ``directions``: the flows it has (``charge``, ``discharge``); ``coeff_sink``: its connection's
    ``constraint_flow_coeff`` lands only on the arc into each node (:data:`CONNECTION_COEFF_SINK`).
    ``unit_size_energy``: the energy size in the state node's unit.  ``state_conversion``: the factor c the storage's
    own values take on the state node (:func:`to_state_unit`): its ``unit_conversion`` for ``round_trip``, 1 for
    ``separate`` (whose units carry it)."""
    storage: str
    node: str
    state: str
    processes: tuple[str, ...]
    entities: tuple[Entity, ...]
    values: tuple[Value, ...]
    node_values: Mapping[str, Any]
    unit_size_energy: float
    tied: tuple[str, ...]
    ties: tuple[tuple[str, bool, str], ...]
    combined: tuple[str, ...]
    combined_dropped: bool
    exclusive: tuple[str, ...]
    cost_sinks: tuple[tuple[str, str], ...]
    cost_unpaid: bool
    invest_method: str | None
    directions: frozenset[str] = frozenset({"charge", "discharge"})
    coeff_sink: bool = False
    state_conversion: float = 1.0

    def profile_link(self, target: str, profile: str) -> tuple[str, tuple[str, ...], str | None]:
        """``(engine class, its elements, the node the arcs end in or None)`` of a ``storage__profile`` link with
        *profile_target* *target* (a direction the storage has; the state otherwise): the charge measured into the
        storage, the discharge at the node (D46).  A ``round_trip`` storage's one connection takes the profile on
        the arc into that node only (:data:`CONNECTION_PROFILE_SINK`)."""
        if target == "state":
            return ("node__profile", (self.state, profile), None)
        sink = self.state if target == "charge" else self.node
        if len(self.processes) == 1 and self.processes[0] == flow_connection_name(self.storage):
            return ("connection__profile", (self.processes[0], profile), sink)
        unit = charge_unit_name(self.storage) if target == "charge" else discharge_unit_name(self.storage)
        return ("unit__node__profile", (unit, sink, profile), None)

    @property
    def combined_pair(self) -> tuple[str, str] | None:
        """``(charge process, discharge process)`` of a ``combined_limit`` storage (one connection: twice)."""
        if not self.combined:
            return None
        return (self.combined[0], self.combined[-1])


@dataclass(frozen=True)
class StorageView:
    """The storages of one scenario as the engine sees them.

    ``node_of``: ``{storage: node}`` of the ``node_is_the_storage`` storages (their state is on that node).
    ``built_in``: ``{storage: its internal parts}`` of the built-in storages.  ``profile_links``: ``{(storage,
    profile): (engine class, its elements, profile_method, sink node or None)}`` of the ``storage__profile`` links
    of these storages (:meth:`BuiltInStorage.profile_link`).  ``reserve_links``: ``{(reserve, upDown, storage,
    node): ((engine class, its elements, the parameters it does not take), …)}`` of the
    ``reserve__upDown__storage__node`` links (:func:`_reserve_links`)."""
    node_of: Mapping[str, str] = field(default_factory=dict)
    built_in: Mapping[str, BuiltInStorage] = field(default_factory=dict)
    profile_links: Mapping[tuple[str, str], tuple[str, tuple[str, ...], str, str | None]] = field(
        default_factory=dict)
    reserve_links: Mapping[tuple[str, str, str, str], tuple[tuple[str, tuple[str, ...], frozenset[str]], ...]] = field(
        default_factory=dict)

    @property
    def internal_of(self) -> dict[str, tuple[str, ...]]:
        """``{storage: its internal entities}`` of the built-in storages (hidden by the outputs)."""
        return {s: (b.state, *b.processes) for s, b in self.built_in.items()}

    def storage_nodes(self) -> set[str]:
        return set(self.node_of.values())

    def storage_of(self) -> dict[str, str]:
        """``{engine entity: storage}``: the node of a ``node_is_the_storage`` storage, and the state node and
        processes of a built-in storage, each to its storage (the name a message about the storage gives)."""
        out = {node: s for s, node in self.node_of.items()}
        for s, b in self.built_in.items():
            out.update(dict.fromkeys((b.state, *b.processes), s))
        return out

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


def takes_stochastic_time(name: str) -> bool:
    """Whether the storage parameter *name* takes a stochastic-time map: one the state node reads as a node parameter
    that takes it (availability, inflow, penalties).  The built-in units' and connection's own parameters do not (they
    are in no ``include_stochastics`` group)."""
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
    """A ``storage__profile`` compliance fee (:data:`PROFILE_FEES`) of a ``round_trip`` storage's state or charge, from
    the storage's unit to its state node's (the node's) unit: a price ÷ *conversion*; in a fee ladder (a map level
    named ``tier``) the tiers' ``quantity`` × *conversion* and their ``price`` ÷ *conversion*."""
    from spinedb_api import Map

    if conversion == 1.0 or value is None or isinstance(value, str):
        return value

    def convert(v, in_ladder: bool, key):
        if isinstance(v, Map):
            inner = in_ladder or v.index_name == "tier"
            return Map(list(v.indexes), [convert(x, inner, k) for k, x in zip(v.indexes, v.values)],
                       index_name=v.index_name)
        x = float(v)
        return x * conversion if in_ladder and key == "quantity" else x / conversion

    return convert(value, False, None)


def investment_tie(given: Mapping[str, Any], part: str = "flow", others: tuple[str, ...] = ()) -> tuple[bool, str]:
    """``(tied, why)``: whether the flow *part* (``flow``; ``charge`` / ``discharge``, whose sibling parts are
    *others*) of a built-in storage is invested and retired together with its energy, from the parameters *given*
    (explicit values).  ``tie_energy_power_ratio_method`` decides when given (D66): ``tie_by_unit_size`` ties every
    part (each invest cost then applies to its part of the tied unit), ``not_tied`` ties none.  Without it, D48 (for
    ``round_trip`` the same as D24): an energy part without ``invest_cost_energy`` ties every part (one plant, priced
    by the flow costs); with it, a flow part is invested on its own only with its own ``invest_cost_<part>``.  Fixed
    costs do not decide: each part pays its own on its own capacity.  Retirement follows the tie (D21)."""
    method = given.get(TIE_METHOD)
    if method == TIE_BY_UNIT_SIZE:
        return True, f"{TIE_METHOD} {TIE_BY_UNIT_SIZE}: in the ratio of the unit sizes"
    if method == NOT_TIED:
        return False, f"{TIE_METHOD} {NOT_TIED}: each part on its own"
    energy, own = given.get("invest_cost_energy") is not None, given.get(f"invest_cost_{part}") is not None
    if energy and own:
        return False, f"invest_cost_energy and invest_cost_{part}: each part on its own"
    if energy:
        return True, f"no invest_cost_{part}: the {part} follows the energy"
    if own:
        return True, f"no invest_cost_energy: one plant, priced by invest_cost_{part}"
    if any(given.get(f"invest_cost_{other}") is not None for other in others):
        return True, "no invest_cost_energy: one plant"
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


def combined_limit_applies(ties: tuple[tuple[str, bool, str], ...], invest_method: str | None) -> bool:
    """Whether a ``separate`` storage's ``combined_limit`` row is built (D54; the one place that decides it).  With
    each flow in units of its own unit size, the row is v_charge + v_discharge ≤ the larger of the two unit counts.
    It is linear when the counts are fixed relative to each other: the existing count only (*invest_method* allows
    no investment or retirement: both units have ``number_of_existing_storages``), or both parts tied to the energy
    (one count).  Otherwise (a part invested on its own) the row is left out: the storage charges and discharges as
    ``simultaneous_allowed`` (note W-0316)."""
    if invest_method in (None, "not_allowed"):
        return True
    return all(tied for _part, tied, _why in ties)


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
    """The connection's or unit's ``invest_method`` for the storage's *method*: what it allows, without limits (the
    energy side's limits bind the storage)."""
    if method is None or method == "not_allowed":
        return method
    invest = method.startswith("invest") or method == "cumulative_limits"
    retire = "retire" in method or method == "cumulative_limits"
    return "invest_retire_no_limit" if invest and retire else "invest_no_limit" if invest else "retire_no_limit"


#: The directions each ``charge_discharge_method`` has, and the directions each ``other_operational_cost_method``
#: charges.
DIRECTIONS: dict[str, frozenset[str]] = {
    "combined_limit": frozenset({"charge", "discharge"}), "simultaneous_allowed": frozenset({"charge", "discharge"}),
    "exclusive_mip": frozenset({"charge", "discharge"}), "charge_only": frozenset({"charge"}),
    "discharge_only": frozenset({"discharge"})}
PAYING: dict[str, frozenset[str]] = {
    "discharge_only": frozenset({"discharge"}), "charge_only": frozenset({"charge"}),
    "both_directions": frozenset({"charge", "discharge"}), "none": frozenset()}


def _shared(storage: str, given: Mapping[str, Any], value, errors: list[str]) -> dict[str, Any] | None:
    """What the built-in methods share: ``method``, ``cost_method``, the paying directions ``paying`` (∩ the ones
    the storage has), ``cost_unpaid``, ``availability``, the process ``invest_method`` and ``lifecycle`` values (the
    lifecycle copied to every flow part; ``life_extension_years`` added by the caller when every part is tied), and
    the state node's ``node_values``."""
    method = str(value("charge_discharge_method") or "combined_limit")
    if method not in DIRECTIONS:
        errors.append(f"storage {storage} has charge_discharge_method {method}, which this FlexTool does not know.")
        return None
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
    avail = value("availability_flow")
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
    return {"method": method, "cost_method": cost_method, "paying": paying, "cost_given": cost_given,
            "cost_unpaid": cost_given and not paying, "availability": 1.0 if avail is None else avail,
            "invest_method": _flow_invest_method(value("invest_method")), "lifecycle": lifecycle,
            "node_values": node_values}


def _round_trip(storage: str, node: str, given: Mapping[str, Any], value, errors: list[str],
                conversion: float = 1.0, flow_profiles: bool = False, holding: bool = False) -> BuiltInStorage | None:
    """The internal parts of the ``round_trip`` storage *storage* on *node*; *given*: its explicit values, *value*:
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
        errors.append(f"storage {storage} (round_trip) has no {' and no '.join(bad)} above 0: it needs both its energy "
                      "size unit_size_energy (MWh) and its flow size unit_size_flow (MW).")
        return None
    if not _known_tie(storage, given, errors):
        return None
    rte = value("round_trip_efficiency")
    rte = 1.0 if rte is None else rte
    leaves = _leaves(rte)
    if not leaves or any(not 0.0 < x <= 1.0 for x in leaves):
        errors.append(f"storage {storage}: round_trip_efficiency must be in (0, 1] in every period and step.")
        return None
    tied, why = investment_tie(given)
    if not tied and given.get("life_extension_years") is not None:
        errors.append(f"storage {storage}: life_extension_years extends the whole storage, so its energy and flow "
                      f"must be invested together ({_tie_advice(given, 'invest_cost_flow')}).")
        return None
    shared = _shared(storage, given, value, errors)
    if shared is None:
        return None
    method = shared["method"]
    state, flow = state_node_name(storage), flow_connection_name(storage)
    elements = (flow, state, node) if method == "discharge_only" else (flow, node, state)
    coeffs = {p: given.get(f"constraint_{p}_coeff") for p in ("charge", "discharge")
              if given.get(f"constraint_{p}_coeff") is not None}
    # A profile, a coefficient on one direction or a max holding time needs each direction's own arc.
    signed = (not flow_profiles and not coeffs and not holding
              and _signed_flow(method, leaves, given.get("other_operational_cost"), shared["cost_method"]))
    conn: dict[str, Any] = {"efficiency": _apply(rte, math.sqrt), "virtual_unitsize": float(sizes["unit_size_flow"]),
                            "availability": shared["availability"],
                            "transfer_method": SIGNED_FLOW if signed else TRANSFER_METHOD[method],
                            "is_DC": str(value("is_non_synchronous") or "no")}
    count = given.get("number_of_existing_storages")
    if count is not None:
        conn["existing"] = count
    for src, dst in (("invest_cost_flow", "invest_cost"), ("fixed_cost_flow", "fixed_cost"),
                     *FLOW_CAPACITY_COEFFS["flow"].items()):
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
        storage=storage, node=node, state=state, processes=(flow,),
        entities=(("connection", (flow,)), ("connection__node__node", elements),
                  *(("connection__node", ends[p]) for p in coeffs)),
        values=(*(("connection", (flow,), name, v) for name, v in conn.items()),
                *(("connection__node", ends[p], "constraint_flow_coeff", v) for p, v in coeffs.items())),
        node_values=shared["node_values"], unit_size_energy=float(sizes["unit_size_energy"]),
        tied=(flow,) if tied else (), ties=(("flow", tied, why),),
        combined=(flow,) if method == "combined_limit" and not signed else (), combined_dropped=False, exclusive=(),
        cost_sinks=sinks,
        cost_unpaid=shared["cost_unpaid"], invest_method=shared["invest_method"], directions=DIRECTIONS[method],
        coeff_sink=bool(coeffs), state_conversion=conversion)


def _separate(storage: str, node: str, given: Mapping[str, Any], value, errors: list[str],
              conversion: float = 1.0) -> BuiltInStorage | None:
    """The internal parts of the ``separate`` storage *storage* on *node* (as :func:`_round_trip`): a charging unit
    and a discharging unit, each measured at its output (D46); the state is in the storage's unit and the units'
    efficiencies carry its *conversion* (η_c / c storage units per node unit, η_d · c node units per storage
    unit)."""
    shared = _shared(storage, given, value, errors)
    if shared is None:
        return None
    method = shared["method"]
    parts = tuple(p for p in ("charge", "discharge") if p in DIRECTIONS[method])
    sizes = {k: given.get(k) for k in ("unit_size_energy", *(f"unit_size_{p}" for p in parts))}
    bad = [k for k, v in sizes.items() if not _is_number(v) or not v > 0.0]
    if bad:
        errors.append(f"storage {storage} (separate) has no {' and no '.join(bad)} above 0: it needs its energy size "
                      "unit_size_energy (MWh) and the size of each unit it has, unit_size_charge (MW into the "
                      "storage) and unit_size_discharge (MW into the node).")
        return None
    extra = [name for p in ("charge", "discharge") if p not in parts
             for name in (*(f"{n}_{p}" for n in ("unit_size", "invest_cost", "fixed_cost")), *FLOW_CAPACITY_COEFFS[p])
             if given.get(name) is not None]
    if extra:
        errors.append(f"storage {storage} is {method}, which takes no {', '.join(extra)} (it has no "
                      f"{'discharging' if method == 'charge_only' else 'charging'} unit).")
        return None
    rte = given.get("round_trip_efficiency")
    given_eff = [f"{p}_efficiency" for p in ("charge", "discharge") if given.get(f"{p}_efficiency") is not None]
    if rte is not None and given_eff:
        errors.append(f"storage {storage}: give round_trip_efficiency or charge_efficiency and discharge_efficiency, "
                      "not both.")
        return None
    eta: dict[str, Any] = {}
    for p in ("charge", "discharge"):
        own = given.get(f"{p}_efficiency")
        name = f"{p}_efficiency" if own is not None else "round_trip_efficiency"
        source = own if own is not None else rte
        leaves = _leaves(source) if source is not None else [1.0]
        if not leaves or any(not 0.0 < x <= 1.0 for x in leaves):
            errors.append(f"storage {storage}: {name} must be in (0, 1] in every period and step.")
            return None
        eta[p] = 1.0 if source is None else (own if own is not None else _apply(rte, math.sqrt))
        if conversion != 1.0:
            eta[p] = _apply(eta[p], (lambda x: x / conversion) if p == "charge" else (lambda x: x * conversion))
    ties = tuple((p, *investment_tie(given, p, tuple(o for o in ("charge", "discharge") if o != p))) for p in parts)
    if any(not tied for _p, tied, _why in ties) and given.get("life_extension_years") is not None:
        errors.append(f"storage {storage}: life_extension_years extends the whole storage, so its energy, charge and "
                      f"discharge must be invested together "
                      f"({_tie_advice(given, 'invest_cost_charge or invest_cost_discharge')}).")
        return None
    state = state_node_name(storage)
    names = {"charge": charge_unit_name(storage), "discharge": discharge_unit_name(storage)}
    ends = {"charge": (node, state), "discharge": (state, node)}
    all_tied = all(tied for _p, tied, _why in ties)
    entities: list[Entity] = []
    values: list[Value] = []
    for p in parts:
        unit, (source, sink) = names[p], ends[p]
        entities += [("unit", (unit,)), ("unit__inputNode", (unit, source)), ("unit__outputNode", (unit, sink))]
        vals: dict[str, Any] = {"efficiency": eta[p], "virtual_unitsize": float(sizes[f"unit_size_{p}"]),
                                "availability": shared["availability"]}
        count = given.get("number_of_existing_storages")
        if count is not None:
            vals["existing"] = count
        for src, dst in ((f"invest_cost_{p}", "invest_cost"), (f"fixed_cost_{p}", "fixed_cost"),
                         *FLOW_CAPACITY_COEFFS[p].items()):
            if given.get(src) is not None:
                vals[dst] = given[src]
        if shared["invest_method"] is not None:
            vals["invest_method"] = shared["invest_method"]
        vals.update(shared["lifecycle"])
        if all_tied and value("life_extension_years") is not None:
            vals["life_extension_years"] = value("life_extension_years")
            vals["life_extension_cost"] = 0.0
        values += [("unit", (unit,), name, v) for name, v in vals.items()]
        if shared["cost_given"] and p in shared["paying"]:
            # Per storage unit (D60): the discharging unit's output is in the node's unit, c node units per storage
            # unit.
            cost = given["other_operational_cost"]
            if p == "discharge" and conversion != 1.0:
                cost = _apply(cost, lambda x: x / conversion)
            values.append(("unit__outputNode", (unit, sink), "other_operational_cost", cost))
        if p == "discharge":
            values.append(("unit__outputNode", (unit, sink), "is_non_synchronous",
                           str(value("is_non_synchronous") or "no")))
        if given.get(f"constraint_{p}_coeff") is not None:
            values.append(("unit__outputNode", (unit, sink), "constraint_flow_coeff", given[f"constraint_{p}_coeff"]))
    processes = tuple(names[p] for p in parts)
    two = len(processes) == 2
    combined = two and method == "combined_limit"
    kept = combined and combined_limit_applies(ties, shared["invest_method"])
    return BuiltInStorage(
        storage=storage, node=node, state=state, processes=processes, entities=tuple(entities), values=tuple(values),
        node_values=shared["node_values"], unit_size_energy=float(sizes["unit_size_energy"]),
        tied=tuple(names[p] for p, tied, _why in ties if tied), ties=ties,
        combined=processes if kept else (), combined_dropped=combined and not kept,
        exclusive=processes if two and method == "exclusive_mip" else (), cost_sinks=(),
        cost_unpaid=shared["cost_unpaid"], invest_method=shared["invest_method"], directions=DIRECTIONS[method])


def build_storage_view(*, storages: Iterable[str], links: Iterable[tuple[str, str]], methods: Mapping[str, str],
                       node_types: Mapping[str, str], unit_sizes: Mapping[str, Any],
                       label_paths: Mapping[str, Mapping[str, tuple]] | None = None,
                       values: Mapping[str, Mapping[str, Any]] | None = None,
                       defaults: Mapping[str, Any] | None = None, entity_names: Iterable[str] = (),
                       node_units: Mapping[str, Any] | None = None,
                       profile_links: Mapping[tuple[str, str], tuple[str, str]] | None = None,
                       reserve_links: Iterable[tuple[str, str, str, str]] = (),
                       held: Iterable[str] = (), warn: bool) -> StorageView:
    """The :class:`StorageView` of the active *storages*, their active ``storage__node`` *links* ``(storage,
    node)``, their resolved ``storage_method`` (*methods*), the resolved ``node_type`` of every node
    (*node_types*), their explicit ``unit_size_energy`` (*unit_sizes*), the raw ``index_name`` path of each
    explicit storage value (*label_paths*: ``{parameter: {storage: path}}``, ``()`` for a constant), the explicit
    storage values (*values*: ``{parameter: {storage: parsed value}}``), the storage definitions' defaults
    (*defaults*), the names of the user's nodes, units and connections (*entity_names*, for the reserved names),
    the explicit ``unit_of_measure`` of the nodes (*node_units*; none: MWh) and the active ``storage__profile``
    links with their resolved ``profile_target`` and ``profile_method`` (*profile_links*: ``{(storage, profile):
    (target, method)}``), the active ``reserve__upDown__storage__node`` links (*reserve_links*) and the storages a
    group's max holding time acts on (*held*: in a ``group__storage`` of a group with a :data:`HOLDING_PARAMETERS`
    value).

    Raises :class:`FlexToolConfigError` (all errors in one message) for a storage linked to more than one node, a
    storage on a node that is not a ``balance`` node, more than one ``node_is_the_storage`` storage on a node, a
    ``node_is_the_storage`` storage without a ``unit_size_energy`` above 0 or with a built-in parameter, a built-in
    storage whose sizes or efficiencies are not valid (:func:`_round_trip`, :func:`_separate`), that has a parameter
    of the other built-in method or whose internal name a user entity has, a ``unit_conversion`` not above 0, a
    ``node_is_the_storage`` storage whose ``unit_of_measure`` is not its node's (D56), a ``storage__profile`` link
    whose ``profile_target`` is unknown, is the charge or discharge of a ``node_is_the_storage`` storage or is a
    direction the storage does not have, a charge or discharge coefficient of a direction the storage does not have,
    a reserve of a ``node_is_the_storage`` storage or at another node than the storage's,
    and a storage value whose shape its ``PARAM_ALLOWED_SHAPES`` entry does not allow (the same message as the node
    and unit checks; a map deeper than period × time of a stochastic-time parameter is left to the reader's
    stochastic-time check).  A storage with no active node is left out with warning W-0313 when *warn* (the input
    derivation warns; the cascade reader, which reads the same scenario, does not); so is note W-0314 (how a
    built-in storage invests), warning W-0315 (a cost on a direction the storage does not have), note W-0316 (a
    combined_limit left out), warning W-0317 (a built-in storage in another unit than its node's without a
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
        if any((storage, name) in misshaped for name in ("unit_size_energy", "unit_size_flow", "unit_size_charge",
                                                          "unit_size_discharge")):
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
        if method in (ROUND_TRIP, SEPARATE):
            conversion = given.get("unit_conversion")
            if conversion is not None and (not _is_number(conversion) or not conversion > 0.0):
                errors.append(f"storage {storage}: unit_conversion must be above 0 (units of node {node} per unit of "
                              "the storage).")
                continue
            if conversion is None and other_unit:
                unconverted[storage] = f"unit_of_measure {uom.normalise(own_unit)} on node {node} in {node_unit}"
            elif own_unit is None and conversion not in (None, 1.0):
                unconverted[storage] = f"unit_conversion {conversion:g} without a unit_of_measure"
            internal = ((flow_connection_name(storage),) if method == ROUND_TRIP
                        else (charge_unit_name(storage), discharge_unit_name(storage)))
            for name in (state_node_name(storage), *internal):
                if name in taken:
                    errors.append(f"storage {storage}: the name {name} of its internal part is taken by a node, unit "
                                  "or connection of the database; rename that entity or the storage.")
            other = sorted(name for name in (SEPARATE_PARAMETERS if method == ROUND_TRIP else ROUND_TRIP_PARAMETERS)
                           if name in given)
            if other:
                errors.append(f"storage {storage} is {method}, which takes no {', '.join(other)} (they belong to "
                              f"storage_method {SEPARATE if method == ROUND_TRIP else ROUND_TRIP}).")
                continue
            build = _round_trip if method == ROUND_TRIP else _separate
            extra = {"flow_profiles": storage in flow_profiles, "holding": holding} if method == ROUND_TRIP else {}
            part = build(storage, node, {**given, "unit_size_energy": unit_sizes.get(storage)}, lambda n: (
                given[n] if n in given else defaults.get(n)), errors, 1.0 if conversion is None else float(conversion),
                **extra)
            if part is None:
                continue
            # The state node's unit (D49, D60): round_trip's is its node's, separate's the storage's (else its
            # node's); none written when neither is given (the default, MWh).
            state_unit = node_units.get(node) if method == ROUND_TRIP or own_unit is None else own_unit
            if state_unit is not None:
                part = replace(part, node_values={**part.node_values, "unit_of_measure": state_unit})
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
                hows = [("invested together" if tied else "invested separately") + f" ({why})"
                        for _p, tied, why in part.ties]
                how = hows[0] if len(part.ties) == 1 else "; ".join(
                    f"{p} {h}" for (p, _t, _w), h in zip(part.ties, hows))
                run_warnings.note("W-0314", [storage], how=how)
            if part.cost_unpaid:
                run_warnings.warn("W-0315", storage)
            if part.combined_dropped:
                run_warnings.note("W-0316", [storage])
        for storage, detail in unconverted.items():
            run_warnings.warn("W-0317", storage, details={storage: detail})
        for method in sorted({method for method, _why in reference_unused.values()}):
            group = {s: why for s, (m, why) in reference_unused.items() if m == method}
            run_warnings.note("W-0319", sorted(group), method=method, details=group)
    return StorageView(node_of=dict(sorted(node_of.items())), built_in=dict(sorted(built_in.items())),
                       profile_links=links, reserve_links=reserves)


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


def _reserve_links(reserve_links: Iterable[tuple[str, str, str, str]], node_of: Mapping[str, str],
                   built_in: Mapping[str, BuiltInStorage], errors: list[str]
                   ) -> dict[tuple[str, str, str, str], tuple[tuple[str, tuple[str, ...], frozenset[str]], ...]]:
    """Where each ``reserve__upDown__storage__node`` link of the storages in the view goes
    (:attr:`StorageView.reserve_links`), appending the errors of a link on a ``node_is_the_storage`` storage (its
    node's units and connections provide its reserves) or at another node than the storage's.

    ``round_trip``: ``reserve__upDown__connection__node`` of its connection at the node, every parameter (the
    connection's net position: the free capacity towards the node plus the flow it can stop, D22).  ``separate``:
    ``reserve__upDown__unit__node`` of each of its units at the node (the charging unit's input, the discharging
    unit's output), ``large_failure_ratio`` only on the discharging unit for upward reserve (the loss of the
    discharge) and on the charging unit for downward reserve (the loss of the charging draw)."""
    out: dict[tuple[str, str, str, str], tuple[tuple[str, tuple[str, ...], frozenset[str]], ...]] = {}
    for link in sorted(set(reserve_links)):
        reserve, ud, storage, node = link
        shown = f"{STORAGE_RESERVE_CLASS} ({', '.join(link)})"
        if storage in node_of:
            errors.append(f"{shown}: storage {storage} is node_is_the_storage, whose reserves come from the units and "
                          "connections of its node (give them the reserve).")
            continue
        part = built_in.get(storage)
        if part is None:
            continue
        if node != part.node:
            errors.append(f"{shown}: a storage provides reserve only at its own node, node {part.node}.")
            continue
        if part.processes == (flow_connection_name(storage),):
            out[link] = (("reserve__upDown__connection__node", (reserve, ud, part.processes[0], node), frozenset()),)
            continue
        failing = charge_unit_name(storage) if ud == "down" else discharge_unit_name(storage)
        out[link] = tuple(("reserve__upDown__unit__node", (reserve, ud, unit, node),
                           frozenset() if unit == failing else frozenset({"large_failure_ratio"}))
                          for unit in part.processes)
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
            kind = "charge_only" if "charge" in part.directions else "discharge_only"
            errors.append(f"{shown} has profile_target {target}, but storage {storage} is {kind} (it does not "
                          f"{target}).")
            continue
        cls, elements, sink = part.profile_link(target, profile)
        out[(storage, profile)] = (cls, elements, method, sink)
    return out
