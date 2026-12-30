"""Database reader for the net-load representative-period signal.

This is the *input* half of the net-load clustering feature (the pure math
lives in :mod:`flextool.representative_periods.netload`). It reads everything
the builder needs out of an already-open, scenario-filtered
:class:`spinedb_api.DatabaseMapping` — mirroring how
:mod:`flextool.representative_periods.preprocess` opens the database (see
``preprocess.preprocess_representative_periods`` around the
``with DatabaseMapping(db_url) as db:`` block) — and returns a plain
:class:`NetloadInputs` dataclass. No solving, no schema writes.

The net-load signal is a real-MW aggregate per *aggregation unit* rather than
the per-series normalized feature stack of ``preprocess._build_clustering_matrix``.
An aggregation unit is either a **region group** (when groups carry the boolean
``use_for_representative_periods`` flag) or, in the fallback, a single **node**
(each node is its own aggregation unit). On a pre-v68 (un-migrated) database the
flag parameter is not yet defined; that genuinely-absent case is detected and
handled gracefully by simply activating the per-node fallback, while a read
failure on a *defined* flag is allowed to surface rather than silently degrade.

FlexTool sign convention (the gotcha, shared with ``force_include``): **demand
is NEGATIVE inflow**, supply is positive inflow. A demand node's ``inflow``
value is negative; its demand magnitude is ``|value|``.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

import spinedb_api as api
from spinedb_api import DatabaseMapping

from flextool.update_flextool.db_values import DictMode, params_to_dict
from flextool.engine.preprocess.params._existing import _INVEST_NOT_ALLOWED
from flextool.input_derivation._fixed_flow_share import PARAMETER, SIDES, shares_in_use
from flextool.representative_periods._built_in_storages import built_in_storages

# The schema default of ``unit__node__profile.profile_method``. A unit whose
# arc never sets ``profile_method`` explicitly returns NO row from the param
# reader and MUST be treated as this value (VRE).
_PROFILE_METHOD_DEFAULT = "upper_limit"

# The value of ``group.use_for_representative_periods`` (a ``yes_no`` param)
# that opts a group in as an aggregation unit.
_FLAG_YES = "yes"


@dataclass(frozen=True)
class VreUnit:
    """A variable-renewable (``profile_method == upper_limit``) generation unit.

    Attributes:
        node: The node the unit's profiled output arc connects to.
        profile: The availability profile name (0-1 series) governing the arc.
        existing_cap: Existing capacity in MW: ``unit.existing`` ×
            ``unit.virtual_unitsize`` when that is set and > 0 (``existing`` is
            then the number of units), else ``unit.existing``; 0.0 if unset.
        unitsize: Unit size (``unit.virtual_unitsize``; 1.0 placeholder when
            unset — carried, unused by the net-load math).
        investable: Whether the unit's ``invest_method`` permits *building* new
            capacity — i.e. a method NOT in
            :data:`flextool.engine.preprocess.params._existing._INVEST_NOT_ALLOWED`
            (``not_allowed`` and the retire-only methods). This is exactly the
            engine's ``entityInvest`` membership test, kept canonical by
            importing that set.
        shares: ``{node: share}`` of a unit whose ``fixed_flow_share`` splits its
            output over several nodes; empty for one that is at ``node`` alone.
    """

    node: str
    profile: str
    existing_cap: float
    unitsize: float
    investable: bool
    shares: dict[str, float] = field(default_factory=dict)

    def share_at(self, nodes: Collection[str]) -> float:
        """The part of the unit's output that goes to *nodes*."""
        if self.shares:
            return sum(share for node, share in self.shares.items() if node in nodes)
        return 1.0 if self.node in nodes else 0.0


@dataclass
class NetloadInputs:
    """Everything :mod:`netload` needs to build the net-load clustering matrix.

    Every collection is emitted in sorted (name) order for determinism.

    Attributes:
        units_by_group: Aggregation-unit name → member node names. Under
            ``granularity == "group"`` this is a flagged region group → its
            ``group__node`` members; under ``"node"`` it is ``{node: [node]}``
            for every node.
        demand_ts: Node → time-varying inflow series ``[(key, value), ...]``
            (negative = demand, FlexTool convention).
        demand_scalar: Node → scalar (constant) inflow level as a float.
        vre: Unit name → :class:`VreUnit`.
        profiles: Profile name → availability series ``[(key, value), ...]``.
        step_durations: Timestep key → duration (from the first timeline).
        granularity: ``"group"`` when at least one group is flagged, else
            ``"node"`` (the per-node fallback).
    """

    units_by_group: dict[str, list[str]] = field(default_factory=dict)
    demand_ts: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    demand_scalar: dict[str, float] = field(default_factory=dict)
    vre: dict[str, VreUnit] = field(default_factory=dict)
    profiles: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    step_durations: dict[str, float] = field(default_factory=dict)
    granularity: str = "node"
    #: ``{built-in storage's state node: "storage '<name>'"}``: how a message names it.
    labels: dict[str, str] = field(default_factory=dict)


def split_series(raw: dict[str, object], what: str,
                 labels: dict[str, str] | None = None) -> tuple[dict[str, list], dict[str, object]]:
    """Split a ``params_to_dict`` read of *what* (``"profile"``, ``"inflow"``) into time series and constants.

    A time series is a list of ``(key, value)`` pairs.  A list of rows of three or more (a stochastic value: one
    series per forecast branch) and a list of bare values (an ``Array``, no time keys) are no time series of the
    timeline: each is left out with a message naming it, so the selection goes on without it.  Every other value
    is a constant, returned as read (``params_to_dict`` gives a scalar as text).  *labels* names an entity in the
    message (a built-in storage's state node as its storage).
    """
    series: dict[str, list] = {}
    constants: dict[str, object] = {}
    for name in sorted(raw):
        value = raw[name]
        if not isinstance(value, list):
            constants[name] = value
            continue
        label = labels[name] if labels and name in labels else f"'{name}'"
        if all(isinstance(item, (tuple, list)) and len(item) == 2 for item in value):
            series[name] = value
        elif value and all(isinstance(item, (tuple, list)) and len(item) > 2 for item in value):
            print(f"  Skipping the {what} of {label}: it is stochastic (a series per forecast branch); "
                  f"representative periods are selected from series with one value per time step.")
        else:
            print(f"  Skipping the {what} of {label}: an Array (values without time steps) is no time series; "
                  f"use a Map (time step → value).")
    return series, constants


def _coerce_float(value: object) -> float | None:
    """Coerce a ``params_to_dict`` scalar (a *string*) to float, or ``None``."""
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _read_inflows(
    db: DatabaseMapping,
    storage_inflows: dict[str, object],
    labels: dict[str, str],
) -> tuple[dict[str, list[tuple[str, float]]], dict[str, float]]:
    """Split node ``inflow`` into time-varying series and scalar demand levels (:func:`split_series`).

    Mirrors ``preprocess._read_time_series``: ``params_to_dict`` returns a
    scalar float as a *string*; scalars are coerced with ``float(...)``
    (skipping anything non-numeric) and collected as ``demand_scalar``. Both
    maps are returned sorted by node name.
    """
    raw_inflows = params_to_dict(db=db, cl="node", par="inflow", mode=DictMode.DICT)
    # A built-in storage's inflow, under its state node's name (built_in_storages).
    raw_inflows.update(storage_inflows)
    demand_ts, constants = split_series(raw_inflows, "inflow", labels)
    demand_scalar: dict[str, float] = {}
    for name, value in constants.items():
        coerced = _coerce_float(value)
        if coerced is not None:
            demand_scalar[name] = coerced
    return demand_ts, demand_scalar


def _read_profiles(
    db: DatabaseMapping,
) -> dict[str, list[tuple[str, float]]]:
    """Read time-varying profile series (name → ``[(key, value), ...]``), sorted."""
    raw_profiles = params_to_dict(
        db=db, cl="profile", par="profile", mode=DictMode.DICT
    )
    return split_series(raw_profiles, "profile")[0]


def _existing_value(unit: str, value: object) -> float | None:
    """A unit's ``existing`` as one number: a constant as it is; a value per period (a Map, read as ``(period,
    value)`` pairs) as its first period's, printed with the unit and the period, since the net-load signal has one
    fleet for the whole timeline."""
    if not isinstance(value, list):
        return _coerce_float(value)
    if not value or not isinstance(value[0], (tuple, list)) or len(value[0]) != 2:
        return None
    period, first = value[0]
    number = _coerce_float(first)
    if number is not None:
        print(f"  Net-load: {unit}: existing is given per period; the net load uses its first period {period} "
              f"({number:g}).")
    return number


def output_shares(db: DatabaseMapping) -> dict[str, dict[str, float]]:
    """``{unit: {node: share}}`` of the units whose ``fixed_flow_share`` splits their output, as the model uses it."""
    return shares_in_use({
        tuple(pv["entity_byname"]): pv["parsed_value"]
        for pv in db.find_parameter_values(entity_class_name=SIDES["output"], parameter_definition_name=PARAMETER)
        if pv["type"] is not None
    })


def _read_vre(db: DatabaseMapping) -> dict[str, VreUnit]:
    """Identify VRE units from ``unit__node__profile`` upper-limit arcs.

    A ``(unit, node, profile)`` arc is VRE when its ``profile_method`` is
    ``upper_limit`` — the SCHEMA DEFAULT, so an arc with no explicit
    ``profile_method`` row (absent from the param reader) counts as VRE via
    default-fill. Each qualifying unit's ``existing`` / ``virtual_unitsize`` /
    ``invest_method`` scalars are read to build its :class:`VreUnit`; with
    ``virtual_unitsize`` (> 0) ``existing`` is the number of units, so the
    existing capacity is existing × virtual_unitsize.

    A unit with several upper-limit arcs keeps the FIRST in sorted
    ``(unit, node, profile)`` order (deterministic); such multi-arc VRE units
    are rare in FlexTool models (a VRE unit is one output node + one profile).
    A ``fixed_flow_share`` splits the output over the nodes that have one: a
    profile at one of them is for all of them, as in the model.
    Returns a dict keyed by unit name, in sorted order.
    """
    # profile_method values keyed by the (unit, node, profile) byname tuple.
    methods: dict[tuple[str, str, str], str] = {}
    for pv in db.find_parameter_values(
        entity_class_name="unit__node__profile",
        parameter_definition_name="profile_method",
    ):
        byname = tuple(pv["entity_byname"])
        methods[byname] = api.from_database(pv["value"], pv["type"])

    # Unit-level scalars (strings from params_to_dict; coerced below).
    existing_raw = params_to_dict(db=db, cl="unit", par="existing", mode=DictMode.DICT)
    unitsize_raw = params_to_dict(
        db=db, cl="unit", par="virtual_unitsize", mode=DictMode.DICT
    )
    invest_raw = params_to_dict(
        db=db, cl="unit", par="invest_method", mode=DictMode.DICT
    )

    split = output_shares(db)

    # Sorted (unit, node, profile) arcs → first upper-limit arc per unit.
    arcs = sorted(
        tuple(item["element_name_list"])
        for item in db.get_entity_items(entity_class_name="unit__node__profile")
    )
    vre: dict[str, VreUnit] = {}
    for arc in arcs:
        unit, node, profile = arc
        method = methods.get(arc, _PROFILE_METHOD_DEFAULT)
        if method != _PROFILE_METHOD_DEFAULT:
            continue
        if unit in vre:
            # Keep the first (sorted) upper-limit arc for a multi-arc unit.
            continue
        existing = _existing_value(unit, existing_raw.get(unit))
        unitsize = _coerce_float(unitsize_raw.get(unit))
        invest_method = invest_raw.get(unit, "not_allowed")
        existing_cap = existing if existing is not None else 0.0
        if unitsize is not None and unitsize > 0.0:
            existing_cap *= unitsize
        vre[unit] = VreUnit(
            node=node,
            profile=profile,
            existing_cap=existing_cap,
            # virtual_unitsize is not used yet; default 1.0 keeps it a
            # usable divisor. Unused by the net-load math.
            unitsize=unitsize if unitsize is not None else 1.0,
            investable=invest_method not in _INVEST_NOT_ALLOWED,
            shares=split.get(unit, {}) if node in split.get(unit, {}) else {},
        )
    # Re-key in sorted unit order for deterministic iteration downstream.
    return {u: vre[u] for u in sorted(vre)}


def _read_step_durations(db: DatabaseMapping) -> dict[str, float]:
    """Timestep key → duration from the first timeline (sorted-key dict)."""
    timelines = params_to_dict(
        db=db, cl="timeline", par="timestep_duration", mode=DictMode.DICT
    )
    if not timelines:
        return {}
    first = next(iter(timelines))
    data = timelines[first]
    if not isinstance(data, list):
        return {}
    durations: dict[str, float] = {}
    for key, dur in data:
        coerced = _coerce_float(dur)
        if coerced is not None:
            durations[str(key)] = coerced
    return durations


def _read_all_nodes(db: DatabaseMapping, state_nodes_of: dict[str, list[str]]) -> list[str]:
    """Sorted names of every ``node`` entity and of the built-in storages' state nodes."""
    states = [s for nodes in state_nodes_of.values() for s in nodes]
    return sorted(
        [item["entity_byname"][0] for item in db.get_entity_items(entity_class_name="node")] + states
    )


def _read_units_by_group(
    db: DatabaseMapping,
    all_nodes: list[str],
    state_nodes_of: dict[str, list[str]],
    labels: dict[str, str],
) -> tuple[dict[str, list[str]], str]:
    """Resolve aggregation units and the granularity.

    When one or more groups carry ``use_for_representative_periods == yes``, the
    aggregation units are those flagged groups, each resolved to its
    ``group__node`` members (``granularity = "group"``). A node that belongs to
    two or more flagged groups is reported on stdout (a plain ``print`` warning,
    no raise) and counted in EACH group.

    When no group is flagged — including on a pre-v68 database where the flag
    parameter is not yet defined (detected via the definition probe below) —
    the fallback is per-node: each node is its own aggregation unit
    (``granularity = "node"``).
    """
    # The flag parameter may be absent on a pre-v68 (un-migrated) database.
    # Probe the *definition* rather than swallowing every exception: a
    # genuinely-undefined parameter is the documented per-node fallback,
    # whereas a read failure on a parameter that *is* defined is a real
    # error that must surface instead of silently degrading to per-node.
    if not db.get_parameter_definition_item(
        entity_class_name="group",
        name="use_for_representative_periods",
    ):
        return {node: [node] for node in all_nodes}, "node"

    flags = params_to_dict(
        db=db,
        cl="group",
        par="use_for_representative_periods",
        mode=DictMode.DICT,
    )

    flagged = sorted(
        name for name, value in flags.items() if str(value) == _FLAG_YES
    )
    if not flagged:
        return {node: [node] for node in all_nodes}, "node"

    flagged_set = set(flagged)
    group_nodes: dict[str, set[str]] = {name: set() for name in flagged}
    for item in db.get_entity_items(entity_class_name="group__node"):
        group_name, node_name = item["element_name_list"]
        if group_name in flagged_set:
            group_nodes[group_name].add(node_name)
            # A built-in storage's state node is in the groups of its node.
            group_nodes[group_name].update(state_nodes_of.get(node_name, ()))

    # Report (do not raise) nodes shared by >= 2 flagged groups; count in each.
    node_to_groups: dict[str, list[str]] = {}
    for group_name in flagged:
        for node_name in group_nodes[group_name]:
            node_to_groups.setdefault(node_name, []).append(group_name)
    for node_name in sorted(node_to_groups):
        groups = sorted(node_to_groups[node_name])
        # A built-in storage's state node is in its node's groups: the node's line covers it.
        if len(groups) >= 2 and node_name not in labels:
            print(
                f"  Net-load: node '{node_name}' belongs to "
                f"{len(groups)} flagged representative-period groups "
                f"{groups} — counted in each."
            )

    units_by_group = {name: sorted(group_nodes[name]) for name in flagged}
    return units_by_group, "group"


def _print_unit_count_capacity_note(vre: dict[str, VreUnit]) -> None:
    """Name the VRE units whose net-load capacity reads ``existing`` as the number of units.

    Earlier FlexTool versions read ``existing`` as MW here also with ``virtual_unitsize``; for a unit with
    virtual_unitsize ≠ 1 and existing ≠ 0 the net load, and so the representative-period selection, changes.
    Printed once per read, only when such a unit exists.  A virtual_unitsize ≤ 0 is unset (existing is MW), so such
    a unit is not named.
    """
    changed = [(name, u) for name, u in vre.items()
               if u.unitsize > 0.0 and u.unitsize != 1.0 and u.existing_cap != 0.0]
    if not changed:
        return
    listing = ", ".join(f"{name} ({u.existing_cap / u.unitsize:g} × {u.unitsize:g} = {u.existing_cap:g} MW)"
                        for name, u in changed)
    print(f"Note: net-load clustering reads existing as the number of units of virtual_unitsize for {listing}. "
          f"Earlier FlexTool versions read existing as MW here, so representative periods selected before may "
          f"differ.", flush=True)


def read_netload_inputs(db: DatabaseMapping) -> NetloadInputs:
    """Read all net-load inputs from an open, scenario-filtered database mapping.

    Args:
        db: An open :class:`spinedb_api.DatabaseMapping`, already scenario-
            filtered by the caller (as ``preprocess`` does before reading time
            series). This function calls ``db.fetch_all("parameter_value")``
            defensively so it also works from a freshly-opened mapping in tests.

    Returns:
        A fully-populated :class:`NetloadInputs` with every collection sorted.
    """
    db.fetch_all("parameter_value")

    storages = built_in_storages(db)
    demand_ts, demand_scalar = _read_inflows(db, storages.inflows, storages.labels)
    profiles = _read_profiles(db)
    vre = _read_vre(db)
    _print_unit_count_capacity_note(vre)
    step_durations = _read_step_durations(db)
    all_nodes = _read_all_nodes(db, storages.state_nodes_of)
    units_by_group, granularity = _read_units_by_group(db, all_nodes, storages.state_nodes_of, storages.labels)

    return NetloadInputs(
        units_by_group=units_by_group,
        demand_ts=demand_ts,
        demand_scalar=demand_scalar,
        vre=vre,
        profiles=profiles,
        step_durations=step_durations,
        granularity=granularity,
        labels=storages.labels,
    )
