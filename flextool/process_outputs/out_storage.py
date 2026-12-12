"""Storage results: the ``storage_*`` tables, keyed by storage name.

A built-in storage in its own unit of measure (``unit_conversion`` c, node units per storage unit) reports each
quantity in the unit where it is measured (D57): the state, the energy capacity, the slacks, the charge and the
self discharge in the storage's unit; the discharge into its node in the node's unit; each loss in the unit of what
was drawn (the charge loss in the node's, the discharge loss in the storage's).  A ``round_trip`` storage's state node
is in its node's unit in the model (D49), so its state-side results are divided back by c
(:func:`state_conversions`).

The engine models a storage through the node that holds its state (``nodeState``; for ``node_is_the_storage`` the
storage's own node), so the calculations stay in the node vocabulary and the tables are re-keyed once, here, from
that node to the storage (``s.storage_state_node``, from the storage view's ``storage__state_node``).  The internal
entities of the built-in storages (``s.storage_internal``) are hidden from every other table by
:func:`hide_internal_entities`, so a result table shows only the storage (D16).
"""
import numpy as np
import pandas as pd

from flextool.process_outputs._annualize import annualize_dt_to_d
from flextool.process_outputs._solver_noise import capacity_by_step, snap_difference, snap_slack

#: The index / column levels whose values are entities (nodes, units, connections): an internal entity of a
#: built-in storage in one of them is hidden from the table.
ENTITY_LEVELS = ("node", "unit", "connection", "process", "source", "sink", "entity", "node_other")
#: The tables that keep the engine vocabulary, internal entities included (debug only).
ENGINE_NAMED_TABLES = frozenset({"entity_annuity_d_p"})


#: The columns of ``storage_flow_*_ep`` (a built-in storage's flows): the charge into the storage, the discharge into
#: its node, what the losses take on each way (the draw less the flow) and the self discharge.
FLOW_PARAMETERS = ("charge", "discharge", "charge_loss", "discharge_loss", "self_discharge")


def storage_of_node(s) -> dict[str, str]:
    """``{state node: storage}`` of the storages of the run."""
    pairs = s.storage_state_node
    return dict(zip(pairs.get_level_values("node"), pairs.get_level_values("storage")))


def storage_flows(s) -> pd.MultiIndex:
    """``(storage, process)`` of the built-in storages' internal connection (``round_trip``) or units
    (``separate``) (empty without one)."""
    flows = getattr(s, "storage_flow", None)
    return flows if flows is not None else pd.MultiIndex.from_arrays([[], []], names=["storage", "process"])


def storage_of_entity(s) -> dict[str, str]:
    """``{state node or internal process: storage}``: the engine entities whose results a storage reports."""
    flows = storage_flows(s)
    return {**storage_of_node(s), **dict(zip(flows.get_level_values("process"), flows.get_level_values("storage")))}


def flow_parts(s) -> dict[str, str]:
    """``{internal process: part}`` of the built-in storages' flow parts: ``flow`` for a ``round_trip`` storage's
    connection, ``charge`` for a ``separate`` storage's unit into its state node, ``discharge`` for the other."""
    state = {storage: node for node, storage in storage_of_node(s).items()}
    connections = set(s.process_connection)
    into = set(zip(s.process_sink.get_level_values(0), s.process_sink.get_level_values(1)))
    return {p: "flow" if p in connections else "charge" if (p, state[storage]) in into else "discharge"
            for storage, p in storage_flows(s)}


def unit_conversions(s) -> dict[str, float]:
    """``{storage: unit_conversion}`` (node units per storage unit; 1 for a storage without one)."""
    given = getattr(s, "storage_conversion", None) or {}
    return {storage: float(given.get(storage, 1.0)) for storage in storage_of_node(s).values()}


def state_conversions(s) -> dict[str, float]:
    """``{storage: k}``: the model's state-side amounts of the storage are k times its own units (its
    ``unit_conversion`` for a ``round_trip`` storage, whose state node is in its node's unit; 1 otherwise)."""
    parts = flow_parts(s)
    round_trip = {storage for storage, p in storage_flows(s) if parts[p] == "flow"}
    return {storage: (c if storage in round_trip else 1.0) for storage, c in unit_conversions(s).items()}


def to_storage_unit(frame, s, *, axis: str = "columns", level: str = "storage", inverse: bool = False):
    """*frame* with each storage's values (its *level* on the *axis*, ``columns`` or ``index``) in the storage's
    unit: divided by its :func:`state_conversions` factor (multiplied with *inverse*: a value per state-side unit).
    Unchanged when no storage converts."""
    factors = {storage: k for storage, k in state_conversions(s).items() if k != 1.0}
    if not factors:
        return frame
    index = frame.columns if axis == "columns" else frame.index
    labels = index.get_level_values(level) if isinstance(index, pd.MultiIndex) else index
    k = np.array([factors.get(str(x), 1.0) for x in labels])
    return frame.mul(k, axis=1 if axis == "columns" else 0) if inverse else \
        frame.div(k, axis=1 if axis == "columns" else 0)


def by_storage(index: pd.Index, s, level: "str | int" = "node") -> pd.Index:
    """*index* with its *level* (state nodes or internal connections; a name or a position) re-keyed to their
    storages, named ``storage``."""
    names = storage_of_entity(s)
    if isinstance(index, pd.MultiIndex):
        position = level if isinstance(level, int) else index.names.index(level)
        arrays = [index.get_level_values(i) for i in range(index.nlevels)]
        arrays[position] = pd.Index([names.get(str(n), n) for n in arrays[position]], dtype=object)
        out_names = list(index.names)
        out_names[position] = "storage"
        return pd.MultiIndex.from_arrays(arrays, names=out_names)
    return pd.Index([names.get(str(n), n) for n in index], name="storage", dtype=object)


def processes_by_storage(frame: pd.DataFrame, s, level: str = "process") -> pd.DataFrame:
    """*frame* with the internal processes of its column *level* (a built-in storage's connection or units) re-keyed
    to their storage, the columns that then repeat summed (a ``separate`` storage's two units); the level keeps its
    name, so the storage is one provider among the units and connections (the process reserve tables, D59).
    *frame* itself when it has no internal process."""
    names = {p: storage for storage, p in storage_flows(s)}
    if frame is None or frame.empty or not names or level not in frame.columns.names:
        return frame
    position = frame.columns.names.index(level)
    labels = frame.columns.get_level_values(position)
    if not any(str(x) in names for x in labels):
        return frame
    out = frame.copy()
    out.columns = pd.MultiIndex.from_tuples(
        [tuple(names.get(str(x), x) if i == position else x for i, x in enumerate(c)) for c in frame.columns],
        names=frame.columns.names)
    return out.T.groupby(level=list(range(out.columns.nlevels)), sort=False).sum(min_count=1).T


def storage_state(par, s, v, r, debug):
    """The stored energy of each storage at each step (MWh): its state node's ``v_state`` × unit size."""
    state = v.state.mul(par.entity_unitsize[s.node_state], level="node")
    state.columns = by_storage(state.columns, s)
    return [(to_storage_unit(state, s), 'storage_state_dt_e')]


def storage_state_rp(par, s, v, r, debug):
    """The stored energy of each blended-weight storage on the timeline steps of its base periods (MWh): the base
    period's chain level plus the weighted deviation of its representative blocks (``v_state_rp_level`` × unit
    size).  Nothing without representative periods."""
    level = v.state_rp_level
    if level is None or level.empty:
        return []
    level = level.mul(par.entity_unitsize[level.columns], level="node")
    level.columns = by_storage(level.columns, s)
    return [(to_storage_unit(level, s), 'storage_state_rp_dt_e')]


def storage_plan(par, s, v, r, debug):
    """What an upper solve's plan set for each storage at the horizon ends and period ends of the solves it contains,
    and how they met it (MWh): ``target`` (fix_quantity from the level plan of a solve with representative periods,
    or follow_quantity), ``floor`` (follow_quantity), ``level``, ``shortfall`` (follow_quantity) and ``clipped``
    (the plan above the capacity of the solve).  Rows at those steps only.  Nothing without a plan.

    The shortfall (the slack vq_follow_quantity_short) is 0 within solver precision of the node's largest
    target, floor or level at the step (_solver_noise.snap_slack)."""
    plan = getattr(v, "storage_plan", None)
    if plan is None or plan.empty or plan.columns.nlevels < 2:
        return []
    plan = plan.copy()
    parameter = plan.columns.get_level_values("parameter")
    is_short = parameter == "shortfall"
    if is_short.any():
        short = plan.loc[:, is_short]
        size = plan.loc[:, parameter.isin(["target", "floor", "level"])].abs().T.groupby(level="node").max().T
        scale = size.reindex(columns=short.columns.get_level_values("node")).set_axis(short.columns, axis=1)
        plan.loc[:, is_short] = snap_slack(short, scale)
    plan.columns = by_storage(plan.columns, s)
    return [(to_storage_unit(plan, s), 'storage_plan_dt_ep')]


def storage_usage(par, s, v, r, debug):
    """Net use of each storage with storage_nested_method fix_usage in each realised step (MWh: the flows out
    of its node minus the flows into it, times the step duration), the quantity an upper-level fix_usage caps."""
    usage = r.storage_usage_dt.copy()
    usage.columns = by_storage(usage.columns, s)
    return [(to_storage_unit(usage, s), 'storage_usage_dt_e')]


def _ends(s) -> tuple[dict[str, str], dict[str, str]]:
    """``({connection: first node}, {connection: second node})`` (``s.process_source`` / ``process_sink``)."""
    return (dict(zip(s.process_source.get_level_values(0), s.process_source.get_level_values(1))),
            dict(zip(s.process_sink.get_level_values(0), s.process_sink.get_level_values(1))))


def built_in_storage_nodes(s) -> dict[str, str]:
    """``{storage: the node it charges from and discharges to}`` of the built-in storages (the other end of its
    internal connection or units than its state node)."""
    state = {storage: node for node, storage in storage_of_node(s).items()}
    first, second = _ends(s)
    return {storage: second[p] if first[p] == state[storage] else first[p] for storage, p in storage_flows(s)}


def _arc(flow: pd.DataFrame, key: tuple) -> pd.Series:
    """The flow column *key* (``(process, source, sink)``, MW), 0 where the arc has none."""
    return flow[key] if key in flow.columns else pd.Series(0.0, index=flow.index)


def built_in_flows_dt(s, r) -> dict[str, dict[str, pd.Series]]:
    """``{storage: {into_storage, into_node, from_node, from_storage: MW per realised step}}`` of the built-in
    storages, from the flows of their internal connection or units (``r.flow_dt``; a unit's arcs are its input
    ``(p, node, p)`` and its output ``(p, p, node)``, as a connection's).  A process is measured where it delivers
    (D46), so *into_storage* is the charge and *into_node* the discharge; the draws are the flows at the sending
    end.  A signed-flow connection (``method_2way_1var_off``) carries both directions in one value, positive from
    its first node to its second; it has no losses."""
    flow = r.flow_dt
    state = {storage: node for node, storage in storage_of_node(s).items()}
    left, right = _ends(s)
    node_of = built_in_storage_nodes(s)
    one_var = {str(p) for p, m in s.process_method if m == "method_2way_1var_off"}
    out: dict[str, dict[str, pd.Series]] = {}
    for storage, p in storage_flows(s):
        n, first, second, node = state[storage], left[p], right[p], node_of[storage]
        if p in one_var:
            signed = _arc(flow, (p, first, p))
            forward, backward = signed.clip(lower=0.0), (-signed).clip(lower=0.0)
            into_n, into_x = (forward, backward) if second == n else (backward, forward)
            parts = {"into_storage": into_n, "into_node": into_x, "from_node": into_n, "from_storage": into_x}
        else:
            parts = {"into_storage": _arc(flow, (p, p, n)).clip(lower=0.0),
                     "into_node": _arc(flow, (p, p, node)).clip(lower=0.0),
                     "from_node": _arc(flow, (p, node, p)).clip(lower=0.0),
                     "from_storage": _arc(flow, (p, n, p)).clip(lower=0.0)}
        if storage in out:
            # A separate storage: its charging and discharging units add up.
            parts = {key: out[storage][key].add(series, fill_value=0.0) for key, series in parts.items()}
        out[storage] = parts
    return out


def storage_flow(par, s, v, r, debug):
    """The flows of each built-in storage (``storage_flow_dt_ep``, MW; ``storage_flow_d_ep``, MWh a year, annualised
    as the node balance): :data:`FLOW_PARAMETERS`; and its flows at its node: per step the net flow
    (``storage_node_flow_dt_ee``: the discharge into the node less the draw from it), per period *discharge* and
    *charge* (``storage_node_flow_d_eep``, the draw negative).  ``node_is_the_storage`` storages have none (their flows are
    the user's own units and connections)."""
    parts = built_in_flows_dt(s, r)
    if not parts:
        return []
    state = {storage: node for node, storage in storage_of_node(s).items()}
    conversion, k_of = unit_conversions(s), state_conversions(s)
    columns = {}
    # The size of each storage's flows for the noise rule: the capacity of its flow processes (_solver_noise).
    processes: dict[str, list] = {}
    for storage, p in storage_flows(s):
        processes.setdefault(storage, []).append(p)
    for storage, f in parts.items():
        node, c, k = state[storage], conversion[storage], k_of[storage]
        size = capacity_by_step(r.entity_all_capacity, r.flow_dt.index, processes.get(storage, [])).sum(axis=1)
        self_discharge = (r.self_discharge_loss_dt[node] if node in r.self_discharge_loss_dt.columns
                          else pd.Series(0.0, index=r.flow_dt.index))
        # The state side is in k × the storage's units, the node side in the node's (D57: each where measured).
        charge = f["into_storage"] / k
        values = {"charge": charge, "discharge": f["into_node"],
                  # The losses are differences of flows: 0 within solver precision of the flow capacity.
                  "charge_loss": snap_difference(f["from_node"], charge * c, scale=size),
                  "discharge_loss": snap_difference(f["from_storage"] / k, f["into_node"] / c, scale=size),
                  "self_discharge": self_discharge.reindex(r.flow_dt.index, fill_value=0.0) / k}
        for parameter in FLOW_PARAMETERS:
            columns[(storage, parameter)] = values[parameter]
    dt = pd.DataFrame(columns, index=r.flow_dt.index)
    dt.columns = pd.MultiIndex.from_tuples(list(columns), names=["storage", "parameter"])
    dt = dt.reindex(s.dt_realize_dispatch).fillna(0.0)
    d = annualize_dt_to_d(dt, par.timestep_weight, par.complete_period_share_of_year, par.step_duration,
                          div_level=1)
    # At the node (the node's unit), as the node balance's From / To storages; losses and self discharge are the
    # storage's.  Per step the net flow (storage_node_flow_dt_ee: the discharge into the node less the charging draw
    # from it); per period the two apart (storage_node_flow_d_eep: discharge positive, charge negative).
    node_of = built_in_storage_nodes(s)
    at_node = {}
    for storage, f in parts.items():
        at_node[(storage, node_of[storage], "discharge")] = f["into_node"]
        at_node[(storage, node_of[storage], "charge")] = -f["from_node"]
    gross_dt = pd.DataFrame(at_node, index=r.flow_dt.index)
    gross_dt.columns = pd.MultiIndex.from_tuples(list(at_node), names=["storage", "node", "parameter"])
    gross_dt = gross_dt.reindex(s.dt_realize_dispatch).fillna(0.0) + 0.0
    node_dt = gross_dt.T.groupby(level=["storage", "node"], sort=False).sum().T + 0.0
    node_d = annualize_dt_to_d(gross_dt, par.timestep_weight, par.complete_period_share_of_year, par.step_duration,
                               div_level=1)
    return [(dt, 'storage_flow_dt_ep'), (d, 'storage_flow_d_ep'),
            (node_dt, 'storage_node_flow_dt_ee'), (node_d, 'storage_node_flow_d_eep')]


def storage_slack(par, s, v, r, debug):
    """The slack of each built-in storage's state (its ``inflow`` spilled or left unserved): the internal state
    node's balance slack, by storage (``storage_slack_{up,down}_{dt,d}_e``; MW, MWh a year).  A
    ``node_is_the_storage`` storage's slack is its node's, in the node slack tables."""
    built_in = set(storage_flows(s).get_level_values("storage"))
    nodes = [n for n, storage in storage_of_node(s).items() if storage in built_in]
    results = []
    for direction, slack in (("up", v.q_state_up), ("down", v.q_state_down)):
        columns = [n for n in nodes if n in slack.columns]
        if not columns:
            continue
        dt = slack[columns].mul(par.node_capacity_for_scaling[columns], axis=1).clip(lower=0)
        dt.columns = by_storage(pd.Index(columns, name="node"), s)
        dt = to_storage_unit(dt, s)
        d = annualize_dt_to_d(dt, par.timestep_weight, par.complete_period_share_of_year, par.step_duration,
                              div_level=1)
        results += [(dt, f'storage_slack_{direction}_dt_e'), (d, f'storage_slack_{direction}_d_e')]
    return results


#: ``nodeGroup_flows`` types of a connection's or unit's flows (the flow into a group node, the draw from it).
GROUP_PROCESS_TYPES = ("from_connection", "to_connection", "from_unit", "to_unit")


def storage_group_flows(frame: pd.DataFrame, s, r, step_duration) -> pd.DataFrame:
    """``nodeGroup_flows_dt_gpe`` (*frame*, MWh per step, columns ``(group, type, item)``) with each built-in
    storage's internal connection or units shown as the storage: their columns replaced by ``from_storage`` (the
    discharge into the group's node) and ``to_storage`` (the charging draw from it, negative), item the storage's
    name, from :func:`built_in_flows_dt` (a signed-flow connection has one column for both directions)."""
    flows = storage_flows(s)
    if len(flows) == 0 or frame.shape[1] == 0:
        return frame
    names = dict(zip(flows.get_level_values("process"), flows.get_level_values("storage")))
    columns = frame.columns
    hit = [c for c in columns if c[1] in GROUP_PROCESS_TYPES and c[2] in names]
    if not hit:
        return frame
    groups = sorted({(g, names[item]) for g, _kind, item in hit})
    out = frame.drop(columns=hit)
    parts = built_in_flows_dt(s, r)
    for g, storage in groups:
        for kind, series, sign in (("from_storage", parts[storage]["into_node"], 1.0),
                                   ("to_storage", parts[storage]["from_node"], -1.0)):
            energy = sign * series.mul(step_duration, axis=0).reindex(out.index, fill_value=0.0)
            if (energy != 0).any():
                out[(g, kind, storage)] = energy
    out.columns = pd.MultiIndex.from_tuples(list(out.columns), names=columns.names)
    return out


def hide_internal_entities(results: dict, s) -> None:
    """Drop, in place, the rows and columns of the result tables, and the members of the index-valued sets, whose
    entity levels (:data:`ENTITY_LEVELS`, by level name) hold an internal entity of a built-in storage
    (``s.storage_internal``).  The ``storage_*`` tables and :data:`ENGINE_NAMED_TABLES` are not filtered."""
    internal = set(getattr(s, "storage_internal", ()))
    if not internal:
        return
    for name, frame in list(results.items()):
        if name.startswith("storage_") or name in ENGINE_NAMED_TABLES:
            continue
        if isinstance(frame, pd.DataFrame):
            results[name] = frame.loc[_visible(frame.index, internal), _visible(frame.columns, internal)]
        elif isinstance(frame, pd.Series):
            results[name] = frame.loc[_visible(frame.index, internal)]
        elif isinstance(frame, pd.Index):
            results[name] = frame[_visible(frame, internal)]


def _visible(index: pd.Index, internal: set[str]):
    """Boolean mask of the labels of *index* with no internal entity in an entity level."""
    keep = np.ones(len(index), dtype=bool)
    for i, level in enumerate(index.names):
        if level in ENTITY_LEVELS:
            values = index.get_level_values(i) if isinstance(index, pd.MultiIndex) else index
            keep &= ~pd.Index(values).astype(str).isin(internal)
    return keep
