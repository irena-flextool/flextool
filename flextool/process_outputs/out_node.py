import pandas as pd

from flextool.process_outputs._annualize import annualize_dt_to_d
from flextool.process_outputs.calc_capacity_flows import startup_draw_by_node
from flextool.process_outputs.out_storage import built_in_flows_dt, built_in_storage_nodes, storage_flows

# Storage node is surfaced in the node balance/price outputs only if it is
# wired to more than this many distinct processes.  A battery (one inverter,
# or separate charge + discharge units ⇒ ≤2 processes) stays hidden to avoid
# cluttering the outputs; a multi-use hub (e.g. a hydrogen node feeding an
# electrolyser, a turbine and several conversion routes ⇒ many processes) is
# surfaced automatically.
MULTI_USE_STORAGE_PROCESS_THRESHOLD = 2


def _multi_use_storage_nodes(s):
    """Storage nodes wired to more than the threshold of distinct processes.

    Counts distinct process *names* across the node's source- and sink-side
    arcs (``s.process_source`` / ``s.process_sink``), so a bidirectional unit
    appearing on both sides counts once.  Arc-level only — never touches the
    ``(d, t)`` timeline.  Returns a ``node``-named Index that is a subset of
    ``s.node_state``; the complement (boring storage) is what gets hidden.
    """
    if len(s.node_state) == 0:
        return s.node_state
    src = s.process_source.to_frame(index=False).rename(columns={"source": "node"})
    snk = s.process_sink.to_frame(index=False).rename(columns={"sink": "node"})
    arcs = pd.concat([src, snk], ignore_index=True)
    arcs = arcs[arcs["node"].isin(s.node_state)]
    if arcs.empty:
        return pd.Index([], name="node", dtype=s.node_state.dtype)
    counts = arcs.groupby("node")["process"].nunique()
    return pd.Index(
        counts.index[counts > MULTI_USE_STORAGE_PROCESS_THRESHOLD], name="node",
    )


def node_summary(par, s, v, r, debug):
    """Node balance summaries for periods and timesteps"""
    results = []

    categories = ['From units', 'From connections', 'Loss of load', 'To units', 'To connections', 'Self discharge', 'Excess load', 'Inflow']
    # A built-in storage's flows at its node are its own categories (present only in a run with one); its internal
    # connection or units are not among the connections and units.
    storage_processes = pd.Index(storage_flows(s).get_level_values("process"), name="process")
    connections = s.process_connection.difference(storage_processes)
    units = s.process_unit.difference(storage_processes)
    if len(storage_processes):
        categories = ['From units', 'From connections', 'From storages', 'Loss of load', 'To units',
                      'To connections', 'To storages', 'Self discharge', 'Excess load', 'Inflow']

    balanced_nodes = s.node_balance.union(s.node_balance_period)
    if debug:
        nodes = s.node
    else:
        # Hide boring storage nodes (batteries); keep multi-use storage hubs.
        hidden_storage = s.node_state.difference(_multi_use_storage_nodes(s))
        nodes = balanced_nodes.difference(hidden_storage)
    nodes_sink = s.node.copy().intersection(nodes)
    nodes_sink.name = 'sink'
    nodes_source = s.node.copy().intersection(nodes)
    nodes_source.name = 'source'

    # 1. Timestep-level node summary
    node_dt = pd.DataFrame(index=s.dt_realize_dispatch, columns=pd.MultiIndex.from_product([nodes, categories], names=['node', 'category']), dtype=float)

    # From units
    from_units = r.flow_dt[units.join(r.flow_dt.columns).join(nodes_sink, how='inner')].T.groupby('sink').sum().T
    from_units_cols = node_dt.columns[
                        node_dt.columns.get_level_values('node').isin(from_units.columns)
                        & node_dt.columns.get_level_values('category').isin(['From units'])]
    node_dt[from_units_cols] = from_units[from_units_cols.get_level_values('node')]

    # From connections
    from_connections = r.flow_dt[connections.join(r.flow_dt.columns).join(nodes_sink, how='inner')].T.groupby('sink').sum().T
    from_connections_cols = node_dt.columns[
                        node_dt.columns.get_level_values('node').isin(from_connections.columns)
                        & node_dt.columns.get_level_values('category').isin(['From connections'])]
    node_dt[from_connections_cols] = from_connections[from_connections_cols.get_level_values('node')]

    # Upward slack
    upward_slack_data = v.q_state_up.loc[:, v.q_state_up.columns.get_level_values('node').isin(balanced_nodes.intersection(nodes))].clip(lower=0)
    # node_capacity_for_scaling is complete over nodeBalance ∪
    # nodeBalancePeriod (⊇ q_state nodes), so direct column indexing is safe.
    upward_slack_data = upward_slack_data.mul(par.node_capacity_for_scaling[upward_slack_data.columns], axis=1)
    upward_slack_cols = node_dt.columns[
                        node_dt.columns.get_level_values('node').isin(upward_slack_data.columns.get_level_values('node'))
                        & node_dt.columns.get_level_values('category').isin(['Loss of load'])]
    node_dt[upward_slack_cols] = upward_slack_data[upward_slack_cols.get_level_values('node')]

    # To units (negative)
    to_units = -r.flow_dt[units.join(r.flow_dt.columns).join(nodes_source, how='inner')].T.groupby('source').sum().T
    # The start-up input that units take from the node (startup_input_method), as in nodeBalance_eq.
    draw = startup_draw_by_node(r)
    draw = draw[draw.columns.intersection(nodes)] if len(draw.columns) else draw
    if len(draw.columns):
        to_units = to_units.sub(draw.reindex(to_units.index), fill_value=0.0)
    to_units_cols = node_dt.columns[
                        node_dt.columns.get_level_values('node').isin(to_units.columns)
                        & node_dt.columns.get_level_values('category').isin(['To units'])]
    node_dt[to_units_cols] = to_units[to_units_cols.get_level_values('node')]

    # To connections (negative)
    to_connections = -r.flow_dt[connections.join(r.flow_dt.columns).join(nodes_source, how='inner')].T.groupby('source').sum().T
    to_connections_cols = node_dt.columns[
                        node_dt.columns.get_level_values('node').isin(to_connections.columns)
                        & node_dt.columns.get_level_values('category').isin(['To connections'])]
    node_dt[to_connections_cols] = to_connections[to_connections_cols.get_level_values('node')]

    # Built-in storages: the discharge into the node, the charging draw from it (negative)
    if len(storage_processes):
        node_of = built_in_storage_nodes(s)
        for storage, f in built_in_flows_dt(s, r).items():
            node = node_of[storage]
            if node in set(nodes):
                for category, series in (('From storages', f['into_node']), ('To storages', -f['from_node'])):
                    node_dt[(node, category)] = node_dt[(node, category)].fillna(0.0).add(
                        series.reindex(node_dt.index, fill_value=0.0))

    # Self discharge (negative)
    self_discharge = -r.self_discharge_loss_dt[r.self_discharge_loss_dt.columns.intersection(s.node_self_discharge.intersection(nodes))]
    self_discharge_cols = node_dt.columns[
                        node_dt.columns.get_level_values('node').isin(self_discharge.columns)
                        & node_dt.columns.get_level_values('category').isin(['Self discharge'])]
    node_dt[self_discharge_cols] = self_discharge[self_discharge_cols.get_level_values('node')]

    # Downward slack (negative)
    downward_slack_data = (-v.q_state_down.loc[:, v.q_state_down.columns.get_level_values('node').isin(balanced_nodes.intersection(nodes))]).clip(upper=0)
    downward_slack_data = downward_slack_data.mul(par.node_capacity_for_scaling[downward_slack_data.columns], axis=1)
    downward_slack_cols = node_dt.columns[
                        node_dt.columns.get_level_values('node').isin(downward_slack_data.columns.get_level_values('node'))
                        & node_dt.columns.get_level_values('category').isin(['Excess load'])]
    node_dt[downward_slack_cols] = downward_slack_data[downward_slack_cols.get_level_values('node')]

    # Inflow — par.node_inflow is energy per step (MWh/step).  Divide it by
    # step_duration in place so the Inflow column becomes a MW rate like every
    # other node__dt category (identity at step_duration == 1).  Dividing
    # node_dt's own inflow columns reuses the exact (period, time) index the
    # flow path already aligns against, so a stray/misaligned row cannot turn
    # into NaN and get silently zeroed by the fillna(0.0) below.
    inflow_cols = node_dt.columns[
                    node_dt.columns.get_level_values('node').isin(par.node_inflow.columns.intersection(nodes))
                    & node_dt.columns.get_level_values('category').isin(['Inflow'])]
    node_dt[inflow_cols] = par.node_inflow[inflow_cols.get_level_values('node')]
    node_dt[inflow_cols] = node_dt[inflow_cols].div(par.step_duration, axis=0)

    # Fill any remaining NaN values with 0
    node_dt = node_dt.fillna(0.0)

    results.append((node_dt, 'node_dt_ep'))

    # 2. Period-level node summary.  Every node__dt category is now a MW rate
    # (Inflow was divided by step_duration at the inflow block above), so the
    # table is internally consistent and each (d, t) row balances.  The period
    # path therefore multiplies all categories — inflow included — by
    # step_duration uniformly to get MWh per step.  (Algebra: the pre-fix
    # inflow period sum was Σ_t inflow_MWh_step·weight / share; after the fix
    # it is Σ_t (inflow_MWh_step / sd)·sd·weight / share — identical, so
    # node__d is unchanged.)
    energy_categories = [c for c in categories if c != 'Inflow']
    energy_cols = node_dt.columns[node_dt.columns.get_level_values('category').isin(energy_categories)]
    inflow_cols = node_dt.columns[node_dt.columns.get_level_values('category') == 'Inflow']

    # Weight each (d, t) by par.timestep_weight (=1.0 with no/uniform
    # timeset_weights → byte-identical) before the period sum, so reported
    # annual energy matches the cost-weighted objective.
    node_d_energy = annualize_dt_to_d(
        node_dt[energy_cols], par.timestep_weight,
        par.complete_period_share_of_year, par.step_duration, div_level=1)
    node_d_inflow = annualize_dt_to_d(
        node_dt[inflow_cols], par.timestep_weight,
        par.complete_period_share_of_year, par.step_duration, div_level=1)
    node_d = pd.concat([node_d_energy, node_d_inflow], axis=1).reindex(columns=node_dt.columns)

    results.append((node_d, 'node_d_ep'))

    return results


def node_additional_results(par, s, v, r, debug):
    """Additional node results: prices and slacks"""
    results = []

    # 1. Nodal prices — the per-(d,t) nodal-balance dual.  Per-step balance
    # nodes carry ``nodeBalance_eq``; nodes of coarse ``new_stepduration``
    # groups carry ``nodeBalanceCoarse_eq`` and ``bind_intraperiod_blocks``
    # nodes ``nodeBalanceBlock_eq``, broadcast to per-(d,t) — all merged into
    # ``v.dual_node_balance`` by ``write_v_dual_node_balance``.  Defensive intersection with the
    # available columns (order-preserving): every requested node normally
    # has a dual, but if a node genuinely lacks one (e.g. a future balance
    # mode without a dual writer) this omits it rather than raising
    # ``KeyError: None of [...] are in the columns``.
    # Mirror the node-balance summary: hide boring storage nodes (batteries),
    # keep multi-use storage hubs.  For a battery the balance dual is largely
    # redundant with the connected electricity node's price (and most prone to
    # degeneracy at the storage margin); for a multi-use hub (e.g. a hydrogen
    # node) it is the genuine, otherwise-unavailable marginal value of that
    # commodity — the case worth reporting.
    hidden_storage = s.node_state.difference(_multi_use_storage_nodes(s))
    price_nodes = s.node_balance.difference(hidden_storage).intersection(
        v.dual_node_balance.columns)
    results.append((v.dual_node_balance[price_nodes], 'node_prices_dt_e'))
    # balance_within_period nodes have one balance per solve and period: their price is per period (no table
    # without such nodes).
    if len(v.dual_node_balance_period.columns) > 0:
        results.append((v.dual_node_balance_period, 'node_prices_d_e'))

    # 2. Node upward slack (a storage's state is in storage_state_dt_e, out_storage) (MW at timestep; multiply by step_duration for MWh period)
    upward_slack = v.q_state_up.mul(par.node_capacity_for_scaling[s.node_balance.union(s.node_balance_period)], level=0).clip(lower=0)
    results.append((upward_slack, 'node_slack_up_dt_e'))
    upward_slack_d = annualize_dt_to_d(
        upward_slack, par.timestep_weight, par.complete_period_share_of_year,
        par.step_duration, div_level=1)
    results.append((upward_slack_d, 'node_slack_up_d_e'))

    # 3. Node downward slack (MW at timestep; multiply by step_duration for MWh period)
    downward_slack = v.q_state_down.mul(par.node_capacity_for_scaling[s.node_balance.union(s.node_balance_period)], level=0).clip(lower=0)
    results.append((downward_slack, 'node_slack_down_dt_e'))
    downward_slack_d = annualize_dt_to_d(
        downward_slack, par.timestep_weight, par.complete_period_share_of_year,
        par.step_duration, div_level=1)
    results.append((downward_slack_d, 'node_slack_down_d_e'))

    return results


def node_ramp_envelope(par, s, v, r, debug):
    """Ramp envelope of each node (``calc_ramp_envelope``): per transition t → t⁺ the net-load and demand ramps
    and the room of the units, storages, VRE and connections to move the node's supply up and down (down bands
    negative, MW); the hours a year each step stands for (the weight of the ramp histogram) and the length of
    each transition (Δt + Δt⁺)/2 (the ramp histogram's rate is the change over it)."""
    return [(r.node_ramp_envelope_dt_ep, 'node_ramp_envelope_dt_ep'),
            (r.timestep_hours_dt, 'timestep_hours_dt'),
            (r.transition_hours_dt, 'transition_hours_dt')]
