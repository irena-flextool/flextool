import pandas as pd

from flextool.process_outputs._annualize import annualize_dt_to_d
from flextool.process_outputs._solver_noise import snap_within


def _with_startup_draws(node_to_unit: pd.DataFrame, draw, s) -> "tuple[pd.DataFrame, pd.MultiIndex]":
    """``(node_to_unit with the units' start-up input draws, the (process, node) of the startup_only draws)``.

    The draw (``r.startup_draw_dt``, unit__inputNode.startup_input_method) is energy the unit takes from the node,
    as in nodeBalance_eq: added to the flow of a startup_and_input arc, its own column for a startup_only arc
    (which has no flow and no row in the arc sets)."""
    empty = pd.MultiIndex.from_tuples([], names=['process', 'node'])
    if draw is None or len(draw.columns) == 0:
        return node_to_unit, empty
    draw = draw[draw.columns[draw.columns.get_level_values('process').isin(s.process_unit)]]
    if len(draw.columns) == 0:
        return node_to_unit, empty
    draw = draw.reindex(node_to_unit.index)
    draw.columns = draw.columns.set_names(['process', 'node'])
    only = draw.columns.difference(node_to_unit.columns)
    out = node_to_unit.add(draw, fill_value=0.0)
    out.columns = out.columns.set_names(['process', 'node'])
    return out, pd.MultiIndex.from_tuples(list(only), names=['process', 'node'])


def _unit_sides(flows: pd.DataFrame, draw, s) -> "tuple[pd.DataFrame, pd.DataFrame, pd.MultiIndex]":
    """``(unit → node, node → unit with the start-up draws, the startup_only draws)`` of the units in *flows*
    (``r.flow_dt`` or its floors ``r.flow_floor_dt``, with *draw* the matching start-up draws), (process, node)
    columns."""
    unit_flows = flows[flows.columns[flows.columns.get_level_values('process').isin(s.process_unit)]]
    unit_to_node = unit_flows[unit_flows.columns[unit_flows.columns.droplevel('source').isin(s.process_sink)]]
    node_to_unit = unit_flows[unit_flows.columns[unit_flows.columns.droplevel('sink').isin(s.process_source)]]
    unit_to_node.columns = unit_to_node.columns.droplevel('source')
    node_to_unit.columns = node_to_unit.columns.droplevel('sink')
    unit_to_node.columns.names = ['process', 'node']
    node_to_unit.columns.names = ['process', 'node']
    node_to_unit, startup_only = _with_startup_draws(node_to_unit, draw, s)
    return unit_to_node, node_to_unit, startup_only


def _aggregate_sides(unit_to_node: pd.DataFrame, node_to_unit: pd.DataFrame, startup_only, par, s):
    """``(unit → group positive, negative, group → unit positive, negative)``: the flows of the dispatch groups'
    unit aggregates (``nodeGroupDispatch__processGroup__…``), split by the sign of the unit size, (group,
    group_aggregate) columns."""
    unit_to_group_set = s.nodeGroupDispatch__processGroup__process__unit__to_node.droplevel('unit')
    group_agg_sets = unit_to_node.columns.join(unit_to_group_set, how='inner')
    unit_to_group_selected = unit_to_node[group_agg_sets.droplevel(['group', 'group_aggregate'])]
    unit_to_group_selected.columns = group_agg_sets
    negatives = (par.entity_unitsize[unit_to_group_selected.columns.get_level_values('process')] < 0).values
    u2g_neg = unit_to_group_selected[unit_to_group_selected.columns[negatives]]
    u2g_pos = unit_to_group_selected[unit_to_group_selected.columns[~negatives]]

    group_to_unit_set = _with_startup_only_rows(
        s.nodeGroupDispatch__processGroup__process__node__to_unit.droplevel('unit'), startup_only, s, aggregate=True)
    group_agg_sets = node_to_unit.columns.join(group_to_unit_set, how='inner')
    group_to_unit_selected = node_to_unit[group_agg_sets.droplevel(['group', 'group_aggregate'])]
    group_to_unit_selected.columns = group_agg_sets
    negatives = (par.entity_unitsize[group_to_unit_selected.columns.get_level_values('process')] < 0).values
    g2u_neg = group_to_unit_selected[group_to_unit_selected.columns[negatives]]
    g2u_pos = group_to_unit_selected[group_to_unit_selected.columns[~negatives]]

    def _sum(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.T.groupby(level=['group', 'group_aggregate']).sum().T
    return _sum(u2g_pos), _sum(u2g_neg), _sum(g2u_pos), _sum(g2u_neg)


def _loss_sides(unit_to_node: pd.DataFrame, node_to_unit: pd.DataFrame, startup_only, s):
    """``(node → unit, unit → node)`` of the units wholly inside a dispatch group (its internal losses), (group,
    process, node) columns."""
    losses_set = s.nodeGroupDispatch__process_fully_inside
    group_losses_sets_node_to_unit = losses_set.join(node_to_unit.columns, how='inner')
    if len(startup_only) and len(group_losses_sets_node_to_unit):
        # A startup_only draw is an internal loss of a group only at a node of the group.
        only = set(startup_only)
        sets = group_losses_sets_node_to_unit
        keep = [(p, n) not in only or (g, n) in s.group_node
                for g, p, n in zip(sets.get_level_values('group'), sets.get_level_values('process'),
                                   sets.get_level_values('node'))]
        group_losses_sets_node_to_unit = sets[keep]
    group_losses_sets_unit_to_node = losses_set.join(unit_to_node.columns, how='inner')

    node_to_unit_filtered = node_to_unit[group_losses_sets_node_to_unit.droplevel('group')]
    unit_to_node_filtered = unit_to_node[group_losses_sets_unit_to_node.droplevel('group')]
    node_to_unit_filtered.columns = group_losses_sets_node_to_unit
    unit_to_node_filtered.columns = group_losses_sets_unit_to_node
    return node_to_unit_filtered, unit_to_node_filtered


def _startup_only_aggregators(s, p: str) -> list:
    """The flow aggregators (``s.flowAggregator``) of the unit ``p`` of a startup_only draw: those whose flowGroup
    lists the unit at any node.  The draw has no (process, node) membership of its own (a flowGroup cannot name a
    startup_only arc, ``validate_startup_inputs``), so it goes where the unit goes."""
    aggregators = getattr(s, 'flowAggregator', None)
    gpn = getattr(s, 'group_process_node', None)
    if aggregators is None or len(aggregators) == 0 or gpn is None or len(gpn) == 0:
        return []
    members = {(g, q) for g, q, _n in gpn}
    return [ga for ga in aggregators if (ga, p) in members]


def _with_startup_only_rows(node_set: pd.MultiIndex, startup_only: pd.MultiIndex, s, *,
                            aggregate: bool = False) -> pd.MultiIndex:
    """``node_set`` with the startup_only draws (process, node) of each dispatch group at a node of the group, unless
    the process is wholly inside the group (its draw is then an internal loss).

    ``aggregate`` False: ``node_set`` is (group, process, node) and gets the draws in no flow aggregator; True:
    ``node_set`` is (group, group_aggregate, process, node) and gets a row per aggregator of the draw."""
    if len(startup_only) == 0:
        return node_set
    inside = set(s.nodeGroupDispatch__process_fully_inside)
    rows = []
    for g in s.nodeGroupDispatch:
        for p, n in startup_only:
            if (g, n) not in s.group_node or (g, p) in inside:
                continue
            aggregators = _startup_only_aggregators(s, p)
            if aggregate:
                rows += [(g, ga, p, n) for ga in aggregators]
            elif not aggregators:
                rows.append((g, p, n))
    if not rows:
        return node_set
    names = ['group', 'group_aggregate', 'process', 'node'] if aggregate else ['group', 'process', 'node']
    extra = pd.MultiIndex.from_tuples(rows, names=names)
    return node_set.append(extra.reorder_levels(list(node_set.names))) if len(node_set) else extra


def compute_group_flows(par, s, v, r) -> None:
    """Compute all group-level flow aggregations (connection and unit flows, inflow, losses).

    v_flow in FlexTool is MW (MWh/h — length-of-time independent).  Period
    aggregations here multiply by par.step_duration before summing so that
    `_d` results are MWh (then annualized by dividing by
    complete_period_share_of_year).  par.node_inflow is already MWh/step
    (see mod comment at line 2319), so inflow-derived frames sum as-is.
    """
    step_duration = par.step_duration

    # --- Group connection flows (uses r.from_conn and r.to_conn from compute_connection_flows) ---

    # Helper: create an empty DataFrame with the expected MultiIndex column structure
    _empty_gp = pd.DataFrame(columns=pd.MultiIndex(levels=[[], []], codes=[[], []], names=['group', 'process']))
    _empty_gga = pd.DataFrame(columns=pd.MultiIndex(levels=[[], [], []], codes=[[], [], []], names=['group', 'group_aggregate', 'process']))

    from_conn_set = s.nodeGroupDispatch__process__connection__to_node_Not_in_aggregate.droplevel('connection')
    if not from_conn_set.empty and not r.from_conn.empty:
        group_sets = r.from_conn.columns.join(from_conn_set, how='inner')
        from_conn_selected = r.from_conn[group_sets.droplevel('group')]
        from_conn_selected.columns = group_sets
        r.nodeGroupDispatch__from_connection_not_in_aggregate__dt = from_conn_selected
    else:
        r.nodeGroupDispatch__from_connection_not_in_aggregate__dt = _empty_gp.copy()

    to_conn_set = s.nodeGroupDispatch__process__node__to_connection_Not_in_aggregate.droplevel('connection')
    if not to_conn_set.empty and not r.to_conn.empty:
        group_sets = r.to_conn.columns.join(to_conn_set, how='inner')
        to_conn_selected = r.to_conn[group_sets.droplevel('group')]
        to_conn_selected.columns = group_sets
        r.nodeGroupDispatch__to_connection_not_in_aggregate__dt = to_conn_selected
    else:
        r.nodeGroupDispatch__to_connection_not_in_aggregate__dt = _empty_gp.copy()

    r.nodeGroupDispatch__from_connection_not_in_aggregate__d = annualize_dt_to_d(r.nodeGroupDispatch__from_connection_not_in_aggregate__dt, par.timestep_weight, par.complete_period_share_of_year, step_duration) if not r.nodeGroupDispatch__from_connection_not_in_aggregate__dt.empty else _empty_gp.copy()
    r.nodeGroupDispatch__to_connection_not_in_aggregate__d = annualize_dt_to_d(r.nodeGroupDispatch__to_connection_not_in_aggregate__dt, par.timestep_weight, par.complete_period_share_of_year, step_duration) if not r.nodeGroupDispatch__to_connection_not_in_aggregate__dt.empty else _empty_gp.copy()

    from_conn_agg_set = s.nodeGroupDispatch__processGroup__process__connection__to_node.droplevel('connection')
    if not from_conn_agg_set.empty and not r.from_conn.empty:
        group_agg_sets = r.from_conn.columns.join(from_conn_agg_set, how='inner')
        from_conn_agg_selected = r.from_conn[group_agg_sets.droplevel(['group', 'group_aggregate'])]
        from_conn_agg_selected.columns = group_agg_sets
        r.nodeGroupDispatch__from_connection_aggregate__dt = from_conn_agg_selected.T.groupby(level=['group', 'group_aggregate']).sum().T
    else:
        r.nodeGroupDispatch__from_connection_aggregate__dt = _empty_gga.copy()

    to_conn_agg_set = s.nodeGroupDispatch__processGroup__process__node__to_connection.droplevel('connection')
    if not to_conn_agg_set.empty and not r.to_conn.empty:
        group_agg_sets = to_conn_agg_set.join(r.to_conn.columns)
        to_conn_agg_selected = r.to_conn[group_agg_sets.droplevel(['group', 'group_aggregate'])]
        to_conn_agg_selected.columns = group_agg_sets
        r.nodeGroupDispatch__to_connection_aggregate__dt = to_conn_agg_selected.T.groupby(level=['group', 'group_aggregate']).sum().T
    else:
        r.nodeGroupDispatch__to_connection_aggregate__dt = _empty_gga.copy()

    r.nodeGroupDispatch__from_connection_aggregate__d = annualize_dt_to_d(r.nodeGroupDispatch__from_connection_aggregate__dt, par.timestep_weight, par.complete_period_share_of_year, step_duration) if not r.nodeGroupDispatch__from_connection_aggregate__dt.empty else _empty_gga.copy()
    r.nodeGroupDispatch__to_connection_aggregate__d = annualize_dt_to_d(r.nodeGroupDispatch__to_connection_aggregate__dt, par.timestep_weight, par.complete_period_share_of_year, step_duration) if not r.nodeGroupDispatch__to_connection_aggregate__dt.empty else _empty_gga.copy()

    losses_set = s.nodeGroupDispatch__process_fully_inside
    if not losses_set.empty and not r.connection_losses_dt.empty:
        group_losses_sets = r.connection_losses_dt.columns.join(losses_set, how='inner')
        losses_selected = r.connection_losses_dt[group_losses_sets.droplevel('group')]
        losses_selected.columns = group_losses_sets
        r.nodeGroupDispatch_Internal_connection_losses__dt = losses_selected
        r.nodeGroupDispatch_Internal_connection_losses__d = annualize_dt_to_d(r.nodeGroupDispatch_Internal_connection_losses__dt, par.timestep_weight, par.complete_period_share_of_year, step_duration)
    else:
        r.nodeGroupDispatch_Internal_connection_losses__dt = pd.DataFrame()
        r.nodeGroupDispatch_Internal_connection_losses__d = pd.DataFrame()

    # --- Group unit flows ---
    # The flows and, for the differences below, their floors (_solver_noise), through the same selections.
    unit_to_node, node_to_unit, startup_only = _unit_sides(r.flow_dt, getattr(r, 'startup_draw_dt', None), s)
    floor_to_node, floor_to_unit, _ = _unit_sides(r.flow_floor_dt, getattr(r, 'startup_draw_floor_dt', None), s)

    unit_to_node_set = s.nodeGroupDispatch__process__unit__to_node_Not_in_aggregate.droplevel('unit')
    group_sets = unit_to_node.columns.join(unit_to_node_set, how='inner')
    unit_to_node_selected = unit_to_node[group_sets.droplevel('group')]
    unit_to_node_selected.columns = group_sets
    r.nodeGroupDispatch__unit_to_node_not_in_aggregate__dt = unit_to_node_selected

    node_to_unit_set = _with_startup_only_rows(
        s.nodeGroupDispatch__process__node__to_unit_Not_in_aggregate.droplevel('unit'), startup_only, s)
    group_sets = node_to_unit.columns.join(node_to_unit_set, how='inner')
    node_to_unit_selected = node_to_unit[group_sets.droplevel('group')]
    node_to_unit_selected.columns = group_sets
    r.nodeGroupDispatch__node_to_unit_not_in_aggregate__dt = node_to_unit_selected

    r.nodeGroupDispatch__unit_to_node_not_in_aggregate__d = annualize_dt_to_d(r.nodeGroupDispatch__unit_to_node_not_in_aggregate__dt, par.timestep_weight, par.complete_period_share_of_year, step_duration)
    r.nodeGroupDispatch__node_to_unit_not_in_aggregate__d = annualize_dt_to_d(r.nodeGroupDispatch__node_to_unit_not_in_aggregate__dt, par.timestep_weight, par.complete_period_share_of_year, step_duration)

    u2g_pos, u2g_neg, g2u_pos, g2u_neg = _aggregate_sides(unit_to_node, node_to_unit, startup_only, par, s)
    f_u2g_pos, f_u2g_neg, f_g2u_pos, f_g2u_neg = _aggregate_sides(floor_to_node, floor_to_unit, startup_only, par, s)
    r.nodeGroupDispatch__group_aggregate_Unit_to_group_positive__dt = u2g_pos
    r.nodeGroupDispatch__group_aggregate_Unit_to_group_negative__dt = u2g_neg
    r.nodeGroupDispatch__group_aggregate_Group_to_unit_positive__dt = g2u_pos
    r.nodeGroupDispatch__group_aggregate_Group_to_unit_negative__dt = g2u_neg

    # Net aggregates and internal losses are differences of flows: 0 within the floors of the flows.
    r.nodeGroupDispatch__group_aggregate_Unit_to_group__dt = snap_within(
        u2g_pos.sub(g2u_neg, fill_value=0.0), f_u2g_pos.add(f_g2u_neg, fill_value=0.0))
    r.nodeGroupDispatch__group_aggregate_Group_to_unit__dt = snap_within(
        g2u_pos.sub(u2g_neg, fill_value=0.0), f_g2u_pos.add(f_u2g_neg, fill_value=0.0))

    r.nodeGroupDispatch__group_aggregate_Group_to_unit__d = annualize_dt_to_d(r.nodeGroupDispatch__group_aggregate_Group_to_unit__dt, par.timestep_weight, par.complete_period_share_of_year, step_duration)
    r.nodeGroupDispatch__group_aggregate_Unit_to_group__d = annualize_dt_to_d(r.nodeGroupDispatch__group_aggregate_Unit_to_group__dt, par.timestep_weight, par.complete_period_share_of_year, step_duration)

    node_to_unit_filtered, unit_to_node_filtered = _loss_sides(unit_to_node, node_to_unit, startup_only, s)
    floor_to_unit_filtered, floor_to_node_filtered = _loss_sides(floor_to_node, floor_to_unit, startup_only, s)
    unit_losses_dt = snap_within(node_to_unit_filtered.sub(unit_to_node_filtered, fill_value=0.0),
                                 floor_to_unit_filtered.add(floor_to_node_filtered, fill_value=0.0))
    r.nodeGroupDispatch_Internal_unit_losses__dt = unit_losses_dt
    r.nodeGroupDispatch_Internal_unit_losses__d = annualize_dt_to_d(r.nodeGroupDispatch_Internal_unit_losses__dt, par.timestep_weight, par.complete_period_share_of_year, step_duration)

    # --- Node inflow by group ---
    dt_dispatch_idx = s.dt_realize_dispatch
    r_group_inflow = pd.DataFrame(0.0, index=dt_dispatch_idx, columns=s.nodeGroupDispatch, dtype=float)
    for g in s.nodeGroupDispatch:
        inflow = pd.Series(0.0, index=dt_dispatch_idx)
        for n in s.node:
            if (g, n) in s.group_node and (n, 'no_inflow') not in s.node__inflow_method:
                if n in par.node_inflow.columns:
                    inflow = inflow + par.node_inflow[n]
        r_group_inflow[g] = inflow
    r.group_node_inflow_dt = r_group_inflow

    r.group_node_inflow_d = (
        r.group_node_inflow_dt[
            r.group_node_inflow_dt.index.get_level_values('period').isin(s.d_realized_period)
        ].groupby(level='period').sum() if not r.group_node_inflow_dt.empty
        else pd.DataFrame(0.0, index=s.d_realized_period, columns=s.nodeGroupDispatch))

    # --- Storage state losses by group ---
    r_group_state_losses = pd.DataFrame(0.0, index=dt_dispatch_idx, columns=s.nodeGroupDispatch, dtype=float)
    for g in s.nodeGroupDispatch:
        losses = pd.Series(0.0, index=dt_dispatch_idx)
        for n in s.node_self_discharge:
            if (g, n) in s.group_node and n in r.self_discharge_loss_dt.columns:
                losses += r.self_discharge_loss_dt[n].reindex(dt_dispatch_idx, fill_value=0)
        r_group_state_losses[g] = losses
    r.group_node_state_losses__dt = r_group_state_losses

    r.group_node_state_losses__d = (
        r.group_node_state_losses__dt[
            r.group_node_state_losses__dt.index.get_level_values('period').isin(s.d_realized_period)
        ].groupby(level='period').sum() if not r.group_node_state_losses__dt.empty
        else pd.DataFrame(0.0, index=s.d_realized_period, columns=s.nodeGroupDispatch))

    # --- Node slack by group ---
    r.group_node_up_slack__dt = pd.DataFrame(index=s.dt_realize_dispatch)
    r.group_node_down_slack__dt = pd.DataFrame(index=s.dt_realize_dispatch)
    balanced = s.node_balance.union(s.node_balance_period)   # the nodes with balance slack variables
    for g in s.nodeGroupDispatch:
        g_node = s.group_node[s.group_node.get_level_values('node').isin(balanced)
                              & s.group_node.get_level_values('group').isin([g])].get_level_values('node')
        # Nodes with penalty_method == 'off' carry NO balance-slack variables,
        # so they have no column in the slack frames.  Intersect (order-
        # preserving) with the available columns rather than raising
        # ``KeyError: None of [...] are in the columns`` — a hardened node
        # simply contributes 0 to the group slack.
        g_node_up = g_node.intersection(r.upward_node_slack_dt.columns)
        g_node_down = g_node.intersection(r.downward_node_slack_dt.columns)
        r.group_node_up_slack__dt[g] = r.upward_node_slack_dt[g_node_up].sum(axis=1)
        r.group_node_down_slack__dt[g] = r.downward_node_slack_dt[g_node_down].sum(axis=1)
