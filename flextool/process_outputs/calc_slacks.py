import pandas as pd

from flextool.process_outputs._annualize import annualize_dt_to_d, realized_timestep_weight, weighted_period_average


def reserve_period_average(frame: pd.DataFrame, par, reduced_cells=None) -> pd.DataFrame:
    """The period average of a per-step reserve frame (MW, rows ``(period, time)``):
    ``Σ_t w·Δt·X / Σ_t w·Δt`` over the period's steps (:func:`._annualize.weighted_period_average`), ``w`` the
    timestep weight of each step (a ``ValueError`` when a step has none).

    The rows of the steps whose solve left reserves out (``reduced_cells``, ``reduce_system_detail_method``) are
    emptied first, so they count in neither sum.  An empty frame gives an empty per-period frame.
    """
    if frame.empty or len(frame.index) == 0:
        if 'period' in (frame.index.names or ()):
            return frame.groupby(level='period').sum()
        return pd.DataFrame(index=pd.Index([], name='period'), columns=frame.columns, dtype=float)
    if reduced_cells:
        mask = reduced_cells.step_mask('reserves', frame.index)
        if mask.any():
            frame = frame.astype(float)
            frame.loc[mask, :] = float('nan')
    weight = realized_timestep_weight(par, frame.index, what='Reserve results')
    return weighted_period_average(frame, weight, par.step_duration)


def inertia_limit_on_slack_cells(limit: pd.DataFrame, q_inertia: pd.DataFrame) -> pd.DataFrame:
    """``group_inertia_limit`` on the ``(period, time) × group`` cells of ``vq_inertia``, 0 where it has no value.

    The limit is per (period, time); a step without a limit (not authored, or authored 0) has no requirement, so
    its slack is 0 MWs rather than a blank cell.  The 0 must not stand in for a limit that is there but whose index
    does not line up with the slack's (other level names, or time labels of another type or spelling): that would
    report every shortfall as 0.  A group whose limit has a value but none on the slack's cells raises.
    """
    if limit.empty or q_inertia.empty:
        return limit.reindex(index=q_inertia.index, columns=q_inertia.columns).fillna(0.0)
    if list(limit.index.names) != list(q_inertia.index.names):
        raise ValueError(f"group_inertia_limit is indexed by {list(limit.index.names)}, the inertia slack by "
                         f"{list(q_inertia.index.names)}")
    on_cells = limit.reindex(index=q_inertia.index, columns=q_inertia.columns)
    lost = [g for g in q_inertia.columns.intersection(limit.columns)
            if limit[g].notna().any() and not on_cells[g].notna().any()]
    if lost:
        raise ValueError(f"group_inertia_limit of {lost} has values, but none at the (period, time) steps of the "
                         f"inertia slack: the indexes do not line up")
    return on_cells.fillna(0.0)


def compute_slacks(par, s, v, r) -> None:
    """Compute slack and reserve quantities.

    Cost-term conventions (must match the LP objective in flextool.mod):

    * **Per-timestep slack terms** (node state, inertia, non-sync, reserve)
      are cost amounts held across each step.  The mod multiplies them by
      ``step_duration[d, t] * p_rp_cost_weight[d, t] *
      p_inflation_factor_operations_yearly[d] /
      complete_period_share_of_year[d] * pdt_branch_weight[d, t]``.  The
      branch weight is not applied here: normal outputs hold realized rows
      only, and a realized ``(d, t)`` has branch weight 1.  Here
      we store the *per-(d, t)* contribution with ``step_duration`` and
      ``timestep_weight`` already baked in (so it can still be totalled
      per-step by ``costs__dt.csv``).  The remaining period-level factors
      (``inflation`` and ``/ period_share``) are applied at
      ``calc_costs.costPenalty_d`` where ``costPenalty_dt`` is aggregated.

    * **Capacity-margin slack** is a per-period decision (no timestep
      dimension).  The mod term is
      ``vq * penalty_capacity_margin * 1000 *
      p_inflation_factor_operations_yearly``.  No step_duration, no
      timestep_weight, no period_share division (it is already a per-period
      quantity).

    The slack variables are read snapped (exactly 0 within the solver's noise, engine.output._solution_noise).
    """
    # Per-step scaling factor for all per-(d, t) cost terms:
    # step_duration × timestep_weight.  Combined once for readability.
    step_x_rp = par.step_duration.mul(par.timestep_weight, axis=0)

    # Reserve held at each step, MW: v_reserve counts in units of the process's unit size, like v_flow
    # (model/_reserve.py: MW = v_reserve · unitsize[p]).  A capacity held, not an energy: no step_duration.
    r.reserves_dt = v.reserve.mul(par.entity_unitsize, axis=1, level='process')
    # Average MW held over the period (item 188): Σ_t w·Δt·MW / Σ_t w·Δt over the period's realized steps,
    # w = timestep_weight (the ratio rule of the period shares; complete_period_share_of_year, the max over the
    # solves after a rolling union, is not needed).  Steps whose solve left reserves out
    # (reduce_system_detail_method) are zero-filled by the variable reader; they are left out of both sums, so a
    # period shared with a solve that kept reserves is not averaged with 0 MW.
    r.reserves_d = reserve_period_average(r.reserves_dt, par, getattr(s, 'reduced_cells', None))

    # upward_node_slack_dt is already MWh per step (q_state_up × step_duration),
    # so the period aggregate is a plain groupby-sum; no extra step_duration.
    # node_penalty_* are complete over
    # nodeBalance ∪ nodeBalancePeriod (⊇ the q_state nodes) and solve-keyed
    # (concat-unioned), so direct column
    # indexing is safe — no missing-column densify needed here.
    # The annualised ``_d`` reporting series weights each (d, t) by
    # par.timestep_weight (=1.0 with no/uniform timeset_weights →
    # byte-identical) before the period sum, matching the cost-weighted
    # objective.  The ``_d_sample`` sums (the Created / Removed / Inertia /
    # NonSync / Reserve lines of summary_solve.csv) are weighted the same way,
    # Σ_t w·Δt·slack, but not annualised (no / period_share, no inflation): the
    # slack over the represented sample, on the scale of "Time in use".  Before,
    # they were unweighted sums, which disagree with the penalty the objective
    # charges whenever the timestep weights are not uniform.
    r.upward_node_slack_dt = v.q_state_up.mul(par.step_duration, axis=0)
    r.upward_node_slack_d_sample = r.upward_node_slack_dt.mul(par.timestep_weight, axis=0).groupby('period').sum()
    r.upward_node_slack_d = annualize_dt_to_d(r.upward_node_slack_dt, par.timestep_weight, par.complete_period_share_of_year)
    r.downward_node_slack_dt = v.q_state_down.mul(par.step_duration, axis=0)
    r.downward_node_slack_d_sample = r.downward_node_slack_dt.mul(par.timestep_weight, axis=0).groupby('period').sum()
    r.downward_node_slack_d = annualize_dt_to_d(r.downward_node_slack_dt, par.timestep_weight, par.complete_period_share_of_year)
    # Node-state slack penalty: apply timestep_weight (step_duration already in _slack_dt).
    upward_node_penalty = r.upward_node_slack_dt.mul(par.node_penalty_up[v.q_state_up.columns]) \
                                               .mul(par.timestep_weight, axis=0)
    downward_node_penalty = r.downward_node_slack_dt.mul(par.node_penalty_down[v.q_state_down.columns]) \
                                                   .mul(par.timestep_weight, axis=0)
    r.costPenalty_node_state_upDown_dt = pd.concat([upward_node_penalty, downward_node_penalty], axis=1, keys=['up', 'down'], names=['upDown'])
    r.costPenalty_node_state_upDown_dt = r.costPenalty_node_state_upDown_dt.reorder_levels([1, 0], axis=1)
    r.costPenalty_node_state_upDown_d = r.costPenalty_node_state_upDown_dt.groupby(level='period').sum()

    # Inertia penalty: mod uses × step_duration × timestep_weight (objective line ~2380).
    # Per-step cost = q × inertia_limit × penalty × step_duration × timestep_weight.
    r.q_inertia_dt = v.q_inertia.mul(inertia_limit_on_slack_cells(par.group_inertia_limit, v.q_inertia))
    r.q_inertia_d_sample = r.q_inertia_dt.mul(step_x_rp, axis=0).groupby('period').sum()
    r.q_inertia_d = annualize_dt_to_d(r.q_inertia_dt, par.timestep_weight, par.complete_period_share_of_year, par.step_duration)
    r.costPenalty_inertia_dt = r.q_inertia_dt.mul(par.group_penalty_inertia).mul(step_x_rp, axis=0)

    # Non-synchronous penalty: mod uses × step_duration × timestep_weight (objective line ~2382).
    r.q_non_synchronous_dt = v.q_non_synchronous
    r.q_non_synchronous_d_sample = r.q_non_synchronous_dt.mul(step_x_rp, axis=0).groupby('period').sum()
    r.q_non_synchronous_d = annualize_dt_to_d(
        r.q_non_synchronous_dt, par.timestep_weight,
        par.complete_period_share_of_year, par.step_duration)
    r.costPenalty_non_synchronous_dt = r.q_non_synchronous_dt \
        .mul(par.group_penalty_non_synchronous) \
        .mul(step_x_rp, axis=0)

    # Capacity-margin penalty: per-period event; no step_duration, no rp_weight.
    # vq × penalty × 1000 × inflation.
    # Penalty is expressed per kW in the template; the ×1000 converts to /MW.
    # The slack table has a row for every period of the solve (the period axis of the cost below), empty where the
    # slack does not exist (a period without investment, a roll), and a column for every capacity-margin group.
    q = v.q_capacity_margin
    r.q_capacity_margin_d_not_annualized = q.reindex(
        index=q.index.union(par.inflation_factor_operations_yearly.index),
        columns=q.columns.union(pd.Index(list(s.groupCapacityMargin))))
    r.costPenalty_capacity_margin_d = r.q_capacity_margin_d_not_annualized \
        .mul(par.group_penalty_capacity_margin[s.groupCapacityMargin]) \
        .mul(1000.0) \
        .mul(par.inflation_factor_operations_yearly, axis=0) \
        .sum(axis=1)

    # vq_reserve is a fraction of the group's largest possible requirement
    # (``reserve_upDown_group_shortfall_scale``, the same multiplier the LP
    # uses in the reserve balances and the penalty; the reservation for
    # timeseries groups).  ``reindex``, not ``[...]``: the output static view keeps the reserve groups of every
    # solve, while a solve that left reserves out (``reduce_system_detail_method``) has no scale for them; those
    # cells become NaN, and ``reduced_cells`` empties them anyway.
    r.q_reserves_dt = v.q_reserve.mul(
        par.reserve_upDown_group_shortfall_scale.reindex(columns=v.q_reserve.columns), axis=1)
    r.q_reserves_d_sample = r.q_reserves_dt.mul(step_x_rp, axis=0).groupby(level='period').sum()
    r.q_reserves_d = annualize_dt_to_d(r.q_reserves_dt, par.timestep_weight, par.complete_period_share_of_year, par.step_duration)
    # Reserve slack penalty: step_duration is already here (line below);
    # add timestep_weight to match mod line ~2388.  ``shortfall_scale`` is the same multiplier the LP uses (it
    # equals the reservation for timeseries-only groups), so it is applied once here — not alongside
    # ``reservation``.  The scale is reindexed to vq_reserve's columns as above: its column level is named
    # ``upDown`` and vq_reserve's ``updown``, so a plain ``.mul`` of two frames whose columns differ in set or
    # order aligns on the level names and multiplies every group by every upDown (the penalty came out doubled).
    r.costPenalty_reserve_upDown_dt = v.q_reserve.mul(par.step_duration, axis=0) \
        .mul(par.timestep_weight, axis=0) \
        .mul(par.reserve_upDown_group_penalty.reindex(v.q_reserve.columns), axis=1) \
        .mul(par.reserve_upDown_group_shortfall_scale.reindex(columns=v.q_reserve.columns), axis=1)
