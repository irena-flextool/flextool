"""The slacks, their penalties and the reserves held."""
from __future__ import annotations

import polars as pl

from flextool.process_outputs._annualize import annualized, on_both, realized_timestep_weight, weighted_period_average
from flextool.process_outputs.out_n_1_security import overload_penalty, overload_sample
from flextool.result_table import ResultTable, labels_of_both


def reserve_period_average(reserves: ResultTable, par, reduced_cells=None) -> ResultTable:
    """The period average of the per-step table *reserves* (MW, rows ``(period, time)``):
    ``Σ_t w·Δt·X / Σ_t w·Δt`` over the period's steps (:func:`._annualize.weighted_period_average`), ``w`` the
    timestep weight of each step (a ``ValueError`` when a step has none).

    The rows of the steps whose solve left reserves out (``reduced_cells``, ``reduce_system_detail_method``) are
    emptied first, so they count in neither sum.
    """
    if reserves.is_empty:
        return reserves.sum_rows(["period"])
    if reduced_cells:
        reserves = reserves.emptied(reduced_cells.step_mask("reserves", reserves.rows))
    weight = realized_timestep_weight(par, reserves.rows, what="Reserve results")
    return weighted_period_average(reserves, weight, par.step_duration)


def inertia_limit_on_slack_cells(limit: ResultTable, q_inertia: ResultTable) -> ResultTable:
    """``group_inertia_limit`` on the ``(period, time) × group`` cells of ``vq_inertia``, 0 where it has no value.

    The limit is per (period, time); a step without a limit (not authored, or authored 0) has no requirement, so
    its slack is 0 MWs rather than a blank cell.  The 0 must not stand in for a limit that is there but whose steps
    do not line up with the slack's (other level names, or another spelling of the time labels): that would
    report every shortfall as 0.  A group whose limit has a value but none on the slack's cells raises.
    """
    if limit.rows.columns != q_inertia.rows.columns and not limit.is_empty:
        raise ValueError(f"group_inertia_limit is indexed by {limit.rows.columns}, the inertia slack by {q_inertia.rows.columns}")
    given = limit.pick(q_inertia.columns, missing="empty")
    on_cells = given.on_rows(q_inertia.rows, missing="empty") if limit.rows.height else given.at_rows(pl.Series([None] * q_inertia.rows.height, dtype=pl.UInt32), q_inertia.rows)
    lost = [group for group, column in zip(q_inertia.columns.to_series(), given.values.columns, strict=True)
            if q_inertia.rows.height and given.values[column].count() and not on_cells.values[column].count()]
    if lost:
        raise ValueError(f"group_inertia_limit of {lost} has values, but none at the (period, time) steps of the "
                         f"inertia slack: the indexes do not line up")
    return on_cells.filled(0.0)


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
      ``calc_costs.costPenalty_d`` where the tables of ``calc_costs.PENALTY_COSTS`` are aggregated.  **A new slack**: its amount and its
      penalty per step as here (:func:`penalty` below), then its name in ``PENALTY_COSTS``.

    * **Capacity-margin slack** is a per-period decision (no timestep
      dimension).  The mod term is
      ``vq * penalty_capacity_margin * 1000 *
      p_inflation_factor_operations_yearly``.  No step_duration, no
      timestep_weight, no period_share division (it is already a per-period
      quantity).

    The slack variables are read snapped (exactly 0 within the solver's noise, engine.output._solution_noise).
    """
    # Per-step scaling factor for all per-(d, t) cost terms: step_duration × timestep_weight.
    step_x_rp = par.step_duration.times(par.timestep_weight)
    # A single solve that looks ahead has steps that are not realized: a cost table has them as empty rows, so the cost of their periods is 0.
    steps = step_x_rp.rows

    def penalty(slack: ResultTable, price: ResultTable) -> ResultTable:
        """The cost per step (CUR) of the *slack* (MW, MWs) at its *price*: slack · price · step_duration · timestep_weight."""
        return slack.times(price, missing="empty").times(step_x_rp).on_rows(steps, missing="empty")

    def sample(slack: ResultTable) -> ResultTable:
        """Σ_t slack · step_duration · timestep_weight per period: the slack over the represented sample, on the scale of "Time in use" (the
        Created / Removed / Inertia / NonSync / Reserve / N1Overload lines of summary_solve.csv).  Not annualised (no / period_share, no inflation)."""
        return slack.times(step_x_rp).sum_rows(["period"])

    # Reserve held at each step, MW: v_reserve counts in units of the process's unit size, like v_flow
    # (model/_reserve.py: MW = v_reserve · unitsize[p]).  A capacity held, not an energy: no step_duration.
    r.reserves_dt = v.reserve.times_column(par.entity_unitsize.factors(process=par.entity_unitsize.rows.columns[0]), missing="empty")
    # Average MW held over the period (item 188): Σ_t w·Δt·MW / Σ_t w·Δt over the period's realized steps,
    # w = timestep_weight (the ratio rule of the period shares; complete_period_share_of_year, the max over the
    # solves after a rolling union, is not needed).  Steps whose solve left reserves out
    # (reduce_system_detail_method) are zero-filled by the variable reader; they are left out of both sums, so a
    # period shared with a solve that kept reserves is not averaged with 0 MW.
    r.reserves_d = reserve_period_average(r.reserves_dt, par, getattr(s, 'reduced_cells', None))

    # Node balance: q_state is MW, the slack tables MWh per step.  node_penalty_* are complete over
    # nodeBalance ∪ nodeBalancePeriod (⊇ the q_state nodes) and solve-keyed (concat-unioned).
    r.upward_node_slack_dt, r.downward_node_slack_dt = (q.times(par.step_duration) for q in (v.q_state_up, v.q_state_down))
    r.upward_node_slack_d_sample, r.downward_node_slack_d_sample = sample(v.q_state_up), sample(v.q_state_down)
    r.costPenalty_node_state_upDown_dt = penalty(v.q_state_up, par.node_penalty_up).with_levels(node="node", upDown=pl.lit("up")).beside(
        penalty(v.q_state_down, par.node_penalty_down).with_levels(node="node", upDown=pl.lit("down")))

    # Inertia and synchronous generation: the penalty is per period; the cost tables of the groups have a column for every group with a penalty.
    def of_groups(slack: ResultTable, price: ResultTable) -> ResultTable:
        return penalty(slack, price).pick(labels_of_both(slack.columns, price.columns), missing="empty")

    r.q_inertia_dt = v.q_inertia.times(inertia_limit_on_slack_cells(par.group_inertia_limit, v.q_inertia))
    r.q_inertia_d_sample, r.q_inertia_d = sample(r.q_inertia_dt), annualized(r.q_inertia_dt, par, power=True)
    r.costPenalty_inertia_dt = of_groups(r.q_inertia_dt, par.group_penalty_inertia)
    r.q_non_synchronous_dt = v.q_non_synchronous
    r.q_non_synchronous_d_sample, r.q_non_synchronous_d = sample(r.q_non_synchronous_dt), annualized(r.q_non_synchronous_dt, par, power=True)
    r.costPenalty_non_synchronous_dt = of_groups(r.q_non_synchronous_dt, par.group_penalty_non_synchronous)

    # The overloads of N-1 security, which the engine reports with their cost.
    r.costPenalty_n_1_overload_dt = overload_penalty(v, s.dt_realize_dispatch).on_rows(steps, missing="empty")
    r.n_1_overload_d_sample = overload_sample(v)

    # Capacity margin: per-period event; no step_duration, no rp_weight.
    # vq × penalty × 1000 × inflation.
    # Penalty is expressed per kW in the template; the ×1000 converts to /MW.
    # The slack table has a row for every period in use, empty where the slack does not exist (a period without
    # investment, a roll), and a column for every capacity-margin group.
    q = v.q_capacity_margin
    groups = labels_of_both(q.columns, s.groupCapacityMargin)
    r.q_capacity_margin_d_not_annualized = q = q.on_rows(labels_of_both(q.rows, s.period_in_use), missing="empty").pick(groups, missing="empty")
    # By group (the group cost tables) and its sum (the system line).
    r.costPenalty_capacity_margin_dg = on_both(q.times(par.group_penalty_capacity_margin, missing="empty").scaled(1000.0),
                                               par.inflation_factor_operations_yearly, ResultTable.times)
    r.costPenalty_capacity_margin_d = r.costPenalty_capacity_margin_dg.sum_columns([])

    # vq_reserve is a fraction of the group's largest possible requirement
    # (``reserve_upDown_group_shortfall_scale``, the same multiplier the LP
    # uses in the reserve balances and the penalty; the reservation for
    # timeseries groups), so the scale is applied once — not alongside ``reservation``.  The output static view keeps the reserve groups of every
    # solve, while a solve that left reserves out (``reduce_system_detail_method``) has no scale for them; those
    # cells are empty, and ``reduced_cells`` empties them anyway.
    levels = v.q_reserve.columns.columns
    scale = par.reserve_upDown_group_shortfall_scale
    r.q_reserves_dt = v.q_reserve.times(scale.with_levels(**dict(zip(levels, scale.columns.columns, strict=True))), missing="empty")
    if scale.columns.height:
        # The table has the steps of the scale, also those that the solve looks ahead to (empty), in the order of the run, and those of a solve
        # without reserves, which has no scale.
        r.q_reserves_dt = r.q_reserves_dt.on_rows(pl.concat([scale.rows, v.q_reserve.rows]).unique(maintain_order=True), missing="empty")
    r.q_reserves_d_sample, r.q_reserves_d = sample(r.q_reserves_dt), annualized(r.q_reserves_dt, par, power=True)
    prices = par.reserve_upDown_group_penalty
    prices = prices.factors(**dict(zip(levels, prices.rows.columns, strict=True)))
    r.costPenalty_reserve_upDown_dt = r.q_reserves_dt.times_column(prices, missing="empty").times(step_x_rp).on_rows(steps, missing="empty")
