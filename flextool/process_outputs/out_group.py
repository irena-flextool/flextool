"""Output functions for node group results."""
from __future__ import annotations

from dataclasses import replace
from typing import Literal

import polars as pl

from flextool.process_outputs._annualize import annualized, realized_timestep_weight
from flextool.process_outputs.out_storage import storage_group_flows
from flextool.result_table import ResultTable


def nodes_with_inflow(s) -> pl.DataFrame:
    """The members ``(group, node)`` of the node groups that have an inflow method (not 'no_inflow')."""
    methods = getattr(s, "node__inflow_method", None)
    members = s.group_node.unique(maintain_order=True)
    return members if methods is None else members.join(methods.filter(pl.col("method") == "no_inflow"), on="node", how="anti", maintain_order="left")


def by_group(table: ResultTable, members: pl.DataFrame, groups: pl.DataFrame, steps: pl.DataFrame, side: str = "node", *,
             missing: 'Literal["empty", 0]' = 0, spread: bool = False) -> ResultTable:
    """*table* on the realized *steps* (*missing*: a step it lacks), its columns summed over the nodes (its level *side*) that *members*
    ``(group, node)`` gives each of *groups*; 0 for a group without such a column.  *spread*: as in ``ResultTable.sum_columns``."""
    if not table.columns.height:
        table = ResultTable.of_matrix(steps, pl.DataFrame(schema={side: pl.String}), [])
    of = members.join(groups, on="group", how="semi", maintain_order="left").rename({"node": side})
    return table.pick(of, missing="skip").on_rows(steps, missing=missing).sum_columns(["group"], spread=spread).pick(groups, missing=0)


def _vre_flows(s, r) -> ResultTable:
    """The flows of the VRE processes (MW).  The node-group indicators and ``nodeGroup_VRE_share`` both take the VRE energy from
    here, so '2. VRE share of demand' and ``nodeGroup_VRE_share_d_g`` agree."""
    return r.flow_dt.where(columns=pl.col("process").is_in(s.process_VRE["process"].to_list()))


def _share(part: ResultTable, whole: ResultTable) -> ResultTable:
    """``part / whole``, 0 where *whole* is 0 or empty."""
    return part.ratio(whole, by_zero=0).filled(0.0)


def _horizon_sum(sums_d: ResultTable, par) -> ResultTable:
    """``Σ_d years[d]·sums[d]/share[d]``: the total over the horizon of weighted per-period sample sums, one row ``horizon`` *total*.
    ``years_represented[d] / complete_period_share_of_year[d]`` turns the sample sum of a period into its energy over the years
    the period represents."""
    periods = sums_d.rows
    given = getattr(par, "years_represented_d", None)
    # No years_represented: every period represents one year (the model default).
    years = (ResultTable.total(periods, pl.repeat(1.0, periods.height, eager=True)) if given is None
             else given.on_rows(periods, missing="empty").filled(1.0))
    factor = years.ratio(par.complete_period_share_of_year.on_rows(periods, missing="empty")).filled(0.0)
    one_label = periods.with_columns(horizon=pl.lit("total")).select("horizon")
    return replace(sums_d.times(factor), rows=one_label).sum_rows(["horizon"])


def _measures(parts: dict[str, ResultTable]) -> ResultTable:
    """The tables *parts* (columns ``group``) as one, rows (group, …), a column ``parameter`` for each."""
    named = [table.with_levels(group="group", parameter=pl.lit(name)) for name, table in parts.items()]
    return named[0].beside(*named[1:]).stacked("group", first=True)


def nodeGroup_indicators(par, s, v, r, debug):
    """Node group indicator results by period and time.

    Time-step table ``nodeGroup_gdt_p``: energies in MWh/step and the shares
    of the step.  Period table ``nodeGroup_gd_p``: every share is a ratio of
    weighted sums over the period's realized steps,
    ``share_X[d] = Σ_t w[d,t]·X[d,t] / Σ_t w[d,t]·Y[d,t]`` with
    ``w = par.timestep_weight``, never a sum or a mean of the step shares:

    - 1. Loss of load share = loss of load / inflow
    - 2. VRE share of demand = VRE generation / inflow
    - 3. Excess load share = excess load / inflow
    - 4. Curtailed VRE of demand = curtailed VRE / inflow
    - 6. Curtailed VRE of potential VRE = curtailed VRE / potential VRE

    The years represented and ``complete_period_share_of_year`` cancel in
    each of these ratios (numerator and denominator are from the same
    period), so a share must not be annualised.  '5. Annualized inflow' is
    the sum of the dt column '7', which is already weighted.

    Horizon table ``nodeGroup_g_p``: the same shares over all periods, as
    ratios of the energies ``Σ_d y[d]·Σ_t w[d,t]·X[d,t] / share[d]`` (``y``
    years represented, ``share`` the period's share of a year), not averages
    of the period shares; '5. Inflow (horizon total)' is that energy of the
    inflow.  In a stochastic fan every branch period counts with its years, so
    the horizon total adds up all the paths (the known 'y' limitation).
    """
    groups, steps = s.nodeGroupIndicators, s.dt_realize_dispatch
    if not groups.height:
        return []
    weight = realized_timestep_weight(par, steps, what='Node group results')
    duration = par.step_duration
    members = s.group_node.unique(maintain_order=True)

    def of_groups(table: ResultTable, of: pl.DataFrame = members, side: str = "node") -> ResultTable:
        return by_group(table, of, groups, steps, side)

    # Flows, potentials and slacks are MW at the step: times the step duration they are MWh/step, as the inflow is.
    inflow = of_groups(par.node_inflow, nodes_with_inflow(s)).scaled(-1.0)
    vre_flows = _vre_flows(s, r)
    vre = of_groups(vre_flows, side="sink").times(duration)
    # The curtailment is taken on the arcs that have a potential (VRE arcs with an upper_limit profile into a member node), as in
    # unit_curtailment_outputNode: the flow of a VRE arc without a profile adds no potential, so it must not offset the
    # curtailment.
    of_vre = pl.col("process").is_in(s.process_VRE["process"].to_list())
    potentials, potential_floors = r.potentialVREgen_dt.where(columns=of_vre), r.potentialVREgen_floor_dt.where(columns=of_vre)
    profiled = vre_flows.columns.join(potentials.columns.rename({"node": "sink"}), on=["process", "sink"], how="semi", maintain_order="left")
    potential = of_groups(potentials)
    # Within the floors of the flows and the potentials it is 0 (_solver_noise).
    floor = of_groups(potential_floors).plus(of_groups(r.flow_floor_dt.pick(profiled), side="sink"))
    curtailed = potential.minus(of_groups(vre_flows.pick(profiled), side="sink")).zero_within(floor).clipped(lower=0.0).times(duration)
    potential = potential.times(duration)
    in_balance = members.join(pl.concat([s.node_balance, s.node_balance_period]), on="node", how="semi", maintain_order="left")
    unserved, excess = (of_groups(slack, in_balance).clipped(lower=0.0).times(duration) for slack in (v.q_state_up, v.q_state_down))
    annualized_inflow = inflow.times(weight).ratio(par.complete_period_share_of_year)
    by_step = _measures({
        '1. Loss of load': unserved, '2. VRE generation': vre, '3. Excess load': excess, '4. Curtailed VRE': curtailed,
        '5. Timestep inflow': inflow, '6. Curtailed VRE of potential VRE': _share(curtailed, potential),
        '7. Annualized inflow': annualized_inflow, '8. VRE share of demand': _share(vre, inflow)})

    # Period level: ratios of the weighted period sums (see the docstring); the horizon: of these scaled to the years the period
    # represents (Σ_d y_d·Σ_t w·X / share_d).
    unserved, vre, excess, curtailed, inflow, potential = sums_d = [
        t.times(weight).sum_rows(["period"]) for t in (unserved, vre, excess, curtailed, inflow, potential)]
    sums_h = [_horizon_sum(t, par) for t in sums_d]

    def shares(unserved, vre, excess, curtailed, inflow, potential, inflow_name: str, inflow_shown: ResultTable) -> ResultTable:
        return _measures({
            '1. Loss of load share': _share(unserved, inflow), '2. VRE share of demand': _share(vre, inflow),
            '3. Excess load share': _share(excess, inflow), '4. Curtailed VRE of demand': _share(curtailed, inflow),
            inflow_name: inflow_shown, '6. Curtailed VRE of potential VRE': _share(curtailed, potential)})

    by_period = shares(*sums_d, '5. Annualized inflow', annualized_inflow.sum_rows(["period"]))
    horizon = shares(*sums_h, '5. Inflow (horizon total)', sums_h[4])
    horizon = replace(horizon, rows=horizon.rows.select("group"))
    return [(by_step, 'nodeGroup_gdt_p'), (by_period, 'nodeGroup_gd_p'), (horizon, 'nodeGroup_g_p')]


def nodeGroup_VRE_share(par, s, v, r, debug):
    """VRE share of the inflow of each node group by time step and period.

    Time step: ``vre[d,t] / inflow[d,t]`` (0 where the inflow is 0).
    Period: ``Σ_t w[d,t]·vre[d,t] / Σ_t w[d,t]·inflow[d,t]`` with
    ``w = par.timestep_weight`` — a share of the period's inflow, not a mean
    of the step shares.  The VRE energy comes from ``_vre_flows`` (as
    for the indicators), so the period value equals '2. VRE share of demand'.
    Horizon (``nodeGroup_VRE_share_g``, one row ``total``): the total VRE
    energy over the total inflow, ``Σ_d y[d]·vre[d]/share[d] ÷
    Σ_d y[d]·inflow[d]/share[d]`` (equals '2.' of ``nodeGroup_g_p``).
    """
    with_inflow = nodes_with_inflow(s)
    groups, steps = s.nodeGroupIndicators.join(with_inflow, on="group", how="semi", maintain_order="left"), s.dt_realize_dispatch
    if not groups.height or not steps.height:
        none = ResultTable.of_matrix(steps.clear(), groups, [[]] * groups.height)
        return [(none, 'nodeGroup_VRE_share_dt_g')]
    # Inflow (demand) of the group's nodes, positive for demand, and the VRE generation into them [MWh/step]
    inflow = by_group(par.node_inflow, with_inflow, groups, steps).scaled(-1.0)
    vre = by_group(_vre_flows(s, r), s.group_node.unique(maintain_order=True), groups, steps, "sink").times(par.step_duration)
    weight = realized_timestep_weight(par, steps, what='Node group results')
    vre_d, inflow_d = (t.times(weight).sum_rows(["period"]) for t in (vre, inflow))
    return [(_share(vre, inflow), 'nodeGroup_VRE_share_dt_g'), (_share(vre_d, inflow_d), 'nodeGroup_VRE_share_d_g'),
            (_share(_horizon_sum(vre_d, par), _horizon_sum(inflow_d, par)), 'nodeGroup_VRE_share_g')]


def nodeGroup_total_inflow(par, s, v, r, debug):
    """Total inflow (par.node_inflow) summed over nodes in each group: MWh per step, MWh a year per period."""
    with_inflow = nodes_with_inflow(s)
    groups = s.nodeGroupIndicators.join(with_inflow, on="group", how="semi", maintain_order="left")
    if not groups.height or not s.dt_realize_dispatch.height:
        return []
    inflow_dt = by_group(par.node_inflow, with_inflow, groups, s.dt_realize_dispatch)
    return [(inflow_dt, 'nodeGroup_flows_dt_g'), (annualized(inflow_dt, par, power=False), 'nodeGroup_flows_d_g')]


#: The columns of ``nodeGroup_flows_*_gpe`` in their order within a group: the table of ``r``, the ``type``, the ``item`` (a level of the table,
#: or a word), the sign (what leaves the group is negative) and whether the table is power (MW; the others are MWh/step).
_GROUP_FLOWS: tuple[tuple[str, str, "str | pl.Expr", float, bool], ...] = (
    ("group_node_up_slack__dt", "slack", pl.lit("upward"), 1.0, False),
    ("nodeGroupDispatch__group_aggregate_Unit_to_group__dt", "from_unitGroup", "group_aggregate", 1.0, True),
    ("nodeGroupDispatch__unit_to_node_not_in_aggregate__dt", "from_unit", "process", 1.0, True),
    ("nodeGroupDispatch__from_connection_aggregate__dt", "from_connectionGroup", "group_aggregate", 1.0, True),
    ("nodeGroupDispatch__from_connection_not_in_aggregate__dt", "from_connection", "process", 1.0, True),
    ("nodeGroupDispatch__to_connection_not_in_aggregate__dt", "to_connection", "process", -1.0, True),
    ("nodeGroupDispatch__to_connection_aggregate__dt", "to_connectionGroup", "group_aggregate", -1.0, True),
    ("nodeGroupDispatch__group_aggregate_Group_to_unit__dt", "to_unitGroup", "group_aggregate", -1.0, True),
    ("nodeGroupDispatch__node_to_unit_not_in_aggregate__dt", "to_unit", "process", -1.0, True),
    ("group_node_inflow_dt", "inflow", "group", 1.0, False),
    ("nodeGroupDispatch_Internal_connection_losses__dt", "internal_losses", pl.lit("connections"), 1.0, True),
    ("nodeGroupDispatch_Internal_unit_losses__dt", "internal_losses", pl.lit("units"), 1.0, True),
    ("group_node_state_losses__dt", "internal_losses", pl.lit("storages"), 1.0, True),
    ("group_node_down_slack__dt", "slack", pl.lit("downward"), 1.0, False),
)


def nodeGroup_flows(par, s, v, r, debug):
    """Group output flows for periods and time (:data:`_GROUP_FLOWS`): MWh/step at the step level, annualized MWh at the period level
    (as node_d_ep and nodeGroup_flows_d_g).  A flow that is 0 in every step has no column.
    """
    steps = s.dt_realize_dispatch
    if not s.nodeGroupDispatch.height or not steps.height:
        return []
    parts = []
    for name, kind, item, sign, is_power in _GROUP_FLOWS:
        table = getattr(r, name)
        if not table.columns.height:
            continue
        table = table.with_levels(group="group", type=pl.lit(kind), item=item)
        if table.columns.is_duplicated().any():          # a process at several nodes of the group, the losses of several processes
            table = table.sum_columns(["group", "type", "item"])
        table = table.on_rows(steps, missing="empty").scaled(sign)
        parts.append(table.times(par.step_duration) if is_power else table)
    # The inflow, the losses of the storages and the slacks have a column for every group, all 0 where the group has none of them.
    # Left out, or it would look like a participant in the legend of the plot.
    flows_dt = storage_group_flows(parts[0].beside(*parts[1:]).without_zero_columns(), s, r, par.step_duration).column_order("group")
    return [(flows_dt, 'nodeGroup_flows_dt_gpe'), (annualized(flows_dt, par, power=False), 'nodeGroup_flows_d_gpe')]


def nodeGroup_ramp_envelope(par, s, v, r, debug):
    """Ramp envelope of each dispatch node group (``print_dispatch``, ``calc_ramp_envelope``): the bands of the
    node envelope summed over the group's non-storage members, internal processes left out."""
    if not s.nodeGroupDispatch.height:
        return []
    return [(r.nodeGroup_ramp_envelope_dt_gp, 'nodeGroup_ramp_envelope_dt_gp')]
