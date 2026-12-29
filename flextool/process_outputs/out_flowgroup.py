"""Output functions for flow group results.

Groups that have ``output_flowGroup_indicators = yes`` appear in
``s.flowGroupIndicators``.  Their member flows are listed in
``s.group_process_node`` — each row ``(group, process, node)`` identifies
one unit-flow or connection-flow leg that should be summed into the group.

The metrics emitted here are intentionally minimal (a stub); richer
direction-aware or technology-aware metrics are future work.
"""
from __future__ import annotations

import polars as pl

from flextool.process_outputs._annualize import annualized
from flextool.result_table import ResultTable


def flowGroup_indicators(par, s, v, r, debug):
    """Flow-group indicator results by period and a signed timewise series.

    For each group in ``s.flowGroupIndicators`` two quantities are built per
    timestep:

    * the magnitude — the UNSIGNED sum of all member unit- and
      connection-flow magnitudes, a flow with both ends in the group once.  It is annualised like the
      flows (× step duration × timestep weight, Σ over the period, ÷ the
      period's share of a year) to the annual energy; the average power is
      that energy over 8760 h.
    * the net flow — the SIGNED net flow into the group's nodes (into-node
      ``+``, out-of-node ``−``; matches ``calc_group_flows``/
      ``calc_connections``), MW per timestep.

    Returns a list of two ``(table, name)`` tuples:

    * ``flowGroup_gd_p`` — keyed ``(group, period)`` with columns
      ``cumulative_flow`` [MWh/a, annualised] and ``average_flow`` [MW].  A group with no
      matched member flows gets zeros rather than being dropped.
    * ``flowGroup_gd_t`` — keyed ``(group, period, time)`` with the single
      column ``net_flow`` [MW], the signed per-timestep net flow.
    """
    groups, steps = s.flowGroupIndicators, s.dt_realize_dispatch
    if not groups.height or not steps.height:
        return []

    legs = s.group_process_node.join(groups, on="group", how="semi", maintain_order="left").unique(maintain_order=True)
    unit_legs = legs.join(s.process_unit, on="process", how="semi", maintain_order="left")
    # A unit's flow (process, source, sink) belongs to the leg of its sink (it delivers into the node) and to that of its source (it
    # takes from the node); r.from_conn (into the node) and r.to_conn (out of it) have a column per leg.
    into, out = (r.flow_dt.columns.join(unit_legs.rename({"node": side}), on=["process", side], maintain_order="left").select(*r.flow_dt.columns.columns, "group")
                 for side in ("sink", "source"))
    from_conn, to_conn = r.from_conn.pick(legs, missing="skip"), r.to_conn.pick(legs, missing="skip")

    def of_groups(*parts: ResultTable) -> ResultTable:
        """*parts* summed by group; a group without a member flow is 0."""
        parts = [t.with_levels(group="group").on_rows(steps, missing=0) for t in parts]
        return parts[0].beside(*parts[1:]).sum_columns(["group"]).pick(groups, missing=0)

    net = of_groups(r.flow_dt.pick(into)).minus(of_groups(r.flow_dt.pick(out))).plus(of_groups(from_conn)).minus(of_groups(to_conn))
    # A flow with both ends in the group counts once here.
    magnitude = of_groups(*(t.absolute() for t in (r.flow_dt.pick(pl.concat([into, out]).unique(maintain_order=True)), from_conn, to_conn)))
    cumulative = annualized(magnitude, par, power=True).on_rows(s.d_realized_period, missing=0)
    average = cumulative.scaled(1.0 / 8760.0).filled(0.0)
    by_period = (cumulative.with_levels(group="group", parameter=pl.lit("cumulative_flow"))
                 .beside(average.with_levels(group="group", parameter=pl.lit("average_flow"))).stacked("group", first=True))
    by_step = net.with_levels(group="group", parameter=pl.lit("net_flow")).stacked("group", first=True)
    return [(by_period, "flowGroup_gd_p"), (by_step, "flowGroup_gd_t")]
