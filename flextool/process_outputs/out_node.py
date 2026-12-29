"""The node tables: the balance of each node, its price and its slacks."""
from __future__ import annotations

import polars as pl

from flextool.process_outputs._annualize import annualized
from flextool.process_outputs.out_storage import built_in_flows_dt, built_in_storages, storage_flows
from flextool.result_table import ResultTable

# Storage node is surfaced in the node balance/price outputs only if it is
# wired to more than this many distinct processes.  A battery (one inverter,
# or a charging and a discharging unit ⇒ ≤2 processes) stays hidden to avoid
# cluttering the outputs; a multi-use hub (e.g. a hydrogen node feeding an
# electrolyser, a turbine and several conversion routes ⇒ many processes) is
# surfaced automatically.
MULTI_USE_STORAGE_PROCESS_THRESHOLD = 2


def _multi_use_storage_nodes(s) -> pl.DataFrame:
    """Storage nodes wired to more than the threshold of distinct processes, by name.

    Counts distinct process *names* across the node's source- and sink-side
    arcs (``s.process_source`` / ``s.process_sink``), so a bidirectional unit
    appearing on both sides counts once.  The rest of ``s.node_state`` (boring storage) is what gets hidden.
    """
    arcs = pl.concat([s.process_source.rename({"source": "node"}), s.process_sink.rename({"sink": "node"})])
    return (arcs.join(s.node_state, on="node", how="semi").group_by("node").agg(pl.col("process").n_unique())
            .filter(pl.col("process") > MULTI_USE_STORAGE_PROCESS_THRESHOLD).select("node").sort("node"))


def _shown_nodes(balanced: pl.DataFrame, s) -> pl.DataFrame:
    """The nodes *balanced* without the boring storage nodes (batteries), by name."""
    hidden = s.node_state.join(_multi_use_storage_nodes(s), on="node", how="anti")
    return balanced.unique().join(hidden, on="node", how="anti").sort("node")


def node_summary(par, s, v, r, debug):
    """The balance of each node by category, MW per step (``node_dt_ep``) and MWh a year per period (``node_d_ep``): what comes to the
    node is positive, what leaves it negative, and each step adds up to 0.  A category that a node does not have is 0."""
    # A built-in storage's flows at its node are its own categories (present only in a run with one); its internal
    # connection is not among the connections.
    built_in = storage_flows(s)
    categories = ["From units", "From connections", *(["From storages"] if built_in.height else []), "Loss of load",
                  "To units", "To connections", *(["To storages"] if built_in.height else []), "Self discharge", "Excess load", "Inflow"]
    connections = s.process_connection.join(built_in, on="process", how="anti")
    balanced = pl.concat([s.node_balance, s.node_balance_period])
    nodes = s.node if debug else _shown_nodes(balanced, s)
    steps = s.dt_realize_dispatch

    def shown(table: ResultTable) -> ResultTable:
        return table.where(columns=pl.col("node").is_in(nodes["node"].to_list()))

    def flows(processes: pl.DataFrame, side: str) -> ResultTable:
        """The flows of *processes* summed over the arcs with the node on their *side*."""
        of = r.flow_dt.where(columns=pl.col("process").is_in(processes["process"].to_list()))
        return shown(of.with_levels(node=side, arc=pl.int_range(pl.len()))).sum_columns(["node"])

    # The start-up input that units take from the node (startup_input_method), as in nodeBalance_eq.
    draw = getattr(r, "startup_draw_dt", None)
    to_units = flows(s.process_unit, "source")
    if draw is not None and draw.columns.height:
        to_units = to_units.plus(shown(draw).sum_columns(["node"]), missing=0)     # a node with one of the two only
    unserved, excess = (shown(slack).pick(balanced.unique(), missing="skip").clipped(lower=0.0) for slack in (v.q_state_up, v.q_state_down))
    # par.node_inflow is energy per step: over the duration of the step a rate (MW) like every other category.
    inflow = shown(par.node_inflow).on_rows(steps, missing=0).ratio(par.step_duration)
    parts = {"From units": flows(s.process_unit, "sink"), "From connections": flows(connections, "sink"), "Loss of load": unserved,
             "To units": to_units.scaled(-1.0), "To connections": flows(connections, "source").scaled(-1.0),
             "Excess load": excess.scaled(-1.0), "Inflow": inflow}
    if s.node_self_discharge.height:
        parts["Self discharge"] = shown(r.self_discharge_loss_dt).pick(s.node_self_discharge, missing="skip").scaled(-1.0)
    if built_in.height:
        # The discharge into the node, the charging draw from it.
        at_node = built_in_flows_dt(s, r.flow_dt).pick(built_in_storages(s).select("storage", "node"))
        for category, way, sign in (("From storages", "into_node", 1.0), ("To storages", "from_node", -1.0)):
            parts[category] = shown(at_node.where(columns=pl.col("way") == way)).sum_columns(["node"]).scaled(sign)

    named = [table.on_rows(steps, missing=0).with_levels(node="node", category=pl.lit(category)) for category, table in parts.items()]
    grid = nodes.join(pl.DataFrame({"category": categories}), how="cross", maintain_order="left_right")
    node_dt = named[0].beside(*named[1:]).pick(grid, missing=0).filled(0.0)
    # Every category is a rate, so the period table counts the duration of the steps for all of them.
    return [(node_dt, "node_dt_ep"), (annualized(node_dt, par, power=True), "node_d_ep")]


def node_additional_results(par, s, v, r, debug):
    """Additional node results: prices and slacks"""
    # 1. Nodal prices — the per-(d,t) nodal-balance dual.  Per-step balance
    # nodes carry ``nodeBalance_eq``; nodes of coarse ``new_stepduration``
    # groups carry ``nodeBalanceCoarse_eq`` and ``bind_intraperiod_blocks``
    # nodes ``nodeBalanceBlock_eq``, broadcast to per-(d,t) — all merged into
    # ``v.dual_node_balance`` by ``write_v_dual_node_balance``.  A node without a dual (a future balance mode without a
    # dual writer) has no column (missing="skip").
    # As in the node balance, boring storage nodes (batteries) are hidden and multi-use storage hubs shown.  For a battery the
    # balance dual is largely redundant with the connected electricity node's price (and most prone to
    # degeneracy at the storage margin); for a multi-use hub (e.g. a hydrogen
    # node) it is the genuine, otherwise-unavailable marginal value of that
    # commodity — the case worth reporting.
    results = [(v.dual_node_balance.pick(_shown_nodes(s.node_balance, s), missing="skip"), "node_prices_dt_e")]
    # balance_within_period nodes have one balance per solve and period: their price is per period (no table
    # without such nodes).
    if v.dual_node_balance_period.columns.height:
        results.append((v.dual_node_balance_period, "node_prices_d_e"))
    # 2. Node slacks: MW per step, MWh a year per period (a storage's state is in storage_state_dt_e, out_storage).
    for direction, slack in (("up", v.q_state_up), ("down", v.q_state_down)):
        slack = slack.clipped(lower=0.0)
        results += [(slack, f"node_slack_{direction}_dt_e"), (annualized(slack, par, power=True), f"node_slack_{direction}_d_e")]
    return results


def node_ramp_envelope(par, s, v, r, debug):
    """Ramp envelope of each node (``calc_ramp_envelope``): per transition t → t⁺ the net-load and demand ramps
    and the room of the units, storages, VRE and connections to move the node's supply up and down (down bands
    negative, MW); the hours a year each step stands for (the weight of the ramp histogram) and the length of
    each transition (Δt + Δt⁺)/2 (the ramp histogram's rate is the change over it)."""
    return [(r.node_ramp_envelope_dt_ep, 'node_ramp_envelope_dt_ep'),
            (r.timestep_hours_dt, 'timestep_hours_dt'),
            (r.transition_hours_dt, 'transition_hours_dt')]
