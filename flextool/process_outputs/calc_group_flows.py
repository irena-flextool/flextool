"""The flows of the dispatch groups (``print_dispatch``): of their units and connections, in and out of the flow aggregators, the losses
inside them, and their inflow, storage losses and slacks.  ``nodeGroup_flows`` makes its tables of them."""
from __future__ import annotations

import polars as pl

from flextool.process_outputs.out_group import by_group, nodes_with_inflow
from flextool.result_table import ResultTable

_ARC = ["process", "node"]
_AGGREGATE = ["group", "group_aggregate"]


def _of(table: ResultTable, members: pl.DataFrame) -> ResultTable:
    """The columns of *table* that *members* has, once per row of it, with its further levels, in the order of the table; a member without a
    column (an arc that has no flow) adds nothing."""
    shared = [level for level in members.columns if level in table.columns.columns]
    return table.pick(table.columns.join(members, on=shared, maintain_order="left_right"))


def _sums(table: ResultTable) -> ResultTable:
    """The columns summed by group and flow aggregator, by name."""
    return table.sum_columns(_AGGREGATE).column_order(*_AGGREGATE)


def _difference(plus: ResultTable, minus: ResultTable, floor_plus: ResultTable, floor_minus: ResultTable) -> ResultTable:
    """``plus − minus`` by name, exactly 0 within the floors of the two (_solver_noise); a column that only one side has counts as 0
    on the other."""
    floor = floor_plus.plus(floor_minus, missing=0)
    return plus.minus(minus, missing=0).zero_within(floor, missing=0).column_order(*plus.columns.columns)


def _unit_sides(flows: ResultTable, draw: ResultTable, s) -> tuple[ResultTable, ResultTable, pl.DataFrame]:
    """``(unit → node, node → unit with the start-up draws, the startup_only draws)`` of the units in *flows*
    (``r.flow_dt`` or its floors ``r.flow_floor_dt``, with *draw* the matching start-up draws), (process, node)
    columns.

    The draw (``r.startup_draw_dt``, unit__inputNode.startup_input_method) is energy the unit takes from the node,
    as in nodeBalance_eq: added to the flow of a startup_and_input arc, its own column for a startup_only arc
    (which has no flow and no row in the arc sets)."""
    of_units = flows.columns.join(s.process_unit, on="process", how="semi", maintain_order="left")
    to_node, to_unit = (flows.pick(of_units.join(arcs, on=["process", side], how="semi", maintain_order="left")).with_levels(process="process", node=side)
                        for arcs, side in ((s.process_sink, "sink"), (s.process_source, "source")))
    draw = draw.where(columns=pl.col("process").is_in(s.process_unit["process"].to_list()))
    startup_only = draw.columns.join(to_unit.columns, on=_ARC, how="anti", maintain_order="left")
    if draw.columns.height:
        to_unit = to_unit.plus(draw.on_rows(to_unit.rows, missing="empty"), missing=0).column_order(*_ARC)
    return to_node, to_unit, startup_only


def _aggregate_sides(unit_to_node: ResultTable, node_to_unit: ResultTable, to_unit: pl.DataFrame, par, s) -> tuple[ResultTable, ...]:
    """``(unit → group positive, negative, group → unit positive, negative)``: the flows of the dispatch groups'
    unit aggregates (``nodeGroupDispatch__processGroup__…``; *to_unit*: the arcs into units), split by the sign of the unit size, (group,
    group_aggregate) columns."""
    sizes = par.entity_unitsize.factors(process="entity")
    negative = pl.col("process").is_in(sizes.filter(pl.col("value") < 0.0)["process"].to_list())
    from_unit = s.nodeGroupDispatch__processGroup__process__unit__to_node.select(*_AGGREGATE, *_ARC)
    of_groups = _of(unit_to_node, from_unit), _of(node_to_unit, to_unit)
    return tuple(_sums(table.where(columns=sign)) for table in of_groups for sign in (~negative, negative))


def _loss_sides(unit_to_node: ResultTable, node_to_unit: ResultTable, startup_only: pl.DataFrame, s) -> tuple[ResultTable, ResultTable]:
    """``(node → unit, unit → node)`` of the units wholly inside a dispatch group (its internal losses), (group,
    process, node) columns.  A startup_only draw is an internal loss of a group only at a node of the group."""
    inside = s.nodeGroupDispatch__process_fully_inside
    into, out = (table.columns.join(inside, on="process", maintain_order="left_right") for table in (node_to_unit, unit_to_node))
    elsewhere = into.join(startup_only, on=_ARC, how="semi").join(s.group_node, on=["group", "node"], how="anti")
    into = into.join(elsewhere, on=into.columns, how="anti", maintain_order="left")
    return tuple(table.pick(labels).with_levels(group="group", process="process", node="node") for table, labels in ((node_to_unit, into), (unit_to_node, out)))


def _with_startup_only(arcs: pl.DataFrame, startup_only: pl.DataFrame, s) -> pl.DataFrame:
    """The arcs into units *arcs* of the dispatch groups with the startup_only draws (process, node) of each group at a node of the group, unless
    the process is wholly inside the group (its draw is then an internal loss).

    The draw has no (process, node) membership of its own (a flowGroup cannot name a startup_only arc, ``validate_startup_inputs``), so it
    goes where the unit goes: *arcs* with the level ``group_aggregate`` get a row per flow aggregator that lists the unit at any node,
    *arcs* without it the draws of units in no aggregator."""
    aggregators = (s.flowAggregator.join(s.group_process_node, on="group", maintain_order="left_right").select(pl.col("group").alias("group_aggregate"), "process")
                   .unique(maintain_order=True))
    draws = (s.nodeGroupDispatch.join(startup_only, how="cross", maintain_order="left_right")
             .join(s.group_node, on=["group", "node"], how="semi", maintain_order="left")
             .join(s.nodeGroupDispatch__process_fully_inside, on=["group", "process"], how="anti", maintain_order="left"))
    draws = (draws.join(aggregators, on="process", maintain_order="left_right") if "group_aggregate" in arcs.columns
             else draws.join(aggregators, on="process", how="anti", maintain_order="left"))
    return pl.concat([arcs, draws.select(arcs.columns)])


def compute_group_flows(par, s, v, r) -> None:
    """Compute all group-level flow aggregations per time step (connection and unit flows, inflow, losses).

    v_flow in FlexTool is MW (MWh/h — length-of-time independent); par.node_inflow is MWh/step.  The period
    tables (``nodeGroup_flows``) annualise these ``__dt`` frames themselves.
    """
    # --- Group connection flows ---
    def without_unit(members: pl.DataFrame, *levels: str) -> pl.DataFrame:
        return members.select(*levels, *_ARC)

    r.nodeGroupDispatch__from_connection_not_in_aggregate__dt = _of(
        r.from_conn, without_unit(s.nodeGroupDispatch__process__connection__to_node_Not_in_aggregate, "group"))
    r.nodeGroupDispatch__to_connection_not_in_aggregate__dt = _of(
        r.to_conn, without_unit(s.nodeGroupDispatch__process__node__to_connection_Not_in_aggregate, "group"))
    r.nodeGroupDispatch__from_connection_aggregate__dt = _sums(_of(
        r.from_conn, without_unit(s.nodeGroupDispatch__processGroup__process__connection__to_node, *_AGGREGATE)))
    r.nodeGroupDispatch__to_connection_aggregate__dt = _sums(_of(
        r.to_conn, without_unit(s.nodeGroupDispatch__processGroup__process__node__to_connection, *_AGGREGATE)))
    r.nodeGroupDispatch_Internal_connection_losses__dt = _of(r.connection_losses_dt, s.nodeGroupDispatch__process_fully_inside)

    # --- Group unit flows ---
    # The flows and, for the differences below, their floors (_solver_noise), through the same selections.
    unit_to_node, node_to_unit, startup_only = _unit_sides(r.flow_dt, r.startup_draw_dt, s)
    floor_to_node, floor_to_unit, _ = _unit_sides(r.flow_floor_dt, r.startup_draw_floor_dt, s)
    r.nodeGroupDispatch__unit_to_node_not_in_aggregate__dt = _of(
        unit_to_node, without_unit(s.nodeGroupDispatch__process__unit__to_node_Not_in_aggregate, "group"))
    r.nodeGroupDispatch__node_to_unit_not_in_aggregate__dt = _of(
        node_to_unit, _with_startup_only(without_unit(s.nodeGroupDispatch__process__node__to_unit_Not_in_aggregate, "group"), startup_only, s))

    to_unit = _with_startup_only(without_unit(s.nodeGroupDispatch__processGroup__process__node__to_unit, *_AGGREGATE), startup_only, s)
    u2g_pos, u2g_neg, g2u_pos, g2u_neg = _aggregate_sides(unit_to_node, node_to_unit, to_unit, par, s)
    f_u2g_pos, f_u2g_neg, f_g2u_pos, f_g2u_neg = _aggregate_sides(floor_to_node, floor_to_unit, to_unit, par, s)
    # Net aggregates and internal losses are differences of flows: 0 within the floors of the flows.
    r.nodeGroupDispatch__group_aggregate_Unit_to_group__dt = _difference(u2g_pos, g2u_neg, f_u2g_pos, f_g2u_neg)
    r.nodeGroupDispatch__group_aggregate_Group_to_unit__dt = _difference(g2u_pos, u2g_neg, f_g2u_pos, f_u2g_neg)
    into, out = _loss_sides(unit_to_node, node_to_unit, startup_only, s)
    r.nodeGroupDispatch_Internal_unit_losses__dt = _difference(into, out, *_loss_sides(floor_to_node, floor_to_unit, startup_only, s))

    # --- Inflow, storage losses and slacks of the nodes of each group ---
    groups, steps = s.nodeGroupDispatch, s.dt_realize_dispatch
    members = s.group_node.unique(maintain_order=True)

    def of_nodes(nodes: pl.DataFrame, of: pl.DataFrame = members) -> pl.DataFrame:
        return of.join(nodes, on="node", how="semi", maintain_order="left")

    # An inflow or a loss that is not known (empty) makes that of the group empty.
    r.group_node_inflow_dt = by_group(par.node_inflow, of_nodes(s.node, nodes_with_inflow(s)), groups, steps, missing="empty", spread=True)
    r.group_node_state_losses__dt = by_group(r.self_discharge_loss_dt, of_nodes(s.node_self_discharge), groups, steps, spread=True)
    # Nodes with penalty_method == 'off' carry NO balance-slack variables, so they have no column in the slack tables: 0.
    balanced = of_nodes(pl.concat([s.node_balance, s.node_balance_period]))
    r.group_node_up_slack__dt = by_group(r.upward_node_slack_dt, balanced, groups, steps)
    r.group_node_down_slack__dt = by_group(r.downward_node_slack_dt, balanced, groups, steps)
