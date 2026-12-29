"""The flows and losses of the connections."""
from __future__ import annotations

import polars as pl

from flextool.process_outputs._annualize import annualized
from flextool.result_table import ResultTable, labels_of_both


def _difference(a: ResultTable, b: ResultTable, floor_a: ResultTable, floor_b: ResultTable) -> ResultTable:
    """``a − b`` (a column or cell missing on one side counts as 0), exactly 0 within the floors of the two (_solver_noise)."""
    return a.minus(b, missing=0).zero_within(floor_a.plus(floor_b, missing=0)).pick(labels_of_both(a.columns, b.columns))


def _directions(flows: ResultTable, s) -> tuple[ResultTable, ResultTable, ResultTable, ResultTable]:
    """The (process, node) tables of the four directional flows in *flows* (connection columns (process, source,
    sink)): connection → left node, left node → connection, connection → right node, right node → connection.  A connection with a variable per
    direction has an arc in each; one with one signed variable only left → connection and connection → right, and the
    signed value gives the right net flows."""
    def at(ends: pl.DataFrame, side: str, of_arc: str) -> ResultTable:
        """The arcs whose *of_arc* is the process's node among *ends* (its level *side*)."""
        chosen = flows.columns.join(ends.select("process", pl.col(side).alias(of_arc)), on=["process", of_arc], how="semi", maintain_order="left")
        return flows.pick(chosen).with_levels(process="process", node=of_arc)

    return (at(s.process_source, "source", "sink"), at(s.process_source, "source", "source"),
            at(s.process_sink, "sink", "sink"), at(s.process_sink, "sink", "source"))


def _by_process(table: ResultTable) -> ResultTable:
    return table.with_levels(process="process")


def _angle_differences(v, s) -> ResultTable:
    """The angle at the source less that at the sink of each connection with DC power flow whose nodes both have an angle."""
    arcs = (s.connection_dc_power_flow.join(s.process_source_sink.unique("process", keep="first", maintain_order=True), left_on="connection",
                                            right_on="process", maintain_order="left"))
    nodes = v.angle.columns
    for side in ("source", "sink"):
        arcs = arcs.join(nodes.rename({"node": side}), on=side, how="semi", maintain_order="left")
    source, sink = (v.angle.pick(arcs.select("connection", pl.col(side).alias("node"))).with_levels(connection="connection") for side in ("source", "sink"))
    return source.minus(sink)


def compute_connection_flows(par, s, v, r) -> None:
    """Compute connection flow quantities and expose from_conn/to_conn for group aggregations."""
    # A connection with a variable per direction: each at least 0.  One with a single signed variable (method_2way_1var_off, among them those
    # with DC power flow) keeps the sign (positive = left→right, negative = right→left); these come first.
    of_connections = r.flow_dt.where(columns=pl.col("process").is_in(s.process_connection["process"].to_list()))
    one_variable = pl.col("process").is_in(s.process_method.filter(pl.col("method") == "method_2way_1var_off")["process"].to_list())
    flows = of_connections.where(columns=one_variable).beside(of_connections.where(columns=~one_variable).clipped(lower=0.0))
    to_left, from_left, to_right, from_right = _directions(flows, s)
    floors = _directions(r.flow_floor_dt.pick(flows.columns).filled(0.0), s)
    floor_to_left, floor_from_left, floor_to_right, floor_from_right = floors

    # The net flows and the losses are differences of flows: within the floors of the flows they are 0
    # (_solver_noise).
    r.connection_dt = _difference(*map(_by_process, (to_right, to_left, floor_to_right, floor_to_left)))

    def both(left: ResultTable, right: ResultTable) -> ResultTable:
        return _by_process(left).plus(_by_process(right), missing=0).pick(labels_of_both(*(_by_process(t).columns for t in (left, right))))

    # Losses = total_out - total_in (negative when energy is lost in connections)
    r.connection_losses_dt = _difference(both(to_left, to_right), both(from_left, from_right),
                                         both(floor_to_left, floor_to_right), both(floor_from_left, floor_from_right))
    r.connection_to_left_node__dt = _difference(to_left, from_left, floor_to_left, floor_from_left)
    r.connection_to_right_node__dt = _difference(to_right, from_right, floor_to_right, floor_from_right)
    r.connection_to_left_node__d = annualized(r.connection_to_left_node__dt, par, power=True)
    r.connection_to_right_node__d = annualized(r.connection_to_right_node__dt, par, power=True)

    # Expose combined directional flows (process, node) for use by calc_group_flows
    r.from_conn, r.to_conn = to_left.beside(to_right), from_left.beside(from_right)

    # MWh over the realized steps of each period with their weights; out_ancillary scales them to a year.  No column without a realized step.
    weight = par.step_duration.times(par.timestep_weight)
    r.connection_d, r.connection_losses_d = (table.times(weight).sum_rows(["period"]).at_columns(range(table.columns.height) if table.rows.height else ())
                                             for table in (r.connection_dt, r.connection_losses_dt))

    # DC power flow: the angles and their differences per connection (no column without)
    r.angle_dt, r.connection_angle_diff_dt = v.angle, _angle_differences(v, s)
