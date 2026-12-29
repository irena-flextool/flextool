"""Flows, capacity factors, curtailment, ramps, online states and start-ups of the units (and those of connections).

``r.flow_dt`` has a column (process, source, sink) for each side of a process, the process itself on one of them: what a unit takes
from a node is (unit, node, unit), what it gives (unit, unit, node).  So a unit has at most one column per node and side.
"""
from __future__ import annotations

import polars as pl

from flextool.process_outputs._annualize import annualized, on_both
from flextool.result_table import ResultTable

#: Hours of a year: a period's energy per year over them is its average power.
HOURS = 8760.0


def _of(processes: pl.DataFrame) -> pl.Expr:
    """The condition that the level ``process`` is one of *processes*."""
    return pl.col("process").is_in(processes["process"].to_list())


def _indirect_units(s) -> list[str]:
    """The units converted in two steps (an arc into the unit and one out of it in ``process_source_sink``).  They come after the
    direct units in the flow tables, as in FlexTool 3.32 (which listed its arc sets in that order)."""
    arcs = s.process_source_sink
    takes, gives = (arcs.filter(pl.col("process") == pl.col(side))["process"] for side in ("sink", "source"))
    return takes.filter(takes.is_in(gives.implode())).to_list()


def _in_unit_order(table: ResultTable, s) -> ResultTable:
    """*table* with its (unit, node) columns by name, the direct units first."""
    return table.column_order(pl.col("unit").is_in(_indirect_units(s)), "unit", "node")


def unit_outputNode(par, s, v, r, debug):
    """What each unit gives to each of its output nodes: MW per step, MWh a year per period."""
    if r.flow_dt.is_empty:
        return []
    outputs = s.process_sink.filter(_of(s.process_unit))
    # An output node without a flow column has no column (missing="skip").
    flow_dt = _in_unit_order(r.flow_dt.pick(outputs, missing="skip").with_levels(unit="process", node="sink"), s)
    return [(flow_dt, "unit_outputNode_dt_ee"), (annualized(flow_dt, par, power=True), "unit_outputNode_d_ee")]


def unit_inputNode(par, s, v, r, debug):
    """What each unit takes from each of its input nodes, negative: MW per step, MWh a year per period."""
    if r.flow_dt.is_empty:
        return []
    taken = r.flow_dt.pick(s.process_source.filter(_of(s.process_unit)), missing="skip").with_levels(unit="process", node="source")
    flow_dt = _in_unit_order(_with_startup_draw(taken, s, r).scaled(-1.0), s)
    return [(flow_dt, "unit_inputNode_dt_ee"), (annualized(flow_dt, par, power=True), "unit_inputNode_d_ee")]


def _with_startup_draw(taken: ResultTable, s, r) -> ResultTable:
    """What the units take, *taken* (unit, node), with their start-up input (startup_input_method): added to the flow of a startup_and_input arc, its own
    column for a startup_only arc (which has no flow).  MW-average over the step, as the flows."""
    draw = _startup_draw(s, r)
    return taken if draw is None else taken.plus(draw, missing=0)     # an arc without start-ups, a start-up without a flow: 0 on the other side


def _startup_draw(s, r) -> "ResultTable | None":
    """The start-up input of the units by (unit, node), MW; None without one."""
    draw = getattr(r, "startup_draw_dt", None)
    draw = None if draw is None else draw.where(columns=_of(s.process_unit)).with_levels(unit="process", node="node")
    return None if draw is None or not draw.columns.height else draw


def unit_startup_energy(par, s, v, r, debug):
    """Start-up input energy of each unit from each start-up input node (unit__inputNode.startup_input_method
    startup_and_input / startup_only): MWh taken in each step, and the period sum scaled to a full year."""
    draw = _startup_draw(s, r)
    if draw is None:
        return []
    energy_dt = draw.times(par.step_duration)
    return [(energy_dt, "unit_startup_energy_dt_ee"), (annualized(energy_dt, par, power=False), "unit_startup_energy_d_ee")]


def capacity_factor(flow_dt: ResultTable, par, r) -> ResultTable:
    """The energy of a year (:func:`annualized`, so with the weights of the steps) of the flows *flow_dt* (MW) over what the capacity of the
    process gives in the hours of a year.  Empty where the capacity is 0 (an investment candidate that is not built), and in a period that has
    a capacity or a share of a year but no flow."""
    return on_both(annualized(flow_dt, par, power=True), r.entity_all_capacity.scaled(HOURS), ResultTable.ratio)


def _flows_at(nodes: pl.DataFrame, r) -> ResultTable:
    """The flows (MW) of the units at their *nodes* (``process`` and the side of the node); 0 for a node without a flow column."""
    flows = r.flow_dt.pick(nodes, missing="skip")
    return flows.with_levels(**{level: level for level in nodes.columns}).pick(nodes, missing=0)


def unit_cf_outputNode(par, s, v, r, debug):
    """Unit capacity factors by output node for periods"""
    flow_dt = _flows_at(s.process_sink.filter(_of(s.process_unit)), r)
    return capacity_factor(flow_dt, par, r).with_levels(unit="process", sink="sink"), "unit_outputs_cf_d_ee"


def unit_cf_inputNode(par, s, v, r, debug):
    """Unit capacity factors by input node for periods: what the unit takes, start-up input included as in ``unit_inputNode_d_ee``.  A node that it
    takes from at start-ups only has none."""
    # !!! This should account for efficiency losses in direct conversion units (but it does not)
    inputs = s.process_source.filter(_of(s.process_unit))
    taken = _with_startup_draw(_flows_at(inputs, r).with_levels(unit="process", node="source"), s, r)
    flow_dt = taken.pick(inputs.select(unit="process", node="source")).with_levels(process="unit", source="node")
    return capacity_factor(flow_dt, par, r).with_levels(unit="process", source="source"), "unit_inputs_cf_d_ee"


def unit_VRE_curtailment_and_potential(par, s, v, r, debug):
    """The potential of each VRE unit at each output node with an upper_limit profile, what of it is not used and its share of the
    potential: per step (MW), and per period (MWh a year)."""
    if r.flow_dt.is_empty or r.potentialVREgen_dt.is_empty:
        return []
    # The arcs in the order of the flows.
    arcs = (r.flow_dt.columns.filter(_of(s.process_VRE)).join(s.process_sink, on=["process", "sink"], how="semi", maintain_order="left")
            .join(r.potentialVREgen_dt.columns, left_on=["process", "sink"], right_on=["process", "node"], how="semi", maintain_order="left"))

    def of_arcs(table: ResultTable, node: str) -> ResultTable:
        named = arcs.select("process", pl.col("sink").alias(node)) if node == "node" else arcs
        return table.pick(named).with_levels(unit="process", sink=node)

    flow, flow_floor = of_arcs(r.flow_dt, "sink"), of_arcs(r.flow_floor_dt, "sink")
    # The potential is there for every step of a single solve, the flows for the realized ones.
    steps = r.flow_dt.rows
    potential_dt, potential_floor = (of_arcs(table, "node").on_rows(steps, missing="empty") for table in (r.potentialVREgen_dt, r.potentialVREgen_floor_dt))
    # Within the floors of the flow and the potential (its capacity's) the curtailment is 0 (_solver_noise).
    curtail_dt = potential_dt.minus(flow).zero_within(flow_floor.plus(potential_floor))
    # Numerator and denominator share every factor, so the share of a period is the ratio of the sample sums.
    curtail_d, potential_d = annualized(curtail_dt, par, power=True), annualized(potential_dt, par, power=True)
    return [(curtail_dt, "unit_curtailment_outputNode_dt_ee"),
            (potential_dt, "unit_VRE_potential_outputNode_dt_ee"),
            (curtail_dt.ratio(potential_dt, by_zero=0), "unit_curtailment_share_outputNode_dt_ee"),
            (curtail_d, "unit_curtailment_outputNode_d_ee"),
            (curtail_d.ratio(potential_d, by_zero=0), "unit_curtailment_share_outputNode_d_ee"),
            (potential_d, "unit_VRE_potential_outputNode_d_ee")]


def unit_ramps(par, s, v, r, debug):
    """The change of each unit's outputs and inputs from the step before (MW), in the order of the flows; empty at a step without
    one before it."""
    if r.ramp_dt.is_empty:
        return []
    results = []
    for arcs, side, name in ((s.process_sink, "sink", "unit_ramp_outputs_dt_ee"), (s.process_source, "source", "unit_ramp_inputs_dt_ee")):
        columns = r.ramp_dt.columns.join(arcs.filter(_of(s.process_unit)), on=["process", side], how="semi", maintain_order="left")
        results.append((r.ramp_dt.pick(columns).with_levels(**{"unit": "process", side: side}), name))
    return results


def _online_and_startup(processes: pl.DataFrame, par, s, r, kind: str) -> list:
    """The units online of each of *processes* with a start-up method (a number of units), their average over the hours of a year that
    the steps stand for, and their start-ups a year."""
    online = processes.join(s.process_online, on="process", how="semi", maintain_order="left")
    online_dt = r.process_online_dt.pick(online)
    return [(online_dt, f"{kind}_online_dt_e"),
            (annualized(online_dt, par, power=True).scaled(1.0 / HOURS), f"{kind}_online_average_d_e"),
            (annualized(r.process_startup_dt.pick(online), par, power=False), f"{kind}_startup_d_e")]


def unit_online_and_startup(par, s, v, r, debug):
    """Unit online status and startups for timesteps and periods"""
    return _online_and_startup(s.process_unit, par, s, r, "unit")


def connection_online_and_startup(par, s, v, r, debug):
    """Connection online status and startups for timesteps and periods (connections with a startup_method)"""
    return _online_and_startup(s.process_connection, par, s, r, "connection")
