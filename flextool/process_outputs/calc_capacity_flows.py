"""The capacity, the units online and the flows of every process, in their reported units."""
from __future__ import annotations

from dataclasses import replace

import polars as pl

from flextool.process_outputs._annualize import period_energy
from flextool.process_outputs._solver_noise import capacity_floor, step_thresholds
from flextool.result_table import ResultTable, places_of

#: Sink label of the start-up draws when they join the flows of a node (calc_costs): a draw is not an arc.
STARTUP_SINK = "__startup__"
#: The per-step variable families whose noise thresholds ``r.step_thresholds_dt`` holds.
STEP_FAMILIES = ('v_flow', 'v_online_linear', 'v_startup_linear', 'v_shutdown_linear', 'v_reserve', 'v_state')
_ARC = ["process", "source", "sink"]


def units_of(linear: ResultTable, integer: ResultTable) -> ResultTable:
    """A variable of the units online that the processes have in a linear or in an integer form; one that has both has their sum."""
    return linear.plus(integer.on_rows(linear.rows, missing="empty"), missing=0)


def _known_where_left_out(units: ResultTable, s) -> ResultTable:
    """The units online or started *units*, 0 instead of empty at the steps of a solve whose reduce_unit_detail_method left out the online
    variables: it has none online.  An empty cell of any other solve stays empty."""
    cells = getattr(s, "reduced_cells", None)
    if not cells:
        return units
    none_online = pl.Series(cells.step_mask("online", units.rows)).replace_strict({True: 0.0, False: None}, return_dtype=pl.Float64)
    return units.plus(_repeated(ResultTable.total(units.rows, none_online), units.columns), missing=0)


def _repeated(total: ResultTable, columns: pl.DataFrame) -> ResultTable:
    """The numbers of *total* in each of *columns*."""
    return ResultTable(total.rows, columns, total.values.select(pl.col("c0").alias(f"c{i}") for i in range(columns.height)))


def _family(thresholds: ResultTable, *families: str) -> ResultTable:
    """The sum of the thresholds of *families*, a total per step."""
    return thresholds.where(columns=pl.col("variable").is_in(families)).sum_columns([])


def startup_draws(par, s, v, steps: pl.DataFrame, thresholds: ResultTable) -> tuple[ResultTable, ResultTable]:
    """The start-up input energy of the units (``unit__inputNode.startup_input_method`` startup_and_input /
    startup_only), per step and (process, node), as the step's average power [MW]: × step_duration gives the MWh
    the step's start-ups take from the node.

        draw[p,n,d,t] = v_startup[p,d,t] · startup_energy[p,n,d] · unitsize[p] / step_duration[d,t]

    The same measure as the model's term (core._conversion._startup_draw), an event at the first fine step of a coarse step.
    It is not a flow: ``r.flow_dt`` (ramps, capacity factors, flow groups, variable costs) leaves it out; the
    consumers that report the energy taken from a node add it (commodity cost, CO2, node balance, unit inputs).
    No columns without start-up inputs.  The second table: the floor of each draw (_solver_noise: the start-ups' noise threshold in
    place of the start-ups)."""
    starts = units_of(v.startup_linear, v.startup_integer).on_rows(steps, missing="empty")
    energy = par.process_node_startup_energy
    energy = energy.where(columns=pl.col("process").is_in(starts.columns["process"].to_list()))
    energy = energy.at_rows(places_of(steps.select("period"), energy.rows), steps)
    sizes = par.entity_unitsize.factors(process="entity")

    def power(units: ResultTable, energy: ResultTable) -> ResultTable:
        return units.times(energy).times_column(sizes, missing="empty").ratio(par.step_duration, missing="empty")

    draw = power(_known_where_left_out(starts.pick(energy.columns), s), energy)
    noise = _repeated(_family(thresholds, "v_startup_linear", "v_startup_integer"), energy.columns)
    return draw, power(noise, energy.absolute())


def flows_by_direction(r, s, *, floor: bool = False) -> ResultTable:
    """``r.flow_dt`` with the signed flow of each one-variable connection as the two flows that a connection with a variable
    per direction has: what runs from a to b under (process, a, b), what runs back, as a positive value, under (process, b, a).
    So a column with a node as its source is what the process takes there, one with it as its sink what it gives.
    ``r.flow_dt`` itself without such a connection.  With *floor*: the floors (``r.flow_floor_dt``)."""
    values = r.flow_floor_dt if floor else r.flow_dt
    signed = pl.col("process").is_in(s.process_method.filter(pl.col("method") == "method_2way_1var_off")["process"].to_list())
    flows = r.flow_dt.where(columns=signed)
    if not flows.columns.height:
        return values
    of_signed = values.where(columns=signed)
    runs_back = replace(flows, values=flows.values.select((pl.all() < 0.0).fill_null(False).cast(pl.Float64)))
    onward = of_signed.times(replace(runs_back, values=runs_back.values.select(pl.all().neg() + 1.0)))
    back = of_signed.absolute().times(runs_back).filled(0.0).with_levels(process="process", source="sink", sink="source")
    return values.where(columns=~signed).beside(onward, back)


def flows_with_startup(r, flows: ResultTable, *, floor: bool = False) -> ResultTable:
    """*flows* (:func:`flows_by_direction`) with the start-up draws as extra (process, node, ``STARTUP_SINK``) columns:
    everything a process takes from a node (the commodity cost and the CO2 of the inputs).  With *floor*: the floors of the draws."""
    draw = r.startup_draw_floor_dt if floor else r.startup_draw_dt
    return flows.beside(draw.on_rows(flows.rows, missing="empty").with_levels(process="process", source="node", sink=pl.lit(STARTUP_SINK)))


def _of_last_solve(table: ResultTable) -> ResultTable:
    """*table* without its row level ``solve``; of several solves that have a row the last."""
    if "solve" not in table.rows.columns:
        return table
    rows = table.rows.drop("solve")
    last = rows.with_row_index("__row").unique(rows.columns, keep="last", maintain_order=True)["__row"]
    return replace(table, rows=rows).at_rows(last.sort())


def _flows(par, s, v, r, thresholds: ResultTable) -> tuple[ResultTable, ResultTable]:
    """``(flows, their floors)`` in MW, a column per arc of ``s.process_source_sink_alwaysProcess``::

        flow[p, a, b] = (v_flow − v_flow_back) · unitsize                                    an output, or an arc with a variable of its own
        flow[p, a, p] = v_flow · unitsize · slope + online · section · unitsize             the input of a process whose one variable is its output

    A connection with one signed flow (method_2way_1var_off) has the variable ``v_flow`` forward and ``v_flow_back`` back (negative = sink →
    source), as in the engine's node balance.  A direct unit's single v_flow is its output; the input it draws is output × slope (+ online × section, with
    min_load_efficiency), as in nodeBalance_eq (balance_flow_terms: source_eff / source_section).  ``slope`` has the output / input
    conversion_flow_coeff ratio in it (#10 / Q12, ``p_slope_from_source``).  A profile on the unit limits that same v_flow, so a unit with a profile
    converts like any other.  The operation of a process without capacity in a period is already 0 in the solution
    (engine.output._solution_noise.zero_capacity_operation).

    The floor of a flow: the noise thresholds of the variables that build it times their multipliers (_solver_noise).  A net flow within the
    floors of its two directions is 0."""
    steps = s.dt_realize_dispatch
    arcs = s.process_method_sources_sinks.rename({"orig_source": "source", "orig_sink": "sink"})
    ends = ["always_source", "always_sink"]
    if not steps.height:
        # A run whose only solve is a Benders solve without its final solve result has no flow variables at all.
        none = ResultTable(steps, s.process_source_sink_alwaysProcess, pl.DataFrame(schema=dict.fromkeys(map(str, range(arcs.height)), pl.Float64)))
        return none, none
    sizes = par.entity_unitsize.factors(process="entity")
    flow = v.flow.on_rows(steps, missing="empty").pick(arcs.select(*_ARC, *ends)).times_column(sizes)
    order = flow.columns
    floor = _repeated(_family(thresholds, "v_flow"), flow.columns).times_column(sizes)

    back = _of_last_solve(v.flow_back).on_rows(steps, missing="empty").pick(flow.columns, missing="skip").times_column(sizes)
    if back.columns.height:
        floor = floor.plus(_repeated(_family(thresholds, "v_flow_back"), back.columns).times_column(sizes), missing=0)
        one_way = order.join(back.columns, on=order.columns, how="anti", maintain_order="left")
        flow = flow.pick(one_way).beside(flow.pick(back.columns).minus(back).zero_within(floor.pick(back.columns))).pick(order)

    drawn = arcs.filter(pl.col("method").is_in(s.method_1var_per_way["method"].to_list()) & (pl.col("source") == pl.col("always_source"))
                        & (pl.col("sink") != pl.col("always_sink"))).select(*_ARC, *ends)
    given = order.join(drawn, on=order.columns, how="anti", maintain_order="left")
    with_section = drawn.join(s.process__ct_method.filter(pl.col("method") == "min_load_efficiency"), on="process", how="semi", maintain_order="left")
    without = drawn.join(with_section, on="process", how="anti", maintain_order="left")
    slope, section = par.process_slope, par.process_section

    def with_inputs(output: ResultTable, slope: ResultTable, units: ResultTable, section: ResultTable) -> ResultTable:
        """*output* with the inputs of the processes *drawn* instead of their outputs."""
        at_minimum = units.pick(with_section).times(section).times_column(sizes).with_levels(**{level: level for level in order.columns})
        return output.pick(given).beside(output.pick(without).times(slope), output.pick(with_section).times(slope).plus(at_minimum)).pick(order)

    online = _known_where_left_out(r.process_online_dt.on_rows(steps, missing="empty"), s)
    online_noise = _repeated(_family(thresholds, "v_online_linear"), with_section.select("process").unique(maintain_order=True))
    flow, floor = with_inputs(flow, slope, online, section), with_inputs(floor, slope.absolute(), online_noise, section.absolute())
    return tuple(table.with_levels(process="process", source="always_source", sink="always_sink") for table in (flow, floor))


def compute_capacity_and_flows(par, s, v, r) -> None:
    """Compute capacity, process online state, and flow-related quantities."""
    # entity_all_capacity: read directly from model output (existing + cumulative invest - divest)
    # The model tracks which investments apply to which periods (the cohort table),
    # handling both single-solve and multi-solve scenarios; of several solves with a period the last.
    capacity = _of_last_solve(par.entity_all_capacity).with_levels(process=pl.nth(0))
    # The floor of each capacity (its investment decisions' noise, _solver_noise) for the differences built on it;
    # the capacity (existing + invested − retired + extended) is itself 0 within it.
    r.capacity_floor_d = capacity_floor(v, capacity, par.entity_unitsize, s.node)
    r.entity_all_capacity = capacity.zero_within(r.capacity_floor_d)
    r.process_online_dt = units_of(v.online_linear, v.online_integer)

    steps = s.dt_realize_dispatch
    s.process_source_sink_alwaysProcess = s.process_method_sources_sinks.select(
        "process", pl.col("always_source").alias("source"), pl.col("always_sink").alias("sink"))
    thresholds = step_thresholds(v, steps, (*STEP_FAMILIES, "v_flow_back", "v_startup_integer"))
    # The noise thresholds of the per-step variables the later differences use (_solver_noise), model units.
    r.step_thresholds_dt = thresholds.where(columns=pl.col("variable").is_in(STEP_FAMILIES))
    r.flow_dt, r.flow_floor_dt = _flows(par, s, v, r, thresholds)
    r.startup_draw_dt, r.startup_draw_floor_dt = startup_draws(par, s, v, steps, thresholds)

    # ramp_dt: flow change from the step each step's ramp is measured from (s.ramp_link: the adjacent
    # predecessor, or the previous roll's last realized step at a roll boundary) — on the realized flows, so
    # the change is in the reported flow's own units.  Empty at steps without one.  A change within the floors of the two flows is 0
    # (_solver_noise).
    before = steps.join(s.ramp_link, on=["period", "time"], how="left", maintain_order="left").select(
        pl.col("period_previous").alias("period"), pl.col("time_previous").alias("time"))
    places = places_of(before, steps)
    r.ramp_dt = r.flow_dt.minus(r.flow_dt.at_rows(places, steps)).zero_within(r.flow_floor_dt.plus(r.flow_floor_dt.at_rows(places, steps)))

    # The energy of the realized steps of each period by input and by output, MWh.
    energy = period_energy(r.flow_dt, par)
    r.process_source_flow_d = energy.sum_columns(["process", "source"]).pick(s.process_source, missing=0)
    r.process_sink_flow_d = energy.sum_columns(["process", "sink"]).pick(s.process_sink, missing=0)
