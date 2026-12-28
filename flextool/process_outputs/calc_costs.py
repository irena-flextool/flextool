"""The costs of a run, by step, period, process and entity, and its CO2.

**A new cost of operation** (CUR per step, not discounted and not scaled to a year; × step_duration × timestep_weight as in the objective):
calculate ``r.<name>`` in :func:`compute_costs` (a slack penalty: in ``calc_slacks``) and add the name to :data:`OPERATING_COSTS` or
:data:`PENALTY_COSTS`: with that it is in the totals of the run and of the solve summary.  Its line in the cost tables is one entry in
``out_costs.cost_summaries`` (the run) and one in ``out_costs.cost_breakdown_by_entity`` (by unit, connection, node or group)."""
from __future__ import annotations

from collections.abc import Iterable

import polars as pl

from flextool.process_outputs._annualize import annualized, on_both, periods_of
from flextool.process_outputs.calc_capacity_flows import flows_by_direction, flows_with_startup, units_of
from flextool.process_outputs.out_fees import fee_cost_lines
from flextool.process_outputs.out_market import fix_slack_cost_lines
from flextool.result_table import ResultTable, places_of

#: The costs of operation: the per-step tables of ``r`` (CUR) with their sign in the total.
OPERATING_COSTS: tuple[tuple[str, float], ...] = (
    ("cost_commodity_dt", 1.0), ("sales_commodity_dt", -1.0), ("cost_process_other_operational_cost_dt", 1.0), ("cost_startup_dt", 1.0),
    ("cost_ramp_dt", 1.0), ("cost_co2_dt", 1.0))
#: The penalties of the slacks: the per-step tables of ``r`` (CUR).
PENALTY_COSTS: tuple[str, ...] = (
    "costPenalty_node_state_upDown_dt", "costPenalty_inertia_dt", "costPenalty_non_synchronous_dt", "costPenalty_reserve_upDown_dt",
    "costPenalty_n_1_overload_dt")
#: The columns of the cost lines (:func:`cost_lines`).
_LINE = {"period": pl.String, "entity": pl.String, "line": pl.String, "value": pl.Float64}


def _with_fan(decided: ResultTable, fan: ResultTable) -> ResultTable:
    """A decision of the reported costs (rows: decision period, columns: entity):

    decided_cost[e,d] = decided[e,d] + fan[e,d]
      fan[e,L] = Σ_b pd_branch_weight[b]·decided[e,b] over the branch periods b of a fan label L (``v_invest_fan`` /
      ``v_divest_fan``, recourse); 0 elsewhere.  A shared fan decision is the label's own (its branch weights sum
      to 1); under recourse each branch's own decision carries its branch weight."""
    if fan.is_empty:
        return decided
    periods = periods_of(decided, fan)
    return decided.on_rows(periods, missing="empty").plus(fan.on_rows(periods, missing="empty"), missing=0)


def _sizes(par, entities: pl.DataFrame) -> pl.DataFrame:
    """The unit size of each of *entities* as ``times_column`` takes it, 1 for one without."""
    sizes = par.entity_unitsize.factors(**{"entity": par.entity_unitsize.rows.columns[0]})
    return entities.select("entity").unique(maintain_order=True).join(sizes, on="entity", how="left", maintain_order="left").with_columns(pl.col("value").fill_null(1.0))


def _invested_mw_at_start(par, s, invest: ResultTable) -> pl.DataFrame:
    """``[period_decision, entity, value, start]``: the capacity of each investment decision (MW, MWh; under recourse
    the branch-weighted investment at a fan label, *invest* of :func:`_with_fan`) and the period it starts to operate in,
    c(d) (``s.edd_invest_commission``; the decision period without a construction lead time)."""
    mw = invest.times_column(_sizes(par, invest.columns)).long().rename({"period": "period_decision"})
    commission = s.edd_invest_commission.select("entity", pl.col("period_invest").alias("period_decision"), pl.col("period").alias("start"))
    return mw.join(commission, on=["entity", "period_decision"], how="left", maintain_order="left").with_columns(pl.col("start").fill_null(pl.col("period_decision")))


def _priced(mw: pl.DataFrame, lines: ResultTable) -> pl.DataFrame:
    """``[period, entity, line, value]``: the MW of each decision (*mw* ``[<decision period>, entity, value]``) times its cost lines
    (*lines*: rows (decision period, line, period_report), columns entity; CUR per MW of the decision)."""
    decision = lines.rows.columns[0]
    per_mw = lines.long().rename({decision: "period_decision", "value": "per_mw"})
    return mw.join(per_mw, on=["period_decision", "entity"], maintain_order="left").select(
        pl.col("period_report").alias("period"), "entity", "line", pl.col("value") * pl.col("per_mw"))


def _cohort_lines(amounts: ResultTable) -> pl.DataFrame:
    """``[period, entity, line, value]`` of a per-cohort decision's cost lines summed by the writer (rows: decision
    period, columns (entity, line, period_report); CUR, read_highs_solution write_v_divest_built / write_v_extend)."""
    return amounts.long().filter(pl.col("value") != 0.0).select(pl.col("period_report").alias("period"), "entity", "line", "value")


def cost_lines(par, s, v, invest: ResultTable, divest: ResultTable) -> pl.DataFrame:
    """``[period, entity, line, value]`` (CUR, discounted from the start of the run): the investment-type costs by
    cost line (:data:`COST_LINES`), each in the period its event is reported in.

    LINE. cost[e,line,d'] = Σ_d MW_invest[e,d]·invest_lines[e,d,line,d']              (c(d) reported)
                          + Σ_d MW_divest[e,d]·divest_lines[e,d,line,d']
                          + Σ_{c,d} MW_divest_built[e,c,d]·divest_built_lines[e,c,d,line,d']
                          + Σ_{c,d} MW_extend[e,c,d]·extend_lines[e,c,d,line,d']
                          + Σ_d existing[e,d]·existing_lines[e,d,line,d']
      MW the realized decisions × unitsize (*invest*, *divest*: a fan's branch decisions weighted to its label, ``v_invest_fan`` /
      ``v_divest_fan``); the lines per MW of ``_npv`` (``par.entity_invest_lines`` / ``entity_divest_lines``, the
      writer's ``v.divest_built_lines`` / ``v.extend_lines``), existing the user's existing capacity aged over its
      lifetime (``entity_user_existing``, as the fixed cost pre-existing) with the lines of the objective constants of
      existing capacity (``entity_existing_lines``: investment pre-existing, salvage pre-existing).  The lines of
      one decision add up to its term in the objective (the run's lump for an investment); an investment's lines
      are reported only once a solve realizes the period it starts to operate in: the realized periods, and the period labels of the
      stochastic fans (inside a fan the investment costs are reported, weighted by the branch weights, also without a solve that
      realizes the fan's periods).

    Under ``recourse`` the LP weights the decisions' terms by pd_branch_weight[period]: the fan's investments and
    retirements are the branch-weighted v_invest_fan / v_divest_fan at the label, and the per-cohort decisions'
    lines the writer's (weighted to the label), whose lines are the label's (a branch period takes its label's
    years)."""
    reported = periods_of(s.d_realized_period, s.d_realize_invest, s.fan_label_period).rename({"period": "start"})
    invested = _invested_mw_at_start(par, s, invest).join(reported, on="start", how="semi", maintain_order="left").drop("start")
    retired = divest.times_column(_sizes(par, divest.columns)).long().rename({"period": "period_decision"})
    existing = par.entity_user_existing.long().rename({"period": "period_decision"})
    return pl.concat([_priced(invested, par.entity_invest_lines), _priced(retired, par.entity_divest_lines), _priced(existing, par.entity_existing_lines),
                      _cohort_lines(v.divest_built_lines), _cohort_lines(v.extend_lines)]).cast(_LINE).group_by(
        "period", "entity", "line", maintain_order=True).agg(pl.col("value").sum())


def lines_by_period(lines: pl.DataFrame, *, by_cause: bool = False) -> ResultTable:
    """The cost lines *lines* (:func:`cost_lines`) summed per period (CUR): columns ``category``, the lines of a cost table (:data:`TABLE_LINES`: the salvage
    causes as one line) or, *by_cause*, of the text summary (:data:`COST_LINES`); 0 where there is none."""
    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool` must not.
    from flextool.engine.preprocess.params._cost_lines import COST_LINES, SALVAGE, SALVAGE_CAUSES, TABLE_LINES

    category = pl.col("line") if by_cause else pl.col("line").replace(dict.fromkeys(SALVAGE_CAUSES, SALVAGE))
    sums = lines.group_by("period", category.alias("category"), maintain_order=True).agg(pl.col("value").sum())
    return ResultTable.from_long(sums, rows=["period"], columns=["category"], outside="skip",
                                 all_columns=pl.DataFrame({"category": COST_LINES if by_cause else TABLE_LINES})).filled(0.0)


def fixed_costs_in_service(par, v) -> tuple[ResultTable, ResultTable]:
    """``(fixed cost invested, fixed cost reduction of divestments)`` (rows: period, columns: entity; CUR, discounted
    from the start of the run): the fixed cost of the capacity in service in each period it is paid, from the
    capacity of each cohort (``v.cohort_capacity``, read_variables; each period from the last solve that holds it).

    FIX. fixed_invested[e,d] = Σ_{c built, in service in d} (capacity + retired)[c,d]·fc[e,d]·inflation_op[d]·w[d]
         fixed_divested[e,d] = −Σ_{c in service in d} retired[c,d]·fc[e,d]·inflation_op[d]·w[d]
      built: an investment, a later plant of an invested reinvest_automatic chain or a life extension (not the
      existing capacity, whose fixed cost is the fixed cost pre-existing); retired the capacity of the cohort retired
      so far that still counts in d; fc = ``entity_fixed_cost`` (CUR/MW a year), inflation_op the run's operations
      factor; d a period label (a stochastic fan's branch periods at its label, ``w`` the branch weight; 1
      elsewhere).  In one solve these are the objective's fixed-cost terms of the investments, life extensions and
      retirements (invest_cost_p, extend_cost_p, divest_cost_p, divest_built_cost_p), period by period."""
    # The columns: the entities that may invest or extend / retire, and those with built capacity in service / with
    # retired capacity.
    may_invest, may_retire = ([table.columns.select("entity") for table in tables] for tables in ((v.invest, v.extended), (v.divest, v.divested_built)))
    cohorts = v.cohort_capacity
    if cohorts is None or not cohorts.height:
        return tuple(ResultTable.of_matrix(pl.DataFrame(schema={"period": pl.String}), columns, [[]] * columns.height)
                     for columns in (pl.concat(may).unique(maintain_order=True) for may in (may_invest, may_retire)))
    price = pl.col("fixed").fill_null(0.0) * pl.col("factor").fill_null(0.0) * pl.col("weight")
    rows = (cohorts.select(pl.col("label").cast(pl.String).alias("period"), pl.col("e").cast(pl.String).alias("entity"), "weight", "built", "capacity", "retired")
            .join(par.entity_fixed_cost.long().rename({"value": "fixed"}), on=["period", "entity"], how="left", maintain_order="left")
            .join(par.inflation_factor_operations_yearly.factors().rename({"value": "factor"}), on="period", how="left", maintain_order="left")
            .select("period", "entity", "built", (pl.col("retired") != 0.0).alias("retiring"),
                    (pl.when("built").then(pl.col("capacity") + pl.col("retired")).otherwise(0.0) * price).alias("invested"),
                    (-pl.col("retired") * price).alias("divested")))
    of_period = rows.group_by("period", "entity", maintain_order=True).agg(pl.col("invested", "divested").sum())

    def table(value: str, may: list[pl.DataFrame], has: str) -> ResultTable:
        columns = pl.concat([*may, rows.filter(pl.col(has)).select("entity")]).unique(maintain_order=True)
        return ResultTable.from_long(of_period, rows=["period"], columns=["entity"], value=value).pick(columns, missing=0)

    return table("invested", may_invest, "built"), table("divested", may_retire, "retiring")


def _of_commodity(flows: ResultTable, members: pl.DataFrame, side: str) -> ResultTable:
    """The columns of *flows* with a commodity at their node (their level *side*, called ``node``): one column per flow and commodity of *members*
    (commodity, node, or process, commodity, node), as a node may have several; the commodity as a further level."""
    other = "sink" if side == "source" else "source"
    named = flows.with_levels(process="process", node=side, other=other)
    shared = [level for level in ("process", "node") if level in members.columns]
    return named.pick(named.columns.join(members.unique(maintain_order=True), on=shared, maintain_order="left_right"))


def _over_steps(of_period: ResultTable, share: ResultTable) -> ResultTable:
    """The amounts of the periods *of_period* on the steps, by the part *share* that each step has of its period."""
    return of_period.at_rows(places_of(share.rows.select("period"), of_period.rows), share.rows).times(share)


def _ladder_costs(par, s, v, taken: ResultTable, flows: ResultTable, step_x_rp: ResultTable) -> "tuple[ResultTable, ResultTable] | None":
    """The cost of the commodities on a price ladder (#57) per step, ``(by commodity, by process)``; None without one.

    v_trade[c, n, d, i] is decided once per period (no time axis), so its cost is annualised the way the LP objective annualises it
    (inflation_op/period_share · the period's branch weight, model/_commodity_ladder.py objective_terms).  Spread across the period's
    (d, t) rows proportionally to step_duration × timestep_weight it folds into the other commodity costs the same way every
    other commodity cost does, with no separate annualisation of its own.

    By process: each node's ladder cost of a period is split over the processes in proportion to their net draw from
    the node in the period, the measure of ``commodity_ladder_balance``::

        net[p,n,d]  = Σ_t (taken[p,n,·,d,t] − flow[p,·,n,d,t]) · step_duration · timestep_weight
        cost[p,d,t] = Σ_n cost_node[n,d] · net[p,n,d] / Σ_p' net[p',n,d] · share[d,t]

    (the period's average tier price times the process's net purchase; a process selling to the node gets a credit),
    ``share`` the step's part of the period.  The processes of a period add up to the system
    ladder cost.  A node with no net purchase in a period (within 1e-9 of the processes' draws: buy and sell cancel) has no ladder cost to
    split: not a ratio of noise."""
    trade = v.trade.where(columns=pl.col("commodity").is_in(s.commodity_with_ladder["commodity"].to_list()))
    if trade.is_empty:
        return None
    sizes = trade.columns.select("commodity").unique().join(par.commodity_unitsize.factors(), on="commodity", how="left").with_columns(pl.col("value").fill_null(1.0))
    # The tier's price in the period (none where the period's ladder does not list the tier: nothing is bought).
    cost = trade.times_column(sizes).times(par.ladder_price, missing="empty")
    of_period = step_x_rp.sum_rows(["period"])
    share = step_x_rp.ratio(of_period)

    of_node = cost.sum_columns(["node"])
    nodes = pl.col("node").is_in(of_node.columns["node"].to_list())
    bought, sold = (table.with_levels(process="process", node=side).where(columns=nodes).sum_columns(["process", "node"])
                    for table, side in ((taken, "source"), (flows, "sink")))
    net = bought.minus(sold, missing=0).times(step_x_rp).sum_rows(["period"])
    gross = net.absolute().sum_columns(["node"])
    total = net.sum_columns(["node"]).zero_within(gross.scaled(1e-9))
    price = of_node.on_rows(net.rows, missing="empty").ratio(total, missing="empty")
    of_process = net.times(price).filled(0.0).sum_columns(["process"])
    return _over_steps(cost.sum_columns(["commodity"]), share), _over_steps(of_process, share)


def _commodity_costs(par, s, v, r, step_x_rp: ResultTable) -> None:
    """``r.cost_commodity_dt``, ``r.sales_commodity_dt`` (by commodity) and the same by the process that consumes or sells.

    The energy taken from a commodity node: the flows and the start-up input draws (startup_input_method), as
    the LP's commodity_cost_* terms; a draw is MWh per start-up, its MW-average × step_duration (as a flow).  A node may have several
    commodities, each with its price: its flows pay them all.

    A commodity without a price (``p_commodity_price``; e.g. one with a co2_content only), or in a step without one, costs nothing.  Commodities priced on a price ladder (price_ladder_annual /
    price_ladder_cumulative) are priced from v_trade (:func:`_ladder_costs`) instead (#57) — the LP objective skips them in the flat
    commodity-price term (model/core/_objective.py _obj_commodity), so the flat-price
    output must too, or the ladder commodity would be double-priced."""
    flows = flows_by_direction(r, s)
    taken = flows_with_startup(r, flows)
    with_price = (s.commodity_node.join(par.commodity_price.columns, on="commodity", how="semi", maintain_order="left")
                  .join(s.commodity_with_ladder, on="commodity", how="anti", maintain_order="left"))
    for table, side, name in ((taken, "source", "cost_commodity"), (flows, "sink", "sales_commodity")):
        cost = _of_commodity(table, with_price, side).times(par.commodity_price, missing="empty").times(step_x_rp)
        by_commodity, by_process = (cost.sum_columns([level]).column_order(level) for level in ("commodity", "process"))
        ladder = _ladder_costs(par, s, v, taken, flows, step_x_rp) if side == "source" else None
        if ladder is not None:
            by_commodity, by_process = (own.plus(more.on_rows(own.rows, missing="empty"), missing=0).column_order(*own.columns.columns)
                                        for own, more in zip((by_commodity, by_process), ladder, strict=True))
        setattr(r, f"{name}_dt", by_commodity)
        setattr(r, f"{name}_process_dt", by_process)


def _co2(par, s, r) -> None:
    """The CO2 of the processes and of the groups (t), and its costs."""
    flows, floors = flows_by_direction(r, s), flows_by_direction(r, s, floor=True)
    by = ["process", "commodity", "node"]

    def emitted(flows: ResultTable, floor: bool) -> ResultTable:
        """Emissions of the energy taken from a CO2 node: the flows and the start-up input draws (co2_price_startup,
        the start-up terms of the CO2 caps)."""
        return _of_commodity(flows_with_startup(r, flows, floor=floor), s.process__commodity__node_co2, "source").sum_columns(by)

    def removed(flows: ResultTable) -> ResultTable:
        """What a process delivers into a CO2 node (#19, Q14; c18a gap): over the DEDICATED
        removal set (keyed by the CREDITING process's own sink arc), not
        ``process__commodity__node_co2`` (the emission-side set, keyed by the
        EMITTING process's source arc).  Any process can earn the credit by delivering into the node (e.g. DAC/BECCS
        distinct from whatever emits in the group), as the LP's removal credit (``flow_to_co2_*``): it has a (negative) column of its own, so
        results.md's per-process CO2 cost attributes the credit to the process that delivers it."""
        return _of_commodity(flows, s.process__commodity__node_co2_removal, "sink").sum_columns(by)

    # Within the floors of its flows the net flow is 0 (_solver_noise).
    net_floor = emitted(floors, True).plus(removed(floors), missing=0)
    net_flow = emitted(flows, False).minus(removed(flows), missing=0).zero_within(net_floor)
    # Emissions are physical, so only step_duration applies here (no timestep_weight): it is added with the costs, to match the objective's
    # CO2-price term, and with the period sums, to match the caps.
    kind = pl.when(pl.col("process").is_in(s.process_connection["process"].to_list())).then(pl.lit("connection")).otherwise(pl.lit("unit"))
    emissions = (net_flow.column_order("process", "node", "commodity").times(par.step_duration)
                 .times_column(par.commodity_co2_content.factors(commodity=par.commodity_co2_content.rows.columns[0]), missing="empty")
                 .with_levels(type=kind, process="process", commodity="commodity", node="node"))
    r.process_emissions_co2_d = annualized(emissions, par, power=False)
    r.emissions_co2_d = r.process_emissions_co2_d.sum_columns([])

    # Group CO2 is reported for every group with group__node members, priced, capped or neither: the emissions of
    # a fuel are counted at the node it leaves, so a group holds the
    # emissions of the commodity nodes among its members.  A process / node in no group is in no group's
    # total; the physical emissions above cover it.
    of_groups = emissions.pick(emissions.columns.join(s.group_node, on="node", maintain_order="left_right"))
    r.group_co2_d = annualized(of_groups.sum_columns(["group"]).column_order("group"), par, power=False)

    # The CO2 cost is attributed over the CO2-priced or CO2-capped groups only, so that a process whose nodes are only in other groups has no 'co2' cost.
    # Per process the charges of every priced group it touches add up, matching the LP objective.
    charged = pl.concat([s.group_co2_limit, s.group_co2_price])["group"].to_list()
    cost = (of_groups.where(columns=pl.col("group").is_in(charged)).times(par.group_co2_price, missing="empty").times(par.timestep_weight)
            .on_rows(par.timestep_weight.rows, missing="empty"))
    r.cost_process_co2_dt = cost.sum_columns(["process"]).column_order("process")
    r.cost_co2_dt = cost.sum_columns([])


def _process_costs(par, s, v, r, step_x_rp: ResultTable) -> None:
    """The other operational costs, the start-ups and the ramps by process.  A price table lacks the steps (periods) of a solve in which each of
    its prices is 0: they cost nothing."""
    # Mod objective (~line 2347-2376): flow × unitsize × varCost × step_duration × timestep_weight × inflation / period_share ×
    # pdt_branch_weight.  The mod splits the ``other_operational_cost`` contribution into three sums keyed by ``pssdt_varCost_noEff``,
    # ``pssdt_varCost_eff_unit_source``/``_sink``, and ``_eff_connection``.  For ``min_load_efficiency`` processes the
    # source-side sum also contains a ``section × online × unitsize`` term (flextool.mod line 2358-2364).  Here this term is
    # folded into ``r.flow_dt`` on the source-side (p, source, p) arc by ``calc_capacity_flows``.  Multiplying that
    # source-side flow by the per-(p, source, sink) varCost therefore reproduces both the slope and the section
    # contributions, matching the objective.  See ``test_cost_aggregation_semantics.TestMinLoadEfficiencySectionTerm``.
    prices = par.process_source_sink_varCost
    priced = r.flow_dt.columns.join(prices.columns, on=r.flow_dt.columns.columns, how="semi", maintain_order="left")
    r.cost_process_other_operational_cost_dt = (r.flow_dt.pick(priced).times(step_x_rp).times(prices, missing="empty").sum_columns(["process"]).pick(s.process, missing=0)
                                                .on_rows(step_x_rp.rows, missing=0))        # also the steps a single solve looks ahead to
    sizes = par.entity_unitsize.factors(process="entity")

    # Mod objective (~line 2337-2346): v_startup × startup_cost × unitsize × timestep_weight × inflation / period_share × pdt_branch_weight.
    # No step_duration: startup is a per-event (not per-hour) cost.
    r.process_startup_dt = units_of(v.startup_linear, v.startup_integer)
    # Shut-downs per step (unit counts, relative to the step's ramp predecessor as the start-ups): read by the
    # ramp envelope (the output that the stopping units give is forced movement, not ramp room).
    r.process_shutdown_dt = units_of(v.shutdown_linear, v.shutdown_integer)
    starting = (s.process_online.join(r.process_startup_dt.columns, on="process", how="semi", maintain_order="left")
                .join(par.process_startup_cost.columns, on="process", how="semi", maintain_order="left"))
    r.cost_startup_dt = (r.process_startup_dt.pick(starting).times_column(sizes).times(par.process_startup_cost, missing="empty").times(par.timestep_weight)
                         .pick(s.process_online, missing=0))

    # The LP objective (model/core/_objective.py _obj_ramp_cost): (v_ramp_up + v_ramp_down) × unitsize × ramp_cost
    # × timestep_weight × inflation / period_share × pdt_branch_weight.  No step_duration: a change of the flow is
    # a per-event cost, as a start-up.  Up + down, never |up − down| (the objective's value, also when an
    # interior-point solution leaves both slightly > 0).  A coarse process's change sits at the first fine step of
    # its coarse step (0 at the others).  Columns: the processes with a ramp cost.
    prices = par.process_ramp_cost
    ramp = units_of(v.ramp_up, v.ramp_down)
    ramp = ramp.pick(ramp.columns.join(prices.columns, on=ramp.columns.columns, how="semi", maintain_order="left"))
    r.cost_ramp_dt = (ramp.times_column(sizes).times(prices, missing="empty").times(par.timestep_weight).sum_columns(["process"]).on_rows(r.flow_dt.rows, missing=0)
                      .pick(prices.columns.select("process").unique(maintain_order=True), missing=0))


def _total(tables: Iterable[ResultTable], steps: pl.DataFrame) -> ResultTable:
    """The sum of the per-step costs *tables* over all their columns, on *steps*."""
    sums = [table.sum_columns([]).on_rows(steps, missing=0) for table in tables]
    total = sums[0]
    for more in sums[1:]:
        total = total.plus(more)
    return total


def _discounted(costs_dt: ResultTable, par) -> ResultTable:
    """Costs per step as the cost of the years that the periods represent: Σ_t cost · inflation_factor_operations / complete_period_share_of_year."""
    return on_both(on_both(costs_dt.sum_rows(["period"]), par.inflation_factor_operations_yearly, ResultTable.times),
                   par.complete_period_share_of_year, ResultTable.ratio)


def _added(first: ResultTable, second: ResultTable) -> ResultTable:
    """Two totals per period added; a period that one of them lacks counts there as 0."""
    periods = periods_of(first, second)
    return first.on_rows(periods, missing="empty").plus(second.on_rows(periods, missing="empty"), missing=0)


def compute_costs(par, s, v, r) -> None:
    """Compute all cost quantities (depends on the penalties r.costPenalty_* from compute_slacks).

    Per-timestep cost terms must carry the same step-level scaling set as
    the LP objective in flextool.mod: ``step_duration * p_rp_cost_weight``.
    Period-level scaling (``p_inflation_factor_operations_yearly /
    complete_period_share_of_year``) is applied when aggregating *_dt →
    *_d below.  The LP also weights these terms by pdt_branch_weight[d, t]; normal outputs hold realized rows only, and a
    realized (d, t) has branch weight 1, so no branch weight is applied.
    """
    step_x_rp = par.step_duration.times(par.timestep_weight)
    _commodity_costs(par, s, v, r, step_x_rp)
    _co2(par, s, r)
    _process_costs(par, s, v, r, step_x_rp)

    # --- Investment costs ---
    # The decisions (units of the entity), which the capacity tables report too, and their costs by cost line, each in the period its event is
    # reported in, discounted from the start of the run.
    r.invest_with_fan, r.divest_with_fan = _with_fan(v.invest, v.invest_fan), _with_fan(v.divest, v.divest_fan)
    r.cost_lines = cost_lines(par, s, v, r.invest_with_fan, r.divest_with_fan)
    r.costLines_d, r.costLinesByCause_d = lines_by_period(r.cost_lines), lines_by_period(r.cost_lines, by_cause=True)
    # The fixed cost of existing capacity: the user's existing capacity aged over its lifetime, in every period of
    # the run.  The capacity carried from earlier solves and the retirements are in the fixed costs of the capacity
    # in service (fixed_costs_in_service), so neither is charged here (a single solve: the same as
    # p_entity_all_existing, the mod objective term at flextool.mod:2395-2398).
    r.cost_entity_fixed_pre_existing = on_both(on_both(par.entity_user_existing, par.entity_fixed_cost, ResultTable.times),
                                               par.inflation_factor_operations_yearly, ResultTable.times)
    # The fixed cost of new capacity and the fixed cost retirements save, in each period they are paid / saved.
    r.cost_entity_fixed_invested, r.cost_entity_fixed_divested = fixed_costs_in_service(par, v)
    r.costFixedPreExisting_d, r.costFixedInvested_d, r.costFixedDivested_d = (
        table.sum_columns([]) for table in (r.cost_entity_fixed_pre_existing, r.cost_entity_fixed_invested, r.cost_entity_fixed_divested))

    # --- The totals of operation, penalties and fees per period ---
    steps, realized = step_x_rp.rows, s.dt_realize_dispatch
    r.costOper_d = _discounted(_total([getattr(r, name).scaled(sign) for name, sign in OPERATING_COSTS], steps), par)
    # The last-resort slacks of the fixes of a market design's stages (out_market): only in a run that used one.
    penalties = [*(getattr(r, name) for name in PENALTY_COSTS), *fix_slack_cost_lines(v, realized).values()]
    r.costPenalty_d = _added(_discounted(_total(penalties, steps), par), r.costPenalty_capacity_margin_d)
    r.costOper_and_penalty_d = _added(r.costOper_d, r.costPenalty_d)
    # The compliance fees (out_fees): per step annualised and discounted like the operating costs, per period a
    # year's fee discounted like operations.  Not a slack penalty, but part of the total cost.
    fee_dt, fee_period = fee_cost_lines(v, par, realized)
    fees = [_discounted(line, par) for line in fee_dt.values()] + [line.times(par.inflation_factor_operations_yearly, missing="empty") for line in fee_period.values()]
    r.costFee_d = ResultTable.total(pl.DataFrame(schema={"period": pl.String}), pl.Series([], dtype=pl.Float64))
    for fee in fees:
        r.costFee_d = _added(r.costFee_d, fee.at_rows(fee.values["c0"].is_not_null().arg_true()))
    if r.costFee_d.rows.height:
        r.costOper_and_penalty_d = _added(r.costOper_and_penalty_d, r.costFee_d)
