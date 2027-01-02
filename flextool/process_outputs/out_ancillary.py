"""The tables of connections, reserves, investment duals, inertia, slacks, limits and prices of CO2, and the sets of a run."""
from __future__ import annotations

import polars as pl

from flextool.process_outputs._annualize import periods_of, realized_timestep_weight, weighted_period_average
from flextool.process_outputs.out_flows import capacity_factor
from flextool.process_outputs.out_storage import by_storage, processes_by_storage, storage_of_entity, to_storage_unit
from flextool.result_table import ResultTable


def _a_year(table: ResultTable, par) -> ResultTable:
    """A period table of energy (its step weights in it) scaled to a year; an empty row for a period with a share of a year only."""
    share = par.complete_period_share_of_year
    return table.on_rows(periods_of(table, share), missing="empty").ratio(share, missing="empty")


def connection(par, s, v, r, debug):
    """Connection flow for periods and time"""
    # r.connection_d / r.connection_losses_d are MWh over the realized steps of the period.
    return [(r.connection_dt, 'connection_dt_eee'), (r.connection_losses_dt, 'connection_losses_dt_eee'),
            (_a_year(r.connection_d, par), 'connection_d_eee'), (_a_year(r.connection_losses_d, par), 'connection_losses_d_eee')]


def connection_wards(par, s, v, r, debug):
    """Connection flow to right node and to left node for periods and time"""
    return [(r.connection_to_left_node__dt, 'connection_leftward_dt_eee'), (r.connection_to_right_node__dt, 'connection_rightward_dt_eee'),
            (r.connection_to_right_node__d, 'connection_rightward_d_eee'), (r.connection_to_left_node__d, 'connection_leftward_d_eee')]


def connection_cf(par, s, v, r, debug):
    """Connection capacity factors for periods"""
    return capacity_factor(r.connection_dt.absolute(), par, r).with_levels(connection="process"), 'connection_cf_d_e'


def reserves(par, s, v, r, debug):
    """Process reserves for timesteps and periods (their average), and the reserve prices.  A built-in storage's are under its name
    (its internal connection or units summed)."""
    return [(processes_by_storage(r.reserves_dt, s), 'process_reserve_upDown_node_dt_eppe'),
            (processes_by_storage(r.reserves_d, s), 'process_reserve_average_d_eppe'),
            (v.dual_reserve_balance, 'reserve_prices_dt_ppg')]


def investment_duals(par, s, v, r, debug):
    """The effective investment dual of each unit, connection and storage (by its state node): the complete signed marginal value
    (objective per MW) of one more MW of investment capacity, folding every binding regime (:func:`_synthesize_invest_dual`).
    Positive means more investment in this entity would lower the objective."""
    combined = _synthesize_invest_dual(v, par, s)
    if combined.is_empty:
        return []

    def of(entities: pl.DataFrame) -> ResultTable:
        return combined.where(columns=pl.col("entity").is_in(entities.to_series().to_list()))

    combined = _without_own_integers(_without_lines_that_may_not_pay(combined, v, r), v, s)

    # Only a storage's state node is invested in among the nodes: its value is reported under the storage.
    units, connections, storages = of(s.process_unit), of(s.process_connection), of(s.node_state)
    results = [(table, f'dual_invest_effective_{kind}_d_e') for kind, table in (("unit", units), ("connection", connections)) if table.columns.height]
    if storages.columns.height:
        storages = by_storage(_with_tied_flows(storages, combined, par, s), s, "entity")
        # Per unit of the storage's capacity (a built-in storage's state node is in its node's unit).
        results.append((to_storage_unit(storages, s, inverse=True), 'dual_invest_effective_storage_d_e'))
    return results


def _without_lines_that_may_not_pay(combined: ResultTable, v, r) -> ResultTable:
    """*combined* with an empty cell where a line in whole units has no capacity in the period, none is decided in it, and its value is not negative.

    A negative value is certain: no size of the line pays.  A positive one says only that the best size is not below 0, and it can be far too high: nothing
    else may fix the price at an end of a line that is not there, and the power flow is not that of the network with the line."""
    if v.dual_wholeInvest.is_empty:
        return combined

    def cells(table: ResultTable) -> pl.DataFrame:
        return table.with_levels(entity=pl.nth(0)).stacked("entity").factors().drop_nulls("value").select("period", "entity", "value")

    there = pl.concat([cells(r.entity_all_capacity), cells(r.invest_with_fan)]).filter(pl.col("value") > 0.0)
    keys = ["period", "entity"]
    absent = (cells(v.dual_wholeInvest).join(there, on=keys, how="anti")
              .join(cells(combined).filter(pl.col("value") < 0.0), on=keys, how="anti"))
    for place, entity in enumerate(combined.columns["entity"]):
        periods = absent.filter(pl.col("entity") == entity)["period"]
        combined = combined.emptied(combined.rows["period"].is_in(periods.to_list()), [place])
    return combined


def _without_own_integers(combined: ResultTable, v, s) -> ResultTable:
    """*combined* with empty cells for the units and connections whose own operation has integers, which are fixed where the prices come from (:data:`._no_duals.OWN_INTEGERS`), and for a
    storage with such a connection inside: in every period that such a solve decides, as the value of one period counts the later ones too."""
    storages = storage_of_entity(s)
    for column, entity in zip(v.own_integers.values.iter_columns(), v.own_integers.columns["entity"], strict=True):
        periods = v.own_integers.rows["period"].filter(column == 1.0)
        same = [place for place, name in enumerate(combined.columns["entity"]) if name == entity or (entity in storages and storages.get(name) == storages[entity])]
        if same:
            combined = combined.emptied(combined.rows["period"].is_in(periods.to_list()), same)
    return combined


def _with_tied_flows(nodes: ResultTable, combined: ResultTable, par, s) -> ResultTable:
    """The effective dual of each state node in *nodes*, with that of the flow processes tied to it (in *combined*) added.

    A tied built-in storage (``s.storage_tie``, ``model/_storage_ties.py``) invests one unit of each tied process
    with each unit of energy, so one more unit of the storage is one more unit of all of them: each tied process's
    value per MW times its unit size, per unit of energy (÷ the state node's unit size), is added to the state
    node's value per MWh."""
    tie = getattr(s, "storage_tie", None)
    tie = None if tie is None else tie.join(nodes.columns, left_on="node", right_on="entity", how="semi").rename({"process": "entity"})
    flows = None if tie is None or not tie.height else combined.pick(tie, missing="skip")
    if flows is None or not flows.columns.height:
        return nodes
    size = par.entity_unitsize
    ratio = (flows.columns.join(size.factors(), on="entity").join(size.factors(node="entity"), on="node", suffix="_of_the_node")
             .select("entity", "node", value=pl.col("value") / pl.col("value_of_the_node")))
    # A node without a tied flow keeps its value.
    return nodes.plus(flows.times_column(ratio).with_levels(entity="node").sum_columns(["entity"], nothing="empty"), missing=0)


def _synthesize_invest_dual(v, par, s=None) -> ResultTable:
    """Complete SIGNED effective investment dual, per (entity, period).

    Returns the full marginal value of one more MW of investment capacity in
    an entity, in objective units per MW.  Sign convention (user-confirmed):
    POSITIVE means more investment in this entity would IMPROVE (lower) the
    objective.

    The value folds every binding investment regime (≤1 nonzero per
    entity-period at a non-degenerate optimum).  Each source is first put in
    objective-per-MW units, then NEGATED, then summed:

    - (b) upper-cap binds — the ``<=`` row duals
      (``maxInvest_period``/``maxInvest_total``/``maxCumulative`` and the
      group ``maxInvestGroup_*`` caps).  Their raw HiGHS dual is NEGATIVE;
      negate → POSITIVE (the cap holds the entity back, so more would help).
      The units cap ``maxInvest_units`` (``maxInvest_var_bound[_n]``: the
      units the period and total limits leave) runs parallel to them, so a
      binding limit's dual may sit on it instead; it is per v_invest unit,
      so it is divided by ``entity_unitsize`` as (a) is.
    - (c) lower-floor binds — the ``>=`` row duals
      (``minInvest_period``/``minInvest_total``/``minCumulative`` and the
      group ``minInvestGroup_*`` floors).  Their raw dual is POSITIVE;
      negate → NEGATIVE (the floor over-forces capacity, so more would hurt).
    - (a) not built — the v_invest COLUMN reduced cost
      (``dual_invest_unit``/``connection``/``node``), correctly scaled by
      ``1/scale_the_objective`` (Increment 2).  It is in objective per
      v_invest-unit, so divide by ``entity_unitsize`` (mirroring the
      standalone path in ``investment_duals``) to reach objective per MW;
      the reduced cost is ≥0, so negate → NEGATIVE (unprofitable to build).
    - (d) interior, binds nothing → 0.

    A period whose investments a solve without duals decides (integer variables, :mod:`._no_duals`) is empty; a period-less dual of such a solve
    counts as 0, as that of a solve that lacks the limit.

    - (e) decided in whole units — the dual of the row ``wholeInvest_p`` that makes the investment its whole number (``dual_wholeInvest``), which the
      prices are found with: what one more unit changes, its cost included, but for what the solver puts on the limits above.  Per
      v_invest unit, as (a).  Here the value is not 0 at the best plan, and either sign is possible.

    SOLVE-ONLY BROADCAST (``drop_levels.py``): ``dual_maxInvest_total``,
    ``dual_minInvest_total``, and their group counterparts
    ``dual_maxInvestGroup_total`` / ``dual_minInvestGroup_total`` — the rows
    they mirror are each now one row per entity/group over the whole chain
    horizon, period summed out — are all collapsed to a single row
    (period-less) and so must be broadcast across the
    period axis of a sibling before combining.  The group pair is expanded
    to member entities FIRST (still period-less), then broadcast the same
    way as the entity-level pair.

    The broadcast period axis is taken from a per-period sibling dual when
    one is non-empty; otherwise (a binding total cap is the SOLE family, so
    every per-period dual AND every regime-(a) col_dual is empty because
    presolve dropped the fixed columns) it falls back to ``s.ed_invest`` —
    the realized invest (entity, period) set, solution- and
    presolve-independent — broadcasting each capped entity's value over
    only that entity's own invest periods.

    All duals are obj/MW; non-binding constraints contribute 0.
    """
    # Every part is a long frame [period, entity, value] and the cells of all parts add up: a cell that a part lacks counts 0 in it.
    parts: list[pl.DataFrame] = []
    orders: list[list[str]] = []                # the entities of each part, for the order of the columns

    unknown: set[str] = set()                   # the periods whose investments a solve without duals decides: its rows are empty (_no_duals)

    def long(dual: ResultTable) -> pl.DataFrame:
        values = dual.with_levels(entity=pl.nth(0)).stacked("entity").factors()
        if "period" in values.columns:
            unknown.update(values.filter(pl.col("value").is_null())["period"])
        return values

    def add(part: pl.DataFrame, order: "list[list[str]] | None" = None) -> None:
        if part.height:
            parts.append(part.select("period", "entity", "value"))
            orders.extend([part["entity"].unique(maintain_order=True).to_list()] if order is None else order)

    # The periods of a period-less (total) dual: those of a per-period dual when there is one.  The per-period families
    # are each written only when they bind, so when a per-entity total cap is the only binding family they are all
    # empty, and so are the reduced costs: a binding total cap fixes ``v_invest`` at its bound, and presolve drops
    # the fixed columns.  Then the solution-independent set of realized invest periods, each entity on its own
    # periods only: a period in which it cannot be invested in gets no value.
    with_periods = next((d for d in (v.dual_maxInvest_period, v.dual_maxInvest_units, v.dual_minInvest_period, v.dual_maxCumulative,
                                     v.dual_minCumulative, v.dual_invest_unit, v.dual_invest_connection, v.dual_invest_node) if not d.is_empty), None)
    invest_periods = getattr(s, "ed_invest", None)

    def on_periods(total: pl.DataFrame) -> pl.DataFrame:
        """The period-less values *total* ``[entity, value]`` on the periods (no row without any: dropped, not a made-up 0)."""
        if with_periods is not None:
            return total.join(with_periods.rows.select("period"), how="cross", maintain_order="left_right")
        if invest_periods is None:
            return total.clear().with_columns(period=pl.lit(None, pl.String))
        return total.join(invest_periods.unique(maintain_order=True), on="entity", maintain_order="left")

    # The caps and floors of the entities, objective per MW.  The units cap is per v_invest unit: over the unit size.
    sizes = par.entity_unitsize.factors()
    for dual in (v.dual_maxInvest_period, v.dual_maxInvest_total, v.dual_maxCumulative, v.dual_maxInvest_units, v.dual_minInvest_period, v.dual_minCumulative,
                 v.dual_minInvest_total):
        if dual.is_empty:
            continue
        values = long(dual)
        if "period" not in values.columns:
            values = on_periods(values.select("entity", "value").drop_nulls())
        elif dual is v.dual_maxInvest_units:
            values = _per_unit_size(values, sizes)
        add(values)

    # Group caps / floors: the value of the group for each of its members.
    members = v.group_entity_invest.unique(maintain_order=True) if v.group_entity_invest.height else None
    for dual in (v.dual_maxInvestGroup_period, v.dual_maxInvestGroup_cumulative, v.dual_minInvestGroup_period, v.dual_minInvestGroup_cumulative,
                 v.dual_maxInvestGroup_total, v.dual_minInvestGroup_total):
        if dual.is_empty or members is None:
            continue
        values = members.join(long(dual).rename({"entity": "group"}), on="group", maintain_order="right")
        if "period" not in values.columns:
            values = on_periods(values.select("group", "entity", "value").drop_nulls())
        add(values, values.group_by("group", maintain_order=True).agg(pl.col("entity").unique(maintain_order=True))["entity"].to_list())

    # Not built: the reduced cost of the v_invest column, per v_invest unit.
    for dual in (v.dual_invest_unit, v.dual_invest_connection, v.dual_invest_node):
        if not dual.is_empty:
            add(_per_unit_size(long(dual), sizes))

    # In whole units: the dual of the row that fixes the investment, per v_invest unit.  Empty cells: investments of any size, and solves without duals.
    if not v.dual_wholeInvest.is_empty:
        add(_per_unit_size(v.dual_wholeInvest.stacked("entity").factors().drop_nulls("value"), sizes))

    if not parts:
        return ResultTable.of_matrix(pl.DataFrame(schema={"period": pl.String}), pl.DataFrame(schema={"entity": pl.String}), [])
    # Negated (see above) and over 1000: the objective is per MW (units and connections) and MWh (storage nodes), the input
    # ``invest_cost`` per kW and kWh, and the reported value is in the unit that the user types.
    together = pl.concat(parts).group_by("period", "entity", maintain_order=True).agg(pl.col("value").sum())
    # In numpy: polars multiplies by 1 / 1000, and 9 * 0.001 is not 0.009.
    together = together.with_columns(pl.Series("value", together["value"].to_numpy() / -1000.0))
    # The columns in the order of the parts when all have the same, else by name.
    order = orders[0] if all(o == orders[0] for o in orders) else sorted(set().union(*orders))
    combined = ResultTable.from_long(together, rows=["period"], columns=["entity"], all_columns=pl.DataFrame({"entity": order}),
                                     name="effective investment dual").filled(0.0)
    return combined.emptied(combined.rows["period"].is_in(list(unknown)))


def _per_unit_size(values: pl.DataFrame, sizes: pl.DataFrame) -> pl.DataFrame:
    """The long *values* per v_invest unit over the unit size of the entity: per MW."""
    return (values.join(sizes, on="entity", how="left", suffix="_of_a_unit", maintain_order="left")
            .with_columns(value=pl.col("value") / pl.col("value_of_a_unit")))


def co2_duals(par, s, v, r, debug):
    """CO2 emission-cap shadow prices in Currency / tCO2 (positive = cost).

    Units: the polars ``co2_max_annual`` / ``co2_max_cumulative`` constraints
    (``model/core/``) carry the cap RHS in **raw tonnes** (input
    ``co2_max_annual`` is ``[tCO2]``) against a tonnes LHS
    (``v_flow·unitsize·p_co2_content``), so the raw dual is already
    **Δobj / Δ(tonnes) = Currency/tCO2** — there is NO ÷1000.  (The legacy
    ``.mod`` divided both sides by 1000 and the dual needed a ÷1000 to undo
    it; the polars port does not, so applying ÷1000 here would under-report
    the price 1000× — see the CO2-units investigation.)  The dual is in NPV
    currency because the objective discounts operational costs; for the
    per-period cap we divide by inflation_factor_operations_solve[d] (the
    factor of the solve that realizes d, which its objective and duals carry;
    not the run-level factor of the reported costs) to recover nominal
    Currency/tCO2 at period d (mirroring
    v_dual_node_balance).  Sign is always flipped so binding caps show as
    positive costs — negatives should ring alarm bells.

    The cumulative (total) cap has no single period to un-discount against
    (it spans all periods in the sum, each weighted by the years it
    represents), so it is reported in NPV currency per horizon tonne (same
    convention as investment duals).  ``v.dual_co2_max_cumulative`` gives per period
    what one more tonne of the budget for that period is worth, in every path of a
    stochastic solve (``write_v_dual_co2_max_cumulative``, item 183), in the solves that
    realized the period.
    """
    results = []
    # Shadow price of the annual cap: (period × group) in nominal Currency/tCO2
    # The raw dual of a forecast-branch period carries that branch's probability; normal outputs hold
    # realized periods only, whose branch weight is 1, so the dual needs no un-weighting.
    if not v.dual_co2_max_annual.is_empty:
        results.append((v.dual_co2_max_annual.scaled(-1.0).ratio(par.inflation_factor_operations_solve, missing="empty"), 'co2_price_annual_d_g'))
    # Cumulative limit shadow price: (period × group), kept in NPV currency (no single period to un-discount against).
    if not v.dual_co2_max_cumulative.is_empty:
        results.append((v.dual_co2_max_cumulative.scaled(-1.0).on_rows(s.d_realized_period, missing="empty"), 'co2_price_cumulative_d_g'))
    return results


def _inertia_at(side: str, constants: ResultTable, par, s, r) -> list[ResultTable]:
    """The inertia (MWs) that the processes hold at their *side* (``source`` or ``sink``), columns (process, node): units online ×
    unit size × inertia constant of a process with online variables, flow × inertia constant of the others."""
    constant, constant_online = (constants.where(rows=pl.col("param") == name).stacked("process").stacked(side).factors()
                                 .filter(pl.col("value") > 0.0).select("process", side, "value") for name in ("inertia_constant", "inertia_constant_online"))
    arcs = s.process_source_sink_alwaysProcess.join(constant, on=["process", side], how="semi", maintain_order="left")
    online = arcs.join(s.process_online, on="process", how="semi", maintain_order="left").select("process", side).unique(maintain_order=True)
    flowing = arcs.join(s.process_online, on="process", how="anti", maintain_order="left").join(r.flow_dt.columns, on=arcs.columns, how="semi", maintain_order="left")
    parts = [r.process_online_dt.pick(online).times_column(par.entity_unitsize.factors(process="entity")),
             r.flow_dt.pick(flowing).sum_columns(["process", side]).column_order("process", side)]
    return [part.times_column(factor).with_levels(process="process", node=side) for part, factor in zip(parts, (constant_online, constant), strict=True)]


def inertia_results(par, s, v, r, debug):
    """Inertia results for groups and individual entities"""
    at_source = _inertia_at("source", par.process_source, par, s, r)
    at_sink = _inertia_at("sink", par.process_sink, par, s, r)
    parts = [part.on_rows(s.dt_realize_dispatch, missing="empty") for part in at_source + at_sink]
    # A process with an inertia at its source and at its sink at the same node has the sum of the two there.
    by_unit = parts[0].beside(parts[1]).plus(parts[2].beside(parts[3]), missing=0)
    # A group has the (process, node) whose node is in it (as in inertia_constraint: the arcs whose inertia side node is in g).
    members = s.groupInertia.join(s.group_node.unique(maintain_order=True), on="group", maintain_order="left_right")
    in_group = by_unit.columns.with_row_index("__place").join(members, on="node").join(s.groupInertia.with_row_index("__group"), on="group").sort("__group", "__place")
    by_unit = by_unit.pick(in_group.select("process", "node", "group")).with_levels(group="group", process="process", node="node")
    # The largest flow into the nodes of each group; empty for a group without one.
    into = s.process_source_sink_alwaysProcess.join(s.process_sink, on=["process", "sink"], how="semi", maintain_order="left").join(
        members.rename({"node": "sink"}), on="sink", maintain_order="left")
    largest = r.flow_dt.pick(into, missing="skip").max_columns(["group"]).pick(s.groupInertia, missing="empty").on_rows(s.dt_realize_dispatch, missing="empty")
    return [(by_unit, 'nodeGroup_unit_node_inertia_dt_gee'),
            (by_unit.sum_columns(["group"]).column_order("group"), 'nodeGroup_inertia_dt_g'),
            (largest, 'nodeGroup_inertia_largest_flow_dt_g')]


def slack_variables(par, s, v, r, debug):
    """Slack variables for reserves, non-synchronous, inertia, and capacity margin (for investment periods only): per step, and
    annualized per period"""
    return [(r.q_reserves_dt, 'nodeGroup_slack_reserve_dt_eeg'), (r.q_non_synchronous_dt, 'nodeGroup_slack_nonsync_dt_g'),
            (r.q_inertia_dt, 'nodeGroup_slack_inertia_dt_g'),
            (r.q_capacity_margin_d_not_annualized, 'nodeGroup_slack_capacity_margin_d_g'),
            (r.q_reserves_d, 'nodeGroup_slack_reserve_d_eeg'), (r.q_inertia_d, 'nodeGroup_slack_inertia_d_g'),
            (r.q_non_synchronous_d, 'nodeGroup_slack_nonsync_d_g')]


#: The parameters of ``group_co2_plan_dt_gp``, in column order (engine.output._co2_plan).
CO2_PLAN_PARAMETERS = ("planned", "realised", "limit", "limit_cumulative")


def co2_plan(par, s, v, r, debug):
    """The CO2 plan of an upper solve and the limits of the rolls that follow it (``co2_max_nested_method``
    *cap_from_upper_level*, ``group_co2_plan_dt_gp``, tonnes): rows (solve, period, time), columns (group, parameter):
    ``planned`` the upper solve's cumulative CO2 of the period at the end of each step, ``realised`` the cumulative
    realised CO2 of the period at each realised step, ``limit`` what a roll may have emitted in the period by its
    horizon end (at that step), ``limit_cumulative`` the same for ``co2_max_cumulative`` (represented tonnes).  Each solve
    keeps its own rows.  Nothing without such a group."""
    report = getattr(v, "co2_plan_report", None)
    if report is None or report.height == 0:
        return []
    levels = ["solve", "period", "time"]
    known = report.drop_nulls("value").unique(subset=[*levels, "group", "parameter"], keep="last", maintain_order=True)
    # Each solve's rows together, and each period's, in the order the report names the solves, periods and steps.
    rows = known.select(levels).unique().sort(
        [pl.col(level).replace_strict(first := report[level].unique(maintain_order=True), pl.Series(range(first.len()))) for level in levels])
    order = known.select("group").unique(maintain_order=True).join(pl.DataFrame({"parameter": CO2_PLAN_PARAMETERS}), how="cross", maintain_order="left_right")
    columns = order.join(known, on=["group", "parameter"], how="semi", maintain_order="left")
    return [(ResultTable.from_long(known, rows=levels, columns=["group", "parameter"], all_rows=rows, all_columns=columns, outside="skip"),
             'group_co2_plan_dt_gp')]


#: The measures of ``nodeGroup_capacity_margin_d_g``, in column order (engine.output._capacity_margin.capacity_margin_report).
CAPACITY_MARGIN_COLUMNS = (
    "margin", "peak_demand", "demand", "requirement", "firm", "vre", "storage_flow", "unit_flow",
    "connections_net", "consumption", "dumped", "counted", "shortfall", "penalty_cost", "capacity_price",
)
_CM_ROWS = ["solve", "period", "group", "binding_time"]


def capacity_margin(par, s, v, r, debug):
    """The capacity margin of every solve with investment periods, at each group's binding step: the
    requirement, what each class counts, the shortfall and its penalty (``nodeGroup_capacity_margin_d_g``), and
    each entity's contribution (``nodeGroup_capacity_margin_entity_d_g``, its columns (class, entity) sum to
    ``counted``).  Rows are per solve (an investment solve keeps its own rows, also for a period a dispatch solve
    realizes), with ``binding_time`` the binding step."""
    summary = getattr(v, "capacity_margin_report", None)
    entity = getattr(v, "capacity_margin_entity", None)
    if summary is None or summary.height == 0:
        return []
    measures = [c for c in CAPACITY_MARGIN_COLUMNS if c in summary.columns]
    table = ResultTable(summary.select(pl.col(_CM_ROWS).fill_null("")), pl.DataFrame({"parameter": measures}), summary.select(pl.col(measures).cast(pl.Float64)))
    results = [(table, 'nodeGroup_capacity_margin_d_g')]
    if entity is not None and entity.height > 0:
        rows = table.rows.unique(maintain_order=True).join(entity.select(_CM_ROWS), on=_CM_ROWS, how="semi", maintain_order="left")
        cells = entity.group_by(*_CM_ROWS, "class", "entity", maintain_order=True).agg(pl.col("value").sum())
        results.append((ResultTable.from_long(cells, rows=_CM_ROWS, columns=["class", "entity"], all_rows=rows, all_columns=entity, outside="skip"),
                        'nodeGroup_capacity_margin_entity_d_g'))
    return results


#: The quantities of ``nodeGroup_reserve_dt_eegp``, in column order (engine.output._reserve_report.reserve_requirement_report).
RESERVE_GROUP_QUANTITIES = (
    "requirement", "requirement_timeseries", "requirement_dynamic", "requirement_n_1",
    "provided", "counted", "shortfall",
)
#: The per-method requirements: a column of a group without the method holds no value and is left out.
_RESERVE_METHOD_QUANTITIES = ("requirement_timeseries", "requirement_dynamic", "requirement_n_1")
_RESERVE_GROUP = ["reserve", "updown", "node_group"]


def _reserve_table(report: pl.DataFrame, columns: list[str], values: list[str], steps: pl.DataFrame) -> ResultTable:
    """The report (period, time, *columns, *values) as a (period, time) × (*columns[, quantity]) table on the
    realized *steps*: a step no solve reported (one that left reserves out) is an empty row.  The column entities are in first-appearance order."""
    entities = report.select(columns).unique(maintain_order=True)
    if len(values) == 1:
        return ResultTable.from_long(report, rows=["period", "time"], columns=columns, value=values[0], all_columns=entities).on_rows(steps, missing="empty")
    long = report.unpivot(index=["period", "time", *columns], on=values, variable_name="quantity")
    entities = entities.join(pl.DataFrame({"quantity": values}), how="cross", maintain_order="left_right")
    return ResultTable.from_long(long, rows=["period", "time"], columns=[*columns, "quantity"], all_columns=entities).on_rows(steps, missing="empty")


def reserve_requirement(par, s, v, r, debug):
    """The reserve requirement of each reserve group (#234), from the requirement rows evaluated at the solution
    (``engine.output._reserve_report.reserve_requirement_report``):

    * ``nodeGroup_reserve_dt_eegp`` (period, time) × (reserve, updown, node_group, quantity): the binding row's
      ``requirement`` and ``counted`` reserve (so ``shortfall = requirement − counted`` when there is one), each
      method's requirement, the reserve ``provided`` (Σ v_reserve · unitsize · reliability) and the ``shortfall``;
    * ``nodeGroup_reserve_d_eegp`` period × (…, quantity): ``requirement_avg``, ``provided_avg``,
      ``counted_avg``, ``shortfall_avg`` (Σ_t w·Δt·X / Σ_t w·Δt over the period's steps that have a value) and the plain step
      maxima ``requirement_max``, ``shortfall_max``;
    * ``nodeGroup_reserve_provider_dt_eegee`` (period, time) × (reserve, updown, node_group, process, node): each
      provider's counted reserve (× reliability), summing to ``provided``.

    Rows are the realized steps; a step whose solve left reserves out (``reduce_system_detail_method``) is empty.
    """
    report = getattr(v, "reserve_group", None)
    if report is None or report.height == 0:
        return []
    steps = s.dt_realize_dispatch
    dt = _reserve_table(report, _RESERVE_GROUP, list(RESERVE_GROUP_QUANTITIES), steps)
    unused = dt.at_columns([i for i, name in enumerate(dt.values.columns) if dt.values[name].null_count() == steps.height]).columns
    dt = dt.pick(dt.columns.join(unused.filter(pl.col("quantity").is_in(_RESERVE_METHOD_QUANTITIES)), on=dt.columns.columns, how="anti", maintain_order="left"))
    results = [(dt, 'nodeGroup_reserve_dt_eegp')]

    weight = realized_timestep_weight(par, steps, what='Reserve group results')
    averages = weighted_period_average(dt.where(columns=pl.col("quantity").is_in(["requirement", "provided", "counted", "shortfall"])), weight, par.step_duration)
    largest = dt.where(columns=pl.col("quantity").is_in(["requirement", "shortfall"])).max_rows(["period"])
    named = [table.with_levels(**{level: level for level in _RESERVE_GROUP}, quantity=pl.col("quantity") + suffix)
             for table, suffix in ((averages, "_avg"), (largest, "_max"))]
    order = pl.DataFrame({"quantity": ["requirement_avg", "provided_avg", "counted_avg", "shortfall_avg", "requirement_max", "shortfall_max"]})
    groups = dt.columns.select(_RESERVE_GROUP).unique(maintain_order=True)
    results.append((named[0].beside(named[1]).pick(groups.join(order, how="cross", maintain_order="left_right")), 'nodeGroup_reserve_d_eegp'))

    provider = getattr(v, "reserve_group_provider", None)
    if provider is not None and provider.height > 0:
        table = _reserve_table(provider, [*_RESERVE_GROUP, "process", "node"], ["value"], steps)
        results.append((processes_by_storage(table, s), 'nodeGroup_reserve_provider_dt_eegee'))
    return results


def dc_power_flow(par, s, v, r, debug):
    """DC power flow voltage angles and angle differences per connection, and the nodes and connections in such a network; none
    without one."""
    tables = [(r.angle_dt, 'dc_angle_dt_e'), (r.connection_angle_diff_dt, 'dc_angle_diff_dt_e')]
    sets = [(ResultTable.set_of(getattr(s, name)), name) for name in ("node_dc_power_flow", "connection_dc_power_flow") if getattr(s, name).height]
    return [(table, name) for table, name in tables if not table.is_empty] + sets


#: The sets that the plots and the comparison need of a run.
INPUT_SETS = (
    "group_node",
    "group_process",
    "group_process_node",
    "nodeGroupIndicators",
    "flowGroupIndicators",
    "nodeGroupDispatch",
    "nodeGroupDispatch__connection_Not_in_aggregate",
    "nodeGroupDispatch__process__unit__to_node_Not_in_aggregate",
    "nodeGroupDispatch__process__node__to_unit_Not_in_aggregate",
    "nodeGroupDispatch__process__connection__to_node_Not_in_aggregate",
    "nodeGroupDispatch__process__node__to_connection_Not_in_aggregate",
    "nodeGroupDispatch__processGroup_Unit_to_group",
    "nodeGroupDispatch__processGroup__process__unit__to_node",
    "nodeGroupDispatch__processGroup_Group_to_unit",
    "nodeGroupDispatch__processGroup__process__node__to_unit",
    "nodeGroupDispatch__processGroup_Connection",
    "nodeGroupDispatch__processGroup__process__connection__to_node",
    "nodeGroupDispatch__processGroup__process__node__to_connection",
    "nodeGroupDispatch__process_fully_inside",
)


def input_sets(par, s, v, r, debug):
    """Input sets needed for scenario results"""
    return [*((ResultTable.set_of(getattr(s, name)), name) for name in INPUT_SETS),
            (par.node_inflow, 'node_inflow__dt'),
            # Per-period years_represented — used by plot rules 'y' and 'z' to convert
            # annualized outputs to horizon totals or years-weighted averages.
            (par.years_represented_d.under("param", "years_represented"), 'years_represented__d'),
            (period_share_of_year_d(par, s), 'period_share_of_year__d')]


def period_share_of_year_d(par, s) -> ResultTable:
    """Per realised period, the share of a year it covers: the ``complete_period_share_of_year`` the annualised
    (``_d``) tables were divided by — that of the solves that realise its dispatch (``drop_levels._reduce_share_per_period``),
    filtered to ``s.d_realized_period``."""
    realized = pl.col("period").is_in(s.d_realized_period["period"].to_list())
    return par.complete_period_share_of_year.where(rows=realized).under("param", "period_share_of_year")
