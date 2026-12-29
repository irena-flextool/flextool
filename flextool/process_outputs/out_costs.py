"""The cost tables of the run, the same by entity, and its CO2."""
from __future__ import annotations

from dataclasses import replace

import polars as pl

from flextool.process_outputs._annualize import periods_of
from flextool.process_outputs.out_fees import fee_cost_lines
from flextool.process_outputs.out_market import fix_slack_cost_lines, fix_slack_process_costs
from flextool.process_outputs.out_storage import by_storage, storage_flows
from flextool.result_table import ResultTable

#: The cost tables are in millions of the currency.
_MILLIONS = 1e-6


def shown_lines(lines: ResultTable) -> list[str]:
    """The cost lines of *lines* (columns: the lines of a cost table, or of the text summary by cause) a table
    shows, in their order: every line, the two pre-existing ones only where they are not 0 (the objective constants
    of existing capacity, as *fixed cost pre-existing*)."""
    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool` must not.
    from flextool.engine.preprocess.params._cost_lines import PRE_EXISTING_LINES

    used = lines.filled(0.0).without_zero_columns().columns["category"].to_list()
    return [line for line in lines.columns["category"] if line not in PRE_EXISTING_LINES or line in used]


def _side_by_side(tables: dict[str, ResultTable], rows: pl.DataFrame) -> ResultTable:
    """The totals *tables* as the categories of a cost table on *rows*; a row that one of them lacks is empty there."""
    named = [table.on_rows(rows, missing="empty").under("category", name) for name, table in tables.items()]
    return named[0].beside(*named[1:])


def _with(table: ResultTable, factor: ResultTable, calculate) -> ResultTable:
    """*calculate* (``ResultTable.times`` or ``ratio``) of the period table *table* and the *factor* of each period, on the periods of
    both.  A period that one of them lacks (no step of it is realized; a look-ahead period) is an empty row."""
    periods = periods_of(table, factor)
    return calculate(table.on_rows(periods, missing="empty"), factor.on_rows(periods, missing="empty"))


def _a_year(costs_dt: ResultTable, par) -> ResultTable:
    """Costs per step (their step weights in them) as M CUR a year per period."""
    return _with(costs_dt.sum_rows(["period"]), par.complete_period_share_of_year, ResultTable.ratio).scaled(_MILLIONS)


def generic(par, s, v, r, debug):
    if debug:
        factors = {"operations discount factor": par.inflation_factor_operations_yearly, "investments discount factor": par.inflation_factor_investment_yearly}
        periods = periods_of(*factors.values())
        named = [table.on_rows(periods, missing="empty").under("param", name) for name, table in factors.items()]
        return [(named[0].beside(named[1]), "discountFactors_d_p"), (par.entity_annuity, "entity_annuity_d_p")]


def _up_down(table: ResultTable, level: str, direction: str) -> ResultTable:
    """The columns of *table* whose *level* is *direction*: none without a slack (``penalty_method`` off)."""
    return table.where(columns=pl.col(level) == direction)


def cost_summaries(par, s, v, r, debug):
    """Cost summaries for periods and timesteps"""
    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool` must not.
    from flextool.engine.preprocess.params._cost_lines import PRE_EXISTING_LINES

    steps = s.dt_realize_dispatch
    discount_ops, discount_inv = par.inflation_factor_operations_yearly, par.inflation_factor_investment_yearly
    slack, reserve = r.costPenalty_node_state_upDown_dt, r.costPenalty_reserve_upDown_dt

    # 1. Costs per step (not annualized).  The sales are a revenue, a negative cost, as in the objective.
    per_step = {
        "commodity_cost": r.cost_commodity_dt.sum_columns([]),
        "commodity_sales": r.sales_commodity_dt.sum_columns([]).scaled(-1.0),
        "co2": r.cost_co2_dt,
        "other operational": r.cost_process_other_operational_cost_dt.sum_columns([]),
        "starts": r.cost_startup_dt.sum_columns([]),
        "ramps": r.cost_ramp_dt.sum_columns([]),
        "upward slack penalty": _up_down(slack, "upDown", "up").sum_columns([]),
        "downward slack penalty": _up_down(slack, "upDown", "down").sum_columns([]),
        "inertia slack penalty": r.costPenalty_inertia_dt.sum_columns([]),
        "non-synchronous slack penalty": r.costPenalty_non_synchronous_dt.sum_columns([]),
        "upward reserve slack penalty": _up_down(reserve, "updown", "up").sum_columns([]),
        "downward reserve slack penalty": _up_down(reserve, "updown", "down").sum_columns([]),
        # The last-resort slacks of the fixes of a market design's stages (out_market): a line only in a run that used one.
        **fix_slack_cost_lines(v, steps),
        # The compliance fees (out_fees): a line only in a run with a fee, so the tables of the other runs keep their
        # columns.  Not slack penalties: their own lines.
        **fee_cost_lines(v, par, steps)[0]}
    costs_dt = _side_by_side(per_step, steps)

    # 2. Per period: a year, and discounted.  The operations factor sums (1+r)^y over the years the period represents, so the
    # discounted cost is over those years: years_represented has no part here.
    operation_annual = _a_year(costs_dt, par)
    operation_discounted = _with(operation_annual, discount_ops, ResultTable.times)

    # 3. The investment-type and fixed costs, discounted from the start of the run, each in the period its event is reported in.  In
    # every period of the run: the fixed cost of existing capacity is there also in one no solve realizes, the last solve's
    # look-ahead, which the fixed-cost lumps of new capacity cover too.
    lines = r.costLines_d
    periods = periods_of(s.d_realize_invest, s.d_realized_period, par.complete_period_share_of_year, r.costFixedPreExisting_d, lines)
    shown = shown_lines(lines)
    by_line = {line: lines.where(columns=pl.col("category") == line).sum_columns([]) for line in shown}
    fees = {line: cost.times(discount_ops, missing="empty") for line, cost in fee_cost_lines(v, par, steps, periods)[1].items()}
    # The two pre-existing lines are objective constants, as the fixed cost pre-existing.
    decided = {**{line: by_line[line] for line in shown if line not in PRE_EXISTING_LINES},
               "fixed cost pre-existing": r.costFixedPreExisting_d,
               **{line: by_line[line] for line in shown if line in PRE_EXISTING_LINES},
               "fixed cost invested": r.costFixedInvested_d,
               "fixed cost reduction of divestments": r.costFixedDivested_d,
               "capacity margin penalty": r.costPenalty_capacity_margin_d, **fees}
    investment = _side_by_side(decided, periods).scaled(_MILLIONS).filled(0.0)
    # A year: every category is the discounted cost divided by the period's discount factor (investment for the
    # cost lines, operations for the others): an event spread evenly over the period's years, a fixed cost its
    # yearly amount.
    of_event = pl.col("category").is_in(shown)
    annual = [part.ratio(factor.on_rows(periods, missing="empty")) for part, factor in
              ((investment.where(columns=of_event), discount_inv), (investment.where(columns=~of_event), discount_ops))]
    annual = annual[0].beside(annual[1]).pick(investment.columns).filled(0.0)

    # 4. Investment and operation side by side.  A year of the operation is empty in a period without dispatch.
    annualized = annual.beside(operation_annual.on_rows(periods, missing="empty"))
    all_periods = periods_of(investment, operation_discounted)
    discounted = investment.on_rows(all_periods, missing=0).beside(operation_discounted.on_rows(all_periods, missing=0)).filled(0.0)
    return [(costs_dt, "costs_dt_p"), (annualized, "annualized_costs_d_p"), (discounted, "costs_discounted_d_p"),
            (discounted.column_sums(), "costs_discounted_p_")]


def _lines_by_entity(lines: pl.DataFrame, entities: list[str], level: str) -> "ResultTable | None":
    """The cost lines *lines* (``[period, entity, line, value]``, CUR) of *entities*: rows (period, *level*) of the pairs that have one,
    columns the lines of a cost table, the salvage causes as one line; None without one."""
    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool` must not.
    from flextool.engine.preprocess.params._cost_lines import SALVAGE, SALVAGE_CAUSES, TABLE_LINES

    own = lines.filter(pl.col("entity").is_in(entities)) if lines.height else lines
    if not own.height:
        return None
    own = (own.with_columns(category=pl.col("line").replace(dict.fromkeys(SALVAGE_CAUSES, SALVAGE))).rename({"entity": level})
           .group_by("period", level, "category", maintain_order=True).agg(pl.col("value").sum()))
    return ResultTable.from_long(own, rows=["period", level], columns=["category"], all_columns=pl.DataFrame({"category": TABLE_LINES}),
                                 outside="skip").filled(0.0)


def cost_breakdown_by_entity(par, s, v, r, debug):
    """Per-entity cost break-down at the PERIOD level (unit / connection / node / storage / group).

    Purely additive over the existing per-entity intermediates in
    ``calc_costs.py`` / ``calc_slacks.py``.  Each table mirrors ``cost_summaries`` arithmetic
    EXACTLY, only collapsed per-entity instead of system-wide, so summing a
    per-entity table over its entities reconciles against the system summary
    (``annualized_costs_d_p`` / ``costs_discounted_d_p``); the compliance fees
    are the exception (their own per-constraint / per-group tables).  Ten tables: unit,
    connection (each with its market fix slack penalties), node (its balance slack penalties), storage (its
    state node's other costs, under the storage's name), group (its reserve, inertia, non-synchronous and
    capacity margin penalties) — in annualized (M CUR/a) and discounted (M CUR) flavours.

    Rows (period, entity), the entity level named
    'unit'/'connection'/'node'/'storage'/'group', for the entities that have a cost of any category in the period, 0 where they have none of
    another; columns = the categories.

    Fuel/commodity cost is attributed to the consuming process; multi-group
    CO2 cost is the sum over every priced group a process touches (matching the
    LP objective).
    """
    discount_ops, discount_inv = par.inflation_factor_operations_yearly, par.inflation_factor_investment_yearly
    slack, reserve = r.costPenalty_node_state_upDown_dt, r.costPenalty_reserve_upDown_dt
    # Costs per step; the sales negative, as in the cost tables of the run.
    of_processes = {"commodity_cost": r.cost_commodity_process_dt, "commodity_sales": r.sales_commodity_process_dt.scaled(-1.0),
                    "co2": r.cost_process_co2_dt, "other operational": r.cost_process_other_operational_cost_dt, "starts": r.cost_startup_dt,
                    "ramps": r.cost_ramp_dt,
                    # The last-resort slacks of the market stages' fixes, by the process whose fix the slack broke (out_market).
                    **fix_slack_process_costs(v, s.dt_realize_dispatch)}
    # The slack penalties of every balance node, not of the storage nodes only.
    of_nodes = {"upward slack penalty": _up_down(slack, "upDown", "up"), "downward slack penalty": _up_down(slack, "upDown", "down")}
    # A group's reserve slacks summed over its reserves; its capacity margin penalty is per period and discounted already.
    of_groups = {"inertia slack penalty": r.costPenalty_inertia_dt, "non-synchronous slack penalty": r.costPenalty_non_synchronous_dt,
                 "upward reserve slack penalty": _up_down(reserve, "updown", "up").sum_columns(["node_group"]),
                 "downward reserve slack penalty": _up_down(reserve, "updown", "down").sum_columns(["node_group"])}
    fixed = {"fixed cost pre-existing": r.cost_entity_fixed_pre_existing, "fixed cost invested": r.cost_entity_fixed_invested,
             "fixed cost reduction of divestments": r.cost_entity_fixed_divested}

    # The node table holds the node-balance slack penalties only; the costs of a storage (its state node's
    # investment, retirement and fixed-cost lines) are in the storage table, under the storage's name.
    # A built-in storage's internal connection (its flow part) reports in the storage table, summed with
    # its state node in each line.
    internal = storage_flows(s)["process"].to_list()
    connections = s.process_connection.filter(~pl.col("process").is_in(internal))["process"].to_list()
    specs = (("unit", s.process_unit["process"].to_list(), of_processes, fixed), ("connection", connections, of_processes, fixed),
             ("node", None, of_nodes, {}), ("storage", [*s.node_state["node"], *internal], of_processes, fixed),
             ("group", None, of_groups, {"capacity margin penalty": r.costPenalty_capacity_margin_dg}))
    results = []
    for kind, entities, operation, discounted in specs:
        def own(tables: dict[str, ResultTable]) -> dict[str, ResultTable]:
            """*tables* by the entities of the class; one without any of them has no column in the cost table."""
            named = {category: table.with_levels(**{kind: pl.nth(0)}) for category, table in tables.items() if table.columns.height}
            if entities is not None:
                named = {category: table.where(columns=pl.col(kind).is_in(entities)) for category, table in named.items()}
            return {category: table for category, table in named.items() if table.columns.height}

        operation = {category: _a_year(table, par) for category, table in own(operation).items()}
        discounted = {category: table.scaled(_MILLIONS) for category, table in own(discounted).items()}
        lines = None if entities is None else _lines_by_entity(r.cost_lines, entities, kind)
        for flavour in ("annualized", "discounted"):
            # Each value of the discounted costs without its discount factor is a year's: the investment factor for the cost
            # lines, the operations factor for the fixed costs and the capacity margin penalty.
            year = flavour == "annualized"
            pieces = {category: (table if year else _with(table, discount_ops, ResultTable.times)).stacked(kind) for category, table in operation.items()}
            if lines is not None:
                shown = lines.pick(pl.DataFrame({"category": shown_lines(lines)})).scaled(_MILLIONS)
                shown = shown.ratio(discount_inv, missing="empty") if year else shown
                pieces |= {category: shown.where(columns=pl.col("category") == category).sum_columns([]) for category in shown.columns["category"]}
            pieces |= {category: (_with(table, discount_ops, ResultTable.ratio) if year else table).stacked(kind) for category, table in discounted.items()}
            if not pieces:
                continue
            pairs = pl.concat([piece.rows for piece in pieces.values()]).unique().sort("period", kind)
            table = _side_by_side(pieces, pairs).filled(0.0)
            if kind == "storage":
                table = by_storage(table, s, "storage").sum_rows(["period", "storage"])
                table = table.at_rows(table.rows.select(pl.arg_sort_by("period", "storage")).to_series())
            results.append((table, f"cost_{kind}_{flavour}_d_ec"))
    return results


def realized_leaf_periods(s) -> dict[str, list[str]]:
    """``{leaf: realized periods on that scenario path}`` for the per-path CO2 reports.

    ``s.d_leaf`` maps each period of a stochastic solve to the scenario
    path(s) holding it (a pre-reveal trunk period is on every path).  Only
    realized periods reach the outputs, so the map is cut to
    ``s.d_realized_period`` first: forecast-branch periods never count.
    Paths left with the same realized periods are one timeline and collapse
    into one entry; the result has more than one entry only when realized
    periods genuinely differ between paths.  Empty when there is no tree.
    """
    paths = (s.d_leaf.join(s.d_realized_period, on="period", how="semi", maintain_order="left").unique(maintain_order=True)
             .group_by("leaf", maintain_order=True).agg("period")
             .with_columns(__same=pl.col("period").list.sort()).unique(subset="__same", keep="first", maintain_order=True).drop("__same"))
    return dict(paths.iter_rows())


def CO2(par, s, v, r, debug):
    """Annualized CO2 Mt for groups by period"""
    # Mt over the years each period represents, reported per scenario path when the
    # realized periods belong to more than one (see
    # :func:`realized_leaf_periods`); otherwise one "model_wide" column.
    co2_mt = r.emissions_co2_d.times(par.years_represented_d, missing="empty").scaled(_MILLIONS)
    paths = realized_leaf_periods(s)
    named = ({leaf: co2_mt.where(rows=pl.col("period").is_in(periods)) for leaf, periods in paths.items()} if len(paths) > 1
             else {"model_wide": co2_mt})
    horizon = pl.DataFrame({"param_CO2": ["CO2 [Mt]"]})
    totals = [replace(table.under("path" if len(paths) > 1 else "scope", name).column_sums(), rows=horizon).under("path" if len(paths) > 1 else "scope", name)
              for name, table in named.items()]
    return [(totals[0].beside(*totals[1:]), "CO2__"),
            # Whole-model co2 emissions by period (annualized, t/a; summed over the periods with their years represented
            # they give CO2__)
            (r.emissions_co2_d.under("scope", "model_wide"), "CO2_d"),
            # Process co2 emissions (annualized — plot rule 'y' weights by years_represented for horizon totals); 0 where empty
            (r.process_emissions_co2_d.filled(0.0), "process_co2_d_eee"),
            # Group co2 emissions (annualized): every group with node members
            (r.group_co2_d, "CO2_d_g")]
