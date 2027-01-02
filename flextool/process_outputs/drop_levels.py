"""The parameters, sets and variables of a run without the level of the solve: one row per step or period."""
from types import SimpleNamespace
from typing import Literal

import polars as pl

from flextool.result_table import ResultTable, one_per

# Variables: of the solves that have a row the last
_V_DROP = [
    'flow', 'ramp_up', 'ramp_down', 'reserve', 'state', 'self_discharge',
    # The stored level of blended-weight storage on its base periods' steps: an upper solve's planned periods
    # (plans_to_lower_solve_periods) and the realizing solve's; the last solve wins, as for 'state'.
    'state_rp_level',
    'online_linear', 'startup_linear', 'shutdown_linear',
    'online_integer', 'startup_integer', 'shutdown_integer',
    'q_state_up', 'q_state_down', 'q_reserve',
    'q_inertia', 'q_non_synchronous', 'q_capacity_margin',
    'invest', 'divest', 'invest_fan', 'own_integers',
    'divest_built', 'divested_built', 'divest_built_lines',
    'extend', 'extended', 'extend_lines', 'divest_fan',
    # trade (v_trade, commodity price ladder, #57) has its own reduction
    # in drop_levels: each roll realizes a part of a period's
    # purchase, so the rolls of a period add up.
    # The noise thresholds of the variable families (read_highs_solution.write_v_noise_floor): the realizing
    # solve's per step / investment period.
    'noise_floor', 'noise_floor_d',
    'dual_invest_connection', 'dual_invest_node', 'dual_invest_unit',
    'dual_maxInvest_period', 'dual_maxInvest_units', 'dual_wholeInvest', 'dual_maxCumulative',
    'dual_maxInvestGroup_period', 'dual_maxInvestGroup_cumulative',
    'angle',
    # Investment-floor (min-side) duals — keep a ('solve', 'period') index,
    # so every family drops the solve level here rather than collapsing to
    # solve-only.  ``dual_minInvest_total`` / ``dual_minInvestGroup_total``
    # moved to ``_V_SOLVE_ONLY`` below — the rows they mirror
    # (``min{,InvestGroup_}entity_total_path_{p,n}``) are now one row per
    # entity/group over the whole chain horizon (period summed out), like
    # the max-side totals, not per (entity/group, period).
    'dual_minInvest_period', 'dual_minCumulative',
    'dual_minInvestGroup_period', 'dual_minInvestGroup_cumulative',
    # dual_co2_max_annual and dual_co2_max_cumulative have their own hour-weighted
    # reduction below (Q22) -- a period that straddles several rolling windows needs an
    # average over the rolls that realize it, not "last roll wins".
]

# Variables with the solve as their only row level: they keep the row of the last one.
_V_SOLVE_ONLY = [
    'dual_maxInvest_total',
    # min{,InvestGroup_}entity_total_path_{p,n} are now one row per
    # entity/group over the chain horizon (no period axis) — see the
    # comment above.  dual_maxInvestGroup_total moves here too (same
    # chain-horizon reshape, max side).
    'dual_minInvest_total',
    'dual_maxInvestGroup_total', 'dual_minInvestGroup_total',
]

# Parameters: the last solve that has a row wins.
#
# Use this bucket for params whose per-roll values represent successive
# states of the same (entity, period) (e.g. ``entity_all_existing``,
# which is a chain-sum that gets updated as later rolls realise their
# investments — the LAST roll covering a given period carries the
# post-decision value).
_PAR_DROP = [
    'step_duration', 'timestep_weight',
    'process_availability', 'process_source_sink_varCost',
    'process_slope', 'process_section',
    # The weighted input of the multi-line piecewise_linear units and its part above the curve (W5): the
    # realizing solve's values per step.
    'process_piecewise_input_dt', 'process_piecewise_excess_dt',
    'node_self_discharge_loss', 'node_penalty_up', 'node_penalty_down',
    # The level a storage node's first step in a solve starts from (calc_storage_vre): one row per first step.
    'node_state_start',
    'node_inflow', 'commodity_price', 'group_co2_price', 'group_inertia_limit',
    # ladder_price (commodity price ladders, #57): per period, invariant across rolls that
    # touch the same period — same keep='last' bucket as commodity_price for symmetry.
    'ladder_price',
    'reserve_upDown_group_shortfall_scale', 'profile',
    # The per-solve inputs of the ramp envelope (calc_ramp_envelope): the realizing solve's values per step.
    'process_arc_cap_coef_dt', 'process_arc_online_cap_coef_dt', 'process_arc_floor_share_dt',
    'process_ramp_cap_coef_dt',
    'process_coarse_step_duration_dt', 'process_coarse_step_last_dt',
    # The invest / divest lumps come from the solve that realizes the
    # decision period only (persist_realized_slice); keep='last' ties the
    # rolls of one solve.
    # The cost lines of the investment and retirement decisions (rows (period_decision, line, period_report)) too.
    'entity_invest_lines', 'entity_divest_lines',
    # The cost lines of a MW of existing capacity: every solve computes them for its periods.
    'entity_existing_lines',
    # The reported costs' discount factors count from the start of the run,
    # so every solve holding a period gives it the same value.
    'inflation_factor_investment_yearly',
    'inflation_factor_operations_yearly',
    # The solve's own operations factor (CO2 price): only the solves that
    # realize the period's dispatch persist it, so the realizing solve's
    # value is the one kept (its rolls carry the same factor).
    'inflation_factor_operations_solve',
    'group_penalty_capacity_margin',
    # entity_pre_existing is the static baseline before any investment
    # or retirement decision (read_parameters), the same in every roll
    # and solve holding the (entity, period), so either keep choice
    # yields the same value; kept here for symmetry with
    # entity_all_existing.
    'entity_pre_existing',
    # entity_user_existing — the user's existing capacity aged over its
    # lifetime, the same in every solve (the fixed cost of existing capacity).
    'entity_user_existing',
    # NOTE: complete_period_share_of_year is not in this bucket: it is that
    # of the solves that realize the period's dispatch (_reduce_share_per_period).
]

# Parameters: the first solve that has a row wins.
#
# Use this bucket ONLY for params that are invariant across rolls (so
# either keep choice would yield the same result).  Do NOT use this
# bucket for params whose value evolves across rolls — see _PAR_DROP
# above and the comment there.
_PAR_DEDUP = [
    'years_represented_d',
    'process_startup_cost',
    'process_ramp_cost',
    'entity_fixed_cost',
    'group_penalty_inertia', 'group_penalty_non_synchronous',
]


#: Relative difference above which two dispatch solves give a period different lengths (more than the rounding of the stored tables).
_SAME_LENGTH = 1e-6


def _reduce_share_per_period(share: ResultTable, d_realized_period: pl.DataFrame) -> ResultTable:
    """``complete_period_share_of_year`` with one value per period: the length of the solves that realize its dispatch.

    It is what the yearly tables divide the sums over the realized steps by, so it has to be the length that these steps stand for.
    An investment solve stores a row for its period too, and its time says nothing about the results: a sample is shorter than the
    dispatch, a plan for more time than the run realizes is longer.  Its share counts only for a period that no solve dispatches (of
    several such solves the largest).  *d_realized_period*: the ``(solve, period)`` of the realized dispatch.

    All solves that realize a part of a period give it the same length: the rolls of one solve that of the complete solve, several
    solves the hours that they realize together (``_realized_overlap.split_period_hours``).  If they do not, no length is
    right for the sum over their steps: a ``ValueError``.  The periods stay in the order they first appear.
    """
    counted = _keep_realizing_solve_rows(share, d_realized_period)
    dispatch = counted.factors().join(d_realized_period, on=["solve", "period"], how="semi", maintain_order="left")
    for (period,), of in dispatch.group_by("period", maintain_order=True):
        if of["value"].max() - of["value"].min() > _SAME_LENGTH * of["value"].max():
            shares = ", ".join(f"{solve}: {value:.6g}" for solve, value in of.unique("value", keep="first", maintain_order=True).select("solve", "value").iter_rows())
            raise ValueError(f"The solves that realize the dispatch of period '{period}' give it different shares of a year ({shares}), so "
                             "its yearly results have no common length. If these are results of an earlier FlexTool version, run the "
                             "scenario again; otherwise this is an error in FlexTool.")
    return counted.max_rows(["period"]).on_rows(share.rows.select("period").unique(maintain_order=True), missing="empty")


# Investment-axis variables (``period_source`` invest / invest_branches in read_highs_solution): a period's value
# comes from the solve that realizes the investment there (``d_realize_invest``), see ``_keep_realizing_solve_rows``.
# The investment duals too (item 266): the v_invest reduced costs and the per-period cap / floor duals.
_V_REALIZING_SOLVE = frozenset({
    'invest', 'divest', 'own_integers', 'q_capacity_margin',
    'divest_built', 'divested_built', 'divest_built_lines',
    'extend', 'extended', 'extend_lines',
    'dual_invest_connection', 'dual_invest_node', 'dual_invest_unit',
    'dual_maxInvest_period', 'dual_maxInvest_units', 'dual_wholeInvest', 'dual_maxCumulative', 'dual_maxInvestGroup_period',
    'dual_maxInvestGroup_cumulative',
    'dual_minInvest_period', 'dual_minCumulative', 'dual_minInvestGroup_period', 'dual_minInvestGroup_cumulative',
})


class _WithoutSolve:
    """Tables without their row level ``solve``: of several solves that have a row, the one of the *first* or the *last*.  Tables with the
    same labels of the rows (the same frame) share them afterwards too."""

    def __init__(self) -> None:
        self._known: dict[tuple[int, str], tuple[pl.DataFrame, pl.DataFrame, "pl.Series | None"]] = {}

    def __call__(self, table: ResultTable, keep: 'Literal["first", "last"]' = "last") -> ResultTable:
        if "solve" not in table.rows.columns:
            return table
        key = (id(table.rows), keep)
        if key not in self._known:                  # with the frame, whose id must stay its
            rows = table.rows.drop("solve").with_row_index("__row")
            kept = one_per(rows, rows.columns[1:], keep=keep)
            self._known[key] = (table.rows, kept.drop("__row"), None if kept.height == rows.height else kept["__row"])
        _, rows, places = self._known[key]
        return ResultTable(rows, table.columns, table.values, table.name) if places is None else table.at_rows(places, rows)


def of_last_solve(table: ResultTable) -> ResultTable:
    """*table* without its row level ``solve``; of several solves that have a row the last."""
    return _WithoutSolve()(table)


def _keep_realizing_solve_rows(table: ResultTable, realized: pl.DataFrame) -> ResultTable:
    """The rows of the solves that realize their period, for a period some solve realizes.  *realized*: the ``(solve, period)`` of the
    realized investments (``d_realize_invest``, for the investment tables) or of the realized dispatch.

    A solve writes a ``v_invest`` / ``v_divest`` / ``vq_capacity_margin`` row (and an investment dual row) for
    every period on its dispatch axis, also a 0 row for a period whose investment an earlier solve realized
    (``realized_invest_periods`` of that solve, outside its ``realized_periods``).  Of several solves the last one
    wins, which would be that later 0 row, so the rows of a period realized by some solve are cut to the
    realizing solves' rows first (their last one still wins).  A period no solve realizes keeps all its rows (as
    before).
    """
    if table.is_empty or not realized.height:
        return table
    rows = table.rows.select("solve", "period").with_row_index("__row")
    kept = pl.concat([rows.join(realized, on="period", how="anti"), rows.join(realized, on=["solve", "period"], how="semi")])
    return table if kept.height == rows.height else table.at_rows(kept["__row"].sort())


def _drop_unrealized_forecast_periods(par: SimpleNamespace, s: SimpleNamespace, v: SimpleNamespace) -> None:
    """Remove the rows of unrealized forecast-branch periods from every output input.

    A stochastic solve's forecast-branch periods (``s.forecast_period``) are never part of the
    realized timeline unless the solve realizes them (``s.d_realize_dispatch_or_invest``), yet the
    parameters, sets and dual variables of the solve carry rows for them.  Normal outputs hold realized
    rows only, so those rows go here, before any calculation, from every table of ``par`` and ``v`` with a row level ``period`` and
    every set of ``s`` with such a level.  The reports of ``v`` (long frames) are cut by the functions that read them.
    No-op for a solve without forecasts.
    """
    drop = list(set(s.forecast_period["period"]) - set(s.d_realize_dispatch_or_invest["period"]) - set(s.d_realized_period["period"]))
    if not drop:
        return
    kept = ~pl.col("period").is_in(drop)
    for namespace in (par, v):
        for attr, table in vars(namespace).items():
            if isinstance(table, ResultTable) and "period" in table.rows.columns:
                setattr(namespace, attr, table.where(rows=kept))
    for attr, members in vars(s).items():
        if attr != "forecast_period" and isinstance(members, pl.DataFrame) and "period" in members.columns:
            setattr(s, attr, members.filter(kept))


def _co2_price_weighted(dual: ResultTable, step_duration: ResultTable, dt_realize_dispatch: pl.DataFrame) -> ResultTable:
    """Hour-weighted average of ``dual_co2_max_annual`` or ``dual_co2_max_cumulative`` across rolls (Q22).

    A period that straddles several rolling windows (the roll boundary
    falls inside the period, not at its edge) gets one dual per roll that
    touches it -- each roll's own sub-LP shadow price for its own slice of
    the period.  The rule of every other roll-overlapping dual (the last
    solve wins) would report only the LAST roll's
    price and silently drop every earlier roll's realized hours. Q22
    instead weights each roll's price by the hours THAT roll keeps
    (realizes) of the period, and averages.

    Weight[solve, period] = Σ step_duration[solve, period, t] over the
    (period, t) pairs ``dt_realize_dispatch`` marks realized for that
    solve.  A roll that only sees period d as look-ahead (never commits a
    result for it) contributes zero weight and is excluded entirely.

    Deterministic / single-roll solves have exactly one (solve, period)
    row per period, so the weight cancels and this is a no-op.

    A period with zero realized weight across every roll that touches it
    shouldn't happen for a genuinely realized period: it gets the plain mean.
    """
    if dual.is_empty or "solve" not in dual.rows.columns:
        return of_last_solve(dual)
    hours = (step_duration.factors().join(dt_realize_dispatch, on=["solve", "period", "time"], how="semi", maintain_order="left")
             .group_by("solve", "period").agg(pl.col("value").sum()))
    weight = dual.rows.join(hours, on=["solve", "period"], how="left", maintain_order="left").select(
        "period", pl.col("value").fill_null(0.0))
    weight = weight.select(pl.when(pl.col("value").sum().over("period") == 0.0).then(1.0).otherwise("value")).to_series()
    return dual.average_rows(["period"], ResultTable.total(dual.rows, weight))


def _in_realized_steps(links: pl.DataFrame, steps: pl.DataFrame, *of: str) -> pl.DataFrame:
    """The *links* of the realized *steps* without their solve, one per step (and *of*): the last solve's."""
    return one_per(links.drop("solve").join(steps, on=["period", "time"], how="semi", maintain_order="left"), [*of, "period", "time"], keep="last")


def drop_levels(par: SimpleNamespace, s: SimpleNamespace, v: SimpleNamespace):
    """Strip the 'solve' level from all time-indexed variables, parameters and sets.

    Must be called before any post-processing calculations.
    Returns (par, s, v) with the solve level removed in-place.
    """
    _drop_unrealized_forecast_periods(par, s, v)
    without_solve = _WithoutSolve()
    for attr in _V_DROP:
        table = getattr(v, attr)
        if attr in _V_REALIZING_SOLVE:
            table = _keep_realizing_solve_rows(table, s.d_realize_invest)
        # For rolling scenarios, keep only last solve's value per (period, time)
        setattr(v, attr, without_solve(table))

    # trade (v_trade, commodity price ladder, #57): the ladder purchase the run realized per period.  Each solve's rows are
    # already its realized part (``VariableSpec.realized_part``: the purchase over its steps of the period × the part of it that
    # its realized steps draw), so the rolls that each realize a part of a period add up and a solve that realizes none of the
    # period (a look-ahead, the upper solve of a nested one) adds 0.
    v.trade = v.trade.sum_rows(["period"])

    # dual_co2_max_annual, dual_co2_max_cumulative (Q22): hour-weighted average across rolls instead
    # of the last one's value -- see _co2_price_weighted.
    # par.step_duration / s.dt_realize_dispatch still have their solves here
    # (their own drops happen further down).
    for attr in ('dual_co2_max_annual', 'dual_co2_max_cumulative'):
        setattr(v, attr, _co2_price_weighted(getattr(v, attr), par.step_duration, s.dt_realize_dispatch))

    # One row per solve and no period (``dual_maxInvest_total`` became so when its reader
    # arity was fixed, ``dual_minInvest_total`` since they became one row per entity): the last solve's.
    for attr in _V_SOLVE_ONLY:
        table = getattr(v, attr)
        setattr(v, attr, table.at_rows([table.rows.height - 1] if table.rows.height else []))

    for attr in _PAR_DROP:
        setattr(par, attr, without_solve(getattr(par, attr)))
    for attr in _PAR_DEDUP:
        setattr(par, attr, without_solve(getattr(par, attr), "first"))

    # process_ramp_limit (solve, period): the ramp speeds of each solve's ramp-limit sets; the solve level stays (the
    # ramp envelope reads the row of the solve that realized each step, s.solve_period_time), the rows of a solve
    # that several rolls persist for one period are one.
    limit = par.process_ramp_limit.rows.with_row_index("__row")
    par.process_ramp_limit = par.process_ramp_limit.at_rows(one_per(limit, ["solve", "period"], keep="last")["__row"])

    # process_node_startup_energy is the same in every solve that has it; a solve whose reduce_unit_detail_method
    # left out the start-ups has no value (empty): the first value per period and (process, node).
    par.process_node_startup_energy = par.process_node_startup_energy.first_rows(["period"])

    # The length of each period is that of the solves that realize its dispatch (s.d_realized_period still has its solves here).
    par.complete_period_share_of_year = _reduce_share_per_period(par.complete_period_share_of_year, s.d_realized_period)

    # (solve, period) of the realized dispatch and of the realized investments, for the solve label of the tables (#210).
    s.solve_period = s.d_realized_period
    s.solve_invest_period = s.d_realize_invest
    # Save per-timestep solve mapping before dropping (for correct re-join in CSV output)
    # For rolling scenarios, keep only the last solve's mapping per (period, time)
    s.solve_period_time = one_per(s.dt_realize_dispatch, ["period", "time"], keep="last")
    for attr in ("period__time_first", "period_first_of_solve", "period_in_use", "d_realize_dispatch_or_invest", "d_realize_invest", "d_realized_period",
                 "dt_realize_dispatch",
                 # The period labels of the stochastic fans (the investment costs inside a fan are reported at its labels).
                 "fan_label_period",
                 "ed_invest", "ed_divest", "edd_invest_commission", "edd_invest_in_construction"):
        setattr(s, attr, getattr(s, attr).drop("solve").unique(maintain_order=True))
    # For rolling scenarios, the links have overlapping timesteps from different solves.
    # Filter to only realized (period, time) pairs, keeping the last solve's mapping.
    for attr in ("dtt", "ramp_link", "ramp_carry", "dtttdt"):
        setattr(s, attr, _in_realized_steps(getattr(s, attr), s.dt_realize_dispatch))
    # node_state_prev (node, period, time, period_prev, time_prev): the step whose state each storage step starts
    # from in the storage balance; the realized steps, the last solve's link per (node, period, time).
    s.node_state_prev = _in_realized_steps(s.node_state_prev, s.dt_realize_dispatch, "node")
    for attr in ("ed_invest", "ed_divest"):
        setattr(s, attr, getattr(s, attr).join(s.d_realize_invest, on="period", how="semi", maintain_order="left"))
    # Lead-time sets are keyed by the realized investment DECISION
    # (period_invest); the period the capacity comes online or is in
    # construction may be a look-ahead period of the deciding solve.  A
    # recourse fan decides at its branch periods; its branch-weighted
    # investment is at the label (``v.invest_fan``), so the labels that hold
    # one are decisions too.
    decided = pl.concat([s.d_realize_invest, v.invest_fan.rows.select("period")]).rename({"period": "period_invest"})
    for attr in ("edd_invest_commission", "edd_invest_in_construction"):
        setattr(s, attr, getattr(s, attr).join(decided, on="period_invest", how="semi", maintain_order="left"))

    return par, s, v
