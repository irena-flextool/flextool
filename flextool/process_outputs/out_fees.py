"""The compliance fees of the priced limits (``engine.output._priced_limits_report``): result tables and cost lines.

The report rows (``v.priced_limits``, realized rows of every solve) give, per limit row, side and tier, the
deviation, the fee and its cost.  This module writes the fee tables and the costs the cost tables add:

* ``constraint_fee_dt_cstp`` (period, time) × (constraint, side, tier, quantity): ``deviation`` (the constraint's
  unit) and ``cost`` (CUR in the step: deviation · fee · step_duration · timestep_weight) of the rows per time step;
* ``constraint_fee_d_cstp`` period × (constraint, side, tier, quantity): ``deviation`` (a row per time step: per
  year, Σ_t deviation · step_duration · timestep_weight / period share; a period row its own deviation) and ``cost``
  (CUR per year, likewise);
* ``flowGroup_fee_dt_glstp`` (period, time) × (flowGroup, limit, side, tier, quantity): the instant-flow rows,
  ``deviation`` [MW] and ``cost`` (CUR in the step);
* ``flowGroup_fee_d_glstp`` period × (flowGroup, limit, side, tier, quantity), per year: ``deviation`` [MWh/a] (the
  instant-flow rows Σ_t deviation · step_duration · timestep_weight / period share; the cumulative-flow rows the
  settled violation of the period over its realized hours / period share) and ``cost`` [CUR/a], likewise;
* ``profile_fee_dt_eefstp`` / ``profile_fee_d_eefstp``: the same for the profiles, with the columns (entity, node,
  profile, side, tier, quantity): the unit, connection or storage, the node of the profiled flow (a storage state:
  its node) and the profile; ``deviation`` in MW (MWh of storage level on a state profile), per year Σ_t deviation ·
  step_duration · weight / period share (MWh/a; MWh·h/a on a state).  Where the fee also counts the reserve of the flow, two
  more quantities, ``reserve_deviation`` and ``reserve_cost``: the parts of the two that are reserve beyond the profile;
* ``group_fee_d_glstp`` period × (group, limit, side, tier, quantity), per year: the CO2 caps' settled excess
  ``deviation`` [t/a] (``annual``: the excess over the realized part of the period / period share; ``cumulative``: the
  excess over the horizon spread over the realized periods by their represented years, / years_represented) and
  ``cost`` [CUR/a], likewise.

Cost lines (:func:`fee_cost_lines`), each only in a run that has its fee: per step ``user constraint fee``,
``instant flow fee`` and ``profile fee`` (``costs_dt_p``, then annualised and discounted like the other operating
costs), per period ``user constraint period fee`` (a year's cost), ``cumulative flow fee`` (the settled fee of the
period, annualised by the period share like an operating cost) and ``CO2 fee`` (the settled fees of the CO2 caps:
an annual cap's annualised by the period share, a cumulative cap's by years_represented), discounted with the operations
factor.
"""
from __future__ import annotations

import polars as pl

from flextool.process_outputs._annualize import periods_of
from flextool.result_table import ResultTable

#: The cost line of the fees of the user constraints' rows per time step / per period.
STEP_LINE = "user constraint fee"
PERIOD_LINE = "user constraint period fee"
#: The cost lines of the flow groups' fees on the instant-flow rows (per step) and the settled cumulative flow.
INSTANT_FLOW_LINE = "instant flow fee"
CUMULATIVE_FLOW_LINE = "cumulative flow fee"
#: The cost line of the fees of the profiles (rows per time step).
PROFILE_LINE = "profile fee"
#: The cost line of the settled fees of the CO2 caps (both families) and their report families
#: (``engine.output._co2_fee_settlement``; this module does not import the engine).
CO2_LINE = "CO2 fee"
CO2_ANNUAL_CAP = "annual CO2 cap"
CO2_CUMULATIVE_CAP = "cumulative CO2 cap"
#: ``line -> (family, level)`` of the per-step cost lines and ``line -> ((family, level), ...)`` of the per-period
#: ones (report rows ``family`` / ``level``).
STEP_LINES: dict[str, tuple[str, str]] = {STEP_LINE: ("user constraint", "step"),
                                          INSTANT_FLOW_LINE: ("instant flow", "step"),
                                          PROFILE_LINE: ("profile", "step")}
PERIOD_LINES: dict[str, tuple[tuple[str, str], ...]] = {
    PERIOD_LINE: (("user constraint", "period"),),
    CUMULATIVE_FLOW_LINE: (("cumulative flow", "settled"),),
    CO2_LINE: ((CO2_ANNUAL_CAP, "settled"), (CO2_CUMULATIVE_CAP, "settled")),
}
_FAMILY = "user constraint"
_PROFILE_FAMILY = "profile"
_COLUMNS = ["constraint", "side", "tier", "quantity"]
#: The flow groups' families and their ``limit`` column level.
_FLOWGROUP_LIMIT = {"instant flow": "instant", "cumulative flow": "cumulative"}
_FLOWGROUP_COLUMNS = ["flowGroup", "limit", "side", "tier", "quantity"]
_PROFILE_COLUMNS = ["entity", "node", "profile", "side", "tier", "quantity"]
_GROUP_COLUMNS = ["group", "limit", "side", "tier", "quantity"]
#: The parts of a profile's deviation and cost that are reserve.
_RESERVE_PART = ("reserve_deviation", "reserve_cost")


def _rows(v, level: str, family: str = _FAMILY) -> "pl.DataFrame | None":
    report = getattr(v, "priced_limits", None)
    if report is None or report.height == 0:
        return None
    rows = report.filter((pl.col("family") == family) & (pl.col("level") == level))
    return rows if rows.height > 0 else None


def _table(rows: pl.DataFrame, index: list[str], columns: "list[str]" = _COLUMNS) -> ResultTable:
    """The report *rows* (index columns, the entity columns of *columns*, deviation, cost and, for the profiles, the reserve's part
    of both, empty where the fee counts no reserve) as index × *columns* (the last one ``quantity``), the column entities in
    first-appearance order.  A cell of several rows (a period's settled parts) is their sum."""
    keys = columns[:-1]
    reserve = [q for q in _RESERVE_PART if q in rows.columns]
    quantities = pl.DataFrame({"quantity": ["deviation", "cost", *reserve]})
    entities = rows.select(keys).unique(maintain_order=True).join(quantities, how="cross", maintain_order="left_right")
    if reserve:
        with_reserve = rows.filter(pl.col(reserve[0]).is_not_null()).select(keys).unique()
        without = entities.join(with_reserve, on=keys, how="anti").filter(pl.col("quantity").is_in(reserve))
        entities = entities.join(without, on=columns, how="anti", maintain_order="left")
    long = pl.concat([rows.select(*index, *keys, pl.lit(q).alias("quantity"), pl.col(q).fill_nan(None).alias("value")) for q in quantities["quantity"]])
    return ResultTable.from_long(long.group_by(*index, *columns, maintain_order=True).agg(pl.col("value").sum()), rows=index, columns=columns,
                                 all_columns=entities, outside="skip")


def _of_steps(rows: pl.DataFrame, s, columns: "list[str]" = _COLUMNS) -> ResultTable:
    """:func:`_table` on the realized steps; a step without a row is empty."""
    return _table(rows, ["period", "time"], columns).on_rows(s.dt_realize_dispatch, missing="empty")


def _annual_steps(dt: ResultTable, par) -> ResultTable:
    """A step table *dt* (deviation per step, cost in the step) per period and year: deviation · step_duration ·
    timestep_weight and the cost summed over the period's steps, over the period share.  A period without any value is empty."""
    weight = par.step_duration.times(par.timestep_weight)
    level = pl.col("quantity").is_in(["deviation", _RESERVE_PART[0]])
    weighted = dt.where(columns=level).times(weight).beside(dt.where(columns=~level)).pick(dt.columns)
    return _a_year(weighted.sum_rows(["period"], nothing="empty"), par.complete_period_share_of_year)


def _a_year(table: ResultTable, over: ResultTable) -> ResultTable:
    """*table* over the number of each period in *over*; empty in a period without one."""
    return table.ratio(over, missing="empty")


def _per_period(parts: list[ResultTable]) -> ResultTable:
    """*parts* added up on the periods of all; a cell without a value in any part is empty."""
    parts = [part.on_rows(periods_of(*parts), missing="empty") for part in parts]
    return parts[0].beside(*parts[1:]).sum_columns(parts[0].columns.columns, nothing="empty")


def constraint_fees(par, s, v, r, debug):
    """``constraint_fee_dt_cstp`` and ``constraint_fee_d_cstp`` (module docstring); none without a fee."""
    results = []
    step, period = (None if rows is None else rows.rename({"entity": "constraint"}) for rows in (_rows(v, "step"), _rows(v, "period")))
    parts_d = []
    if step is not None:
        dt = _of_steps(step.drop("reserve"), s)
        results.append((dt, "constraint_fee_dt_cstp"))
        parts_d.append(_annual_steps(dt, par))
    if period is not None:
        parts_d.append(_table(period.drop("reserve"), ["period"]))
    if parts_d:
        results.append((_per_period(parts_d), "constraint_fee_d_cstp"))
    return results


def profile_fees(par, s, v, r, debug):
    """``profile_fee_dt_eefstp`` and ``profile_fee_d_eefstp`` (module docstring); none without a fee."""
    from flextool.engine.output._priced_limits_report import ENTITY_SEPARATOR

    step = _rows(v, "step", _PROFILE_FAMILY)
    if step is None:
        return []
    parts = pl.col("entity").str.split(ENTITY_SEPARATOR)
    rows = step.select(parts.list.get(0).alias("entity"), parts.list.get(1).alias("node"),
                       parts.list.get(2).alias("profile"), "side", "tier", "period", "time", "deviation", "cost",
                       pl.col("reserve").alias(_RESERVE_PART[0]),
                       (pl.when(pl.col("deviation") == 0.0).then(pl.col("reserve"))
                        .otherwise(pl.col("cost") * pl.col("reserve") / pl.col("deviation"))).alias(_RESERVE_PART[1]))
    dt = _of_steps(rows, s, _PROFILE_COLUMNS)
    return [(dt, "profile_fee_dt_eefstp"), (_annual_steps(dt, par), "profile_fee_d_eefstp")]


def _of_limit(rows: "pl.DataFrame | None", entity: str, limit: str) -> "pl.DataFrame | None":
    """*rows* with their entity as the level *entity* and the level ``limit``."""
    return None if rows is None else rows.drop("reserve").rename({"entity": entity}).with_columns(limit=pl.lit(limit))


def flowgroup_fees(par, s, v, r, debug):
    """``flowGroup_fee_dt_glstp`` and ``flowGroup_fee_d_glstp`` (module docstring); none without a fee."""
    results = []
    parts_d = []
    step = _of_limit(_rows(v, "step", "instant flow"), "flowGroup", "instant")
    if step is not None:
        dt = _of_steps(step, s, _FLOWGROUP_COLUMNS)
        results.append((dt, "flowGroup_fee_dt_glstp"))
        parts_d.append(_annual_steps(dt, par))
    settled = _of_limit(_rows(v, "settled", "cumulative flow"), "flowGroup", "cumulative")
    if settled is not None:
        parts_d.append(_a_year(_table(settled, ["period"], _FLOWGROUP_COLUMNS), par.complete_period_share_of_year))
    if parts_d:
        results.append((_per_period(parts_d), "flowGroup_fee_d_glstp"))
    return results


def _annual_settled(table: ResultTable, family: str, par) -> ResultTable:
    """A settled table (rows period) per year: a cumulative CO2 cap's rows (represented tonnes over the period's
    years) over years_represented, the other families' (the amount over the realized part of the period) over the
    period share."""
    return _a_year(table, par.years_represented_d if family == CO2_CUMULATIVE_CAP else par.complete_period_share_of_year)


def co2_fees(par, s, v, r, debug):
    """``group_fee_d_glstp`` (module docstring); none without a fee."""
    parts = []
    for family, limit in ((CO2_ANNUAL_CAP, "annual"), (CO2_CUMULATIVE_CAP, "cumulative")):
        settled = _of_limit(_rows(v, "settled", family), "group", limit)
        if settled is not None:
            parts.append(_annual_settled(_table(settled, ["period"], _GROUP_COLUMNS), family, par))
    return [(_per_period(parts), "group_fee_d_glstp")] if parts else []


def fee_cost_lines(v, par, steps: pl.DataFrame, periods: "pl.DataFrame | None" = None) -> tuple[dict[str, ResultTable], dict[str, ResultTable]]:
    """``(per step, per period)`` fee cost lines of the run, ``{line: total}`` with only the lines the run has
    (:data:`STEP_LINES`, :data:`PERIOD_LINES`): a step line's cost summed per (period, time) on *steps* (CUR in
    the step), a period line's cost per period on *periods* (CUR per year: a period row's own, a settled
    row's over its realized hours / the period share; all the periods with a row when None).  0 where the line has no row."""
    per_step: dict[str, ResultTable] = {}
    per_period: dict[str, ResultTable] = {}
    for line, (family, level) in STEP_LINES.items():
        rows = _rows(v, level, family)
        if rows is not None:
            per_step[line] = _cost(rows, ["period", "time"]).on_rows(steps, missing=0)
    for line, sources in PERIOD_LINES.items():
        costs = []
        for family, level in sources:
            rows = _rows(v, level, family)
            if rows is not None:
                cost = _cost(rows, ["period"])
                costs.append(_annual_settled(cost, family, par) if level == "settled" else cost)
        if costs:
            cost = _per_period(costs)
            per_period[line] = cost if periods is None else cost.on_rows(periods, missing=0).filled(0.0)
    return per_step, per_period


def _cost(rows: pl.DataFrame, index: list[str]) -> ResultTable:
    """The cost of the report *rows* summed over the entities, sides and tiers."""
    cost = rows.group_by(index, maintain_order=True).agg(pl.col("cost").fill_nan(None).sum())
    return ResultTable.total(cost.select(index), cost["cost"], "fees")
