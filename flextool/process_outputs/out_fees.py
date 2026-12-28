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

import pandas as pd
import polars as pl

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


def _wide(frame: pd.DataFrame, index: list[str], columns: "list[str]" = _COLUMNS) -> pd.DataFrame:
    """``frame`` (index columns, the entity columns of ``columns``, deviation, cost and, for the profiles, the reserve's part
    of both, empty where the fee counts no reserve) as index × ``columns`` (the last one ``quantity``), the column entities in
    first-appearance order."""
    keys = columns[:-1]
    reserve = [q for q in _RESERVE_PART if q in frame.columns]
    long = frame.melt(id_vars=[*index, *keys], value_vars=["deviation", "cost", *reserve],
                      var_name="quantity", value_name="value")
    wide = long.pivot_table(index=index, columns=columns, values="value", aggfunc="sum", sort=False)
    order = (frame[keys].drop_duplicates()
             .merge(pd.DataFrame({"quantity": ["deviation", "cost", *reserve]}), how="cross"))
    if reserve:
        with_reserve = frame.loc[frame[reserve[0]].notna(), keys].drop_duplicates().assign(__reserve=True)
        order = order.merge(with_reserve, on=keys, how="left")
        order = order[~order["quantity"].isin(reserve) | order["__reserve"].notna()]
    return wide.reindex(columns=pd.MultiIndex.from_frame(order[columns]))


def _annual_steps(dt: pd.DataFrame, par) -> pd.DataFrame:
    """A step table ``dt`` (deviation per step, cost in the step) per period and year: deviation · step_duration ·
    timestep_weight and the cost summed over the period's steps, over the period share."""
    weights = (par.step_duration.reindex(dt.index) * par.timestep_weight.reindex(dt.index))
    quantity = dt.columns.get_level_values("quantity")
    annual = dt.copy()
    level = quantity.isin(["deviation", _RESERVE_PART[0]])
    annual.loc[:, level] = dt.loc[:, level].mul(weights, axis=0)
    annual = annual.groupby(level="period", sort=False).sum(min_count=1)
    return annual.div(par.complete_period_share_of_year.reindex(annual.index), axis=0)


def _per_period(parts: list[pd.DataFrame]) -> pd.DataFrame:
    d = pd.concat(parts, axis=1)
    d = d.T.groupby(level=list(range(d.columns.nlevels)), sort=False).sum(min_count=1).T
    d.index.name = "period"
    return d


def constraint_fees(par, s, v, r, debug):
    """``constraint_fee_dt_cstp`` and ``constraint_fee_d_cstp`` (module docstring); none without a fee."""
    results = []
    step = _rows(v, "step")
    period = _rows(v, "period")
    parts_d = []
    if step is not None:
        frame = (step.select(pl.col("entity").alias("constraint"), "side", "tier", "period", "time", "deviation",
                             "cost").to_pandas())
        dt = _wide(frame, ["period", "time"]).reindex(s.dt_realize_dispatch)
        results.append((dt, "constraint_fee_dt_cstp"))
        parts_d.append(_annual_steps(dt, par))
    if period is not None:
        frame = (period.select(pl.col("entity").alias("constraint"), "side", "tier", "period", "deviation",
                               "cost").to_pandas())
        parts_d.append(_wide(frame, ["period"]))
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
    frame = (step.select(parts.list.get(0).alias("entity"), parts.list.get(1).alias("node"),
                         parts.list.get(2).alias("profile"), "side", "tier", "period", "time", "deviation", "cost",
                         pl.col("reserve").alias(_RESERVE_PART[0]),
                         (pl.when(pl.col("deviation") == 0.0).then(pl.col("reserve"))
                          .otherwise(pl.col("cost") * pl.col("reserve") / pl.col("deviation"))).alias(_RESERVE_PART[1]))
             .to_pandas())
    dt = _wide(frame, ["period", "time"], _PROFILE_COLUMNS).reindex(s.dt_realize_dispatch)
    d = _annual_steps(dt, par)
    d.index.name = "period"
    return [(dt, "profile_fee_dt_eefstp"), (d, "profile_fee_d_eefstp")]


def flowgroup_fees(par, s, v, r, debug):
    """``flowGroup_fee_dt_glstp`` and ``flowGroup_fee_d_glstp`` (module docstring); none without a fee."""
    results = []
    parts_d = []
    step = _rows(v, "step", "instant flow")
    if step is not None:
        frame = (step.select(pl.col("entity").alias("flowGroup"), pl.lit("instant").alias("limit"), "side", "tier",
                             "period", "time", "deviation", "cost").to_pandas())
        dt = _wide(frame, ["period", "time"], _FLOWGROUP_COLUMNS).reindex(s.dt_realize_dispatch)
        results.append((dt, "flowGroup_fee_dt_glstp"))
        parts_d.append(_annual_steps(dt, par))
    settled = _rows(v, "settled", "cumulative flow")
    if settled is not None:
        frame = (settled.select(pl.col("entity").alias("flowGroup"), pl.lit("cumulative").alias("limit"), "side",
                                "tier", "period", "deviation", "cost").to_pandas())
        wide = _wide(frame, ["period"], _FLOWGROUP_COLUMNS)
        parts_d.append(wide.div(par.complete_period_share_of_year.reindex(wide.index), axis=0))
    if parts_d:
        results.append((_per_period(parts_d), "flowGroup_fee_d_glstp"))
    return results


def _annual_settled(frame: pd.DataFrame, family: str, par) -> pd.DataFrame:
    """A settled table (index period) per year: a cumulative CO2 cap's rows (represented tonnes over the period's
    years) over years_represented, the other families' (the amount over the realized part of the period) over the
    period share."""
    if family == CO2_CUMULATIVE_CAP:
        return frame.div(par.years_represented_d.reindex(frame.index), axis=0)
    return frame.div(par.complete_period_share_of_year.reindex(frame.index), axis=0)


def co2_fees(par, s, v, r, debug):
    """``group_fee_d_glstp`` (module docstring); none without a fee."""
    parts = []
    for family, limit in ((CO2_ANNUAL_CAP, "annual"), (CO2_CUMULATIVE_CAP, "cumulative")):
        settled = _rows(v, "settled", family)
        if settled is None:
            continue
        frame = (settled.select(pl.col("entity").alias("group"), pl.lit(limit).alias("limit"), "side", "tier",
                                "period", "deviation", "cost").to_pandas())
        parts.append(_annual_settled(_wide(frame, ["period"], _GROUP_COLUMNS), family, par))
    return [(_per_period(parts), "group_fee_d_glstp")] if parts else []


def fee_cost_lines(v, par, dt_index: pd.MultiIndex, period_index: "pd.Index | None" = None
                   ) -> "tuple[dict[str, pd.Series], dict[str, pd.Series]]":
    """``(per step, per period)`` fee cost lines of the run, ``{line: Series}`` with only the lines the run has
    (:data:`STEP_LINES`, :data:`PERIOD_LINES`): a step line's cost summed per (period, time) on ``dt_index`` (CUR in
    the step), a period line's cost per period on ``period_index`` (CUR per year: a period row's own, a settled
    row's over its realized hours / the period share; all the periods with a row when None)."""
    per_step: dict[str, pd.Series] = {}
    per_period: dict[str, pd.Series] = {}
    for line, (family, level) in STEP_LINES.items():
        rows = _rows(v, level, family)
        if rows is not None:
            frame = rows.group_by("period", "time").agg(pl.col("cost").sum()).to_pandas()
            per_step[line] = frame.set_index(["period", "time"])["cost"].reindex(dt_index).fillna(0.0)
    for line, sources in PERIOD_LINES.items():
        costs = []
        for family, level in sources:
            rows = _rows(v, level, family)
            if rows is None:
                continue
            cost = rows.group_by("period").agg(pl.col("cost").sum()).to_pandas().set_index("period")[["cost"]]
            costs.append((_annual_settled(cost, family, par) if level == "settled" else cost)["cost"])
        if not costs:
            continue
        cost = costs[0] if len(costs) == 1 else pd.concat(costs, axis=1).sum(axis=1, min_count=1)
        per_period[line] = cost.reindex(period_index).fillna(0.0) if period_index is not None else cost
    return per_step, per_period
