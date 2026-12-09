"""The compliance fees of the priced limits (``engine.output._priced_limits_report``): result tables and cost lines.

The report rows (``v.priced_limits``, realized rows of every solve) give, per limit row, side and tier, the
deviation, the fee and its cost.  This module writes the tables of the fees and the costs the cost tables add:

* ``constraint_fee_dt_cstp`` (period, time) × (constraint, side, tier, quantity): ``deviation`` (the constraint's
  unit) and ``cost`` (CUR in the step: deviation · fee · step_duration · timestep_weight) of the rows per time step;
* ``constraint_fee_d_cstp`` period × (constraint, side, tier, quantity): ``deviation`` (a row per time step: per
  year, Σ_t deviation · step_duration · timestep_weight / period share; a period row its own deviation) and ``cost``
  (CUR per year, likewise);
* ``profile_fee_dt_eefstp`` / ``profile_fee_d_eefstp``: the same for the profiles, with the columns (entity, node,
  profile, side, tier, quantity): the unit, connection or storage, the node of the profiled flow (a storage state:
  its node) and the profile; ``deviation`` in MW (MWh of storage level on a state profile), per year Σ_t deviation ·
  step_duration · weight / period share (MWh/a; MWh·h/a on a state).

Cost lines (:func:`fee_cost_lines`): ``user constraint fee`` and ``profile fee`` per step (``costs_dt_p``, then
annualised and discounted like the other operating costs) and ``user constraint period fee`` per period (a year's
cost, discounted with the operations factor), only in a run that has such a fee.
"""
from __future__ import annotations

import pandas as pd
import polars as pl

#: The cost line of the fees of the user constraints' rows per time step / per period.
STEP_LINE = "user constraint fee"
PERIOD_LINE = "user constraint period fee"
#: The cost line of the fees of the profiles (rows per time step).
PROFILE_LINE = "profile fee"
_FAMILY = "user constraint"
_PROFILE_FAMILY = "profile"
_COLUMNS = ["constraint", "side", "tier", "quantity"]
_PROFILE_COLUMNS = ["entity", "node", "profile", "side", "tier", "quantity"]


def _rows(v, level: str, family: str = _FAMILY) -> "pl.DataFrame | None":
    report = getattr(v, "priced_limits", None)
    if report is None or report.height == 0:
        return None
    rows = report.filter((pl.col("family") == family) & (pl.col("level") == level))
    return rows if rows.height > 0 else None


def _wide(frame: pd.DataFrame, index: list[str], columns: "list[str]" = _COLUMNS) -> pd.DataFrame:
    """``frame`` (index columns, the entity columns of ``columns``, deviation, cost) as index × ``columns`` (the
    entity columns, then quantity), the column entities in first-appearance order."""
    keys = columns[:-1]
    long = frame.melt(id_vars=[*index, *keys], value_vars=["deviation", "cost"],
                      var_name="quantity", value_name="value")
    wide = long.pivot_table(index=index, columns=columns, values="value", aggfunc="sum", sort=False)
    order = (frame[keys].drop_duplicates()
             .merge(pd.DataFrame({"quantity": ["deviation", "cost"]}), how="cross"))
    return wide.reindex(columns=pd.MultiIndex.from_frame(order[columns]))


def _annual(par, dt: pd.DataFrame) -> pd.DataFrame:
    """A step table ``dt`` per period and year: the deviation and the cost weighted by step duration and timestep
    weight (the cost is already per step), summed per period, divided by the period's share of a year."""
    weights = par.step_duration.reindex(dt.index) * par.timestep_weight.reindex(dt.index)
    quantity = dt.columns.get_level_values("quantity")
    annual = dt.copy()
    annual.loc[:, quantity == "deviation"] = dt.loc[:, quantity == "deviation"].mul(weights, axis=0)
    annual = annual.groupby(level="period", sort=False).sum(min_count=1)
    return annual.div(par.complete_period_share_of_year.reindex(annual.index), axis=0)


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
        parts_d.append(_annual(par, dt))
    if period is not None:
        frame = (period.select(pl.col("entity").alias("constraint"), "side", "tier", "period", "deviation",
                               "cost").to_pandas())
        parts_d.append(_wide(frame, ["period"]))
    if parts_d:
        d = pd.concat(parts_d, axis=1)
        d = d.T.groupby(level=list(range(d.columns.nlevels)), sort=False).sum(min_count=1).T
        d.index.name = "period"
        results.append((d, "constraint_fee_d_cstp"))
    return results


def profile_fees(par, s, v, r, debug):
    """``profile_fee_dt_eefstp`` and ``profile_fee_d_eefstp`` (module docstring); none without a fee."""
    from flextool.engine.output._priced_limits_report import ENTITY_SEPARATOR

    step = _rows(v, "step", _PROFILE_FAMILY)
    if step is None:
        return []
    parts = pl.col("entity").str.split(ENTITY_SEPARATOR)
    frame = (step.select(parts.list.get(0).alias("entity"), parts.list.get(1).alias("node"),
                         parts.list.get(2).alias("profile"), "side", "tier", "period", "time", "deviation", "cost")
             .to_pandas())
    dt = _wide(frame, ["period", "time"], _PROFILE_COLUMNS).reindex(s.dt_realize_dispatch)
    d = _annual(par, dt)
    d.index.name = "period"
    return [(dt, "profile_fee_dt_eefstp"), (d, "profile_fee_d_eefstp")]


def fee_cost_lines(v, dt_index: pd.MultiIndex, period_index: "pd.Index | None" = None, family: str = _FAMILY
                   ) -> "tuple[pd.Series | None, pd.Series | None]":
    """``(per step, per period)`` fee costs of ``family``'s rows in the run: the step rows' cost summed per (period,
    time) on ``dt_index`` (CUR in the step), the period rows' cost summed per period on ``period_index`` (CUR per
    year; all the periods with a row when None); None for a kind the run has no row of."""
    step = _rows(v, "step", family)
    period = _rows(v, "period", family)
    per_step = per_period = None
    if step is not None:
        frame = step.group_by("period", "time").agg(pl.col("cost").sum()).to_pandas()
        per_step = frame.set_index(["period", "time"])["cost"].reindex(dt_index).fillna(0.0)
    if period is not None:
        frame = period.group_by("period").agg(pl.col("cost").sum()).to_pandas()
        per_period = frame.set_index("period")["cost"]
        if period_index is not None:
            per_period = per_period.reindex(period_index).fillna(0.0)
    return per_step, per_period


def profile_cost_line(v, dt_index: pd.MultiIndex) -> "pd.Series | None":
    """The profile fees of the run per (period, time) on ``dt_index`` (CUR in the step); None without one."""
    return fee_cost_lines(v, dt_index, family=_PROFILE_FAMILY)[0]
