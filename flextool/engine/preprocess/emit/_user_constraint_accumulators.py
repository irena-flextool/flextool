"""The realized flow and online terms of each ``period_total`` user constraint, counted across rolls and solves.

A roll that holds a period in part writes the constraint's row for the part of the period reached by the end of its
horizon, less what earlier rolls and solves realized (``model/core/_user_constraints._eq_user_constraints_period_total``,
the pattern of ``co2_max_period`` and the flow groups' cumulative limits).  This module measures a solve's part of that
history: per (constraint, period) over the solve's realized steps (``flex_data.realized_dispatch``)

    value = Σ_t sd·tw·X[cn,d,t],   hours = Σ_t sd·tw

with X the constraint's flow and online terms (coefficient × unitsize × flow, the reverse flow of a one-variable
two-way arc alike, coefficient × units online; ``_window_rows_handoff.constraint_values``), sd the step duration and
tw the timestep weight.  Every period the solve realizes gets a row for every period_total constraint, also without a
term there, so the hours count.  The run's realized timeline adds the solves' parts up (``TOTALS["user_constraint"]``);
a later solve reads the total realized before it under ``K.HANDOFF_CUMULATIVE_USER_CONSTRAINT``
(``FlexData.user_constraint_realized``).

``realized_dispatch`` holds no cell of a stochastic fan: only the jump is counted, and the jump of a split
realization roll under the period label.
"""
from __future__ import annotations

import polars as pl

#: The columns of the total (``_realized_timeline.TOTALS["user_constraint"]``, ``handoff/cumulative_user_constraint``).
CARRIER_COLUMNS = ("constraint", "period", "value", "hours")


def _utf8(param) -> "pl.DataFrame | None":
    if param is None:
        return None
    frame = param.frame.collect() if isinstance(param.frame, pl.LazyFrame) else param.frame
    return frame.with_columns(pl.col(c).cast(pl.Utf8) for c, t in frame.schema.items() if c != "value")


def user_constraint_realized_increment(flex_data, sol) -> "pl.DataFrame | None":
    """The terms the solve realized of each period_total constraint, columns :data:`CARRIER_COLUMNS` per (constraint,
    period), sorted: its part of the run's realized total; None without such a constraint or a realized step."""
    from flextool.engine.model._window_rows_handoff import constraint_values

    pt = getattr(flex_data, "constraint_period_total", None)
    realized = getattr(flex_data, "realized_dispatch", None)
    sd = _utf8(getattr(flex_data, "p_step_duration", None))
    if pt is None or pt.height == 0 or sol is None or realized is None or realized.height == 0 or sd is None:
        return None
    cns = sorted(pt.get_column("cn").cast(pl.Utf8).unique().to_list())
    steps = realized.select(pl.col(realized.columns[0]).cast(pl.Utf8).alias("d"),
                            pl.col(realized.columns[1]).cast(pl.Utf8).alias("t")).unique()
    weight = sd.join(steps, on=["d", "t"], how="semi").select("d", "t", sd=pl.col("value").cast(pl.Float64))
    tw = _utf8(getattr(flex_data, "p_timestep_weight", None))
    weight = (weight.join(tw.select("d", "t", tw=pl.col("value").cast(pl.Float64)), on=["d", "t"], how="left")
              if tw is not None else weight.with_columns(tw=pl.lit(1.0)))
    weight = weight.select("d", "t", w=pl.col("sd") * pl.col("tw").fill_null(1.0))
    if weight.height == 0:
        return None
    hours = weight.sort("d", "t").group_by("d", maintain_order=True).agg(pl.col("w").sum().alias("hours"))
    out = pl.DataFrame({"cn": cns}, schema={"cn": pl.Utf8}).join(hours, how="cross")
    terms = constraint_values(flex_data, sol, cns, steps)
    if terms.height > 0:
        value = (terms.join(weight, on=["d", "t"], how="inner")
                 .sort("cn", "d", "t")  # fixed summation order
                 .group_by("cn", "d", maintain_order=True)
                 .agg((pl.col("value") * pl.col("w")).sum().alias("value")))
        out = out.join(value, on=["cn", "d"], how="left")
    else:
        out = out.with_columns(value=pl.lit(None, dtype=pl.Float64))
    return (out.select(constraint="cn", period="d", value=pl.col("value").fill_null(0.0), hours="hours")
            .sort("constraint", "period"))


def load_user_constraint_carry(provider) -> "pl.DataFrame | None":
    """``FlexData.user_constraint_realized``: the ``cumulative_user_constraint`` total the solve reads, as
    ``[cn, d, value, hours]`` (Float64 values); None without one (nothing realized yet, or no period_total
    constraint)."""
    if provider is None:
        return None
    from flextool.engine.input._axis_enums import rename_to_axis
    from flextool.engine.preprocess import _provider_keys as K
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    raw = read_handoff_frame(provider, K.HANDOFF_CUMULATIVE_USER_CONSTRAINT)
    if raw is None or raw.height == 0:
        return None
    return (raw.pipe(rename_to_axis, {"constraint": "cn", "period": "d"})
            .select("cn", "d", *(pl.col(c).cast(pl.Float64, strict=False) for c in ("value", "hours"))))


__all__ = ["CARRIER_COLUMNS", "load_user_constraint_carry", "user_constraint_realized_increment"]
