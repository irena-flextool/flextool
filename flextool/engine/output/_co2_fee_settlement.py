"""The settled compliance fees of the CO2 caps (``_priced_limits_report``, *Settlement*).

A CO2 cap is carried over the rolls and solves of a run (``model/core/_co2``, the realized carrier of
``emit/_co2_accumulators``); each roll's objective prices the excess projected so far, the reported fee is settled
from the realized tonnes after each solve that realizes steps:

*co2_max_period* (family ``CO2 period cap``, per group and period): R the realized tonnes of the period so far (the
carrier the next solve gets), f = H / (complete period share · 8760) the share of its hours realized so far (H: the
realized hours of earlier solves, ``cum_sim_hours``, plus this solve's realized steps; as the row's f_d_k with the
horizon cut at the realized end).  The excess over the pro-rata cap, e = max(0, R / (share · f) − cap) in tCO2/a
(the ladder's unit), is priced through the fee ladder and reported in tonnes over the realized part (scale share·f).
The last solve that realizes steps of a period wins its rows.

*co2_max_total* (family ``CO2 total cap``, per group): ΣR_rep the realized represented tonnes of the run (each period
weighted as its row weighs it), against the cap times F, the represented years reached so far over all the years
of the chain (Σ_d y_d·f*_d / Σ_d y_d): the model's ``horizon_fraction_reached`` with the horizon cut at the end of
the solve's last realized step.  f*_d = (H_before_solve + this solve's hours of d up to that step) / (complete hours
of d in this solve + hours of d earlier solves realized, for a period this solve sees without realizing a part of
it), the share the carry uses (``preprocess/_co2_carry.split_f_d_k``); the complete hours of a period that the
solves of the run split are the run's hours of it (item 1071); a period the solve does not hold was finished by an
earlier solve (1).  The excess e = max(0, ΣR_rep / F − cap) in tCO2 of the horizon (the ladder's unit), scaled by
F, is spread over the realized periods in proportion to y_d·f*_d (as the objective spreads it by years), one row per
period and tier in represented tonnes (``process_outputs`` annualises by years_represented).  Every solve that
realizes steps writes the rows of every realized period; the last one wins them all.

Under recourse the carrier holds the realized branch only, so the realized path settles; the forecasts' rows
priced in the roll objectives are guidance.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.input._constants import HOURS_PER_YEAR

#: The families of the CO2 caps' fees in the priced-limits report.
CO2_PERIOD_CAP = "CO2 period cap"
CO2_TOTAL_CAP = "CO2 total cap"


def _utf8(frame: pl.DataFrame) -> pl.DataFrame:
    frame = frame.collect() if isinstance(frame, pl.LazyFrame) else frame
    return frame.with_columns(pl.col(c).cast(pl.Utf8) for c, t in frame.schema.items() if not t.is_numeric())


def _param(param) -> "pl.DataFrame | None":
    return None if param is None else _utf8(param.frame)


def _provider_frame(provider, key: str) -> "pl.DataFrame | None":
    if provider is None or not provider.has(key):
        return None
    frame = provider.get(key)
    return None if frame is None or frame.height == 0 else _utf8(frame)


def _realized_hours(flex_data, provider) -> pl.DataFrame:
    """``[d, H]``: the realized hours of each period so far — the carried ``cum_sim_hours`` (earlier solves) plus the
    hours of this solve's realized steps (``realized_dispatch``)."""
    from flextool.engine.preprocess import _provider_keys as K
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    parts = []
    prior = read_handoff_frame(provider, K.HANDOFF_CUM_SIM_HOURS) if provider is not None else None
    if prior is not None and prior.height > 0:
        parts.append(_utf8(prior).select(d="period", H=pl.col("p_ladder_cum_sim_hours").cast(pl.Float64)))
    realized = flex_data.realized_dispatch
    steps = (_utf8(realized.select(realized.columns[0], realized.columns[1]))
             .rename({realized.columns[0]: "d", realized.columns[1]: "t"}).unique())
    duration = _param(flex_data.p_step_duration)
    parts.append(steps.join(duration, on=["d", "t"], how="inner").group_by("d").agg(pl.col("value").sum().alias("H")))
    return pl.concat(parts, how="vertical_relaxed").group_by("d").agg(pl.col("H").sum())


def _reached_hours(flex_data, provider) -> pl.DataFrame:
    """``[d, H]``: the hours of each period reached by the end of this solve's last realized step — the carried
    ``cum_sim_hours`` (earlier solves) plus this solve's steps of d up to and including that step (its own hours in
    f_d_k, cut at the realized end)."""
    from flextool.engine.preprocess import _provider_keys as K
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    parts = []
    prior = read_handoff_frame(provider, K.HANDOFF_CUM_SIM_HOURS) if provider is not None else None
    if prior is not None and prior.height > 0:
        parts.append(_utf8(prior).select(d="period", H=pl.col("p_ladder_cum_sim_hours").cast(pl.Float64)))
    from flextool.engine.preprocess._step_relations import step_position
    order = step_position(flex_data.dt).rename({"pos": "__i"})
    realized = flex_data.realized_dispatch
    steps = (_utf8(realized.select(realized.columns[0], realized.columns[1]))
             .rename({realized.columns[0]: "d", realized.columns[1]: "t"}).unique())
    last = order.join(steps, on=["d", "t"], how="semi")["__i"].max()
    if last is not None:
        own = order.filter(pl.col("__i") <= last).join(_param(flex_data.p_step_duration), on=["d", "t"], how="inner")
        parts.append(own.group_by("d").agg(pl.col("value").sum().alias("H")))
    if not parts:
        return pl.DataFrame(schema={"d": pl.Utf8, "H": pl.Float64})
    return pl.concat(parts, how="vertical_relaxed").group_by("d").agg(pl.col("H").sum())


def _carrier(flex_data, sol, *, provider, work_folder: Path) -> pl.DataFrame:
    """``[g, d, R, R_rep]``: the realized tonnes and represented tonnes of each capped group and period after this
    solve (the prior carry plus this solve's realized steps)."""
    from flextool.engine.preprocess.emit._co2_accumulators import co2_realized_increment, reweigh_split_periods
    from flextool.engine.solve._realized_timeline import add_totals, empty_total

    tonnes = _param(getattr(flex_data, "p_co2_cum_realized_tonnes", None))
    prior = None
    if tonnes is not None:
        rep = _param(getattr(flex_data, "p_co2_cum_realized_represented", None))
        prior = (tonnes.join(rep.rename({"value": "represented"}), on=["g", "d"], how="left") if rep is not None
                 else tonnes.with_columns(represented=pl.lit(None, dtype=pl.Float64)))
        prior = prior.select(group="g", period="d", value="value", represented="represented")
    own = co2_realized_increment(flex_data, sol, work_folder=work_folder, provider=provider)
    carrier = add_totals("co2", [prior, own])
    if carrier is None:
        carrier = empty_total("co2")
    elif own is not None:
        # the periods this solve only sees weigh as its co2_max_total row weighs them, when it emitted itself
        carrier = reweigh_split_periods(carrier, flex_data)
    return _utf8(carrier).select(g="group", d="period", R="value", R_rep="represented")


def _period_rows(flex_data, carrier: pl.DataFrame, hours: pl.DataFrame, complete: pl.DataFrame) -> list:
    """The settled rows of ``co2_max_period`` (module docstring) for the periods this solve realizes."""
    from flextool.engine.output._priced_limits_report import settle_ladder, settled_rows

    fee = _param(getattr(flex_data, "p_co2_fee_above_max_period", None))
    quantity = _param(getattr(flex_data, "p_co2_fee_above_max_period_quantity", None))
    cap = _param(getattr(flex_data, "p_co2_max_period", None))
    capped = getattr(flex_data, "group_d_co2_capped", None)
    if fee is None or quantity is None or cap is None or capped is None or capped.height == 0:
        return []
    share = _param(flex_data.p_period_share).select("d", share="value")
    realized = flex_data.realized_dispatch
    periods = _utf8(realized.select(realized.columns[0])).rename({realized.columns[0]: "d"}).unique()
    frame = (_utf8(capped.select("g", "d")).join(periods, on="d", how="semi")
             .join(cap.select("g", "d", cap="value"), on=["g", "d"], how="inner")
             .join(carrier.select("g", "d", "R"), on=["g", "d"], how="left")
             .join(share, on="d", how="inner").join(hours, on="d", how="inner")
             .join(complete, on="d", how="inner")
             .with_columns(pl.col("R").fill_null(0.0), f=pl.col("H") / (pl.col("complete") * HOURS_PER_YEAR))
             .filter(pl.col("f") > 0.0))
    excess = frame.select("g", "d", excess=pl.max_horizontal(
        pl.col("R") / (pl.col("share") * pl.col("f")) - pl.col("cap"), pl.lit(0.0)),
        scale=pl.col("share") * pl.col("f"))
    settled = settle_ladder(excess, ["g", "d"], fee, quantity)
    return [settled_rows(CO2_PERIOD_CAP, "g", "above", settled)] if settled.height > 0 else []


def _chain_years(provider, work_folder: Path) -> "pl.DataFrame | None":
    """``[d, y]``: the years each period of the chain represents, each calendar period once (a stochastic fan's
    members left out, as in the carry's horizon_fraction_reached); None without the years."""
    from flextool.engine.preprocess._co2_carry import _fan_members

    years = _provider_frame(provider, "solve_data/p_years_represented")
    if years is None or "p_years_represented" not in years.columns:
        return None
    members, _first = _fan_members(work_folder, provider)
    return (years.rename({"period": "d"}).filter(~pl.col("d").is_in(sorted(members)))
            .group_by("d").agg(pl.col("p_years_represented").cast(pl.Float64).sum().alias("y")))


def _total_rows(flex_data, carrier: pl.DataFrame, hours: pl.DataFrame, complete: pl.DataFrame, *, provider,
                work_folder: Path) -> list:
    """The settled rows of ``co2_max_total`` (module docstring)."""
    from flextool.engine.output._priced_limits_report import SETTLED_RUN, settle_ladder

    fee = _param(getattr(flex_data, "p_co2_fee_above_max_total", None))
    quantity = _param(getattr(flex_data, "p_co2_fee_above_max_total_quantity", None))
    cap = _param(getattr(flex_data, "p_co2_max_total", None))
    groups = getattr(flex_data, "group_co2_max_total", None)
    years = _chain_years(provider, work_folder)
    if fee is None or quantity is None or cap is None or groups is None or groups.height == 0 or years is None:
        return []
    before = _param(getattr(flex_data, "p_co2_hours_before_solve", None))
    known = complete.with_columns(T=pl.col("complete") * HOURS_PER_YEAR)
    if before is not None:
        known = (known.join(before.select("d", before="value"), on="d", how="left")
                 .with_columns(T=pl.col("T") + pl.col("before").fill_null(0.0)))
    # A realized period that this solve does not hold was finished by an earlier solve (f* = 1).
    share = (years.join(hours, on="d", how="left").join(known.select("d", "T"), on="d", how="left")
             .with_columns(f=pl.when(pl.col("H").is_null() | (pl.col("H") <= 0.0)).then(0.0)
                           .when(pl.col("T").is_null()).then(1.0)
                           .otherwise(pl.min_horizontal(pl.col("H") / pl.col("T"), pl.lit(1.0)))))
    total_y = float(share["y"].sum())
    reached = float((share["y"] * share["f"]).sum())
    if total_y <= 0.0 or reached <= 0.0:
        return []
    fraction = reached / total_y
    spread = share.filter(pl.col("f") > 0.0).select("d", pi=pl.col("y") * pl.col("f") / reached)
    rep = (carrier.join(_utf8(groups.select("g")).unique(), on="g", how="semi")
           .sort("g", "d").group_by("g", maintain_order=True).agg(pl.col("R_rep").sum()))
    excess = (_utf8(groups.select("g")).unique().join(cap.select("g", cap="value"), on="g", how="inner")
              .join(rep, on="g", how="left").with_columns(pl.col("R_rep").fill_null(0.0))
              .select("g", excess=pl.max_horizontal(pl.col("R_rep") / fraction - pl.col("cap"), pl.lit(0.0)),
                      scale=pl.lit(fraction)))
    settled = settle_ladder(excess, ["g"], fee, quantity)
    if settled.height == 0:
        return []
    rows = settled.join(spread, how="cross").with_columns(deviation=pl.col("deviation") * pl.col("pi"),
                                                           cost=pl.col("cost") * pl.col("pi"))
    return [rows.select(
        pl.lit(CO2_TOTAL_CAP).alias("family"), pl.col("g").alias("entity"), pl.lit("above").alias("side"), "tier",
        pl.lit("settled").alias("level"), pl.col("d").alias("period"), pl.lit(None, dtype=pl.Utf8).alias("time"),
        pl.col("deviation").cast(pl.Float64), pl.col("fee").cast(pl.Float64), pl.col("cost").cast(pl.Float64),
        pl.lit(SETTLED_RUN).alias("__kind"))]


def co2_cap_rows(sol, flex_data, *, provider, work_folder: "Path | None") -> list:
    """The settled report rows of the CO2 caps' fees of a solve that realizes steps (module docstring)."""
    if (getattr(flex_data, "p_co2_fee_above_max_period", None) is None
            and getattr(flex_data, "p_co2_fee_above_max_total", None) is None):
        return []
    realized = getattr(flex_data, "realized_dispatch", None)
    complete = _provider_frame(provider, "solve_data/complete_period_share_of_year_calc")
    if realized is None or realized.height == 0 or complete is None or work_folder is None:
        return []
    complete = complete.select(d="period", complete=pl.col("value").cast(pl.Float64))
    carrier = _carrier(flex_data, sol, provider=provider, work_folder=Path(work_folder))
    return [*_period_rows(flex_data, carrier, _realized_hours(flex_data, provider), complete),
            *_total_rows(flex_data, carrier, _reached_hours(flex_data, provider), complete, provider=provider,
                         work_folder=Path(work_folder))]
