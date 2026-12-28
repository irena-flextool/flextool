"""The settled compliance fees of the CO2 caps (``_priced_limits_report``, *Settlement*).

A CO2 cap is carried over the rolls and solves of a run (``model/core/_co2``, the realized carrier of
``emit/_co2_accumulators``); each roll's objective prices the excess projected so far, the reported fee is settled
from the realized tonnes after each solve that realizes steps:

*co2_max_annual* (family ``annual CO2 cap``, per group and period): R the realized tonnes of the period so far (the
carrier the next solve gets), f = H / (complete period share · 8760) the share of its hours realized so far (H: the
realized hours of earlier solves, ``cum_sim_hours``, plus this solve's realized steps; as the row's f_d_k with the
horizon cut at the realized end).  The excess over the pro-rata cap, e = max(0, R / (share · f) − cap) in tCO2/a
(the ladder's unit), is priced through the fee ladder and reported in tonnes over the realized part (scale share·f).
The last solve that realizes steps of a period wins its rows.

*co2_max_cumulative* (family ``cumulative CO2 cap``, per group): the realized represented tonnes of the run up to the end of each
total's period (each weighted by the solve that realized it), against the part A* of that total that belongs to the time
realized: A of the row (``core._co2``) with the reach of each period, f*_d, cut at the end of the solve's last realized
step (``_period_reach.run_periods_reached``, *held*; a plan reaches nothing).  The excess is the largest one,
x = max(0, max_D (Σ_{d ≤ D} R_rep[d] − A*[D])), so a tonne that exceeds two totals is paid once.  In the ladder's unit
(tCO2 of the horizon) it is x / F, F = Σ_d y_d·f*_d / Σ_d y_d over the periods up to the last total; it is spread over
these periods in proportion to y_d·f*_d (as the objective spreads it by years), one row per
period and tier in represented tonnes (``process_outputs`` annualises by years_represented).  Every solve that
realizes steps writes the rows of every realized period; the last one wins them all.

Under recourse the carrier holds the realized branch only, so the realized path settles; the forecasts' rows
priced in the roll objectives are guidance.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import polars as pl

from flextool.engine.input._constants import HOURS_PER_YEAR
from flextool.engine.input._axis_enums import keys_utf8
from flextool.engine.preprocess._period_reach import counted_hours, run_periods_reached

#: The families of the CO2 caps' fees in the priced-limits report.
CO2_ANNUAL_CAP = "annual CO2 cap"
CO2_CUMULATIVE_CAP = "cumulative CO2 cap"


def _param(param) -> "pl.DataFrame | None":
    return None if param is None else keys_utf8(param.frame)


def _provider_frame(provider, key: str) -> "pl.DataFrame | None":
    if provider is None or not provider.has(key):
        return None
    frame = provider.get(key)
    return None if frame is None or frame.height == 0 else keys_utf8(frame)


def _realized_hours(flex_data, provider) -> pl.DataFrame:
    """``[d, H]``: the realized hours of each period so far — the carried ``cum_sim_hours`` (earlier solves) plus the
    hours of this solve's realized steps (``realized_dispatch``)."""
    from flextool.engine.preprocess import _provider_keys as K
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    parts = []
    prior = read_handoff_frame(provider, K.HANDOFF_CUM_SIM_HOURS) if provider is not None else None
    if prior is not None and prior.height > 0:
        parts.append(keys_utf8(prior).select(d="period", H=pl.col("p_ladder_cum_sim_hours").cast(pl.Float64)))
    realized = flex_data.realized_dispatch
    steps = (keys_utf8(realized.select(realized.columns[0], realized.columns[1]))
             .rename({realized.columns[0]: "d", realized.columns[1]: "t"}).unique())
    duration = counted_hours(provider, _param(flex_data.p_step_duration))
    parts.append(steps.join(duration, on=["d", "t"], how="inner").group_by("d").agg(pl.col("value").sum().alias("H")))
    return pl.concat(parts, how="vertical_relaxed").group_by("d").agg(pl.col("H").sum())


def _hours_held(flex_data, provider) -> dict[str, float]:
    """``{period: hours}``: the hours (``_period_reach.counted_hours``) of this solve's steps of each period up to and including its last realized step."""
    from flextool.engine.preprocess._step_relations import step_position

    order = step_position(flex_data.dt).rename({"pos": "__i"})
    realized = flex_data.realized_dispatch
    steps = (keys_utf8(realized.select(realized.columns[0], realized.columns[1]))
             .rename({realized.columns[0]: "d", realized.columns[1]: "t"}).unique())
    last = order.join(steps, on=["d", "t"], how="semi")["__i"].max()
    if last is None:
        return {}
    own = order.filter(pl.col("__i") <= last).join(
        counted_hours(provider, _param(flex_data.p_step_duration)), on=["d", "t"], how="inner")
    return dict(own.group_by("d").agg(pl.col("value").sum()).iter_rows())


def _carrier(flex_data, sol, *, provider, work_folder: Path) -> pl.DataFrame:
    """``[g, d, R, R_rep]``: the realized tonnes and represented tonnes of each capped group and period after this
    solve (the prior carry plus this solve's realized steps)."""
    from flextool.engine.preprocess.emit._co2_accumulators import co2_realized_increment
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
    return keys_utf8(carrier).select(g="group", d="period", R="value", R_rep="represented")


def _period_rows(flex_data, carrier: pl.DataFrame, hours: pl.DataFrame, complete: pl.DataFrame) -> list:
    """The settled rows of ``co2_max_annual`` (module docstring) for the periods this solve realizes."""
    from flextool.engine.output._priced_limits_report import settle_ladder, settled_rows

    fee = _param(getattr(flex_data, "p_co2_fee_above_max_annual", None))
    quantity = _param(getattr(flex_data, "p_co2_fee_above_max_annual_quantity", None))
    cap = _param(getattr(flex_data, "p_co2_max_annual", None))
    capped = getattr(flex_data, "group_d_co2_capped", None)
    if fee is None or quantity is None or cap is None or capped is None or capped.height == 0:
        return []
    share = _param(flex_data.p_period_share).select("d", share="value")
    realized = flex_data.realized_dispatch
    periods = keys_utf8(realized.select(realized.columns[0])).rename({realized.columns[0]: "d"}).unique()
    frame = (keys_utf8(capped.select("g", "d")).join(periods, on="d", how="semi")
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
    return [settled_rows(CO2_ANNUAL_CAP, "g", "above", settled)] if settled.height > 0 else []


def _total_rows(flex_data, carrier: pl.DataFrame, *, provider) -> list:
    """The settled rows of ``co2_max_cumulative`` (module docstring)."""
    from flextool.engine.model._run_totals import by_period, run_totals
    from flextool.engine.model.core._co2 import co2_totals, falling_total
    from flextool.engine.output._priced_limits_report import SETTLED_RUN, settle_ladder
    from flextool.engine.preprocess._total_periods import stretch_shares

    fee = _param(getattr(flex_data, "p_co2_fee_above_max_cumulative", None))
    quantity = _param(getattr(flex_data, "p_co2_fee_above_max_cumulative_quantity", None))
    groups = getattr(flex_data, "group_co2_max_cumulative", None)
    if fee is None or quantity is None or groups is None or groups.height == 0:
        return []
    done = dataclasses.replace(flex_data, run_periods=run_periods_reached(provider, _hours_held(flex_data, provider)))
    years, reached = by_period(done, "years"), by_period(done, "reached")
    emitted = {(g, d): value for g, d, value in carrier.select("g", "d", "R_rep").iter_rows()}
    excess: dict[str, float] = {}
    spans: dict[str, tuple[str, ...]] = {}
    for total in run_totals(done, *co2_totals(done), (), {}, falling_total):
        g = total.key[0]
        over = sum(emitted.get((g, d), 0.0) for d in total.periods) - total.allowed
        excess[g] = max(excess.get(g, 0.0), over)
        spans[g] = max(spans.get(g, ()), total.periods, key=len)
    rows, spread = [], []
    for g, span in spans.items():
        fraction = stretch_shares([len(span) - 1], span, years, reached)[0]
        part = {d: years[d] * reached[d] for d in span if years[d] * reached[d] > 0.0}
        if part:
            rows.append((g, excess[g] / fraction, fraction))
            spread += [(g, d, value / sum(part.values())) for d, value in part.items()]
    if not rows:
        return []
    of_group = {"g": pl.Utf8, "excess": pl.Float64, "scale": pl.Float64}
    settled = settle_ladder(pl.DataFrame(rows, schema=of_group, orient="row"), ["g"], fee, quantity)
    if settled.height == 0:
        return []
    parts = pl.DataFrame(spread, schema={"g": pl.Utf8, "d": pl.Utf8, "pi": pl.Float64}, orient="row")
    out = settled.join(parts, on="g", how="inner", maintain_order="left_right").with_columns(
        deviation=pl.col("deviation") * pl.col("pi"), cost=pl.col("cost") * pl.col("pi"))
    return [out.select(
        pl.lit(CO2_CUMULATIVE_CAP).alias("family"), pl.col("g").alias("entity"), pl.lit("above").alias("side"), "tier",
        pl.lit("settled").alias("level"), pl.col("d").alias("period"), pl.lit(None, dtype=pl.Utf8).alias("time"),
        pl.col("deviation").cast(pl.Float64), pl.col("fee").cast(pl.Float64), pl.col("cost").cast(pl.Float64),
        pl.lit(SETTLED_RUN).alias("__kind"))]


def co2_cap_rows(sol, flex_data, *, provider, work_folder: "Path | None") -> list:
    """The settled report rows of the CO2 caps' fees of a solve that realizes steps (module docstring)."""
    if (getattr(flex_data, "p_co2_fee_above_max_annual", None) is None
            and getattr(flex_data, "p_co2_fee_above_max_cumulative", None) is None):
        return []
    realized = getattr(flex_data, "realized_dispatch", None)
    complete = _provider_frame(provider, "solve_data/complete_period_share_of_year_calc")
    if realized is None or realized.height == 0 or complete is None or work_folder is None:
        return []
    complete = complete.select(d="period", complete=pl.col("value").cast(pl.Float64))
    carrier = _carrier(flex_data, sol, provider=provider, work_folder=Path(work_folder))
    return [*_period_rows(flex_data, carrier, _realized_hours(flex_data, provider), complete),
            *_total_rows(flex_data, carrier, provider=provider)]
