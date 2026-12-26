"""The carry of the CO2 caps across rolls and the solves of a chain (#38, Q22): what a solve reads of the CO2 its chain
already realized (``load_co2_rolling_carry``; the consumers are ``model/core/_co2.py`` ``_co2_period_cap_with_carry`` and
``co2_total_limits``), the totals of ``co2_max_total`` on the periods of the run (``co2_totals_over_run``) and the warning when
the run ends above one (``warn_total_exceeded``).

A period that the solves of a chain split (each solve realizes a part of it) has one length in all of them, the
hours the run realizes of it (item 1071, ``_realized_overlap.split_period_hours``): its complete period share.  How far
the run has got in each period, and what a period that earlier solves have realized counts for in a later one, is
``run_periods`` (``_period_reach``), the same for the cumulative price ladder.
"""
from __future__ import annotations

import math
from collections.abc import Collection

import polars as pl
from polar_high import Param

from flextool.engine.input._axis_enums import rename_to_axis


def _hours_share_reached(provider) -> "pl.DataFrame | None":
    """``[d, value]`` of ``solve_data/f_d_k``: per period the share of its hours reached by the end of the solve's
    horizon; None when the frame is absent or empty."""
    if not provider.has("solve_data/f_d_k"):
        return None
    raw = provider.get("solve_data/f_d_k")
    if raw is None or raw.height == 0 or not {"period", "value"}.issubset(raw.columns):
        return None
    return (raw.pipe(rename_to_axis, {"period": "d"})
            .with_columns(pl.col("value").cast(pl.Float64, strict=False))
            .select("d", "value"))


def _realized_param(provider, key: str, value: str) -> "Param | None":
    """``(g, d)`` of the column *value* of the realized CO2 total under *key*; None when nothing is realized yet.  Null
    where the frame has no such column."""
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    raw = read_handoff_frame(provider, key)
    if raw is None or raw.height == 0:
        return None
    frame = raw.pipe(rename_to_axis, {"group": "g", "period": "d"})
    given = pl.col(value).cast(pl.Float64, strict=False) if value in frame.columns else pl.lit(None, dtype=pl.Float64)
    return Param(("g", "d"), frame.select("g", "d", value=given))


def load_co2_rolling_carry(provider: "object | None"):
    """``(p_co2_f_d_k, p_co2_cum_realized_tonnes, p_co2_cum_realized_represented, p_co2_own_realized_represented)`` for
    the CO2 caps' rolling / chained carry (#38, Q22).

    ``p_co2_f_d_k`` — the raw ``solve_data/f_d_k.csv`` Param ``(d,)``: the same per-period "share of
    d's hours reached by the end of this roll's horizon" the commodity ladder's annual tier cap uses
    (``_commodity_ladder._eq_tier_cap_annual``), read straight off the Provider — the file is always
    emitted — rather than through ``flex_data.p_f_d_k``, which stays ``None`` without a price-ladder
    commodity (``p_f_d_k_from_source`` gates on that). ``None`` when the file is absent or empty;
    consumers then treat every period as fully reached (1.0), the pre-fix behaviour.

    ``p_co2_cum_realized_tonnes`` — tonnes already realized per ``(group, period)``, net of removal
    credits (#19): the ``handoff/cumulative_co2`` total of the run's realized timeline (the parts of
    ``preprocess/emit/_co2_accumulators.co2_realized_increment``).  ``None`` when nothing is realized yet; consumers
    then treat realized as 0.

    ``p_co2_cum_realized_represented`` — the carrier's ``represented`` column: the same tonnes ×
    years_represented[d] / period_share[d] of the solve that realized them (co2_max_total's LHS units);
    null values where the carrier has none.  ``None`` exactly when ``p_co2_cum_realized_tonnes`` is.

    ``p_co2_own_realized_represented`` — the part of it that the earlier rolls of this solve instance realized
    (``handoff/own_co2``)."""
    if provider is None:
        return None, None, None, None
    from flextool.engine.preprocess import _provider_keys as K

    fdk = _hours_share_reached(provider)
    return (Param(("d",), fdk) if fdk is not None else None,
            _realized_param(provider, K.HANDOFF_CUMULATIVE_CO2, "value"),
            _realized_param(provider, K.HANDOFF_CUMULATIVE_CO2, "represented"),
            _realized_param(provider, K.HANDOFF_OWN_CO2, "represented"))


def co2_totals_over_run(flex_data, provider) -> None:
    """``p_co2_max_total`` ``(g, d)``: the total of each capped group up to the end of period d.  One number stands at the last
    period that the run solves; a period map gives the total of each period (that of a period that the run does not solve stays
    and has no effect, ``inf`` is none).  And ``co2_period_order`` ``(g, d)``: the periods of the run in the order of time, per
    group: where the solves do not tell it, the group's own map does (``_total_periods.period_order``)."""
    from flextool.engine.preprocess._total_periods import co2_totals_given, period_order, solve_periods

    capped, cap = flex_data.group_co2_max_total, flex_data.p_co2_max_total
    if capped is None or capped.height == 0 or cap is None:
        return
    if flex_data.run_periods is None:
        raise ValueError("co2_max_total needs the periods of the run (_period_reach.run_periods_reached).")
    run, solves, given = flex_data.run_periods["d"].to_list(), solve_periods(provider), co2_totals_given(provider)
    order: list[tuple[str, str]] = []
    totals: list[tuple[str, str, float]] = []
    for g in sorted(capped["g"].cast(pl.Utf8).unique()):
        periods = period_order(run, solves, [d for d in given[g] if d is not None])
        order += [(g, d) for d in periods]
        totals += [(g, periods[-1] if d is None else d, total) for d, total in given[g].items()]
    flex_data.co2_period_order = pl.DataFrame(order, schema={"g": pl.Utf8, "d": pl.Utf8}, orient="row")
    flex_data.p_co2_max_total = Param(("g", "d"), pl.DataFrame(
        totals, schema={"g": pl.Utf8, "d": pl.Utf8, "value": pl.Float64}, orient="row"))


def warn_total_exceeded(flex_data, emitted: "pl.DataFrame | None", realizes: Collection[str]) -> None:
    """The warning W-0655 for a group that is above its ``co2_max_total``, and above what a fee ladder that ends covers, when
    nobody can change it any more: after the last sub-solve that realizes something up to the end of the total.  *emitted*: the
    running total ``co2`` after this sub-solve (``solve._realized_timeline.TOTALS``); *realizes*: the periods of which this
    sub-solve realizes hours."""
    cap, order, run = flex_data.p_co2_max_total, flex_data.co2_period_order, flex_data.run_periods
    if cap is None or order is None or run is None or emitted is None:
        return
    final = set(run.filter(pl.col("final"))["d"].cast(pl.Utf8))
    fee = flex_data.p_co2_fee_above_max_total_quantity
    ladder = {} if fee is None else dict(fee.frame.group_by(pl.col("g").cast(pl.Utf8)).agg(pl.col("value").sum()).iter_rows())
    tonnes = {(g, d): value for g, d, value in emitted.select(pl.col("group", "period").cast(pl.Utf8), "represented").iter_rows()}
    names: dict[str, list[str]] = {}
    for g, d in order.select(pl.col("g", "d").cast(pl.Utf8)).iter_rows():
        names.setdefault(g, []).append(d)
    for g, last, total in cap.frame.select(pl.col("g", "d").cast(pl.Utf8), "value").sort("g", "d").iter_rows():
        limit = total + ladder.get(g, 0.0)
        periods = names[g][:names[g].index(last) + 1] if last in names.get(g, ()) else []
        if math.isinf(limit) or not final.issuperset(periods) or not set(periods) & set(realizes):
            continue
        used = [tonnes.get((g, d)) or 0.0 for d in periods]
        # Ten times the rounding of the solver that the rows of the cap leave out of account.
        if sum(used) - limit > 1e-6 * max(abs(limit), sum(map(abs, used))):
            from flextool import run_warnings

            run_warnings.warn_grouped("W-0655", [g], tonnes=_tonnes(sum(used)), period=last, limit=_tonnes(limit))


def _tonnes(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000.0 else f"{value:.4g}"


def load_co2_plan_quota(provider) -> "tuple[Param | None, Param | None, Param | None]":
    """``(p_co2_plan_quota_period, p_co2_plan_quota_total, p_co2_plan_above_total)``, all ``(g, d)``: the CO2 limits of this
    roll from the plan of the solve that contains it (``solve_data/co2_plan_quota``, ``solve._run_model._nested_co2``): tonnes
    per (group, period) for ``co2_max_period``, represented tonnes per group and period of a total for ``co2_max_total``, and
    the part of the plan that is above that total.  None where the frame has no such row (the hours share applies)."""
    if provider is None or not provider.has("solve_data/co2_plan_quota"):
        return None, None, None
    frame = provider.get("solve_data/co2_plan_quota")
    if frame is None or frame.height == 0:
        return None, None, None
    frame = frame.pipe(rename_to_axis, {"group": "g", "period": "d"}).with_columns(pl.col("value").cast(pl.Float64))
    totals = frame.filter(pl.col("total"))
    parts = (frame.filter(~pl.col("total")), totals, totals.with_columns(value="above"))
    per, tot, above = (Param(("g", "d"), part.select("g", "d", "value")) if part.height > 0 else None for part in parts)
    return per, tot, above
