"""The carry of the CO2 caps across rolls and the solves of a chain (#38, Q22): what a solve reads of the CO2 its chain
already realized (``load_co2_rolling_carry``; the consumers are ``model/core/_co2.py`` ``_co2_annual_cap_with_carry`` and
``co2_cumulative_limits``) and the totals of ``co2_max_cumulative`` on the periods of the run (``co2_totals_over_run``).

A period that the solves of a chain split (each solve realizes a part of it) has one length in all of them, the
hours the run realizes of it (item 1071, ``_realized_overlap.split_period_hours``): its complete period share.  How far
the run has got in each period, and what a period that earlier solves have realized counts for in a later one, is
``run_periods`` (``_period_reach``), the same for the cumulative price ladder.
"""
from __future__ import annotations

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


def load_co2_rolling_carry(provider: "object | None") -> "dict[str, Param | None]":
    """The FlexData fields of the CO2 caps' rolling / chained carry (#38, Q22).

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
    years_represented[d] / period_share[d] of the solve that realized them (co2_max_cumulative's LHS units);
    null values where the carrier has none.  ``None`` exactly when ``p_co2_cum_realized_tonnes`` is.

    ``p_co2_own_realized_represented`` — the part of it that the earlier rolls of this solve instance realized
    (``handoff/own_co2``).

    ``p_co2_cum_rounding_tonnes`` / ``p_co2_cum_rounding_represented`` — what the solvers' tolerance leaves open in the
    realized tonnes, in the two units (``handoff/co2_rounding``)."""
    if provider is None:
        return {}
    from flextool.engine.preprocess import _provider_keys as K

    fdk = _hours_share_reached(provider)
    return {"p_co2_f_d_k": Param(("d",), fdk) if fdk is not None else None,
            "p_co2_cum_realized_tonnes": _realized_param(provider, K.HANDOFF_CUMULATIVE_CO2, "value"),
            "p_co2_cum_realized_represented": _realized_param(provider, K.HANDOFF_CUMULATIVE_CO2, "represented"),
            "p_co2_own_realized_represented": _realized_param(provider, K.HANDOFF_OWN_CO2, "represented"),
            "p_co2_cum_rounding_tonnes": _realized_param(provider, K.HANDOFF_CO2_ROUNDING, "value"),
            "p_co2_cum_rounding_represented": _realized_param(provider, K.HANDOFF_CO2_ROUNDING, "represented")}


def co2_totals_over_run(flex_data, provider) -> None:
    """``p_co2_max_cumulative`` ``(g, d)``: the total of each capped group up to the end of period d.  One number stands at the last
    period that the run solves; a period map gives the total of each period (that of a period that the run does not solve stays
    and has no effect, ``inf`` is none).  And ``co2_period_order`` ``(g, d)``: the periods of the run in the order of time, per
    group: where the solves do not tell it, the group's own map does (``_period_order.period_order``)."""
    from flextool.engine.input._period_order import period_order
    from flextool.engine.preprocess._total_periods import co2_totals_given, solve_periods

    capped, cap = flex_data.group_co2_max_cumulative, flex_data.p_co2_max_cumulative
    if capped is None or capped.height == 0 or cap is None:
        return
    if flex_data.run_periods is None:
        raise ValueError("co2_max_cumulative needs the periods of the run (_period_reach.run_periods_reached).")
    run, solves, given = flex_data.run_periods["d"].to_list(), solve_periods(provider), co2_totals_given(provider)
    order: list[tuple[str, str]] = []
    totals: list[tuple[str, str, float]] = []
    for g in sorted(capped["g"].cast(pl.Utf8).unique()):
        periods = period_order(run, solves, [d for d in given[g] if d is not None])
        order += [(g, d) for d in periods]
        totals += [(g, periods[-1] if d is None else d, total) for d, total in given[g].items()]
    flex_data.co2_period_order = pl.DataFrame(order, schema={"g": pl.Utf8, "d": pl.Utf8}, orient="row")
    flex_data.p_co2_max_cumulative = Param(("g", "d"), pl.DataFrame(
        totals, schema={"g": pl.Utf8, "d": pl.Utf8, "value": pl.Float64}, orient="row"))


def load_co2_plan_quota(provider) -> dict[str, Param]:
    """The FlexData fields, all ``(g, d)``, of the CO2 limits of this roll from the plan of the solve that contains it
    (``solve_data/co2_plan_quota``, ``solve._run_model._nested_co2``): ``p_co2_plan_quota_annual``, tonnes per (group, period)
    for ``co2_max_annual``; ``p_co2_plan_quota_cumulative``, represented tonnes per group and period of a total for
    ``co2_max_cumulative``; ``p_co2_plan_quota_realized``, the limit of ``co2_max_cumulative_realized``; for both caps ``.._above_..``,
    the part of the plan that is above the cap, and ``.._rounding_..``, what the solver's tolerance leaves open in the plan.
    Without those of a cap that has no row in the frame (the hours share applies)."""
    frame = provider.get("solve_data/co2_plan_quota") if provider is not None and provider.has("solve_data/co2_plan_quota") else None
    if frame is None or frame.height == 0:
        return {}
    frame = frame.pipe(rename_to_axis, {"group": "g", "period": "d"})
    per = {"p_co2_plan_quota_annual": "value", "p_co2_plan_above_annual": "above", "p_co2_plan_rounding_annual": "rounding"}
    total = {"p_co2_plan_quota_cumulative": "value", "p_co2_plan_quota_realized": "realized", "p_co2_plan_above_cumulative": "above",
             "p_co2_plan_rounding_cumulative": "rounding"}
    return {field: Param(("g", "d"), part.select("g", "d", value=pl.col(column).cast(pl.Float64)))
            for part, fields in ((frame.filter(~pl.col("total")), per), (frame.filter(pl.col("total")), total)) if part.height > 0
            for field, column in fields.items()}
