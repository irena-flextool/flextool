"""The carry of the CO2 caps across rolls and the solves of a chain (#38, Q22, item 1042): what a solve reads of
the CO2 its chain already realized, and how much of the horizon it reaches (``load_co2_rolling_carry``, the
consumers ``model/core/_co2.py`` ``_co2_period_cap_with_carry`` / ``_co2_total_cap_with_carry``).  The cumulative
price ladder counts the same share reached, over the periods of the whole run (:func:`run_periods_reached`).

A period that the solves of a chain split (each solve realizes a part of it) has one length in all of them, the
hours the run realizes of it (item 1071, ``_realized_overlap.split_period_hours``): its complete period share.  A
period that earlier solves realized and a later solve only sees (a co2_max_total solve sees every period; item
1042) is known to that solve as the hours earlier solves realized of it plus its own complete hours of it:
co2_max_total weighs every hour of such a period by share*[d] = period_share[d] + hours_before_solve[d] / 8760
(:func:`split_share`), and its share reached is f*[d] = (realized hours + this roll's hours) / (share*[d] · 8760)
(:func:`split_f_d_k`).  A solve whose periods no earlier solve realized (every single solve, every rolling solve that
holds its periods alone) has no such period, so its rows are unchanged.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
from polar_high import Param

from flextool.engine.input._axis_enums import join_aligned, rename_to_axis
from flextool.engine.input._constants import HOURS_PER_YEAR
from flextool.engine.preprocess.params._branch import fan_period_labels, period_branch_pairs_lf


def _hours_before_solve(provider) -> "Param | None":
    """``(d,)`` hours earlier solves of the chain realized of the solve's periods, None without any."""
    if not provider.has("solve_data/hours_realized_by_earlier_solves"):
        return None
    raw = provider.get("solve_data/hours_realized_by_earlier_solves")
    if raw is None or raw.height == 0:
        return None
    return Param(("d",), raw.pipe(rename_to_axis, {"period": "d"})
                 .select("d", pl.col("value").cast(pl.Float64, strict=False)))


def split_share(period_share: pl.DataFrame, before: pl.DataFrame) -> pl.DataFrame:
    """``[d, value]`` share* = period_share + hours_before_solve / 8760 for the periods of *before* (the split
    periods)."""
    return (join_aligned(period_share.select("d", share="value"), before.select("d", hours="value"),
                         on="d", how="inner")
            .select("d", value=pl.col("share") + pl.col("hours") / HOURS_PER_YEAR))


def split_f_d_k(fdk: pl.DataFrame, before: pl.DataFrame, provider) -> pl.DataFrame:
    """*fdk* ``[d, value]`` with each split period's value f_d_k · share / share*: the share reached of the hours
    known so far (its f_d_k counts the realized hours of the earlier solves against this solve's own hours only)."""
    if not provider.has("solve_data/complete_period_share_of_year_calc"):
        return fdk
    share = (provider.get("solve_data/complete_period_share_of_year_calc").pipe(rename_to_axis, {"period": "d"})
             .select("d", pl.col("value").cast(pl.Float64, strict=False)))
    star = split_share(share, before).rename({"value": "star"})
    return (join_aligned(fdk, join_aligned(share.rename({"value": "share"}), star, on="d", how="inner"),
                         on="d", how="left")
            .with_columns(value=pl.when(pl.col("star").is_null()).then(pl.col("value"))
                          .otherwise(pl.col("value") * pl.col("share") / pl.col("star")))
            .select("d", "value"))


def _fan_members(workdir: Path, provider) -> "tuple[set[str], dict[str, str]]":
    """``(members, first_member)`` of the solve's stochastic fans: every fan member period (a forecast branch
    period, a zero-weight forecast, the realized designation) and, per period label, its first sorted member
    with steps in ``steps_in_use``.  Both empty without a fan."""
    from flextool.engine.preprocess.params._branch import steps_in_use_lf
    pb = period_branch_pairs_lf(workdir, provider=provider).collect()
    pairs = {(str(a), str(b)) for a, b in zip(pb["d"].to_list(), pb["b"].to_list())}
    labels = fan_period_labels(pairs)
    if not labels:
        return set(), {}
    with_steps = {str(x) for x in steps_in_use_lf(workdir, provider=provider).collect()["d"].to_list()}
    members = {b for a, b in pairs if a != b and a in labels}
    first: dict[str, str] = {}
    for a in sorted(labels):
        stepped = sorted(b for x, b in pairs if x == a and b != a and b in with_steps)
        if stepped:
            first[a] = stepped[0]
    return members, first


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


def _share_reached(fdk: pl.DataFrame, before: "Param | None", first_member: "dict[str, str]",
                   provider) -> pl.DataFrame:
    """``[d, reached]`` (Utf8 periods): :func:`_hours_share_reached` with a period that the solves of a chain split
    counted against the hours known so far (:func:`split_f_d_k`), and the period label of a stochastic fan at the
    share of its first member with steps (*first_member*), which holds the label's realized hours and this solve's."""
    frame = fdk if before is None else split_f_d_k(fdk, before.frame, provider)
    of = {str(a): float(v) for a, v in zip(frame["d"].to_list(), frame["value"].to_list()) if v is not None}
    out = frame.select(pl.col("d").cast(pl.Utf8), reached=pl.col("value"))
    if first_member:
        out = out.with_columns(pl.col("d").replace_strict(
            {a: of.get(b, 0.0) for a, b in first_member.items()}, default=pl.col("reached"),
            return_dtype=pl.Float64).alias("reached"))
    return out


def run_periods_reached(sd: Path, *, provider: "object | None") -> "pl.DataFrame | None":
    """``[d, years, reached]``: every period that the solves of the run hold (the run calendar), in run order, with the
    years it represents and the share of its hours that this solve and the earlier ones have reached: 1 for a finished
    period, 0 for one that no solve has reached yet, whether or not this solve holds it.  A stochastic period counts
    once (:func:`_share_reached`).  A period that two solves give different years has those of the first
    (``_run_calendar``).  None without a run calendar (a load outside a run)."""
    from flextool.engine.preprocess.params._run_calendar import read_run_calendar

    calendar = read_run_calendar(provider)
    if calendar is None:
        return None
    fdk = _hours_share_reached(provider)
    reached: dict[str, float] = {}
    if fdk is not None:
        _members, first_member = _fan_members(sd.parent, provider)
        reached = dict(_share_reached(fdk, _hours_before_solve(provider), first_member, provider).iter_rows())
    periods = list(calendar.years)
    return pl.DataFrame({"d": periods, "years": [calendar.years_represented[p] for p in periods],
                         "reached": [min(reached.get(p) or 0.0, 1.0) for p in periods]},
                        schema={"d": pl.Utf8, "years": pl.Float64, "reached": pl.Float64})


def load_co2_rolling_carry(sd: Path, *, provider: "object | None" = None):
    """``(p_co2_f_d_k, p_co2_cum_realized_tonnes, p_co2_cum_realized_represented, horizon_fraction_reached,
    p_co2_hours_before_solve)`` for the CO2 cap rolling / chained carry (#38, Q22, item 1042).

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

    ``horizon_fraction_reached`` — ``Σ_d years_represented[d]·f_d_k[d] / Σ_d years_represented[d]``,
    over every period of the whole chain, each counted once: a stochastic fan's members are left out and its
    period label stands for the period (the f_d_k of its first member with steps: the realized share plus this
    solve's share; in a split realization roll the label holds the jump, which that f_d_k counts)
    (``solve_data/p_years_represented.csv``, the solve's static period→year map, not dt-pruned). The fraction of the
    chain's total represented
    years reached by the end of this roll — scales ``co2_max_total``'s fixed whole-horizon budget down
    to "allocated so far". ``1.0`` (the old, full-cap-every-roll behaviour) outside rolling / chained
    solves, or when either CSV is unavailable (a fixture that skips the derived-param pass).  A period that the
    solves of a chain split counts its share reached of the hours known so far (:func:`split_f_d_k`).

    ``p_co2_hours_before_solve`` — ``(d,)`` the hours of the solve's periods that earlier solves of the chain
    realized (``solve_data/hours_realized_by_earlier_solves``, ``emit/_period_calc``); ``None`` without such a
    period (every single solve and every rolling solve that holds its periods alone).
    """
    if provider is None:
        return None, None, None, 1.0, None
    from flextool.engine.preprocess import _provider_keys as K
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    fdk_df = _hours_share_reached(provider)
    p_fdk = Param(("d",), fdk_df) if fdk_df is not None else None
    before = _hours_before_solve(provider)

    realized_raw = read_handoff_frame(provider, K.HANDOFF_CUMULATIVE_CO2)
    p_realized = None
    p_realized_rep = None
    if realized_raw is not None and realized_raw.height > 0:
        realized_df = (realized_raw.pipe(rename_to_axis, {"group": "g", "period": "d"})
                       .with_columns(pl.col("value").cast(pl.Float64, strict=False)))
        if realized_df.height > 0:
            p_realized = Param(("g", "d"), realized_df.select("g", "d", "value"))
            rep = (realized_df.with_columns(pl.col("represented").cast(pl.Float64, strict=False))
                   if "represented" in realized_df.columns
                   else realized_df.with_columns(represented=pl.lit(None, dtype=pl.Float64)))
            p_realized_rep = Param(("g", "d"), rep.select("g", "d", value=pl.col("represented")))

    fraction_reached = 1.0
    if provider.has("solve_data/p_years_represented"):
        pyr = provider.get("solve_data/p_years_represented")
        if pyr is not None and pyr.height > 0 and {"period", "p_years_represented"}.issubset(pyr.columns):
            # Each calendar period counts once.  The members of a stochastic fan are alternatives of their
            # period, not more calendar, so they are in neither sum; the period label (the original name of
            # the period, no dispatch of its own; in a split realization roll it holds the jump, which its first
            # member's f_d_k counts) stands for the period: its share reached is the f_d_k of a
            # member with steps, which holds the label's realized hours from earlier solves plus this
            # solve's hours (every forecast has the same steps).  A label without such a member keeps its
            # own f_d_k (its realized share).
            members, first_member = _fan_members(sd.parent, provider)
            years = (pyr.pipe(rename_to_axis, {"period": "d"})
                     .filter(~pl.col("d").cast(pl.Utf8).is_in(sorted(members)))
                     .with_columns(pl.col("p_years_represented").cast(pl.Float64, strict=False))
                     .group_by("d").agg(pl.col("p_years_represented").sum().alias("years")))
            total_years = float(years["years"].sum())
            if total_years > 0.0 and fdk_df is not None:
                eff = _share_reached(fdk_df, before, first_member, provider)
                reached = (years.with_columns(pl.col("d").cast(pl.Utf8)).join(eff, on="d", how="left")
                           .with_columns(pl.col("reached").fill_null(0.0)))
                fraction_reached = min(
                    float((reached["years"] * reached["reached"]).sum()) / total_years, 1.0)
    return p_fdk, p_realized, p_realized_rep, fraction_reached, before


def load_co2_plan_quota(provider) -> "tuple[Param | None, Param | None]":
    """``(p_co2_plan_quota_period (g, d), p_co2_plan_quota_total (g,))``: the CO2 limits of this roll from the plan
    of the solve that contains it (``solve_data/co2_plan_quota``, ``solve._run_model._nested_co2``): tonnes per
    (group, period) for ``co2_max_period``, represented tonnes per group for ``co2_max_total``.  None where the
    frame has no such row (the hours share applies)."""
    if provider is None or not provider.has("solve_data/co2_plan_quota"):
        return None, None
    frame = provider.get("solve_data/co2_plan_quota")
    if frame is None or frame.height == 0:
        return None, None
    frame = frame.with_columns(pl.col("value").cast(pl.Float64))
    per = frame.filter(pl.col("period").is_not_null())
    tot = frame.filter(pl.col("period").is_null())
    p_per = (Param(("g", "d"), per.pipe(rename_to_axis, {"group": "g", "period": "d"}).select("g", "d", "value"))
             if per.height > 0 else None)
    p_tot = Param(("g",), tot.pipe(rename_to_axis, {"group": "g"}).select("g", "value")) if tot.height > 0 else None
    return p_per, p_tot

