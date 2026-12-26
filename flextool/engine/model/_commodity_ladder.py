"""Commodity price ladder: a commodity bought in tiers, each with its own price and quantity.

For commodities with price_method price_ladder_annual / price_ladder_cumulative, the purchase at each node
and period is split into tiers (v_trade).  A balance row ties the tiers to the commodity flow, cap rows
limit each tier per period (annual) or over the periods of the run (cumulative), and the objective prices each
tier, weighted by the branch weight of the period in stochastic solves.  The forecast branch periods of a
stochastic solve use the ladder of their anchor period.  The single commodity price term in
model/core/ skips these commodities.  Earlier solves of a run enter through the share of each period's hours
reached so far (f_d_k, ladder_run_periods) and the tier MWh they already bought.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where
from polar_high.engine import Expr

from flextool.engine.model._common import (
    _has_rows, _period_branch_pairs, branch_periods_inherit, d_period_path, leaf_rows, on_paths, path_rows,
)
from flextool.engine.input._axis_enums import align_join_dtypes, join_aligned
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._provider_io import _provider_column, _provider_get
from flextool.engine.preprocess.params._branch import branch_anchor_pairs, inherit_anchor_period

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build


# Tier quantities at or above this are unlimited (+Inf is written as 1e30) and get no cap row.
_INF_SENTINEL = 1e29


# ---------------------------------------------------------------------------
# Feature detection


def has_feature(d) -> bool:
    """True when at least one commodity uses a ladder price method."""
    cwl = getattr(d, "commodity_with_ladder", None)
    return cwl is not None and cwl.height > 0


# ---------------------------------------------------------------------------
# Loader


def _read_renamed(provider, key: str, rename: dict[str, str]) -> pl.DataFrame | None:
    """The frame ``key`` with the present columns of ``rename`` renamed; None when missing or empty."""
    df = _provider_get(provider, key, nonempty=True)
    if df is None:
        return None
    cols_present = {c: r for c, r in rename.items() if c in df.columns}
    if cols_present:
        df = df.rename(cols_present)
    return df


def load_data(inp_dir: str | Path, sd_dir: str | Path, *, provider=None) -> dict:
    """The ladder sets and Params, as ``field_name -> DataFrame | Param | None``.

    Every value is None when no commodity has a ladder.  Frames are read through ``provider``; ``inp_dir``
    / ``sd_dir`` are accepted for the loaders' uniform call.  Tier labels ``i`` are Utf8 everywhere.
    Three steps follow in load_flextool, once every producer of the ladder Params has run: over_run_periods spreads a
    cumulative ladder without a period (null d here) over the periods of the run, inherit_branch_periods gives the
    forecast branch periods of a stochastic solve their ladder, and drop_unlisted_tiers takes the tiers that a period
    does not list from the sets.
    p_commodity_unitsize holds the authored values (direct-parameter pass); _commodity_unitsize_param fills 1.0
    for each ladder commodity without one.
    """
    blank = dict(
        commodity_with_ladder=None,
        commodity_with_ladder_annual=None,
        commodity_with_ladder_cumulative=None,
        cnd_ladder=None,
        cndi_ladder=None,
        cndi_ladder_ann=None,
        cndi_ladder_cum=None,
        ci_ladder_cumulative=None,
        commodity__tier_ann=None,
        commodity__tier_cum=None,
        p_ladder_ann_price=None,
        p_ladder_ann_quantity=None,
        p_ladder_cum_price=None,
        p_ladder_cum_quantity=None,
        p_commodity_unitsize=None,
        p_f_d_k=None,
        p_ladder_cum_realized_mwh=None,
        p_ladder_cum_realized_represented=None,
    )

    cwl = _provider_column(provider, "solve_data/commodity_with_ladder", "commodity", "c")
    if cwl is None:
        return blank
    cwla = _provider_column(provider, "solve_data/commodity_with_ladder_annual", "commodity", "c")
    cwlc = _provider_column(provider, "solve_data/commodity_with_ladder_cumulative", "commodity", "c")

    cnd = _read_renamed(provider, "solve_data/cnd_ladder_set.csv", {"commodity": "c", "node": "n", "period": "d"})
    if cnd is not None:
        cnd = cnd.select("c", "n", "d")

    def _read_cndi(key: str) -> pl.DataFrame | None:
        """(c, n, d, i) rows of ``key``; the integer tier read as Utf8 to match the Param tables."""
        df = _read_renamed(provider, key, {"commodity": "c", "node": "n", "period": "d", "tier": "i"})
        if df is None:
            return None
        return df.with_columns(pl.col("i").cast(pl.Utf8)).select("c", "n", "d", "i")

    cndi = _read_cndi("solve_data/cndi_ladder_set.csv")
    cndi_ann = _read_cndi("solve_data/cndi_ladder_ann_set.csv")
    cndi_cum = _read_cndi("solve_data/cndi_ladder_cum_set.csv")

    ci_cum = _read_renamed(provider, "solve_data/ci_ladder_cumulative.csv", {"commodity": "c", "tier": "i"})
    if ci_cum is not None:
        ci_cum = ci_cum.with_columns(pl.col("i").cast(pl.Utf8)).select("c", "i")

    ct_ann = _read_renamed(provider, "solve_data/commodity__tier_ann.csv", {"commodity": "c", "tier": "i"})
    if ct_ann is not None:
        ct_ann = ct_ann.with_columns(pl.col("i").cast(pl.Utf8)).select("c", "i")
    # commodity__tier_cum: the (commodity, tier) pairs of the cumulative ladder input.
    ct_cum = None
    cum_inp = _provider_get(provider, "input/commodity_ladder_cumulative", nonempty=True)
    if cum_inp is not None:
        ct_cum = (cum_inp.rename({"commodity": "c", "tier": "i"})
                  .with_columns(pl.col("i").cast(pl.Utf8))
                  .select("c", "i").unique())

    # ── Annual price / quantity (c, i, d) ──
    # A price that is no number stays null here: the ladder reader of the database names the tier
    # (_direct._commodity_co2._check_ladder_tiers_have_prices).
    p_ann_price = None
    p_ann_quantity = None
    ann = _provider_get(provider, "input/commodity_ladder_annual", nonempty=True)
    if ann is not None:
        ann = (ann.rename({"commodity": "c", "tier": "i", "period": "d"})
               .with_columns(pl.col("i").cast(pl.Utf8))
               .select("c", "i", "d", "price", "quantity"))
        p_ann_price = Param(("c", "i", "d"), ann.select("c", "i", "d", value=pl.col("price").cast(pl.Float64, strict=False)))
        p_ann_quantity = Param(("c", "i", "d"),
                               ann.select("c", "i", "d", value=pl.col("quantity").cast(pl.Float64)))

    # ── Cumulative price / quantity (c, i, d); d is null for a ladder without periods until over_run_periods ──
    p_cum_price = None
    p_cum_quantity = None
    cum = _provider_get(provider, "input/commodity_ladder_cumulative", nonempty=True)
    if cum is not None:
        cum = (cum.rename({"commodity": "c", "tier": "i", "period": "d"})
               .with_columns(pl.col("i").cast(pl.Utf8)))
        p_cum_price, p_cum_quantity = (
            Param(("c", "i", "d"), cum.select("c", "i", "d", value=pl.col(facet).cast(pl.Float64, strict=False)))
            for facet in ("price", "quantity"))

    # f_d_k[d]: share of period d simulated by the end of this solve (1 for a single solve).  The derived
    # pass also produces it; fixtures that skip that pass rely on this read.  The value column is Utf8.
    p_f_d_k = None
    fdk = _provider_get(provider, "solve_data/f_d_k.csv", nonempty=True)
    if fdk is not None and fdk.height > 0:
        fdk = (fdk.rename({"period": "d"})
               .with_columns(pl.col("value").cast(pl.Float64))
               .select("d", "value"))
        p_f_d_k = Param(("d",), fdk)

    # What the earlier solves of the run bought per tier and period; None on the first solve (counted as 0).
    from flextool.engine.preprocess.params._derived import ladder_realized_from_provider
    p_realized, p_realized_represented = ladder_realized_from_provider(provider)

    return dict(
        commodity_with_ladder=cwl,
        commodity_with_ladder_annual=cwla,
        commodity_with_ladder_cumulative=cwlc,
        cnd_ladder=cnd,
        cndi_ladder=cndi,
        cndi_ladder_ann=cndi_ann,
        cndi_ladder_cum=cndi_cum,
        ci_ladder_cumulative=ci_cum,
        commodity__tier_ann=ct_ann,
        commodity__tier_cum=ct_cum,
        p_ladder_ann_price=p_ann_price,
        p_ladder_ann_quantity=p_ann_quantity,
        p_ladder_cum_price=p_cum_price,
        p_ladder_cum_quantity=p_cum_quantity,
        p_commodity_unitsize=None,
        p_f_d_k=p_f_d_k,
        p_ladder_cum_realized_mwh=p_realized,
        p_ladder_cum_realized_represented=p_realized_represented,
    )


def over_run_periods(flex_data, sd: Path, provider) -> None:
    """The cumulative ladders over the periods of the run: ladder_run_periods and ladder_period_order, and p_ladder_cum_price
    / p_ladder_cum_quantity ``(c, i, d)`` of the commodities whose price_method selects them.

    A ladder per period gives tier i's price in period d and its total up to the end of d (rows of a period that the
    run does not solve stay and have no effect).  A ladder without a period has one price, for every period of the run,
    and one quantity for all of them: a total at the last one.  The order of the periods is that of time
    (``_ladder_periods.period_order``), per commodity: where the solves do not tell it, the ladder's own periods do."""
    from flextool.engine.preprocess._ladder_periods import period_order, run_periods_reached, solve_periods

    selected = getattr(flex_data, "commodity_with_ladder_cumulative", None)
    price, quantity = flex_data.p_ladder_cum_price, flex_data.p_ladder_cum_quantity
    flex_data.p_ladder_cum_price = flex_data.p_ladder_cum_quantity = None
    if not _has_rows(selected) or price is None:
        return
    flex_data.ladder_run_periods = run = run_periods_reached(sd, provider=provider)
    if run is None or run.height == 0:
        raise ValueError("_commodity_ladder: a cumulative price ladder needs the periods of the run "
                         "(_ladder_periods.run_periods_reached).")
    commodities = selected["c"].cast(pl.Utf8).to_list()
    price = price.frame.filter(pl.col("c").is_in(commodities))
    solves, order = solve_periods(provider), {}
    for c in commodities:
        listed = price.filter((pl.col("c") == c) & pl.col("d").is_not_null())["d"].cast(pl.Utf8)
        order[c] = period_order(run["d"].to_list(), solves, listed.unique(maintain_order=True).to_list())
    keys = ("c", "i", "d")
    periods = pl.DataFrame([(c, d) for c in commodities for d in order[c]], schema={"c": pl.Utf8, "d": pl.Utf8}, orient="row")
    flex_data.ladder_period_order = periods

    def over(rows: pl.DataFrame, of_all: pl.DataFrame) -> Param:
        """*rows* with each one without a period repeated for the periods *of_all* ``[c, d]`` of its commodity."""
        own = rows.filter(pl.col("d").is_not_null()).select(*keys, "value")
        left, right = align_join_dtypes(rows.filter(pl.col("d").is_null()).drop("d"), of_all, ["c"])
        spread = left.join(right, on="c", how="inner", maintain_order="left_right").select(*keys, "value")
        return Param(keys, pl.concat([own, spread.cast({k: own.schema[k] for k in keys})]))

    flex_data.p_ladder_cum_price = over(price, periods)
    if quantity is not None:
        flex_data.p_ladder_cum_quantity = over(quantity.frame.filter(pl.col("c").is_in(commodities)),
                                               periods.group_by("c", maintain_order=True).last())


def inherit_branch_periods(flex_data, provider) -> None:
    """Give the forecast branch periods of a stochastic solve their anchor period's ladders.

    Branch periods (period1_upper, …) are minted per solve, so no ladder row can be authored for them;
    they are the anchor period's possible futures, so the anchor's tier curve applies.  Price and quantity
    are inherited together, per commodity: a branch period that has a curve of its own for a commodity
    keeps it whole (inherit_anchor_period, group key c).  Only branch periods with ladder rows
    (cnd_ladder) are filled.  The quantity of a cumulative ladder is then the total up to the end of the period on the
    paths through that branch period.
    Runs on the final ladder Params: load_data and the direct-parameter pass (_direct.apply_direct_params_b, which
    overwrites them) both produce them.  No-op outside stochastic solves (no non-self period__branch pair).
    """
    cnd = getattr(flex_data, "cnd_ladder", None)
    if not _has_rows(cnd) or (pairs := branch_anchor_pairs(provider, cnd["d"].cast(pl.Utf8).unique())) is None:
        return
    for ladder in ("ann", "cum"):
        params = {name: p for name in (f"p_ladder_{ladder}_price", f"p_ladder_{ladder}_quantity")
                  if (p := getattr(flex_data, name, None)) is not None}
        if not params:
            continue
        parts = [p.frame.select("c", "i", "d", "value").with_columns(field=pl.lit(name)) for name, p in params.items()]
        both = inherit_anchor_period(pl.concat(parts, how="vertical"), pairs, group_keys=("c",))
        for name in params:
            setattr(flex_data, name, Param(
                ("c", "i", "d"), both.filter(pl.col("field") == name).select("c", "i", "d", "value")))


def drop_unlisted_tiers(flex_data) -> None:
    """A tier is sold only in the periods whose ladder lists it: the other cells leave the ladder sets.  Every listed
    tier has a price (the reader raises otherwise), so a cell without a price row is not listed; with a purchase
    variable it would be free and, without a quantity, unlimited."""
    for ladder in ("ann", "cum"):
        own = f"cndi_ladder_{ladder}"
        cells, price = getattr(flex_data, own, None), getattr(flex_data, f"p_ladder_{ladder}_price", None)
        if not _has_rows(cells) or price is None:
            continue
        on = ["c", "i", "d"]
        unlisted = join_aligned(cells, price.frame.select(on), on=on, how="anti")
        if unlisted.height == 0:
            continue
        for name in (own, "cndi_ladder"):
            setattr(flex_data, name, join_aligned(
                getattr(flex_data, name), unlisted, on=["c", "n", "d", "i"], how="anti"))


# ---------------------------------------------------------------------------
# Variables


def add_variables(b: _Build) -> None:
    """Declare v_trade when a commodity has a ladder."""
    if not b.has_ladder or not _has_rows(getattr(b.d, "cndi_ladder", None)):
        return

    # ─── VAR. ─── v_trade ────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_trade[c,n,d,i] ≥ 0   ∀ (c,n,d,i) ∈ cndi_ladder = cndi_ladder_ann ∪ cndi_ladder_cum
    # Purchase of commodity c at node n in period d in price tier i, in units of
    # the commodity unitsize: MWh = v_trade · commodity_unitsize[c].
    b.v_trade = b.m.add_var("v_trade", ("c", "n", "d", "i"), b.d.cndi_ladder, lower=0.0)


# ---------------------------------------------------------------------------
# Constraints


def _commodity_unitsize_param(d) -> Param:
    """commodity_unitsize[c]: the authored value, else 1.0 ("no value means 1") for each ladder commodity.

    The fill is per commodity: another commodity's authored unitsize must not leave a ladder commodity without
    a row (a missing row drops its v_trade from the balance, the tier caps and the objective).
    """
    ladder = d.commodity_with_ladder.select("c").unique()
    p = getattr(d, "p_commodity_unitsize", None)
    if p is None:
        return Param(("c",), ladder.with_columns(value=pl.lit(1.0)))
    authored = p.frame.select("c", pl.col("value").cast(pl.Float64))
    ladder, authored = align_join_dtypes(ladder, authored, ["c"])
    missing = ladder.join(authored.select("c"), on="c", how="anti").with_columns(value=pl.lit(1.0))
    return Param(("c",), pl.concat([authored, missing], how="vertical"))


def add_constraints(b: _Build) -> None:
    """commodity_ladder_balance and the tier caps, when a commodity has a ladder."""
    if b.v_trade is None:
        return
    _eq_ladder_balance(b)
    _eq_tier_cap_annual(b)
    _eq_tier_cap_cumulative(b)
    _eq_tier_cap_finished_period(b)


def _eq_ladder_balance(b: _Build) -> None:
    """commodity_ladder_balance: the tiers add up to the commodity bought in the period."""
    d, v_flow = b.d, b.v_flow

    # ─── EQ. ─── commodity_ladder_balance ────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_i v_trade[c,n,d,i] · commodity_unitsize[c]
    #   = Σ_{(p,n,k,c) ∈ flow_from_commodity_eff, t}
    #       (v_flow[p,n,k,d,t] · unitsize[p] · slope[p,d,t] + v_online[p,d,t] · section[p,d,t] · unitsize[p]) · w[d,t]
    #   + Σ_{(p,n,k,c) ∈ flow_from_commodity_noEff, t} v_flow[p,n,k,d,t] · unitsize[p] · w[d,t]
    #   − Σ_{(p,s,n,c) ∈ flow_to_commodity, t}         v_flow[p,s,n,d,t] · unitsize[p] · w[d,t]
    #   + Σ_{(p,n,c) ∈ startup_from_commodity, t} v_startup[p,d,t] · startup_energy[p,n,d] · unitsize[p]
    #       · timestep_weight[d,t]   (start-up energy, MWh per event: no step_duration; core._conversion._startup_draw)
    #   ∀ (c,n,d) ∈ cnd_ladder;   w = step_duration · timestep_weight
    # The period's net purchase of commodity c at node n (buy − sell, MWh) is split into price tiers.
    # The efficiency-arc term uses the shared fuel measure _eff_fuel_input (core/_conversion.py), so min_load_efficiency
    # units' part-load section fuel counts toward the tiers too, same as commodity_cost_eff / co2_price_eff
    # / the CO2 caps (#56) — before this fix a ladder commodity bought by such a unit was under-counted by
    # the part-load fuel.  A term is absent when its flow set is empty or there are no processes.
    from flextool.engine.model.core._conversion import _eff_fuel_input, _startup_draw

    rhs: dict = {}
    weight = d.p_step_duration * d.p_timestep_weight
    if v_flow is not None and _has_rows(d.flow_from_commodity_eff):
        idx = d.flow_from_commodity_eff.with_columns(n=pl.col("source")).select("p", "source", "sink", "c", "n")
        fuel = None
        for _key, term in _eff_fuel_input(b, idx):
            fuel = term if fuel is None else fuel + term
        rhs["buy_eff"] = Sum(fuel * weight, over=("p", "source", "sink", "t"))
    if v_flow is not None and _has_rows(d.flow_from_commodity_noEff):
        idx = d.flow_from_commodity_noEff.with_columns(n=pl.col("source")).select("p", "source", "sink", "c", "n")
        rhs["buy_noEff"] = Sum(Where(v_flow * d.p_unitsize, idx) * weight, over=("p", "source", "sink", "t"))
    if v_flow is not None and _has_rows(d.flow_to_commodity):
        idx = d.flow_to_commodity.with_columns(n=pl.col("sink")).select("p", "source", "sink", "c", "n")
        rhs["sell"] = -Sum(Where(v_flow * d.p_unitsize, idx) * weight, over=("p", "source", "sink", "t"))
    if b.has_startup_draw and _has_rows(getattr(d, "startup_from_commodity", None)):
        ladder_su = d.startup_from_commodity.filter(pl.col("c").is_in(d.commodity_with_ladder["c"].implode()))
        for key, term in _startup_draw(b, ladder_su):
            rhs[f"buy_startup_{key}"] = Sum(term * d.p_timestep_weight, over=("p", "t"))
    b.m.add_cstr(
        "commodity_ladder_balance",
        over      = d.cnd_ladder,
        sense     = "==",
        lhs_terms = {"trade": Sum(b.v_trade * _commodity_unitsize_param(d), over=("i",))},
        rhs_terms = rhs,
    )


def _eq_tier_cap_annual(b: _Build) -> None:
    """ladder_tier_cap_annual_roll: purchase per tier and period up to the tier's annual quantity."""
    d = b.d
    if not _has_rows(d.cndi_ladder_ann) or d.p_ladder_ann_quantity is None:
        return
    finite = d.p_ladder_ann_quantity.frame.filter(pl.col("value") < _INF_SENTINEL).select("c", "i", "d")
    cndi_ann_finite = d.cndi_ladder_ann.join(finite, on=["c", "i", "d"], how="inner")
    if cndi_ann_finite.height == 0:
        return

    # ─── EQ. ─── ladder_tier_cap_annual_roll ─────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_n v_trade[c,n,d,i] · commodity_unitsize[c]
    #   ≤  quantity_ann[c,i,d] · period_share[d] · f_d_k[d] − realized_ann[c,i,α(d)]
    #   ∀ (c,i,d) with (c,n,d,i) ∈ cndi_ladder_ann and quantity_ann[c,i,d] < 1e29
    #   split realization roll (d_period_path): the row on a branch period p_f sums the cells d ∈ {p, p_f} (p its
    #   base period: the jump, then the tail), each at its own weight; no row on p
    #   f_d_k[d] = (realized hours of α(d) from earlier solves + this solve's hours of d) / complete hours of α(d)
    #     (+ the jump hours of p for a branch period d = p_f of a split realization roll: the path's hours)
    #   α(d) = the period label of a forecast branch period d, d itself otherwise; period_share, f_d_k and the
    #   realized carry of a forecast come from α(d) unless it has its own row: every forecast continues from
    #   its period's realized history (the realization solve's carry)
    # quantity_ann is a per-YEAR amount (GMPL "per-year MWh"): period_share[d] scales it down to this
    # period's own share of the modelled year, matching the price term's inflation_op/period_share
    # annualisation (#89) — a 48h solve of a 48h period gets 48h/8760 of the annual tier, not the whole
    # year's worth.  f_d_k[d] (1 outside rolling) further scales it to the share of the period's own
    # hours reached by the end of this roll's horizon (f_d_k already measures exactly that — see
    # p_f_d_k_from_source) — the quantity allocated so far, as of this roll.  realized_ann[c,i,d] (the
    # same per-(c,i,d) carried-purchases Param the cumulative ladder uses, 0 when absent) is what
    # earlier rolls already bought against that allocation, so the remaining budget can never go
    # negative: an earlier roll could buy at most up to its own (earlier) horizon end and realized
    # only part of that (#143's fix applies here too — no clamp needed, the row is feasible by
    # construction instead of approximately-compliant). Unlimited tiers (quantity ≥ 1e29) get no row.
    # Branch periods of a stochastic solve use their anchor period's quantity (and price) unless they
    # have their own (inherit_branch_periods).  share, f_d_k and the realized carry of a forecast come from
    # α(d) unless it has its own row (branch_periods_inherit): every forecast continues from its period's
    # realized history (the realization solve's carry); without it a null share/fdk would clamp the
    # tier to 0, and a realized 0 would re-open the period's already-spent budget (#59).
    # Path rows (split realization roll, d_period_path): the row of a branch period p_f sums the purchases of its
    # base period p (the jump) and of p_f (the tail); p has no row.  f_d_k[p_f] counts the jump hours, so the RHS
    # is the path's allocation.
    share_frame = branch_periods_inherit(d, d.p_period_share.frame, ())
    fdk_frame = branch_periods_inherit(d, d.p_f_d_k.frame, ()) if d.p_f_d_k is not None else None
    realized_frame = (branch_periods_inherit(d, d.p_ladder_cum_realized_mwh.frame, ("c", "i"))
                      if d.p_ladder_cum_realized_mwh is not None else None)
    keys = cndi_ann_finite.select("c", "i", "d").unique()
    cap_df = (keys.join(d.p_ladder_ann_quantity.frame.rename({"value": "quantity"}), on=["c", "i", "d"], how="left")
              .join(share_frame.rename({"value": "share"}), on="d", how="left"))
    if fdk_frame is not None:
        cap_df = (cap_df.join(fdk_frame.rename({"value": "fdk"}), on="d", how="left")
                  .with_columns(pl.col("fdk").fill_null(1.0)))
    else:
        cap_df = cap_df.with_columns(fdk=pl.lit(1.0))
    cap_df = cap_df.with_columns(cap=pl.col("quantity") * pl.col("share") * pl.col("fdk"))
    if realized_frame is not None:
        cap_df = (cap_df.join(realized_frame.rename({"value": "realized"}),
                              on=["c", "i", "d"], how="left")
                  .with_columns(pl.col("realized").fill_null(0.0)))
    else:
        cap_df = cap_df.with_columns(realized=pl.lit(0.0))
    cap_df = cap_df.with_columns(value=pl.col("cap") - pl.col("realized")).select("c", "i", "d", "value")
    trade = Sum(Where(b.v_trade * _commodity_unitsize_param(d), cndi_ann_finite), over=("n",))
    if (path := d_period_path(b, "ladder_tier_cap_annual_roll")) is not None:
        trade, keys = on_paths(trade, path), path_rows(keys, path)
    b.m.add_cstr(
        "ladder_tier_cap_annual_roll",
        over      = keys,
        sense     = "<=",
        lhs_terms = {"trade": trade},
        rhs_terms = {"cap": Param(("c", "i", "d"), cap_df)},
    )


def _branch_anchors(d) -> dict[str, str]:
    """``{forecast branch period: its period}``."""
    pairs = _period_branch_pairs(d)
    return dict(pairs.select(pl.col("br", "anchor").cast(pl.Utf8)).iter_rows()) if pairs is not None else {}


def _represented_weights(d, periods: "list[str]") -> dict[str, float]:
    """``{d: years_represented[d] / period_share[d]}``: the MWh of real years that one MWh of the period's solved steps
    stands for, as ``co2_max_total`` weighs emissions.  A forecast branch period has its period's share and years unless
    it has its own."""
    def values(param) -> dict[str, float]:
        rows = branch_periods_inherit(d, param.frame.select("d", "value"), ())
        return dict(rows.select(pl.col("d").cast(pl.Utf8), pl.col("value").cast(pl.Float64)).iter_rows())

    share = values(d.p_period_share)
    years = getattr(d, "p_years_represented_d", None)
    years = values(years) if years is not None else {}
    return {p: years.get(p, 1.0) / share[p] for p in periods}


def _finite_totals(d) -> dict[tuple[str, str], dict[str, float]]:
    """``{(c, i): {period: Q[c, i, d]}}``: the finite totals of the tiers bought in this solve."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    if not (_has_rows(d.ci_ladder_cumulative) and _has_rows(d.cndi_ladder_cum)) or d.p_ladder_cum_quantity is None:
        return out
    rows = d.p_ladder_cum_quantity.frame.select(pl.col("c", "i", "d").cast(pl.Utf8), "value").sort("c", "i", "d")
    tiers = set(d.ci_ladder_cumulative.select(pl.col("c", "i").cast(pl.Utf8)).iter_rows())
    for c, i, period, total in rows.iter_rows():
        if total < _INF_SENTINEL and (c, i) in tiers:
            out.setdefault((c, i), {})[period] = total
    return out


def _represented_purchases(d) -> dict[tuple[str, str], dict[str, float]]:
    """``{(c, i): {period: R[c, i, d]}}``: what the earlier solves of the run bought, in the MWh it stands for (the
    weight of the solve that realized it)."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    if d.p_ladder_cum_realized_represented is not None:
        rows = d.p_ladder_cum_realized_represented.frame.select(pl.col("c", "i", "d").cast(pl.Utf8), "value")
        for c, i, period, value in rows.iter_rows():
            out.setdefault((c, i), {})[period] = value
    return out


def _remaining_totals(limits: "list[tuple[int, float]]", periods: "list[str]", years: "dict[str, float]",
                      reached: "dict[str, float]", bought: "dict[str, float]", held: "set[int]") -> dict[int, float]:
    """``{k: max(0, A_k − Σ_{d ≤ k} R[d])}`` of one tier, for the positions k of its totals that get a row in this
    solve (the EQ. header of :func:`_eq_tier_cap_cumulative`).  *periods*: those of the run in the order of the
    ladder; *limits* ``(k, Q_k)`` in that order; *bought* ``{period: R}``; *held*: the positions of the periods in which
    this solve's purchases count."""
    out: dict[int, float] = {}
    allowed, previous, start = 0.0, 0.0, 0
    for k, total in limits:
        stretch = range(start, k + 1)
        length = sum(years[periods[j]] for j in stretch)
        share = sum(years[periods[j]] * reached[periods[j]] for j in stretch) / length if length > 0.0 else 1.0
        allowed += (total - previous) * share
        if min(held) <= k and any(j in held or periods[j] in bought for j in stretch):
            out[k] = max(0.0, allowed - sum(bought.get(periods[j], 0.0) for j in range(k + 1)))
        previous, start = total, k + 1
    return out


def _eq_tier_cap_cumulative(b: _Build) -> None:
    """ladder_tier_cap_cumulative_roll[_path]: purchase per tier from the start of the run up to the end of a period,
    in the MWh it stands for, up to the tier's total; one row per scenario path under recourse."""
    d = b.d
    if not (totals := _finite_totals(d)):
        return
    order: dict[str, list[str]] = {}
    for c, period in d.ladder_period_order.select(pl.col("c", "d").cast(pl.Utf8)).iter_rows():
        order.setdefault(c, []).append(period)
    position = {c: {p: k for k, p in enumerate(periods)} for c, periods in order.items()}
    years, reached = (dict(d.ladder_run_periods.select(pl.col("d").cast(pl.Utf8), col).iter_rows())
                      for col in ("years", "reached"))
    anchor = _branch_anchors(d)
    sold = d.cndi_ladder_cum.select(pl.col("c", "i", "d").cast(pl.Utf8)).unique().sort("c", "i", "d")
    left = dict(d.ladder_run_periods.select(pl.col("d").cast(pl.Utf8), "weight").iter_rows())
    weight = {p: w * left[anchor.get(p, p)] for p, w in _represented_weights(d, sorted(set(sold["d"]))).items()}
    # A purchase in a period of weight 0 counts nothing: no term.
    weight = {p: w for p, w in weight.items() if w > 0.0}
    if not weight:
        return
    largest = max(weight.values())

    # ─── EQ. ─── ladder_tier_cap_cumulative_roll[_path] ──────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{n, d ≤ D (, d ∈ leaf)} (w[d] / W) · v_trade[c,n,d,i] · commodity_unitsize[c]
    #   ≤ max(0, A[c,i,D] − Σ_{d ≤ D} R[c,i,d]) / W
    #   ∀ (c,i,D) with a finite total Q[c,i,D] (quantity_cum) whose stretch holds a period of this solve with w > 0, or
    #     a later one in which an earlier solve bought (, leaf ∈ d_leaf when v_trade spans >1 leaf)
    #   w[d] = years_represented[d] / period_share[d] · weight[d];  W = max w[d] over the solve's periods (no rows when
    #     it is 0);  weight[d] = 1, but for a period that this solve does not realize and that earlier solves realized
    #     hours of: the hours still to be realized over the solve's own hours of it, as shares of the period; 0 when
    #     none are left (ladder_run_periods)
    #   A[c,i,D_k] = Σ_{j ≤ k} (Q[c,i,D_j] − Q[c,i,D_{j−1}]) · F_j;  the stretch j: the periods after D_{j−1} up to D_j
    #   F_j = Σ_{d ∈ stretch j} years[d] · reached[d] / Σ_{d ∈ stretch j} years[d]     (1 when the years add up to 0)
    #     over the periods of the run (ladder_run_periods), whether or not this solve holds them
    #   R[c,i,d] = MWh of tier i that earlier solves realized in d, times the w[d] of the solve that realized it
    # Up to the end of period D (the row's index), tier i sells at most its total: a ladder per period gives the total
    # of each period, one number for the whole run stands at the last period that the run solves.  A purchase counts for
    # the time it stands for, as emissions do in co2_max_total: the MWh of the solved steps scaled up to the whole year
    # and to the years the period represents (w).  W only scales the row; with one period the coefficients are the unit
    # sizes.  The order "≤" of the periods is that of time, per commodity (ladder_period_order): the order inside the
    # solves, then that of the ladder's own periods, then that of the run; a forecast branch period stands where its
    # period does.
    # What earlier solves realized counts in full, with the weight it was bought at (R).  Hours of it that this solve
    # holds again are only planned: their purchase is not realized a second time, so it uses nothing (weight; its own
    # limit is ladder_tier_cap_finished_period).
    # A solve that does not reach every period of the run (a roll, a nested solve, one solve of a sequence) may use the
    # part of the total that belongs to the time reached so far, by the years the periods represent (A), less what
    # earlier solves realized (R), so what they left unused moves on.  A grows with the time reached and earlier
    # solves bought within a smaller A, so the difference is negative only when an earlier solve looked further ahead
    # than this one and used more than A allows now: nothing is left then (max(0, …)) until the share catches up.
    # Without the carry each roll would get the whole allowance again (#89, #143).
    # _path (#58): under recourse one row per scenario path, over the path's own periods and the shared ones before the
    # reveal; every path has the whole remaining allowance (the forecasts are alternatives, not more years), by the
    # totals of its own branch periods (inherit_branch_periods).  No branch weight on the row: the branch weights belong
    # to the objective.  Unlimited totals get no row.
    bought = _represented_purchases(d)
    for (c, i), rows in bought.items():
        if (c, i) in totals and any(v is None for v in rows.values()):
            raise ValueError(
                f"_commodity_ladder: the realized purchases of commodity {c!r}, tier {i!r} have no years_represented / "
                "period_share weighted value ('represented' of the carrier cumulative_commodity); the remaining total "
                "cannot be computed.")
    d_leaf = getattr(d, "d_leaf", None)
    paths: dict[str, set[str]] = {}
    if _has_rows(d_leaf):
        for p, leaf in d_leaf.select(pl.col("d", "leaf").cast(pl.Utf8)).iter_rows():
            if p in weight:
                paths.setdefault(leaf, set()).add(p)
    # {(c, i, D, leaf): right-hand side}, by the totals of the path's own branch periods.
    remaining: dict[tuple[str, str, str, str], float] = {}
    for leaf, on_path in sorted(paths.items() or {"": set(weight)}.items()):
        for (c, i), tier in totals.items():
            names = order[c]
            held = {position[c][anchor.get(p, p)] for p in weight}
            label = {position[c][anchor[p]]: p for p in on_path if p in anchor}
            limits = [(k, tier[key]) for k, p in enumerate(names) if (key := label.get(k, p)) in tier]
            for (k0, q0), (k1, q1) in zip(limits, limits[1:]):
                if q1 < q0:
                    raise FlexToolConfigError(
                        f"commodity '{c}', parameter 'price_ladder_cumulative': the quantity of tier '{i}' falls from "
                        f"{q0:g} ({label.get(k0, names[k0])}) to {q1:g} ({label.get(k1, names[k1])}). A quantity per "
                        "period is the total from the start of the model to the end of that period, so it cannot fall. "
                        "For a quantity per year use price_ladder_annual.")
            for k, left in _remaining_totals(limits, names, years, reached, bought.get((c, i), {}), held).items():
                remaining[c, i, names[k], leaf] = left / largest
    sold_in: dict[tuple[str, str], list[str]] = {}
    for c, i, p in sold.iter_rows():
        if p in weight:
            sold_in.setdefault((c, i), []).append(p)
    terms = [(c, i, last, p) for c, i, last in dict.fromkeys(key[:3] for key in remaining)
             for p in sold_in.get((c, i), ()) if position[c][anchor.get(p, p)] <= position[c][last]]
    if not terms:
        return
    schema = b.v_trade.frame.schema
    dims = ["c", "i", "d_last"]
    cast = [pl.col("c").cast(schema["c"]), pl.col("i").cast(schema["i"]), pl.col("d_last").cast(schema["d"])]
    cells = pl.DataFrame(terms, schema=[*dims, "d"], orient="row").with_columns(*cast, pl.col("d").cast(schema["d"]))
    is_path, over, mask = leaf_rows(cells, tuple(dims), b.v_trade, d_leaf)
    if is_path and (lost := set(weight) - set().union(*paths.values())):
        raise ValueError(f"_commodity_ladder: period(s) {sorted(lost)} of the solve lie on no scenario path (d_leaf); "
                         "the lineage frames are incomplete.")
    cap = pl.DataFrame([(*key, left) for key, left in remaining.items()], schema=[*dims, "leaf", "value"],
                       orient="row").with_columns(*cast)
    if is_path:
        # A path whose own ladder sets no total at the end of the period has no row there.
        dims.append("leaf")
        cap = cap.with_columns(pl.col("leaf").cast(over.schema["leaf"])).join(over, on=dims, how="semi")
        mask = mask.join(cap, on=dims, how="semi")
    else:
        cap = cap.unique(subset=dims, keep="first", maintain_order=True).join(over, on=dims, how="semi")
    factor = {p: w / largest for p, w in weight.items()}
    cells = mask.select(*dims, "d", value=pl.col("d").cast(pl.Utf8).replace_strict(factor, return_dtype=pl.Float64))
    b.m.add_cstr(
        "ladder_tier_cap_cumulative_roll_path" if is_path else "ladder_tier_cap_cumulative_roll",
        over      = cap.select(dims),
        sense     = "<=",
        lhs_terms = {"trade": Sum(b.v_trade * _commodity_unitsize_param(d) * Param((*dims, "d"), cells),
                                  over=("n", "d"))},
        rhs_terms = {"cap": Param(tuple(dims), cap.select(*dims, "value"))},
    )


def _eq_tier_cap_finished_period(b: _Build) -> None:
    """ladder_tier_cap_finished_period: what a solve plans again in a period that earlier solves have finished, up to what
    they bought there."""
    d = b.d
    if not (totals := _finite_totals(d)):
        return
    finished = set(d.ladder_run_periods.filter(pl.col("weight") == 0.0)["d"].cast(pl.Utf8).to_list())
    anchor = _branch_anchors(d)
    cells = [(c, i, p) for c, i, p in d.cndi_ladder_cum.select(pl.col("c", "i", "d").cast(pl.Utf8)).unique().iter_rows()
             if (c, i) in totals and anchor.get(p, p) in finished]
    weight = _represented_weights(d, sorted({p for _c, _i, p in cells}))
    bought = _represented_purchases(d)

    # ─── EQ. ─── ladder_tier_cap_finished_period ─────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_n v_trade[c,n,d,i] · commodity_unitsize[c]  ≤  R[c,i,α(d)] / w[d]
    #   ∀ (c,i,d) of a tier with a finite total, d a period of this solve whose hours earlier solves have all realized
    #     (weight 0 in ladder_run_periods) and w[d] > 0
    #   R, w as in ladder_tier_cap_cumulative_roll, w without weight[d];  α(d) = the period of a forecast branch period
    # A solve that holds a finished period again plans it anew, and nothing of that plan is realized.  Its purchases use
    # no quota there (ladder_tier_cap_cumulative_roll), so this row keeps them to what was bought: more would reach the
    # periods that the solve does realize through a storage, and the total would be exceeded in effect.  What earlier
    # solves realized in the period stays feasible.
    rows = [(c, i, p, bought.get((c, i), {}).get(anchor.get(p, p), 0.0) / weight[p]) for c, i, p in cells if weight[p] > 0.0]
    if not rows:
        return
    schema = b.v_trade.frame.schema
    cap = pl.DataFrame(rows, schema=["c", "i", "d", "value"], orient="row").with_columns(
        pl.col(k).cast(schema[k]) for k in ("c", "i", "d")).sort("c", "i", "d")
    b.m.add_cstr(
        "ladder_tier_cap_finished_period",
        over      = cap.select("c", "i", "d"),
        sense     = "<=",
        lhs_terms = {"trade": Sum(Where(b.v_trade * _commodity_unitsize_param(d), cap.select("c", "i", "d")), over=("n",))},
        rhs_terms = {"cap": Param(("c", "i", "d"), cap)},
    )


# ---------------------------------------------------------------------------
# Objective


def _branch_weight(d) -> Param | None:
    """bw[d]: the stochastic branch weight of each ladder period; None when there are no branch weights.

    pdt_branch_weight (the weight of every other operational cost, in b.op_factor) reduced to one value
    per period.  The tiers are bought per period, so the weight must be the same for every t of a period.
    It is: reveals happen only at the first step of a period (create_stochastic_periods rejects anything
    else) or, in a split realization roll, at the end of the jump, where the label keeps the jump at weight 1
    and every branch period gets the same rest of the period, so all members of a sibling cohort share the
    same t set and the weight denominator is the same for every t.  A change that breaks
    this makes a period's weight vary over t, and the build raises instead of guessing a weight.  Ladder
    periods without dt rows (v_trade is 0 there) get 1.0.
    """
    pdt_bw = getattr(d, "pdt_branch_weight", None)
    if pdt_bw is None:
        return None
    periods = d.cnd_ladder.select("d").unique()
    per_d = (pdt_bw.frame.group_by("d")
             .agg(pl.col("value").min().alias("lo"), pl.col("value").max().alias("hi"))
             .with_columns(pl.col("d").cast(periods.schema["d"], strict=False)))
    if per_d["d"].null_count() > 0:
        raise ValueError("_commodity_ladder: a period of pdt_branch_weight is not in the ladder's period "
                         "vocabulary.")
    from flextool.engine.preprocess._step_relations import in_solve_order
    varying = in_solve_order(per_d.filter(pl.col("lo") != pl.col("hi")), d.dt)["d"].cast(pl.Utf8).to_list()
    if varying:
        raise ValueError(f"_commodity_ladder: the stochastic branch weight varies within period(s) {varying}; "
                         "a ladder purchase is per period and needs one weight per period.")
    frame = (periods.join(per_d.select("d", value=pl.col("lo")), on="d", how="left")
             .with_columns(pl.col("value").fill_null(1.0))
             .sort("d"))
    return Param(("d",), frame)


def objective_terms(b: _Build) -> Expr | None:
    """Price of the ladder purchases."""
    if b.v_trade is None:
        return None
    d = b.d

    # ─── OBJ. ─── commodity ladder ───────────────────────────────────────────
    # names: commodity_ladder_cost
    # ─────────────────────────────────────────────────────────────────────────
    # + Σ_{(c,n,d,i) ∈ cndi_ladder_cum} v_trade[c,n,d,i] · cu[c] · price_cum[c,i,d]
    #                                   · inflation_op[d] / period_share[d] · bw[d]
    # + Σ_{(c,n,d,i) ∈ cndi_ladder_ann} v_trade[c,n,d,i] · cu[c] · price_ann[c,i,d]
    #                                   · inflation_op[d] / period_share[d] · bw[d]
    #   cu = commodity_unitsize;  bw[d] = branch_weight[d,t], the same for every t of d (factor 1 outside
    #   stochastic solves)
    # Each tier's purchase at its price, annualised per period and weighted by the probability of the
    # period's branch, as w_op weights the other operational costs.  v_trade is already a period sum, so
    # no step duration or timestep weight enters; a period whose branch weight varies over t raises.
    traded = b.v_trade * _commodity_unitsize_param(d)
    annualization = d.p_inflation_op / d.p_period_share
    bw = _branch_weight(d)
    if bw is not None:
        annualization = annualization * bw
    obj = None
    if _has_rows(d.cndi_ladder_cum) and d.p_ladder_cum_price is not None:
        obj = Sum(Where(traded, d.cndi_ladder_cum) * d.p_ladder_cum_price * annualization)
    if _has_rows(d.cndi_ladder_ann) and d.p_ladder_ann_price is not None:
        term = Sum(Where(traded, d.cndi_ladder_ann) * d.p_ladder_ann_price * annualization)
        obj = term if obj is None else obj + term
    return obj
