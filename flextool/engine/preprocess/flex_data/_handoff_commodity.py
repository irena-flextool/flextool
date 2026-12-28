"""The simulated hours and the ladder commodity a solve realized: its parts of the run's realized totals."""

from __future__ import annotations

from pathlib import Path
import polars as pl
from flextool.engine.preprocess.flex_data._readers import _provider_has, _provider_read
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.flex_data._handoff_inputs import _realized_dispatch_frame, _step_duration_frame


def sim_hours_realized_increment(
    sd: Path, *, flex_data: "FlexData | None" = None, provider: "object | None" = None,
) -> "pl.DataFrame | None":
    """The hours the solve realized per period, ``[period, p_ladder_cum_sim_hours]``: its part of the run's realized
    simulated hours (``solve._realized_timeline``, quantity ``sim_hours``; the ladder and the CO2 caps read the
    total); None without a realized step.

      this_roll_hrs[d] = Σ_t hours[d, t]   for (d, t) ∈ realized_dispatch

    hours[d, t]: the step duration, weighted by unequal ``timeset_weights`` (``_period_reach.counted_hours``).

    ``realized_dispatch`` holds no cell of a stochastic fan: the period label (the original period name) has no
    dispatch and the forecast branches are never realized.  A fan's realized hours come only from the realization
    solve's own extraction (its period has the real name); a committed window in a forecasts-only fan that a later
    solve continues from raises before the LP (``_realization.check_committed_window_realized``), never a silent 0.
    """
    this_roll_hrs: dict[str, float] = {}
    realized: set[tuple[str, str]] = set()
    rd_df = _realized_dispatch_frame(sd, flex_data, provider=provider)
    if rd_df is not None and rd_df.height > 0 and {"period", "step"}.issubset(rd_df.columns):
        for r in rd_df.iter_rows(named=True):
            realized.add((str(r["period"]), str(r["step"])))
    if realized:
        sd_df = _step_duration_frame(sd, flex_data, provider=provider)
        if sd_df is not None and sd_df.height > 0:
            d_col = "period" if "period" in sd_df.columns else (
                "d" if "d" in sd_df.columns else None)
            t_col = "time" if "time" in sd_df.columns else (
                "step" if "step" in sd_df.columns else (
                    "t" if "t" in sd_df.columns else None))
            v_col = "value" if "value" in sd_df.columns else (
                "p_step_duration" if "p_step_duration" in sd_df.columns else None
            )
            if d_col is not None and t_col is not None and v_col is not None:
                from flextool.engine.preprocess._period_reach import counted_hours

                sd_df = counted_hours(provider, sd_df.select(d=d_col, t=t_col, value=v_col))
                for r in sd_df.iter_rows(named=True):
                    key = (str(r["d"]), str(r["t"]))
                    if key in realized:
                        try:
                            this_roll_hrs[key[0]] = this_roll_hrs.get(key[0], 0.0) + float(r["value"])
                        except (TypeError, ValueError):
                            continue
    if not this_roll_hrs:
        return None
    return pl.DataFrame(sorted(this_roll_hrs.items()), schema=["period", "p_ladder_cum_sim_hours"], orient="row")


def ladder_realized_shares(sol, flex_data: "FlexData | None") -> dict[tuple[str, str, str], float]:
    """``{(commodity, node, period): share}``: the part of the solve's ladder purchase of each period (``v_trade``, one
    per period over the solve's steps) that its realized steps draw, for the purchases with a realized draw.  The run's
    realized ladder total (:func:`commodity_realized_increment`) and the ladder purchase in the results
    (``process_outputs``, ``VariableSpec.realized_part``) both count it so, every tier in this proportion::

        share[c,n,d] = clamp(Σ_{t: (d,t) ∈ realized_dispatch} draw[c,n,d,t] / Σ_i v_trade[c,n,d,i] · unitsize[c], 0, 1)

    ``draw`` is the step's net purchase, the right-hand side of ``commodity_ladder_balance`` per step
    (:func:`~flextool.engine.preprocess.emit._commodity_node_draw.commodity_node_draw` with weight 1); a solve that
    realizes all its steps of the period has share 1 exactly.  Clamped: a realized draw
    above the purchase (the node sold to in the unrealized steps) would hand the next roll more than a tier's cap, and
    a negative one (sold to in the realized steps) a negative purchase.  ``realized_dispatch`` holds no cell of a
    stochastic fan (:func:`sim_hours_realized_increment`): a fan's purchases are counted by the realization solve.
    """
    from flextool.engine.input._axis_enums import alias_to_axis
    from flextool.engine.preprocess.emit._commodity_node_draw import commodity_node_draw

    if sol is None or flex_data is None or "v_trade" not in getattr(sol, "_vars", {}):
        return {}
    cnd = getattr(flex_data, "cnd_ladder", None)
    realized = getattr(flex_data, "realized_dispatch", None)
    if cnd is None or cnd.height == 0 or realized is None or realized.height == 0:
        return {}
    unitsize = _ladder_unitsize(flex_data)
    bought: dict[tuple[str, str, str], float] = {}
    for c, n, d, v in sol.value("v_trade").select(
            pl.col("c").cast(pl.Utf8), pl.col("n").cast(pl.Utf8), pl.col("d").cast(pl.Utf8),
            pl.col("value").cast(pl.Float64)).iter_rows():
        bought[c, n, d] = bought.get((c, n, d), 0.0) + v * unitsize.get(c, 1.0)
    cn = cnd.select("c", "n").unique()
    weight = cn.select("c").unique().with_columns(content=pl.lit(1.0))
    dt = realized.select(alias_to_axis("period", "d"), alias_to_axis("step", "t")).unique()
    draw = commodity_node_draw(flex_data, sol, cn, weight, dt, measure="ladder_realized_shares")
    # A period whose every step the solve realizes: all of the purchase, exactly (not a ratio of two sums).
    steps = getattr(flex_data, "p_step_duration", None)
    whole: set[str] = set()
    if steps is not None:
        solved = steps.frame.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)).unique()
        done = dt.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8))
        open_d = set(solved.join(done, on=["d", "t"], how="anti")["d"].to_list())
        whole = set(done["d"].to_list()) - open_d
    shares: dict[tuple[str, str, str], float] = {
        key: 1.0 for key, total in bought.items() if key[2] in whole and total > 0.0}
    for c, n, d, mwh in (draw.group_by("c", "attr_node", "period")
                         .agg(pl.col("contribution").sum())
                         .select(pl.col("c").cast(pl.Utf8), pl.col("attr_node").cast(pl.Utf8),
                                 pl.col("period").cast(pl.Utf8), "contribution").iter_rows()):
        total = bought.get((c, n, d), 0.0)
        if d not in whole and total > 0.0 and mwh > 0.0:
            shares[c, n, d] = min(mwh / total, 1.0)
    return shares


def _ladder_unitsize(flex_data) -> dict[str, float]:
    """``{commodity: unitsize}`` of the authored ``p_commodity_unitsize`` (1.0, the default, where absent)."""
    unitsize: dict[str, float] = {}
    cu = getattr(flex_data, "p_commodity_unitsize", None) if flex_data is not None else None
    cu_df = cu.frame if cu is not None else None
    if cu_df is not None and cu_df.height > 0:
        c_col = "commodity" if "commodity" in cu_df.columns else (
            "c" if "c" in cu_df.columns else "name")
        v_col = "value" if "value" in cu_df.columns else "p_commodity_unitsize"
        if c_col in cu_df.columns and v_col in cu_df.columns:
            for r in cu_df.iter_rows(named=True):
                try:
                    unitsize[str(r[c_col])] = float(r[v_col])
                except (TypeError, ValueError):
                    continue
    return unitsize


def commodity_realized_increment(
    sol, sd: Path, *, flex_data: "FlexData | None" = None, provider: "object | None" = None,
) -> "pl.DataFrame | None":
    """The commodity the solve bought per finite ladder tier and period, ``[commodity, tier, period,
    p_ladder_cum_realized_mwh, represented]``: its part of the run's realized ladder purchases
    (``solve._realized_timeline``, quantity ``commodity``); None without ``v_trade``, a finite tier or a realized
    purchase.

      this_roll[c, i, d] = Σ_n v_trade[c, n, d, i] × unitsize[c] × share[c, n, d]     (:func:`ladder_realized_shares`)

    in MWh of the sampled hours (the annual tier cap's carry).  ``represented`` is the same purchase ×
    ``years_represented[d] / period_share[d]`` of THIS solve, the weight its cumulative tier cap gave it; computed here
    because a later solve need not hold the period (``_co2_accumulators.with_represented``).

    Restricted to the finite tiers (``ci_ladder_cumulative`` and the annual ladder's tiers, without the infinity
    sentinel): a non-finite tier's cap never binds.
    """
    if sol is None or "v_trade" not in getattr(sol, "_vars", {}):
        return None

    # Finite ladder tiers — cumulative restriction set.  Prefer in-memory ``flex_data.ci_ladder_cumulative`` over the workdir
    # CSV when supplied.
    #
    # Also filter by quantity to mirror the legacy
    # ``_load_finite_ladder_tiers``:
    # tiers with the ``1e30`` infinity sentinel (quantity >= 1e29) are
    # dropped because their cap never binds and a 0-valued accumulator
    # row carries no semantic content.  Without this filter
    # infinity-sentinel tiers like ``coal,2`` leak into the carrier with
    # 0.0 values and breach the test invariant in
    # ``tests/test_commodity_ladder_rolling.py``.
    #
    # Additionally union annual-ladder tiers from
    # ``commodity__tier_ann``.  Annual fixtures may have an EMPTY
    # ``ci_ladder_cumulative`` (no cumulative ladder commodities) but
    # still need accumulator rows — the legacy
    # ``_load_finite_ladder_tiers`` reads BOTH
    # ``commodity_ladder_cumulative`` and ``commodity_ladder_annual``
    # for this same reason.
    finite_tiers: set[tuple[str, str]] = set()
    cilc_df = None
    if flex_data is not None and getattr(flex_data, "ci_ladder_cumulative", None) is not None:
        cilc_df = flex_data.ci_ladder_cumulative
    else:
        cilc_path = sd / "ci_ladder_cumulative.csv"
        if _provider_has(provider, "solve_data/ci_ladder_cumulative", cilc_path):
            try:
                cilc_df = _provider_read(provider, "solve_data/ci_ladder_cumulative", cilc_path)
            except pl.exceptions.NoDataError:
                cilc_df = None
    if cilc_df is not None and cilc_df.height > 0:
        # FlexData carries (c, i); the CSV carries (commodity, tier).
        c_col = "commodity" if "commodity" in cilc_df.columns else "c"
        i_col = "tier" if "tier" in cilc_df.columns else "i"
        if c_col in cilc_df.columns and i_col in cilc_df.columns:
            for r in cilc_df.iter_rows(named=True):
                finite_tiers.add((str(r[c_col]), str(r[i_col])))

    # Annual-ladder tier set (commodity__tier_ann) — additive.
    cta_df = None
    if flex_data is not None and getattr(flex_data, "commodity__tier_ann", None) is not None:
        cta_df = flex_data.commodity__tier_ann
    else:
        cta_path = sd / "commodity__tier_ann.csv"
        if _provider_has(provider, "solve_data/commodity__tier_ann", cta_path):
            try:
                cta_df = _provider_read(provider, "solve_data/commodity__tier_ann", cta_path)
            except pl.exceptions.NoDataError:
                cta_df = None
    if cta_df is not None and cta_df.height > 0:
        c_col = "commodity" if "commodity" in cta_df.columns else "c"
        i_col = "tier" if "tier" in cta_df.columns else "i"
        if c_col in cta_df.columns and i_col in cta_df.columns:
            for r in cta_df.iter_rows(named=True):
                finite_tiers.add((str(r[c_col]), str(r[i_col])))

    if not finite_tiers:
        return None

    # Drop infinity-sentinel tiers (quantity >= 1e29).  The
    # quantity column lives on ``input/commodity_ladder_cumulative`` and
    # ``input/commodity_ladder_annual``; a tier is "finite" if either
    # source carries a finite quantity for it (the annual cap evaluates
    # per period, so any finite-cap period qualifies the tier).
    _INFINITE_TIER_THRESHOLD = 1e29
    qty_finite: set[tuple[str, str]] = set()
    for prov_key, csv_path in (
        ("input/commodity_ladder_cumulative",
         (Path(sd).parent / "input" / "commodity_ladder_cumulative.csv")),
        ("input/commodity_ladder_annual",
         (Path(sd).parent / "input" / "commodity_ladder_annual.csv")),
    ):
        qdf = None
        if _provider_has(provider, prov_key, csv_path):
            try:
                qdf = _provider_read(provider, prov_key, csv_path)
            except pl.exceptions.NoDataError:
                qdf = None
        if qdf is None or qdf.height == 0:
            continue
        if not {"commodity", "tier", "quantity"}.issubset(qdf.columns):
            continue
        for r in qdf.iter_rows(named=True):
            c, i = str(r["commodity"]), str(r["tier"])
            try:
                q = float(r["quantity"])
            except (TypeError, ValueError):
                continue  # not a number: no finite cap
            if q != q or q >= _INFINITE_TIER_THRESHOLD:
                continue
            qty_finite.add((c, i))
    if qty_finite:
        finite_tiers = finite_tiers & qty_finite
    if not finite_tiers:
        return None

    shares = ladder_realized_shares(sol, flex_data)
    unitsize = _ladder_unitsize(flex_data)

    # v_trade extraction — schema from _commodity_ladder.add_variables.
    v_trade_df = sol.value("v_trade")
    this_roll: dict[tuple[str, str, str], float] = {}
    if v_trade_df is not None and v_trade_df.height > 0:
        for r in v_trade_df.iter_rows(named=True):
            c, n, i, d = str(r["c"]), str(r["n"]), str(r["i"]), str(r["d"])
            v = float(r["value"])
            if (c, i) not in finite_tiers:
                continue
            share = shares.get((c, n, d))
            if share is None:
                continue
            us = unitsize.get(c, 1.0)
            key = (c, i, d)
            this_roll[key] = this_roll.get(key, 0.0) + v * us * share

    if not this_roll:
        return None
    from flextool.engine.preprocess.emit._co2_accumulators import with_represented

    return with_represented(pl.DataFrame(
        [(c, i, d, v) for (c, i, d), v in sorted(this_roll.items())],
        schema={"commodity": pl.Utf8, "tier": pl.Utf8, "period": pl.Utf8,
                "p_ladder_cum_realized_mwh": pl.Float64},
        orient="row",
    ), flex_data, "p_ladder_cum_realized_mwh")
