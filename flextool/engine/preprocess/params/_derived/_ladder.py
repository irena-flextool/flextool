"""The commodity price ladder (``p_f_d_k``, the realized purchases) and
:func:`apply_derived_g`."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._axis_enums import cast_frame_axes, get_global_axis_enums, rename_to_axis
from flextool.engine.input._constants import HOURS_PER_YEAR
from flextool.engine.preprocess.params._branch import branch_periods_inherit_carry

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource
    from flextool.engine.preprocess._solve_context import SolveContext

from flextool.engine.preprocess.params._derived._scope import (
    _provider_has_key,
    _provider_frame,
    _read_active_solve,
    _try_param,
)
from flextool.engine.preprocess.params._derived._delay import apply_delay_params
from flextool.engine.preprocess.params._derived._reserves import prundt_from_source
from flextool.engine.preprocess.params._derived._time import _read_period_branch_pairs


# ===========================================================================
# Residual Derived Params (apply_derived_g)
#
# Final batch:
#
#   * commodity ladder (`p_f_d_k`, `p_ladder_cum_realized_mwh`, `p_ladder_cum_realized_represented`)
#   * reserves remainder (`prundt`)
#   * delay (`p_process_delay_weight`, `process_delayed__duration`)
#   * multi-branch normalisation (full cascade for both
#     ``pdt_branch_weight`` and ``pd_branch_weight``)
#   * stochastic 3d_map profile cascade (branch-keyed alternative
#     resolution for ``p_profile_value``)
#
# No defensive gating — helpers either produce the canonical frame or
# return None when the structural source data is genuinely absent (e.g.
# a fixture without commodity-ladder rows).  The CSV path is the debug
# oracle, not a runtime fallback; parity test failures are the right signal.
# ===========================================================================


# ---------------------------------------------------------------------------
# §3.17 — Commodity ladder
# ---------------------------------------------------------------------------


def p_f_d_k_from_source(
    source: "InputSource",
    active_solve: str | None,
    workdir: Path | None,
    *,
    ctx: "SolveContext | None" = None,
    provider: "object | None" = None,
) -> "Param | None":
    """Per-period "fraction realised this solve" for the price-ladder
    feature.

    Algorithm — mirror of
    ``preprocessing/period_calculated_params.py:324-344``::

        f_d_k[d] = (p_ladder_cum_sim_hours[α(d)] + sum_t hours[d, t])
                 / (complete_period_share_of_year[d] * 8760)

    hours[d, t] is the step duration, weighted by unequal ``timeset_weights`` (``_period_reach.counted_hours``), here and in
    the carried hours.

    α(d) is the period label of a forecast branch period d (d itself otherwise, or when d has a
    carry row of its own): the realization solve carries the realized hours under the label, and every
    forecast continues from its period's realized history (``branch_periods_inherit_carry``).

    Domain: ``period_in_use``, plus one row per period that the chain has already finished and
    dropped from ``period_in_use`` (value 1.0 — a period only leaves ``period_in_use`` once it is
    fully realised, so its f_d_k is exactly 1.0 from then on).  Inputs:

    * ``solve_data/steps_in_use.csv`` — per-(d, t) step duration sum.
    * ``handoff/cum_sim_hours`` — the realized hours total of the run's realized timeline; default
      0.0 when row absent.
    * ``solve_data/complete_period_share_of_year_calc.csv`` — per-period
      hour share of the year (already-computed §3.1.4 frame).

    Returns ``None`` unless the price-ladder feature is active (i.e. at
    least one commodity has ``price_method ∈ {price_ladder_annual,
    price_ladder_cumulative}`` — flextool emits ``f_d_k.csv`` always
    but ``engine/model/_commodity_ladder.py:load`` only consumes it when
    ladder commodities exist; the parity test mirrors that semantic).
    """
    if workdir is None:
        return None
    # Gate on ladder activity — mirrors the CSV-side behaviour
    # where the loader only emits p_f_d_k when there are ladder
    # commodities.
    sd = Path(workdir) / "solve_data"
    cwl_path = sd / "commodity_with_ladder.csv"
    if _provider_has_key(provider, cwl_path):  # seed-aware (no-op: writer not in expected_basenames)
        cwl = _provider_frame(provider, cwl_path)
        if cwl.height == 0:
            return None
    else:
        # Fall back to source data: any commodity with a non-default
        # price_method counts as ladder-active.
        method = _try_param(source, "commodity", "price_method")
        if method is None or method.height == 0:
            return None
        ladder = method.filter(pl.col("value") != "price")
        if ladder.height == 0:
            return None
    # Prefer SolveContext's typed
    # ``steps_in_use`` and ``period_share_of_year`` accessors when
    # available — already in canonical ``d`` / ``t`` / ``step_duration``
    # form, so we skip the per-call rename + select allocation.  Falls
    # back to the CSV-read path for legacy callers without ``ctx``.
    if ctx is not None and ctx.steps_in_use.height > 0:
        siu_df = ctx.steps_in_use
        if "d" not in siu_df.columns or "step_duration" not in siu_df.columns:
            return None
        sum_step = (siu_df.lazy()
                      .group_by("d")
                      .agg(pl.col("step_duration").sum().alias("sum_step")))
    else:
        siu = sd / "steps_in_use.csv"
        if not _provider_has_key(provider, siu):  # seed-aware
            return None
        df = _provider_frame(provider, siu)
        if df.height == 0 or "period" not in df.columns:
            return None
        sum_step = (df.lazy()
                      .with_columns(pl.col("step_duration")
                                      .cast(pl.Float64, strict=False))
                      .group_by("period")
                      .agg(pl.col("step_duration").sum().alias("sum_step"))
                      .pipe(rename_to_axis, {"period": "d"}))
    # The hours count by the timeset_weights of their steps (emit_period_calculated_params, the emitted twin).
    from flextool.engine.preprocess import _provider_keys as K
    weighted = provider is not None and provider.has(K.SOLVE_DATA_STEP_HOURS) and provider.get(
        K.SOLVE_DATA_STEP_HOURS).height > 0
    if weighted:
        from flextool.engine.input._axis_enums import keys_utf8
        from flextool.engine.preprocess._period_reach import counted_hours
        durations = keys_utf8(ctx.steps_in_use if ctx is not None and ctx.steps_in_use.height > 0
                              else df.rename({"period": "d", df.columns[1]: "t"}))
        sum_step = (counted_hours(provider, durations.select("d", "t", pl.col("step_duration").cast(pl.Float64).alias("value")))
                    .lazy().group_by("d").agg(pl.col("value").sum().alias("sum_step")))
    # complete_period_share_of_year[d]
    if ctx is not None and ctx.period_share_of_year.height > 0:
        csy = (ctx.period_share_of_year.lazy()
                  .with_columns(pl.col("value").alias("share")))
    else:
        csy_path = sd / "complete_period_share_of_year_calc.csv"
        if not _provider_has_key(provider, csy_path):  # seed-aware
            # Try the non-_calc variant (some fixtures only emit the latter).
            csy_path = sd / "complete_period_share_of_year.csv"
        if not _provider_has_key(provider, csy_path):  # seed-aware (no-op for non-_calc variant)
            return None
        csy = (_provider_frame(provider, csy_path).lazy()
                  .pipe(rename_to_axis, {"period": "d"})
                  .with_columns(pl.col("value").cast(pl.Float64, strict=False)
                                      .alias("share")))
    # ladder_cum_sim_hours — default 0.0 when absent.
    # The cross-roll cumulative-sim-hours accumulator
    # rides on ``handoff/cum_sim_hours`` (canonical schema
    # ``[period, p_ladder_cum_sim_hours]``); the translator pipeline
    # always populates the handoff key.
    from flextool.engine.preprocess import _provider_keys as K
    from flextool.engine.preprocess._provider_translators import read_handoff_frame
    cum_raw = read_handoff_frame(provider, K.HANDOFF_CUM_SIM_HOURS)
    if cum_raw is not None and cum_raw.height > 0 and \
            "p_ladder_cum_sim_hours" in cum_raw.columns:
        cum_lf = (cum_raw.lazy()
                   .pipe(rename_to_axis, {"period": "d",
                            "p_ladder_cum_sim_hours": "cum"})
                   .with_columns(pl.col("cum")
                                   .cast(pl.Float64, strict=False)))
        # A forecast branch period continues from its period's realized hours, written under the period
        # label (emit_period_calculated_params, the emitted twin): the numerator joins the inherited
        # carry; the fold of finished periods below keeps the raw keys.
        cum_join_lf = branch_periods_inherit_carry(
            cum_lf.collect(), _read_period_branch_pairs(workdir, provider=provider)).lazy()
    else:
        cum_lf = None
        cum_join_lf = None
    # period_in_use as the output domain — prefer
    # SolveContext's typed accessor (already canonical ``[d]``).
    if ctx is not None and ctx.period_in_use.height > 0:
        piu_lf = ctx.period_in_use.lazy().select("d")
    else:
        piu_path = sd / "period_in_use_set.csv"
        if not _provider_has_key(provider, piu_path):  # seed-aware
            return None
        piu_lf = (_provider_frame(provider, piu_path).lazy()
                    .pipe(rename_to_axis, {"period": "d"})
                    .select("d"))
    # The ctx-side (period_in_use, period_share_of_year,
    # steps_in_use) and CSV-side ``d`` columns may arrive in different
    # dtype regimes (Enum from SolveContext, Utf8 from raw CSV).  Defend
    # the cascade join keys by casting every contributing LazyFrame to
    # the canonical axis Enum vocabulary when active.
    _enums = get_global_axis_enums()
    if _enums is not None:
        piu_lf = cast_frame_axes(piu_lf, _enums)
        sum_step = cast_frame_axes(sum_step, _enums)
        csy = cast_frame_axes(csy, _enums)
        if cum_lf is not None:
            cum_lf = cast_frame_axes(cum_lf, _enums)
            cum_join_lf = cast_frame_axes(cum_join_lf, _enums)
    out_lf = (piu_lf
                .join(sum_step.select("d", "sum_step"), on="d", how="left")
                .join(csy.select("d", "share"), on="d", how="left"))
    if cum_lf is not None:
        out_lf = out_lf.join(cum_join_lf.select("d", "cum"), on="d", how="left")
        out_lf = out_lf.with_columns(pl.col("cum").fill_null(0.0))
    else:
        out_lf = out_lf.with_columns(cum=pl.lit(0.0))
    # A split realization roll (a period label with steps): a branch period's path also holds its label's jump
    # (emit_period_calculated_params, the emitted twin).  Empty without a label with steps.
    pairs = [(a, b) for a, b in _read_period_branch_pairs(workdir, provider=provider) if a != b]
    jump = (pl.LazyFrame(pairs, schema={"_a": pl.Utf8, "_d": pl.Utf8}, orient="row")
            .join(sum_step.select(pl.col("d").cast(pl.Utf8).alias("_a"), pl.col("sum_step").alias("jump")),
                  on="_a", how="inner")
            .group_by("_d").agg(pl.col("jump").sum()).collect())
    if jump.height > 0:
        out_lf = (out_lf.with_columns(_d=pl.col("d").cast(pl.Utf8)).join(jump.lazy(), on="_d", how="left")
                  .with_columns(sum_step=pl.col("sum_step").fill_null(0.0) + pl.col("jump").fill_null(0.0))
                  .drop("_d", "jump"))
    out_lf = (out_lf
                .with_columns(pl.col("sum_step").fill_null(0.0))
                .with_columns(value=(pl.col("cum") + pl.col("sum_step"))
                                       / (pl.col("share") * HOURS_PER_YEAR))
                .select("d", "value"))
    if weighted:  # exactly 1 for a period reached whole (_period_reach.whole)
        out_lf = out_lf.with_columns(value=pl.when((pl.col("value") - 1.0).abs() <= 1e-9).then(1.0).otherwise(pl.col("value")))
    if cum_lf is not None:
        # A period leaves `period_in_use` only once the rolling chain has moved past it, which
        # (periods are visited in order, never revisited) only happens once it is fully realised —
        # at that point its frozen `cum_sim_hours` already equals its own complete hours, i.e. its
        # true f_d_k is exactly 1.0 (as in the emitted twin, `_period_calc`).
        completed_lf = (cum_lf.select("d").unique()
                         .join(piu_lf.select("d"), on="d", how="anti")
                         .with_columns(value=pl.lit(1.0, dtype=pl.Float64)))
        out_lf = pl.concat([out_lf, completed_lf], how="vertical_relaxed")
    out = out_lf.collect()
    if out.height == 0:
        return None
    return Param(("d",), out)


def ladder_realized_from_provider(provider: "object | None") -> "tuple[Param | None, Param | None]":
    """``(p_ladder_cum_realized_mwh, p_ladder_cum_realized_represented)``, both ``(c, i, d)``: what the earlier solves
    of the run bought per finite tier and period (``handoff/cumulative_commodity``, the running total of the run's
    realized timeline), in MWh of the sampled hours and in the MWh they represent (null values where the carrier has
    none).  ``(None, None)`` while nothing is realized."""
    from flextool.engine.preprocess import _provider_keys as K
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    raw = read_handoff_frame(provider, K.HANDOFF_CUMULATIVE_COMMODITY)
    if raw is None or raw.height == 0:
        return None, None
    if "represented" not in raw.columns:
        raw = raw.with_columns(represented=pl.lit(None, dtype=pl.Float64))
    frame = (raw.pipe(rename_to_axis, {"commodity": "c", "tier": "i", "period": "d"})
             .with_columns(pl.col("i").cast(pl.Utf8),
                           pl.col("p_ladder_cum_realized_mwh", "represented").cast(pl.Float64, strict=False)))
    return (Param(("c", "i", "d"), frame.select("c", "i", "d", value="p_ladder_cum_realized_mwh")),
            Param(("c", "i", "d"), frame.select("c", "i", "d", value="represented")))


def apply_derived_g(
    flex_data: object,
    source: "InputSource",
    workdir: Path,
    *,
    ctx: "SolveContext | None" = None,
    provider: "object | None" = None,
) -> None:
    """Apply the residual Derived Params, mutating ``flex_data``
    in place.

    Scope:
      * commodity ladder — ``p_f_d_k``, ``p_ladder_cum_realized_mwh``,
        ``p_ladder_cum_realized_represented``.
      * reserves — ``prundt``.
      * delay — ``p_process_delay_weight``,
        ``process_delayed__duration``.
      * multi-branch normalisation — full cascade for
        ``pd_branch_weight`` and ``pdt_branch_weight``.
    """
    active_solve = ctx.solve_name if ctx is not None else _read_active_solve(workdir, provider=provider)
    dt = getattr(flex_data, "dt", None)

    # Assignment is unconditional; helpers are authoritative
    # producers.  ``None`` is the explicit "feature inactive" signal
    # (no commodity-ladder commodities, no reserve relationships,
    # no delayed processes, etc.).  Hard exceptions propagate.

    # ─── p_f_d_k ─────────────────────────────────────────────────
    flex_data.p_f_d_k = p_f_d_k_from_source(source, active_solve, workdir,
                                                  ctx=ctx, provider=provider)

    # ─── the ladder purchases realized before this solve ─────────
    flex_data.p_ladder_cum_realized_mwh, flex_data.p_ladder_cum_realized_represented = (
        ladder_realized_from_provider(provider))

    # ─── prundt ──────────────────────────────────────────────────
    flex_data.prundt = prundt_from_source(source, active_solve, dt)

    # ─── p_process_delay_weight and process_delayed__duration (one source read, same td labels; the time
    #     shift dtt__delay_duration comes at the end of the load, _delay.apply_delay_shifts) ──
    apply_delay_params(flex_data, source)

    # ─── cluster D — multi-branch normalisation + non-anticipativity ──
    # Delegate the full cluster D to ``_branch.apply_branch_cluster``.
    # The helper covers ``pd_branch_weight``, ``pdt_branch_weight``, and
    # (also CSV-loaded by the flex_data loaders) ``period_branch_full``,
    # ``period_in_use_set``, ``dt_non_anticipativity`` — the latter
    # three are set as overrides so the lazy port is their single
    # producer.  The helper never touches ``invest_periods`` / ``v_invest``.
    # No defensive try/except: apply_branch_cluster is parity-bound
    # (cluster D tests gate it).
    from flextool.engine.preprocess.params._branch import apply_branch_cluster
    apply_branch_cluster(flex_data, source, workdir, active_solve,
                          ctx=ctx, provider=provider)
