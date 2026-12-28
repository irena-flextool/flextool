"""The five consumed inflow-scaling frames: ``_compute_inflow_scaling_frames`` and
``emit_node_inflow_scaling_params``.
"""
from __future__ import annotations

import weakref
from pathlib import Path

import polars as pl

from flextool.engine.input._constants import HOURS_PER_YEAR
from flextool.engine.preprocess._provider_io import (
    _emit,
    _read_keyed2_float,
    _read_keyed3_float,
    _read_keyed_float,
    _read_pairs,
    _read_singles,
)
from flextool.engine.preprocess.emit._base_steps import (
    base_steps_of_solve_steps,
    complete_steps_by_period,
    read_new_step_base_steps,
)
from flextool.engine.preprocess.emit._inflow_scaling_checks import check_inflow_scaling_inputs
from flextool.engine.preprocess.emit._vectorize import (
    _ordered_value_frame,
)
from flextool.engine.preprocess.emit._inflow_scaling._diagnostics import _SCALING_METHODS, _compute_inflow_scaling_diagnostics


def _own_complete_share(cpsoy: dict[str, float], hours_d: dict[str, float], provider) -> dict[str, float]:
    """*cpsoy* with the share of each period that the solves of the run split (item 1071) taken from the solve's own
    complete hours: the complete period share of such a period is the run's hours of it, but the scaling sums this
    solve's own complete steps, so it scales them by their own share of the year."""
    from flextool.engine.preprocess.params._derived._time import split_period_hours_of

    split = split_period_hours_of(provider)
    if not split:
        return cpsoy
    return {d: (hours_d[d] / HOURS_PER_YEAR if d in split and d in hours_d else v) for d, v in cpsoy.items()}


# ---------------------------------------------------------------------------
# Family — write_node_inflow_scaling_params
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _compute_inflow_scaling_frames (vectorized per roll).
#
# Only the 5 CONSUMED outputs are emitted; the 9 internal middle parameters
# are computed in-memory where still needed (orig_flow_sum / psaf dicts,
# inline fused912 npop/npis/nom) but never written.
# ---------------------------------------------------------------------------


def _compute_inflow_scaling_frames(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None,
) -> dict[str, pl.DataFrame]:
    """Compute the inflow-scaling frames of one solve, keyed by output basename.

    Only the
    5 CONSUMED outputs are assigned to ``out`` (``ptNode_inflow``,
    ``period_flow_annual_multiplier``,
    ``period_flow_proportional_multiplier``, ``new_old_slope``,
    ``new_old_section``).  The 9 internal middle parameters
    (``orig_flow_sum``, ``period_share_of_annual_flow``, ``new_peak_sign``,
    ``old_peak_max``, ``old_peak_min``, ``old_peak_sign``,
    ``new_peak_divided_by_old_peak``, ``new_peak_inflow_sum``,
    ``new_old_multiplier``) have no external consumer and are no longer
    emitted; the values still needed downstream live in-memory only
    (``orig_flow_sum`` dict, ``psaf`` dict, and the inline fused912
    ``v_npop`` / ``v_npis`` / ``v_nom``).
    """
    out: dict[str, pl.DataFrame] = {}

    # ── Sources ─────────────────────────────────────────────────────────
    nodes = _read_singles(input_dir / "node.csv", provider=provider)
    period_in_use = _read_singles(solve_data_dir / "period_in_use_set.csv",
                                   provider=provider)
    time_set = _read_singles(solve_data_dir / "time.csv", provider=provider)
    p_node = _read_keyed2_float(input_dir / "p_node.csv", provider=provider)
    pt_node_inflow = _read_keyed2_float(
        solve_data_dir / "pt_node_inflow.csv", provider=provider,
    )
    node_time_inflow = frozenset(_read_pairs(
        solve_data_dir / "pt_node_inflow.csv", provider=provider,
    ))

    inflow_method = _read_pairs(solve_data_dir / "node__inflow_method.csv",
                                provider=provider)
    methods_for_node: dict[str, set[str]] = {}
    for n, m in inflow_method:
        methods_for_node.setdefault(n, set()).add(m)

    pdNode = _read_keyed3_float(solve_data_dir / "pdNode.csv", provider=provider)
    cpsoy = _read_keyed_float(
        solve_data_dir / "complete_period_share_of_year_calc.csv",
        provider=provider,
    )
    p_tdy = _read_keyed_float(
        solve_data_dir / "p_timeline_duration_in_years.csv",
        provider=provider,
    )
    # Full-timeline annualised inflow energy per node — the
    # timeset-independent ``scale_to_annual_flow`` denominator.  Emitted
    # by ``create_averaged_timeseries`` only for coarsened
    # (``new_stepduration``) solves; absent → the per-solve formula.
    ftf = _read_keyed_float(
        solve_data_dir / "node_full_timeline_flow.csv",
        provider=provider,
    )

    # Representative weight w[(d, t)] = p_timestep_weight[d, t] (the param
    # the cost objective already uses), from the per-solve
    # ``timestep_weight.csv`` (period, time, weight) that ``emit_rp_data`` /
    # ``emit_empty_rp_data`` emit before this batch runs.  DEFAULT 1.0 for
    # any (d, t) not present: without timeset_weights the frame is empty
    # (non-RP solve) or all-1.0, so every weighted sum below is unweighted.
    w_dt = _read_keyed2_float(
        solve_data_dir / "timestep_weight.csv", provider=provider,
    )

    period_timeline = _read_pairs(solve_data_dir / "period__timeline_set.csv",
                                   provider=provider)
    timelines_for_d: dict[str, list[str]] = {}
    for d, tl in period_timeline:
        timelines_for_d.setdefault(d, []).append(tl)

    # A stochastic branch period's complete steps are its parent's (the
    # mapping complete_hours_in_period uses).
    dt_complete_pairs = complete_steps_by_period(
        solve_data_dir, period_in_use, provider=provider,
    )

    hours_d = _read_keyed_float(
        solve_data_dir / "complete_hours_in_period.csv", provider=provider,
    )
    cpsoy = _own_complete_share(cpsoy, hours_d, provider)
    n_of, absorbed = read_new_step_base_steps(solve_data_dir, provider=provider)

    # ── Shared order frames (node list order, period order, time order) ─
    node_eo = pl.DataFrame(
        {"node": list(nodes), "__eo": list(range(len(nodes)))},
        schema={"node": pl.Utf8, "__eo": pl.Int64},
    )
    period_po = pl.DataFrame(
        {"period": list(period_in_use),
         "__po": list(range(len(period_in_use)))},
        schema={"period": pl.Utf8, "__po": pl.Int64},
    )
    time_to = pl.DataFrame(
        {"time": list(time_set), "__to": list(range(len(time_set)))},
        schema={"time": pl.Utf8, "__to": pl.Int64},
    )

    # ── Stage 1: ptNode_inflow{n in node, t in time} (Tier A) ──────────
    # value = pt_node_inflow[(n, t)] if (n, t) in node_time_inflow
    #         else p_node[(n, "inflow")] (per-node scalar default).
    p_node_inflow_default = {
        n: p_node.get((n, "inflow"), 0.0) for n in nodes
    }
    nt_grid = node_eo.join(time_to, how="cross")
    # per-node scalar default frame.
    dflt_lk = pl.DataFrame(
        {"node": list(nodes),
         "v_dflt": [p_node_inflow_default[n] for n in nodes]},
        schema={"node": pl.Utf8, "v_dflt": pl.Float64},
    )

    # Original steps absorbed into another solve step (coarsened solve).
    absorbed_lk = pl.DataFrame(
        {"time": sorted(absorbed), "__abs": [True] * len(absorbed)},
        schema={"time": pl.Utf8, "__abs": pl.Boolean},
    )

    def _dense_inflow(explicit: dict[tuple[str, str], float],
                      explicit_set: frozenset,
                      zero_absorbed: bool = False) -> pl.DataFrame:
        """The (node × time) grid: the explicit value where (n, t) is set,
        else the node's scalar default (``value_f``); with
        ``zero_absorbed`` an absorbed original step that is not set gets 0
        (its energy is in the solve step that combines it)."""
        default = pl.col("v_dflt").fill_null(0.0)
        if zero_absorbed and absorbed:
            default = (pl.when(pl.col("__abs").fill_null(False))  # noqa: FBT003
                       .then(pl.lit(0.0)).otherwise(default))
        # pt_node_inflow lookup frame (value present when (n, t) explicit).
        pti_lk = pl.DataFrame(
            {"node": [k[0] for k in explicit],
             "time": [k[1] for k in explicit],
             "v_pti": list(explicit.values())},
            schema={"node": pl.Utf8, "time": pl.Utf8, "v_pti": pl.Float64},
        )
        # explicit-set membership frame (presence in node_time_inflow).
        nti_lk = pl.DataFrame(
            {"node": [k[0] for k in explicit_set],
             "time": [k[1] for k in explicit_set],
             "__nti": [True] * len(explicit_set)},
            schema={"node": pl.Utf8, "time": pl.Utf8, "__nti": pl.Boolean},
        )
        grid = (
            nt_grid
            .join(nti_lk, on=["node", "time"], how="left")
            .join(pti_lk, on=["node", "time"], how="left")
            .join(dflt_lk, on="node", how="left")
        )
        if zero_absorbed and absorbed:
            grid = grid.join(absorbed_lk, on="time", how="left")
        return grid.with_columns(
            pl.when(pl.col("__nti").fill_null(False))  # noqa: FBT003
            # explicit: pt_node_inflow.get((n,t), 0.0)
            .then(pl.col("v_pti").fill_null(0.0))
            # else: per-node scalar default (0 on an absorbed step)
            .otherwise(default)
            .alias("value_f"),
        )

    pti_df = _dense_inflow(pt_node_inflow, node_time_inflow, zero_absorbed=True)
    out["ptNode_inflow.csv"] = _ordered_value_frame(
        pti_df, ("node", "time", "value"), ["__eo", "__to"],
    )
    # NOTE: every downstream consumer of the per-(n, t) inflow series is now
    # vectorized (it reads ``pti_df`` / ``pti_series`` directly), so the
    # scalar ``pti`` dict is no longer reconstructed here.

    # Helper: does node n have inflow method m? (legacy parity)
    def _has_method(n: str, m: str) -> bool:
        return m in methods_for_node.get(n, ())

    def _annual_eligible(n: str) -> bool:
        return (_has_method(n, "scale_to_annual_flow")
                or _has_method(n, "scale_to_annual_and_peak_flow"))

    # ── Shared C2 building blocks ──────────────────────────────────────
    # FOUR DISTINCT method masks (Defect A — do NOT collapse onto one):
    #   annual_eligible        → stages 3, 4
    #   scale_to_annual_flow   → stage 5 (a peak-only node is EXCLUDED)
    #   scale_in_proportion    → stage 6 (disjoint from the annual methods)
    #   scale_to_annual_and_peak_flow → stages 7, 8 (C3 peak family)
    # Each as an ordered ``(node, __eo)`` frame so the entity-major
    # emission order survives the joins.
    _node_idx = {n: i for i, n in enumerate(nodes)}

    def _ordered_node_frame(pred) -> pl.DataFrame:
        sel = [n for n in nodes if pred(n)]
        return pl.DataFrame(
            {"node": sel, "__eo": [_node_idx[n] for n in sel]},
            schema={"node": pl.Utf8, "__eo": pl.Int64},
        )

    annual_eligible_eo = _ordered_node_frame(_annual_eligible)
    annual_flow_only_eo = _ordered_node_frame(
        lambda n: _has_method(n, "scale_to_annual_flow"))
    proportion_eo = _ordered_node_frame(
        lambda n: _has_method(n, "scale_in_proportion"))

    # pdNode annual_flow lookup keyed (node, period) → af.
    af_keys = [(k[0], k[2]) for k in pdNode if k[1] == "annual_flow"]
    af_vals = [v for k, v in pdNode.items() if k[1] == "annual_flow"]
    af_lk = pl.DataFrame(
        {"node": [k[0] for k in af_keys],
         "period": [k[1] for k in af_keys],
         "v_af": af_vals},
        schema={"node": pl.Utf8, "period": pl.Utf8, "v_af": pl.Float64},
    )

    # Representative-weight lookup w[(period, time)] → weight; left-joined
    # below with ``fill_null(1.0)`` so any (d, t) absent contributes the
    # neutral factor 1.0 (matching the legacy ``w_dt.get((d, t), 1.0)``).
    w_lk = pl.DataFrame(
        {"period": [k[0] for k in w_dt],
         "time": [k[1] for k in w_dt],
         "v_w": list(w_dt.values())},
        schema={"period": pl.Utf8, "time": pl.Utf8, "v_w": pl.Float64},
    )

    # pti as a (node, time, v_pti) frame restricted to the per-node series.
    pti_series = pti_df.select(["node", "time", "value_f"]).rename(
        {"value_f": "v_pti"})

    # ── Stage 4: period_share_of_annual_flow (Tier B) ──────────────────
    # Domain: annual_eligible AND af != 0 (DROP on 0/miss).
    # value = abs(sum_{t in dt_complete[d]} pti[(n,t)]) / af.
    # Per-(node, period) dt_complete sum: lift the (period, time) pairs.
    dtc_pairs = pl.DataFrame(
        {"period": [d for d, _t in dt_complete_pairs],
         "time": [t for _d, t in dt_complete_pairs]},
        schema={"period": pl.Utf8, "time": pl.Utf8},
    )
    # node × (period, time) restricted to annual_eligible nodes only, then
    # group-sum the WEIGHTED inflow series per (node, period) (A1): each
    # term is pti[(n,t)] · w[d,t] (fill 1.0).  With w ≡ 1.0 → today's sum.
    dtc_sum_df = (
        annual_eligible_eo.select("node")
        .join(pti_series, on="node", how="inner")
        .join(dtc_pairs, on="time", how="inner")
        .join(w_lk, on=["period", "time"], how="left")
        .with_columns(
            (pl.col("v_pti") * pl.col("v_w").fill_null(1.0)).alias("v_term"),
        )
        .group_by(["node", "period"])
        .agg(pl.col("v_term").sum().alias("v_dtc"))
    )
    psaf_df = (
        annual_eligible_eo
        .join(period_po, how="cross")
        .join(af_lk, on=["node", "period"], how="left")
        .filter(pl.col("v_af").fill_null(0.0) != 0.0)
        .join(dtc_sum_df, on=["node", "period"], how="left")
        # A (node, period) with no dt_complete rows: legacy sum(()) == 0.
        .with_columns(
            (pl.col("v_dtc").fill_null(0.0).abs() / pl.col("v_af"))
            .alias("value_f"),
        )
    )
    # NOT emitted (no external consumer); only the psaf dict below is used
    # (by stage 5 = period_flow_annual_multiplier).
    psaf = {
        (r[0], r[1]): r[2]
        for r in psaf_df.select(["node", "period", "value_f"]).iter_rows()
    }

    # ── Stage 3: orig_flow_sum (in-memory only — feeds npopis) ─────────
    # Domain: annual_eligible AND pdNode annual_flow != 0 (DROP on 0/miss).
    # value = the signed WEIGHTED sum over the period's own complete steps
    # dt_complete[d] (the stage-4 sum before abs; the steps cpsoy[d] is
    # made of).  NOT emitted (no external consumer); only the dict below is
    # used (by the fused912 npopis).
    orig_df = (
        annual_eligible_eo
        .join(period_po, how="cross")
        .join(af_lk, on=["node", "period"], how="left")
        .filter(pl.col("v_af").fill_null(0.0) != 0.0)
        .join(dtc_sum_df, on=["node", "period"], how="left")
        # A (node, period) with NO complete steps contributes 0: the legacy
        # ``sum(())`` over an empty dt_complete[d] is 0.
        .with_columns(pl.col("v_dtc").fill_null(0.0).alias("value_f"))
    )
    orig_flow_sum = {
        (r[0], r[1]): r[2]
        for r in orig_df.select(["node", "period", "value_f"]).iter_rows()
    }

    # ── Stage 6: period_flow_proportional_multiplier (Tier B) ──────────
    # Domain: scale_in_proportion AND af != 0; DROP if tdy_sum==0 OR
    # time_sum==0.  value = af / (abs(time_sum) / tdy_sum).
    # Per-(node, period) WEIGHTED time-axis sum over the WHOLE time_set (A2):
    # each term is pti[(n,t)] · w[d,t] (fill 1.0).  The iteration domain
    # stays the full time_set (period-independent), so with w ≡ 1.0 the sum
    # is byte-identical to the former per-node ``sum(pti) over time_set``.
    time_sum_df = (
        proportion_eo.select("node")
        .join(pti_series, on="node", how="inner")
        .join(period_po.select("period"), how="cross")
        .join(w_lk, on=["period", "time"], how="left")
        .with_columns(
            (pl.col("v_pti") * pl.col("v_w").fill_null(1.0)).alias("v_term"),
        )
        .group_by(["node", "period"])
        .agg(pl.col("v_term").sum().alias("v_timesum"))
    )
    # Per-period tdy sum: sum p_tdy over timelines_for_d[d].
    pt_pairs = pl.DataFrame(
        {"period": [d for d, _tl in period_timeline],
         "timeline": [tl for _d, tl in period_timeline]},
        schema={"period": pl.Utf8, "timeline": pl.Utf8},
    )
    tdy_lk = pl.DataFrame(
        {"timeline": list(p_tdy.keys()), "v_tdy": list(p_tdy.values())},
        schema={"timeline": pl.Utf8, "v_tdy": pl.Float64},
    )
    tdy_sum_df = (
        pt_pairs
        .join(tdy_lk, on="timeline", how="left")
        .group_by("period")
        .agg(pl.col("v_tdy").fill_null(0.0).sum().alias("v_tdysum"))
    )
    pfpm_df = (
        proportion_eo
        .join(period_po, how="cross")
        .join(af_lk, on=["node", "period"], how="left")
        .filter(pl.col("v_af").fill_null(0.0) != 0.0)
        .join(time_sum_df, on=["node", "period"], how="left")
        .join(tdy_sum_df, on="period", how="left")
        # A (node, period) missing the time-sum join means no inflow rows ⇒
        # legacy sum(()) == 0.0; a period missing tdy_sum ⇒ sum(()) == 0.0.
        .with_columns(
            pl.col("v_timesum").fill_null(0.0).alias("v_timesum"),
            pl.col("v_tdysum").fill_null(0.0).alias("v_tdysum"),
        )
        .filter(
            (pl.col("v_tdysum") != 0.0) & (pl.col("v_timesum") != 0.0))
        .with_columns(
            (pl.col("v_af")
             / (pl.col("v_timesum").abs() / pl.col("v_tdysum")))
            .alias("value_f"),
        )
    )
    out["period_flow_proportional_multiplier.csv"] = _ordered_value_frame(
        pfpm_df, ("node", "period", "value"), ["__eo", "__po"],
    )

    # ── Stage 5: period_flow_annual_multiplier (Tier B) ────────────────
    # Domain: scale_to_annual_flow ONLY (Defect A — a peak-only node is
    # annual_eligible but EXCLUDED here).  THREE filters, TWO semantics
    # (Defect B):
    #   (a) af==0 → DROP (inner-join af_lk + filter af!=0),
    #   (b) psaf.get((n,d),0.0)==0 → DROP (inner-join psaf + filter !=0 →
    #       drops BOTH a miss AND an exact-0),
    #   (c) cpsoy.get(d,0.0) numerator → SURVIVE-with-0 (left-join cpsoy +
    #       fill_null(0.0)).
    # value = cpsoy_filled / psaf.
    psaf_lk = pl.DataFrame(
        {"node": [k[0] for k in psaf],
         "period": [k[1] for k in psaf],
         "v_psaf": list(psaf.values())},
        schema={"node": pl.Utf8, "period": pl.Utf8, "v_psaf": pl.Float64},
    )
    cpsoy_lk = pl.DataFrame(
        {"period": list(cpsoy.keys()), "v_cpsoy": list(cpsoy.values())},
        schema={"period": pl.Utf8, "v_cpsoy": pl.Float64},
    )
    # Full-timeline energy lookup: when present (coarsened solve) its
    # branch overrides the legacy cpsoy/psaf denominator with the
    # timeset-independent ``af / abs(full_timeline_flow)``.
    ftf_lk = pl.DataFrame(
        {"node": list(ftf.keys()), "v_ftf": list(ftf.values())},
        schema={"node": pl.Utf8, "v_ftf": pl.Float64},
    )
    pfam_df = (
        annual_flow_only_eo
        .join(period_po, how="cross")
        # (a) af==0/miss → DROP.
        .join(af_lk, on=["node", "period"], how="left")
        .filter(pl.col("v_af").fill_null(0.0) != 0.0)
        .join(psaf_lk, on=["node", "period"], how="left")
        # (c) cpsoy numerator → survive-with-0.
        .join(cpsoy_lk, on="period", how="left")
        .join(ftf_lk, on="node", how="left")
        # (b) Full-timeline branch (v_ftf != 0) survives regardless of
        # psaf; legacy branch keeps the psaf miss-OR-exact-0 → DROP gate.
        .filter(
            (pl.col("v_ftf").fill_null(0.0) != 0.0)
            | (pl.col("v_psaf").fill_null(0.0) != 0.0))
        .with_columns(
            pl.when(pl.col("v_ftf").fill_null(0.0) != 0.0)
            .then(pl.col("v_af") / pl.col("v_ftf").abs())
            .otherwise(
                pl.col("v_cpsoy").fill_null(0.0) / pl.col("v_psaf"))
            .alias("value_f"),
        )
    )
    out["period_flow_annual_multiplier.csv"] = _ordered_value_frame(
        pfam_df, ("node", "period", "value"), ["__eo", "__po"],
    )

    # ── Stage 7: per-(node, period) peak precompute (Tier A) ───────────
    # has_node_time_inflow[n] = node has ANY explicit (n, t) inflow row.
    peak_eo = _ordered_node_frame(
        lambda n: _has_method(n, "scale_to_annual_and_peak_flow"))
    # The peak is per original time step: on a coarsened solve (n_of
    # non-empty) it is read from the original series (input/pt_node_inflow,
    # the constant from p_node) — the series the solve without
    # new_stepduration reads.
    peak_pti_df = pti_df
    peak_nti = node_time_inflow
    if n_of:
        base_inflow = _read_keyed2_float(
            input_dir / "pt_node_inflow.csv", provider=provider,
        )
        peak_nti = frozenset(base_inflow)
        peak_pti_df = _dense_inflow(base_inflow, peak_nti)
    hnti_nodes = {nn for (nn, _t) in peak_nti}
    # Per-(node, period) max/min over the period's own original steps (the
    # original steps behind dt_complete[d], the steps orig_flow_sum sums),
    # so each period's peak reaches its own peak_inflow.  A period without
    # steps has no rows → null → fill 0.0 (the legacy empty-list 0.0).
    base_of = base_steps_of_solve_steps(solve_data_dir, provider=provider)
    orig_pairs = [(d, tb) for d, t in dt_complete_pairs for tb in base_of.get(t, (t,))]
    orig_steps_df = pl.DataFrame(
        {"period": [d for d, _t in orig_pairs], "time": [t for _d, t in orig_pairs]},
        schema={"period": pl.Utf8, "time": pl.Utf8},
    )
    minmax_df = (
        peak_pti_df.join(orig_steps_df, on="time", how="inner")
        .group_by(["node", "period"])
        .agg(
            pl.col("value_f").max().alias("v_tmax"),
            pl.col("value_f").min().alias("v_tmin"),
        )
    )
    # Precompute over ALL (node, period).
    precomp = (
        node_eo
        .join(period_po, how="cross")
        .join(minmax_df, on=["node", "period"], how="left")
        .with_columns(
            pl.col("node").is_in(list(hnti_nodes)).alias("__hnti"),
            pl.col("node").replace_strict(
                p_node_inflow_default, default=0.0,
                return_dtype=pl.Float64).alias("v_dflt"),
        )
        .with_columns(
            # op_max / op_min: time-series bound when has_node_time_inflow
            # (null → 0.0 for an empty time_set), else the scalar default.
            pl.when(pl.col("__hnti"))
            .then(pl.col("v_tmax").fill_null(0.0))
            .otherwise(pl.col("v_dflt")).alias("op_max"),
            pl.when(pl.col("__hnti"))
            .then(pl.col("v_tmin").fill_null(0.0))
            .otherwise(pl.col("v_dflt")).alias("op_min"),
        )
        .with_columns(
            # op_sign: has_node_time_inflow → 1 if |max|>=|min| else -1;
            # else 1 if default >= 0 else -1.
            pl.when(pl.col("__hnti"))
            .then(
                pl.when(pl.col("op_max").abs() >= pl.col("op_min").abs())
                .then(pl.lit(1.0)).otherwise(pl.lit(-1.0)))
            .otherwise(
                pl.when(pl.col("v_dflt") >= 0.0)
                .then(pl.lit(1.0)).otherwise(pl.lit(-1.0)))
            .alias("op_sign"),
        )
        .with_columns(
            # old_peak = op_max if op_sign >= 0 else op_min.
            pl.when(pl.col("op_sign") >= 0.0)
            .then(pl.col("op_max")).otherwise(pl.col("op_min"))
            .alias("old_peak"),
        )
        # op_max / op_min were only needed to DERIVE op_sign / old_peak
        # above; nothing downstream reads them, so drop them here.
        .select(["node", "period", "op_sign", "old_peak"])
    )

    # ── Stage 8: peak-domain family ────────────────────────────────────
    # peak_domain = scale_to_annual_and_peak_flow AND af!=0 AND peak!=0.
    peak_lk_keys = [(k[0], k[2]) for k in pdNode if k[1] == "peak_inflow"]
    peak_lk = pl.DataFrame(
        {"node": [k[0] for k in peak_lk_keys],
         "period": [k[1] for k in peak_lk_keys],
         "v_peak": [v for k, v in pdNode.items() if k[1] == "peak_inflow"]},
        schema={"node": pl.Utf8, "period": pl.Utf8, "v_peak": pl.Float64},
    )
    peak_domain_df = (
        peak_eo
        .join(period_po, how="cross")
        .join(af_lk, on=["node", "period"], how="left")
        .filter(pl.col("v_af").fill_null(0.0) != 0.0)
        .join(peak_lk, on=["node", "period"], how="left")
        .filter(pl.col("v_peak").fill_null(0.0) != 0.0)
        .join(precomp, on=["node", "period"], how="left")
        .sort(["__eo", "__po"])
    )
    # The per-cell peak ingredients new_peak_sign / old_peak_max /
    # old_peak_min / old_peak_sign and new_peak_divided_by_old_peak (npop)
    # are NOT emitted (no external consumer).  op_sign / old_peak are
    # carried on ``peak_domain_df`` from stage-7 ``precomp``;
    # npop is computed INLINE in the fused912 graph below (as ``v_npop``,
    # fill-0 on old_peak==0) feeding slope/section.  No separate scratch
    # frame is built.
    # ── Stages 9-12 (Tier-B): ONE fused closed-form graph ──────────────
    # The whole sub-pipeline runs over the FULL peak-domain keyset
    # (peak_domain_df == new_peak_sign keyset).  npop and npopis are
    # computed INLINE as ``when(old_peak == 0.0)`` expressions — an
    # old_peak==0 row is a FILL-to-0 (npop=0, npopis=0), NOT a row drop
    # (constraint 1): the row survives into slope/section/nom exactly as
    # the legacy left-join + fill_null(0.0) did, with the smaller
    # new_peak_divided_by_old_peak emit (npop_df, old_peak!=0 only) already
    # written above untouched (constraint 2).  Collapsing ``npopis_df`` +
    # ``base912`` + the two npop/npopis re-joins into this single graph
    # removes the round-trip joins while preserving the exact float op
    # order / parenthesization (constraint 3) and the ``== 0.0`` guards
    # (constraint 4).  op_sign / old_peak come from stage-7 ``precomp``,
    # carried on peak_domain_df, unchanged (constraint 5).
    ofs_lk = pl.DataFrame(
        {"node": [k[0] for k in orig_flow_sum],
         "period": [k[1] for k in orig_flow_sum],
         "v_ofs": list(orig_flow_sum.values())},
        schema={"node": pl.Utf8, "period": pl.Utf8, "v_ofs": pl.Float64},
    )
    # Step ratio per period: S_d / H_d, S_d = Σ_{t ∈ dt_complete[d]}
    # n(t) · w[d, t] (original steps behind the period's complete steps,
    # weighted), H_d = complete_hours_in_period[d] (fallback cpsoy · 8760);
    # 1.0 when H_d is 0.
    n_lk = pl.DataFrame(
        {"time": list(n_of.keys()), "v_n": list(n_of.values())},
        schema={"time": pl.Utf8, "v_n": pl.Float64},
    )
    hours_lk = pl.DataFrame(
        {"period": list(hours_d.keys()), "v_hours": list(hours_d.values())},
        schema={"period": pl.Utf8, "v_hours": pl.Float64},
    )
    steps_df = (
        dtc_pairs
        .join(w_lk, on=["period", "time"], how="left")
        .join(n_lk, on="time", how="left")
        .with_columns(
            (pl.col("v_n").fill_null(1.0)
             * pl.col("v_w").fill_null(1.0)).alias("v_term"))
        .group_by("period")
        .agg(pl.col("v_term").sum().alias("v_steps"))
    )
    fused912 = (
        peak_domain_df
        # Per-cell ingredients: orig_flow_sum (.get(k, 0.0)) + cpsoy
        # (.get(d, 0.0)) — left-join + fill_null(0.0) gives the dict defaults.
        .join(ofs_lk, on=["node", "period"], how="left")
        .join(cpsoy_lk, on="period", how="left")
        .join(steps_df, on="period", how="left")
        .join(hours_lk, on="period", how="left")
        .with_columns(
            pl.col("v_ofs").fill_null(0.0).alias("v_ofs"),
            pl.col("v_cpsoy").fill_null(0.0).alias("v_cpsoy"),
            pl.col("v_steps").fill_null(0.0).alias("v_steps"),
        )
        .with_columns(
            pl.col("v_hours").fill_null(pl.col("v_cpsoy") * HOURS_PER_YEAR)
            .alias("v_hours"))
        .with_columns(
            pl.when(pl.col("v_hours") != 0.0)
            .then(pl.col("v_steps") / pl.col("v_hours"))
            .otherwise(pl.lit(1.0)).alias("v_ratio"))
        .with_columns(
            # npis = (peak * 8760.0) * S_d / H_d: the annual sum of a
            # constant peak per original step (constraint 3 order kept).
            ((pl.col("v_peak") * HOURS_PER_YEAR) * pl.col("v_ratio"))
            .alias("v_npis"),
            # npop = 0.0 if old_peak == 0.0 else peak / old_peak.  FILL,
            # not drop (constraint 1); exact ``== 0.0`` guard (constraint 4).
            pl.when(pl.col("old_peak") == 0.0)
            .then(pl.lit(0.0))
            .otherwise(pl.col("v_peak") / pl.col("old_peak"))
            .alias("v_npop"),
        )
        .with_columns(
            # npopis = 0.0 if (cps == 0.0 or old_peak == 0.0) else
            #          (npop * ofs) / cps.  Left-to-right multiply-then-
            #          divide (constraint 3).  old_peak==0 ⇒ npop==0 above,
            #          but the legacy code never reached the cps branch on
            #          old_peak==0 (the row was skipped), defaulting npopis
            #          to 0 — so guard old_peak==0 here too (constraint 1).
            pl.when((pl.col("v_cpsoy") != 0.0)
                    & (pl.col("old_peak") != 0.0))
            .then(pl.col("v_npop") * pl.col("v_ofs") / pl.col("v_cpsoy"))
            .otherwise(pl.lit(0.0))
            .alias("v_npopis"),
        )
        .with_columns(
            # denom = npis - npopis; exact ``== 0.0`` guard (constraint 4).
            (pl.col("v_npis") - pl.col("v_npopis")).alias("v_denom"))
        .with_columns(
            # nom = 0.0 if denom == 0.0 else
            #       op_sign * (op_sign * npopis - af) / denom.  Inner parens
            #       + multiply-before-divide preserved (constraint 3).
            pl.when(pl.col("v_denom") == 0.0)
            .then(pl.lit(0.0))
            .otherwise(
                pl.col("op_sign")
                * (pl.col("op_sign") * pl.col("v_npopis") - pl.col("v_af"))
                / pl.col("v_denom"))
            .alias("v_nom"),
        )
        .with_columns(
            # slope = npop * (1.0 + nom); section = peak * nom (constraint 3).
            (pl.col("v_npop") * (1.0 + pl.col("v_nom"))).alias("v_slope"),
            (pl.col("v_peak") * pl.col("v_nom")).alias("v_section"),
        )
    )

    # Stage 9 — new_peak_inflow_sum (npis = peak * 8760 * S/H) and Stage 10 —
    # new_old_multiplier (nom) are NOT emitted (no external consumer); both
    # remain inline on ``fused912`` (v_npis / v_nom) feeding slope/section.
    # Stage 11 — new_old_slope = npop * (1 + nom).
    out["new_old_slope.csv"] = _ordered_value_frame(
        fused912.with_columns(pl.col("v_slope").alias("value_f")),
        ("node", "period", "value"), ["__eo", "__po"],
    )
    # Stage 12 — new_old_section = peak * nom.
    out["new_old_section.csv"] = _ordered_value_frame(
        fused912.with_columns(pl.col("v_section").alias("value_f")),
        ("node", "period", "value"), ["__eo", "__po"],
    )

    return out


def emit_node_inflow_scaling_params(input_dir: Path, solve_data_dir: Path, *, provider, solve_name: str = "") -> None:
    """Emit ``node_inflow_scaling_params`` to the Provider.

    Emits the 5 consumed frames under ``solve_data/<basename>`` keys via
    :func:`_emit` (dual-key registration), computed by
    :func:`_compute_inflow_scaling_frames`.

    Additionally emits the standalone ``inflow_scaling_diagnostics.csv``
    (the Part-B ``f`` divergence diagnostic) and logs a WARNING for any
    scaling node/period whose non-uniform ``timeset_weights`` imply an
    annualisation that differs from an even-sample one by ``|f - 1| > 1%``.
    The diagnostic is NOT part of the scaling-frame dict.

    The rolls of the complete solve *solve_name* share their Provider and read the same solve-level data, so the
    scaling is computed once for them (:func:`_inflow_scaling_outputs`).
    """
    for key, df in _inflow_scaling_outputs(input_dir, solve_data_dir, provider, solve_name).items():
        _emit(provider, key, df)


_WEIGHTS = "solve_data/timestep_weight"
_METHODS = "solve_data/node__inflow_method"


class _ScalingInputs:
    """A read-only view of a Provider for the inflow scaling, which records what it was asked (``has`` / ``get``)
    and answered.

    ``timestep_weight`` holds the steps of the roll, but a step without a row weighs 1.  The view gives only the
    rows that change a sum (:func:`_weights_that_count`), so that rolls whose steps all weigh 1 read the same."""

    def __init__(self, provider) -> None:
        self._provider = provider
        self.reads: dict[tuple[str, str], object] = {}

    def has(self, name: str) -> bool:
        answer = self._provider.has(name)
        self.reads.setdefault(("has", name), answer)
        return answer

    def get(self, name: str) -> "pl.DataFrame | None":
        answer = self._provider.get(name)
        if name == _WEIGHTS and answer is not None:
            answer = _weights_that_count(answer, self._provider.get(_METHODS))
        self.reads.setdefault(("get", name), answer)
        return answer


def _weights_that_count(weights: pl.DataFrame, methods: "pl.DataFrame | None") -> pl.DataFrame:
    """The ``(period, time, weight)`` rows that change the inflow scaling: none when no node has a scaling method,
    else the rows (the last one of a step, as the readers take it) with a weight other than exactly 1."""
    if methods is None or not methods.get_column(methods.columns[1]).cast(pl.Utf8).is_in(_SCALING_METHODS).any():
        return weights.clear()
    period, time, weight = weights.columns[:3]
    return (weights.unique(subset=[period, time], keep="last", maintain_order=True)
            .filter(pl.col(weight).cast(pl.Float64, strict=False).ne_missing(1.0)))


def _same_reads(provider, reads: dict[tuple[str, str], object]) -> bool:
    """True when *provider* gives the scaling the recorded *reads* (frames equal in schema and values)."""
    inputs = _ScalingInputs(provider)
    for (op, name), was in reads.items():
        now = inputs.has(name) if op == "has" else inputs.get(name)
        if now is was:
            continue
        if not (isinstance(now, pl.DataFrame) and isinstance(was, pl.DataFrame)
                and now.schema == was.schema and now.equals(was, null_equal=True)):
            return False
    return True


# ``{Provider: {complete solve: (reads, outputs)}}`` of the last computation for each living Provider.  The rolls of a
# solve share one Provider (``_solve_state.compute_level_key``), and so do the stages of a market design, whose rolls
# alternate.  The entries go with the Provider, so no solve's frames outlive it here.
_LAST_CALLS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _inflow_scaling_outputs(input_dir: Path, solve_data_dir: Path, provider,
                            solve_name: str = "") -> dict[str, pl.DataFrame]:
    """``{provider key: frame}`` of :func:`emit_node_inflow_scaling_params`.

    The computation reads the Provider only (no reader value, no solve state), so its result is a function of the
    frames it reads: the last reads and result of each solve are kept (:data:`_LAST_CALLS`), and a call that would
    read the same (:func:`_same_reads`) gets that result.  The warnings of the computation are once per run, so a
    call that reuses the result has none to give."""
    of_solve = _LAST_CALLS.setdefault(provider, {})
    hit = of_solve.get(solve_name)
    if hit is not None and _same_reads(provider, hit[0]):
        return hit[1]
    inputs = _ScalingInputs(provider)
    out = _compute_inflow_scaling_outputs(input_dir, solve_data_dir, inputs)
    of_solve[solve_name] = (inputs.reads, out)
    return out


def _compute_inflow_scaling_outputs(input_dir: Path, solve_data_dir: Path,
                                    provider) -> dict[str, pl.DataFrame]:
    """:func:`_inflow_scaling_outputs`, computed (checks and warnings included)."""
    frames = _compute_inflow_scaling_frames(
        input_dir, solve_data_dir, provider=provider)
    from flextool import run_warnings
    with run_warnings.collecting():  # one line per code for the nodes of this pass
        check_inflow_scaling_inputs(input_dir, solve_data_dir, provider=provider, frames=frames)
    out = {f"solve_data/{basename}": df for basename, df in frames.items()}

    diag, diag_warnings = _compute_inflow_scaling_diagnostics(
        input_dir, solve_data_dir, provider=provider)
    out["solve_data/inflow_scaling_diagnostics.csv"] = diag
    if diag_warnings:
        run_warnings.warn_grouped(
            "W-0512", [(n, d) for n, d, _f in diag_warnings], per_run=True,
            details={(n, d): f"timeset_weights give f={f_val:.5f} (demand level {100.0 * (f_val - 1.0):+.2f}%)"
                     for n, d, f_val in diag_warnings})
    return out
