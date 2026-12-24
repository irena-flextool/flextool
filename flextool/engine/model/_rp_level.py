"""The chronological level of a representative-period (blended-weight) storage node in a solved solve: its rebuilt
level on the timeline steps of each base period and the level each period's base-period chain starts from.  Read by
the output writer (``process_outputs.read_highs_solution.write_v_state_rp_level``) and by the storage level plan an
upper solve hands to the solves it contains (``preprocess.flex_data._handoff_storage._storage_level_plan``)."""
from __future__ import annotations

import polars as pl

from flextool.engine.model._common import _has_rows


def rebuild_rp_level(d, state: pl.DataFrame, inter: pl.DataFrame) -> "pl.DataFrame | None":
    """``(n, d, b, time, j, value)``: the level (state units, as ``v_state``) of each blended-weight node
    (``nodeState_rp``) on the timeline steps of its base periods (``rp_base_step``), every period of the solve.

    # ─── level[n,d,τ_j(b)] = v_state_inter[n,d,b] + Σ_r rp_weight[d,b,r] · (v_state[n,d,t_r(j)] − v_state[n,d,last_r])
    #   ∀ n ∈ nodeState_rp, (d,b,τ_j(b),j) ∈ rp_base_step; t_r(j) = the j-th step of block r, its last step where r
    #   is shorter than j

    ``state`` (n, d, t, value) and ``inter`` (n, d, b, value): the solved ``v_state`` and ``v_state_inter`` with
    Utf8 keys.  ``time`` is the base period's timeline step, ``j`` its position in the base period.  None without
    blended-weight nodes, base-period steps or blocks.
    """
    from flextool.engine.model.core._rp_storage import rp_block_steps

    if not (_has_rows(getattr(d, "nodeState_rp", None)) and getattr(d, "rp_base_step", None) is not None
            and getattr(d, "rp_base__rep", None) is not None):
        return None
    steps, _windows = rp_block_steps(d)
    if steps is None:
        return None
    nodes = sorted(str(x) for x in d.nodeState_rp["n"].cast(pl.Utf8).to_list())
    # Block r's step at each position j (d, r, j, t) and its last position.
    blocks = steps.select(d=pl.col("d").cast(pl.Utf8), r=pl.col("r").cast(pl.Utf8), t=pl.col("t").cast(pl.Utf8), j="j")
    length = blocks.group_by("d", "r").agg(n_r=pl.col("j").max())
    weights = d.rp_base__rep.frame.select(d=pl.col("d").cast(pl.Utf8), b=pl.col("b").cast(pl.Utf8),
                                          r=pl.col("r").cast(pl.Utf8), w=pl.col("value").cast(pl.Float64))
    base = d.rp_base_step.select(d=pl.col("d").cast(pl.Utf8), b=pl.col("b").cast(pl.Utf8),
                                 time=pl.col("t_base").cast(pl.Utf8), j=pl.col("position").cast(pl.Int64))
    at = (base.join(weights, on=["d", "b"], how="inner").join(length, on=["d", "r"], how="inner")
          .with_columns(j_r=pl.min_horizontal("j", "n_r"))
          .join(blocks.rename({"j": "j_r"}), on=["d", "r", "j_r"], how="inner")
          .join(blocks.rename({"j": "n_r", "t": "t_last"}), on=["d", "r", "n_r"], how="inner"))
    x = state.filter(pl.col("n").is_in(nodes))
    dev = (at.join(x.rename({"value": "x_t"}), on=["d", "t"], how="inner")
           .join(x.rename({"t": "t_last", "value": "x_last"}), on=["n", "d", "t_last"], how="inner")
           .group_by("n", "d", "b", "time")
           .agg(dev=(pl.col("w") * (pl.col("x_t") - pl.col("x_last"))).sum()))
    level = (dev.join(inter.rename({"value": "inter"}), on=["n", "d", "b"], how="inner")
             .with_columns(value=pl.col("inter") + pl.col("dev")))
    order = base.select("d", "time", "j", "b").unique(subset=["d", "time"], keep="first")
    out = (level.join(order, on=["d", "time", "b"], how="inner")
           .select("n", "d", "b", "time", "j", "value"))
    return out if out.height > 0 else None


def rp_period_start_levels(d, values) -> "pl.DataFrame | None":
    """``[node, period, value]``: the level (MWh) the base-period chain of each representative-period storage node
    starts each period of a solved solve from: v_state_inter at the period's first base period less that base
    period's weighted net change of its blocks (``model.core._rp_storage._rp_weighted_drift``), × state_unitsize.

    ``values(var)`` returns a solved variable as a frame (n, d, …, value) with Utf8 keys, or None.  None without
    representative-period nodes.
    """
    rp = getattr(d, "nodeState_rp", None)
    if not (_has_rows(rp) and getattr(d, "rp_base__rep", None) is not None
            and _has_rows(getattr(d, "p_rp_last_step", None)) and d.p_state_unitsize is not None):
        return None
    inter, state, start = values("v_state_inter"), values("v_state"), values("v_state_rp_start")
    if inter is None or state is None or start is None:
        return None
    if not _has_rows(getattr(d, "rp_base_first", None)):
        return None
    nodes = rp.select(pl.col("n").cast(pl.Utf8)).unique()
    # The first base period of each period: the earliest on the timeline (rp_base_first), never by name.
    first = d.rp_base_first.select(pl.col("d").cast(pl.Utf8), pl.col("b").cast(pl.Utf8))
    root = (inter.join(nodes, on="n", how="semi").join(first, on=["d", "b"], how="semi")
            .sort("n", "d"))
    rep = d.rp_base__rep.frame.select(pl.col("d").cast(pl.Utf8), pl.col("b").cast(pl.Utf8), pl.col("r").cast(pl.Utf8),
                                      pl.col("value").alias("w"))
    last = d.p_rp_last_step.select(pl.col("d").cast(pl.Utf8), pl.col("r").cast(pl.Utf8),
                                   pl.col("last_step").cast(pl.Utf8))
    drift = (root.select("n", "d", "b")
             .join(rep, on=["d", "b"], how="inner").join(last, on=["d", "r"], how="inner")
             .join(state.select("n", "d", pl.col("t").alias("last_step"), pl.col("value").alias("_end")),
                   on=["n", "d", "last_step"], how="left")
             .join(start.select("n", "d", pl.col("t").alias("r"), pl.col("value").alias("_start")),
                   on=["n", "d", "r"], how="left")
             .group_by("n", "d").agg((pl.col("w") * (pl.col("_end").fill_null(0.0) - pl.col("_start").fill_null(0.0)))
                                     .sum().alias("_drift")))
    su = d.p_state_unitsize.frame.select(pl.col("n").cast(pl.Utf8), pl.col("value").alias("su"))
    out = (root.join(drift, on=["n", "d"], how="left").join(su, on="n", how="inner")
           .select(pl.col("n").alias("node"), pl.col("d").alias("period"),
                   value=(pl.col("value") - pl.col("_drift").fill_null(0.0)) * pl.col("su"))
           .sort("node", "period"))
    return out if out.height > 0 else None
