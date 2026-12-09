"""The handoff of the max holding time: what entered and left each holding-time storage in the realised steps that a
later solve's windows may still reach (``SolveHandoff.holding_history``; the rows are
``model/core/_storage_holding.py``)."""
from __future__ import annotations

import polars as pl

from flextool.engine.model import _windows
from flextool.engine.model._balance_terms import balance_flow_values
from flextool.engine.model._common import _has_rows
from flextool.engine.model._self_discharge import capacity_energy
from flextool.engine.model._pdt_join import compute_nodeState_dt
from flextool.engine.model.core._storage_holding import (
    HISTORY_SCHEMA,
    INBOUND,
    STEP,
    _links,
    carried_firsts,
    carried_history,
    decay,
    history_shares,
    holding,
    holding_path,
    longest,
    reference,
    window_coefficients,
)
from flextool.engine.model.core._storage_windows import _utf8
from flextool.engine.model.core._storage_windows_handoff import _solved


def _state_flows(d, sol, nodes: list[str]) -> pl.DataFrame:
    """``(n, d, t, q_in, q_out)``: what entered and left the state of ``nodes`` in each step of the solved solve,
    MWh (the flow terms of the node balance by their sign, × the step duration, and the inflow by its sign)."""
    gn = pl.DataFrame({"g": ["holding"] * len(nodes), "n": nodes})
    flows = balance_flow_values(d, sol, group_nodes=gn)
    dur = _utf8(d.p_step_duration.frame.select("d", "t", pl.col("value").cast(pl.Float64).alias("_dt")), ("d", "t"))
    parts = [flows.join(dur, on=["d", "t"], how="inner")
             .select("n", "d", "t", q_in=pl.when(pl.col("term").is_in(sorted(INBOUND)))
                     .then(pl.col("value") * pl.col("_dt")).otherwise(0.0),
                     q_out=pl.when(pl.col("term").is_in(sorted(INBOUND))).then(0.0)
                     .otherwise(-pl.col("value") * pl.col("_dt")))]
    inflow = getattr(d, "p_inflow", None)
    if inflow is not None and inflow.frame.height > 0:
        q = (_utf8(inflow.frame.select("n", "d", "t", "value"), ("n", "d", "t"))
             .filter(pl.col("n").is_in(nodes)).with_columns(pl.col("value").cast(pl.Float64)))
        parts.append(q.select("n", "d", "t", q_in=pl.col("value").clip(lower_bound=0.0),
                              q_out=(-pl.col("value")).clip(lower_bound=0.0)))
    return pl.concat(parts, how="vertical").group_by("n", "d", "t").agg(pl.col("q_in").sum(), pl.col("q_out").sum())


def holding_history_handoff(flex_data, sol, last_step: "tuple[str, str] | None") -> "pl.DataFrame | None":
    """``SolveHandoff.holding_history`` of a solved solve: for each storage node a max holding time acts on, the
    steps on its state chain back from the last realized step ``last_step`` (period, step) that end less than its
    longest holding time (its own or a group's, in that period) before the end of that step, with what entered
    (``q_in``) and left (``q_out``) the state there as still in the state at the end of ``last_step`` (decayed by the
    self-discharge since); where the walk reaches the start of the solve, also the carried history of earlier
    solves still inside it; ``baseline``: the storage's baseline energy (MWh) in the period of ``last_step``.  None
    when there is none."""
    if (flex_data is None or sol is None or last_step is None
            or not _has_rows(getattr(flex_data, "step_clock", None))):
        return None
    d = flex_data
    h = holding(d)
    if h is None:
        return None
    clk = _windows.clock(d)
    last = clk.filter((pl.col("d") == str(last_step[0])) & (pl.col("t") == str(last_step[1])))
    if last.height == 0:
        return None
    last_d, end = str(last["d"][0]), float(last["end"][0])
    held = longest(d, h).filter(pl.col("d") == last_d).select("n", "value")
    if held.height == 0:
        return None
    anchors = held.select("n", d=pl.lit(last_d), t=pl.lit(str(last_step[1])),
                             from_hour=pl.lit(end) - pl.col("value"))
    cells = _utf8(compute_nodeState_dt(d).select("n", "d", "t")).filter(pl.col("n").is_in(h.held))
    path = holding_path(_links(d, h.held), _windows.time_path(d, clk))
    walk = _windows.walk_back(clk, path, anchors, ["n"])
    coef, total = window_coefficients(walk, ["n"], None, clk, decay(d, cells))
    flows = _state_flows(d, sol, sorted(held["n"].to_list())).rename({"d": STEP[0], "t": STEP[1]})
    own = (coef.join(flows, on=["n", *STEP], how="inner")
           .join(clk.select(pl.col("d").alias(STEP[0]), pl.col("t").alias(STEP[1]), pl.col("base").alias("period"),
                            pl.col("hour").alias("start"), "duration"), on=list(STEP), how="inner")
           .select("n", "period", "start", "duration", q_in=pl.col("q_in") * pl.col("w"),
                   q_out=pl.col("q_out") * pl.col("w")))
    parts = [own]
    starts = carried_firsts(d, walk.first, ["n"], None, clk)
    if starts.height > 0:
        carried = (starts.join(anchors.select("n", "from_hour"), on="n", how="inner")
                   .join(total, on=["n", "d", "t"], how="inner"))
        rows = history_shares(carried.join(carried_history(d, starts, reference(d, h), None),
                                           on=["n", "period"], how="inner"))
        parts.append(rows.select("n", "period", "start", "duration", q_in=pl.col("q_in") * pl.col("lnk").exp(),
                                 q_out=pl.col("q_out") * pl.col("lnk").exp()))
    out = pl.concat([p.select(*[c for c in HISTORY_SCHEMA if c != "baseline"]) for p in parts], how="vertical")
    if out.height == 0:
        return None
    # The baseline energy of the period at its last realized step: a later solve that starts in another period moves
    # the state by the change of the baseline (_storage_holding.seam_terms).
    ref = _utf8(reference(d, h).select("n", "d", pl.col("value").cast(pl.Float64)), ("n", "d"))
    baseline = capacity_energy(d, held.select("n", d=pl.lit(last_d), t=pl.lit(str(last_step[1]))), ref,
                               lambda var, dims: _chosen(sol, var, dims), per_period=True)
    out = out.join(baseline.select("n", pl.col("value").alias("baseline")), on="n", how="left")
    return out.select(list(HISTORY_SCHEMA)).rename({"n": "node"}).sort("node", "period", "start")


def _chosen(sol, var: str, dims: tuple) -> "pl.DataFrame | None":
    """A solved variable with its dims renamed ``dims`` (``_self_discharge.capacity_energy``)."""
    frame = _solved(sol, var)
    if frame is None:
        return None
    keys = [c for c in frame.columns if c != "value"]
    return frame.select([pl.col(k).alias(n) for k, n in zip(keys, dims)] + [pl.col("value")])
