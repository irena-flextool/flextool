"""The handoff of the max holding time: what entered and left each holding-time storage in the realised steps that a
later solve's windows may still reach, series of the realized timeline (``solve._realized_windows``; the rows are
``model/core/_storage_holding.py``)."""
from __future__ import annotations

import polars as pl

from flextool.engine.input._axis_enums import keys_utf8

from flextool.engine.model import _windows
from flextool.engine.model._balance_terms import balance_flow_values
from flextool.engine.model._common import _has_rows
from flextool.engine.model._self_discharge import capacity_energy
from flextool.engine.model._pdt_join import compute_nodeState_dt
from flextool.engine.model.core._storage_holding import (
    INBOUND,
    _links,
    carried_firsts,
    decay,
    deviation_rows,
    holding,
    holding_path,
    longest,
    reference,
)
from flextool.engine.model.core._storage_windows_handoff import chosen


def _state_flows(d, sol, nodes: list[str]) -> pl.DataFrame:
    """``(n, d, t, q_in, q_out)``: what entered and left the state of ``nodes`` in each step of the solved solve,
    MWh (the flow terms of the node balance by their sign, × the step duration, and the inflow by its sign)."""
    gn = pl.DataFrame({"g": ["holding"] * len(nodes), "n": nodes})
    flows = balance_flow_values(d, sol, group_nodes=gn)
    dur = keys_utf8(d.p_step_duration.frame.select("d", "t", pl.col("value").cast(pl.Float64).alias("_dt")), ("d", "t"))
    parts = [flows.join(dur, on=["d", "t"], how="inner")
             .select("n", "d", "t", q_in=pl.when(pl.col("term").is_in(sorted(INBOUND)))
                     .then(pl.col("value") * pl.col("_dt")).otherwise(0.0),
                     q_out=pl.when(pl.col("term").is_in(sorted(INBOUND))).then(0.0)
                     .otherwise(-pl.col("value") * pl.col("_dt")))]
    inflow = getattr(d, "p_inflow", None)
    if inflow is not None and inflow.frame.height > 0:
        q = (keys_utf8(inflow.frame.select("n", "d", "t", "value"), ("n", "d", "t"))
             .filter(pl.col("n").is_in(nodes)).with_columns(pl.col("value").cast(pl.Float64)))
        parts.append(q.select("n", "d", "t", q_in=pl.col("value").clip(lower_bound=0.0),
                              q_out=(-pl.col("value")).clip(lower_bound=0.0)))
    return pl.concat(parts, how="vertical").group_by("n", "d", "t").agg(pl.col("q_in").sum(), pl.col("q_out").sum())


def holding_history_handoff(flex_data, sol, last_step: "tuple[str, str] | None"
                            ) -> "tuple[pl.DataFrame, pl.DataFrame] | None":
    """``(cells, ends)`` of a solved solve, the holding history it hands on (series of the realized timeline,
    ``solve._realized_windows``): for each storage node a max holding time acts on, the steps on its state chain back
    from the last realized step ``last_step`` (period, step) that end less than its longest holding time (its own or a
    group's, in that period) before the end of that step.  ``cells`` = ``(node, period, d, t, start, duration, q_in,
    q_out, lnk)``: what entered (``q_in``) and left (``q_out``) the state there as in the state at the end of the step
    (× μ of the self-discharge; null where no flow term reaches the node) and the log of the part of the state the step
    keeps (``lnk``, :func:`decay`); ``start`` / ``duration`` on the step clock.  ``ends`` = ``(node, period,
    from_hour, baseline, continues, first_hour)``: where that longest window starts, the storage's baseline energy
    (MWh) in the period of ``last_step``, and whether the walk reaches back to the solve's first step (at
    ``first_hour``) where that step continues the history of the end it read (the history then goes on in that end's
    series).  A storage the walk reaches the first step of that continues a state without history (W-0668) gets the
    carried deviation from the baseline as a cell of no duration at ``first_hour``
    (``_storage_holding.deviation_rows``; ``lnk`` 0) and does not continue.  None when there is none."""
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
    last_d, end, last_base = str(last["d"][0]), float(last["end"][0]), str(last["base"][0])
    held = longest(d, h).filter(pl.col("d") == last_d).select("n", "value")
    if held.height == 0:
        return None
    anchors = held.select("n", d=pl.lit(last_d), t=pl.lit(str(last_step[1])),
                             from_hour=pl.lit(end) - pl.col("value"))
    cells = keys_utf8(compute_nodeState_dt(d).select("n", "d", "t")).filter(pl.col("n").is_in(h.held))
    path = holding_path(_links(d, h.held), _windows.time_path(d, clk))
    walk = _windows.walk_back(clk, path, anchors, ["n"])
    flows = _state_flows(d, sol, sorted(held["n"].to_list()))
    # The storages whose walk reaches the solve's first step where it continues a carried state: those with a read
    # history continue it, the others start from their carried deviation (W-0668, warned by the model build).
    starts = carried_firsts(d, walk.first, ["n"], None, clk).join(
        walk.first.select("n", "d_first", "t_first"), on="n", how="inner")
    hist = getattr(d, "holding_history", None)
    read = set(keys_utf8(hist.select(pl.col("node").alias("n")), ("n",))["n"].to_list()) if _has_rows(hist) else set()
    out = (walk.members.select("n", "d", "t")
           .join(decay(d, cells), on=["n", "d", "t"], how="left")
           .with_columns(pl.col("lnk").fill_null(0.0), pl.col("mu").fill_null(1.0))
           .join(flows, on=["n", "d", "t"], how="left")
           .join(clk.select("d", "t", pl.col("base").alias("period"), pl.col("hour").alias("start"), "duration"),
                 on=["d", "t"], how="inner")
           .select(pl.col("n").alias("node"), "period", "d", "t", "start", "duration",
                   q_in=pl.col("q_in") * pl.col("mu"), q_out=pl.col("q_out") * pl.col("mu"), lnk="lnk")
           .sort("node", "period", "start"))
    pseudo = starts.filter(~pl.col("n").is_in(sorted(read)))
    if pseudo.height > 0:
        dev = (deviation_rows(d, pseudo.select("n", "period", "first_hour"), reference(d, h))
               .join(pseudo.select("n", "d_first", "t_first"), on="n", how="inner"))
        out = pl.concat([out, dev.select(pl.col("n").alias("node"), "period", d="d_first", t="t_first",
                                         start="start", duration="duration", q_in="q_in", q_out="q_out",
                                         lnk=pl.lit(0.0))], how="vertical").sort("node", "period", "start", "duration")
    if out.height == 0:
        return None
    # The baseline energy of the period at its last realized step: a later solve that starts in another period moves
    # the state by the change of the baseline (_storage_holding.seam_terms).
    ref = keys_utf8(reference(d, h).select("n", "d", pl.col("value").cast(pl.Float64)), ("n", "d"))
    baseline = capacity_energy(d, held.select("n", d=pl.lit(last_d), t=pl.lit(str(last_step[1]))), ref,
                               chosen(sol), per_period=True)
    cont = starts.filter(pl.col("n").is_in(sorted(read))).select("n", "first_hour", continues=pl.lit(True))
    ends = (anchors.select("n", "from_hour")
            .join(baseline.select("n", pl.col("value").alias("baseline")), on="n", how="left")
            .join(cont, on="n", how="left")
            .select(pl.col("n").alias("node"), period=pl.lit(last_base), from_hour="from_hour", baseline="baseline",
                    continues=pl.col("continues").fill_null(False), first_hour="first_hour")
            .sort("node"))
    return out, ends
