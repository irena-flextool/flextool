"""The handoff of the window limits: the realised part of the window that holds the last realized step
(``SolveHandoff.window_realized``), which a later solve that ends the window counts (``model/_window_rows.py``).

Per flow group with a window flow limit (kinds ``max_window_flow`` / ``min_window_flow``) and per user constraint with
constraint_period_method window_total (kind ``window_total``), for the window that holds the last realized step and
does not end there:

    value = R_c + Σ_{(d,t) ∈ w, in this solve, up to the last realized step} Δ[d,t]·X[d,t]
    hours = H_c + Σ Δ[d,t] over the same steps
    limit = the carried value at the window's first step, else the value at its first step in this solve

with X the net flow into the group (``_flowgroup_accumulators._realized_net_flow``, the terms of
``_cumulative_invest._group_flow``) or the constraint's flow and online terms (coefficient × unitsize × flow, the
reverse flow of a one-variable two-way arc alike, coefficient × units online), evaluated on the solution; (R_c, H_c)
the carried part when the window began in an earlier solve.  A limit without a value there is ``inf`` (max) /
``-inf`` (min): no row.
"""
from __future__ import annotations

import polars as pl

from flextool.engine.model import _windows
from flextool.engine.model._common import _has_rows
from flextool.engine.model._window_rows import (
    CONSTRAINT_WHAT,
    FLOW_WHAT,
    MAX_KIND,
    MIN_KIND,
    TOTAL_KIND,
    _collected,
    _utf8,
    constraint_lengths,
    first_step_values,
    flow_lengths,
)

COLUMNS = ("kind", "entity", "period", "start", "value", "hours", "limit")
_ARC = ["p", "source", "sink"]


def _open_windows(d, lengths: pl.DataFrame, key: str, at: pl.DataFrame, *, what: str, entity: str):
    """``(windows, members)`` of the windows of ``lengths`` that hold the step ``at`` and do not end there:
    ``windows`` = ``(key, period, w_start, d_first, t_first, reached)``, ``members`` = ``(key, d, t, weight)`` their
    steps up to ``at`` on its path with the duration [h]; None without one."""
    through = _windows.window_through(d, lengths, [key], at, what=what, entity=entity)
    if through is None:
        return None
    held, first = through
    held = held.filter(~pl.col("closes"))
    if held.height == 0:
        return None
    windows = (held.join(first.rename({"d_end": "d", "t_end": "t"}), on=[key, "d", "t"], how="inner")
               .select(key, "period", "w_start", "d_first", "t_first", "reached"))
    clk = _windows.clock(d)
    walk = _windows.walk_back(clk, _windows.time_path(d, clk),
                              held.select(key, "d", "t", from_hour="w_start"), [key])
    members = (walk.members.join(clk.select("d", "t", "duration"), on=["d", "t"], how="inner")
               .select(key, "d", "t", weight=pl.col("duration") * pl.col("share")))
    return windows, members


def _part(d, windows: pl.DataFrame, members: pl.DataFrame, values: pl.DataFrame, key: str, kind: str,
          limits: pl.DataFrame, no_limit: float) -> pl.DataFrame:
    """The carrier rows of ``kind``: ``values`` ``(key, d, t, value)`` (the terms X on the members' steps) summed over
    the members, plus the carried part of a window that began earlier; the limit at the window's first step."""
    own = (members.join(values.group_by(key, "d", "t").agg(pl.col("value").sum()), on=[key, "d", "t"], how="left")
           .with_columns(pl.col("value").fill_null(0.0))
           .sort(key, "d", "t")
           .group_by(key, maintain_order=True)
           .agg((pl.col("value") * pl.col("weight")).sum().alias("own"), pl.col("weight").sum().alias("own_hours")))
    out = windows.join(own, on=key, how="left").with_columns(pl.col("own").fill_null(0.0),
                                                             pl.col("own_hours").fill_null(0.0))
    carry = getattr(d, "window_realized", None)
    if _has_rows(carry):
        carry = (carry.filter(pl.col("kind") == kind)
                 .select(pl.col("entity").alias(key), "period", pl.col("start").round(6).alias("_ws"),
                         R="value", H="hours", L="limit"))
        out = (out.with_columns(_ws=pl.col("w_start").round(6))
               .join(carry, on=[key, "period", "_ws"], how="left").drop("_ws")
               .with_columns(pl.when(pl.col("reached")).then(None).otherwise(pl.col(c)).alias(c)
                             for c in ("R", "H", "L")))
    else:
        out = out.with_columns(R=pl.lit(None, pl.Float64), H=pl.lit(None, pl.Float64), L=pl.lit(None, pl.Float64))
    first = limits.select(key, pl.col("d").alias("d_first"), pl.col("t").alias("t_first"), pl.col("value").alias("_v"))
    out = out.join(first, on=[key, "d_first", "t_first"], how="left")
    return out.select(kind=pl.lit(kind), entity=pl.col(key), period="period", start="w_start",
                      value=pl.col("own") + pl.col("R").fill_null(0.0),
                      hours=pl.col("own_hours") + pl.col("H").fill_null(0.0),
                      limit=pl.coalesce("L", "_v", pl.lit(no_limit)))


def _flow_parts(d, sol, at: pl.DataFrame) -> list[pl.DataFrame]:
    """The carrier rows of the window flow limits."""
    from flextool.engine.preprocess.emit._flowgroup_accumulators import _realized_net_flow

    gpn = getattr(d, "group_process_node", None)
    if not _has_rows(gpn):
        return []
    out = []
    for kind, no_limit in ((MAX_KIND, float("inf")), (MIN_KIND, float("-inf"))):
        param = getattr(d, f"pdt_{kind}", None)
        lengths = flow_lengths(d, kind)
        if param is None or lengths is None:
            continue
        found = _open_windows(d, lengths, "g", at, what=FLOW_WHAT, entity="flowGroup")
        if found is None:
            continue
        windows, members = found
        groups = gpn.select("g", "p", "n").filter(pl.col("g").cast(pl.Utf8).is_in(windows.get_column("g").to_list()))
        steps = _typed_steps(d, members.select("d", "t").unique())
        terms = _realized_net_flow(d, sol, groups.unique(), steps)
        values = (_utf8(pl.concat(terms, how="vertical"), ("g", "d", "t")) if terms
                  else pl.DataFrame(schema={"g": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8, "value": pl.Float64}))
        out.append(_part(d, windows, members, values, "g", kind, first_step_values(d, param, "g"), no_limit))
    return out


def _typed_steps(d, steps: pl.DataFrame) -> pl.DataFrame:
    """``steps`` ``(d, t)`` (Utf8) in the dtypes of the solve's ``dt``."""
    schema = d.dt.schema
    return steps.with_columns(pl.col("d").cast(schema["d"]), pl.col("t").cast(schema["t"]))


def _constraint_values(d, sol, cns: list[str], steps: pl.DataFrame) -> pl.DataFrame:
    """``(cn, d, t, value)`` (Utf8 keys): the flow and online terms of the constraints ``cns`` on ``steps`` (one row
    per term, not summed), evaluated on the solution."""
    from flextool.engine.model.core._prepare import _two_way_one_var_arcs
    from flextool.engine.output._coarse_flows import var_values

    parts: list[pl.DataFrame] = []
    typed = _typed_steps(d, steps)

    def on_steps(name: str) -> "pl.DataFrame | None":
        frame = var_values(sol, d, name)
        if frame is None or frame.height == 0:
            return None
        keys = [c for c in frame.columns if c != "value"]
        return _utf8(frame.join(typed, on=["d", "t"], how="semi"), keys).with_columns(pl.col("value").cast(pl.Float64))

    coef = getattr(d, "p_flow_constraint_coef", None)
    if coef is not None and _has_rows(getattr(d, "flow_constraint_idx", None)):
        coef = _utf8(_collected(coef.frame), (*_ARC, "cn")).filter(pl.col("cn").is_in(cns)).rename({"value": "coef"})
        us = _utf8(_collected(d.p_unitsize.frame), ("p",)).select("p", us=pl.col("value").cast(pl.Float64))
        idx = _utf8(d.flow_constraint_idx, (*_ARC, "cn")).filter(pl.col("cn").is_in(cns)).select(*_ARC, "cn")
        arcs = idx.join(coef, on=[*_ARC, "cn"], how="inner").join(us, on="p", how="left")
        two_way = _two_way_one_var_arcs(d)
        for name in ("v_flow", "v_flow_back"):
            on = arcs
            if name == "v_flow_back":
                if two_way is None or two_way.height == 0:
                    continue
                on = arcs.join(_utf8(two_way.select(_ARC), _ARC), on=_ARC, how="semi")
            flow = on_steps(name)
            if flow is None or on.height == 0:
                continue
            parts.append(flow.join(on, on=_ARC, how="inner")
                         .select("cn", "d", "t", value=pl.col("value") * pl.col("us").fill_null(1.0) * pl.col("coef")))
    online = getattr(d, "p_process_constraint_online_coeff", None)
    if online is not None:
        online = _utf8(_collected(online.frame), ("p", "cn")).filter(pl.col("cn").is_in(cns)).rename({"value": "coef"})
        for name in ("v_online_linear", "v_online_integer"):
            units = on_steps(name)
            if units is None or online.height == 0:
                continue
            parts.append(units.join(online, on="p", how="inner")
                         .select("cn", "d", "t", value=pl.col("value") * pl.col("coef")))
    if not parts:
        return pl.DataFrame(schema={"cn": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8, "value": pl.Float64})
    return pl.concat(parts, how="vertical")


def _constraint_parts(d, sol, at: pl.DataFrame) -> list[pl.DataFrame]:
    """The carrier rows of the window_total constraints."""
    lengths = constraint_lengths(d)
    if lengths is None:
        return []
    found = _open_windows(d, lengths, "cn", at, what=CONSTRAINT_WHAT, entity="constraint")
    if found is None:
        return []
    windows, members = found
    values = _constraint_values(d, sol, windows.get_column("cn").unique().to_list(),
                                members.select("d", "t").unique())
    limits = first_step_values(d, getattr(d, "pdt_constraint_window_constant", None), "cn")
    part = _part(d, windows, members, values, "cn", TOTAL_KIND, limits, 0.0)
    return [part]


def window_realized_handoff(flex_data, sol, last_step: "tuple[str, str] | None") -> "pl.DataFrame | None":
    """``SolveHandoff.window_realized`` of a solved solve (module docstring): the realised part of the window of each
    window limit that holds the last realized step ``last_step`` (period, step) and does not end there; None when
    there is none."""
    if (flex_data is None or sol is None or last_step is None
            or not _has_rows(getattr(flex_data, "step_clock", None))):
        return None
    at = pl.DataFrame({"d": [str(last_step[0])], "t": [str(last_step[1])]})
    parts = [p for p in (*_flow_parts(flex_data, sol, at), *_constraint_parts(flex_data, sol, at)) if p.height > 0]
    if not parts:
        return None
    return pl.concat(parts, how="vertical").select(COLUMNS).sort("kind", "entity")
