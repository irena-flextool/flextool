"""The handoff of the window limits: the realised part of the window that holds the last realized step, series of the
realized timeline (``solve._realized_windows``) which a later solve that ends the window counts
(``model/_window_rows.py``).

Per flow group with a window flow limit (kinds ``max_window_flow`` / ``min_window_flow``) and per user constraint with
constraint_period_method window_total (kind ``window_total``), for the window w that holds the last realized step and
does not end there, per step (d,t) of w in this solve up to the last realized step (on its path):

    value = Δ[d,t]·X[d,t]   (quantity ``window_flow``)
    hours = Δ[d,t]          (quantity ``window_hours``)

and, when no earlier solve handed the window's limit over, ``limit`` = the value at the window's first step in this
solve (quantity ``window_limit``; a limit without a value there is ``inf`` (max) / ``-inf`` (min) / 0 (window_total)),
with X the net flow into the group (``_flowgroup_accumulators._realized_net_flow``, the terms of
``_cumulative_invest._group_flow``) or the constraint's flow and online terms (coefficient × unitsize × flow, the
reverse flow of a one-variable two-way arc alike, coefficient × units online), evaluated on the solution.  The parts
earlier solves realized are their own series: the reader sums them (``_realized_windows.carried_frames``).
"""
from __future__ import annotations

import polars as pl

from flextool.engine.input._axis_enums import keys_utf8

from flextool.engine.model import _windows
from flextool.engine.model._common import _has_rows
from flextool.engine.model._window_rows import (
    CONSTRAINT_WHAT,
    FLOW_WHAT,
    MAX_KIND,
    MIN_KIND,
    TOTAL_KIND,
    constraint_lengths,
    first_step_values,
    flow_lengths,
)

#: The realized member cells of the open windows, and the limits this solve resolved.
CELL_COLUMNS = ("kind", "entity", "period", "start", "d", "t", "duration", "value", "hours")
LIMIT_COLUMNS = ("kind", "entity", "period", "start", "d", "t", "limit")
_ARC = ["p", "source", "sink"]


def _open_windows(d, lengths: pl.DataFrame, key: str, at: pl.DataFrame, *, what: str, entity: str):
    """``(windows, members)`` of the windows of ``lengths`` that hold the step ``at`` and do not end there:
    ``windows`` = ``(key, period, w_start, w_key, d_first, t_first, reached)``, ``members`` = ``(key, d, t, duration,
    weight)`` their steps up to ``at`` on its path with the step's duration and the part of it in the window [h]; None
    without one."""
    through = _windows.window_through(d, lengths, [key], at, what=what, entity=entity)
    if through is None:
        return None
    held, first = through
    held = held.filter(~pl.col("closes"))
    if held.height == 0:
        return None
    windows = (held.join(first.rename({"d_end": "d", "t_end": "t"}), on=[key, "d", "t"], how="inner")
               .select(key, "period", "w_start", "w_key", "d_first", "t_first", "reached"))
    clk = _windows.clock(d)
    walk = _windows.walk_back(clk, _windows.time_path(d, clk),
                              held.select(key, "d", "t", from_hour="w_start"), [key])
    members = (walk.members.join(clk.select("d", "t", "duration"), on=["d", "t"], how="inner")
               .select(key, "d", "t", "duration", weight=pl.col("duration") * pl.col("share")))
    return windows, members


def _part(d, windows: pl.DataFrame, members: pl.DataFrame, values: pl.DataFrame, key: str, kind: str,
          limits: pl.DataFrame, no_limit: float) -> "tuple[pl.DataFrame, pl.DataFrame]":
    """``(cells, limits)`` of ``kind`` (:data:`CELL_COLUMNS`, :data:`LIMIT_COLUMNS`): ``values`` ``(key, d, t, value)``
    (the terms X on the members' steps) × the member's hours in the window, per member; the limit at the window's
    first step where no earlier solve handed it over."""
    cells = (members.join(values.group_by(key, "d", "t").agg(pl.col("value").sum()), on=[key, "d", "t"], how="left")
             .with_columns(pl.col("value").fill_null(0.0))
             .join(windows.select(key, "period", "w_key"), on=key, how="inner")
             .sort(key, "d", "t")
             .select(kind=pl.lit(kind), entity=pl.col(key), period="period", start="w_key", d="d", t="t",
                     duration="duration", value=pl.col("value") * pl.col("weight"), hours="weight"))
    out = (_windows.with_carry(windows, getattr(d, "window_realized", None), kind, key, {"limit": "L"})
           .with_columns(pl.when(pl.col("reached")).then(None).otherwise(pl.col("L")).alias("L"))
           .filter(pl.col("L").is_null()))
    first = limits.select(key, pl.col("d").alias("d_first"), pl.col("t").alias("t_first"), pl.col("value").alias("_v"))
    out = out.join(first, on=[key, "d_first", "t_first"], how="left")
    return cells, out.select(kind=pl.lit(kind), entity=pl.col(key), period="period", start="w_key", d="d_first",
                             t="t_first", limit=pl.coalesce("_v", pl.lit(no_limit)))


def _flow_parts(d, sol, at: pl.DataFrame) -> "list[tuple[pl.DataFrame, pl.DataFrame]]":
    """The ``(cells, limits)`` of the window flow limits (:func:`_part`)."""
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
        values = (keys_utf8(pl.concat(terms, how="vertical"), ("g", "d", "t")) if terms
                  else pl.DataFrame(schema={"g": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8, "value": pl.Float64}))
        out.append(_part(d, windows, members, values, "g", kind, first_step_values(d, param, "g"), no_limit))
    return out


def _typed_steps(d, steps: pl.DataFrame) -> pl.DataFrame:
    """``steps`` ``(d, t)`` (Utf8) in the dtypes of the solve's ``dt``."""
    schema = d.dt.schema
    return steps.with_columns(pl.col("d").cast(schema["d"]), pl.col("t").cast(schema["t"]))


def constraint_values(d, sol, cns: list[str], steps: pl.DataFrame) -> pl.DataFrame:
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
        return keys_utf8(frame.join(typed, on=["d", "t"], how="semi"), keys).with_columns(pl.col("value").cast(pl.Float64))

    coef = getattr(d, "p_flow_constraint_coef", None)
    if coef is not None and _has_rows(getattr(d, "flow_constraint_idx", None)):
        coef = keys_utf8(coef.frame, (*_ARC, "cn")).filter(pl.col("cn").is_in(cns)).rename({"value": "coef"})
        us = keys_utf8(d.p_unitsize.frame, ("p",)).select("p", us=pl.col("value").cast(pl.Float64))
        idx = keys_utf8(d.flow_constraint_idx, (*_ARC, "cn")).filter(pl.col("cn").is_in(cns)).select(*_ARC, "cn")
        arcs = idx.join(coef, on=[*_ARC, "cn"], how="inner").join(us, on="p", how="left")
        two_way = _two_way_one_var_arcs(d)
        for name in ("v_flow", "v_flow_back"):
            on = arcs
            if name == "v_flow_back":
                if two_way is None or two_way.height == 0:
                    continue
                on = arcs.join(keys_utf8(two_way.select(_ARC), _ARC), on=_ARC, how="semi")
            flow = on_steps(name)
            if flow is None or on.height == 0:
                continue
            parts.append(flow.join(on, on=_ARC, how="inner")
                         .select("cn", "d", "t", value=pl.col("value") * pl.col("us").fill_null(1.0) * pl.col("coef")))
    online = getattr(d, "p_process_constraint_online_coeff", None)
    if online is not None:
        online = keys_utf8(online.frame, ("p", "cn")).filter(pl.col("cn").is_in(cns)).rename({"value": "coef"})
        for name in ("v_online_linear", "v_online_integer"):
            units = on_steps(name)
            if units is None or online.height == 0:
                continue
            parts.append(units.join(online, on="p", how="inner")
                         .select("cn", "d", "t", value=pl.col("value") * pl.col("coef")))
    if not parts:
        return pl.DataFrame(schema={"cn": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8, "value": pl.Float64})
    return pl.concat(parts, how="vertical")


def _constraint_parts(d, sol, at: pl.DataFrame) -> "list[tuple[pl.DataFrame, pl.DataFrame]]":
    """The ``(cells, limits)`` of the window_total constraints (:func:`_part`)."""
    lengths = constraint_lengths(d)
    if lengths is None:
        return []
    found = _open_windows(d, lengths, "cn", at, what=CONSTRAINT_WHAT, entity="constraint")
    if found is None:
        return []
    windows, members = found
    values = constraint_values(d, sol, windows.get_column("cn").unique().to_list(),
                                members.select("d", "t").unique())
    limits = first_step_values(d, getattr(d, "pdt_constraint_window_constant", None), "cn")
    part = _part(d, windows, members, values, "cn", TOTAL_KIND, limits, 0.0)
    return [part]


def window_realized_handoff(flex_data, sol, last_step: "tuple[str, str] | None"
                            ) -> "tuple[pl.DataFrame, pl.DataFrame] | None":
    """``(cells, limits)`` of a solved solve (module docstring; :data:`CELL_COLUMNS`, :data:`LIMIT_COLUMNS`): the
    realised steps in this solve of the window of each window limit that holds the last realized step ``last_step``
    (period, step) and does not end there, and the limits it resolved; None when there is no such window."""
    if (flex_data is None or sol is None or last_step is None
            or not _has_rows(getattr(flex_data, "step_clock", None))):
        return None
    at = pl.DataFrame({"d": [str(last_step[0])], "t": [str(last_step[1])]})
    parts = [*_flow_parts(flex_data, sol, at), *_constraint_parts(flex_data, sol, at)]
    cells = [c for c, _l in parts if c.height > 0]
    if not cells:
        return None
    limits = [lim.select(LIMIT_COLUMNS) for _c, lim in parts if lim.height > 0]
    return (pl.concat([c.select(CELL_COLUMNS) for c in cells], how="vertical"),
            pl.concat(limits, how="vertical") if limits else pl.DataFrame(
                schema={**{c: pl.Utf8 for c in ("kind", "entity", "period")}, "start": pl.Float64, "d": pl.Utf8,
                        "t": pl.Utf8, "limit": pl.Float64}))
