"""The handoff of the storage balance windows: the state at the start of the window open at the last realized step, a
point of the realized timeline (``solve._realized_windows``, quantity ``window_start``), which a later solve that
continues the window ends it at (``model/core/_storage_windows.py``)."""
from __future__ import annotations

import polars as pl

from flextool.engine.input._axis_enums import keys_utf8

from flextool.engine.model import _self_discharge
from flextool.engine.model import _windows
from flextool.engine.model._common import _has_rows
from flextool.engine.model.core._storage_windows import (
    GROUP,
    NODE,
    WHAT,
    _carried,
    group_lengths,
    node_lengths,
    start_sources,
    storage_of,
)


def _solved(sol, var: str) -> "pl.DataFrame | None":
    """A solved variable as ``(*dims, value)`` with Utf8 keys; None when the solve has none."""
    if var not in getattr(sol, "_vars", {}):
        return None
    frame = sol.value(var)
    if frame is None or frame.height == 0:
        return None
    return keys_utf8(frame, [c for c in frame.columns if c != "value"]).with_columns(pl.col("value").cast(pl.Float64))


def _source_values(d, sol, src: pl.DataFrame) -> pl.DataFrame:
    """``src`` (:func:`start_sources`, with ``n``, ``d_f``, ``t_f``) with ``value``: the state before the window in
    MWh, from the solved solve."""
    su = keys_utf8(d.p_state_unitsize.frame.select("n", pl.col("value").alias("_su")))
    parts = []
    for kind, var in (("state", "v_state"), ("rp_start", "v_state_rp_start")):
        rows = src.filter(pl.col("src") == kind)
        solved = _solved(sol, var)
        if rows.height == 0 or solved is None:
            continue
        parts.append(rows.join(solved.select("n", pl.col("d").alias("d_s"), pl.col("t").alias("t_s"), "value"),
                               on=["n", "d_s", "t_s"], how="inner")
                     .join(su, on="n", how="inner").with_columns(value=pl.col("value") * pl.col("_su")).drop("_su"))
    roll = src.filter(pl.col("src") == "roll")
    if roll.height > 0:
        parts.append(roll.join(keys_utf8(d.p_roll_continue_state.frame.select("n", "value")), on="n", how="inner"))
    planned = src.filter(pl.col("src") == "period_start")
    if planned.height > 0:
        parts.append(planned.join(_self_discharge.period_start_first(d).rename({"d": "d_f", "t": "t_f"}),
                                  on=["n", "d_f", "t_f"], how="inner"))
    fixed = src.filter(pl.col("src") == "fix_start")
    if fixed.height > 0:
        energy = _self_discharge.fix_start_energy(d, chosen(sol))
        if energy is not None:
            parts.append(fixed.join(energy.select("n", pl.col("d").alias("d_f"), pl.col("t").alias("t_f"), "value"),
                                    on=["n", "d_f", "t_f"], how="inner"))
    cols = [*src.columns, "value"]
    if not parts:
        return pl.DataFrame(schema={**src.schema, "value": pl.Float64})
    out = pl.concat([p.select(cols) for p in parts], how="vertical")
    # A window that starts at a max holding time's seam starts from the moved level (as the window row reads it).
    from flextool.engine.model.core._storage_holding import seam_energy
    seam = seam_energy(d, chosen(sol))
    if seam is not None and out.height > 0:
        out = (out.join(seam.select("n", pl.col("d").alias("d_f"), pl.col("t").alias("t_f"),
                                    pl.col("value").alias("_seam")), on=["n", "d_f", "t_f"], how="left")
               .with_columns(value=pl.col("value") + pl.col("_seam").fill_null(0.0)).drop("_seam"))
    return out


def chosen(sol):
    """``chosen(var, dims)`` of a solved solve: the variable ``var`` with its dims renamed ``dims`` (Utf8 keys; None
    without it), as ``_self_discharge.fix_start_energy`` / ``capacity_energy`` read the capacity variables."""
    def pick(var: str, dims: tuple) -> "pl.DataFrame | None":
        frame = _solved(sol, var)
        if frame is None:
            return None
        keys = [c for c in frame.columns if c != "value"]
        return frame.select([pl.col(k).alias(n) for k, n in zip(keys, dims)] + [pl.col("value")])
    return pick


def _open_window_starts(d, sol, at: pl.DataFrame, lengths: pl.DataFrame, key: str, kind: str,
                        members: "pl.DataFrame | None") -> "pl.DataFrame | None":
    """``(kind, entity, period, start, value, d_f, t_f)`` of the windows of ``lengths`` that hold the step ``at`` and
    do not end there, whose start this solve resolves: the state before its first step ``(d_f, t_f)`` (summed over a
    group's storages) where the window starts in the solve or no earlier solve handed its start over (a window with a
    carried start keeps the point an earlier solve wrote)."""
    through = _windows.window_through(d, lengths, [key], at, what=WHAT, entity="storage" if key == "n" else "group",
                                      names=storage_of(d) if key == "n" else None)
    if through is None:
        return None
    windows, first = through
    open_ = (windows.filter(~pl.col("closes"))
             .join(first.rename({"d_end": "d", "t_end": "t", "d_first": "d_f", "t_first": "t_f"}),
                   on=[key, "d", "t"], how="inner"))
    if open_.height == 0:
        return None
    earlier = _carried(d, kind, open_.filter(~pl.col("reached")), key)
    resolve = pl.concat([open_.filter(pl.col("reached")),
                         earlier.filter(pl.col("value").is_null()).select(open_.columns)], how="vertical")
    if resolve.height == 0:
        return None
    firsts = resolve.select(key, "period", "w_key", "d_f", "t_f").unique(subset=[key, "period", "w_key"])
    if key == "g":
        resolve = resolve.join(members, on="g", how="inner")
    src = start_sources(d, resolve.select(*dict.fromkeys([key, "period", "w_key", "n", "d_f", "t_f"])))
    values = (_source_values(d, sol, src).group_by(key, "period", "w_key")
              .agg(pl.col("value").sum()).select(key, "period", "w_key", "value"))
    out = values.join(firsts, on=[key, "period", "w_key"], how="inner").select(
        kind=pl.lit(kind), entity=pl.col(key), period="period", start="w_key", value="value", d_f="d_f", t_f="t_f")
    return out if out.height > 0 else None


def window_start_handoff(flex_data, sol, last_step: "tuple[str, str] | None") -> "pl.DataFrame | None":
    """The window starts a solved solve resolved (:func:`_open_window_starts`): for each storage node and storage group
    with a storage_balance_window, ``(kind, entity, period, start, value, d_f, t_f)`` the state (MWh) at the start of
    the window that holds the last realized step ``last_step`` (period, step), when the window does not end there,
    with the window's first step in the solve; None when there is none."""
    if (flex_data is None or sol is None or last_step is None
            or not _has_rows(getattr(flex_data, "step_clock", None))):
        return None
    nodes, groups = node_lengths(flex_data), group_lengths(flex_data)
    if nodes is None and groups is None:
        return None
    at = pl.DataFrame({"d": [str(last_step[0])], "t": [str(last_step[1])]})
    parts = []
    if nodes is not None:
        parts.append(_open_window_starts(flex_data, sol, at, nodes, "n", NODE, None))
    if groups is not None:
        parts.append(_open_window_starts(flex_data, sol, at, groups[0], "g", GROUP, groups[1]))
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    return pl.concat(parts, how="vertical").sort("kind", "entity")
