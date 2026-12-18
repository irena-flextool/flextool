"""The delayed units' realized input flows as a series of the realized timeline, and the inflow history a sub-solve
reads from it (specs/release_4.8.0/realized_store/r5/spec.md, D4).

A delayed unit (``unit.delay``) takes its inputs some hours later (``preprocess/params/_derived/_delay``).  The flows
a sub-solve realizes reach the steps of the sub-solves after it: each sub-solve writes, with its realized end
(``RealizedEnd.series``), the input flow of every delayed input arc ``(process, source)`` per realized cell, MW
(``v_flow · unitsize``, quantity :data:`DELAY_FLOW`, kind ``power``).  A realization sibling's parent writes none (its
sibling realizes the same window right after it); a planning roll writes no end at all.

At its start a sub-solve reads, through the ends it continues from (``RealizedTimeline.ends_read``: a nested level
sees its own level and deeper), the cells of each base period in the max-delay hours before its first step there, laid
back to back so that the last one ends at that step (the delay's clock counts the modelled steps in order, not the
gaps between time blocks): ``handoff/delay_history`` ``[process, source, period, lag, duration,
value]``, ``lag`` the hours from a cell's end to the first step.
"""
from __future__ import annotations

import polars as pl

from flextool.engine.solve._realized_timeline import _EPS, RealizedTimeline

#: The realized input flow of a delayed input arc (MW per cell), keys ``(process, source)``.
DELAY_FLOW = "delay_flow"
HISTORY_SCHEMA = {"process": pl.Utf8, "source": pl.Utf8, "period": pl.Utf8, "lag": pl.Float64,
                  "duration": pl.Float64, "value": pl.Float64}


def delay_series(flex_data, sol) -> list[tuple]:
    """``[((process, source), period, step, duration, value)]``: the realized input flow (MW) of each delayed input
    arc of the solved sub-solve per realized cell (``realized_dispatch``); empty without one."""
    from flextool.engine.output._coarse_flows import var_values

    arcs = getattr(flex_data, "process_source_sink_delayed", None) if flex_data is not None else None
    realized = getattr(flex_data, "realized_dispatch", None) if flex_data is not None else None
    duration = getattr(flex_data, "p_step_duration", None) if flex_data is not None else None
    if (sol is None or arcs is None or arcs.height == 0 or realized is None or realized.height == 0
            or duration is None):
        return []
    arcs = (arcs.select(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink"))
            .filter(pl.col("sink") == pl.col("p")).unique())
    flow = var_values(sol, flex_data, "v_flow")
    if arcs.height == 0 or flow is None or flow.height == 0:
        return []
    cells = realized.select(pl.col(realized.columns[0]).cast(pl.Utf8).alias("d"),
                            pl.col(realized.columns[1]).cast(pl.Utf8).alias("t")).unique(maintain_order=True)
    unitsize = flex_data.p_unitsize.frame.select(pl.col("p").cast(pl.Utf8), us=pl.col("value").cast(pl.Float64))
    rows = (flow.select(*(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink", "d", "t")),
                        pl.col("value").cast(pl.Float64))
            .join(arcs, on=["p", "source", "sink"], how="semi")
            .join(cells, on=["d", "t"], how="inner")
            .join(unitsize, on="p", how="left")
            .join(duration.frame.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8),
                                        dur=pl.col("value").cast(pl.Float64)), on=["d", "t"], how="inner")
            .sort("p", "source", "d", "t"))
    return [((p, s), d, t, dur, v * (1.0 if us is None else us))
            for p, s, _k, d, t, v, us, dur in rows.select("p", "source", "sink", "d", "t", "value", "us", "dur")
            .iter_rows()]


def max_delay(delay_durations: "dict | None") -> float:
    """The longest delay (h) of ``SolveConfig.delay_durations`` (unit → a delay, or ``[[delay, weight], ...]``); 0
    without one."""
    out = 0.0
    for value in (delay_durations or {}).values():
        for td in ([v[0] for v in value] if isinstance(value, (list, tuple)) else [value]):
            try:
                out = max(out, float(td))
            except (TypeError, ValueError):
                continue
    return out


def first_hours(timeline: RealizedTimeline, active_time_list: dict) -> dict:
    """``{base period: hour}``: where the sub-solve's first step in each base period starts on the clock (its steps
    ``active_time_list`` ``{period: [step, ...]}``)."""
    out: dict[str, float] = {}
    for period, steps in (active_time_list or {}).items():
        for step in steps:
            cell = timeline.cell(period, step.timestep, float(step.duration))
            if cell is not None and (cell.base not in out or cell.start < out[cell.base]):
                out[cell.base] = cell.start
    return out


def delay_history(timeline: RealizedTimeline, solve: str, first_hours: dict, max_delay: float
                  ) -> "pl.DataFrame | None":
    """``handoff/delay_history`` of ``solve`` (module docstring): ``first_hours`` ``{base period: hour}`` of its first
    step in each base period it holds, ``max_delay`` the longest delay (h).  None without a realized cell before."""
    if max_delay <= 0.0 or not first_hours:
        return None
    seqs = frozenset(w.seq for w in timeline.ends_read(solve))
    if not seqs:
        return None
    rows = []
    for keys in timeline.series_keys(DELAY_FLOW, seqs=seqs):
        for base, first in sorted(first_hours.items()):
            before = []
            for start, duration, value in timeline.cells(DELAY_FLOW, keys, "power", base=base, seqs=seqs,
                                                         since=first - max_delay):
                end = min(start + duration, first)
                if end - start > _EPS:
                    before.append((start, end - start, value))
            lag = 0.0
            for _start, duration, value in sorted(before, reverse=True):
                if lag >= max_delay - _EPS:
                    break
                rows.append((*keys, base, lag, duration, value))
                lag += duration
    if not rows:
        return None
    return pl.DataFrame(rows, schema=HISTORY_SCHEMA, orient="row")


__all__ = ["DELAY_FLOW", "delay_history", "delay_series", "first_hours", "max_delay"]
