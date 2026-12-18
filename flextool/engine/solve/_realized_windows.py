"""The window and holding history of the realized timeline: the series a sub-solve's end writes for the time windows
open at its end and for the max holding time, and the ``handoff/*`` frames a later sub-solve reads from them.

A sub-solve's end (``RealizedEnd.series``, written with the end by ``RealizedTimeline.write_end``) holds:

* ``window_start`` (kind, entity, period, w_key): the state (MWh) at the start of a storage balance window open at its
  end, a point at the window's first step, written by the solve that resolved it (it holds the window's start, or no
  earlier start was visible to it; ``model/core/_storage_windows_handoff``);
* ``window_flow`` / ``window_hours`` (kind, entity, period, w_key): per realized step of a window limit's window open
  at its end, Δ·X (the net flow of a flow group, MWh; the terms of a window_total constraint) and Δ (hours);
  ``window_limit`` (same keys): the limit at the window's first step, written by the solve that had none handed over
  (``model/_window_rows_handoff``);
* ``holding_in`` / ``holding_out`` (node, period): per realized step on a holding-time storage's state chain inside
  its longest holding time back from the end, what entered / left the state as in the state at the end of the step;
  ``holding_lnk`` (node, period): the log of the part of the state the step keeps (``model/core/_storage_holding``).
  The end's ``holding_end`` frame holds per node where that longest window starts and the baseline energy.

A sub-solve reads them through the ends it continues from (``RealizedTimeline.visible``: the nesting level and
"realized before my first step" rule of the end states), later writes replacing the hours they cover
(:func:`carried_frames`).  Keys and values are those of the old whole-frame carriers, so the model reads the same
``FlexData.window_start_state`` / ``window_realized`` / ``holding_history``.
"""
from __future__ import annotations

import math

import polars as pl

from flextool.engine.solve._realized_timeline import RealizedTimeline

_EPS = 1e-6

WINDOW_START, WINDOW_FLOW, WINDOW_HOURS, WINDOW_LIMIT = "window_start", "window_flow", "window_hours", "window_limit"
HOLDING_IN, HOLDING_OUT, HOLDING_LNK = "holding_in", "holding_out", "holding_lnk"

WINDOW_START_SCHEMA = {"kind": pl.Utf8, "entity": pl.Utf8, "period": pl.Utf8, "start": pl.Float64,
                       "value": pl.Float64}
WINDOW_REALIZED_SCHEMA = {"kind": pl.Utf8, "entity": pl.Utf8, "period": pl.Utf8, "start": pl.Float64,
                          "value": pl.Float64, "hours": pl.Float64, "limit": pl.Float64}
HOLDING_SCHEMA = {"node": pl.Utf8, "period": pl.Utf8, "start": pl.Float64, "duration": pl.Float64,
                  "q_in": pl.Float64, "q_out": pl.Float64, "baseline": pl.Float64}


def _key(kind, entity, period, start) -> tuple:
    return str(kind), str(entity), str(period), round(float(start), 6)


def end_series(window_starts: "pl.DataFrame | None", window_parts: "tuple | None",
               holding: "tuple | None") -> dict:
    """``RealizedEnd.series`` (rows ``(keys, period, step, duration, value)``) of the producers' frames:
    ``window_starts`` (``_storage_windows_handoff.window_start_handoff``), ``window_parts`` ``(cells, limits)``
    (``_window_rows_handoff.window_realized_handoff``), ``holding`` ``(cells, ends)``
    (``_storage_holding_handoff.holding_history_handoff``; its ``ends`` go to ``RealizedEnd.holding_end``)."""
    out: dict[str, list] = {}
    if window_starts is not None:
        out[WINDOW_START] = [(_key(k, e, p, s), d, t, 0.0, v) for k, e, p, s, v, d, t in
                             window_starts.select("kind", "entity", "period", "start", "value", "d_f", "t_f")
                             .iter_rows()]
    if window_parts is not None:
        cells, limits = window_parts
        rows = list(cells.select("kind", "entity", "period", "start", "d", "t", "duration", "value", "hours")
                    .iter_rows())
        out[WINDOW_FLOW] = [(_key(k, e, p, s), d, t, dur, v) for k, e, p, s, d, t, dur, v, _h in rows]
        out[WINDOW_HOURS] = [(_key(k, e, p, s), d, t, dur, h) for k, e, p, s, d, t, dur, _v, h in rows]
        out[WINDOW_LIMIT] = [(_key(k, e, p, s), d, t, 0.0, lim) for k, e, p, s, d, t, lim in
                             limits.select("kind", "entity", "period", "start", "d", "t", "limit").iter_rows()]
    if holding is not None:
        rows = list(holding[0].select("node", "period", "d", "t", "duration", "q_in", "q_out", "lnk").iter_rows())
        out[HOLDING_LNK] = [((str(n), str(p)), d, t, dur, lnk) for n, p, d, t, dur, _i, _o, lnk in rows]
        # a step without a flow term at the node is no history row, but still replaces what an earlier solve
        # realized there: NaN
        out[HOLDING_IN] = [((str(n), str(p)), d, t, dur, math.nan if q is None else q)
                           for n, p, d, t, dur, q, _o, _l in rows]
        out[HOLDING_OUT] = [((str(n), str(p)), d, t, dur, math.nan if q is None else q)
                            for n, p, d, t, dur, _i, q, _l in rows]
    return out


def carried_frames(timeline: RealizedTimeline, solve: str, *, produced: bool = False) -> dict:
    """``{field: frame | None}`` of the ``handoff/*`` window and holding frames ``solve`` reads (after
    ``RealizedTimeline.state_at``): ``window_start_state``, ``window_realized``, ``holding_history``.  ``produced``:
    the frames a solve that continues ``solve``'s own end would read (the ends ``solve`` read and its own end; for
    the ``produced_handoff/*`` keys, inspection only)."""
    ends = timeline.ends_read(solve)
    if produced:
        own = timeline.end_write(solve)
        ends = ends + ([own] if own is not None else [])
    seqs = frozenset(w.seq for w in ends)
    return {"window_start_state": _window_starts(timeline, seqs),
            "window_realized": _window_parts(timeline, seqs),
            "holding_history": _holding(timeline, ends, seqs)}


def _open_keys(timeline: RealizedTimeline, quantity: str, seqs: frozenset) -> list[tuple]:
    """Per (kind, entity, period) the key of the latest window written (the one a reader may still be inside)."""
    latest: dict[tuple, tuple] = {}
    for key in timeline.series_keys(quantity, seqs=seqs):
        held = latest.get(key[:3])
        if held is None or key[3] > held[3]:
            latest[key[:3]] = key
    return [latest[k] for k in sorted(latest)]


def _window_starts(timeline: RealizedTimeline, seqs: frozenset) -> "pl.DataFrame | None":
    """``[kind, entity, period, start, value]``: the start state of each storage window, its latest visible point."""
    rows = []
    for key in _open_keys(timeline, WINDOW_START, seqs):
        found = timeline.latest(WINDOW_START, key, seqs=seqs)
        if found is not None:
            rows.append((*key, found[1]))
    return pl.DataFrame(rows, schema=WINDOW_START_SCHEMA, orient="row") if rows else None


def _window_parts(timeline: RealizedTimeline, seqs: frozenset) -> "pl.DataFrame | None":
    """``[kind, entity, period, start, value, hours, limit]``: the realized part of each window limit's window, the
    history of its Δ·X and Δ over the window's hours, and its limit (the latest visible point; null without one)."""
    rows = []
    for key in _open_keys(timeline, WINDOW_HOURS, seqs):
        hours = timeline.cells(WINDOW_HOURS, key, "energy", seqs=seqs)
        if not hours:
            continue
        span = [(key[3], max(a + d for a, d, _v in hours) - key[3])]
        value = timeline.history(WINDOW_FLOW, key, None, span, "energy", seqs=seqs)[0]
        held = timeline.history(WINDOW_HOURS, key, None, span, "energy", seqs=seqs)[0]
        limit = timeline.latest(WINDOW_LIMIT, key, seqs=seqs)
        rows.append((*key, 0.0 if value is None else value, 0.0 if held is None else held,
                     None if limit is None else limit[1]))
    return pl.DataFrame(rows, schema=WINDOW_REALIZED_SCHEMA, orient="row") if rows else None


def _holding(timeline: RealizedTimeline, ends: list, seqs: frozenset) -> "pl.DataFrame | None":
    """``[node, period, start, duration, q_in, q_out, baseline]``: per node the holding history of the latest end it
    continues its level from (none when that end has none for it): that end's steps and, back from them while the
    steps join in time and end after the start of its longest holding window, the steps earlier ends realized; each
    q decayed by the steps after it (× e^{Σ lnk})."""
    latest: dict[str, "pl.DataFrame | None"] = {}
    for write in ends:
        if write.state is None:
            continue
        held = write.realized.holding_end
        for node in write.state["node"].cast(pl.Utf8).to_list():
            latest[node] = (held.filter(pl.col("node") == node)
                            if held is not None and held.height > 0 else None)
    rows = []
    for node in sorted(latest):
        end = latest[node]
        if end is None or end.height == 0:
            continue
        period, from_hour, baseline = end.row(0)[1:4]
        key = (node, str(period))
        lnk = {(a, d): v for a, d, v in timeline.cells(HOLDING_LNK, key, "energy", seqs=seqs)}
        q_in = {(a, d): v for a, d, v in timeline.cells(HOLDING_IN, key, "energy", seqs=seqs)}
        q_out = {(a, d): v for a, d, v in timeline.cells(HOLDING_OUT, key, "energy", seqs=seqs)}
        chain, after = [], 0.0
        steps = sorted(lnk, reverse=True)
        for i, (a, d) in enumerate(steps):
            if a + d <= from_hour + _EPS:
                break
            if i > 0 and abs(a + d - steps[i - 1][0]) > _EPS:
                break
            qi, qo = q_in.get((a, d), math.nan), q_out.get((a, d), math.nan)
            if not (math.isnan(qi) and math.isnan(qo)):
                decayed = math.exp(after)
                chain.append((node, str(period), a, d, qi * decayed, qo * decayed, baseline))
            after += lnk[(a, d)]
        rows.extend(reversed(chain))
    return pl.DataFrame(rows, schema=HOLDING_SCHEMA, orient="row") if rows else None


__all__ = ["WINDOW_START", "WINDOW_FLOW", "WINDOW_HOURS", "WINDOW_LIMIT", "HOLDING_IN", "HOLDING_OUT", "HOLDING_LNK",
           "carried_frames", "end_series"]
