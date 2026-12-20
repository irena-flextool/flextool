"""Time windows: spans of hours inside a period, the shared base of the window features (storage balance windows;
max holding time, window flow limits and window user constraints build on the same API).

The rules (user docs: reference/storages.md "Windows"):

* A window length W [h] cuts the timeline into consecutive windows from its first step; on a timeline whose steps
  are date-times a W that is a multiple of 168 starts on Monday 00:00 and another multiple of 24 at midnight (the
  part before the first such boundary is a shorter first window).  Hours are counted on the period's base timeline
  (before ``new_stepduration``) from its first step (``solve._run_model._step_clock``), so every solve and roll of
  the run places a window at the same hours.  A period's first window starts at its first step.
* A gap in the timeline (between timeblocks) and the start of a representative block end a window; a window
  longer than a block is the block.  A window that continues in an earlier or later solve of the run (a period
  split across the solves of a chain, a roll) is the same window there.
* A window boundary inside a time step is a configuration error (:func:`step_windows`).
* Stochastic forecasts: a window follows each forecast's path in time (``dtttdt``: the step a step continues from,
  across the seam of a realization roll); the steps before the forecasts branch are shared.

API (each frame has Utf8 keys ``d`` / ``t``, hours Float64):

* :func:`clock` — ``(d, t, base, hour, duration, end, calendar, piece_start, piece_end)``, one row per step.
* :func:`time_path` — ``(d, t, d_prev, t_prev)``: the step each step continues in time (none at a window-ending
  gap, a block start or the start of the solve).
* :func:`step_windows` — the window of length W (per entity and period) that holds each step:
  ``(*keys, d, t, w_start, w_end, w_key, closes)``; ``closes``: the step ends its window; ``w_key``: the key by which
  a later solve or roll that continues the window finds its carried part (:func:`with_carry`).
* :func:`walk_back` — from anchor steps back along each one's path (or its entity's own path) to an hour
  ``from_hour``: the members with the share of their hours after ``from_hour`` (a step partly after it counts with
  that share: the per-step sliding windows of max holding time use this with ``from_hour`` = end − N), and per anchor
  its first member and whether the walk reached ``from_hour`` (else the window began before the solve).
* :func:`window_firsts` — the first step of each step's fixed window on its path (pointer doubling).
* :func:`fixed_windows` — the windows of length W that close in the solve and their first steps
  (:class:`FixedWindows`, whose ``members()`` walks them).  A row per window sits at its last step ``(d_end,
  t_end)``.  :func:`window_through` — the window that holds a given step (the carry of a later solve).

Window sums are plain hours (no timestep weight, no annualisation): a member's term × its duration × its share.
"""
from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._common import _has_rows
from flextool.engine.preprocess._step_relations import in_solve_order

EPS = 1e-6
#: Hours of the calendar alignment: a week (Monday 00:00 of the clock's calendar origin) and a day (midnight).
WEEK, DAY = 168.0, 24.0


def _utf8(frame: pl.DataFrame, cols) -> pl.DataFrame:
    return frame.with_columns([pl.col(c).cast(pl.Utf8) for c in cols if c in frame.columns])


def clock(d) -> pl.DataFrame:
    """``(d, t, base, hour, duration, end, calendar, piece_start, piece_end)`` of every step of the solve: the step
    clock (``FlexData.step_clock``) with ``base`` the period a branch period branches from (``period_branch``) and
    ``end`` = hour + duration.  Raises when a step of ``dt`` has no clock row (an internal error)."""
    raw = getattr(d, "step_clock", None)
    if not _has_rows(raw):
        raise FlexToolConfigError("time windows: the solve has no step clock (solve_data/step_clock); windows need "
                                  "a solve run by the cascade.")
    out = _utf8(raw, ("d", "t"))
    branch = getattr(d, "period_branch", None)
    base = pl.col("d")
    if _has_rows(branch):
        pairs = (_utf8(branch.select("d_upper", "d"), ("d_upper", "d"))
                 .filter(pl.col("d_upper") != pl.col("d"))
                 .select(pl.col("d_upper").alias("d"), pl.col("d").alias("_base")).unique(subset=["d"]))
        out = out.join(pairs, on="d", how="left")
        base = pl.coalesce("_base", "d")
    out = out.with_columns(base=base, end=pl.col("hour") + pl.col("duration"))
    rp_first = getattr(d, "rp_block_first", None)
    if _has_rows(rp_first):
        # Each representative block is a piece of its own (adjacent blocks stand for different base periods).
        starts = _utf8(rp_first.select("d", "t"), ("d", "t")).with_columns(_rp=pl.lit(1))
        rp = out.join(starts.select("d").unique(), on="d", how="semi")
        rp = (rp.join(starts, on=["d", "t"], how="left").sort("d", "hour")
              .with_columns(_blk=pl.col("_rp").fill_null(0).cum_sum().over("d"))
              .with_columns(piece_start=pl.col("hour").min().over("d", "_blk"),
                            piece_end=pl.col("end").max().over("d", "_blk"))
              .drop("_rp", "_blk"))
        out = pl.concat([out.join(starts.select("d").unique(), on="d", how="anti"), rp.select(out.columns)],
                        how="vertical")
    missing = _utf8(d.dt.select("d", "t"), ("d", "t")).join(out, on=["d", "t"], how="anti")
    if missing.height > 0:
        raise FlexToolConfigError(f"time windows: step {missing.row(0)} of the solve has no step clock row.")
    return out.select("d", "t", "base", "hour", "duration", "end", "calendar", "piece_start", "piece_end")


def time_path(d, clk: pl.DataFrame) -> pl.DataFrame:
    """``(d, t, d_prev, t_prev)``: the step each step continues in time on its path — the ``dtttdt`` predecessor
    (``d_previous``, ``t_previous_within_solve``) when it ends where the step starts, in the same base period and
    the same gap-free piece, and the step is not the first of a representative block."""
    lag = getattr(d, "dtttdt", None)
    if not _has_rows(lag):
        return pl.DataFrame(schema={c: pl.Utf8 for c in ("d", "t", "d_prev", "t_prev")})
    lag = (_utf8(lag.select("d", "t", "d_previous", "t_previous_within_solve"),
                 ("d", "t", "d_previous", "t_previous_within_solve"))
           .rename({"d_previous": "d_prev", "t_previous_within_solve": "t_prev"})
           .drop_nulls())
    now = clk.select("d", "t", "base", "hour", "piece_start")
    prev = clk.select(pl.col("d").alias("d_prev"), pl.col("t").alias("t_prev"), pl.col("base").alias("_pbase"),
                      pl.col("end").alias("_pend"))
    out = (lag.join(now, on=["d", "t"], how="inner").join(prev, on=["d_prev", "t_prev"], how="inner")
           .filter((pl.col("base") == pl.col("_pbase")) & ((pl.col("_pend") - pl.col("hour")).abs() < EPS)
                   & (pl.col("piece_start").is_null() | (pl.col("hour") > pl.col("piece_start") + EPS))))
    rp_first = getattr(d, "rp_block_first", None)
    if _has_rows(rp_first):
        out = out.join(_utf8(rp_first.select("d", "t"), ("d", "t")), on=["d", "t"], how="anti")
    return out.select("d", "t", "d_prev", "t_prev")


def step_windows(clk: pl.DataFrame, lengths: pl.DataFrame, keys: list[str], *, what: str, entity: str,
                 dt: pl.DataFrame, names: "dict[str, str] | None" = None) -> pl.DataFrame:
    """``(*keys, d, t, w_start, w_end, w_key, closes)``: for each entity (``keys``) and step of its periods, the
    window of length ``lengths.value`` (``(*keys, d, value)``, hours) that holds the step; ``w_start`` / ``w_end`` in
    hours from the start of the timeline, cut by the step's gap-free piece; ``w_key`` the window's key: the start of
    its span before that cut (hours, as ``w_start``), the same in every solve and roll that holds part of the window
    (a solve that starts inside a window cuts ``w_start`` at its first step, the solve that continues it does not
    know that cut); ``closes``: the step ends at ``w_end``.  A window boundary inside a step raises :class:`FlexToolConfigError` naming ``entity`` (its kind,
    e.g. ``storage``; ``names`` maps a key value to the name to show), the parameter ``what``, the length and the
    step (the first in solve order, ``dt``)."""
    w = lengths.select(*keys, pl.col("d").cast(pl.Utf8), pl.col("value").cast(pl.Float64).alias("W"))
    steps = w.join(clk, on="d", how="inner")
    cal = pl.col("calendar")
    unit = (pl.when(cal.is_not_null() & ((pl.col("W") % WEEK).abs() < EPS)).then(pl.lit(WEEK))
            .when(cal.is_not_null() & ((pl.col("W") % DAY).abs() < EPS)).then(pl.lit(DAY))
            .otherwise(None))
    steps = steps.with_columns(_u=unit)
    _check_calendar(steps, keys, what=what, entity=entity, names=names)
    # The first calendar boundary at or after the start of the timeline, hours after it (0: the timeline's start).
    anchor = pl.when(pl.col("_u").is_null()).then(0.0).otherwise((pl.col("_u") - cal % pl.col("_u")) % pl.col("_u"))
    steps = steps.with_columns(_a=anchor)
    steps = steps.with_columns(_k=((pl.col("hour") - pl.col("_a")) / pl.col("W") + EPS).floor())
    steps = steps.with_columns(_ns=pl.col("_a") + pl.col("_k") * pl.col("W"))
    steps = steps.with_columns(_ne=pl.col("_ns") + pl.col("W"))
    crossing = steps.filter(pl.col("end") > pl.col("_ne") + EPS)
    if crossing.height > 0:
        row = in_solve_order(crossing, dt, by=tuple(keys), step="t").row(0, named=True)
        name = "', '".join((names or {}).get(str(row[k]), str(row[k])) for k in keys)
        raise FlexToolConfigError(
            f"{entity} '{name}': {what} {row['W']:g} h puts a window boundary inside the time step '{row['t']}' of "
            f"period '{row['d']}' ({row['duration']:g} h, from {row['hour']:g} to {row['end']:g} h after the start of "
            f"the timeline); a window must start and end on time-step boundaries (on a date-time timeline a multiple of "
            f"24 h starts at midnight, of 168 h on Monday 00:00).")
    w_start = pl.max_horizontal(pl.col("_ns"), pl.col("piece_start").fill_null(float("-inf")))
    w_end = pl.min_horizontal(pl.col("_ne"), pl.col("piece_end").fill_null(float("inf")))
    return (steps.with_columns(w_start=w_start, w_end=w_end, w_key=pl.col("_ns"))
            .with_columns(closes=(pl.col("end") - pl.col("w_end")).abs() < EPS)
            .select(*keys, "d", "t", "w_start", "w_end", "w_key", "closes"))


def with_carry(frame: pl.DataFrame, carry: "pl.DataFrame | None", kind: str, key: str,
               columns: dict[str, str]) -> pl.DataFrame:
    """``frame`` (``key``, ``period``, ``w_key``, ...) with the carried part of each window an earlier solve began:
    the ``columns`` (carrier column -> new name) of the carrier rows ``carry`` (``(kind, entity, period, start,
    ...)``, ``FlexData.window_start_state`` / ``window_realized``, ``solve._realized_windows``) of ``kind`` whose ``(entity, period, start)``
    is the window's ``(key, period, w_key)``; null where none matches.  The one rule by which a window is the same
    window in every solve and roll that holds part of it."""
    if carry is None or carry.height == 0:
        return frame.with_columns(pl.lit(None, pl.Float64).alias(new) for new in columns.values())
    carry = (carry.filter(pl.col("kind") == kind)
             .select(pl.col("entity").cast(pl.Utf8).alias(key), pl.col("period").cast(pl.Utf8),
                     pl.col("start").round(6).alias("_wk"), *(pl.col(c).alias(n) for c, n in columns.items())))
    return (frame.with_columns(_wk=pl.col("w_key").round(6))
            .join(carry, on=[key, "period", "_wk"], how="left").drop("_wk"))


def _check_calendar(steps: pl.DataFrame, keys: list[str], *, what: str, entity: str,
                    names: "dict[str, str] | None") -> None:
    """Windows aligned on the calendar (``_u``: a day or a week) need the date-time names of a period's steps to keep
    one calendar phase: a name that jumps from the step durations by a span that is not a whole number of days
    (weeks) would put midnight (Monday 00:00) elsewhere than its own date-time says.  Error naming the entity, the
    length and the step."""
    aligned = steps.filter(pl.col("_u").is_not_null())
    if aligned.height == 0:
        return
    off = (aligned.sort(*keys, "d", "hour")
           .with_columns(_r=(pl.col("calendar") - pl.col("calendar").first().over(*keys, "d")).abs() % pl.col("_u"))
           .filter(pl.min_horizontal(pl.col("_r"), pl.col("_u") - pl.col("_r")) > EPS))
    if off.height == 0:
        return
    row = off.row(0, named=True)
    name = "', '".join((names or {}).get(str(row[k]), str(row[k])) for k in keys)
    span = "days" if row["_u"] == DAY else "weeks"
    raise FlexToolConfigError(
        f"{entity} '{name}': {what} {row['W']:g} h starts its windows at {'midnight' if span == 'days' else 'Monday 00:00'}, "
        f"but the date-time name of time step '{row['t']}' of period '{row['d']}' is not a whole number of {span} "
        f"from where the step durations of the timeline place it; name the steps by date-times that follow the step "
        f"durations, or jump by whole {span}.")


@dataclass(frozen=True)
class Walk:
    """The result of :func:`walk_back`.

    ``members``: ``(*keys, d_end, t_end, d, t, share)``, the anchor step itself included (share 1 when
    ``from_hour`` is at or before its start).  ``first``: ``(*keys, d_end, t_end, d_first, t_first, reached)`` per
    anchor, the earliest member and whether it starts at or before ``from_hour`` (False: the path ends before, at the
    start of the solve: the window began in an earlier solve).
    """
    members: pl.DataFrame
    first: pl.DataFrame


def walk_back(clk: pl.DataFrame, path: pl.DataFrame, anchors: pl.DataFrame, keys: list[str]) -> Walk:
    """Walk from each anchor ``(*keys, d, t, from_hour)`` back along :func:`time_path` while the steps end after
    ``from_hour`` (:class:`Walk`).  A ``path`` that has key columns (of ``keys``) is per entity: each anchor follows
    the path of its own entity (the max holding time walks each storage's own state chain).  One join per step of the
    longest walk: for the first step of a fixed window alone, :func:`window_firsts` is faster."""
    on = [*(k for k in keys if k in path.columns), "d", "t"]
    hours = clk.select("d", "t", "hour", "duration", "end")
    cur = (anchors.select(*keys, "d", "t", pl.col("from_hour").cast(pl.Float64))
           .with_columns(d_end=pl.col("d"), t_end=pl.col("t"))
           .join(hours, on=["d", "t"], how="inner"))
    cols = [*keys, "d_end", "t_end", "d", "t", "from_hour", "hour", "duration", "end"]
    parts = [cur.select(cols)]
    for _ in range(clk.height):
        nxt = (cur.filter(pl.col("hour") > pl.col("from_hour") + EPS)
               .select(*keys, "d_end", "t_end", "from_hour", "d", "t")
               .join(path, on=on, how="inner")
               .select(*keys, "d_end", "t_end", "from_hour", pl.col("d_prev").alias("d"), pl.col("t_prev").alias("t"))
               .join(hours, on=["d", "t"], how="inner")
               .filter(pl.col("end") > pl.col("from_hour") + EPS))
        if nxt.height == 0:
            break
        parts.append(nxt.select(cols))
        cur = nxt
    allm = pl.concat(parts, how="vertical")
    members = allm.select(*keys, "d_end", "t_end", "d", "t",
                          share=((pl.col("end") - pl.max_horizontal("hour", "from_hour")) / pl.col("duration"))
                          .clip(0.0, 1.0))
    first = (allm.sort(*keys, "d_end", "t_end", "hour")
             .group_by(*keys, "d_end", "t_end", maintain_order=True)
             .agg(pl.col("d").first().alias("d_first"), pl.col("t").first().alias("t_first"),
                  (pl.col("hour").first() <= pl.col("from_hour").first() + EPS).alias("reached")))
    return Walk(members=members, first=first)


def window_firsts(clk: pl.DataFrame, path: pl.DataFrame, steps: pl.DataFrame) -> pl.DataFrame:
    """``(d, t, w_start, d_first, t_first, reached)``: for each step ``(d, t)`` of ``steps`` (with its window's
    ``w_start``) the first step of its window on its path, and whether that step starts at ``w_start`` (False: the
    window began before the solve).  Pointer doubling over the steps of the windows: log2 of the longest window's
    steps joins, not one per step as :func:`walk_back`."""
    cells = steps.select("d", "t", "w_start").unique()
    hours = clk.select("d", "t", "hour")
    jump = (cells.join(hours, on=["d", "t"], how="inner")
            .join(path, on=["d", "t"], how="left")
            .with_columns(follow=(pl.col("hour") > pl.col("w_start") + EPS) & pl.col("d_prev").is_not_null())
            .select("d", "t", "w_start",
                    d_j=pl.when("follow").then("d_prev").otherwise("d"),
                    t_j=pl.when("follow").then("t_prev").otherwise("t")))
    for _ in range(64):
        nxt = (jump.join(jump.select(pl.col("d").alias("d_j"), pl.col("t").alias("t_j"), "w_start",
                                     pl.col("d_j").alias("_d"), pl.col("t_j").alias("_t")),
                         on=["d_j", "t_j", "w_start"], how="left")
               .select("d", "t", "w_start", d_j=pl.coalesce("_d", "d_j"), t_j=pl.coalesce("_t", "t_j")))
        if nxt.join(jump, on=["d", "t", "w_start", "d_j", "t_j"], how="anti").height == 0:
            break
        jump = nxt
    return (jump.join(hours.select(pl.col("d").alias("d_j"), pl.col("t").alias("t_j"), pl.col("hour").alias("_h")),
                      on=["d_j", "t_j"], how="left")
            .select("d", "t", "w_start", d_first="d_j", t_first="t_j",
                    reached=(pl.col("_h") - pl.col("w_start")).abs() < EPS))


@dataclass(frozen=True)
class FixedWindows:
    """The windows of length W of the entities (``keys``) that close in the solve.

    ``steps``: :func:`step_windows`.  ``first``: ``(*keys, d_end, t_end, d_first, t_first, reached)``, each closing
    window's last step ``(d_end, t_end)`` and its first step (:func:`window_firsts`).  ``starts``: ``(*keys, d_end,
    t_end, period, w_start, w_key)``, the window's base period, start (hours from the start of the timeline) and key
    (:func:`step_windows`, the key of a carried window part).  :meth:`members` walks each window (:func:`walk_back`): its steps, share 1.
    """
    keys: tuple[str, ...]
    clk: pl.DataFrame
    path: pl.DataFrame
    steps: pl.DataFrame
    first: pl.DataFrame
    starts: pl.DataFrame

    def members(self) -> pl.DataFrame:
        """``(*keys, d_end, t_end, d, t, share)``: the steps of each closing window (on its path)."""
        anchors = self.starts.select(*self.keys, pl.col("d_end").alias("d"), pl.col("t_end").alias("t"),
                                     pl.col("w_start").alias("from_hour"))
        return walk_back(self.clk, self.path, anchors, list(self.keys)).members


def _firsts_of(clk: pl.DataFrame, path: pl.DataFrame, steps: pl.DataFrame, rows: pl.DataFrame,
               keys: list[str]) -> pl.DataFrame:
    """``(*keys, d_end, t_end, d_first, t_first, reached)`` of the steps ``rows`` (``(*keys, d, t, w_start)``);
    ``steps``: every step of their windows (the jump table of :func:`window_firsts`)."""
    firsts = window_firsts(clk, path, steps)
    return (rows.select(*keys, "d", "t", "w_start").join(firsts, on=["d", "t", "w_start"], how="inner")
            .select(*keys, pl.col("d").alias("d_end"), pl.col("t").alias("t_end"), "d_first", "t_first", "reached"))


def fixed_windows(d, lengths: pl.DataFrame, keys: list[str], *, what: str, entity: str,
                  names: "dict[str, str] | None" = None) -> "FixedWindows | None":
    """The fixed windows of ``lengths`` (``(*keys, d, value)``, hours) that close in the solve; None without one
    (``what``, ``entity``, ``names``: :func:`step_windows`)."""
    clk = clock(d)
    steps = step_windows(clk, lengths, keys, what=what, entity=entity, dt=d.dt, names=names)
    closing = steps.filter(pl.col("closes"))
    if closing.height == 0:
        return None
    path = time_path(d, clk)
    starts = (closing.join(clk.select("d", "t", "base"), on=["d", "t"], how="inner")
              .select(*keys, pl.col("d").alias("d_end"), pl.col("t").alias("t_end"), pl.col("base").alias("period"),
                      "w_start", "w_key"))
    return FixedWindows(keys=tuple(keys), clk=clk, path=path, steps=steps,
                        first=_firsts_of(clk, path, steps, closing, keys),
                        starts=starts)


def realized_steps(d) -> "pl.DataFrame | None":
    """``(d, t)`` (Utf8): the steps the solve realises (``realized_dispatch``); None when it has none."""
    realized = getattr(d, "realized_dispatch", None)
    if not _has_rows(realized):
        return None
    cols = realized.columns
    return realized.select(pl.col("period" if "period" in cols else "d").cast(pl.Utf8).alias("d"),
                           pl.col("step" if "step" in cols else "t").cast(pl.Utf8).alias("t")).unique()


def unseen_windows(d, lengths: pl.DataFrame, keys: list[str], fw: "FixedWindows | None", *, what: str,
                   entity: str, names: "dict[str, str] | None" = None) -> pl.DataFrame:
    """``(*keys, period, w_key, w_start, w_end)``: the windows of ``lengths`` that hold a step the solve realises but
    do not end in the solve (``fw``: :func:`fixed_windows` of the same lengths, None when none ends in it); empty
    when there is none."""
    schema = {**{k: pl.Utf8 for k in keys}, "period": pl.Utf8, **{c: pl.Float64 for c in ("w_key", "w_start",
                                                                                          "w_end")}}
    done = realized_steps(d)
    if done is None:
        return pl.DataFrame(schema=schema)
    if fw is not None:
        clk, steps = fw.clk, fw.steps
    else:
        clk = clock(d)
        steps = step_windows(clk, lengths, keys, what=what, entity=entity, dt=d.dt, names=names)
    held = (steps.join(done, on=["d", "t"], how="semi")
            .join(clk.select("d", "t", "base"), on=["d", "t"], how="inner")
            .select(*keys, pl.col("base").alias("period"), "w_key", "w_start", "w_end").unique())
    if fw is not None:
        # Within the solve a window is its (period, w_start): the pieces of one W window cut by a gap share w_key.
        held = held.join(fw.starts.select(*keys, "period", "w_start").unique(), on=[*keys, "period", "w_start"],
                         how="anti")
    return held.select(list(schema)).sort(*keys, "period", "w_start")


def check_rolls_see_windows(d, unseen: pl.DataFrame, key: str, *, what: str, entity: str,
                            names: "dict[str, str] | None" = None, solve: "str | None" = None) -> None:
    """A roll of a rolling solve that realises a part of a window whose end it does not see (``unseen``:
    :func:`unseen_windows`): configuration error naming the entity, the window and the solve.  The roll writes no
    row for such a window, so it may use up the window (charge a balance window's storage it cannot refill, run a
    window limit's flow to its limit early) and leave a later roll infeasible.  The rolls that hold the last step of
    their solve instance (``roll_closes_solve``) may: the next solve of the run continues the window."""
    if unseen.height == 0 or not getattr(d, "solve_is_rolling", False) or getattr(d, "roll_closes_solve", False):
        return
    row = unseen.row(0, named=True)
    name = (names or {}).get(str(row[key]), str(row[key]))
    raise FlexToolConfigError(
        f"{entity} '{name}': roll '{solve or ''}' of a rolling solve realises a part of its {what} window from "
        f"{row['w_start']:g} to {row['w_end']:g} h (hours after the timeline's first step, period '{row['period']}') "
        f"but does not see the window's end, so a later roll could not keep the window.  Each roll must see the end "
        f"of every window it realises a part of: make rolling_solve_horizon at least rolling_solve_jump plus the "
        f"window's length ({row['w_end'] - row['w_start']:g} h here), or line the windows up with the rolls.")


def window_through(d, lengths: pl.DataFrame, keys: list[str], at: pl.DataFrame, *, what: str, entity: str,
                   names: "dict[str, str] | None" = None) -> "tuple[pl.DataFrame, pl.DataFrame] | None":
    """The window of each entity that holds the step ``at`` (``(d, t)``, e.g. the last realized step): ``(windows,
    first)`` with ``windows`` = ``(*keys, d, t, period, w_start, w_end, w_key, closes)`` and ``first`` its first step on
    the path (``(*keys, d_end, t_end, d_first, t_first, reached)``, :func:`window_firsts`); None when no entity has
    a window there."""
    clk = clock(d)
    steps = step_windows(clk, lengths, keys, what=what, entity=entity, dt=d.dt, names=names)
    held = steps.join(_utf8(at.select("d", "t"), ("d", "t")), on=["d", "t"], how="semi")
    if held.height == 0:
        return None
    held = held.join(clk.select("d", "t", pl.col("base").alias("period")), on=["d", "t"], how="inner")
    # The jump table needs every step of the windows the walk may pass through.
    first = _firsts_of(clk, time_path(d, clk),
                       steps.join(held.select(*keys, "w_start").unique(), on=[*keys, "w_start"], how="semi"), held,
                       keys)
    return held.select(*keys, "d", "t", "period", "w_start", "w_end", "w_key", "closes"), first
