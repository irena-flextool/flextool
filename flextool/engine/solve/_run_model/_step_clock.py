"""Where each step of a sub-solve lies in time: the step clock (``solve_data/step_clock``), the base of the time
windows (``model/_windows.py``).

One row per (period, step) of the sub-solve, stochastic branch periods included, with the Float64 columns:

* ``hour``: the start of the step in hours after the start of its period (a branch period's: the period it
  branches from), measured on the period's base timeline (before ``new_stepduration`` aggregation) from the
  period's first step in the whole run, so a period split across the solves of a chain and a roll keep one origin;
* ``duration``: the step's hours;
* ``calendar``: the hours from Monday 1 January 1900 00:00 to the start of the period when every step of the base
  timeline is a date-time (``2030-01-01T06:00:00``, ``2030-01-01 06:00``); null otherwise;
* ``piece_start`` / ``piece_end``: the start and the end (hours after the period start) of the gap-free run of
  steps (a timeblock: no gap in the timeline) of the complete solve that holds the step.  A window never crosses a
  gap.  Null where the run continues in another solve of the run: the step before the complete solve's first step
  of the period is placed by an earlier sub-solve (null start), or the step after its last one by a later sub-solve
  (null end).  Only a complete solve that holds the period as one run continues; one with gaps keeps its pieces.
"""
from __future__ import annotations

from datetime import datetime

import polars as pl

#: The origin of the ``calendar`` column: a Monday, 00:00.
CALENDAR_EPOCH = datetime(1900, 1, 1)
CLOCK_COLUMNS: tuple[str, ...] = ("period", "step", "hour", "duration", "calendar", "piece_start", "piece_end")
_EPS = 1e-6


def empty_clock() -> pl.DataFrame:
    return pl.DataFrame(schema={"period": pl.Utf8, "step": pl.Utf8,
                                **{c: pl.Float64 for c in CLOCK_COLUMNS[2:]}})


def _parse_stamp(name: str) -> "datetime | None":
    try:
        when = datetime.fromisoformat(str(name).strip())
    except ValueError:
        return None
    return when.replace(tzinfo=None)


class StepClock:
    """The step clock of the run's sub-solves (one per cascade run).

    ``solves``: the sub-solves in run order; ``active_time_lists``: sub-solve → {period: steps}; ``complete_solve``:
    sub-solve → its complete solve; ``time_index``: the run's ``solve._carry_routing._TimeIndex``.
    """

    def __init__(self, solves: list, active_time_lists: dict, complete_solve: dict, time_index) -> None:
        self._index = time_index
        self._order = {s: i for i, s in enumerate(solves)}
        self._complete = dict(complete_solve)
        self._first_of: dict[str, int] = {}
        self._last_of: dict[str, int] = {}
        for s, i in self._order.items():
            cs = self._complete.get(s, s)
            self._first_of.setdefault(cs, i)
            self._last_of[cs] = i
        # base period → [(sub-solve position, start, end)] of every step the run places in it.
        self._placed: dict[str, list[tuple[int, float, float]]] = {}
        for s in solves:
            for period, steps in (active_time_lists.get(s) or {}).items():
                for entry in steps:
                    span = self._span(period, entry)
                    if span is not None:
                        self._placed.setdefault(span[0], []).append((self._order[s], span[1], span[2]))
        self._period_start = {base: min(a for _i, a, _b in spans) for base, spans in self._placed.items()}
        self._calendar: dict[str, "list[datetime] | None"] = {}

    def _span(self, period: str, entry) -> "tuple[str, float, float] | None":
        """``(base period, start, end)`` of a step in hours from its base timeline's start."""
        placed = self._index.start_hours(period, str(entry.timestep))
        if placed is None:
            return None
        return self._index.base_of(period), placed[1], placed[1] + float(entry.duration)

    def _stamps(self, root: str) -> "list[datetime] | None":
        if root not in self._calendar:
            stamps = [_parse_stamp(n) for n in self._index.step_names(root)]
            self._calendar[root] = stamps if stamps and all(s is not None for s in stamps) else None
        return self._calendar[root]

    def _calendar_start(self, base: str, period_steps: list, period: str) -> "float | None":
        """Hours from :data:`CALENDAR_EPOCH` to the start of the base period (None without date-time steps)."""
        if not period_steps:
            return None
        placed = self._index.start_hours(period, str(period_steps[0].timestep))
        if placed is None:
            return None
        root, first_hours = placed
        stamps = self._stamps(root)
        if stamps is None:
            return None
        names = self._index.step_names(root)
        at = {n: s for n, s in zip(names, stamps)}
        start = at.get(str(period_steps[0].timestep))
        if start is None:
            return None
        # The period starts (in the run) before this step by first_hours - period start.
        offset = first_hours - self._period_start.get(base, first_hours)
        return (start - CALENDAR_EPOCH).total_seconds() / 3600.0 - offset

    def _pieces(self, cs: str, complete: dict) -> dict[str, list[tuple[float, float]]]:
        """base period → the gap-free runs ``(start, end)`` (hours after the period start) of the complete solve,
        a start or end None where the run continues in an earlier or later sub-solve."""
        spans: dict[str, list[tuple[float, float]]] = {}
        for period, steps in complete.items():
            for entry in steps:
                span = self._span(period, entry)
                if span is not None:
                    spans.setdefault(span[0], []).append((span[1], span[2]))
        out: dict[str, list] = {}
        for base, items in spans.items():
            items.sort()
            runs: list[list[float]] = []
            for a, b in items:
                if runs and abs(a - runs[-1][1]) < _EPS:
                    runs[-1][1] = max(runs[-1][1], b)
                elif runs and a < runs[-1][1]:
                    runs[-1][1] = max(runs[-1][1], b)
                else:
                    runs.append([a, b])
            origin = self._period_start.get(base, runs[0][0])
            pieces: list = [(a - origin, b - origin) for a, b in runs]
            if len(runs) == 1:
                start, end = runs[0]
                first, last = self._first_of.get(cs, 0), self._last_of.get(cs, 0)
                others = self._placed.get(base, [])
                before = any(i < first and a < start - _EPS and b > start - _EPS for i, a, b in others)
                after = any(i > last and a < end + _EPS and b > end + _EPS for i, a, b in others)
                pieces = [(None if before else start - origin, None if after else end - origin)]
            out[base] = pieces
        return out

    def frame(self, solve: str, active_time_list: dict, complete_active_time_list: dict) -> pl.DataFrame:
        """The step clock of sub-solve ``solve`` (:data:`CLOCK_COLUMNS`), in period and step order."""
        cs = self._complete.get(solve, solve)
        pieces = self._pieces(cs, complete_active_time_list)
        rows: list[tuple] = []
        for period, steps in active_time_list.items():
            base = self._index.base_of(period)
            calendar = self._calendar_start(base, steps, period)
            origin = self._period_start.get(base)
            for entry in steps:
                span = self._span(period, entry)
                if span is None or origin is None:
                    continue
                start, end = span[1] - origin, span[2] - origin
                piece = next(((a, b) for a, b in pieces.get(base, [])
                              if (a is None or a <= start + _EPS) and (b is None or end <= b + _EPS)), (start, end))
                rows.append((str(period), str(entry.timestep), start, end - start, calendar, piece[0], piece[1]))
        if not rows:
            return empty_clock()
        return pl.DataFrame(rows, schema=empty_clock().schema, orient="row")
