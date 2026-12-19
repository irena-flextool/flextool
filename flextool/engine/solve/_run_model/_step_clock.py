"""Where each step of a sub-solve lies in time: the step clock (``solve_data/step_clock``), the base of the time
windows (``model/_windows.py``).

One row per (period, step) of the sub-solve, stochastic branch periods included, with the Float64 columns:

* ``hour``: the start of the step in hours from the first step of the period's base timeline (the timeline before
  ``new_stepduration`` aggregation; a branch period's: the period it branches from), so every roll and every solve
  of the run places a step, and so a window, at the same hours;
* ``duration``: the step's hours;
* ``calendar``: when every step of the base timeline is a date-time (``2030-01-01T06:00:00``, ``2030-01-01 06:00``),
  the hours from Monday 1 January 1900 00:00 to the step's date-time minus its ``hour``: the calendar time of the
  clock's origin as the step's name places it (the first step's date-time when the names follow the step durations;
  a timeline whose names jump, e.g. selected weeks named by their real dates, places later steps from their own
  names); null otherwise;
* ``piece_start`` / ``piece_end``: the start and the end (hours, as ``hour``) of the gap-free run of steps (a
  timeblock: no gap in the timeline) of the complete solve that holds the step.  A window never crosses a gap.  Null
  where the run continues in another solve of the run: a complete solve that holds the period as one run continues
  an earlier sub-solve whose complete solve also holds the period as one run and ends where this one starts (null
  start), and a later one that starts where this one ends (null end).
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


def _runs(spans: list[tuple[float, float]]) -> list[list[float]]:
    """The gap-free runs ``[start, end]`` of the step spans."""
    runs: list[list[float]] = []
    for a, b in sorted(spans):
        if runs and a <= runs[-1][1] + _EPS:
            runs[-1][1] = max(runs[-1][1], b)
        else:
            runs.append([a, b])
    return runs


class StepClock:
    """The step clock of the run's sub-solves (one per cascade run).

    ``solves``: the sub-solves in run order; ``active_time_lists``: sub-solve → {period: steps}; ``complete_solve``:
    sub-solve → its complete solve; ``time_index``: the run's ``solve._carry_routing._TimeIndex``.
    """

    def __init__(self, solves: list, active_time_lists: dict, complete_solve: dict, time_index) -> None:
        self._index = time_index
        self._complete = dict(complete_solve)
        self._first_of: dict[str, int] = {}
        self._last_of: dict[str, int] = {}
        for i, s in enumerate(solves):
            cs = self._complete.get(s, s)
            self._first_of.setdefault(cs, i)
            self._last_of[cs] = i
        # (complete solve, base period) → the spans of the steps its sub-solves place there.
        spans: dict[tuple[str, str], list[tuple[float, float]]] = {}
        for s in solves:
            cs = self._complete.get(s, s)
            for period, steps in (active_time_lists.get(s) or {}).items():
                for entry in steps:
                    span = self._span(period, entry)
                    if span is not None:
                        spans.setdefault((cs, span[0]), []).append((span[1], span[2]))
        # base period → [(first and last sub-solve position, start, end)] of the complete solves that hold it as one
        # run (the ones a window may continue into or from).
        self._single: dict[str, list[tuple[int, int, float, float]]] = {}
        for (cs, base), items in spans.items():
            runs = _runs(items)
            if len(runs) == 1:
                self._single.setdefault(base, []).append(
                    (self._first_of.get(cs, 0), self._last_of.get(cs, 0), runs[0][0], runs[0][1]))
        self._calendar: dict[str, "dict[str, float] | None"] = {}

    def _span(self, period: str, entry) -> "tuple[str, float, float] | None":
        """``(base period, start, end)`` of a step in hours from its base timeline's first step."""
        placed = self._index.start_hours(period, str(entry.timestep))
        if placed is None:
            return None
        return self._index.base_of(period), placed[1], placed[1] + float(entry.duration)

    def _calendar_of(self, period: str, entry) -> "float | None":
        """Hours from :data:`CALENDAR_EPOCH` to the step's date-time minus its hour on the clock (None without
        date-time steps): the ``calendar`` column (module docstring)."""
        placed = self._index.start_hours(period, str(entry.timestep))
        if placed is None:
            return None
        root = placed[0]
        if root not in self._calendar:
            names = self._index.step_names(root)
            stamps = [_parse_stamp(n) for n in names]
            offsets: "dict[str, float] | None" = None
            if stamps and all(s is not None for s in stamps):
                offsets, hour = {}, 0.0
                for i, (name, stamp) in enumerate(zip(names, stamps)):
                    offsets[name] = (stamp - CALENDAR_EPOCH).total_seconds() / 3600.0 - hour
                    hour += self._index.hours(root, i, i + 1)
            self._calendar[root] = offsets
        offsets = self._calendar[root]
        return None if offsets is None else offsets.get(str(entry.timestep))

    def _pieces(self, cs: str, complete: dict) -> dict[str, list[tuple]]:
        """base period → the gap-free runs ``(start, end)`` of the complete solve, a start or end None where the run
        continues in an earlier or later sub-solve (module docstring)."""
        spans: dict[str, list[tuple[float, float]]] = {}
        for period, steps in complete.items():
            for entry in steps:
                span = self._span(period, entry)
                if span is not None:
                    spans.setdefault(span[0], []).append((span[1], span[2]))
        first, last = self._first_of.get(cs, 0), self._last_of.get(cs, 0)
        out: dict[str, list[tuple]] = {}
        for base, items in spans.items():
            runs = _runs(items)
            if len(runs) > 1:
                out[base] = [(a, b) for a, b in runs]
                continue
            start, end = runs[0]
            others = self._single.get(base, [])
            before = any(o_last < first and abs(o_end - start) < _EPS for _f, o_last, _s, o_end in others)
            after = any(o_first > last and abs(o_start - end) < _EPS for o_first, _l, o_start, _e in others)
            out[base] = [(None if before else start, None if after else end)]
        return out

    def frame(self, solve: str, active_time_list: dict, complete_active_time_list: dict) -> pl.DataFrame:
        """The step clock of sub-solve ``solve`` (:data:`CLOCK_COLUMNS`), in period and step order."""
        pieces = self._pieces(self._complete.get(solve, solve), complete_active_time_list)
        rows: list[tuple] = []
        for period, steps in active_time_list.items():
            for entry in steps:
                span = self._span(period, entry)
                if span is None:
                    continue
                base, start, end = span
                piece = next(((a, b) for a, b in pieces.get(base, [])
                              if (a is None or a <= start + _EPS) and (b is None or end <= b + _EPS)), (start, end))
                rows.append((str(period), str(entry.timestep), start, end - start, self._calendar_of(period, entry),
                             piece[0], piece[1]))
        if not rows:
            return empty_clock()
        return pl.DataFrame(rows, schema=empty_clock().schema, orient="row")
