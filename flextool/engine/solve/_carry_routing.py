"""The run's time index: where the steps of every sub-solve lie in time, and the reach helpers built on it.

:class:`_TimeIndex` places each step by the rank of its period (first appearance in the run order, a stochastic branch
period by the period it branches from) and its index on the period's base timeline (the timeline before any
``new_stepduration`` aggregation, so an aggregated solve's steps and an hourly solve's steps compare), with the hours
of each base step.  The run's realized timeline (``_realized_timeline``) places its cells on it
(``clock_from_time_index``); :func:`with_end_position` adds to a carried step where it ends, so a solve with longer
steps continues the finer dispatch realized before it when its own first step's predecessor ends at the same time;
:func:`reaches_model_end` / :func:`reaches_solve_end` tell which sub-solves hold the last step of the model or of their
solve instance.
"""
from __future__ import annotations

import logging
from typing import Callable

import polars as pl

_LOG = logging.getLogger(__name__)

Position = tuple[int, int]
# (period rank, base timeline, base-timeline index after the step, branch period or None)
EndPosition = tuple[int, str, int, "str | None"]


END_POSITION_COLUMNS: tuple[str, ...] = ("end_rank", "end_root", "end_index", "end_branch")


def with_end_position(step: "pl.DataFrame | None",
                      end_of: "Callable[[str, str, float], EndPosition | None]") -> "pl.DataFrame | None":
    """``roll_end_step`` ``[period, step, duration]`` with :data:`END_POSITION_COLUMNS` (Utf8, empty when the step
    cannot be placed): where the carried step ends on the base timeline.  A solve whose first step continues a step
    of another length (a coarser solve after a finer dispatch) matches the carried step by this position
    (``params._ramp_links.ramp_roll_carry``).  ``None`` / empty frames pass through."""
    if step is None or step.height == 0:
        return step
    base = step.drop([c for c in END_POSITION_COLUMNS if c in step.columns])
    cols: dict[str, list[str]] = {c: [] for c in END_POSITION_COLUMNS}
    for period, name, duration in zip(base["period"].cast(pl.Utf8).to_list(), base["step"].cast(pl.Utf8).to_list(),
                                      base["duration"].cast(pl.Utf8).to_list()):
        pos = end_of(period, name, duration) if period is not None and name is not None else None
        for c, v in zip(END_POSITION_COLUMNS, pos if pos is not None else (None,) * 4):
            cols[c].append("" if v is None else str(v))
    return base.with_columns(pl.Series(c, v, dtype=pl.Utf8) for c, v in cols.items())


class _TimeIndex:
    """Places the steps of the run's sub-solves in time: periods ranked by first appearance in the run order (a
    stochastic branch period by the period it branches from), steps by their index in the period's base timeline
    (the timeline before any ``new_stepduration`` aggregation, so an aggregated solve's steps and an hourly solve's
    steps compare)."""

    def __init__(self, solves: list, active_time_lists: dict, period_branch_lists: dict, *, complete_solve: dict,
                 timesets_used_by_solves: dict, timesets__timeline: dict, timelines: dict,
                 original_timeline: dict) -> None:
        self._rank: dict[str, int] = {}
        self._index: dict[tuple[str, str], int] = {}
        self._anchor: dict[str, str] = {}
        self._ends: dict[str, "Position | None"] = {}
        # (base period, step) → (base timeline, index) of every placement; a step placed on two different spots
        # (two solves putting the same period on different base timelines) has no end position (end_of).
        self._placed: dict[tuple[str, str], "tuple[str, int] | None"] = {}
        self._hours: dict[str, list[float]] = {}
        self._cumulative: dict[str, list[float]] = {}   # base timeline → hours from its start to each index
        # base period → its base timeline; base timeline → {step name: index}.
        self._root_of: dict[str, str] = {}
        self._names: dict[str, dict[str, int]] = {}

        def base_of(timeline: str) -> str:
            seen: set = set()
            while timeline in original_timeline and timeline not in seen:
                seen.add(timeline)
                timeline = original_timeline[timeline]
            return timeline

        base_index: dict[str, dict[str, int]] = {}
        base_hours: dict[str, list[float]] = {}
        for solve in solves:
            for period, branch in period_branch_lists.get(solve, []) or []:
                if branch != period:
                    self._anchor.setdefault(str(branch), str(period))
        for solve in solves:
            timeset_of = dict(timesets_used_by_solves.get(complete_solve.get(solve, solve), []) or [])
            ends: list[Position] = []
            for period, steps in (active_time_lists.get(solve) or {}).items():
                base = self._anchor.get(str(period), str(period))
                self._rank.setdefault(base, len(self._rank))
                timeset = timeset_of.get(period, timeset_of.get(base))
                timeline = timesets__timeline.get(timeset) if timeset is not None else None
                if timeline is None:
                    continue
                root = base_of(timeline)
                if root not in base_index:
                    base_index[root] = {str(name): i for i, (name, _dur) in enumerate(timelines.get(root, []))}
                    base_hours[root] = [float(dur) for _name, dur in timelines.get(root, [])]
                names = base_index[root]
                self._root_of.setdefault(base, root)
                for entry in steps:
                    pos = names.get(str(entry.timestep))
                    if pos is not None:
                        key = (base, str(entry.timestep))
                        self._index.setdefault(key, pos)
                        if key not in self._placed:
                            self._placed[key] = (root, pos)
                        elif self._placed[key] != (root, pos):
                            self._placed[key] = None
                if steps:
                    last = steps[-1]
                    pos = names.get(str(last.timestep))
                    if pos is not None:
                        ends.append((self._rank[base], _covered_to(base_hours[root], pos, float(last.duration))))
            self._ends[solve] = max(ends) if ends else None
        self._hours = base_hours
        self._names = base_index

    def position(self, period: str, step: str) -> "Position | None":
        """``(period rank, base-timeline index)`` of the start of the step; None when it cannot be placed."""
        base = self._anchor.get(str(period), str(period))
        if base not in self._rank or (base, str(step)) not in self._index:
            return None
        return self._rank[base], self._index[(base, str(step))]

    def timeline_position(self, period: str, step: str) -> "tuple[int, str, int] | None":
        """``(period rank, base timeline, index)`` of the start of any step of the period's base timeline, also one
        that no sub-solve uses (a step of a representative-period solve's level plan); None when the period or the
        step is unknown."""
        base = self._anchor.get(str(period), str(period))
        root = self._root_of.get(base)
        if root is None or base not in self._rank:
            return None
        index = self._names.get(root, {}).get(str(step))
        return None if index is None else (self._rank[base], root, index)

    def end_of(self, period: str, step: str, duration: float) -> "EndPosition | None":
        """Where a step ends on the base timeline: ``(period rank, base timeline, base index after the step, branch)``.

        ``branch`` is the period itself for a stochastic branch period and None otherwise (a branch period ranks with
        the period it branches from, so two sibling branches would otherwise share every position).  None when the
        step cannot be placed, when two solves place it on different base timelines or indices, or when its
        ``duration`` hours do not cover whole base steps exactly (a partial cover cannot be told apart from the
        next whole one)."""
        base = self._anchor.get(str(period), str(period))
        placed = self._placed.get((base, str(step)))
        if base not in self._rank or placed is None:
            return None
        root, start = placed
        hours = self._hours.get(root)
        try:
            dur = float(duration)
        except (TypeError, ValueError):
            return None
        if hours is None or not dur > 0:
            return None
        end, acc = start, 0.0
        while end < len(hours) and acc < dur - 1e-9:
            acc += hours[end]
            end += 1
        if abs(acc - dur) > 1e-6:
            return None
        branch = str(period) if str(period) in self._anchor else None
        return self._rank[base], root, end, branch

    def span(self, period: str, step: str, duration: float) -> "tuple[int, str, int, int] | None":
        """``(period rank, base timeline, base index of the step's start, base index after it)``; None when the step
        cannot be placed (:meth:`end_of`)."""
        end = self.end_of(period, step, duration)
        pos = self.position(period, step)
        if end is None or pos is None:
            return None
        return end[0], end[1], pos[1], end[2]

    def base_of(self, period: str) -> str:
        """The period a stochastic branch period branches from; the period itself otherwise."""
        return self._anchor.get(str(period), str(period))

    def start_hours(self, period: str, step: str) -> "tuple[str, float] | None":
        """``(base timeline, hours from the timeline's start to the start of the step)``; None when the step cannot be
        placed (:meth:`end_of`)."""
        placed = self._placed.get((self.base_of(period), str(step)))
        if placed is None:
            return None
        root, pos = placed
        cum = self._cumulative.get(root)
        if cum is None:
            cum = [0.0]
            for h in self._hours.get(root) or []:
                cum.append(cum[-1] + h)
            self._cumulative[root] = cum
        return root, cum[pos]

    def step_names(self, root: str) -> list[str]:
        """The step names of the base timeline ``root``, in timeline order."""
        names = self._names.get(root) or {}
        return sorted(names, key=names.__getitem__)

    def hours(self, root: str, start: int, stop: int) -> float:
        """The hours of the base timeline ``root`` from base index ``start`` up to (not including) ``stop``."""
        hours = self._hours.get(root) or []
        return float(sum(hours[max(start, 0):max(stop, 0)]))

    def end(self, solve: str) -> "Position | None":
        """``(period rank, base-timeline index after the solve's last step)``: where the sub-solve's horizon ends (the
        latest end over its periods, so a stochastic solve ends with its terminal branches); None when unknown."""
        return self._ends.get(solve)


def _covered_to(hours: list[float], start: int, duration: float) -> int:
    """The base-timeline index after a step that starts at base index ``start`` and lasts ``duration`` hours (an
    aggregated step covers several base steps)."""
    end, acc = start, 0.0
    while end < len(hours) and acc < duration - 1e-9:
        acc += hours[end]
        end += 1
    return max(end, start + 1)


def make_time_index(solves: list, active_time_lists: dict, period_branch_lists: dict, *, complete_solve: dict,
                    timesets_used_by_solves: dict, timesets__timeline: dict, timelines: dict,
                    original_timeline: dict) -> _TimeIndex:
    """The run's :class:`_TimeIndex` (``position`` for the carry routing, ``end_of`` for the seam match of a
    continuing solve)."""
    return _TimeIndex(solves, active_time_lists, period_branch_lists, complete_solve=complete_solve,
                      timesets_used_by_solves=timesets_used_by_solves, timesets__timeline=timesets__timeline,
                      timelines=timelines, original_timeline=original_timeline)


def make_position(solves: list, active_time_lists: dict, period_branch_lists: dict, *, complete_solve: dict,
                  timesets_used_by_solves: dict, timesets__timeline: dict, timelines: dict,
                  original_timeline: dict) -> Callable:
    """``(period, step) → (period rank, step index)`` (:class:`_TimeIndex`); None for a step that cannot be placed."""
    return _TimeIndex(solves, active_time_lists, period_branch_lists, complete_solve=complete_solve,
                      timesets_used_by_solves=timesets_used_by_solves, timesets__timeline=timesets__timeline,
                      timelines=timelines, original_timeline=original_timeline).position


def reaches_model_end(solves: list, active_time_lists: dict, period_branch_lists: dict, *, complete_solve: dict,
                      timesets_used_by_solves: dict, timesets__timeline: dict, timelines: dict,
                      original_timeline: dict, siblings: "dict | None" = None) -> list[bool]:
    """Per sub-solve (by position in ``solves``): whether its horizon holds the last step of the entire model.

    The model's last step is the latest end over every sub-solve of the run (:meth:`_TimeIndex.end`: base-timeline
    position, so an aggregated solve whose last coarse step covers the last hour reaches it too).  fix_end /
    fix_start_end pin the end state in every sub-solve that reaches it (owner decision Q-c15f-D): an investment solve
    and the last dispatch roll of a sequence, each nested level's solve that holds it, a rolling solve's rolls whose
    horizon (look-ahead included) runs to it.  A sub-solve that cannot be placed in time does not reach it.  When no
    sub-solve can be placed, the last sub-solve of the run reaches it (with its realised-dispatch sibling,
    ``siblings``: sibling → parent).
    """
    index = _TimeIndex(solves, active_time_lists, period_branch_lists, complete_solve=complete_solve,
                       timesets_used_by_solves=timesets_used_by_solves, timesets__timeline=timesets__timeline,
                       timelines=timelines, original_timeline=original_timeline)
    ends = [index.end(solve) for solve in solves]
    known = [e for e in ends if e is not None]
    if known:
        last = max(known)
        return [e == last for e in ends]
    siblings = siblings or {}
    tail = next((s for s in reversed(solves) if siblings.get(s, s) == s), None)
    return [s == tail or (siblings.get(s) == tail and tail is not None) for s in solves]


def reaches_solve_end(solves: list, active_time_lists: dict, period_branch_lists: dict, *, complete_solve: dict,
                      parent_roll: dict, timesets_used_by_solves: dict, timesets__timeline: dict, timelines: dict,
                      original_timeline: dict) -> list[bool]:
    """Per sub-solve (by position in ``solves``): whether its horizon holds the last step of its solve instance.

    An instance is the complete solve under one parent sub-solve, ``(complete_solve[s], parent_roll[s])``: the rolls
    of a rolling solve, or the rolls of one nested instance of it.  Its last step is the latest end over its
    sub-solves (:meth:`_TimeIndex.end`), as :func:`reaches_model_end` does over the whole run, so every roll whose
    horizon (look-ahead included) runs to that step reaches it: with a horizon that is not a multiple of the jump
    two rolls do.  A sub-solve that cannot be placed in time reaches it only when no sub-solve of its instance can
    be placed and it is the instance's last one.
    """
    index = _TimeIndex(solves, active_time_lists, period_branch_lists, complete_solve=complete_solve,
                       timesets_used_by_solves=timesets_used_by_solves, timesets__timeline=timesets__timeline,
                       timelines=timelines, original_timeline=original_timeline)
    key = [(complete_solve.get(s, s), parent_roll.get(s)) for s in solves]
    ends = [index.end(s) for s in solves]
    last: dict = {}
    tail: dict = {}
    for k, e in zip(key, ends):
        tail[k] = None
        if e is not None and (k not in last or e > last[k]):
            last[k] = e
    for s, k in zip(solves, key):
        tail[k] = s
    return [(e == last[k]) if k in last else (s == tail[k]) for s, k, e in zip(solves, key, ends)]


def first_step(active_time_list: dict) -> "tuple[str, str] | None":
    """``(period, step)`` of the first step of a sub-solve's active time list."""
    for period, steps in (active_time_list or {}).items():
        if steps:
            return str(period), str(steps[0].timestep)
    return None


__all__ = ["first_step", "make_position", "make_time_index", "reaches_model_end", "reaches_solve_end",
           "with_end_position", "END_POSITION_COLUMNS"]
