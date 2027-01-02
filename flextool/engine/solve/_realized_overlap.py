"""Cross-solve realization overlap: last-wins resolution + user warnings.

Two kinds of overlap can occur between the solves of one model run
(GitHub issue irena-flextool/flextool#321):

* **Dispatch overlap.**  Two solves both realize the same time of a
  period (compared on the period's base timeline, so steps of different
  lengths compare, item 1072).  This is legitimate (a nested invest+dispatch
  setup does it routinely), and the maintainer-decided resolution is
  LAST-WINS: the solve that runs LATER in cascade order keeps the cell and
  the earlier solve's claim is dropped.  That keeps each solve's persisted
  realized slice disjoint, so the multi-solve output union stays a clean
  concat.  :func:`resolve_realized_dispatch_overlap` does the resolution
  and reports what it dropped; :func:`warn_realized_dispatch_overlaps`
  turns that report into one coded warning line (W-0500) per pair of
  complete solves (the periods and time steps counted).  A later solve
  that realizes only a part of an earlier solve's step is an error: the
  step's results cannot be split by hour.

* **Rolls that run for nothing.**  Of a dispatch solve contained in two storage
  solves that share a period, the rolls below the first one lose all their
  results in that period to those below the second.  :func:`replaced_rolls`
  finds them (and the storage rolls that contain no other), and the run leaves
  them out; :func:`replaced_rolls_lines` says so in the log.

* **Time that nobody realizes.**  A solve of the run realizes a period, but
  some of its time steps are in no roll (a containing solve that does not
  have them, or not the period at all).  :func:`unrealized_steps` finds them and
  :func:`warn_unrealized_steps` reports them (W-0560).

* **Investment overlap.**  Two solves both list the same period in
  ``realized_invest_periods``.  Investments for a period should be
  realized by one solve only, so this is a configuration mistake.
  :func:`find_realized_invest_overlaps` detects it and
  :func:`warn_realized_invest_overlaps` reports it.  Warning only — the
  run continues unchanged.

* **Dispatch before the investments.**  A solve realizes the dispatch of a
  period that another solve invests in and no solve up to it has realized
  the investments of.
  :func:`check_dispatch_after_investments` raises before anything solves;
  a solve dispatching its own unrealized investment periods gets W-0641.

Everything here is pure (no solve, no I/O) so it is unit-testable in
isolation; ``_run_model`` calls it at step 3.5.

Warnings go through a MODULE-level logger, not the run's ``state.logger``:
the orchestrator raises ``state.logger`` to ERROR for the whole cascade
(``_orchestration._cascade._drive_cascade``) to silence per-solve chatter, so a
WARNING sent there would never be seen.  Same pattern as
``_recursive_solve._warn_if_rolling_carries_invest``.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from flextool.engine.preprocess._period_reach import PeriodHours, share_reached

_MODULE_LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dispatch overlap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DispatchOverlap:
    """Timesteps one solve lost to a later solve in one period."""

    earlier_solve: str
    later_solve: str
    period: str
    timesteps_dropped: int


#: ``(period, step, duration) → (base timeline, base index of the step's start, base index after it)`` of a step, or
#: None when the step cannot be placed on its period's base timeline.
Span = Callable[[str, str, Any], "tuple[str, int, int] | None"]
#: ``(complete solve, period, step) → the hours the step counts for`` (``_run_model._step_weights.StepWeights.hours``).
HoursOf = Callable[[str, str, Any], float]


@dataclass(frozen=True)
class PartialOverlap:
    """A step of an earlier solve that later solves realize only a part of."""

    earlier_solve: str
    later_solves: tuple[str, ...]
    period: str
    timestep: str
    duration: str


def spans_of_time_index(time_index) -> Span:
    """The :data:`Span` of the run's ``_carry_routing._TimeIndex`` (``span``): the base timeline and base indices a
    step covers, so a solve with aggregated steps (``new_stepduration``) and an hourly solve compare by time."""
    def span(period: str, step: str, duration: Any) -> "tuple[str, int, int] | None":
        placed = time_index.span(period, step, duration)
        return None if placed is None else (placed[1], placed[2], placed[3])
    return span


def resolve_realized_dispatch_overlap(
    realized_time_lists: dict[str, dict[str, list[Any]]],
    realized_periods_by_solve: Mapping[str, Collection[str]] | None = None,
    span: Span | None = None,
) -> list[DispatchOverlap]:
    """Make the per-solve realized dispatch windows disjoint (LAST-WINS).

    ``realized_time_lists`` maps ``solve -> {period: [entry, ...]}`` where
    each entry has ``.timestep`` and ``.duration`` (``ActiveTimeEntry``), and the
    dict's insertion order is the cascade order.  When several solves
    realize the same time of a period the LAST of them keeps it and the
    step is removed from every earlier solve.  Time is compared on the
    period's base timeline (*span*): a step of an earlier solve is dropped
    when the later solves together realize every base step it covers, so an
    hourly step inside a later solve's 6 h step and a 6 h step that later
    hourly steps cover are both found.  A step *span* cannot place is
    compared by name.  Only the steps a later solve actually claims are
    removed; everything else an earlier solve realizes is kept, in its
    original order (so an earlier solve may end up with a non-contiguous
    window, e.g. both sides of a middle chunk claimed by a later solve).
    Periods whose list becomes empty are deleted.

    Args:
        realized_time_lists: mutated in place.
        realized_periods_by_solve: optional ``solve -> periods`` that each
            solve REALLY realizes (``derive_realized_dispatch`` emits only
            those periods).  When given, entries in a solve's other periods
            neither claim cells nor lose them — such a solve realizes
            nothing there, so it must not take cells away from an earlier
            solve.  ``None`` treats every listed period as realized.
        span: where a step lies on its period's base timeline
            (:func:`spans_of_time_index`); None compares every step by name.

    Returns:
        One record per ``(earlier solve, later solve, period)`` that lost
        at least one timestep, ordered by earlier solve (cascade order),
        then period (listing order), then later solve (cascade order).

    Raises:
        FlexToolConfigError: a step of an earlier solve that later solves
            realize only a part of (:func:`partial_overlap_message`): its
            results cannot be split by hour, so the hours both realize would
            count twice or the rest of the step not at all.
    """
    solve_order = list(realized_time_lists)
    solve_pos = {s: i for i, s in enumerate(solve_order)}
    # period -> step name / (base timeline, base index) -> the latest solve that realizes it.  A placed step
    # is compared by time, and by name only with the later steps that could not be placed.
    owner_name: dict[str, dict[str, str]] = {}
    owner_time: dict[str, dict[tuple[str, int], str]] = {}
    owner_unplaced: dict[str, dict[str, str]] = {}   # the names of the steps *span* could not place
    # Collected per earlier solve while walking backwards; re-ordered below.
    per_solve: dict[str, list[DispatchOverlap]] = {}
    partial: list[PartialOverlap] = []

    for solve in reversed(solve_order):
        time_list = realized_time_lists[solve]
        realized = (
            None if realized_periods_by_solve is None
            else set(realized_periods_by_solve.get(solve, ()))
        )
        records: list[DispatchOverlap] = []
        for period in list(time_list):
            entries = time_list[period]
            if realized is not None and period not in realized:
                if not entries:
                    del time_list[period]
                continue
            by_name = owner_name.setdefault(period, {})
            by_time = owner_time.setdefault(period, {})
            unplaced = owner_unplaced.setdefault(period, {})
            kept: list[tuple[Any, list[tuple[str, int]]]] = []
            dropped: dict[str, int] = {}
            seen_here: set[str] = set()
            for entry in entries:
                ts = entry.timestep
                if ts in seen_here:
                    # Repeated timestep within one solve's own list — keep
                    # the first occurrence only (not a cross-solve overlap).
                    continue
                seen_here.add(ts)
                placed = span(period, ts, entry.duration) if span is not None else None
                cover = [] if placed is None else [(placed[0], i) for i in range(placed[1], placed[2])]
                if cover:
                    owners = [by_time.get(c) for c in cover]
                    claimed = [o for o in owners if o is not None]
                    if claimed and len(claimed) < len(owners):
                        partial.append(PartialOverlap(
                            earlier_solve=solve,
                            later_solves=tuple(sorted(set(claimed), key=solve_pos.__getitem__)),
                            period=period, timestep=ts, duration=str(entry.duration)))
                    later = claimed[0] if claimed else unplaced.get(ts)
                else:
                    later = by_name.get(ts)
                if later is None:
                    kept.append((entry, cover))
                else:
                    dropped[later] = dropped.get(later, 0) + 1
            for entry, cover in kept:
                by_name[entry.timestep] = solve
                if not cover:
                    unplaced[entry.timestep] = solve
                for c in cover:
                    by_time[c] = solve
            if kept:
                time_list[period] = [entry for entry, _cover in kept]
            else:
                del time_list[period]
            for later in sorted(dropped, key=solve_pos.__getitem__):
                records.append(DispatchOverlap(
                    earlier_solve=solve,
                    later_solve=later,
                    period=period,
                    timesteps_dropped=dropped[later],
                ))
        if records:
            per_solve[solve] = records

    if partial:
        from flextool.engine.input._solve_state import FlexToolConfigError
        raise FlexToolConfigError(partial_overlap_message(list(reversed(partial))))

    out: list[DispatchOverlap] = []
    for solve in solve_order:
        out.extend(per_solve.get(solve, ()))
    return out


def replaced_rolls(solves: Sequence[str], overlaps: Iterable[DispatchOverlap], realizes: Callable[[str], bool],
                   parent_roll: Mapping[str, str | None], complete_solve: Mapping[str, str],
                   may_go: Callable[[str], bool]) -> set[str]:
    """The sub-solves whose results a later run of the same time replaces whole: nothing would use what they find.

    Call it after :func:`resolve_realized_dispatch_overlap` (*overlaps*).  Such a roll is contained in another sub-solve and
    *realizes* nothing any more; or it realizes nothing and every sub-solve that it contains is such a roll.  The running
    totals, the storage levels and the units online come from realized steps only, so it hands none of them on.  That is also
    why it must not run: its next roll would start from the level before the shared period, and would have the energy and the
    emissions of the plan that it used up already to use again.  One thing is not taken from realized steps, the level that a
    storage with a free start began the model with (``_nested_storage._record_model_start``, the first roll to record it wins):
    a replaced roll that ran would set the level that the end of the model has to reach.

    *solves*: the run order, a containing sub-solve before those it contains.  *may_go* (by complete solve): a rolling solve
    that decides nothing but dispatch.  A roll stays when a later roll of its solve instance (the rolls of one solve in one
    containing sub-solve) stays, which goes on from it."""
    lost = {overlap.earlier_solve for overlap in overlaps}
    contained: dict[str, list[str]] = {}
    for solve in solves:
        if (above := parent_roll.get(solve)) is not None:
            contained.setdefault(above, []).append(solve)
    gone: set[str] = set()
    goes_on: set[tuple[str, str | None]] = set()     # the solve instances with a later roll that stays
    for solve in reversed(solves):
        instance = (complete_solve[solve], parent_roll.get(solve))
        below = contained.get(solve)
        for_nothing = all(s in gone for s in below) if below else solve in lost and instance[1] is not None
        if for_nothing and instance not in goes_on and may_go(complete_solve[solve]) and not realizes(solve):
            gone.add(solve)
        else:
            goes_on.add(instance)
    return gone


def replaced_rolls_lines(gone: Collection[str], overlaps: Iterable[DispatchOverlap], parent_roll: Mapping[str, str | None],
                         complete_solve: Mapping[str, str]) -> list[str]:
    """The lines of the log for the rolls of :func:`replaced_rolls`: one per dispatch solve, the solve that contains it and the
    solve that dispatches the time instead, then one per containing solve that has rolls among them.  Where that gives both solves of a line
    the same name, they are named up to the level at which they differ."""
    def named(solve: str, levels: int = 2) -> str:
        names, at = [], solve
        while at is not None and len(names) < levels:
            names.append(f"'{complete_solve[at]}'")
            at = parent_roll.get(at)
        return " in ".join(names)

    def both(earlier: str, later: str) -> tuple[str, str]:
        levels, found = 2, (named(earlier), named(later))
        while found[0] == found[1]:
            levels += 1
            more = named(earlier, levels), named(later, levels)
            if more == found:       # no level above
                break
            found = more
        return found

    lost: dict[tuple[str, str], list[DispatchOverlap]] = {}
    for overlap in overlaps:
        if overlap.earlier_solve in gone:
            lost.setdefault(both(overlap.earlier_solve, overlap.later_solve), []).append(overlap)
    lines = []
    for (earlier, later), records in lost.items():
        rolls = len({overlap.earlier_solve for overlap in records})
        periods = ", ".join(dict.fromkeys(overlap.period for overlap in records))
        lines.append(f"Not solved: {_plural(rolls, 'roll')} of solve {earlier} ({periods}), because solve {later} dispatches "
                     "the same time later")
    dispatch = {overlap.earlier_solve for records in lost.values() for overlap in records}
    above: dict[str, int] = {}
    for solve in gone:
        if solve not in dispatch:
            above[named(solve)] = above.get(named(solve), 0) + 1
    return lines + [f"Not solved: {_plural(rolls, 'roll')} of solve {solve}, because all the rolls in it are left out"
                    for solve, rolls in sorted(above.items())]


def partial_overlap_message(found: Sequence[PartialOverlap]) -> str:
    """The error of :func:`resolve_realized_dispatch_overlap` for the steps later solves realize only a part of (the
    first three named, the rest counted)."""
    def one(rec: PartialOverlap) -> str:
        later = ", ".join(f"'{_complete(s) or s}'" for s in rec.later_solves)
        return (f"step '{rec.timestep}' ({rec.duration} h) of period '{rec.period}' in solve "
                f"'{_complete(rec.earlier_solve) or rec.earlier_solve}' is realized in part by {later}")
    shown = "; ".join(one(rec) for rec in found[:3])
    more = f" (and {_plural(len(found) - 3, 'more step')})" if len(found) > 3 else ""
    return (f"Two solves realize the dispatch of the same hours, and the later one covers only a part of a step of "
            f"the earlier one: {shown}{more}. The later solve's realization is kept, but the results of the earlier "
            "step cannot be split by hour, so its hours would be counted twice or not at all. Let the later solve "
            "realize whole steps of the earlier one (start and end its realized time on their boundaries, or give "
            "both solves the same new_stepduration), or leave the period out of the realized_periods of one of "
            "them.")


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _pairs(records, key) -> "dict[tuple[str, str], list]":
    """``{(earlier, later): [record, ...]}`` with the rolls ``<solve>_roll_<k>`` of a rolling solve counted as
    ``<solve>`` (one line per pair of complete solves, whatever levels and rolls the overlaps came from).  Two
    rolls of one solve give the pair ``(solve, solve)``."""
    out: dict[tuple[str, str], list] = {}
    for record in records:
        out.setdefault(key(record), []).append(record)
    return out


def warn_realized_dispatch_overlaps(
    overlaps: Iterable[DispatchOverlap],
    *,
    silent_pairs: Collection[tuple[str, str]] = (),
    logger: logging.Logger | None = None,
) -> int:
    """One coded warning line (W-0500) per pair of complete solves whose realized dispatch overlaps, with the
    number of periods and time steps; each ``(earlier, later, period)`` overlap goes to the debug log.

    Args:
        overlaps: output of :func:`resolve_realized_dispatch_overlap`, without the rolls that the run leaves out because
            a later run of the same solve takes their place, as meant (:func:`replaced_rolls_lines` tells of them).
        silent_pairs: ``(earlier, later)`` pairs whose overlap the engine
            itself created on purpose and that must not warn — the
            auto-spawned ``<solve>__realized_dispatch`` sibling (and its
            rolls) re-realizes its parent's window by design.
        logger: the logger of the per-overlap debug lines (defaults to this module's logger; see the module
            docstring for why not ``state.logger``).

    Returns:
        The number of warning lines emitted.
    """
    from flextool import run_warnings
    log = logger if logger is not None else _MODULE_LOGGER
    silent = set(silent_pairs)
    kept = [ov for ov in overlaps if (ov.earlier_solve, ov.later_solve) not in silent]
    pairs = _pairs(kept, lambda ov: (_complete(ov.earlier_solve), _complete(ov.later_solve)))
    n = 0
    for (earlier, later), records in pairs.items():
        for ov in records:
            log.debug("Solves '%s' and '%s' both realize dispatch in period '%s' (%d time steps); the later "
                      "solve's realization was kept.", ov.earlier_solve, ov.later_solve, ov.period,
                      ov.timesteps_dropped)
        periods = len(dict.fromkeys(ov.period for ov in records))
        steps = sum(ov.timesteps_dropped for ov in records)
        if earlier == later:   # two rolls of one rolling solve (a rolling_jump / horizon mix-up)
            run_warnings.warn_grouped("W-0506", steps=steps, periods=_plural(periods, "period"), solve=earlier,
                                      details=", ".join(f"{ov.earlier_solve} / {ov.later_solve} {ov.period}: "
                                                        f"{ov.timesteps_dropped}" for ov in records))
            n += 1
            continue
        run_warnings.warn_grouped("W-0500", [(earlier, later)], steps=steps, periods=_plural(periods, "period"),
                                  details={(earlier, later): ", ".join(f"{ov.period}: {ov.timesteps_dropped}"
                                                                       for ov in records)})
        n += 1
    return n


def _complete(solve: str) -> str:
    from flextool.run_warnings import complete_solve
    return complete_solve(solve) or ""


def unrealized_steps(steps_to_run: Mapping[str, Mapping[str, Sequence[Any]]], cut_off: Mapping[str, Sequence[Any]],
                     realized_time_lists: Mapping[str, Mapping[str, Sequence[Any]]], complete_solve: Mapping[str, str],
                     realized_periods_by_solve: Mapping[str, Collection[str]],
                     span: Span) -> dict[str, dict[str, list[Any]]]:
    """``{complete solve: {period: [its steps that no sub-solve of the run realizes]}}``, without the empty ones.

    *steps_to_run* ``{complete solve: {period: steps}}``: all periods of the solves of the run, whole
    (``RecursiveSolveBuilder.steps_to_run``); only those that it realizes count.  Call it on the *realized_time_lists* of
    the solve tree, before the stochastic pass leaves out the time that a fan of forecasts holds.  A step that the solve
    itself does not realize counts as realized when the steps of the run cover its time (*span*), whichever solves they are
    of.  *cut_off* ``{period: steps}``: what a ``rolling_duration`` cuts off, on purpose; it is not missing after the last
    step of the period that is realized."""
    own: dict[tuple[str, str], set[str]] = {}
    for solve, time_list in realized_time_lists.items():
        for period in realized_periods_by_solve.get(solve, ()):
            own.setdefault((complete_solve[solve], period), set()).update(e.timestep for e in time_list.get(period, ()))
    left = {(solve, period): [step for step in steps if step.timestep not in own[solve, period]]
            for solve, periods in steps_to_run.items() for period, steps in periods.items() if (solve, period) in own}

    def cells(period: str, step: Any) -> set:
        at = span(period, step.timestep, step.duration)
        return {step.timestep} if at is None else {(at[0], k) for k in range(at[1], at[2])}

    done: dict[str, set] = {period: set() for (_solve, period), steps in left.items() if steps}
    for solve, time_list in realized_time_lists.items():
        for period in done.keys() & set(realized_periods_by_solve.get(solve, ())):
            done[period].update(*(cells(period, step) for step in time_list.get(period, ())))
    done_or_cut = {period: held.union(*(cells(period, step) for step in cut_off.get(period, ())))
                   for period, held in done.items()}
    out: dict[str, dict[str, list[Any]]] = {}
    for (solve, period), steps in left.items():
        missing = [step for step in steps if not cells(period, step) <= done[period]]
        if missing:
            without = {step.index for step in missing}
            last = max((step.index for step in steps_to_run[solve][period] if step.index not in without), default=-1)
            missing = [step for step in missing if step.index < last or not cells(period, step) <= done_or_cut[period]]
        if missing:
            out.setdefault(solve, {})[period] = missing
    return out


def warn_unrealized_steps(missing: Mapping[str, Mapping[str, Sequence[Any]]]) -> int:
    """One coded warning line (W-0560) per complete solve of :func:`unrealized_steps`, with the number of time steps and
    periods; the steps themselves go to the debug log.  Returns the number of lines."""
    from flextool import run_warnings

    def blocks(steps: Sequence[Any]) -> str:
        """The first and the last step of each block of steps that follow each other."""
        ends = [i for i, step in enumerate(steps[:-1]) if steps[i + 1].index != step.index + 1] + [len(steps) - 1]
        starts = [0] + [i + 1 for i in ends[:-1]]
        return ", ".join(f"{steps[a].timestep}-{steps[b].timestep}" if a < b else steps[a].timestep
                         for a, b in zip(starts, ends))

    for solve, periods in missing.items():
        run_warnings.warn_grouped(
            "W-0560", steps=_plural(sum(map(len, periods.values())), "time step"), periods=_plural(len(periods), "period"),
            solve=solve, details="; ".join(f"{period}: {blocks(steps)}" for period, steps in periods.items()))
    return len(missing)


#: Hours below which a solve's own complete hours of a split period count as the whole period.
_SPLIT_HOURS_TOL = 1e-6


def _duration(_solve: str, _period: str, step: Any) -> float:
    """What a step counts for without weights: its hours."""
    return float(step.duration)


def split_period_hours(
    realized_time_lists: Mapping[str, Mapping[str, Sequence[Any]]],
    complete_solve: Mapping[str, str],
    realized_periods_by_solve: Mapping[str, Collection[str]],
    hours_of: HoursOf = _duration,
) -> dict[str, dict[str, float]]:
    """``{complete solve: {period: hours}}``: the periods that the solves of the run split, for each complete solve
    that realizes a part of one.

    Call it on the resolved lists (:func:`resolve_realized_dispatch_overlap`): each realized ``(period, timestep)``
    then belongs to one sub-solve.  A period is split when sub-solves of two or more complete solves realize steps
    of it (the solves of a chain that each declare a part of the period); its hours are those (*hours_of*: the step
    durations, weighted by the ``timeset_weights`` of the complete solve) the whole run realizes of it.  That is the length of the period: every solve that
    realizes a part of it weighs its hours as hours of that length (``emit/_period_calc``, ``_derived/_time``).
    A period realized by one complete solve (a single or rolling solve, a nested dispatch, a realized-dispatch
    sibling that took its parent's steps) is not split; nor is a period in a solve that sees it but realizes none of
    it (an investment sample before the dispatch solve): its own hours stand for the period.
    """
    by_solve = realized_period_hours(realized_time_lists, complete_solve, realized_periods_by_solve, hours_of)
    out: dict[str, dict[str, float]] = {}
    for period in dict.fromkeys(p for periods in by_solve.values() for p in periods):
        solves = [cs for cs, periods in by_solve.items() if period in periods]
        for cs in solves if len(solves) > 1 else ():
            out.setdefault(cs, {})[period] = sum(by_solve[other][period] for other in solves)
    return out


def realized_period_hours(
    realized_time_lists: Mapping[str, Mapping[str, Sequence[Any]]],
    complete_solve: Mapping[str, str],
    realized_periods_by_solve: Mapping[str, Collection[str]],
    hours_of: HoursOf = _duration,
) -> dict[str, dict[str, float]]:
    """``{complete solve: {period: hours}}``: the hours (*hours_of*) that each complete solve realizes of each
    period, of the resolved lists (:func:`resolve_realized_dispatch_overlap`)."""
    out: dict[str, dict[str, float]] = {}
    for solve, time_list in realized_time_lists.items():
        realized = realized_periods_by_solve.get(solve, ())
        for period, entries in time_list.items():
            if period in realized and entries:
                cs = complete_solve.get(solve, solve)
                of_solve = out.setdefault(cs, {})
                of_solve[period] = of_solve.get(period, 0.0) + sum(hours_of(cs, period, entry) for entry in entries)
    return out


def run_solve_periods(all_solves: Sequence[str], sub_solve_periods: Mapping[str, Iterable[str]],
                      complete_solve: Mapping[str, str]) -> dict[str, list[str]]:
    """``{complete solve: its periods}``, look-ahead included, in the order of the solve.  *sub_solve_periods*: the
    periods of each sub-solve before the stochastic pass names them by forecast."""
    held: dict[str, dict[str, None]] = {}
    for solve in all_solves:
        held.setdefault(complete_solve.get(solve, solve), {}).update(
            dict.fromkeys(str(p) for p in sub_solve_periods.get(solve, ())))
    return {cs: list(periods) for cs, periods in held.items()}


def _cells_of(span: Span) -> Callable[[str, Any], frozenset]:
    """``(period, step) -> the hours of the base timeline that the step covers`` by *span*; its name when *span* cannot place it."""
    placed: dict[tuple, frozenset] = {}

    def cells(period: str, step: Any) -> frozenset:
        key = (period, step.timestep, str(step.duration))
        if key not in placed:
            at = span(*key)
            placed[key] = frozenset([step.timestep] if at is None else [(at[0], k) for k in range(at[1], at[2])])
        return placed[key]
    return cells


@dataclass(frozen=True)
class HeldAgain:
    """Time of *periods* that the complete solve *later* holds and another one, *earlier*, has realized.  *ahead*: the other
    periods that *later* holds."""

    later: str
    earlier: str
    periods: tuple[str, ...]
    ahead: tuple[str, ...]


def held_again(all_solves: Sequence[str], complete_solve: Mapping[str, str],
               windows: Mapping[str, Mapping[str, Sequence[Any]]],
               realized_time_lists: Mapping[str, Mapping[str, Sequence[Any]]],
               realized_periods_by_solve: Mapping[str, Collection[str]], span: Span,
               place: Callable[[str], tuple[str, ...]]) -> list[HeldAgain]:
    """The time that a solve holds after another solve has realized it: one entry per pair of complete solves, in run order.  Solves that
    are above or below each other, or in the same *place* (``_run_model._sequence_checks.solve_paths``), plan the same time on purpose
    and do not count.  Call it on the resolved *realized_time_lists*: time that the later solve, or a solve below it, realizes again is
    its own.  The other arguments: :func:`period_hours`; leave the rolls that do not run (:func:`replaced_rolls`) out of *all_solves*."""
    cells = _cells_of(span)
    done: dict[str, dict[tuple[tuple[str, ...], str], set]] = {}        # {period: {(place, complete solve): the hours it has realized}}
    again: dict[tuple[str, str], dict[str, None]] = {}
    held: dict[str, dict[str, None]] = {}
    for solve in all_solves:
        cs, own_place = complete_solve.get(solve, solve), place(solve)
        for p, steps in windows.get(solve, {}).items():
            held.setdefault(cs, {})[p] = None
            others = [(by, hours) for (of, by), hours in done.get(p, {}).items()
                      if of[:len(own_place)] != own_place[:len(of)]]
            own = frozenset().union(*(cells(p, step) for step in steps)) if others else frozenset()
            for by, hours in others:
                if not hours.isdisjoint(own):
                    again.setdefault((cs, by), {})[p] = None
        for p, steps in realized_time_lists.get(solve, {}).items():
            if p in realized_periods_by_solve.get(solve, ()):
                done.setdefault(p, {}).setdefault((own_place, cs), set()).update(*(cells(p, step) for step in steps))
    repeated = {cs: {p for (later, _by), periods in again.items() if later == cs for p in periods} for cs in held}
    return [HeldAgain(later, earlier, tuple(periods), tuple(p for p in held[later] if p not in repeated[later]))
            for (later, earlier), periods in again.items()]


def look_ahead_steps(all_solves: Sequence[str], complete_solve: Mapping[str, str],
                     windows: Mapping[str, Mapping[str, Sequence[Any]]],
                     realized_time_lists: Mapping[str, Mapping[str, Sequence[Any]]],
                     realized_periods_by_solve: Mapping[str, Collection[str]], span: Span, siblings: Mapping[str, str],
                     parent: Mapping[str, "str | None"]) -> dict[str, dict[str, list[Any]]]:
    """``{sub-solve: {period: [its steps that neither it nor another roll of its solve realizes]}}``, without the empty ones.
    What its realization solve realizes (*siblings* ``{realization sub-solve: the sub-solve it realizes}``) counts as its own.
    The other arguments: :func:`period_hours`."""
    cells_of = _cells_of(span)

    def placed(period: str, steps: Iterable[Any]) -> "Iterable[tuple[Any, frozenset]]":
        return ((step, cells_of(period, step)) for step in steps)

    def instance(solve: str) -> tuple[str, "str | None"]:
        return complete_solve.get(solve, solve), parent.get(solve)

    own: dict[tuple[str, "str | None"], dict[str, set]] = {}
    for solve in all_solves:
        for p, steps in realized_time_lists.get(solve, {}).items():
            if p in realized_periods_by_solve.get(solve, ()):
                cells = set().union(*(at for _step, at in placed(p, steps)))
                for by in {instance(solve), instance(siblings.get(solve, solve))}:
                    own.setdefault(by, {}).setdefault(p, set()).update(cells)
    out: dict[str, dict[str, list[Any]]] = {}
    for solve in all_solves:
        of_solve = own.get(instance(solve), {})
        for p, steps in windows.get(solve, {}).items():
            others = [step for step, at in placed(p, steps) if at.isdisjoint(of_solve.get(p, ()))]
            if others:
                out.setdefault(solve, {})[p] = others
    return out


def period_hours(
    all_solves: Sequence[str],
    complete_solve: Mapping[str, str],
    windows: Mapping[str, Mapping[str, Sequence[Any]]],
    complete_time_list: Callable[[str], Mapping[str, Sequence[Any]]],
    realized_time_lists: Mapping[str, Mapping[str, Sequence[Any]]],
    realized_periods_by_solve: Mapping[str, Collection[str]],
    span: Span,
    plans: Mapping[str, Sequence[str]],
    ahead: Mapping[str, Mapping[str, Sequence[Any]]],
    parent: Mapping[str, "str | None"],
    hours_of: HoursOf = _duration,
) -> dict[str, dict[str, PeriodHours]]:
    """``{sub-solve: {period: PeriodHours}}`` for every period that a solve of the run holds, sub-solves in run order.

    *windows*: the steps that each sub-solve holds, look-ahead included, before the stochastic pass names the periods by
    forecast; *complete_time_list*: those of a complete solve.  Call it on the resolved *realized_time_lists*
    (:func:`resolve_realized_dispatch_overlap`): each hour is then realized once.  Steps compare by time (*span*), so a
    solve with aggregated steps holds again what an hourly solve realized; a step *span* cannot place, by its name.
    *plans* ``{sub-solve: the earlier sub-solves whose plan it realizes}`` (``_realization.plans_realized``); *ahead*:
    :func:`look_ahead_steps`; *parent* ``{sub-solve: the sub-solve that contains it}``; *hours_of*: what a step of a
    complete solve counts for (its duration, weighted by the solve's ``timeset_weights``)."""
    cells = _cells_of(span)

    def hours(cs: str, period: str, steps: Iterable[Any]) -> float:
        return float(sum(hours_of(cs, period, step) for step in steps))

    by_solve = realized_period_hours(realized_time_lists, complete_solve, realized_periods_by_solve, hours_of)
    periods = list(dict.fromkeys(p for solve in all_solves for p in windows.get(solve, ())))
    realizers = {p: [cs for cs, of_solve in by_solve.items() if p in of_solve] for p in periods}
    run = {p: float(sum(by_solve[cs][p] for cs in realizers[p])) for p in periods}
    # The hours that some sub-solve of the run holds: rolling_duration cuts the others off.
    held_by_any: dict[str, set] = {p: set() for p in periods}
    for solve in all_solves:
        for p, steps in windows.get(solve, {}).items():
            held_by_any[p].update(*(cells(p, step) for step in steps))
    done: dict[str, set] = {p: set() for p in periods}
    before = dict.fromkeys(periods, 0.0)
    # The largest part of the period that a roll of each solve instance has reached so far.
    furthest: dict[tuple[str, "str | None", str], float] = {}
    # The steps of each complete solve that no sub-solve has realized yet, and the hours of all of them.
    unrealized: dict[str, dict[str, list[Any]]] = {}
    complete: dict[str, dict[str, float]] = {}
    out: dict[str, dict[str, PeriodHours]] = {}
    for solve in all_solves:
        cs = complete_solve.get(solve, solve)
        if cs not in unrealized:
            unrealized[cs] = {p: [step for step in steps if not held_by_any[p].isdisjoint(cells(p, step))]
                              for p, steps in complete_time_list(cs).items() if p in held_by_any}
            complete[cs] = {p: hours(cs, p, steps) for p, steps in unrealized[cs].items()}
        rows = out[solve] = {}
        for p in periods:
            held = windows.get(solve, {}).get(p, ())
            own = cs in realizers[p]
            length = left = complete[cs].get(p, 0.0)
            if held and done[p] and not own:
                unrealized[cs][p] = [step for step in unrealized[cs][p] if done[p].isdisjoint(cells(p, step))]
                left = hours(cs, p, unrealized[cs][p])
            rows[p] = PeriodHours(
                run=run[p], before=before[p], window=hours(cs, p, held), length=length, left=left,
                planned=max((share_reached(out[plan][p])[0] for plan in plans.get(solve, ())), default=0.0),
                realizes=own, again=any(not done[p].isdisjoint(cells(p, step)) for step in held),
                own=hours(cs, p, held) - hours(cs, p, ahead.get(solve, {}).get(p, ())), furthest=0.0)
            instance = (cs, parent.get(solve), p)
            furthest[instance] = max(furthest.get(instance, 0.0), share_reached(rows[p])[0])
            rows[p] = rows[p]._replace(furthest=furthest[instance])
        for p, steps in realized_time_lists.get(solve, {}).items():
            if p in realized_periods_by_solve.get(solve, ()):
                done[p].update(*(cells(p, step) for step in steps))
                before[p] += hours(cs, p, steps)
    return out


# ---------------------------------------------------------------------------
# Investment overlap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InvestOverlap:
    """A period whose investments are realized by more than one solve."""

    earlier_solve: str
    later_solve: str
    period: str


def effective_realized_invest_periods(
    solve: str,
    *,
    realized_invest_periods: Mapping[str, Sequence[tuple[str, str]]],
    invest_periods: Mapping[str, Sequence[tuple[str, str]]],
    realized_periods: Mapping[str, Sequence[tuple[str, str]]],
) -> list[str]:
    """Periods whose investments *solve* realizes, as the cascade sees it.

    Mirrors the ``realized_invest_periods_of_current_solve`` emission in
    ``_run_model``: ``realized_invest_periods`` (the ``p_in`` member
    of each ``(p_from, p_in)`` tuple), falling back to the
    ``realized_periods`` that are also ``invest_periods`` when
    ``realized_invest_periods`` is empty but both ``invest_periods`` and
    ``realized_periods`` are set (#319).  Order preserved (authored order
    of the source list), duplicates removed.  ``_run_model`` emits this
    result as ``realized_invest_periods_of_current_solve``, so the overlap
    warning and the emission share one source.
    """
    tuples = list(realized_invest_periods.get(solve, []))
    if tuples:
        return list(dict.fromkeys(t[1] for t in tuples))
    invest = {t[1] for t in invest_periods.get(solve, [])}
    realized = realized_periods.get(solve, [])
    if not invest or not realized:
        return []
    return list(dict.fromkeys(t[1] for t in realized if t[1] in invest))


def find_realized_invest_overlaps(
    realized_invest_by_solve: Sequence[tuple[str, Collection[str]]],
) -> list[InvestOverlap]:
    """Find periods realized for investment by more than one solve.

    Args:
        realized_invest_by_solve: ``(solve, periods)`` pairs in cascade
            order, one per distinct solve.

    Returns:
        One record per repeated claim: the period, the solve that claimed
        it most recently before, and the solve claiming it again.  Ordered
        by the re-claiming solve (cascade order), then period.
    """
    last_claim: dict[str, str] = {}
    out: list[InvestOverlap] = []
    for solve, periods in realized_invest_by_solve:
        for period in dict.fromkeys(periods):
            earlier = last_claim.get(period)
            if earlier is not None and earlier != solve:
                out.append(InvestOverlap(
                    earlier_solve=earlier, later_solve=solve, period=period,
                ))
            last_claim[period] = solve
    return out


def warn_realized_invest_overlaps(
    overlaps: Iterable[InvestOverlap],
    *,
    logger: logging.Logger | None = None,
) -> int:
    """One coded warning line (W-0501) per pair of solves that both realize the investments of some periods.

    Returns:
        The number of warning lines emitted.
    """
    from flextool import run_warnings
    log = logger if logger is not None else _MODULE_LOGGER
    n = 0
    for (earlier, later), records in _pairs(overlaps, lambda ov: (ov.earlier_solve, ov.later_solve)).items():
        if earlier == later:
            continue
        periods = list(dict.fromkeys(ov.period for ov in records))
        log.debug("Solves '%s' and '%s' both list %s in realized_invest_periods.", earlier, later,
                  ", ".join(periods))
        shown = f"period '{periods[0]}'" if len(periods) == 1 else _plural(len(periods), "period")
        run_warnings.warn_grouped("W-0501", [(earlier, later)], periods=shown,
                                  details={(earlier, later): ", ".join(periods)})
        n += 1
    return n


# ---------------------------------------------------------------------------
# Dispatch before the investments are realized
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UndecidedDispatch:
    """A solve that realizes the dispatch of periods whose investments no solve up to it has realized."""

    solve: str
    periods: tuple[str, ...]
    investors: tuple[str, ...]


def find_dispatch_before_investments(
    run: Sequence[tuple[str, Collection[str], Collection[str], Collection[str]]],
    invested: Mapping[str, Sequence[str]],
) -> tuple[list[UndecidedDispatch], list[UndecidedDispatch]]:
    """The solves that realize the dispatch of a period before its investments are realized.

    Args:
        run: ``(solve, realized dispatch periods, realized investment periods, investment periods)`` per sub-solve,
            in run order (the rolls of a solve under its name).
        invested: ``{period: solves that list it in invest_periods}`` over the whole run.

    Returns:
        ``(refused, own)``, one record per solve in each (in the order of its first period), naming the periods (in
        run order) and the solves that invest in them.  *refused*: periods that other solves invest in and no solve
        up to this one (this one included) has realized the investments of; the solve does not invest in them
        itself.  *own*: periods whose investments the solve decides itself (the same LP decides the dispatch) but
        that no solve up to it realizes.
    """
    realized: set[str] = set()
    late: dict[str, list[str]] = {}
    own: dict[str, list[str]] = {}
    for solve, dispatch, realized_invest, invest in run:
        realized.update(realized_invest)
        for p in dispatch:
            if p not in invested or p in realized:
                continue
            into = own if p in invest else late
            if p not in into.get(solve, []):
                into.setdefault(solve, []).append(p)

    def records(found: dict[str, list[str]]) -> list[UndecidedDispatch]:
        return [UndecidedDispatch(solve=solve, periods=tuple(periods), investors=tuple(dict.fromkeys(
                    s for p in periods for s in invested[p] if s != solve or found is own)))
                for solve, periods in found.items()]

    return records(late), records(own)


def dispatch_before_investments_message(
    found: Sequence[UndecidedDispatch],
    *,
    names: Mapping[str, str],
    parents: Mapping[str, str],
    per_forecast: Mapping[str, tuple[Collection[str], str]],
) -> str:
    """The error of :func:`find_dispatch_before_investments`, one sentence group per solve.

    Args:
        found: The records, in run order.
        names: ``{solve: how the message names it}`` (a 2-D map copy by its database solve and row); a solve not
            in it is named as is.
        parents: ``{realization solve: the solve it realizes}`` for the realization solves the engine adds: their
            ``realized_periods`` come from the parent, so the fix names the parent.
        per_forecast: ``{investment solve: (its per-forecast investment periods, the method sentence)}`` for the
            solves whose ``invest_solve_branching_method`` makes some investments per forecast branch; the sentence
            is added only where a refused period is one of them.
    """
    def name(solve: str) -> str:
        return names.get(solve, f"solve '{solve}'")

    parts: list[str] = []
    for rec in found:
        parent = parents.get(rec.solve)
        solve = (f"the realization solve '{rec.solve}' of {name(parent)}" if parent is not None
                 else name(rec.solve))
        periods = ", ".join(f"'{p}'" for p in rec.periods)
        them = "it" if len(rec.periods) == 1 else "them"
        word = "period" if len(rec.periods) == 1 else "periods"
        investors = ", ".join(name(s) for s in rec.investors)
        listed = "lists" if len(rec.investors) == 1 else "list"
        its = "its" if len(rec.periods) == 1 else "their"
        if parent is None:
            fix = (f"add {periods} to the realized_invest_periods of an investment solve that runs no later, or "
                   f"leave {them} out of the realized_periods of this solve.")
        else:
            fix = (f"add {periods} to the realized_invest_periods of {name(parent)} (or of an investment solve "
                   f"before it), or leave {them} out of the realized_periods of {name(parent)}: its realization "
                   "solve dispatches those realized_periods on the investments it realizes.")
        text = (
            f"{solve[0].upper()}{solve[1:]} realizes the dispatch of {word} {periods} (realized_periods) before {its} "
            f"investments are realized: {investors} {listed} {them} in invest_periods, and no investment solve up "
            f"to and including this one realizes {them} (realized_invest_periods). A period is dispatched only "
            f"after its investments are decided: {fix}")
        for s in rec.investors:
            branched, why = per_forecast.get(s, ((), ""))
            if any(p in branched for p in rec.periods):
                investor = name(s)
                text += f" {investor[0].upper()}{investor[1:]} {why}"
        parts.append(text)
    return " ".join(parts)


def check_dispatch_after_investments(solve_cfg: Any, run_order: Sequence[tuple[str, Collection[str]]]) -> None:
    """Raise :class:`FlexToolConfigError` when a solve of the run realizes the dispatch of a period before the
    period's investments are realized.

    *run_order*: ``(complete solve, periods)`` per sub-solve in run order, *periods* being those the sub-solve has
    (its active time; a nested solve renamed for one period has that period, a roll its window).  A sub-solve is
    checked and named as its complete solve (a roll and a nested solve renamed for one period by the solve the user
    wrote).  Of each, the ``realized_periods`` in *periods* are its realized dispatch; only an investment solve
    (:func:`is_investment_solve`) invests (``invest_periods``) and realizes investments
    (:func:`effective_realized_invest_periods`), in *periods*.  A realization solve (``realized_dispatch_parent``)
    invests in nothing and dispatches a part of its parent's realized periods on the investments its parent
    realized: it is refused when its parent dispatches a period on investments it does not realize (only the
    realized ones are handed on), named as the realization solve of its parent, with the fix on the parent.  A
    solve's own ``invest_periods`` count as decided for its own dispatch (the same LP decides both); dispatching
    such a period without realizing its investments gives warning W-0641 per solve (the solve of a 2-D period map
    by its database solve), when nothing is refused.  The advice to realize the investments in a later investment
    solve is added only for a refused period whose investments are per forecast branch
    (``SolveConfig.per_forecast_invest_periods``)."""
    from flextool.engine.input._solve_config import is_investment_solve
    from flextool.engine.input._solve_state import FlexToolConfigError

    invested: dict[str, list[str]] = {}
    run: list[tuple[str, list[str], list[str], list[str]]] = []
    for cs, periods in run_order:
        has = {str(p) for p in periods}
        investing = is_investment_solve(solve_cfg, cs)
        if investing:
            for p in dict.fromkeys(str(t[1]) for t in solve_cfg.invest_periods.get(cs, [])):
                if p in has and cs not in invested.setdefault(p, []):
                    invested[p].append(cs)
        realized_invest = [str(p) for p in effective_realized_invest_periods(
            cs, realized_invest_periods=solve_cfg.realized_invest_periods, invest_periods=solve_cfg.invest_periods,
            realized_periods=solve_cfg.realized_periods) if str(p) in has] if investing else []
        dispatch = [str(t[1]) for t in solve_cfg.realized_periods.get(cs, []) if str(t[1]) in has]
        own_invest = [str(t[1]) for t in solve_cfg.invest_periods.get(cs, []) if str(t[1]) in has] if investing else []
        run.append((cs, dispatch, realized_invest, own_invest))
    found, own = find_dispatch_before_investments(run, invested)
    copies = getattr(solve_cfg, "map2d_duplicate_of", None) or {}
    if not found:
        from flextool import run_warnings
        for rec in own:
            run_warnings.warn("W-0641", solve=copies.get(rec.solve, (rec.solve,))[0],
                              periods=", ".join(rec.periods))
        return
    names = {s: f"solve '{parent}' (2D-map entry '{outer}')" for s, (parent, outer) in copies.items()}
    per_forecast: dict[str, tuple[list[str], str]] = {}
    for s in dict.fromkeys(s for rec in found for s in rec.investors):
        branched = solve_cfg.per_forecast_invest_periods(s)
        if not branched:
            continue
        method = solve_cfg.invest_branching_method_for(s)
        reveal = solve_cfg.reveal_period(s)
        which = "after" if method == "investments_after_reveal_period" else "from"
        per_forecast[s] = (branched, (
            f"sets invest_solve_branching_method {method}: its investments {which} the reveal period '{reveal}' "
            f"{'on ' if which == 'from' else ''}are per forecast branch and cannot be realized there; realize them "
            "in a later investment solve, or dispatch only the periods whose investments it realizes."))
    raise FlexToolConfigError(dispatch_before_investments_message(
        found, names=names, parents=getattr(solve_cfg, "realized_dispatch_parent", None) or {},
        per_forecast=per_forecast))
