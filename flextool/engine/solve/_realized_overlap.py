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
        overlaps: output of :func:`resolve_realized_dispatch_overlap`.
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


#: Shares of a period that differ by less are equal (rounding of the sums).
_REACH_TOL = 1e-9
#: Hours below which a solve's own complete hours of a split period count as the whole period.
_SPLIT_HOURS_TOL = 1e-6


def split_period_hours(
    realized_time_lists: Mapping[str, Mapping[str, Sequence[Any]]],
    complete_solve: Mapping[str, str],
    realized_periods_by_solve: Mapping[str, Collection[str]],
) -> dict[str, dict[str, float]]:
    """``{complete solve: {period: hours}}``: the periods that the solves of the run split, for each complete solve
    that realizes a part of one.

    Call it on the resolved lists (:func:`resolve_realized_dispatch_overlap`): each realized ``(period, timestep)``
    then belongs to one sub-solve.  A period is split when sub-solves of two or more complete solves realize steps
    of it (the solves of a chain that each declare a part of the period); its hours are the step durations
    (``entry.duration``) the whole run realizes of it.  That is the length of the period: every solve that
    realizes a part of it weighs its hours as hours of that length (``emit/_period_calc``, ``_derived/_time``).
    A period realized by one complete solve (a single or rolling solve, a nested dispatch, a realized-dispatch
    sibling that took its parent's steps) is not split; nor is a period in a solve that sees it but realizes none of
    it (an investment sample before the dispatch solve): its own hours stand for the period.
    """
    by_solve = realized_period_hours(realized_time_lists, complete_solve, realized_periods_by_solve)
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
) -> dict[str, dict[str, float]]:
    """``{complete solve: {period: hours}}``: the hours (``entry.duration``) that each complete solve realizes of each
    period, of the resolved lists (:func:`resolve_realized_dispatch_overlap`)."""
    out: dict[str, dict[str, float]] = {}
    for solve, time_list in realized_time_lists.items():
        realized = realized_periods_by_solve.get(solve, ())
        for period, entries in time_list.items():
            if period in realized and entries:
                of_solve = out.setdefault(complete_solve.get(solve, solve), {})
                of_solve[period] = of_solve.get(period, 0.0) + sum(float(entry.duration) for entry in entries)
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


def _last_realized(all_solves: Sequence[str], realized_time_lists: Mapping[str, Mapping[str, Sequence[Any]]],
                   realized_periods_by_solve: Mapping[str, Collection[str]], plans: Mapping[str, Sequence[str]],
                   parent: Mapping[str, "str | None"]) -> Callable[[str, str], bool]:
    """``(sub-solve, period) → bool``: no later sub-solve realizes an hour of the period, but for those that carry out the plan
    of this one: the sub-solves that it contains and those that realize its plan (*plans*, *parent*: :func:`period_hours`)."""
    position = {solve: k for k, solve in enumerate(all_solves)}
    realizers: dict[str, list[str]] = {}
    for solve in all_solves:
        for p, steps in realized_time_lists.get(solve, {}).items():
            if steps and p in realized_periods_by_solve.get(solve, ()):
                realizers.setdefault(p, []).append(solve)
    planned_by: dict[str, set[str]] = {}

    def planners(solve: str) -> set[str]:
        if solve not in planned_by:
            found, open_ = set(), [solve]
            while open_:
                one = open_.pop()
                for upper in (*plans.get(one, ()), parent.get(one)):
                    if upper is not None and upper not in found:
                        found.add(upper)
                        open_.append(upper)
            planned_by[solve] = found
        return planned_by[solve]

    def last(solve: str, period: str) -> bool:
        for later in reversed(realizers.get(period, ())):
            if position[later] <= position[solve]:
                return True
            if solve not in planners(later):
                return False
        return True

    return last


def period_hours(
    all_solves: Sequence[str],
    complete_solve: Mapping[str, str],
    windows: Mapping[str, Mapping[str, Sequence[Any]]],
    complete_time_list: Callable[[str], Mapping[str, Sequence[Any]]],
    realized_time_lists: Mapping[str, Mapping[str, Sequence[Any]]],
    realized_periods_by_solve: Mapping[str, Collection[str]],
    span: Span,
    plans: Mapping[str, Sequence[str]],
    parent: Mapping[str, "str | None"],
) -> dict[str, dict[str, PeriodHours]]:
    """``{sub-solve: {period: PeriodHours}}`` for every period that a solve of the run holds, sub-solves in run order.

    *windows*: the steps that each sub-solve holds, look-ahead included, before the stochastic pass names the periods by
    forecast; *complete_time_list*: those of a complete solve.  Call it on the resolved *realized_time_lists*
    (:func:`resolve_realized_dispatch_overlap`): each hour is then realized once.  Steps compare by time (*span*), so a
    solve with aggregated steps holds again what an hourly solve realized; a step *span* cannot place, by its name.
    *plans* ``{sub-solve: the earlier sub-solves whose plan it realizes}`` (``_realization.plans_realized``); *parent*
    ``{sub-solve: the sub-solve that contains it}``."""
    placed: dict[tuple, frozenset] = {}

    def cells(period: str, step: Any) -> frozenset:
        key = (period, step.timestep, str(step.duration))
        if key not in placed:
            at = span(*key)
            placed[key] = frozenset([step.timestep] if at is None else [(at[0], k) for k in range(at[1], at[2])])
        return placed[key]

    def hours(steps: Iterable[Any]) -> float:
        return float(sum(float(step.duration) for step in steps))

    by_solve = realized_period_hours(realized_time_lists, complete_solve, realized_periods_by_solve)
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
    # The largest part of the period that a sub-solve has reached so far, and that one of each solve instance has.
    farthest = dict.fromkeys(periods, 0.0)
    farthest_own: dict[tuple[str, "str | None", str], float] = {}
    final = _last_realized(all_solves, realized_time_lists, realized_periods_by_solve, plans, parent)
    # The steps of each complete solve that no sub-solve has realized yet, and the hours of all of them.
    unrealized: dict[str, dict[str, list[Any]]] = {}
    complete: dict[str, dict[str, float]] = {}
    out: dict[str, dict[str, PeriodHours]] = {}
    for solve in all_solves:
        cs = complete_solve.get(solve, solve)
        if cs not in unrealized:
            unrealized[cs] = {p: [step for step in steps if not held_by_any[p].isdisjoint(cells(p, step))]
                              for p, steps in complete_time_list(cs).items() if p in held_by_any}
            complete[cs] = {p: hours(steps) for p, steps in unrealized[cs].items()}
        rows = out[solve] = {}
        for p in periods:
            held = windows.get(solve, {}).get(p, ())
            own = cs in realizers[p]
            length = left = complete[cs].get(p, 0.0)
            if held and done[p] and not own:
                unrealized[cs][p] = [step for step in unrealized[cs][p] if done[p].isdisjoint(cells(p, step))]
                left = hours(unrealized[cs][p])
            rows[p] = PeriodHours(
                run=run[p], before=before[p], window=hours(held), length=length, left=left,
                planned=max((share_reached(out[plan][p])[0] for plan in plans.get(solve, ())), default=0.0),
                realizes=own, again=any(not done[p].isdisjoint(cells(p, step)) for step in held), passed=False,
                receded=False, final=final(solve, p))
            reached = share_reached(rows[p])[0]
            instance = (cs, parent.get(solve), p)
            by_own = farthest_own.get(instance, 0.0)
            rows[p] = rows[p]._replace(passed=reached < farthest[p] - _REACH_TOL, receded=reached < by_own - _REACH_TOL)
            farthest[p] = max(farthest[p], reached)
            farthest_own[instance] = max(by_own, reached)
        for p, steps in realized_time_lists.get(solve, {}).items():
            if p in realized_periods_by_solve.get(solve, ()):
                done[p].update(*(cells(p, step) for step in steps))
                before[p] += hours(steps)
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
