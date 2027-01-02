"""The order of the periods of a solve, which is the order of time; standard library only, so that the AI assistant's model facts
give the order of the run without importing :mod:`flextool.engine`.

The period arrays of a solve (:data:`PERIOD_ARRAYS`) set it.  ``period_timeset`` has it where they do not contradict the map.  A map
that they contradict tells nothing: a period that they do not place then takes its place from ``model.periods_available`` or
``years_represented``, and without one the run stops (:func:`solve_order`).  It is never read from the names.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations, pairwise

from flextool._errors import FlexToolConfigError

#: The arrays of a solve that set the order of its periods.
PERIOD_ARRAYS: tuple[str, ...] = ("invest_periods", "realized_periods", "realized_invest_periods", "plans_to_lower_solve_periods")


def period_order(run: Sequence[str], solves: Iterable[Sequence[str]], listed: Iterable[str] = ()) -> list[str]:
    """The periods *run* in the order of time, as far as the input tells it: the order inside each solve of *solves*;
    where that does not tell, the order of *listed* (the periods of the limit's own map); last, the order of the run
    (*run*: the periods as the solves of the run meet them).  Solves that contradict each other tell nothing."""
    earlier: dict[str, set[str]] = {p: set() for p in run}
    for periods in solves:
        own = [p for p in dict.fromkeys(periods) if p in earlier]
        for before, after in zip(own, own[1:]):
            earlier[after].add(before)
    place = {p: k for k, p in enumerate(listed)}
    rank = {p: (place.get(p, len(place)), k) for k, p in enumerate(earlier)}
    out: list[str] = []
    left = sorted(earlier, key=rank.__getitem__)
    while left:
        waiting = set(left)
        out.append(next((p for p in left if not earlier[p] & waiting), left[0]))
        left.remove(out[-1])
    return out


def solve_order(solve: str, listed: Iterable[str], arrays: Mapping[str, Sequence[str]], available: Sequence[str] = (),
                years: Sequence[str] = (), *, mapped: bool = True) -> list[str]:
    """The periods *listed* (those of ``period_timeset``, in its order) in the order of time: as they are, unless the *arrays*
    (``{parameter: periods}``) contradict that.  Then that of the arrays, and where these do not tell, that of *available*
    (``model.periods_available``) and of *years* (``years_represented``), each only if it contradicts nothing before it.
    Without a map (*mapped* False) *listed* is only one array after the other, and has the last word.

    Raises :class:`FlexToolConfigError` when the arrays contradict each other, or when they contradict the map and nothing else
    places a period; *solve* is the solve as the message names it."""
    periods = list(dict.fromkeys(listed))
    refuse_contradiction(solve, arrays)
    known = [within(array, periods) for array in arrays.values()]
    swapped = next(((name, swap) for name, array in zip(arrays, known, strict=True) if (swap := first_swap(array, periods))), None)
    if mapped and swapped is None:
        return periods
    for more in (within(available, periods), within(years, periods)):
        if _circle([*known, more]) is None:
            known.append(more)
    if mapped and (without := _without_place(periods, known)):
        name, (one, other) = swapped
        which = f"period {without[0]} has" if len(without) == 1 else f"periods {', '.join(without)} have"
        raise FlexToolConfigError(
            f"{solve}: {name} has period '{one}' before '{other}', but period_timeset has '{other}' before '{one}', so the order of "
            f"period_timeset cannot be used, and {which} no place in the order of time. Put the periods of period_timeset in the order "
            f"of time, or list all periods of the solve in that order in periods_available of the model (or in one of the period arrays of "
            f"the solve: {', '.join(PERIOD_ARRAYS)}).")
    return period_order(periods, known)


def _followers(periods: Sequence[str], orders: Iterable[Sequence[str]]) -> dict[str, set[str]]:
    """``{period: the periods that come after it}`` as *orders* tell it together."""
    after: dict[str, set[str]] = {period: set() for period in periods}
    for order in orders:
        for at, period in enumerate(own := within(order, periods)):
            after[period].update(own[at + 1:])
    for between in periods:
        for period in periods:
            if between in after[period]:
                after[period] |= after[between]
    return after


def told_order(arrays: Sequence[Sequence[str]], available: Sequence[str]) -> Callable[[str, str], bool]:
    """``(period, other) -> whether the input tells that *other* comes after *period*``: the period *arrays* of the solves, and
    *available* (``model.periods_available``) where these do not contradict it.  Arrays that contradict each other about the two, and
    the order of a map or of the names, tell nothing."""
    orders = [*arrays, available] if _circle([*arrays, available]) is None else list(arrays)
    after = _followers(list(dict.fromkeys(period for order in orders for period in order)), orders)
    return lambda period, other: other in after.get(period, ()) and period not in after.get(other, ())


def _without_place(periods: Sequence[str], known: Sequence[Sequence[str]]) -> list[str]:
    """The fewest of *periods* to leave out so that *known* (orders without a contradiction) tells of every two others which is first;
    where several are open to the same degree, all of them."""
    after = _followers(periods, known)
    left, out = list(periods), []
    while True:
        open_to = {p: sum(q != p and q not in after[p] and p not in after[q] for q in left) for p in left}
        most = max(open_to.values(), default=0)
        if not most:
            return [period for period in periods if period in out]
        out += [period for period in left if open_to[period] == most]
        left = [period for period in left if open_to[period] < most]


def within(array: Iterable[str], periods: Iterable[str]) -> list[str]:
    """The periods of *array* that are in *periods*, each once."""
    return [period for period in dict.fromkeys(array) if period in set(periods)]


def first_swap(order: Sequence[str], other: Sequence[str]) -> tuple[str, str] | None:
    """Two periods that follow each other in *order* (among those in both) and stand the other way round in *other*."""
    place = {period: at for at, period in enumerate(dict.fromkeys(other))}
    return next(((a, b) for a, b in pairwise(within(order, place)) if place[a] > place[b]), None)


def _circle(arrays: Sequence[Sequence[str]]) -> list[tuple[int, str, str]] | None:
    """Steps ``(position of the array, period, the period after it)`` that lead back to their start, when no order of the
    periods agrees with all of the *arrays*; else ``None``."""
    before: dict[str, dict[str, int]] = {}
    for at, array in enumerate(arrays):
        for period, after in pairwise(dict.fromkeys(array)):
            before.setdefault(period, {})
            before.setdefault(after, {}).setdefault(period, at)
    while free := [period for period, earlier in before.items() if not earlier.keys() & before.keys()]:
        for period in free:
            del before[period]
    if not before:
        return None
    path = [next(iter(before))]
    while path[-1] not in path[:-1]:
        path.append(next(period for period in before[path[-1]] if period in before))
    path = path[path.index(path[-1]):][::-1]
    return [(before[after][period], period, after) for period, after in pairwise(path)]


def refuse_contradiction(solve: str, arrays: Mapping[str, Sequence[str]]) -> None:
    """Raise when no order of the periods agrees with all of the *arrays*."""
    advice = "The order of the periods is the order of time: list them in that order in every period array of the solve."
    for (name, array), (other_name, other) in combinations(arrays.items(), 2):
        if swap := first_swap(array, other):
            raise FlexToolConfigError(
                f"{solve}: {name} has period '{swap[0]}' before '{swap[1]}', but {other_name} has '{swap[1]}' before "
                f"'{swap[0]}'. {advice}")
    if circle := _circle(list(arrays.values())):
        names = list(arrays)
        steps = ", ".join(f"{names[at]} has '{period}' before '{after}'" for at, period, after in circle)
        raise FlexToolConfigError(f"{solve}: its period arrays contradict each other: {steps}. {advice}")


def row_order(solve: str, listed: Sequence[str], row: Mapping[str, Sequence[str]], arrays: Mapping[str, Sequence[str]],
              available: Sequence[str] = (), years: Sequence[str] = ()) -> list[str]:
    """The periods of a solve of a 2-D period map in the order of time: *row* are its periods in each 2-D parameter, *arrays*
    the 1-D arrays of the database solve, *listed* the periods of its ``period_timeset``; the rest: :func:`solve_order`."""
    own = list(dict.fromkeys(period for periods in row.values() for period in periods))
    in_map = within(listed, own)
    return solve_order(solve, in_map + [period for period in own if period not in in_map],
                       {**{name: within(array, own) for name, array in arrays.items()}, **row}, available, years)
