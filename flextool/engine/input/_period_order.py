"""The order of the periods of a solve, which is the order of time.

The period arrays of a solve (:data:`PERIOD_ARRAYS`) set it.  Each says only how its own periods follow each other; the rest is
the order of ``period_timeset``, and ``model.periods_available`` where neither tells (:func:`solve_order`).

:func:`with_ordered_periods` puts ``period_timeset`` and ``years_represented`` of the run's input in that order, before the solve
configuration and the database reader are made from it: everything after them takes the order of these maps.  The solves of a 2-D period map are not in the input; the split
(``_solve_copies``) asks :func:`solve_order` for each of them, as the rules for a solve without a map do (``_timeline_rules``).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations, pairwise

from flextool import run_warnings
from flextool.engine.input._derived_solves import SPLIT_PERIOD_PARAMS
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import ArrayValue, InputChange, InputData, MapValue

#: The arrays of a solve that set the order of its periods.
PERIOD_ARRAYS: tuple[str, ...] = tuple(SPLIT_PERIOD_PARAMS)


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


def solve_order(solve: str, listed: Iterable[str], arrays: Mapping[str, Sequence[str]],
                available: Sequence[str] = ()) -> list[str]:
    """The periods *listed* (those of ``period_timeset``, in its order) in the order of time: that of the *arrays*
    (``{parameter: periods}``), then that of *available* (``model.periods_available``) unless it contradicts them.  A period that
    none of them orders stays after the period that it follows in *listed*.

    Raises :class:`FlexToolConfigError` when the arrays contradict each other; *solve* is the solve as the message names it."""
    periods = list(dict.fromkeys(listed))
    _refuse_contradiction(solve, arrays)
    known = [_within(array, periods) for array in arrays.values()]
    if _circle([*known, more := _within(available, periods)]) is None:
        known.append(more)
    ordered = {period for array in known if len(array) > 1 for period in array}
    followers = [pair for pair in pairwise(periods) if pair[1] not in ordered]
    return period_order(periods, [*known, *followers])


def _within(array: Iterable[str], periods: Iterable[str]) -> list[str]:
    return [period for period in dict.fromkeys(array) if period in set(periods)]


def first_swap(order: Sequence[str], other: Sequence[str]) -> tuple[str, str] | None:
    """Two periods that follow each other in *order* (among those in both) and stand the other way round in *other*."""
    place = {period: at for at, period in enumerate(dict.fromkeys(other))}
    return next(((a, b) for a, b in pairwise(_within(order, place)) if place[a] > place[b]), None)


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


def _refuse_contradiction(solve: str, arrays: Mapping[str, Sequence[str]]) -> None:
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


def with_ordered_periods(data: InputData, *, warn: bool = False) -> InputData:
    """*data* with ``period_timeset`` and ``years_represented`` of each solve that runs in the order of :func:`solve_order`;
    *data* itself when they are.  *warn*: say which maps had another order (W-0561) and which two solves order two periods
    differently (W-0562).  Raises :class:`FlexToolConfigError` for period arrays that contradict each other."""
    from flextool.engine.input._timeline_rules import solve_period_timesets, solves_that_run, time_structure

    structure, change = time_structure(data), None
    given = {name: {stored.entity[0]: stored for stored in data.values("solve", name)}
             for name in (*PERIOD_ARRAYS, "period_timeset", "years_represented")}
    available = next(iter(structure.periods_available.values()), [])
    orders: dict[str, list[str]] = {}
    for solve in solves_that_run(data, structure):
        maps = {name: stored for name in ("period_timeset", "years_represented")
                if (stored := given[name].get(solve)) is not None and _is_plain_map(stored.value)}
        listed = [str(key) for key in maps["period_timeset"].value.indexes] if "period_timeset" in maps else []
        arrays, rows = {}, {}
        for name in PERIOD_ARRAYS:
            value = given[name][solve].value if solve in given[name] else None
            if isinstance(value, ArrayValue):
                arrays[name] = [str(period) for period in value.values if period is not None]
            elif isinstance(value, MapValue):
                for row, inner in zip(value.indexes, value.values, strict=True):
                    if isinstance(inner, MapValue) and inner.indexes:
                        rows.setdefault(str(row), {})[name] = [str(period) for period in inner.indexes]
        if rows:
            of_solve = {f"{solve}_{row}": row_order(f"solve '{solve}' (2-D map row '{row}')", listed, own, arrays, available)
                        for row, own in rows.items()}
        elif listed:
            of_solve = {solve: solve_order(f"solve '{solve}'", listed, arrays, available)}
        else:
            _refuse_contradiction(f"solve '{solve}'", arrays)
            of_solve = {solve: [period for period, _timeset in solve_period_timesets(solve, structure) or []]}
        orders |= of_solve
        for name, stored in maps.items():
            keys = [str(key) for key in stored.value.indexes]
            if warn:
                for of, order in of_solve.items():
                    if first_swap(order, keys):
                        _warn_map_order(of, name, _within(order, keys), _within(keys, order))
            if not rows and first_swap(of_solve[solve], keys):
                order = solve_order(solve, keys, {"": of_solve[solve]})
                at = [keys.index(period) for period in order]
                change = change or InputChange(data)
                change.remove_values("solve", name, [(solve,)])
                change.add_value("solve", name, (solve,), MapValue(
                    stored.value.index_name, stored.value.key_type, [stored.value.indexes[k] for k in at],
                    [stored.value.values[k] for k in at]), stored.alternative)
    if warn:
        _warn_solves_differ(orders)
    return data if change is None else change.build()


def row_order(solve: str, listed: Sequence[str], row: Mapping[str, Sequence[str]], arrays: Mapping[str, Sequence[str]],
              available: Sequence[str] = ()) -> list[str]:
    """The periods of a solve of a 2-D period map in the order of time: *row* are its periods in each 2-D parameter, *arrays*
    the 1-D arrays of the database solve, *listed* the periods of its ``period_timeset``."""
    own = list(dict.fromkeys(period for periods in row.values() for period in periods))
    in_map = _within(listed, own)
    return solve_order(solve, in_map + [period for period in own if period not in in_map],
                       {**{name: _within(array, own) for name, array in arrays.items()}, **row}, available)


def _is_plain_map(value: object) -> bool:
    return isinstance(value, MapValue) and not any(isinstance(inner, MapValue) for inner in value.values)


def _warn_map_order(solve: str, parameter: str, used: list[str], given: list[str]) -> None:
    run_warnings.warn_grouped(
        "W-0561", solve=solve, parameter=parameter, used=_short(used), given=_short(given), details=(
            f"solve '{solve}': {parameter} has the periods in the order {', '.join(given)}; the run has them in the order "
            f"{', '.join(used)}, which the period arrays ({', '.join(PERIOD_ARRAYS)}) set. If this is the order of time, put "
            f"{parameter} in the same order; if not, correct the arrays."))


def _warn_solves_differ(orders: Mapping[str, Sequence[str]]) -> None:
    """One W-0562 for the first two solves that order two periods differently."""
    for (first, order), (second, other) in combinations(orders.items(), 2):
        if swap := first_swap(order, other):
            run_warnings.warn_grouped("W-0562", first=first, second=second, one=swap[0], two=swap[1], details=(
                f"solve '{first}' has the periods in the order {', '.join(order)}, solve '{second}' in the order "
                f"{', '.join(other)}. The order of the periods is the order of time: use one in all solves."))
            return


def _short(periods: Sequence[str]) -> str:
    return ", ".join(periods) if len(periods) <= 4 else f"{', '.join(periods[:3])}, ... {periods[-1]}"
