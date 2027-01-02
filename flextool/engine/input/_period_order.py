"""The order of the periods of a solve, which is the order of time, for the run: :mod:`flextool.period_order` has the rule.

:func:`with_ordered_periods` puts ``period_timeset`` and ``years_represented`` of the run's input in that order, before the solve
configuration and the database reader are made from it: everything after them takes the order of these maps.  The solves of a 2-D period map are not in the input; the split
(``_solve_copies``) asks :func:`~flextool.period_order.row_order` for each of them, as the rules for a solve without a map ask
:func:`~flextool.period_order.solve_order` (``_timeline_rules``).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations

from flextool import run_warnings
from flextool._errors import FlexToolConfigError
from flextool.input_data import ArrayValue, InputChange, InputData, MapValue
from flextool.period_order import PERIOD_ARRAYS, first_swap, refuse_contradiction, row_order, solve_order, within


def _as_text(solve: str, parameter: str, periods: Iterable[object]) -> list[str]:
    """The names of *periods*, without nulls.  Raises for numbers: no reader of the run matches them with the names."""
    named = [period for period in periods if period is not None]
    if numbers := [period for period in named if isinstance(period, (int, float))]:
        raise FlexToolConfigError(
            f"{solve}: {parameter} has its periods as numbers ({', '.join(map(str, numbers[:4]))}{', ...' * (len(numbers) > 4)}). The names "
            f"of periods are texts, and no number is equal to one: give the periods as texts, for example '{numbers[0]:g}'.")
    return [str(period) for period in named]


def with_ordered_periods(data: InputData, *, warn: bool = False) -> InputData:
    """*data* with ``period_timeset`` and ``years_represented`` of each solve that runs in the order of :func:`solve_order`;
    *data* itself when they are.  *warn*: say which maps had another order (W-0561) and which two solves order two periods
    differently (W-0562).  Raises :class:`FlexToolConfigError` for the input errors of :func:`solve_order`, and for periods that
    are numbers."""
    from flextool.engine.input._timeline_rules import solve_period_timesets, solves_that_run, time_structure

    structure, change = time_structure(data), None
    given = {name: {stored.entity[0]: stored for stored in data.values("solve", name)}
             for name in (*PERIOD_ARRAYS, "period_timeset", "years_represented")}
    available = next(iter(structure.periods_available.values()), [])
    orders: dict[str, list[str]] = {}
    for solve in solves_that_run(data, structure):
        label = f"solve '{solve}'"
        maps = {name: stored for name in ("period_timeset", "years_represented")
                if (stored := given[name].get(solve)) is not None and _is_plain_map(stored.value)}
        keys_of = {name: _as_text(label, name, stored.value.indexes) for name, stored in maps.items()}
        listed, years = keys_of.get("period_timeset", []), keys_of.get("years_represented", [])
        arrays, rows = {}, {}
        for name in PERIOD_ARRAYS:
            value = given[name][solve].value if solve in given[name] else None
            if isinstance(value, ArrayValue):
                arrays[name] = _as_text(label, name, value.values)
            elif isinstance(value, MapValue):
                for row, inner in zip(value.indexes, value.values, strict=True):
                    if isinstance(inner, MapValue) and inner.indexes:
                        rows.setdefault(str(row), {})[name] = _as_text(label, name, inner.indexes)
        if rows:
            of_solve = {f"{solve}_{row}": row_order(f"{label} (2-D map row '{row}')", listed, own, arrays, available, years)
                        for row, own in rows.items()}
        elif listed:
            of_solve = {solve: solve_order(label, listed, arrays, available, years)}
        else:
            refuse_contradiction(label, arrays)
            if not any(arrays.values()):    # the solve has the periods_available of the model
                for stored in data.values("model", "periods_available"):
                    if isinstance(stored.value, ArrayValue):
                        _as_text(f"model '{stored.entity[0]}'", "periods_available", stored.value.values)
            of_solve = {solve: [period for period, _timeset in solve_period_timesets(solve, structure) or []]}
        orders |= of_solve
        for name, stored in maps.items():
            keys = keys_of[name]
            if warn:
                for of, order in of_solve.items():
                    if first_swap(order, keys):
                        _warn_map_order(of, name, within(order, keys), within(keys, order))
            if not rows and first_swap(of_solve[solve], keys):
                own = iter(within(of_solve[solve], keys))      # (a period that the solve does not have stays where it is)
                at = [keys.index(next(own) if period in of_solve[solve] else period) for period in keys]
                change = change or InputChange(data)
                change.remove_values("solve", name, [(solve,)])
                change.add_value("solve", name, (solve,), MapValue(
                    stored.value.index_name, stored.value.key_type, [stored.value.indexes[k] for k in at],
                    [stored.value.values[k] for k in at]), stored.alternative)
    if warn:
        _warn_solves_differ(orders)
    return data if change is None else change.build()


def _is_plain_map(value: object) -> bool:
    return isinstance(value, MapValue) and not any(isinstance(inner, MapValue) for inner in value.values)


def _warn_map_order(solve: str, parameter: str, used: list[str], given: list[str]) -> None:
    run_warnings.warn_grouped(
        "W-0561", solve=solve, parameter=parameter, used=_short(used), given=_short(given), details=(
            f"solve '{solve}': {parameter} has the periods in the order {', '.join(given)}; the run has them in the order "
            f"{', '.join(used)}. If this is the order of time, put {parameter} in the same order; if not, list them in the order of "
            f"time in the period arrays of the solve ({', '.join(PERIOD_ARRAYS)}). If the database was imported from a FlexTool 3.x "
            "workbook, import the workbook again: the import of FlexTool 4.8.4 to 4.10.0 could leave the arrays in the order of the "
            "sheet."))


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
