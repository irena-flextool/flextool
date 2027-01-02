"""What a run says, before anything solves, of a sequence of solves (``model.solves``) that cannot give right results:

* **Time held again.**  A later solve holds time that an earlier solve realizes and that it does not realize itself.  Its plan for that
  time is free of what was realized: an input error where a limit per period applies there, which then counts the time twice
  (realized + held); else a warning (W-0563) where a storage can bring energy from it into the time that is still to come.
* **Solves in reverse order of time** (W-0564): a storage starts an earlier period from the end of a later one.

Both matter between two solves of ``model.solves`` only: a solve and the solves below it, the stages of a market design, and a
stochastic solve and its realization solve plan the same time on purpose.  Limits over the whole run count time that is held again right
(``preprocess._period_reach``).

:func:`carried_over_periods` says what goes over from one period, and so from one solve, to the next.  ``RecursiveSolveBuilder.
check_shared_time`` asks it too: without any of it, solves may run their periods in any order.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import NamedTuple

import polars as pl

from flextool import run_warnings
from flextool.common_utils.natural_order import time_order
from flextool.engine.input._period_order import period_order
from flextool.engine.preprocess.params._direct._constraints import _process_constraint_coef, constraint_period_total_from_source
from flextool.engine.preprocess.params._window_limits import FLOW_WINDOW, names_with_value, window_total_constraints
from flextool.engine.preprocess.params._windows import BALANCE_WINDOW, HOLDING
from flextool.engine.solve._realized_overlap import HeldAgain
from flextool.engine.solve._run_model._nested_co2 import limited_in
from flextool.engine.solve._run_model._storage_frames import _SSE_KEY, _node_methods
from flextool.engine.solve._total_shares import co2_capped_groups, limited_tiers

#: The values of ``storage_binding_method`` that close the level within each period or block.
_WITHIN_A_PERIOD = frozenset(("bind_within_period", "bind_within_period_blended_weights", "bind_within_timeblock",
                              "bind_intraperiod_blocks"))


class Carried(NamedTuple):
    """What goes over from one period to the next: the *storages* whose level does, and whether anything *other* does.  *fixed_ends*:
    whether a storage has a fixed level at the start or the end of the model (``storage_start_end_method``)."""

    storages: list[str]
    other: bool
    fixed_ends: bool


def _rows(provider, key: str) -> pl.DataFrame:
    frame = provider.get(key) if provider is not None and provider.has(key) else None
    return pl.DataFrame() if frame is None else frame


def carried_over_periods(provider, source) -> Carried:
    """What the active model carries over the periods: the storages bound over them (a *fix_start_end* storage chains forward
    whatever its ``storage_binding_method``), and units online (with the minimum times), ramps, delays and window limits."""
    from flextool.engine.preprocess.emit._pdt_lookup import built_in_state_labels

    nodes = _rows(provider, "solve_data/nodeState")
    binding = _node_methods(provider, "solve_data/node__storage_binding_method", "storage_binding_method")
    ends = _node_methods(provider, _SSE_KEY, "storage_start_end_method")
    label = built_in_state_labels(provider)
    storages = [] if nodes.height == 0 else sorted(
        label.get(node, node) for node in nodes["node"].cast(pl.Utf8)
        if binding.get(node) not in _WITHIN_A_PERIOD or ends.get(node) == "fix_start_end")

    def any_other(key: str, column: str, none: str) -> bool:
        frame = _rows(provider, key)
        return frame.height > 0 and bool((frame[column].cast(pl.Utf8) != none).any())

    other = (any_other("input/process_method", "startup", "no_startup")
             or any_other("input/process__node__ramp_method", "ramp_method", "none")
             or any(_rows(provider, f"input/{name}").height > 0 for name in ("process_delay_single", "p_process_delay_weighted")))
    if not other and source is not None:
        other = bool(window_total_constraints(source)) or any(
            names_with_value(source, entity_class, name) for entity_class, name in (
                ("flowGroup", FLOW_WINDOW), *((of, name) for of in ("node", "group") for name in (BALANCE_WINDOW, *HOLDING))))
    levels = set() if nodes.height == 0 else {ends.get(node, "fix_nothing") for node in nodes["node"].cast(pl.Utf8)}
    return Carried(storages, other, bool(levels - {"fix_nothing"}))


def _limits_per_period(provider, source) -> Callable[[Sequence[str]], list[str]]:
    """``periods -> the limits per period that apply in one of them``, as the message names them."""
    groups = set(co2_capped_groups(provider, "annual"))
    ladder = limited_tiers(provider, "annual")
    totals = constraint_period_total_from_source(source) if source is not None else None
    constraints: set[str] = set()
    if totals is not None:      # (one with capacity terms only adds up nothing over the time of the period)
        flows = _rows(provider, "input/p_process_node_constraint_flow_coeff")
        online = _process_constraint_coef(source, "constraint_online_coeff")
        with_terms = {*(flows["constraint"].cast(pl.Utf8) if flows.height else ()),
                      *(online.frame["cn"].cast(pl.Utf8) if online is not None else ())}
        constraints = with_terms.intersection(totals["cn"])

    def of(periods: Sequence[str]) -> list[str]:
        bought = [] if ladder is None else ladder.filter(pl.col("period").cast(pl.Utf8).is_in(list(periods)))["commodity"].cast(pl.Utf8)
        return [*(f"co2_max_annual of group '{g}'" for g in sorted(limited_in(source, "group", "co2_max_annual", groups, periods))),
                *(f"price_ladder_annual of commodity '{c}'" for c in sorted(set(bought))),
                *(f"period_total of constraint '{cn}'"
                  for cn in sorted(limited_in(source, "constraint", "constant", constraints, periods, default=True)))]
    return of


def solve_trees(all_solves: Sequence[str], complete_solve: Mapping[str, str], parent: Mapping[str, "str | None"],
                realization_parent: Mapping[str, str], market_rolls: Mapping[str, object]) -> dict[str, str]:
    """``{sub-solve: the solve of model.solves that it belongs to}``: the topmost solve that contains it, the market design of a
    stage, the stochastic solve of a realization solve."""
    def top(solve: str) -> str:
        if (roll := market_rolls.get(solve)) is not None:
            return roll.design
        complete = complete_solve.get(solve, solve)
        above = parent.get(solve) or realization_parent.get(solve) or realization_parent.get(complete)
        return complete if above is None else top(above)
    return {solve: top(solve) for solve in all_solves}


def order_of_time(solves: Collection[Sequence[str]], available: Sequence[str]) -> list[str]:
    """The periods of *solves* (the periods of each in its order) in the order of time: ``_period_order.period_order``; periods that no
    solve orders as in *available* (``model.periods_available``), or by the numbers in their names when the names differ in nothing
    else; else as the run meets them."""
    run = list(dict.fromkeys(period for periods in solves for period in periods))
    if not available and len({re.sub(r"[0-9.]+", "0", period) for period in run}) == 1:
        available = [run[at] for at in time_order(run)]
    return period_order(run, solves, available)


def _listed(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def check_held_again(again: Sequence[HeldAgain], order: Sequence[str], storages: Sequence[str], provider, source) -> None:
    """Raise :class:`FlexToolConfigError` for the time of *again* (``_realized_overlap.held_again``) in which a limit per period
    applies; else warn (W-0563) of what one of the *storages* bound over the periods can bring from it into a later period of the
    same solve.  *order*: the periods of the run in the order of time."""
    if not again:
        return
    limits = _limits_per_period(provider, source)
    if stopped := [(one, names) for one in again if (names := limits(one.periods))]:
        from flextool.engine.input._solve_state import FlexToolConfigError

        raise FlexToolConfigError(" ".join([
            *(f"Solve '{one.later}' holds time of {_listed(one.periods)} that solve '{one.earlier}' has already realized, and does not "
              f"realize it itself. The limit{'s' * (len(names) > 1)} per period there ({', '.join(names)}) would count this time twice, "
              f"so '{one.later}' could plan more than allowed, and base its storage use and investments on it." for one, names in stopped),
            "Let each solve start at the first hour that it realizes: take the periods that an earlier solve has realized out of its "
            "period_timeset and its other period parameters. Periods after the realized ones (look-ahead) can stay."]))
    place = {period: k for k, period in enumerate(order)}
    reached = [one for one in again if one.ahead and min(map(place.__getitem__, one.periods)) < max(map(place.__getitem__, one.ahead))]
    if reached and storages:
        first = reached[0]
        solves = len({one.later for one in reached}) - 1
        run_warnings.warn_grouped(
            "W-0563", storages, later=first.later, earlier=first.earlier, periods=_short(first.periods),
            more=f" (and {solves} more solve{'s' * (solves > 1)})" if solves else "",
            details="; ".join(f"solve '{one.later}' plans {', '.join(one.periods)} again after solve '{one.earlier}'" for one in reached))


def _short(periods: Sequence[str]) -> str:
    return ", ".join(periods) if len(periods) <= 3 else f"{periods[0]} ... {periods[-1]}"


def warn_reverse_order(realized: Mapping[str, Sequence[str]], order: Sequence[str], storages: Sequence[str]) -> None:
    """Warn (W-0564) when a solve of ``model.solves`` realizes a period that lies before one that an earlier solve has realized, in a
    model with *storages* bound over the periods.  *realized* ``{solve: the periods that it or a solve below it realizes}`` in run order;
    *order*: the periods of the run in the order of time."""
    if not storages:
        return
    place = {period: k for k, period in enumerate(order)}
    found: list[tuple[str, str, str, str]] = []
    before: list[tuple[str, str]] = []          # (solve, the last period that it realizes)
    for solve, periods in realized.items():
        if not periods:
            continue
        first = min(periods, key=place.__getitem__)
        if late := [(by, last) for by, last in before if place[last] > place[first]]:
            found.append((solve, first, *late[-1]))
        before.append((solve, max(periods, key=place.__getitem__)))
    if found:
        later, early, earlier, late = found[0]
        run_warnings.warn_grouped(
            "W-0564", storages, later=later, early=early, earlier=earlier, late=late,
            details="; ".join(f"solve '{one}' realizes {p} after solve '{other}' has realized {q}" for one, p, other, q in found)
            + f". The order of time is {', '.join(order)}")
