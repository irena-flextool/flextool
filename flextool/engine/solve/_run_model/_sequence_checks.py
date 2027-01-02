"""What a run says, before anything solves, of a sequence of solves (``model.solves``) that cannot give right results:

* **Time held again.**  A later solve holds time that an earlier solve realizes and that it does not realize itself.  Its plan for that
  time is free of what was realized: an input error where a limit per period applies there, which then counts the time twice
  (realized + held; a maximum or minimum of 0 does not); else a warning (W-0563) where a storage can bring energy from it into the time that is still to come.
* **Solves in reverse order of time** (W-0564): a storage starts an earlier period from the end of a later one.

A solve and the solves below it, the stages of a market design, and a stochastic solve and its realization solve plan the same time on
purpose (:func:`solve_paths`); two solves beside each other, in ``model.solves`` or contained in the same solve, do not.
``co2_max_cumulative`` and ``price_ladder_cumulative`` count time that is held again right (``preprocess._period_reach``).

:func:`carried_over_periods` says what goes over from one period, and so from one solve, to the next.  ``RecursiveSolveBuilder.
check_shared_time`` asks it too: without any of it, solves may run their periods in any order.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple

import polars as pl

from flextool import run_warnings
from flextool.engine.input._solve_accessors import is_investment_solve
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
    """What goes over from one period to the next: the *storages* whose level does, and whether anything *other* does.  *chained*: those of
    the storages whose level goes over from one solve to the next too (*bind_within_solve* closes it in each solve).  *fixed_ends*:
    whether a storage has a fixed level at the start or the end of the model (``storage_start_end_method``)."""

    storages: list[str]
    chained: list[str]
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
    def bound_over(closed: Collection[str]) -> list[str]:
        """The storages whose level no method of *closed* closes."""
        return [] if nodes.height == 0 else sorted(
            label.get(node, node) for node in nodes["node"].cast(pl.Utf8)
            if binding.get(node) not in closed or ends.get(node) == "fix_start_end")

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
    return Carried(bound_over(_WITHIN_A_PERIOD), bound_over(_WITHIN_A_PERIOD | {"bind_within_solve"}), other, bool(levels - {"fix_nothing"}))


def _limits_per_period(provider, source) -> Callable[[Sequence[str]], list[str]]:
    """``periods -> the limits per period that count the time twice in one of them``, as the message names them.  A maximum and a minimum of 0
    do not: what an earlier solve realized and what is planned again are 0 both, or as large as they like."""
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

    members = _rows(provider, "input/flowGroup__process__node")
    flow_groups = set() if members.height == 0 else set(members[members.columns[0]].cast(pl.Utf8))

    def of(periods: Sequence[str]) -> list[str]:
        bought = [] if ladder is None else ladder.filter(pl.col("period").cast(pl.Utf8).is_in(list(periods)))["commodity"].cast(pl.Utf8)
        return [*(f"co2_max_annual of group '{g}'" for g in sorted(limited_in(source, "group", "co2_max_annual", groups, periods, zero=False))),
                *(f"price_ladder_annual of commodity '{c}'" for c in sorted(set(bought))),
                *(f"period_total of constraint '{cn}'"
                  for cn in sorted(limited_in(source, "constraint", "constant", constraints, periods, default=True))),
                # (A constant applies in every period, and besides over the whole run, where the repeated time counts twice too.)
                *(f"{name} of flow group '{g}'" for name in ("max_cumulative_flow", "min_cumulative_flow")
                  for g in sorted(limited_in(source, "flowGroup", name, flow_groups, periods, zero=False)))]
    return of


def solve_paths(all_solves: Sequence[str], complete_solve: Mapping[str, str], parent: Mapping[str, "str | None"],
                realization_parent: Mapping[str, str], market_rolls: Mapping[str, object]) -> dict[str, tuple[str, ...]]:
    """``{sub-solve: its place among the solves}``: the complete solves from the one in ``model.solves`` down to it.  A stage stands in the
    place of its market design, and a realization solve in that of its stochastic solve.  Two solves plan the same time on purpose when
    the place of one begins with that of the other (``_realized_overlap.held_again``)."""
    def place(solve: str) -> tuple[str, ...]:
        if (roll := market_rolls.get(solve)) is not None:
            return (roll.design,)
        complete = complete_solve.get(solve, solve)
        if (planner := realization_parent.get(solve) or realization_parent.get(complete)) is not None:
            return place(planner)
        above = parent.get(solve)
        return (complete,) if above is None else (*place(above), complete)
    return {solve: place(solve) for solve in all_solves}


def _listed(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def check_held_again(again: Sequence[HeldAgain], periods_of: Mapping[str, Sequence[str]], solve_cfg,
                     storages: Sequence[str], provider, source, realized_invest: Mapping[str, Collection[str]]) -> set[tuple[str, str]]:
    """Raise :class:`FlexToolConfigError` for the time of *again* (``_realized_overlap.held_again``) in which a limit per period
    applies; else warn (W-0563) of what one of the *storages* bound over the periods can bring from it into a later period of the
    same solve, and return the pairs ``(later, earlier)`` of that warning.  *periods_of* ``{solve: the periods that it holds, in its
    order}``; *solve_cfg*: the solve configuration of the run; *realized_invest* ``{solve: the periods whose investments it realizes}``
    (``_realized_overlap.effective_realized_invest_periods``)."""
    if not again:
        return set()
    place = {one.later: {period: k for k, period in enumerate(periods_of[one.later])} for one in again}
    limits = _limits_per_period(provider, source)
    if stopped := [(replace(one, periods=tuple(period for period in one.periods if limits([period]))), names)
                   for one in again if (names := limits(one.periods))]:
        from flextool.engine.input._solve_state import FlexToolConfigError

        ways_out: dict[str, None] = {}
        for one, _names in stopped:
            first = min((place[one.later][period] for period in one.ahead), default=len(place[one.later]))
            only_seen = [period for period in one.periods if place[one.later][period] > first]
            if len(only_seen) < len(one.periods):
                ways_out.setdefault("Let each solve start at the first hour that it realizes: take the periods that an earlier solve has "
                                    "realized out of its period_timeset and its other period parameters.")
            if only_seen:
                seen = _listed(only_seen)
                ways_out.setdefault(f"Where '{one.later}' only looks ahead to {seen}: let it realize {seen} too" + (
                    f". Or take {seen} out of the realized_periods of '{one.earlier}'{_keep_investments(solve_cfg, one.earlier, only_seen, realized_invest)}; "
                    f"the results have the dispatch of {seen} only if a later solve realizes it."
                    if is_investment_solve(solve_cfg, one.earlier) else
                    f" (the results of the last solve count), or take {seen} out of its period_timeset and its other period parameters."))
        raise FlexToolConfigError(" ".join([
            *(f"Solve '{one.later}' holds time of {_listed(one.periods)} that solve '{one.earlier}' has already realized, and does not "
              f"realize it itself. The limit{'s' * (len(names) > 1)} per period there ({', '.join(names)}) would count this time twice, "
              f"so '{one.later}' could plan more than allowed, and base its storage use and investments on it." for one, names in stopped),
            *ways_out, "Look-ahead to periods that no earlier solve has realized can stay."]))
    reached = [one for one in again if one.ahead and min(map(place[one.later].__getitem__, one.periods))
               < max(map(place[one.later].__getitem__, one.ahead))]
    if not reached or not storages:
        return set()
    first = reached[0]
    solves = len({one.later for one in reached}) - 1
    run_warnings.warn_grouped(
        "W-0563", storages, later=first.later, earlier=first.earlier, periods=_short(first.periods),
        more=f" (and {solves} more solve{'s' * (solves > 1)})" if solves else "",
        details="; ".join(f"solve '{one.later}' plans {', '.join(one.periods)} again after solve '{one.earlier}'" for one in reached))
    return {(one.later, one.earlier) for one in reached}


def _keep_investments(solve_cfg, solve: str, periods: Collection[str], realized_invest: Mapping[str, Collection[str]]) -> str:
    """What the message says of ``realized_invest_periods``, for the investments of *periods* to stay realized, once, when *solve* no longer
    lists them in ``realized_periods``, which stand for the array where it is not set.  It names every period, as a range could take in one of
    another solve, and says nothing of those that the array has and another solve realizes too (W-0501 does).  *realized_invest*: as
    :func:`check_held_again` has it."""
    elsewhere = {period for other, of in realized_invest.items() if other != solve and is_investment_solve(solve_cfg, other)
                 for period in of}.intersection(periods)
    listed = [period for _of, period in solve_cfg.realized_invest_periods.get(solve, [])]
    if not listed:      # (once the array is set, it alone counts: it has to have the other periods too)
        stay = [period for period in realized_invest.get(solve, ()) if period not in elsewhere]
        return f" and list {_listed(stay)} in its realized_invest_periods" if set(stay).intersection(periods) else ""
    invests = {period for _of, period in solve_cfg.invest_periods.get(solve, [])}
    if missing := [period for period in periods if period in invests and period not in listed and period not in elsewhere]:
        return f" and list {_listed(missing)} in its realized_invest_periods"
    return " (keep its realized_invest_periods)" if set(listed).intersection(periods) - elsewhere else ""


def _short(periods: Sequence[str]) -> str:
    return ", ".join(periods) if len(periods) <= 3 else f"{periods[0]} ... {periods[-1]}"


def warn_reverse_order(realized: Mapping[str, Mapping[str, Sequence[str]]], planned: Mapping[str, Collection[str]],
                       follows: Callable[[str, str], bool], storages: Sequence[str]) -> None:
    """Warn (W-0564) when a solve of ``model.solves`` realizes a period that lies before one that an earlier solve has realized, in a
    model with *storages* whose level goes over from solve to solve.  *realized* ``{solve of model.solves: {it or a solve below it: the
    periods that it realizes}}`` in run order; *follows*: ``flextool.period_order.told_order``.  *planned* ``{investment solve: the periods that
    it holds}``: it has to run before the dispatch of these periods, so no other order is possible."""
    if not storages:
        return
    found: list[tuple[str, str, str, str]] = []
    before: list[tuple[str, str, Sequence[str]]] = []          # (solve of model.solves, solve, the periods that it realizes)
    for solve, of_solve in realized.items():
        found += [(solve, period, earlier, late) for period in dict.fromkeys(p for periods in of_solve.values() for p in periods)
                  for earlier, by, periods in reversed(before) if period not in planned.get(by, ())
                  for late in reversed(periods) if follows(period, late)][:1]
        before += [(solve, by, periods) for by, periods in of_solve.items()]
    if found:
        later, early, earlier, late = found[0]
        run_warnings.warn_grouped(
            "W-0564", storages, later=later, early=early, earlier=earlier, late=late,
            details="; ".join(f"solve '{one}' realizes {p} after solve '{other}' has realized {q}" for one, p, other, q in found))
