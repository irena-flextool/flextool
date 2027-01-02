"""The CO2 limits of a roll from the plan of the solve that contains it (``co2_max_nested_method``
*cap_from_upper_level*).

U is the solve that directly contains the sub-solve S; it hands its plan for the periods of its
``plans_to_lower_solve_periods`` (``SolveConfig.plan_periods_handed``).  For a roll of S whose horizon ends at h in
period d (the end of the roll's last step of d on the base timeline):

    Q_per[g,d] = R_U[g,d] + Pl[g,d](h) + M_per[g,d]·f[d](h)                                (tonnes)
    Pl_tot[g,D](h) = R_rep,U[g,D] + Σ_{d∈U, d≤D} w[d]·Pl[g,d](h_d) + M_tot[g,D]·G(h)   (represented; D: the end of a total)
    Q_tot[g,D] = max(Pl_tot(h) − X, min(Pl_tot(h), E(h)));  X = max(0, Pl_tot(z) − E(z));  E(h) = max(E, R_rep,U + G(h)·(E − R_rep,U))
    E          = R_rep,U + max(U's right side, U's emissions up to D)
    G(h)       = Σ_{d∈U, d≤D} y_d·f[d](h_d) / Σ_{d∈U, d≤D} y_d

Pl: U's cumulative planned tonnes (``SolveHandoff.co2_plan``), linear by hours inside a U step, 0 at the start of U's
first step of the period; R_U: the tonnes realized in the period before U, as the row of S takes off all that is realized since
the start of the period; f: the share of U's hours of d reached by h; a period of U before the roll's periods counts whole (its plan
end, f = 1), a later one 0.  R_U, M, R_rep,U, w (y_d/s_d, what a tonne of the plan counts in U's row): ``SolveHandoff.
co2_plan_allowance``.  A period that counts nothing in U's row (an earlier solve realized it) is in neither sum: what was
emitted there is in R_rep,U.

E is what may be emitted up to the end of D (below a cap for net removal E(h) is the share of the time reached).  U can plan to
emit more before, because it removes CO2 later.  S may do that as far as it realizes the removal itself: z is the end of its
last hour, and a removal that U plans before z for a period that another solve realizes is left out of Pl_tot(z).  With
each total go ``realized`` = max(Q_tot, E(h)), for the row over the hours that S realizes itself, ``above``, the tonnes of
U's plan above the cap, and ``rounding``, what the solver's tolerance leaves open in the plan.

A row of ``co2_max_annual`` has ``above`` and ``rounding`` too, of U's plan for the period.  The rows written here
(``solve_data/co2_plan_quota``) replace the hours share of the rows ``co2_max_annual`` / ``co2_max_cumulative``
(``model.core._co2``).  A group without a plan for a period of S keeps the hours share (warning W-0650)."""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Sequence

import polars as pl

from flextool.engine.preprocess.flex_data._handoff_co2 import capped_plan_groups
from flextool.engine.solve._run_model._nested_storage import _plan_level, _upper_steps

_QUOTA_SCHEMA = {"group": pl.Utf8, "period": pl.Utf8, "value": pl.Float64, "total": pl.Boolean, "realized": pl.Float64,
                 "above": pl.Float64, "rounding": pl.Float64}


def _put(provider, rows: list) -> None:
    from flextool.engine.preprocess import _provider_keys

    provider.put(_provider_keys.SOLVE_DATA_CO2_PLAN_QUOTA, pl.DataFrame(rows, schema=_QUOTA_SCHEMA, orient="row"))


def _real_periods(time_list: dict, period_branch: list) -> list[str]:
    """The periods of ``time_list`` with steps, in order, without forecast branch periods."""
    branches = {str(b) for p, b in period_branch or () if b != p}
    return [str(p) for p, steps in (time_list or {}).items() if steps and str(p) not in branches]


def _time(spans) -> "set[tuple[int, str, int]]":
    """The base time steps ``(rank, base timeline, index)`` that the steps *spans* ``(rank, base timeline, start, stop)``
    cover, so that steps of different length compare by time; empty when a step has no place on a base timeline."""
    spans = list(spans)
    return set() if None in spans else {(rank, root, at) for rank, root, start, stop in spans for at in range(start, stop)}


def _points(upper: list, period: str, value_of: dict) -> dict:
    """``{rank: (base timeline, [(index, value), ...])}`` of U's steps of ``period`` (``upper``: :func:`_upper_steps`)
    for :func:`_plan_level`: 0 at the start of the first step, ``value_of[step]`` at the end of each step."""
    rows = [u for u in upper if u[4] == period]
    if not rows:
        return {}
    known = [(rows[0][2], 0.0)] + [(stop, value_of[step]) for _r, _root, _s, stop, _p, step in rows
                                   if step in value_of]
    return {rows[0][0]: (rows[0][1], known)}


def _hours_points(upper: list, period: str, hours_of: dict) -> "tuple[dict, float]":
    """:func:`_points` of the hours of U elapsed in ``period``, and U's total hours of it.  *hours_of* ``{(period, step):
    hours}``: what U's steps count for (``_step_weights``), as the emissions of its plan."""
    rows = [u for u in upper if u[4] == period]
    acc, value_of = 0.0, {}
    for *_, step in rows:
        acc += hours_of[period, step]
        value_of[step] = acc
    return _points(upper, period, value_of), acc


def co2_plan_quota(*, state, solve: str, complete_solve_name: str, parent: "str | None",
                   parent_complete: "str | None", parent_handoff, active_time_lists: dict,
                   complete_active_time_list: dict, period_branch: list, time_index, provider, warned: set, own_steps: dict,
                   hours_of) -> None:
    """Put ``solve_data/co2_plan_quota`` (``[group, period, value, total, realized, above, rounding]``, module docstring) for the sub-solve ``solve``:
    (*own_steps* ``{period: [steps]}``: what all its rolls realize; *hours_of*: ``_step_weights.StepWeights.hours``): a row per (group, period of the roll) with a plan, and with ``total`` true one per total (at the end of ``period``) of a
    group of a cumulative cap with a plan for every period of the solve; header-only when none.  Warns W-0650 once per (group, rolling solve)
    for the periods without a plan; raises when U's plan cannot serve the solve (:func:`_check_span`, a stochastic U without
    a realised branch)."""
    period_groups, total_groups = capped_plan_groups(provider)
    groups = period_groups | total_groups
    if not groups:
        _put(provider, [])
        return
    solve_periods = (_real_periods(complete_active_time_list, period_branch)
                     or _real_periods(active_time_lists.get(solve), period_branch))
    plan = getattr(parent_handoff, "co2_plan", None) if parent_handoff is not None else None
    allowance = getattr(parent_handoff, "co2_plan_allowance", None) if parent_handoff is not None else None
    handed = (state.solve.plan_periods_handed(parent_complete, complete_solve_name)
              if parent is not None and parent_complete is not None else frozenset())
    planned: dict[str, dict[str, dict[str, float]]] = {}
    if plan is not None and plan.height > 0:
        for g, d, t, v in plan.select(pl.col("group").cast(pl.Utf8), pl.col("period").cast(pl.Utf8),
                                      pl.col("step").cast(pl.Utf8), pl.col("value").cast(pl.Float64)).iter_rows():
            planned.setdefault(g, {}).setdefault(d, {})[t] = v
    in_plan = {d for by_d in planned.values() for d in by_d}
    unplanned = sorted(d for d in solve_periods if d in handed and d not in in_plan)
    if unplanned and plan is not None and (state.solve.stochastic_branches or {}).get(parent_complete):
        from flextool.engine.input._solve_state import FlexToolConfigError
        raise FlexToolConfigError(
            f"Solve '{parent_complete}' hands its CO2 plan for {', '.join(unplanned)} to solve "
            f"'{complete_solve_name}' (plans_to_lower_solve_periods, co2_max_nested_method cap_from_upper_level), "
            f"but has no plan for {'it' if len(unplanned) == 1 else 'them'}: a stochastic solve hands the plan of "
            f"the realised branch only. Give a branch realized: yes in the stochastic_branches of "
            f"'{parent_complete}', or remove the period from its plans_to_lower_solve_periods.")

    def has_plan(g: str, d: str) -> bool:
        return d in handed and d in planned.get(g, {})

    missing = {g: [d for d in solve_periods if not has_plan(g, d)] for g in sorted(groups)}
    missing = {g: ds for g, ds in missing.items() if ds}
    # Only a rolling solve splits a period by hours: a solve that holds its periods whole has the whole limit
    # either way, so it is not warned.
    rolling = state.solve.solve_modes.get(complete_solve_name) == "rolling_window"
    fresh = {g: ds for g, ds in missing.items()
             if rolling and ("co2_no_plan", g, complete_solve_name) not in warned}
    if fresh:
        from flextool import run_warnings
        warned.update(("co2_no_plan", g, complete_solve_name) for g in fresh)
        run_warnings.warn_grouped("W-0650", sorted(fresh), solve=complete_solve_name,
                                  details={g: f"no CO2 plan for period(s) {', '.join(ds)}"
                                           + (f" from solve '{parent_complete}'" if parent_complete else "")
                                           for g, ds in fresh.items()})
    following = sorted(g for g in groups if g not in missing or any(has_plan(g, d) for d in solve_periods))
    if not following:
        _put(provider, [])
        return
    upper = _upper_steps(parent, active_time_lists, time_index)
    _check_span(state=state, solve_periods=[d for d in solve_periods if d in in_plan],
                capped=lambda d: bool({g for g in total_groups if d in planned.get(g, {})} or limited_in(
                    getattr(state, "input_source", None), "group", "co2_max_annual", {g for g in period_groups if d in planned.get(g, {})}, [d])),
                complete_solve_name=complete_solve_name, parent_complete=parent_complete, upper=upper,
                complete_active_time_list=complete_active_time_list, time_index=time_index, warned=warned,
                stochastic=bool((state.solve.stochastic_branches or {}).get(parent_complete)))
    # The plan this sub-solve follows, in its provider (the CSV dump writes it as solve_data/co2_plan.csv).
    provider.put("solve_data/co2_plan", plan)
    if ("co2_follows", complete_solve_name) not in warned:
        warned.add(("co2_follows", complete_solve_name))
        state.logger.debug(f"CO2 limits of {', '.join(following)} in solve '{complete_solve_name}' follow the plan "
                          f"of solve '{parent_complete}'.")

    unused_per: dict[tuple[str, str], float] = {}
    before_upper: dict[tuple[str, str], float] = {}
    of_period: dict[tuple[str, str], tuple["float | None", float]] = {}   # (above, rounding)
    counted: dict[str, list[tuple[int, str, float, float]]] = {}   # per group (position, period, weight, years)
    totals: dict[str, list[tuple]] = {}   # per group (position, period, unused, carried, at_end, above, rounding)
    if allowance is not None and allowance.height > 0:
        for g, d, unused, carried, w, y, total, position, at_end, above, rounding in allowance.iter_rows():
            if total:
                totals.setdefault(g, []).append((position, d, unused, carried, at_end, above, rounding))
                continue
            of_period[(g, d)] = (above, rounding)
            before_upper[(g, d)] = carried
            if unused is not None:
                unused_per[(g, d)] = unused
            if w is not None and position is not None:
                counted.setdefault(g, []).append((position, d, w, y))

    # The horizon end of the roll in each of its periods, a forecast branch period too (its own last step: the
    # forecast's horizon end), and the latest of them per real period (α(d)).
    anchor = {str(b): str(p) for p, b in period_branch or () if b != p}
    ends: dict[str, tuple] = {}
    for d, steps in (active_time_lists.get(solve) or {}).items():
        if not steps:
            continue
        span = time_index.span(str(d), str(steps[-1].timestep), steps[-1].duration)
        if span is not None:
            ends[str(d)] = (span[0], span[3])
    latest: dict[str, tuple] = {}
    for d, at in ends.items():
        a = anchor.get(d, d)
        latest[a] = max(latest.get(a, at), at)
    first_rank = min((at[0] for at in ends.values()), default=None)
    rank_of = {u[4]: u[0] for u in upper}
    # The end of the last hour that the solve realizes, in each period of which it realizes some.
    own_ends: dict[str, tuple] = {}
    for d, steps in own_steps.items():
        spans = [span for step in steps if (span := time_index.span(d, str(step.timestep), step.duration)) is not None]
        if spans:
            own_ends[d] = max((span[0], span[3]) for span in spans)
    hours_cache: dict[str, tuple] = {}
    upper_hours = {(str(p), str(step.timestep)): hours_of(parent_complete, str(p), step)
                   for p, steps in active_time_lists[parent].items() for step in steps}

    def reached(g: str, d: str, at: "tuple | None", first_rank: "int | None" = first_rank) -> tuple[float, float]:
        """``(Pl[g,d](h), f[d](h))`` for a period d of U and the horizon end ``at`` of the roll in it (None: the roll
        has no step of d; whole before the period of rank *first_rank*, the roll's first one; module docstring)."""
        values = planned[g][d]
        if at is not None:
            if d not in hours_cache:
                hours_cache[d] = _hours_points(upper, d, upper_hours)
            hpoints, total = hours_cache[d]
            level = _plan_level(_points(upper, d, values), at, time_index)
            hours = _plan_level(hpoints, at, time_index)
            return (level or 0.0), ((hours or 0.0) / total if total > 0 else 1.0)
        if first_rank is not None and d in rank_of and rank_of[d] < first_rank:
            last = [u for u in upper if u[4] == d][-1][5]
            return values.get(last, 0.0), 1.0
        return 0.0, 0.0

    rows: list[tuple] = []
    for g in sorted(period_groups):
        for d, at in ends.items():
            a = anchor.get(d, d)
            if has_plan(g, a):
                level, share = reached(g, a, at)
                rows.append((g, d, before_upper.get((g, a), 0.0) + level + unused_per.get((g, a), 0.0) * share, False, None, *of_period.get((g, a), (None, 0.0))))
    for g in sorted(total_groups):
        for end, last, unused, carried, at_end, above, rounding in totals.get(g, ()) if g not in missing else ():
            def planned_up_to(level_of) -> tuple[float, float]:
                """``(Pl_tot, E)`` where the plan has reached ``level_of(period) = (Pl, f)``."""
                total, years_reached, years_all = carried, 0.0, 0.0
                for position, d, w, y in counted.get(g, ()):
                    if position <= end:
                        level, share = level_of(d)
                        total += w * level
                        years_reached += y * share
                        years_all += y
                share = years_reached / years_all if years_all > 0 else 1.0
                return total + unused * share, max(at_end, carried + share * (at_end - carried))

            def when_done(d: str) -> tuple[float, float]:
                level, share = reached(g, d, own_ends.get(d), max(at[0] for at in own_ends.values()))
                others = d not in own_ends and rank_of[d] > min(at[0] for at in own_ends.values())
                return (max(level, 0.0) if others else level), share

            limit, most = planned_up_to(lambda d: reached(g, d, latest.get(d)))
            if limit > most + rounding:
                planned_end, most_end = planned_up_to(when_done) if own_ends else (math.inf, most)
                limit = max(limit - max(0.0, planned_end - most_end), most)
            rows.append((g, last, limit, True, max(limit, most), above, rounding))
    _put(provider, rows)


def _check_span(*, state, solve_periods: list, capped: Callable[[str], bool], complete_solve_name: str, parent_complete: "str | None",
                upper: list, complete_active_time_list: dict, time_index, warned: set,
                stochastic: bool = False) -> None:
    """Raise once per solve when U's steps of a planned period do not cover the same hours of the same base timeline
    as the solve's complete steps of it: the plan cannot be placed on the solve's time (another timeline), the
    solve holds only part of the period (a chain of solves that splits it), or one of them holds a sample of the other's
    hours, so that the plan is for another amount of time.  The same gaps in both are fine, and so is any time in a period without a
    limit that follows the plan (*capped*: a finite ``co2_max_annual`` there, or a ``co2_max_cumulative``)."""
    if ("co2_span", complete_solve_name) in warned:
        return
    warned.add(("co2_span", complete_solve_name))
    bad, lacking = [], []
    for d in solve_periods:
        rows = [u for u in upper if u[4] == d]
        steps = complete_active_time_list.get(d) or []
        mine = _time(time_index.span(d, str(step.timestep), step.duration) for step in steps)
        theirs = _time(u[:4] for u in rows)
        if mine and mine == theirs or not capped(d):
            continue
        bad.append(d)
        if {at[:2] for at in mine} == {at[:2] for at in theirs}:    # one timeline: name the first step that one of them lacks
            for name, lacks in ((parent_complete, mine - theirs), (complete_solve_name, theirs - mine)):
                if lacks:
                    _rank, root, first = min(lacks)
                    lacking.append(f"'{name}' does not hold {time_index.step_names(root)[first]} of {d}"
                                   + (f" and {len(lacks) - 1} more of its time steps" if len(lacks) > 1 else ""))
    if bad:
        from flextool.engine.input._solve_state import FlexToolConfigError
        raise FlexToolConfigError(
            f"Solve '{parent_complete}' hands its CO2 plan for {', '.join(bad)} to solve '{complete_solve_name}' "
            "(co2_max_nested_method cap_from_upper_level), but the two solves do not cover the same hours of "
            f"{'that period' if len(bad) == 1 else 'those periods'} on the same timeline"
            f"{' (' + '; '.join(lacking) + ')' if lacking else ''}. Give both solves the same "
            "timeline and the same hours of the period (timeset_duration of their timesets; the time steps can differ in "
            "length), or set co2_max_nested_method to evenly_over_time."
            + (f" A stochastic solve plans the realised branch only: give the period a branch realized: yes in the "
               f"stochastic_branches of '{parent_complete}'." if stochastic else ""))


def limited_in(source, entity_class: str, parameter: str, names: Collection[str], periods: Sequence[str], *,
               default: bool = False, zero: bool = True) -> set[str]:
    """The entities *names* with a finite *parameter* in some of *periods* (a constant, or a period map's value; ``inf`` is no
    limit).  *default*: what holds for an entity without a value.  *zero*: whether a limit of 0 counts."""
    if not names or source is None:
        return set()
    from flextool.engine.input._param_shapes import resolve_param_shape

    resolved = resolve_param_shape(source, entity_class, parameter)
    frame = resolved.frame if resolved is not None else None
    if frame is None or frame.height == 0:
        return set(names) if default else set()
    given = frame.select(name=pl.col(resolved.entity_dim_columns[0]).cast(pl.Utf8), value=pl.col("value").cast(pl.Float64, strict=False),
                         period=pl.lit(None, pl.Utf8) if resolved.period_index_column is None
                         else pl.col(resolved.period_index_column).cast(pl.Utf8)).filter(pl.col("name").is_in(sorted(names)))
    limited = given.filter(pl.col("value").is_finite() & (pl.lit(zero) | (pl.col("value") != 0.0)) & (pl.col("period").is_null() | pl.col("period").is_in(list(periods))))
    return set(limited["name"]) | (set(names) - set(given["name"]) if default else set())


def check_co2_plan_sources(solve_cfg, provider, rp_weights, source=None) -> None:
    """Raise :class:`FlexToolConfigError` before anything solves when a solve that contains other solves lists
    periods in its ``plans_to_lower_solve_periods`` while a group capped in one of them (a finite ``co2_max_annual``
    there, or a ``co2_max_cumulative``) has ``co2_max_nested_method`` *cap_from_upper_level*, and the solve cannot plan
    CO2 for a roll: it uses representative periods (its emissions are per representative block, not per hour of the
    period) or it is a rolling solve (no single plan of the whole period).  ``source``: the run's input reader."""
    period_groups, total_groups = capped_plan_groups(provider)
    if not period_groups and not total_groups:
        return
    for upper, rows in (solve_cfg.plans_to_lower_solve_periods or {}).items():
        periods = sorted({str(p) for _k, p in rows or ()})
        if not periods or not solve_cfg.contains_solves.get(upper):
            continue
        groups = sorted(total_groups | limited_in(source, "group", "co2_max_annual", period_groups, periods))
        if not groups:
            continue
        timesets = [ts for _p, ts in solve_cfg.timesets_used_by_solves.get(upper, ()) or ()]
        if any(ts in rp_weights for ts in timesets):
            why = "uses representative periods: its emissions belong to representative blocks, not to the hours"
        elif solve_cfg.solve_modes.get(upper) == "rolling_window":
            why = "is a rolling solve: it has no one plan of the whole period"
        else:
            continue
        from flextool.engine.input._solve_state import FlexToolConfigError
        raise FlexToolConfigError(
            f"Solve '{upper}' lists {', '.join(periods)} in plans_to_lower_solve_periods, and group(s) "
            f"{', '.join(repr(g) for g in groups)} have co2_max_nested_method cap_from_upper_level, but '{upper}' "
            f"{why} of the period, so it cannot hand a CO2 plan to the solves it contains. Hand the plan from a "
            "solve without representative periods that is not rolling (one that this solve contains), or set "
            "co2_max_nested_method to evenly_over_time.")
