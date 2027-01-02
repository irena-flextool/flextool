"""The log warning for a limit over the periods of the run that is divided over several solves (W-0408): the quantity of a
cumulative price ladder and the CO2 cap ``co2_max_cumulative``.  And the notice that a ladder's quantity is one total (W-0657,
an upgraded database), and the warning when the run ends above the CO2 cap (W-0655).

Such a limit is a total over periods: one number over all the periods that the run solves, a total per period over the
period and those before it that have no total of their own.  A solve that does not reach
all of these periods may use the part of the ones reached so far, by the years they represent, less what earlier solves
used (``model._run_totals``).  That is a choice FlexTool makes for the user, so the run
log says once, before the first solve, how much each solve may use at most: the largest part that one of its rolls and
instances gets, by the numbers the rows themselves take (``_period_reach.share_reached``,
``_total_periods.stretch_shares``).  A rolling or nested solve that reaches every period in its last roll only paces the
total over time: no warning.  Nor does a solve count that takes its CO2 limit from the plan of the solve that contains it.
"""
from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from flextool.engine.input._period_order import period_order
from flextool.engine.preprocess._total_periods import co2_totals_given, listed_periods, stretch_shares
from flextool.engine.preprocess._period_reach import PeriodHours, share_reached

_ON_LADDER = "solve_data/commodity_with_ladder_{}"

#: How many solves the console line names per total (the debug log names them all).
_SHARES_SHOWN = 4


def has_total_over_the_run(provider) -> bool:
    """Whether the run has a limit over its periods: a commodity with ``price_method`` *price_ladder_cumulative* or a group
    of :func:`co2_capped_groups` (also when there is no *provider* to tell)."""
    on_ladder = _ON_LADDER.format("cumulative")
    if provider is None or (provider.has(on_ladder) and provider.get(on_ladder).height > 0):
        return True
    return bool(co2_capped_groups(provider))


def co2_capped_groups(provider, kind: str = "cumulative") -> list[str]:
    """The groups whose ``co2_method`` caps the cumulative emissions (*kind*; *annual*: those of a period) and that hold a node of a
    commodity with CO2: those that can have a ``co2_max_<kind>`` row (``flex_data._load_co2`` also needs an emitter)."""
    from flextool.engine.preprocess.emit._mid_sets import derive_commodity_node_co2

    keys = (f"solve_data/group_co2_max_{kind}", "input/group__node")
    if not all(provider.has(key) and provider.get(key).height > 0 for key in keys):
        return []
    capped, members = (provider.get(key) for key in keys)
    members = members.join(derive_commodity_node_co2(Path("input"), provider=provider), on="node", how="semi")
    return sorted(capped.join(members, on="group", how="semi")["group"].cast(pl.Utf8).unique())


def _limited_groups(provider) -> dict[str, tuple[pl.DataFrame, list[str]]]:
    """``{group: ([period, tier, total] of its finite totals, the periods of its own map)}`` of :func:`co2_capped_groups`; a
    null period for one number, the tier empty (the form of a ladder's totals)."""
    given = co2_totals_given(provider)
    out = {}
    for group in co2_capped_groups(provider):
        totals = given.get(group, {})
        finite = [(period, "", total) for period, total in totals.items() if math.isfinite(total)]
        if finite:
            out[group] = (pl.DataFrame(finite, schema={"period": pl.Utf8, "tier": pl.Utf8, "total": pl.Float64}, orient="row"),
                          [period for period in totals if period is not None])
    return out


@dataclass(frozen=True)
class SubSolveReach:
    """A sub-solve, by the name of its complete solve: per period of the run the part reached, and the periods in which
    its amounts count (``_period_reach.share_reached``)."""

    name: str
    solve: str
    counts: frozenset[str]
    reached: dict[str, float]


def _sub_solve_reaches(period_hours: Mapping[str, Mapping[str, PeriodHours]],
                       complete_solve: Mapping[str, str]) -> list[SubSolveReach]:
    """One :class:`SubSolveReach` per sub-solve, in run order (*period_hours*: ``_realized_overlap.period_hours``)."""
    out = []
    for solve, rows in period_hours.items():
        shares = {period: share_reached(hours) for period, hours in rows.items()}
        out.append(SubSolveReach(solve, complete_solve.get(solve, solve),
                                 frozenset(p for p, (_reached, weight) in shares.items() if weight > 0.0),
                                 {p: reached for p, (reached, _weight) in shares.items()}))
    return out


def limited_tiers(provider, kind: str = "cumulative") -> pl.DataFrame | None:
    """``[commodity, period, tier, total]`` of the finite quantities, in the order of the ladders' own maps, of the commodities
    bought on a ladder (``price_method`` *price_ladder_<kind>*, a node); None without one."""
    from flextool.engine.model._commodity_ladder import _INF_SENTINEL

    keys = (_ON_LADDER.format(kind), f"input/commodity_ladder_{kind}", "input/commodity__node")
    if provider is None or not all(provider.has(key) for key in keys):
        return None
    on_ladder, ladder, nodes = (provider.get(key) for key in keys)
    limited = (ladder.filter(pl.col("quantity").cast(pl.Float64) < _INF_SENTINEL)
               .join(on_ladder.select("commodity"), on="commodity", how="semi", maintain_order="left")
               .join(nodes.select("commodity"), on="commodity", how="semi", maintain_order="left"))
    return limited.select("commodity", "period", "tier", total=pl.col("quantity").cast(pl.Float64)) if limited.height else None


def _percent(share: float) -> str:
    return f"{100.0 * share:.1f}".removesuffix(".0") + " %"


def _divided_totals(tiers: pl.DataFrame, order: "list[str]", years: "dict[str, float]",
                    reaches: "list[SubSolveReach]") -> "list[tuple[str, list[tuple[str, float]]]]":
    """``[(total, [(solve, share)])]`` of one commodity or group: per total that at least one solve cannot use in full, the
    part that each solve using it may use at most, the largest of its rolls.  A total that follows another one gets the
    part of what it adds: that is what the row allows, whatever the two totals are; one that adds nothing (a total of 0) divides
    nothing.  *tiers* ``[period, tier, total]`` of the finite totals (a null period: one number for the whole run); *order*: the
    periods of the run in the order of time."""
    out: list[tuple[str, list[tuple[str, float]]]] = []
    for (_tier,), rows in tiers.group_by("tier", maintain_order=True):
        one_number = rows["period"][0] is None
        ends = [len(order) - 1] if one_number else sorted(order.index(p) for p in set(rows["period"]) & set(order))
        amounts = dict(rows.select("period", "total").iter_rows())
        upto = [amounts[None if one_number else order[k]] for k in ends]
        parts = [(r, stretch_shares(ends, order, years, r.reached)) for r in reaches]
        for j, k in enumerate(ends):
            if upto[j] == (upto[j - 1] if j else 0.0):
                continue
            stretch = {p for p in order[(ends[j - 1] + 1 if j else 0):k + 1] if years[p] > 0.0}
            shares: dict[str, float] = {}
            for r, part in parts:
                if r.counts & stretch:
                    shares[r.solve] = max(part[j], shares.get(r.solve, 0.0))
            name = ("" if one_number else f"of the total of {order[k]}: " if j == 0
                    else f"of what the total of {order[k]} adds to that of {order[ends[j - 1]]}: ")
            total = (name, list(shares.items()))
            if total not in out and any(share < 1.0 - 1e-9 for share in shares.values()):
                out.append(total)
    return out


def _different_years(years: Mapping[str, float], years_represented: Mapping[str, Iterable[tuple[str, float]]]) -> str:
    """The periods that two solves give different years, for the debug log; the shares use *years*."""
    out = ""
    for period in years:
        given: dict[float, str] = {}
        for solve, rows in years_represented.items():
            for p, y in rows or ():
                if str(p) == period:
                    given.setdefault(float(y), solve)
        if len(given) > 1:
            out += (f"; {period} represents " + ", ".join(f"{y:g} years in solve {s}" for y, s in given.items())
                    + f" (the shares use {years[period]:g})")
    return out


def report_divided_totals(period_hours: Mapping[str, Mapping[str, PeriodHours]], complete_solve: Mapping[str, str],
                          solves: Sequence[Sequence[str]], run_calendar: pl.DataFrame,
                          years_represented: Mapping[str, Iterable[tuple[str, float]]], provider,
                          follows_plan: Collection[str] = ()) -> None:
    """The warning W-0408 (log only) for the cumulative ladders and the cumulative CO2 caps that are divided over the solves, and
    for the ladders the notice of the changed meaning (one quantity for the whole run).  *period_hours*:
    ``_realized_overlap.period_hours``; *solves*: the periods of each complete solve, in its order; *run_calendar*:
    ``_run_calendar.build_run_calendar``; *years_represented* ``{solve: [(period, years)]}`` names a period that two
    solves give different years (the shares use the run calendar's, the first solve's); *follows_plan*: the sub-solves whose
    containing solve hands them its plan for every period they hold (a group with ``co2_max_nested_method``
    *cap_from_upper_level* takes its limit from there)."""
    from flextool.engine.preprocess.flex_data._handoff_co2 import plan_groups
    from flextool.engine.preprocess.params._run_calendar import run_calendar_from_frame

    calendar = run_calendar_from_frame(run_calendar)
    if calendar is None or provider is None or not period_hours:
        return
    # A period that rolling_duration cuts off is in the calendar, but nobody solves it.
    held = {period for periods in solves for period in periods}
    years = {period: y for period, y in calendar.years_represented.items() if period in held}
    reaches = _sub_solve_reaches(period_hours, complete_solve)
    own_limit = [r for r in reaches if r.name not in follows_plan]
    # (what is divided, whose, its totals, the periods in the order of time, the sub-solves that share it)
    limits: list[tuple[str, str, pl.DataFrame, list[str], list[SubSolveReach]]] = []
    if (limited := limited_tiers(provider)) is not None:
        one_quantity = sorted(set(limited.filter(pl.col("period").is_null())["commodity"].to_list()))
        if one_quantity and list(years.values()) != [1.0]:
            # One period of one year kept its results.
            from flextool.engine import _behaviour_changes

            _behaviour_changes.notice("cumulative_ladder_one_total", "commodities", one_quantity)
        limits += [("price_ladder_cumulative quantity", commodity, tiers,
                    period_order(list(years), solves, listed_periods(provider, commodity)), reaches)
                   for (commodity,), tiers in limited.group_by("commodity", maintain_order=True)]
    limits += [("co2_max_cumulative", group, totals, period_order(list(years), solves, listed),
                own_limit if group in plan_groups(provider) else reaches)
               for group, (totals, listed) in _limited_groups(provider).items()]
    # {(what, the console text): {commodity or group: the debug text}}
    lines: dict[tuple[str, str], dict[str, str]] = {}
    for what, name, totals, order, sharing in limits:
        if divided := _divided_totals(totals, order, years, sharing):
            shown, every = (
                "; ".join(total + ", ".join(f"{solve} {_percent(share)}" for solve, share in shares[:limit])
                          + (", …" if limit is not None and len(shares) > limit else "")
                          for total, shares in divided)
                for limit in (_SHARES_SHOWN, None))
            lines.setdefault((what, shown), {})[name] = every
    if not lines:
        return
    from flextool import run_warnings

    different = _different_years(years, years_represented)
    for (what, shown), details in lines.items():
        run_warnings.warn_grouped("W-0408", sorted(details), what=what, shares=shown,
                                  details={name: every + different for name, every in details.items()})


def report_exceeded_totals(emitted: "pl.DataFrame | None", rounding: "pl.DataFrame | None", solves: Sequence[Sequence[str]],
                           run_calendar: pl.DataFrame, provider, source) -> None:
    """The warning W-0655 after the last solve, for a group without a compliance fee that is above a ``co2_max_cumulative``.  Each
    solve keeps to what is left of the cap, so this is for a cap for net removal whose last part nobody solved, and for
    emissions given from outside the run.  *emitted*, *rounding*: the running totals ``co2`` and ``co2_rounding``
    (``_realized_timeline.TOTALS``); *source*: the input reader; the other arguments: :func:`report_divided_totals`."""
    from flextool import run_warnings
    from flextool.engine.input._param_shapes import resolve_ladder_param
    from flextool.engine.preprocess.params._run_calendar import run_calendar_from_frame

    calendar = run_calendar_from_frame(run_calendar)
    if calendar is None or provider is None or emitted is None:
        return
    held = {period for periods in solves for period in periods}
    fee, ladders = resolve_ladder_param(source, "group", "fee_above_co2_max_cumulative") if source is not None else (None, ())
    priced = {g for of in (fee, *ladders) if of is not None and of.frame is not None for g in of.frame[of.entity_dim_columns[0]].cast(pl.Utf8)}
    tonnes, left_open = ({} if frame is None else
                         {(g, d): value for g, d, value in frame.select(pl.col("group", "period").cast(pl.Utf8), "represented").iter_rows()}
                         for frame in (emitted, rounding))
    for group, (totals, listed) in _limited_groups(provider).items():
        order = period_order([period for period in calendar.years_represented if period in held], solves, listed)
        for period, _tier, limit in totals.iter_rows():
            last = period or order[-1]
            if group in priced or last not in order:
                continue
            used, off = (sum(of.get((group, p)) or 0.0 for p in order[:order.index(last) + 1]) for of in (tonnes, left_open))
            # The rows of the cap are looser by the rounding of the solvers (core._co2.co2_cumulative_limits).  Below an upper solve
            # that of its plan comes on top, and the last solve adds its own: ten times is still 1e-6 of the gross tonnes.
            if used - limit > 10.0 * off:
                run_warnings.warn_grouped("W-0655", [group], tonnes=_tonnes(used), period=last, limit=_tonnes(limit))


def _tonnes(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000.0 else f"{value:.4g}"
