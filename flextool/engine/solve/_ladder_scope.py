"""The log warning for a cumulative price ladder whose quantity is divided over several solves (W-0408), and the
notice that such a quantity is one total (W-0657, an upgraded database).

A quantity of ``price_ladder_cumulative`` is a total over periods: one number over all the periods that the run solves,
a number per period over the period and those before it that have no total of their own.  A solve that does not reach
all of these periods may use the part of the ones reached so far, by the years they represent, less what earlier solves
bought (``model._commodity_ladder._eq_tier_cap_cumulative``).  That is a choice FlexTool makes for the user, so the run
log says once, before the first solve, how much each solve may use at most: the largest part that one of its rolls and
instances gets, by the numbers the rows themselves take (``_period_reach.share_reached``,
``_ladder_periods.stretch_shares``).  A rolling or nested solve that reaches every period in its last roll only paces the
total over time, as ``co2_max_total`` does: no warning.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import polars as pl

from flextool.engine.preprocess._ladder_periods import listed_periods, period_order, stretch_shares
from flextool.engine.preprocess._period_reach import PeriodHours, share_reached

_ON_LADDER = "solve_data/commodity_with_ladder_cumulative"

#: How many solves the console line names per total (the debug log names them all).
_SHARES_SHOWN = 4


def buys_on_cumulative_ladder(provider) -> bool:
    """Whether a commodity has ``price_method`` *price_ladder_cumulative* (also when there is no *provider* to tell)."""
    return provider is None or (provider.has(_ON_LADDER) and provider.get(_ON_LADDER).height > 0)


@dataclass(frozen=True)
class SubSolveReach:
    """A sub-solve, by the name of its complete solve: per period of the run the part reached, and the periods in which
    its purchases count (``_period_reach.share_reached``)."""

    solve: str
    counts: frozenset[str]
    reached: dict[str, float]


def _sub_solve_reaches(period_hours: Mapping[str, Mapping[str, PeriodHours]],
                       complete_solve: Mapping[str, str]) -> list[SubSolveReach]:
    """One :class:`SubSolveReach` per sub-solve, in run order (*period_hours*: ``_realized_overlap.period_hours``)."""
    out = []
    for solve, rows in period_hours.items():
        shares = {period: share_reached(hours) for period, hours in rows.items()}
        out.append(SubSolveReach(complete_solve.get(solve, solve),
                                 frozenset(p for p, (_reached, weight) in shares.items() if weight > 0.0),
                                 {p: reached for p, (reached, _weight) in shares.items()}))
    return out


def _limited_tiers(provider) -> pl.DataFrame | None:
    """``[commodity, period, tier]`` of the finite quantities, in the order of the ladders' own maps, of the commodities
    bought on a cumulative ladder (``price_method`` *price_ladder_cumulative*, a node); None without one."""
    from flextool.engine.model._commodity_ladder import _INF_SENTINEL

    keys = (_ON_LADDER, "input/commodity_ladder_cumulative", "input/commodity__node")
    if provider is None or not all(provider.has(key) for key in keys):
        return None
    on_ladder, ladder, nodes = (provider.get(key) for key in keys)
    limited = (ladder.filter(pl.col("quantity").cast(pl.Float64) < _INF_SENTINEL)
               .join(on_ladder.select("commodity"), on="commodity", how="semi", maintain_order="left")
               .join(nodes.select("commodity"), on="commodity", how="semi", maintain_order="left"))
    return limited.select("commodity", "period", "tier") if limited.height else None


def _percent(share: float) -> str:
    return f"{100.0 * share:.1f}".removesuffix(".0") + " %"


def _divided_totals(tiers: pl.DataFrame, order: "list[str]", years: "dict[str, float]",
                    reaches: "list[SubSolveReach]") -> "list[tuple[str, list[tuple[str, float]]]]":
    """``[(total, [(solve, share)])]`` of one commodity: per total that at least one solve cannot use in full, the part
    that each solve buying under it may use at most, the largest of its rolls.  A total that follows another one gets the
    part of what it adds: that is what the row allows, whatever the two quantities are.  *tiers* ``[period, tier]`` of
    the finite quantities; *order*: the periods of the run in the order of the ladder."""
    out: list[tuple[str, list[tuple[str, float]]]] = []
    for (_tier,), rows in tiers.group_by("tier", maintain_order=True):
        one_number = rows["period"][0] is None
        ends = [len(order) - 1] if one_number else sorted(order.index(p) for p in set(rows["period"]) & set(order))
        parts = [(r, stretch_shares(ends, order, years, r.reached)) for r in reaches]
        for j, k in enumerate(ends):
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


def report_divided_quantities(period_hours: Mapping[str, Mapping[str, PeriodHours]], complete_solve: Mapping[str, str],
                              solves: Sequence[Sequence[str]], run_calendar: pl.DataFrame,
                              years_represented: Mapping[str, Iterable[tuple[str, float]]], provider) -> None:
    """For the commodities on a cumulative ladder: the notice of the changed meaning (one quantity for the whole run),
    and the warning W-0408 (log only) when a quantity is divided over the solves.  *period_hours*:
    ``_realized_overlap.period_hours``; *solves*: the periods of each complete solve, in its order; *run_calendar*:
    ``_run_calendar.build_run_calendar``; *years_represented* ``{solve: [(period, years)]}`` names a period that two
    solves give different years (the shares use the run calendar's, the first solve's)."""
    from flextool.engine.preprocess.params._run_calendar import run_calendar_from_frame

    calendar = run_calendar_from_frame(run_calendar)
    if calendar is None or (limited := _limited_tiers(provider)) is None:
        return
    # A period that rolling_duration cuts off is in the calendar, but nobody solves it.
    held = {period for periods in solves for period in periods}
    years = {period: y for period, y in calendar.years_represented.items() if period in held}
    one_quantity = sorted(set(limited.filter(pl.col("period").is_null())["commodity"].to_list()))
    if one_quantity and list(years.values()) != [1.0]:
        # One period of one year kept its results.
        from flextool.engine import _behaviour_changes

        _behaviour_changes.notice("cumulative_ladder_one_total", "commodities", one_quantity)
    # {the console text: {commodity: the debug text}}
    lines: dict[str, dict[str, str]] = {}
    reaches = _sub_solve_reaches(period_hours, complete_solve)
    for (commodity,), tiers in limited.group_by("commodity", maintain_order=True):
        order = period_order(list(years), solves, listed_periods(provider, commodity))
        divided = _divided_totals(tiers, order, years, reaches)
        if divided:
            shown, every = (
                "; ".join(total + ", ".join(f"{solve} {_percent(share)}" for solve, share in shares[:limit])
                          + (", …" if limit is not None and len(shares) > limit else "")
                          for total, shares in divided)
                for limit in (_SHARES_SHOWN, None))
            lines.setdefault(shown, {})[commodity] = every
    if not lines:
        return
    from flextool import run_warnings

    different = ""
    for period in years:
        given: dict[float, str] = {}
        for solve, rows in years_represented.items():
            for p, y in rows or ():
                if str(p) == period:
                    given.setdefault(float(y), solve)
        if len(given) > 1:
            different += (f"; {period} represents " + ", ".join(f"{y:g} years in solve {s}" for y, s in given.items())
                          + f" (the shares use {years[period]:g})")
    for shown, details in lines.items():
        run_warnings.warn_grouped("W-0408", sorted(details), shares=shown,
                                  details={c: every + different for c, every in details.items()})
