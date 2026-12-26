"""The log warning for a cumulative price ladder whose quantity is divided over several solves (W-0408), and the
notice that such a quantity is one total (W-0657, an upgraded database).

A quantity of ``price_ladder_cumulative`` is a total over periods: one number over all the periods that the run solves,
a number per period over the period and those before it that have no total of their own.  A solve that does not reach
all of these periods may use the part of the ones reached so far, by the years they represent, less what earlier solves
bought (``model._commodity_ladder._eq_tier_cap_cumulative``).  That is a choice FlexTool makes for the user, so the run
log says once, before the first solve, how much each solve may use at most.  A rolling or nested solve whose rolls and
instances together reach every period only paces the total over time, as ``co2_max_total`` does: no warning.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

#: How many solves the console line names per total (the debug log names them all).
_SHARES_SHOWN = 4


@dataclass(frozen=True)
class SolveReach:
    """A complete solve, all its rolls and instances together: the periods it holds, in order; those in which its
    purchases count; and per period of the run the part of its hours that this solve and the ones before it reach."""

    solve: str
    holds: tuple[str, ...]
    buys_in: frozenset[str]
    reached: dict[str, float]


def solve_reaches(all_solves: Sequence[str], complete_solve: Mapping[str, str],
                  windows: Mapping[str, Mapping[str, Sequence[Any]]],
                  realized: Mapping[str, Mapping[str, float]]) -> list[SolveReach]:
    """One :class:`SolveReach` per complete solve, in run order.  *windows* ``{sub-solve: {period: steps}}``, look-ahead
    included, before the stochastic pass names the periods by forecast; *realized* ``{sub-solve: {period: hours}}``
    (``_realized_overlap.realized_period_hours`` per sub-solve)."""
    total: dict[str, float] = {}
    before: dict[str, dict[str, float]] = {}
    after: dict[str, dict[str, float]] = {}
    own: dict[str, dict[str, float]] = {}
    held: dict[str, dict[str, dict[str, float]]] = {}
    for solve in all_solves:
        cs = complete_solve.get(solve, solve)
        before.setdefault(cs, dict(total))
        for period, steps in windows.get(solve, {}).items():
            held.setdefault(cs, {}).setdefault(str(period), {}).update((s.timestep, float(s.duration)) for s in steps)
        for period, hours in realized.get(solve, {}).items():
            total[period] = total.get(period, 0.0) + hours
            of_solve = own.setdefault(cs, {})
            of_solve[period] = of_solve.get(period, 0.0) + hours
        after[cs] = dict(total)
    out = []
    for cs, done in after.items():
        reached = {period: done.get(period, 0.0) / hours for period, hours in total.items() if hours > 0.0}
        buys_in = set()
        for period, steps in held.get(cs, {}).items():
            hours, mine = total.get(period, 0.0), own.get(cs, {}).get(period, 0.0)
            if hours > 0.0 and mine > 0.0:
                # The hours of a period that several solves realize are shared by hours, look-ahead included.
                reached[period] = min((before[cs].get(period, 0.0) + sum(steps.values())) / hours, 1.0)
                buys_in.add(period)
            else:
                if hours <= 0.0 or before[cs].get(period, 0.0) < hours:
                    buys_in.add(period)
                reached[period] = 1.0
        out.append(SolveReach(cs, tuple(held.get(cs, ())), frozenset(buys_in), reached))
    return out


def _limited_tiers(provider) -> pl.DataFrame | None:
    """``[commodity, period, tier]`` of the finite quantities, in the order of the ladders' own maps, of the commodities
    bought on a cumulative ladder (``price_method`` *price_ladder_cumulative*, a node); None without one."""
    from flextool.engine.model._commodity_ladder import _INF_SENTINEL

    keys = ("solve_data/commodity_with_ladder_cumulative", "input/commodity_ladder_cumulative", "input/commodity__node")
    if provider is None or not all(provider.has(key) for key in keys):
        return None
    on_ladder, ladder, nodes = (provider.get(key) for key in keys)
    limited = (ladder.filter(pl.col("quantity").cast(pl.Float64) < _INF_SENTINEL)
               .join(on_ladder.select("commodity"), on="commodity", how="semi", maintain_order="left")
               .join(nodes.select("commodity"), on="commodity", how="semi", maintain_order="left"))
    return limited.select("commodity", "period", "tier") if limited.height else None


def _percent(share: float) -> str:
    return f"{100.0 * share:.1f}".removesuffix(".0") + " %"


def _divided_totals(tiers: pl.DataFrame, listed: "list[str]", years: "dict[str, float]",
                    reaches: "list[SolveReach]") -> "list[tuple[str, list[tuple[str, float]]]]":
    """``[(total, [(solve, share)])]`` of one commodity: per total that at least one solve cannot use in full, the part
    that each solve buying under it may use at most.  *tiers* ``[period, tier]`` of the finite quantities; *listed*: the
    periods of the ladder's own map."""
    from flextool.engine.preprocess._ladder_periods import period_order

    order = period_order(list(years), [r.holds for r in reaches], listed)
    out: list[tuple[str, list[tuple[str, float]]]] = []
    for (_tier,), rows in tiers.group_by("tier", maintain_order=True):
        ends = {order[-1] if p is None else p for p in rows["period"].to_list()} & set(order)
        start = 0
        for k in sorted(order.index(p) for p in ends):
            stretch, start = [p for p in order[start:k + 1] if years[p] > 0.0], k + 1
            length = sum(years[p] for p in stretch)
            shares = [(r.solve, sum(years[p] * r.reached.get(p, 0.0) for p in stretch) / length)
                      for r in reaches if r.buys_in.intersection(stretch)]
            total = ("" if rows["period"][0] is None else f"of the total of {order[k]}: ", shares)
            if total not in out and any(share < 1.0 - 1e-9 for _solve, share in shares):
                out.append(total)
    return out


def report_divided_quantities(reaches: "list[SolveReach]", run_calendar: pl.DataFrame,
                              years_represented: Mapping[str, Iterable[tuple[str, float]]], provider) -> None:
    """For the commodities on a cumulative ladder: the notice of the changed meaning (one quantity for the whole run),
    and the warning W-0408 (log only) when a quantity is divided over the solves.  *reaches*: :func:`solve_reaches`;
    *run_calendar*: ``_run_calendar.build_run_calendar``; *years_represented* ``{solve: [(period, years)]}`` names a
    period that two solves give different years (the shares use the run calendar's, the first solve's)."""
    from flextool.engine.preprocess.params._run_calendar import run_calendar_from_frame

    calendar = run_calendar_from_frame(run_calendar)
    if calendar is None or (limited := _limited_tiers(provider)) is None:
        return
    years = dict(calendar.years_represented)
    one_quantity = sorted(set(limited.filter(pl.col("period").is_null())["commodity"].to_list()))
    if one_quantity and list(years.values()) != [1.0]:
        # One period of one year kept its results.
        from flextool.engine import _behaviour_changes

        _behaviour_changes.notice("cumulative_ladder_one_total", "commodities", one_quantity)
    ladder = provider.get("input/commodity_ladder_cumulative")
    # {the console text: {commodity: the debug text}}
    lines: dict[str, dict[str, str]] = {}
    for (commodity,), tiers in limited.group_by("commodity", maintain_order=True):
        listed = ladder.filter((pl.col("commodity") == commodity) & pl.col("period").is_not_null())["period"]
        divided = _divided_totals(tiers, listed.unique(maintain_order=True).to_list(), years, reaches)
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
