"""The log warning for a cumulative price ladder whose one quantity is shared over several solves (W-0408), and the
notice that such a quantity is one total (W-0657, an upgraded database).

A tier of ``price_ladder_cumulative`` with one quantity is one total over all the periods that the run solves.  A
solve that does not hold all of them may use the part of the periods reached so far, by the years they represent, less
what earlier solves bought (``model._commodity_ladder._eq_tier_cap_cumulative``).  That is a choice FlexTool makes for
the user, so the run log names it once, before the first solve.  A rolling or nested solve whose rolls and instances
together hold every period only paces the total over time, as ``co2_max_total`` does: no warning.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import polars as pl

from flextool.engine.solve._co2_total_scope import Instance

#: How many periods the console line names (the debug log names them all).
_SHARES_SHOWN = 4


def _one_quantity_commodities(provider) -> list[str]:
    """The commodities bought on a cumulative ladder with one quantity for a limited tier: ``price_method``
    *price_ladder_cumulative*, a node, a finite quantity without a period."""
    from flextool.engine.model._commodity_ladder import _INF_SENTINEL

    keys = ("solve_data/commodity_with_ladder_cumulative", "input/commodity_ladder_cumulative", "input/commodity__node")
    if provider is None or not all(provider.has(key) for key in keys):
        return []
    on_ladder, ladder, nodes = (provider.get(key) for key in keys)
    limited = ladder.filter(pl.col("period").is_null() & (pl.col("quantity").cast(pl.Float64) < _INF_SENTINEL))
    return sorted(set(limited["commodity"].to_list()) & set(on_ladder["commodity"].to_list())
                  & set(nodes["commodity"].to_list()))


def _percent(share: float) -> str:
    return f"{100.0 * share:.1f}".removesuffix(".0") + " %"


def report_one_quantity_ladders(views: Mapping[Instance, set[str]], run_calendar: pl.DataFrame,
                                years_represented: Mapping[str, Iterable[tuple[str, float]]], provider) -> None:
    """For the commodities on a cumulative ladder with one quantity: the notice of the changed meaning, and the warning
    W-0408 (log only) when a solve of the run does not hold every period of it.  *views*: the periods each solve
    instance sees (``_co2_total_scope.solve_period_views``; the instances of one solve are counted together);
    *run_calendar*: ``_run_calendar.build_run_calendar``; *years_represented* ``{solve: [(period, years)]}`` names a
    period that two solves give different years (the share uses the run calendar's, the first solve's)."""
    from flextool.engine.preprocess.params._run_calendar import run_calendar_from_frame

    calendar = run_calendar_from_frame(run_calendar)
    if calendar is None or not (commodities := _one_quantity_commodities(provider)):
        return
    if list(calendar.years_represented.values()) != [1.0]:
        # One period of one year kept its results.
        from flextool.engine import _behaviour_changes

        _behaviour_changes.notice("cumulative_ladder_one_total", "commodities", commodities)
    years = {p: y for p, y in calendar.years_represented.items() if y > 0.0}
    held: dict[str, set[str]] = {}
    for (solve, _parent), periods in views.items():
        held.setdefault(solve, set()).update(periods)
    short = [solve for solve, periods in held.items() if set(years) - periods]
    if not short:
        return
    from flextool import run_warnings

    total = sum(years.values())
    shares = [f"{p} {_percent(y / total)}" for p, y in years.items()]
    shown = ", ".join(shares[:_SHARES_SHOWN]) + (", …" if len(shares) > _SHARES_SHOWN else "")
    detail = (f"{', '.join(shares)}; solves without all of these periods: {', '.join(short)}")
    for period in years:
        given: dict[float, str] = {}
        for solve, rows in years_represented.items():
            for p, y in rows or ():
                if str(p) == period:
                    given.setdefault(float(y), solve)
        if len(given) > 1:
            detail += (f"; {period} represents " + ", ".join(f"{y:g} years in solve {s}" for y, s in given.items())
                       + f" (the shares use {years[period]:g})")
    run_warnings.warn_grouped("W-0408", commodities, details=dict.fromkeys(commodities, detail), shares=shown)
