"""The periods of the run as a cumulative price ladder counts them (``model._commodity_ladder``): how much of each one
the solves have reached so far, what a MWh of this solve's own steps counts for, and in which order they come.

A solve's purchase counts for the time it stands for.  Hours that an earlier solve realized have their purchase in the
running total (``handoff/cumulative_commodity``, with the weight of the solve that realized them), so what a solve plans
there again, without realizing it, must not count a second time (:func:`run_periods_reached`, ``weight``)."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import polars as pl

from flextool.engine.preprocess import _provider_keys as K
from flextool.engine.preprocess._co2_carry import _fan_members, _hours_share_reached, _share_reached

#: Hours below which a period counts as finished (rounding of the sums).
_HOURS_TOL = 1e-6


def solve_periods(provider) -> list[list[str]]:
    """The periods of each complete solve of the run, in the order of the solve (``solve_data/run_period_hours``)."""
    if provider is None or not provider.has(K.SOLVE_DATA_RUN_PERIOD_HOURS):
        return []
    out: dict[str, list[str]] = {}
    for solve, period in provider.get(K.SOLVE_DATA_RUN_PERIOD_HOURS).select("solve", "period").iter_rows():
        out.setdefault(solve, []).append(period)
    return list(out.values())


def listed_periods(provider, commodity: str) -> list[str]:
    """The periods of the cumulative ladder of *commodity* in the order of its own map (the provider frame keeps it, the
    database reader sorts its rows); none for a ladder without periods."""
    ladder = provider.get("input/commodity_ladder_cumulative")
    periods = ladder.filter((pl.col("commodity") == commodity) & pl.col("period").is_not_null())["period"]
    return periods.unique(maintain_order=True).to_list()


def period_order(run: Sequence[str], solves: Iterable[Sequence[str]], ladder: Sequence[str] = ()) -> list[str]:
    """The periods *run* in the order of time, as far as the input tells it: the order inside each solve of *solves*;
    where that does not tell, the order of *ladder* (the periods of a ladder's own map); last, the order of the run
    (*run*: the periods as the solves of the run meet them).  Solves that contradict each other tell nothing."""
    earlier: dict[str, set[str]] = {p: set() for p in run}
    for periods in solves:
        own = [p for p in dict.fromkeys(periods) if p in earlier]
        for before, after in zip(own, own[1:]):
            earlier[after].add(before)
    listed = {p: k for k, p in enumerate(ladder)}
    rank = {p: (listed.get(p, len(listed)), k) for k, p in enumerate(earlier)}
    out: list[str] = []
    left = sorted(earlier, key=rank.__getitem__)
    while left:
        waiting = set(left)
        out.append(next((p for p in left if not earlier[p] & waiting), left[0]))
        left.remove(out[-1])
    return out


def _realized_hours(provider) -> dict[str, float]:
    """``{period: hours}`` that the solves of the run have realized before this one (``handoff/cum_sim_hours``)."""
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    frame = read_handoff_frame(provider, K.HANDOFF_CUM_SIM_HOURS)
    if frame is None or frame.height == 0:
        return {}
    return {str(p): float(h) for p, h in frame.select("period", "p_ladder_cum_sim_hours").iter_rows()}


def _own_hours(provider, period: str) -> tuple[float, float, float]:
    """``(complete, left, window)``: the hours of *period* in the complete solve, those from this sub-solve's first step
    of it on, and those this sub-solve holds.  Of a stochastic fan's forecasts, the longest (with the period's own
    steps before the reveal)."""
    pairs = provider.get("solve_data/period__branch")
    branches = {str(b) for p, b in pairs.iter_rows() if str(p) == period} if pairs is not None else set()
    steps = provider.get("solve_data/steps_in_use").with_columns(pl.col("period", "step").cast(pl.Utf8))
    steps = steps.filter(pl.col("period").is_in([period, *branches])).with_columns(
        hours=pl.col("step_duration").cast(pl.Float64))
    by_branch = dict(steps.group_by("period").agg(pl.col("hours").sum()).iter_rows())
    window = by_branch.pop(period, 0.0) + max(by_branch.values(), default=0.0)
    held = set(steps["step"].to_list())
    complete = [(str(t), float(h)) for p, t, h in provider.get("solve_data/steps_complete_solve").iter_rows()
                if str(p) == period]
    first = next((k for k, (t, _h) in enumerate(complete) if t in held), len(complete))
    return sum(h for _t, h in complete), sum(h for _t, h in complete[first:]), window


def run_periods_reached(sd: Path, *, provider: "object | None") -> "pl.DataFrame | None":
    """``[d, years, reached, weight]``: every period that the solves of the run hold (the run calendar), in run order.

    * ``years``: the years it represents (of the first solve that holds it, ``_run_calendar``).
    * ``reached``: the part of its hours that this solve and the earlier ones have reached: 1 for a finished period, 0
      for one that no solve has reached yet, whether or not this solve holds it.  A stochastic period counts once.
    * ``weight``: what a MWh of this solve's steps of the period counts for, relative to the years it stands for in the
      solve (``years_represented / period_share``).  1, but for a period that this solve does not realize and that
      earlier solves realized hours of: its steps then stand for the hours that are still to be realized, so 0 when
      there are none.

    None without a run calendar (a load outside a run)."""
    from flextool.engine.preprocess.params._run_calendar import read_run_calendar

    calendar = read_run_calendar(provider)
    if calendar is None:
        return None
    fdk = _hours_share_reached(provider)
    reached: dict[str, float] = {}
    if fdk is not None:
        _members, first_member = _fan_members(sd.parent, provider)
        reached = dict(_share_reached(fdk, None, first_member, provider).iter_rows())
    in_run: dict[str, float] = {}
    realizes: set[str] = set()
    if provider.has(K.SOLVE_DATA_RUN_PERIOD_HOURS):
        for period, hours, own in provider.get(K.SOLVE_DATA_RUN_PERIOD_HOURS).select("period", "hours", "own").iter_rows():
            in_run[period] = in_run.get(period, 0.0) + hours
            if own and hours > 0.0:
                realizes.add(period)
    done = _realized_hours(provider)
    held = {str(p) for p in provider.get("solve_data/period_in_use_set").to_series().to_list()}
    rows = []
    for period in calendar.years:
        total, before = in_run.get(period, 0.0), done.get(period, 0.0)
        share, weight = min(reached.get(period) or 0.0, 1.0), 1.0
        if total > 0.0 and (period not in held or (before > 0.0 and period not in realizes)):
            if total - before <= _HOURS_TOL:
                share, weight = 1.0, 0.0
            elif period not in held:
                share = before / total
            else:
                complete, left, window = _own_hours(provider, period)
                share = min((before + (total - before) * window / left) / total, 1.0) if left > 0.0 else before / total
                weight = (total - before) / left * (complete / total) if left > 0.0 else 0.0
        rows.append((period, calendar.years_represented[period], share, weight))
    return pl.DataFrame(rows, schema={"d": pl.Utf8, "years": pl.Float64, "reached": pl.Float64,
                                      "weight": pl.Float64}, orient="row")
