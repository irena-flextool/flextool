"""How far a run has got in each of its periods, and what the hours that a solve holds of a period count for: the two
numbers of a limit over several periods that the solves of a run use up one after the other (the cumulative price
ladder and ``co2_max_cumulative``, ``model._run_totals``).

Hours that an earlier solve realized count once, by what was realized in them; that is in the running totals of the run
(``solve._realized_timeline``), with the weight of the solve that realized it.  A solve that holds such hours again only
plans them.  Nothing of that plan is realized, so it counts nothing, whatever sample of the period it stands on.

A solve that realizes what another one planned over more time (the realization of a stochastic solve, a later stage of
a market design) has got as far as that plan: with less it could not follow it.

An hour counts by the ``timeset_weights`` of its step (:func:`counted_hours`), as the use that a limit adds up: a roll over
steps of twice the weight uses, and may use, twice as much.  The hours of a period add up to its length all the same."""
from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import polars as pl

from flextool.engine.preprocess import _provider_keys as K

#: Hours below which nothing of a period is left to be realized (rounding of the sums).
_HOURS_TOL = 1e-6


class PeriodHours(NamedTuple):
    """The hours of a period in one sub-solve (``solve._realized_overlap.period_hours``), as they count (:func:`counted_hours`).

    ``run``: what the whole run realizes of the period; ``before``: what the sub-solves before this one realized of it;
    ``window``: what this sub-solve holds of it, look-ahead included; ``length``: what its complete solve holds of it,
    without the hours that ``rolling_duration`` cuts off (no sub-solve of the run holds them); ``left``: the part of
    ``length`` that no earlier sub-solve realized (nothing reads it in a period that the solve realizes); ``planned``: the
    part of the period that the sub-solves have reached whose plan this one realizes, 0 without such a plan;
    ``realizes``: whether the complete solve realizes a part of the period; ``again``: whether this sub-solve holds an
    hour that an earlier one realized; ``own``: the part of ``window`` that the solve realizes itself, in this roll or in
    another one (or its realization solve does); ``furthest``: the largest part of the period that a roll of the solve has
    reached so far, this one included (the rolls that go on over a period that their solve does not realize reach less of it
    towards its end)."""

    run: float
    before: float
    window: float
    length: float
    left: float
    planned: float
    realizes: bool
    again: bool
    own: float
    furthest: float


#: ``solve_data/period_hours``: one row per period of the run.
PERIOD_HOURS_SCHEMA = {"period": pl.Utf8, **dict.fromkeys(("run", "before", "window", "length", "left", "planned"), pl.Float64),
                       **dict.fromkeys(("realizes", "again"), pl.Boolean), "own": pl.Float64, "furthest": pl.Float64}


def counted_hours(provider, durations: pl.DataFrame) -> pl.DataFrame:
    """*durations* ``[d, t, value]`` of a sub-solve's steps with the hours that each step counts for in the share of its
    period: its duration weighted by the ``timeset_weights`` over the complete solve (``solve_data/step_hours``,
    ``solve._run_model._step_weights``).  *durations* itself without unequal weights."""
    weighted = provider.get(K.SOLVE_DATA_STEP_HOURS) if provider is not None and provider.has(K.SOLVE_DATA_STEP_HOURS) else None
    if weighted is None or weighted.height == 0:
        return durations
    lookup = weighted.select(pl.col("period").cast(pl.Utf8).alias("_d"), pl.col("time").cast(pl.Utf8).alias("_t"),
                             pl.col("hours").cast(pl.Float64).alias("_h"))
    return (durations.with_columns(pl.col("d").cast(pl.Utf8).alias("_d"), pl.col("t").cast(pl.Utf8).alias("_t"))
            .join(lookup, on=["_d", "_t"], how="left", maintain_order="left")
            .with_columns(value=pl.coalesce("_h", pl.col("value").cast(pl.Float64))).drop("_d", "_t", "_h"))


def whole(share: float) -> float:
    """*share* of a period, exactly 1 when only the rounding of the sum of its hours keeps it from it."""
    return 1.0 if abs(share - 1.0) <= 1e-9 else share


def share_reached(hours: PeriodHours) -> tuple[float, float]:
    """``(reached, weight)`` of a period in a sub-solve.

    ``reached``: the part of the period that this sub-solve and the earlier ones have reached: 1 for a finished period, 0
    for one that no solve has reached yet.  ``weight``: what an hour of this sub-solve's counts for, relative to the time
    it stands for in the solve (``years_represented / period_share``)::

                                                                 weight                      reached
        not held, held again, or finished by other solves        0                           before / run
        realized in part by this solve                           1                           (before + window) / run
        not begun                                                1                           window / length
        begun by other solves, only other hours of it held       rest / run · length / left  (before + rest · window / left) / run
                                                                                             rest = run − before
        and ``reached`` is at least ``planned``

    A solve that realizes a part of a period divides by what the run realizes of it: nothing is kept for hours that nobody
    realizes.  A period that a sub-solve holds again counts as one that it does not hold: a part of it that is still to
    be realized keeps its share of the time for the solve that realizes it.  Other hours of a begun period (the rest of
    it, another sample) stand for what is still to be realized.  A solve never holds realized hours of a period that it
    realizes itself: the last solve that realizes an hour keeps it (``_realized_overlap``)."""
    rest = hours.run - hours.before
    finished = hours.before > 0.0 and not hours.realizes and rest <= _HOURS_TOL
    if hours.window <= 0.0 or hours.again or finished:
        reached, weight = (hours.before / hours.run if hours.run > 0.0 else 0.0), 0.0
    elif hours.realizes and hours.run > 0.0:
        reached, weight = (hours.before + hours.window) / hours.run, 1.0
    elif hours.before <= 0.0:
        reached, weight = hours.window / hours.length, 1.0
    else:
        reached = (hours.before + rest * hours.window / hours.left) / hours.run
        weight = rest / hours.run * hours.length / hours.left
    return max(min(reached, 1.0), hours.planned), weight


def _realized_hours(provider) -> dict[str, float]:
    """``{period: hours}`` that the solves of the run have realized before this one (``handoff/cum_sim_hours``)."""
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    frame = read_handoff_frame(provider, K.HANDOFF_CUM_SIM_HOURS)
    if frame is None or frame.height == 0:
        return {}
    return {str(p): float(h) for p, h in frame.select("period", "p_ladder_cum_sim_hours").iter_rows()}


def look_ahead_steps(provider) -> "pl.DataFrame | None":
    """``[d, t]``: the steps of the sub-solve that no roll of its solve realizes; None without one."""
    if not provider.has(K.SOLVE_DATA_LOOK_AHEAD_STEPS):
        return None
    frame = provider.get(K.SOLVE_DATA_LOOK_AHEAD_STEPS)
    return frame.select(pl.col("period").cast(pl.Utf8).alias("d"), pl.col("step").cast(pl.Utf8).alias("t")) if frame.height else None


def run_periods_reached(provider, held: "Mapping[str, float] | None" = None) -> "pl.DataFrame | None":
    """``[d, years, reached, weight, furthest, realized]``: every period that the sub-solves of the run hold, in run order, whether or not
    this one holds it (a period that ``rolling_duration`` cuts off is in the run calendar only, and nobody solves it):
    the years it represents (of the first solve that holds it, ``_run_calendar``), its :func:`share_reached`, with
    the realized hours that the run carries (an ``override_provider`` may replace them), ``furthest``
    (:class:`PeriodHours`) and ``realized``, the part that is realized when the solve has realized its own hours of this window.  A stochastic period counts once.  *held* ``{period: hours}``: how far the sub-solve has got up
    to a step, in place of all that it holds and of the plan that it realizes.  None without the frames (a load outside a
    run, or a run without a limit that needs them)."""
    from flextool.engine.preprocess.params._run_calendar import read_run_calendar

    calendar = read_run_calendar(provider)
    if calendar is None or not provider.has(K.SOLVE_DATA_PERIOD_HOURS):
        return None
    frame = provider.get(K.SOLVE_DATA_PERIOD_HOURS)
    if frame.height == 0:
        return None
    hours = {row[0]: PeriodHours(*row[1:]) for row in frame.select(*PERIOD_HOURS_SCHEMA).iter_rows()}
    before = _realized_hours(provider)
    hours = {period: of._replace(before=before.get(period, 0.0)) for period, of in hours.items()}
    if held is not None:
        hours = {period: of._replace(window=held.get(period, 0.0), planned=0.0) for period, of in hours.items()}
    rows = [(period, calendar.years_represented[period], *(share := share_reached(of := hours[period])),
             max(share[0], of.furthest), share_reached(of._replace(window=of.own, planned=0.0))[0])
            for period in calendar.years if period in hours]
    return pl.DataFrame(rows, schema={"d": pl.Utf8, "years": pl.Float64, "reached": pl.Float64, "weight": pl.Float64,
                                      "furthest": pl.Float64, "realized": pl.Float64}, orient="row")
