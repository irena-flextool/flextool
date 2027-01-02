"""The ``timeset_weights`` of every complete solve of a run: one set of weights for the costs, the results, the inflow
scaling and the limits of all its rolls.

    w[d,t] = v[d,t] · n_d / Σ_{t' ∈ T(d)} v[d,t']          (mean 1 over the steps T(d) that the complete solve has of d)
    h[d,t] = w[d,t] · Δ[d,t] · Σ_{t'} Δ[d,t'] / Σ_{t'} w[d,t'] · Δ[d,t']       (Σ_t h[d,t] = the hours of d)

    v = timeset_weights of the period's timeset, 0 for a step without one
    new_stepduration: w of the original steps, T(d) being those; a solve step has their mean, weighted by their hours
    (``_solve_step_aggregation``), so Σ_t w·Δ is that of the original steps also where a block ends in a shorter step

w weighs what a step uses (costs, emissions, purchases), h is what the step counts for in the share of a period that a roll holds or
that the run has reached (annual limits, ladders, fees): use and allowance go at the same pace, and the shares of the rolls add
up to 1.  In a period without unequal weights h is the step's duration, which the readers take by themselves
(``_period_reach.counted_hours``).  A period that several solves realize parts of has one set of weights, that of the first solve
that holds a step (:meth:`StepWeights.share`): there the weights of a later solve can have another mean than 1.  A solve that only
plans such a period keeps its own weights, times one factor that makes its h add up to those of the time it stands for.  A forecast
branch period has the weights of the period it branches from."""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from math import isclose
from typing import Any

import polars as pl

from flextool.engine.input._active_time import get_active_time
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._solve_step_aggregation import aggregate_to_solve_steps, kind_of
from flextool.engine.preprocess.emit._vectorize import _to_utf8_frame

_KEY = ("timeset", "timeset_weights")


class StepWeights:
    """The weights and counted hours of the complete solves of a run (module docstring), each made once."""

    def __init__(self, solve_config, timeline_config, logger) -> None:
        self._solves = solve_config
        self._timeline = timeline_config
        self._logger = logger
        self._made: dict[str, tuple[dict, dict]] = {}
        self._base: dict[str, "pl.DataFrame | None"] = {}
        #: The periods with weights from earlier solves (:meth:`share`): the mean of w over the original steps.
        self._mean: dict[tuple[str, str], float] = {}

    def _base_steps(self, solve: str) -> "pl.DataFrame | None":
        """The original steps of a *solve* with ``new_stepduration``, else None."""
        if solve not in self._base:
            self._base[solve] = (None if self._timeline.new_step_durations.get(solve) is None
                                 else self._timeline.base_steps_of_solve(solve, self._solves, self._logger))
        return self._base[solve]

    def _steps(self, solve: str) -> dict[str, list]:
        return get_active_time(solve, self._solves.timesets_used_by_solves, self._timeline.timeset_durations,
                               self._timeline.timelines, self._timeline.timesets__timeline)

    def _originals(self, solve: str, steps: list) -> list[list[tuple[str, float]]]:
        """Per step of *steps* the original steps ``(name, hours)`` that it combines: itself without ``new_stepduration``."""
        base = self._base_steps(solve)
        if base is None:
            return [[(step.timestep, float(step.duration))] for step in steps]
        of: dict[str, list[tuple[str, float]]] = {}
        for t, new, duration in base.select("time", "new_step", "duration").iter_rows():
            of.setdefault(new, []).append((t, duration))
        return [of[step.timestep] for step in steps]

    def _original_weights(self, solve: str, timeset: str, steps: list) -> dict[str, float]:
        """w of the original steps of the *steps* of a period; empty without weights or when they add up to 0."""
        given = self._timeline.timeset_weights.get(timeset)
        if given is None or not steps:
            return {}
        names = [t for originals in self._originals(solve, steps) for t, _hours in originals]
        return _mean_one({t: float(given.get(t, 0.0)) for t in names})

    def _of_steps(self, solve: str, steps: list, weights: dict[str, float]) -> list[float]:
        """The weight of each of *steps* from the *weights* of the original steps."""
        base = self._base_steps(solve)
        if base is not None:
            weights = dict(aggregate_to_solve_steps(
                pl.DataFrame({"t": list(weights), "value": list(weights.values())}), kind_of(_KEY), [], base, keys=_KEY,
                report_changes=False, notes=self._timeline.solve_step_notes).select("t", "value").iter_rows())
        return [weights[step.timestep] for step in steps]

    def _of_solve(self, solve: str) -> tuple[dict, dict]:
        """``({(period, step): w}, {(period, step): h})``; h only for the periods with unequal weights."""
        if solve not in self._made:
            weights: dict[tuple[str, str], float] = {}
            hours: dict[tuple[str, str], float] = {}
            pairs = self._solves.timesets_used_by_solves.get(solve, [])
            if any(ts in self._timeline.timeset_weights for _p, ts in pairs):
                steps_of = self._steps(solve)
                for period, timeset in pairs:
                    steps = steps_of.get(period, [])
                    original = self._original_weights(solve, timeset, steps)
                    if not original:
                        continue
                    of_step = self._of_steps(solve, steps, original)
                    weights.update({(period, step.timestep): w for step, w in zip(steps, of_step)})
                    if max(of_step) - min(of_step) > 1e-9 * max(of_step):
                        counted = _counted([(w, float(step.duration)) for step, w in zip(steps, of_step)])
                        hours.update({(period, step.timestep): h for step, h in zip(steps, counted)})
            self._made[solve] = (weights, hours)
        return self._made[solve]

    def share(self, sharers: Mapping[str, Sequence[str]], span: Callable, planners: "Mapping[str, Mapping[str, Mapping]] | None" = None,
              fixing: Collection[str] = ()) -> None:
        """One set of weights for each period that several solves realize parts of: *sharers* ``{period: [complete solve]}`` in
        run order.  A step has the w and h of the first of them that holds it, compared by time (*span*,
        ``_realized_overlap.spans_of_time_index``); a step of another length has the mean w and the sum of h of the original
        steps it covers.  The steps that a solve adds to the period stand for their own hours, by the solve's own weights
        (mean 1 over the added original steps).  So the hours of the period are the hours of time in it, whichever solve
        realizes them.  When all the steps that a solve could take weigh 0 in the earlier ones, these do not stand for them, and
        they count as added.

        *planners* ``{period: {solve: {lower solve: [steps]}}}``: the solves that hold the period and realize nothing of it, with the
        steps that the solves below them realize.  They change no other solve.  A planner stands for the time that it holds and the
        time that is realized below it.  Its w are its own, times the factor that makes its h add up to those of that time.  The factor cancels in
        its costs (costs / period share); its limits are what the earlier solves left.  A market stage in *fixing* has its decisions fixed hour by
        hour in the later stages, so it takes the weights of its steps as a sharer does.  A planner with representative periods, or
        whose time has its weight from a solve with them, is left as it is: the two kinds have no common weight."""
        for period, solves in sharers.items():
            unequal = {solve for solve in solves if any(p == period for p, _t in self._of_solve(solve)[1])}
            held: dict[Any, tuple[float, float, str]] = {}   # original step: w, h, the solve they come from
            for solve in solves:
                at, lengths, own = self._original_steps(solve, period, span)
                taken, added = self._taken_and_added(solve, held, at, lengths, own)
                self._check_common_weights(period, solve, {source for _w, _h, source in taken.values()}, unequal)
                held.update({at[t]: cell for t, cell in added.items()})
                self._set(solve, period, {**taken, **added})
            for solve, below in (planners or {}).get(period, {}).items():
                at, lengths, own = self._original_steps(solve, period, span)
                if solve in fixing:
                    taken, added = self._taken_and_added(solve, held, at, lengths, own)
                    time, cells = list(taken.values()), {**taken, **added}
                else:
                    realized = {place for lower, steps in below.items() for step, of in zip(steps, self._originals(lower, steps))
                                for place in _places(span, period, step, of)}
                    time = [held[place] for place in realized.union(at.values()) if place in held]
                    hours = sum(h for _w, h, _source in time)
                    factor = (hours + sum(lengths[t] for t in at if at[t] not in held)) / sum(lengths.values()) if hours > 0.0 and at else 1.0
                    w_of = {t: own.get(t, 1.0) * factor for t in at}
                    cells = {t: (w_of[t], h, solve) for t, h in zip(at, _counted([(w_of[t], lengths[t] * factor) for t in at]))}
                if not any(self._representative(of, period) for of in {solve, *(source for _w, _h, source in time)}):
                    self._set(solve, period, cells)

    def _original_steps(self, solve: str, period: str, span: Callable) -> tuple[dict, dict, dict]:
        """Of the original steps of *period* in *solve*: the places (:func:`_places`), the hours, and w by its own weights (empty without)."""
        steps = self._steps(solve)[period]
        originals = self._originals(solve, steps)
        return ({t: place for step, of in zip(steps, originals) for (t, _h), place in zip(of, _places(span, period, step, of))},
                dict(cell for of in originals for cell in of),
                self._original_weights(solve, dict(self._solves.timesets_used_by_solves[solve])[period], steps))

    @staticmethod
    def _taken_and_added(solve: str, held: dict, at: dict, lengths: dict, own: dict) -> tuple[dict, dict]:
        """``{original step: (w, h, source)}`` of the steps that *solve* takes from *held*, and of those that it adds."""
        taken = {t: held[at[t]] for t in at if at[t] in held}
        if not any(w > 0.0 for w, _h, _source in taken.values()):
            taken = {}    # the earlier solves do not stand for these steps
        added = _mean_one({t: own.get(t, 1.0) for t in at if t not in taken}, zero=0.0)
        return taken, {t: (added[t], h, solve) for t, h in zip(added, _counted([(w, lengths[t]) for t, w in added.items()]))}

    def _set(self, solve: str, period: str, cells: dict) -> None:
        """Give the steps of *period* in *solve* the w and h of *cells* ``{original step: (w, h, source)}``, unless it has them."""
        weights, hours = self._of_solve(solve)
        steps = self._steps(solve)[period]
        w_of = self._of_steps(solve, steps, {t: cells[t][0] for of in self._originals(solve, steps) for t, _h in of})
        h_of = [sum(cells[t][1] for t, _h in of) for of in self._originals(solve, steps)]
        if all(isclose(w, weights.get((period, step.timestep), 1.0), rel_tol=1e-9) and isclose(h, self.hours(solve, period, step), rel_tol=1e-9)
               for step, w, h in zip(steps, w_of, h_of)):
            return
        weights.update({(period, step.timestep): w for step, w in zip(steps, w_of)})
        hours.update({(period, step.timestep): h for step, h in zip(steps, h_of)})
        self._mean[solve, period] = sum(w for w, _h, _source in cells.values()) / len(cells)

    def _representative(self, solve: str, period: str) -> bool:
        """Whether the timeset of *period* in *solve* has representative periods."""
        return dict(self._solves.timesets_used_by_solves[solve])[period] in self._timeline.rp_weights

    def _check_common_weights(self, period: str, solve: str, earlier: set[str], unequal: set[str]) -> None:
        """Stop the run where a step of a shared period has the weight of a representative period in *solve* or in one of the
        *earlier* solves that hold it and *unequal* ``timeset_weights`` in another: the two do not say the same about it."""
        for other in sorted(earlier):
            for rp, weighted in ((other, solve), (solve, other)):
                if weighted in unequal and self._representative(rp, period):
                    timeset = dict(self._solves.timesets_used_by_solves[rp])[period]
                    raise FlexToolConfigError(
                        f"Solves '{other}', '{solve}' realize parts of period '{period}' and hold the same time steps, but "
                        f"timeset '{timeset}' of solve '{rp}' has representative_period_weights and that of solve '{weighted}' "
                        "unequal timeset_weights, so these time steps have no common weight. Let one solve realize the period "
                        "(realized_periods), or use the same kind of weights in the timesets of both solves.")

    def period_hours(self, solve: str) -> dict[str, float]:
        """``{period: Σ h}`` of the periods in which *solve* has other hours than its own weights give (:meth:`share`)."""
        hours = self._of_solve(solve)[1]
        return {period: sum(h for (p, _t), h in hours.items() if p == period) for s, period in self._mean if s == solve}

    def hours(self, solve: str, period: str, step: Any) -> float:
        """h of a *step* (``ActiveTimeEntry``) of the complete *solve*."""
        return self._of_solve(solve)[1].get((period, step.timestep), float(step.duration))

    def complete_frame(self, solve: str) -> pl.DataFrame:
        """``(period, time, weight)``: w over the steps of the complete *solve*, for the inflow scaling, which spreads the
        ``annual_flow`` over the solve's own steps: with mean 1 over them also in a shared period (:meth:`share`)."""
        return _frame("weight", ((p, t, f"{w / self._mean.get((solve, p), 1.0):.17g}")
                                 for (p, t), w in self._of_solve(solve)[0].items()))

    def roll_frames(self, solve: str, steps_of: dict[str, list], period__branch: list) -> tuple[pl.DataFrame, pl.DataFrame]:
        """``(period, time, weight)`` and ``(period, time, hours)`` over the steps of a sub-solve of the complete *solve*:
        w and, where it is not the duration, h."""
        weights, hours = self._of_solve(solve)
        anchor_of = {pair[1]: pair[0] for pair in period__branch if pair[1] != pair[0]} if weights else {}
        cells = [(p, step.timestep, (anchor_of.get(p, p), step.timestep)) for p, steps in steps_of.items() for step in steps
                 ] if weights else []
        return (_frame("weight", ((p, t, f"{weights[at]:.17g}") for p, t, at in cells if at in weights)),
                _frame("hours", ((p, t, repr(hours[at])) for p, t, at in cells if at in hours)))


def _mean_one(raw: dict[str, float], zero: "float | None" = None) -> dict[str, float]:
    """*raw* scaled to mean 1, exactly 1 where all are equal; when they add up to 0 all *zero*, or empty for None."""
    total = sum(raw.values())
    if total <= 0:
        return {} if zero is None else dict.fromkeys(raw, zero)
    if max(raw.values()) == min(raw.values()):
        return dict.fromkeys(raw, 1.0)
    return {t: v * len(raw) / total for t, v in raw.items()}


def _counted(steps: list[tuple[float, float]]) -> list[float]:
    """h of steps ``(w, hours)``: their hours in all, divided by w · hours."""
    weighted = sum(w * length for w, length in steps)
    per_weight = sum(length for _w, length in steps) / weighted if weighted > 0 else 0.0
    return [w * length * per_weight for w, length in steps]


def _places(span: Callable, period: str, step: Any, originals: list) -> list:
    """Where the *originals* of a *step* lie: ``(base timeline, index)``, or their names when *span* cannot place the step."""
    at = span(period, step.timestep, step.duration)
    if at is None or at[2] - at[1] != len(originals):
        return [t for t, _hours in originals]
    return [(at[0], k) for k in range(at[1], at[2])]


def _frame(value: str, rows) -> pl.DataFrame:
    return _to_utf8_frame(("period", "time", value), list(rows))
