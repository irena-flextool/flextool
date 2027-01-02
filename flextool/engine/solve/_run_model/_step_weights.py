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
that holds a step (:meth:`StepWeights.share`): there the weights of a later solve can have another mean than 1.  A planning solve
for such a period (:func:`plans_for_shared_periods`) with unequal ``timeset_weights`` of its own keeps them; one without takes the
weights of the solves that realize the period, if it holds all the time of those below it.  Either way its h add up to what the
weights of the solves that realize the period give its steps, so its limits are what is left of the period's.  A forecast branch
period has the weights of the period it branches from."""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

import polars as pl

from flextool.engine.input._active_time import get_active_time
from flextool.engine.input._market_config import market_stage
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

    def share(self, sharers: Mapping[str, Sequence[str]], span: Callable,
              planners: "Mapping[str, Mapping[str, Mapping[str, list]]] | None" = None) -> None:
        """One set of weights for each period that several solves realize parts of: *sharers* ``{period: [complete solve]}`` in
        run order.  A step has the w and h of the first of them that holds it, compared by time (*span*,
        ``_realized_overlap.spans_of_time_index``); a step of another length has the mean w and the sum of h of the original
        steps it covers.  The steps that a solve adds to the period stand for their own hours, by the solve's own weights
        (mean 1 over the added original steps).  So the hours of the period are the hours of time in it, whichever solve
        realizes them.  When all the steps that a solve could take weigh 0 in the earlier ones, these do not stand for them, and
        they count as added.  Nothing changes in a period without unequal weights.

        *planners* (:func:`plans_for_shared_periods`): the solves that hand a plan for the period down and realize nothing of it,
        with the steps that the solves below them hold.  They come after the *sharers* and change no other solve.  One with unequal
        weights of its own, or that lacks time of the *sharers* below it, keeps the shape of its own weights, w and h times one
        factor: h adds up to that of the earlier solves over its steps.  The factor is in its costs and in its share of the
        year, so it cancels there.  One with representative periods, or whose steps have their weight from a solve with
        them, is left as it is: the two kinds have no common weight."""
        for period, solves in sharers.items():
            unequal = {solve for solve in solves if any(p == period for p, _t in self._of_solve(solve)[1])}
            if not unequal:
                continue
            plans = {solve: below for solve, below in (planners or {}).get(period, {}).items() if solve not in solves}
            held: dict[Any, tuple[float, float, str]] = {}   # original step: w, h, the solve they come from
            for solve in [*solves, *plans]:
                timeset = dict(self._solves.timesets_used_by_solves[solve])[period]
                steps = self._steps(solve)[period]
                originals = self._originals(solve, steps)
                own = self._original_weights(solve, timeset, steps)
                at = {t: key for step, of in zip(steps, originals) for (t, _h), key in zip(of, _places(span, period, step, of))}
                lengths = dict(cell for of in originals for cell in of)
                taken = {t: held[at[t]] for t in at if at[t] in held}
                if not any(w > 0.0 for w, _h, _source in taken.values()):
                    taken = {}    # the earlier solves do not stand for these steps
                sources = {source for _w, _h, source in taken.values()}
                if solve not in plans:
                    self._check_common_weights(period, solve, sources, unequal)
                elif any(self._representative(of, period) for of in (solve, *sources)):
                    continue
                added = _mean_one({t: own.get(t, 1.0) for t in at if t not in taken}, zero=0.0)
                cells = {at[t]: (added[t], h, solve) for t, h in
                         zip(added, _counted([(w, lengths[t]) for t, w in added.items()]))}
                if solve not in plans:
                    held.update(cells)
                if not taken:
                    continue
                w_of, h_of = ({t: {**held, **cells}[at[t]][k] for t in at} for k in (0, 1))
                if solve in plans:
                    followed = {place for lower, windows in plans[solve].items() if lower in solves
                                for step, of in zip(windows, self._originals(lower, windows))
                                for place in _places(span, period, step, of)}
                    if len(set(own.values())) > 1 or not followed <= set(at.values()):
                        factor = sum(h_of.values()) / sum(lengths.values())
                        w_of = {t: own.get(t, 1.0) * factor for t in at}
                        h_of = dict(zip(at, _counted([(w_of[t], lengths[t] * factor) for t in at])))
                weights, hours = self._of_solve(solve)
                weights.update({(period, step.timestep): w for step, w in zip(steps, self._of_steps(solve, steps, w_of))})
                hours.update({(period, step.timestep): sum(h_of[t] for t, _h in of) for step, of in zip(steps, originals)})
                self._mean[solve, period] = sum(w_of.values()) / len(w_of)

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


def plans_for_shared_periods(periods: Collection[str], solve_config, all_solves: Sequence[str], complete_solve: Mapping[str, str],
                             parent_roll: Mapping[str, "str | None"], windows: Mapping[str, Mapping[str, list]]) -> dict:
    """``{period: {upper: {lower: [steps]}}}``: the planning solves *upper* of each of *periods*, each with the steps that the rolls
    below it hold of the period (*windows* ``{sub-solve: {period: [steps]}}``, without forecast periods).  A planning solve hands
    its plan for the period to a solve that it contains (``SolveConfig.hands_plans``; below it are its rolls at any depth,
    *parent_roll*), or it is a market stage that fixes decisions for the later stages (below it are the rolls of its design)."""
    rolls = solve_config.market_rolls
    fixing: dict[str, list[str]] = {}
    for design, stage in dict.fromkeys((roll.design, roll.stage) for roll in rolls.values() if not roll.realization):
        if market_stage(solve_config, stage).fixes:
            fixing.setdefault(design, []).append(stage)
    plans: dict[str, dict[str, dict[str, list]]] = {period: {} for period in periods}
    for roll in all_solves:
        containing, above = [], parent_roll.get(roll)
        while above is not None:
            containing.append(complete_solve[above])
            above = parent_roll.get(above)
        for period, steps in windows[roll].items():
            if period not in plans:
                continue
            uppers = [upper for upper in containing
                      if any(solve_config.hands_plans(upper, period, s) for s in solve_config.contains_solves[upper])]
            for upper in (*uppers, *(fixing.get(rolls[roll].design, ()) if roll in rolls else ())):
                if period in dict(solve_config.timesets_used_by_solves.get(upper, [])):
                    plans[period].setdefault(upper, {}).setdefault(complete_solve[roll], []).extend(steps)
    return plans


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
