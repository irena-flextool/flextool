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
(``_period_reach.counted_hours``).  A forecast branch period has the weights of the period it branches from."""
from __future__ import annotations

from typing import Any

import polars as pl

from flextool.engine.input._active_time import get_active_time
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

    def _of_steps(self, given: dict[str, float], steps: list, base_steps: "pl.DataFrame | None") -> list[float]:
        """w of the *steps* of a period whose timeset has the weights *given*; empty when they add up to 0.  *base_steps*: the
        original steps of a solve with ``new_stepduration``."""
        names = [step.timestep for step in steps]
        original = names if base_steps is None else base_steps.filter(pl.col("new_step").is_in(names))["time"].to_list()
        raw = [float(given.get(t, 0.0)) for t in original]
        total = sum(raw)
        if total <= 0:
            return []
        scale = len(raw) / total
        weights = {t: v * scale for t, v in zip(original, raw)} if max(raw) > min(raw) else dict.fromkeys(original, 1.0)
        if base_steps is not None:
            weights = dict(aggregate_to_solve_steps(
                pl.DataFrame({"t": list(weights), "value": list(weights.values())}), kind_of(_KEY), [], base_steps, keys=_KEY,
                report_changes=False, notes=self._timeline.solve_step_notes).select("t", "value").iter_rows())
        return [weights[t] for t in names]

    def _of_solve(self, solve: str) -> tuple[dict, dict]:
        """``({(period, step): w}, {(period, step): h})``; h only for the periods with unequal weights."""
        if solve not in self._made:
            weights: dict[tuple[str, str], float] = {}
            hours: dict[tuple[str, str], float] = {}
            pairs = self._solves.timesets_used_by_solves.get(solve, [])
            if any(ts in self._timeline.timeset_weights for _p, ts in pairs):
                base_steps = (None if self._timeline.new_step_durations.get(solve) is None
                              else self._timeline.base_steps_of_solve(solve, self._solves, self._logger))
                steps_of = get_active_time(solve, self._solves.timesets_used_by_solves, self._timeline.timeset_durations,
                                           self._timeline.timelines, self._timeline.timesets__timeline)
                for period, timeset in pairs:
                    given, steps = self._timeline.timeset_weights.get(timeset), steps_of.get(period, [])
                    of_step = self._of_steps(given, steps, base_steps) if given is not None and steps else []
                    if not of_step:
                        continue
                    weights.update({(period, step.timestep): w for step, w in zip(steps, of_step)})
                    if max(of_step) - min(of_step) > 1e-9 * max(of_step):
                        lengths = [float(step.duration) for step in steps]
                        per_weight = sum(lengths) / sum(w * length for w, length in zip(of_step, lengths))
                        hours.update({(period, step.timestep): w * length * per_weight
                                      for step, w, length in zip(steps, of_step, lengths)})
            self._made[solve] = (weights, hours)
        return self._made[solve]

    def hours(self, solve: str, period: str, step: Any) -> float:
        """h of a *step* (``ActiveTimeEntry``) of the complete *solve*."""
        return self._of_solve(solve)[1].get((period, step.timestep), float(step.duration))

    def complete_frame(self, solve: str) -> pl.DataFrame:
        """``(period, time, weight)``: w over the steps of the complete *solve*."""
        return _frame("weight", ((p, t, f"{w:.17g}") for (p, t), w in self._of_solve(solve)[0].items()))

    def roll_frames(self, solve: str, steps_of: dict[str, list], period__branch: list) -> tuple[pl.DataFrame, pl.DataFrame]:
        """``(period, time, weight)`` and ``(period, time, hours)`` over the steps of a sub-solve of the complete *solve*:
        w and, where it is not the duration, h."""
        weights, hours = self._of_solve(solve)
        anchor_of = {pair[1]: pair[0] for pair in period__branch if pair[1] != pair[0]} if weights else {}
        cells = [(p, step.timestep, (anchor_of.get(p, p), step.timestep)) for p, steps in steps_of.items() for step in steps
                 ] if weights else []
        return (_frame("weight", ((p, t, f"{weights[at]:.17g}") for p, t, at in cells if at in weights)),
                _frame("hours", ((p, t, repr(hours[at])) for p, t, at in cells if at in hours)))


def _frame(value: str, rows) -> pl.DataFrame:
    return _to_utf8_frame(("period", "time", value), list(rows))
