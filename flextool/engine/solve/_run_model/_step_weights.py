"""The ``timeset_weights`` of every complete solve of a run: one set of weights for the costs, the results, the inflow
scaling and the limits of all its rolls.

    w[d,t] = v[d,t] · n_d / Σ_{t' ∈ T(d)} v[d,t']          (mean 1 over the steps T(d) that the complete solve has of d)
    h[d,t] = v[d,t] · Δ[d,t] · Σ_{t'} Δ[d,t'] / Σ_{t'} v[d,t'] · Δ[d,t']       (Σ_t h[d,t] = the hours of d)

    v = timeset_weights of the period's timeset; with new_stepduration the mean of the original steps
        (``_solve_step_aggregation``)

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

    def _of_timesets(self, solve: str) -> dict[str, dict[str, float]]:
        """``{timeset: {step of *solve*: weight}}``."""
        given = self._timeline.timeset_weights
        if not given or self._timeline.new_step_durations.get(solve) is None:
            return given
        base_steps = self._timeline.base_steps_of_solve(solve, self._solves, self._logger)
        frame = pl.DataFrame([(ts, t, w) for ts, of_step in given.items() for t, w in of_step.items()],
                             schema={"ts": pl.Utf8, "t": pl.Utf8, "value": pl.Float64}, orient="row")
        out: dict[str, dict[str, float]] = {ts: {} for ts in given}
        for ts, t, w in aggregate_to_solve_steps(frame, kind_of(_KEY), ["ts"], base_steps, keys=_KEY, report_changes=False,
                                                 notes=self._timeline.solve_step_notes).iter_rows():
            out[ts][t] = w
        return out

    def _of_solve(self, solve: str) -> tuple[dict, dict]:
        """``({(period, step): w}, {(period, step): h})``; h only for the periods with unequal weights."""
        if solve not in self._made:
            weights: dict[tuple[str, str], float] = {}
            hours: dict[tuple[str, str], float] = {}
            pairs = self._solves.timesets_used_by_solves.get(solve, [])
            if any(ts in self._timeline.timeset_weights for _p, ts in pairs):
                of_timeset = self._of_timesets(solve)
                steps_of = get_active_time(solve, self._solves.timesets_used_by_solves, self._timeline.timeset_durations,
                                           self._timeline.timelines, self._timeline.timesets__timeline)
                for period, timeset in pairs:
                    given, steps = of_timeset.get(timeset), steps_of.get(period, [])
                    if given is None or not steps:
                        continue
                    raw = [float(given.get(step.timestep, 0.0)) for step in steps]
                    total = sum(raw)
                    if total <= 0:
                        continue
                    scale = len(steps) / total
                    weights.update({(period, step.timestep): v * scale for step, v in zip(steps, raw)})
                    if max(raw) - min(raw) > 1e-9 * max(raw):
                        lengths = [float(step.duration) for step in steps]
                        per_weight = sum(lengths) / sum(v * length for v, length in zip(raw, lengths))
                        hours.update({(period, step.timestep): v * length * per_weight
                                      for step, v, length in zip(steps, raw, lengths)})
            self._made[solve] = (weights, hours)
        return self._made[solve]

    def hours(self, solve: str, period: str, step: Any) -> float:
        """h of a *step* (``ActiveTimeEntry``) of the complete *solve*."""
        return self._of_solve(solve)[1].get((period, step.timestep), float(step.duration))

    def complete_frame(self, solve: str) -> pl.DataFrame:
        """``(period, time, weight)``: w over the steps of the complete *solve*."""
        return _frame("weight", ((p, t, f"{w:.10g}") for (p, t), w in self._of_solve(solve)[0].items()))

    def roll_frames(self, solve: str, steps_of: dict[str, list], period__branch: list) -> tuple[pl.DataFrame, pl.DataFrame]:
        """``(period, time, weight)`` and ``(period, time, hours)`` over the steps of a sub-solve of the complete *solve*:
        w and, where it is not the duration, h."""
        weights, hours = self._of_solve(solve)
        anchor_of = {pair[1]: pair[0] for pair in period__branch if pair[1] != pair[0]} if weights else {}
        cells = [(p, step.timestep, (anchor_of.get(p, p), step.timestep)) for p, steps in steps_of.items() for step in steps
                 ] if weights else []
        return (_frame("weight", ((p, t, f"{weights[at]:.10g}") for p, t, at in cells if at in weights)),
                _frame("hours", ((p, t, repr(hours[at])) for p, t, at in cells if at in hours)))


def _frame(value: str, rows) -> pl.DataFrame:
    return _to_utf8_frame(("period", "time", value), list(rows))
