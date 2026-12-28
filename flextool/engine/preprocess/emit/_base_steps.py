"""The original time steps behind each time step of a solve with ``new_stepduration``.

``TimelineConfig.create_averaged_timeseries`` writes ``solve_data/new_step_base_steps``: one row per original time
step of the coarsened timeline, ``time`` (the original step), ``new_step`` (the solve's time step that combines it;
its label is its first original step), ``value`` (how many original steps that new step combines), ``duration``
(the original step's hours) and ``pos`` (its position in the timeline).  A solve
without ``new_stepduration`` gets an empty frame, so a later uncoarsened solve never reads an earlier solve's
rows.  An absent or empty frame means every solve step is one original step.

``inflow`` and ``peak_inflow`` are energy per original time step; a coarsened solve step carries the sum of its
original steps, so the inflow scaling divides by (or multiplies with) the number of steps it combines.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import _provider_key, _read_keyed2_float

NEW_STEP_BASE_STEPS = "new_step_base_steps.csv"
NEW_STEP_BASE_STEPS_SCHEMA = {"time": pl.Utf8, "new_step": pl.Utf8, "value": pl.Float64, "duration": pl.Float64,
                              "pos": pl.Int64}


def read_new_step_base_steps(solve_data_dir: Path, *, provider) -> tuple[dict[str, float], frozenset[str]]:
    """``({solve step: number of original steps it combines}, original steps absorbed into another step)``.

    Both are empty when the solve has no ``new_stepduration``.  The absorbed steps are the original steps that are
    not a solve step themselves (their energy is in the solve step that combines them).
    """
    df = provider.get(_provider_key(solve_data_dir / NEW_STEP_BASE_STEPS)) if provider is not None else None
    if df is None or df.height == 0:
        return {}, frozenset()
    df = df.select(pl.col("time").cast(pl.Utf8), pl.col("new_step").cast(pl.Utf8),
                   pl.col("value").cast(pl.Float64))
    n_of = {t: float(v) for t, s, v in df.iter_rows() if t == s}
    absorbed = frozenset(t for t, s, _v in df.iter_rows() if t != s)
    return n_of, absorbed


def base_steps_of_solve_steps(solve_data_dir: Path, *, provider) -> dict[str, tuple[str, ...]]:
    """``{solve step: the original steps it combines, in timeline order}``; empty without ``new_stepduration``
    (then every solve step is its own original step)."""
    df = provider.get(_provider_key(solve_data_dir / NEW_STEP_BASE_STEPS)) if provider is not None else None
    if df is None or df.height == 0:
        return {}
    out: dict[str, list[str]] = {}
    for t, s in df.select(pl.col("time").cast(pl.Utf8), pl.col("new_step").cast(pl.Utf8)).iter_rows():
        out.setdefault(s, []).append(t)
    return {s: tuple(ts) for s, ts in out.items()}


def _period_parents(solve_data_dir: Path, *, provider) -> dict[str, list[str]]:
    """``{period: the periods it is a branch of}`` of ``period__branch`` (a period without forecasts: itself)."""
    out: dict[str, list[str]] = {}
    for d2, d in _pairs(solve_data_dir / "period__branch.csv", provider=provider):
        out.setdefault(d, []).append(d2)
    return out


def complete_step_weights(solve_data_dir: Path, periods: list[str], *, provider) -> dict[tuple[str, str], float]:
    """``{(period, complete step): weight}`` for the *periods* with weights (``solve_data/complete_timestep_weight``; a
    step that is not here weighs 1).  A stochastic branch period without rows of its own has those of the period it
    branches from, as its steps (:func:`complete_steps_by_period`)."""
    own: dict[str, dict[str, float]] = {}
    for (d, t), w in _read_keyed2_float(solve_data_dir / "complete_timestep_weight.csv", provider=provider).items():
        own.setdefault(d, {})[t] = w
    if not own:
        return {}
    parents = _period_parents(solve_data_dir, provider=provider)
    out: dict[tuple[str, str], float] = {}
    for d in periods:
        source = d if d in own else next((p for p in parents.get(d, ()) if p in own), None)
        if source is not None:
            out.update({(d, t): w for t, w in own[source].items()})
    return out


def unequal_weight_periods(steps: list[tuple[str, str]], weights: dict[tuple[str, str], float]) -> set[str]:
    """The periods whose ``(period, step)`` *steps* do not all have the same weight."""
    first: dict[str, float] = {}
    return {d for d, t in steps
            if abs((w := weights.get((d, t), 1.0)) - first.setdefault(d, w)) > 1e-9 * max(abs(w), abs(first[d]))}


def timeline_steps_by_period(input_dir: Path, solve_data_dir: Path, *, provider) -> pl.DataFrame:
    """``(period, time)``: every step of the original timeline of each period of the solve, in timeline order
    (``solve_data/period__timeline_set`` with ``input/timeline``)."""
    timelines = pl.DataFrame(_pairs(solve_data_dir / "period__timeline_set.csv", provider=provider), orient="row",
                             schema={"period": pl.Utf8, "timeline": pl.Utf8})
    steps = pl.DataFrame(_pairs(input_dir / "timeline.csv", provider=provider), orient="row",
                         schema={"timeline": pl.Utf8, "time": pl.Utf8})
    return timelines.join(steps, on="timeline", how="inner", maintain_order="left_right").select("period", "time")


def _pairs(path: Path, *, provider) -> list[tuple[str, str]]:
    df = provider.get(_provider_key(path)) if provider is not None else None
    if df is None or df.height == 0 or df.width < 2:
        return []
    return [(str(a), str(b)) for a, b in df.select(df.columns[:2]).iter_rows()
            if a is not None and b is not None and str(a) and str(b)]


def complete_steps_by_period(solve_data_dir: Path, periods: list[str], *, provider) -> list[tuple[str, str]]:
    """``[(period, complete step)]`` for every period in ``periods``: the steps of ``steps_complete_solve`` of the
    periods ``d2`` with ``(d2, period)`` in ``period__branch`` — the mapping ``complete_hours_in_period`` sums the
    hours of.  A stochastic branch period has no complete steps of its own and gets its parent's; a period without a
    ``period__branch`` row keeps its own steps.  When every period maps to itself the ``steps_complete_solve`` rows
    are returned as they are (same order)."""
    complete = _pairs(solve_data_dir / "steps_complete_solve.csv", provider=provider)
    parents_of = _period_parents(solve_data_dir, provider=provider)
    if all(parents_of.get(d, [d]) == [d] for d in periods):
        return complete
    steps_of: dict[str, list[str]] = {}
    for d, t in complete:
        steps_of.setdefault(d, []).append(t)
    return [(d, t) for d in periods for d2 in parents_of.get(d, [d]) for t in steps_of.get(d2, ())]
