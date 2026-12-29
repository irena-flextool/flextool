"""Shared dt→d annualisation helper for the output-processing stage.

A single place that performs the *extensive* per-step → per-period→annual
aggregation so that no individual output site drifts from the cost-weighting
convention.

The LP objective annualises every per-timestep cost term with the
representative weight ``p_timestep_weight[d, t]`` (1.0 for a full / evenly
sampled timeline, a per-step share of the year for a representative timeset
with ``timeset_weights``).  Annual *energy / extensive* outputs must use the
**same** weight so that the energy the model is scaled to serve, reports, and
costs all coincide.  When ``w ≡ 1`` (the common full-timeline case) the result
is byte-identical to the unweighted formula.
"""

from __future__ import annotations

import polars as pl

from flextool.result_table import ResultTable


def annualized(table: ResultTable, par, *, power: bool, weighted: bool = True) -> ResultTable:
    """The per-step *table* (rows period, time) summed over the steps of each period and scaled to a year::

        annual[d] = Σ_t x[d,t] · step_duration[d,t] · timestep_weight[d,t] / complete_period_share_of_year[d]

    ``power``: the table holds power (MW) or another rate, so each step counts its duration; an amount per step (an inflow, MWh;
    a number of start-ups; a cost) does not.  ``weighted=False`` leaves the weights out (an average over the steps as they are).
    ``timestep_weight`` is 1 without ``timeset_weights``.

    A step without a duration or weight is one that no solve realizes (an upper solve's planned step): it counts nothing.  A period
    whose steps have a duration but are not in the table is 0, and one that has a share of a year but no step (its
    dispatch is not realized) is an empty row.
    """
    factors = [par.step_duration] * power + [par.timestep_weight] * weighted
    factor = factors[0] if len(factors) == 1 else factors[0].times(factors[1], missing=0)
    share = par.complete_period_share_of_year
    with_steps = periods_of(table, factor)
    return (table.times(factor, missing=0).sum_rows(["period"]).on_rows(with_steps, missing=0)
            .on_rows(periods_of(with_steps, share), missing="empty").ratio(share, missing="empty"))


def period_energy(power: ResultTable, par) -> ResultTable:
    """The energy (MWh) of each period over its realized steps: Σ_t power · step_duration, without weights and not scaled to a year.  0 in a period
    that the solve looks ahead to (it has steps with a duration, but no flow)."""
    energy = power.times(par.step_duration).sum_rows(["period"])
    return energy.on_rows(periods_of(energy, par.step_duration), missing=0)


def on_both(table: ResultTable, factor: ResultTable, calculate) -> ResultTable:
    """*calculate* (``ResultTable.times`` or ``ratio``) of the period table *table* and the *factor* of each period, on the periods of
    both.  A period that one of them lacks (no step of it is realized; a look-ahead period) is an empty row."""
    periods = periods_of(table, factor)
    return calculate(table.on_rows(periods, missing="empty"), factor.on_rows(periods, missing="empty"))


def periods_of(*tables: "ResultTable | pl.DataFrame") -> pl.DataFrame:
    """The periods in the rows of any of *tables* (or label frames), in the order first seen."""
    rows = [t.rows if isinstance(t, ResultTable) else t for t in tables]
    return pl.concat([r.select("period") for r in rows]).unique(maintain_order=True)


def realized_timestep_weight(par, steps: pl.DataFrame, *, what: str) -> ResultTable:
    """``par.timestep_weight`` on the realized ``(period, time)`` steps *steps*.  ``ValueError`` (the message starts with *what*,
    the results being computed) when a realized step has none: it must not drop out of the sums of a ratio without a word."""
    weight = par.timestep_weight.on_rows(steps, missing="empty")
    missing = weight.rows.filter(weight.values["c0"].is_null()).rows()
    if missing:
        shown = ", ".join(f"({d}, {t})" for d, t in missing[:5])
        more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise ValueError(f"{what}: no timestep weight for the realized time steps {shown}{more}.")
    return weight


def weighted_period_average(table: ResultTable, weight: ResultTable, step_duration: ResultTable) -> ResultTable:
    """The time-step-weighted average of each column of *table* over each period's steps.

    ``avg[d] = Σ_t w[d,t]·Δt[d,t]·X[d,t] / Σ_t w[d,t]·Δt[d,t]``, the sums over the rows of period ``d`` where ``X`` has a value: an
    empty cell (a step whose solve did not model the quantity) is left out above and below the line, so it is not averaged as 0.
    A period without any value is empty.  *weight* (:func:`realized_timestep_weight`) has the rows of *table*.  This is the
    ratio-of-weighted-sums rule of the period shares: it needs no ``complete_period_share_of_year``.
    """
    return table.average_rows(["period"], weight.times(step_duration))
