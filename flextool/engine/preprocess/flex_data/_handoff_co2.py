"""The CO2 plan a solve hands to the solves it contains (``co2_max_nested_method`` *cap_from_upper_level*).

For each period of the solve's ``plans_to_lower_solve_periods`` and each group with *cap_from_upper_level* and a CO2
limit in the solve: the cumulative CO2 (tonnes, net of removal, as the limit rows count it) planned by the end of each
step, the solve's unused allowance, and what was realized before the solve.  The cascade turns them into each lower roll's limit
(``solve._run_model._nested_co2``)."""
from __future__ import annotations

from pathlib import Path

import polars as pl
from flextool.engine.input._axis_enums import keys_utf8

#: The value of ``co2_max_nested_method`` that takes the CO2 limits of a roll from the upper solve's plan.
CAP_FROM_UPPER_LEVEL = "cap_from_upper_level"
#: The input key of the group parameter ``co2_max_nested_method``.
NESTED_METHOD_KEY = "input/group__co2_max_nested_method"

_ALLOWANCE_SCHEMA = {"group": pl.Utf8, "period": pl.Utf8, "unused": pl.Float64, "carried": pl.Float64,
                     "weight": pl.Float64, "years": pl.Float64, "total": pl.Boolean, "position": pl.Int64,
                     "at_end": pl.Float64, "above": pl.Float64, "rounding": pl.Float64}


def plan_groups(provider) -> set[str]:
    """The groups with ``co2_max_nested_method`` *cap_from_upper_level* (``input/group__co2_max_nested_method``)."""
    if provider is None or not provider.has(NESTED_METHOD_KEY):
        return set()
    frame = provider.get(NESTED_METHOD_KEY)
    if frame is None or frame.height == 0 or "co2_max_nested_method" not in frame.columns:
        return set()
    return set(frame.filter(pl.col("co2_max_nested_method").cast(pl.Utf8) == CAP_FROM_UPPER_LEVEL)["group"]
               .cast(pl.Utf8).to_list())


def capped_plan_groups(provider) -> tuple[set[str], set[str]]:
    """``(annual groups, cumulative groups)``: the groups with *cap_from_upper_level* (:func:`plan_groups`) whose
    ``co2_method`` caps the emissions per period (``co2_max_annual``) / over all periods (``co2_max_cumulative``)."""
    groups = plan_groups(provider)
    if not groups or not provider.has("input/group__co2_method"):
        return set(), set()
    from flextool.engine.preprocess._co2_methods import CO2_MAX_ANNUAL_METHODS, CO2_MAX_CUMULATIVE_METHODS

    frame = provider.get("input/group__co2_method")
    if frame is None or frame.height == 0:
        return set(), set()
    method = {str(g): str(m) for g, m in zip(frame["group"].to_list(), frame["co2_method"].to_list())}
    return ({g for g in groups if method.get(g) in CO2_MAX_ANNUAL_METHODS},
            {g for g in groups if method.get(g) in CO2_MAX_CUMULATIVE_METHODS})


def _period_values(param) -> dict[str, float]:
    if param is None:
        return {}
    frame = keys_utf8(param.frame)
    return {str(d): float(v) for d, v in zip(frame["d"].to_list(), frame["value"].to_list()) if v is not None}


def co2_plan(flex_data, sol, *, work_folder: Path, provider, plan_steps: "pl.DataFrame | None"
             ) -> "tuple[pl.DataFrame | None, pl.DataFrame | None]":
    """``(co2_plan, co2_plan_allowance)`` of a solved solve (:class:`SolveHandoff`), or ``(None, None)``.

    ``co2_plan`` ``[group, period, step, value]``: per group with *cap_from_upper_level* and a CO2 limit row in this
    solve, per period of ``plan_steps`` (``plan_timesteps``: the steps of the periods of the solve's
    ``plans_to_lower_solve_periods``), the cumulative tonnes P[g,d,τ] from the solve's first step of the period to the
    end of step τ (:func:`~flextool.engine.preprocess.emit._co2_accumulators.co2_contributions`, every step, 0 where
    nothing is emitted), in step order.

    ``co2_plan_allowance`` ``[group, period, unused, carried, weight, years, total, position, at_end, above, rounding]``: per (g, d) of a
    ``co2_max_annual`` row, ``unused`` = M_per = max(0, RHS[g,d]·period_share[d] − P[g,d](end)) tonnes (RHS: the row's own
    right-hand side, ``core._co2._co2_annual_cap_with_carry``), ``carried`` = the tonnes that earlier solves realized in d, which
    that right-hand side has taken off, and ``above`` = max(0, P / period_share − RHS) / f_d_k, the tonnes a
    year above the cap in the unit of a fee ladder; per (g, d) of a plan period ``weight`` = what a tonne of it
    counts in the ``co2_max_cumulative`` rows (years_represented[d] / period_share[d], null in a period that counts nothing: an
    earlier solve realized hours that this one holds again) and ``years`` = years_represented[d]; with ``total`` true per
    (g, D) of a ``co2_max_cumulative`` row, ``unused`` = M_tot = max(0, RHS_tot[g,D] − Σ_{d ≤ D} weight[d]·E[g,d]) (E: the solve's
    tonnes of each period it holds; a forecast branch period left out) and ``carried`` = the represented realised CO2 up to
    the end of D, ``at_end`` = carried + max(RHS_tot, Σ weight · E) what may be emitted up to the end of D, ``above`` =
    max(0, Σ weight · E − RHS_tot) / F the tonnes above the cap in the unit of a fee ladder (F: the part of the years that this
    solve reaches).  ``rounding``: what the solver's tolerance leaves open in the plan of the period, tonnes, or up to the end
    of D, represented tonnes (``_co2_accumulators.rounding_of``).  ``position``: of the period in the order of time (null without
    a cumulative cap).
    Both empty (not None) when there are such groups but no step of a handed period (a stochastic solve without a
    realised branch of it)."""
    if flex_data is None or sol is None or plan_steps is None or plan_steps.height == 0:
        return None, None
    groups = plan_groups(provider)
    if not groups:
        return None, None
    period_rows = getattr(flex_data, "group_d_co2_capped", None)
    period_capped = (keys_utf8(period_rows.select("g", "d")).filter(pl.col("g").is_in(sorted(groups)))
                     if period_rows is not None and period_rows.height > 0 else None)
    total_rows = getattr(flex_data, "group_co2_max_cumulative", None)
    total_capped = (sorted(set(keys_utf8(total_rows.select("g"))["g"].to_list()) & groups)
                    if total_rows is not None and total_rows.height > 0 else [])
    planned_groups = sorted(set(period_capped["g"].to_list() if period_capped is not None else [])
                            | set(total_capped))
    if not planned_groups:
        return None, None

    from flextool.engine.model._common import branch_periods_inherit
    from flextool.engine.model._run_totals import forecast_paths
    from flextool.engine.model.core._co2 import co2_cumulative_limits
    from flextool.engine.preprocess.emit._co2_accumulators import co2_contributions, rounding_of

    contrib = keys_utf8(co2_contributions(flex_data, sol, work_folder=work_folder, provider=provider))
    per_step = (contrib.rename({"g": "group", "period": "d"}).filter(pl.col("group").is_in(planned_groups))
                .group_by("group", "d", "t").agg(pl.col("contribution").sum(), gross=pl.col("contribution").abs().sum()))
    from flextool.engine.preprocess._step_relations import step_position
    order = step_position(flex_data.dt).rename({"pos": "_i"})
    steps = (plan_steps.select(d=pl.col("period").cast(pl.Utf8), t=pl.col("step").cast(pl.Utf8)).unique()
             .join(order, on=["d", "t"], how="inner"))
    grid = pl.DataFrame({"group": planned_groups}).join(steps, how="cross")
    plan = (grid.join(per_step, on=["group", "d", "t"], how="left")
            .with_columns(pl.col("contribution").fill_null(0.0))
            .sort("group", "d", "_i")
            .with_columns(value=pl.col("contribution").cum_sum().over("group", "d"))
            .select("group", period="d", step="t", value="value"))
    if plan.height == 0:
        # Capped groups but no step of a handed period: a stochastic solve without a realised branch there.  The
        # empty plan tells the cascade so (solve._run_model._nested_co2.co2_plan_quota).
        return plan, pl.DataFrame(schema=_ALLOWANCE_SCHEMA)

    share = _period_values(flex_data.p_period_share)
    years = _period_values(getattr(flex_data, "p_years_represented_d", None))
    end = {(g, d): v for g, d, v in plan.group_by("group", "period", maintain_order=True)
           .agg(pl.col("value").last()).iter_rows()}
    rows: list[tuple] = []
    unused: dict[tuple[str, str], float] = {}
    above_period: dict[tuple[str, str], float] = {}
    before_solve: dict[tuple[str, str], float] = {}
    if period_capped is not None and period_capped.height > 0:
        from flextool.engine.model.core._co2 import _co2_annual_cap_with_carry

        rhs = keys_utf8(_co2_annual_cap_with_carry(flex_data).frame)
        part = _period_values(getattr(flex_data, "p_co2_f_d_k", None))
        tonnes = getattr(flex_data, "p_co2_cum_realized_tonnes", None)
        if tonnes is not None:
            before_solve = {(g, d): float(v) for g, d, v in keys_utf8(branch_periods_inherit(flex_data, tonnes.frame, ("g",)))
                            .select("g", "d", "value").iter_rows()}
        for g, d, value in rhs.select("g", "d", "value").iter_rows():
            if g in groups and (g, d) in end and value is not None and d in share:
                unused[(g, d)] = max(0.0, float(value) * share[d] - end[(g, d)])
                if (reached := part.get(d, 1.0)) > 0.0:
                    above_period[(g, d)] = max(0.0, end[(g, d)] / share[d] - float(value)) / reached
    rounding = {(g, d): rounding_of(sol, float(v)) for g, d, v in per_step.group_by("group", "d").agg(pl.col("gross").sum()).iter_rows()}
    limits = co2_cumulative_limits(flex_data) if total_capped else None
    for g, d in sorted(end):
        w = limits.counted.get(d) if limits is not None else None
        position = limits.order[g].index(d) if g in total_capped else None
        rows.append((g, d, unused.get((g, d)), before_solve.get((g, d), 0.0), w, years.get(d, 1.0), False, position, None,
                     above_period.get((g, d)), rounding.get((g, d), 0.0)))
    if limits is not None:
        branch = getattr(flex_data, "period_branch", None)
        branches = (set(keys_utf8(branch).filter(pl.col("d") != pl.col("d_upper"))["d"].to_list())
                    if branch is not None and branch.height > 0 else set())
        emitted = {(g, d): float(v) for g, d, v in per_step.group_by("group", "d").agg(pl.col("contribution").sum()).iter_rows()
                   if d not in branches}
        realized = getattr(flex_data, "p_co2_cum_realized_represented", None)
        carried = {(g, d): float(v) for g, d, v in keys_utf8(realized.frame).select("g", "d", "value").iter_rows()
                   } if realized is not None else {}
        # The realised branch is planned: where the paths differ, its own path comes last and stays.
        forecasts = forecast_paths(flex_data)
        by_path = sorted(limits.right.items(), key=lambda row: row[0].leaf not in forecasts)
        for (g, last), (t, right) in {(t.key[0], t.last): (t, right) for t, right in by_path}.items():
            if g in total_capped:
                planned = sum(limits.counted.get(d, 0.0) * emitted.get((g, d), 0.0) for d in t.periods)
                above = max(0.0, planned - right) / limits.reached[g] if limits.reached[g] > 0.0 else 0.0
                before = sum(carried.get((g, d), 0.0) for d in t.periods)
                rows.append((g, last, max(0.0, right - planned), before, None, None, True, len(t.periods) - 1,
                             before + max(right, planned), above,
                             sum(limits.counted.get(d, 0.0) * rounding.get((g, d), 0.0) for d in t.periods if d not in branches)))
    return plan, pl.DataFrame(rows, schema=_ALLOWANCE_SCHEMA, orient="row")
