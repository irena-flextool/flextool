"""The CO2 plan of an upper solve and the limits of the rolls that follow it (``co2_max_nested_method``
*cap_from_upper_level*): the per-solve parts of the result table ``group__co2_plan__period__t``.

At the per-roll write hook (:func:`flextool.engine.output._writer.write_outputs_for_solve`), while the solution is
live, :func:`write_co2_plan_report` writes ``output_raw/co2_plan_report__<solve>.parquet``, long rows ``[solve,
group, period, time, parameter, value]``:

* ``planned`` — in a solve that hands a CO2 plan: the cumulative tonnes from the start of the period to the end of
  each step (``SolveHandoff.co2_plan``, :func:`~flextool.engine.preprocess.flex_data._handoff_co2.co2_plan`);
* ``limit`` — in a roll whose ``co2_max_annual`` follows a plan: the tonnes the roll may have emitted in the period
  by its horizon end (Q_per, ``p_co2_plan_quota_annual``), at its last step of the period;
* ``limit_cumulative`` — the same for ``co2_max_cumulative`` (Q_tot, represented tonnes: each period's tonnes ×
  years_represented / period_share), at the roll's last step: the smallest one where the cap has a total per period;
* ``realised`` — in such a roll: the cumulative realised tonnes of the period at the end of each realised step (the
  tonnes earlier solves realised plus this roll's).

``process_outputs.read_variables`` concatenates them in solve order
(``_capacity_margin.read_capacity_margin_parts``) for ``process_outputs.out_ancillary.co2_plan``."""
from __future__ import annotations

from pathlib import Path

import polars as pl
from flextool.engine.input._axis_enums import keys_utf8

REPORT_PREFIX = "co2_plan_report"
_SCHEMA = {"solve": pl.Utf8, "group": pl.Utf8, "period": pl.Utf8, "time": pl.Utf8, "parameter": pl.Utf8,
           "value": pl.Float64}


def co2_plan_report(sol, flex_data, *, solve_name: str, provider, work_folder: Path) -> "pl.DataFrame | None":
    """The rows of ``co2_plan_report__<solve>.parquet`` (module docstring); None when there are none."""
    from flextool.engine.model._run_totals import branch_anchors
    from flextool.engine.preprocess.emit._co2_accumulators import co2_contributions
    from flextool.engine.preprocess.flex_data._handoff_co2 import co2_plan, plan_groups

    groups = plan_groups(provider)
    if not groups or flex_data is None or sol is None:
        return None
    parts: list[pl.DataFrame] = []
    plan_steps = provider.get("solve_data/plan_timesteps") if provider.has("solve_data/plan_timesteps") else None
    plan, _allowance = co2_plan(flex_data, sol, work_folder=work_folder, provider=provider, plan_steps=plan_steps)
    if plan is not None and plan.height > 0:
        parts.append(plan.select("group", "period", time="step", parameter=pl.lit("planned"), value="value"))

    quota_per = getattr(flex_data, "p_co2_plan_quota_annual", None)
    quota_tot = getattr(flex_data, "p_co2_plan_quota_cumulative", None)
    if quota_per is not None or quota_tot is not None:
        from flextool.engine.preprocess._step_relations import step_position

        order = step_position(flex_data.dt).rename({"pos": "_i"})
        last = order.group_by("d").agg(pl.col("t").sort_by("_i").last(), pl.col("_i").max())
        following: set[str] = set()
        if quota_per is not None:
            q = keys_utf8(quota_per.frame).select("g", "d", "value")
            following |= set(q["g"].to_list())
            parts.append(q.join(last, on="d", how="inner").select(
                group="g", period="d", time="t", parameter=pl.lit("limit"), value="value"))
        if quota_tot is not None:
            # The smallest of the totals that count the roll's last step (a total before it limits what is done by now).
            end = last.sort("_i").tail(1)
            place = {row: k for k, row in enumerate(keys_utf8(flex_data.co2_period_order).select("g", "d").iter_rows())}
            at = branch_anchors(flex_data).get(end["d"][0], end["d"][0])
            q = pl.DataFrame([row for row in keys_utf8(quota_tot.frame).select("g", "d", "value").iter_rows()
                              if place[row[:2]] >= place[row[0], at]], schema=["g", "d", "value"], orient="row")
            q = q.group_by("g", maintain_order=True).agg(pl.col("value").min())
            following |= set(q["g"].to_list())
            parts.append(q.join(end, how="cross").select(
                group="g", period="d", time="t", parameter=pl.lit("limit_cumulative"), value="value"))
        realized = getattr(flex_data, "realized_dispatch", None)
        if realized is not None and realized.height > 0:
            dt = keys_utf8(realized.select(realized.columns[0], realized.columns[1])).rename(
                {realized.columns[0]: "d", realized.columns[1]: "t"}).unique()
            contrib = keys_utf8(co2_contributions(flex_data, sol, work_folder=work_folder, provider=provider))
            per_step = (contrib.filter(pl.col("g").is_in(sorted(following)))
                        .rename({"period": "d"}).group_by("g", "d", "t").agg(pl.col("contribution").sum()))
            carry = getattr(flex_data, "p_co2_cum_realized_tonnes", None)
            before = (keys_utf8(carry.frame).select("g", "d", before="value") if carry is not None
                      else pl.DataFrame(schema={"g": pl.Utf8, "d": pl.Utf8, "before": pl.Float64}))
            grid = pl.DataFrame({"g": sorted(following)}).join(dt.join(order, on=["d", "t"], how="inner"),
                                                                 how="cross")
            done = (grid.join(per_step, on=["g", "d", "t"], how="left")
                    .join(before, on=["g", "d"], how="left")
                    .with_columns(pl.col("contribution").fill_null(0.0), pl.col("before").fill_null(0.0))
                    .sort("g", "_i")
                    .with_columns(value=pl.col("before") + pl.col("contribution").cum_sum().over("g", "d")))
            parts.append(done.select(group="g", period="d", time="t", parameter=pl.lit("realised"),
                                     value="value"))
    if not parts:
        return None
    out = pl.concat([p.with_columns(pl.col("value").cast(pl.Float64)) for p in parts], how="vertical")
    return out.select(pl.lit(solve_name, dtype=pl.Utf8).alias("solve"), pl.all()).cast(_SCHEMA)


def write_co2_plan_report(sol, flex_data, *, output_dir: Path, solve_name: str, provider,
                          work_folder: Path) -> "Path | None":
    """Write ``co2_plan_report__<solve>.parquet`` (module docstring); None (no file) when there are no rows."""
    rows = co2_plan_report(sol, flex_data, solve_name=solve_name, provider=provider, work_folder=work_folder)
    if rows is None or rows.height == 0:
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{REPORT_PREFIX}__{solve_name}.parquet"
    rows.write_parquet(path)
    return path
