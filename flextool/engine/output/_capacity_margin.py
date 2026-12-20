"""The capacity margin of each solve with investment periods: its per-solve tables and its run-log line.

At the per-roll write hook (:func:`flextool.engine.output._writer.write_outputs_for_solve`), while the solution is
live, :func:`write_capacity_margin_report` evaluates the solve's capacity-margin rows
(:func:`capacity_margin_report`) and

* writes ``output_raw/capacity_margin_report__<solve>.parquet`` (one row per group and investment period, at its
  binding step) and ``output_raw/capacity_margin_entity__<solve>.parquet`` (each unit's, connection's and node's
  contribution at that step).  They are kept per solve, over every investment period of the solve (look-ahead and
  forecast branch periods included), not filtered to the realized periods: :func:`read_capacity_margin_parts`
  concatenates them in solve order without dedup, so an invest solve's shortfall stays under its own name when a
  dispatch solve realizes the period;
* warns (W-0530, one line per solve) about the groups and periods with a shortfall (the slack is exactly 0
  within the solver's noise); the debug log has ``<group>, <period>: <X> MW at <t> (penalty <Y> M CUR)``
  for each.  The solve name tells a look-ahead period of one investment solve from the same period of the next.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.preprocess.params._cohorts import in_service
from flextool.engine.model import _balance_terms
from flextool.engine.model._common import _has_rows
from flextool.engine.model._group_slack import (
    _capacity_margin_branch_weight, _capacity_margin_periods, _counted_terms, _excluded_arcs, _names,
    capacity_margin_nodes, capacity_margin_rows, capacity_margin_storage_slack_nodes, capacity_margin_unit_arcs,
    has_capacity_margin, resolve_capacity_margin,
)

if TYPE_CHECKING:
    from polar_high import Solution

_logger = logging.getLogger(__name__)

REPORT_PREFIX = "capacity_margin_report"
ENTITY_PREFIX = "capacity_margin_entity"


def shortfalls(summary: pl.DataFrame) -> "dict[tuple[str, str], str]":
    """``{(group, period): "<X> MW at <t> (penalty <Y> M CUR)"}`` of the rows of ``summary``
    (:func:`capacity_margin_report`) with a shortfall (the slack, exactly 0 within the solver's noise:
    ``engine.output._solution_noise``)."""
    if summary.height == 0:
        return {}
    rows = summary.filter(pl.col("shortfall") > 0.0)
    return {(str(r["group"]), str(r["period"])):
            f"{r['shortfall']:.6g} MW at {r['binding_time']} (penalty {r['penalty_cost']:.6g} M CUR)"
            for r in rows.iter_rows(named=True)}


# ---------------------------------------------------------------------------
# The capacity margin's breakdown of a solution (outputs)

#: The classes of :func:`capacity_margin_report` (the ``class`` column of its per-entity frame) -> the summary
#: column they add to.  Each value is the class's signed contribution to the row's left-hand side [MW].
CAPACITY_MARGIN_CLASSES: dict[str, str] = {
    "firm": "firm", "vre": "vre", "storage": "storage_flow", "storage_slack": "storage_flow", "unit_by_flow": "unit_flow",
    "connection": "connections_net", "consumption": "consumption", "dumped": "dumped",
}


def _as_utf8(frame: "pl.DataFrame | pl.LazyFrame | None") -> "pl.DataFrame | None":
    """``frame`` collected, its key columns (all but ``value``) cast to Utf8; None when absent."""
    if frame is None:
        return None
    frame = frame.collect() if isinstance(frame, pl.LazyFrame) else frame
    return frame.with_columns(*(pl.col(c).cast(pl.Utf8) for c in frame.columns if c != "value"))


def _param_utf8(param, cols: tuple[str, ...], alias: str) -> "pl.DataFrame | None":
    """``param``'s frame as ``(*cols, alias)``, keys Utf8 and the value Float64; None when absent."""
    frame = _as_utf8(None if param is None else param.frame)
    if frame is None or any(c not in frame.columns for c in cols):
        return None
    return frame.select(*cols, pl.col("value").cast(pl.Float64).alias(alias))


def _invest_units(d, sol, var: str, edd: "pl.DataFrame | None", d_col: str) -> "pl.DataFrame | None":
    """``(p, d, value)``: Σ_{d′} ``var``[p,d′] over ``edd`` (p | e, d′ = ``d_col``, d) at the solution (the
    Σ_{d′} v_invest_p / v_divest_p of the row, :func:`_invest_change`); None without either."""
    if edd is None or edd.height == 0 or var not in getattr(sol, "_vars", {}):
        return None
    edd = _as_utf8(edd.rename({"e": "p"}) if "e" in edd.columns else edd)
    val = _as_utf8(sol.value(var)).rename({"d": d_col})
    out = (edd.join(val, on=["p", d_col], how="inner")
           .sort("p", "d", d_col)  # fixed summation order (the join leaves row order unspecified)
           .group_by("p", "d", maintain_order=True).agg(pl.col("value").cast(pl.Float64).sum()))
    return out if out.height > 0 else None


def with_units_in_service(d, sol, frame: pl.DataFrame) -> pl.DataFrame:
    """``frame`` (Utf8 ``p``, ``d`` columns) with the columns ``exist``, ``inv`` and ``div`` of each process at the
    solution, in units of unitsize (null where none): existing_count, Σ v_invest_p of the investments in service, and
    Σ v_divest_p of the retirements counting in d + v_divested_built_p (model-built capacity retired so far) −
    v_extended_p (life extensions in service); the capacity in service is exist + inv − div."""
    units = _param_utf8(d.p_process_existing_count, ("p", "d"), "exist")
    units = units if units is not None else pl.DataFrame(schema={"p": pl.Utf8, "d": pl.Utf8, "exist": pl.Float64})
    frames = in_service(d)
    inv = _invest_units(d, sol, "v_invest_p", frames.alive, "d_invest")
    div = _invest_units(d, sol, "v_divest_p", frames.retired_p, "d_divest")
    if "v_divested_built_p" in getattr(sol, "_vars", {}):
        # The model-built capacity retired so far (_retire_built): already per (p, d).
        built = _as_utf8(sol.value("v_divested_built_p")).select("p", "d", pl.col("value").cast(pl.Float64))
        div = built if div is None else (pl.concat([div, built]).group_by("p", "d", maintain_order=True)
                                            .agg(pl.col("value").sum()))
    if "v_extended_p" in getattr(sol, "_vars", {}):
        # The life extensions in service (_extend): capacity of their own, already per (p, d).
        kept = (_as_utf8(sol.value("v_extended_p"))
                .select("p", "d", value=-pl.col("value").cast(pl.Float64)))
        div = kept if div is None else (pl.concat([div, kept]).group_by("p", "d", maintain_order=True)
                                           .agg(pl.col("value").sum()))
    out = frame.join(units, on=["p", "d"], how="left")
    for part, alias in ((inv, "inv"), (div, "div")):
        part = part if part is not None else pl.DataFrame(schema={"p": pl.Utf8, "d": pl.Utf8, "value": pl.Float64})
        out = out.join(part.rename({"value": alias}), on=["p", "d"], how="left")
    return out


def _row_duals(sol, family: str, step: str) -> "pl.DataFrame | None":
    """``(g, d, <step>, dual)`` (Utf8 keys) of the rows ``family[g,d,step]``; None without the family.  The key
    is split from the right, so a group name may hold a comma; quotes (a timestamp step) are stripped."""
    try:
        raw = sol.constraint_dual(family)
    except KeyError:
        return None
    if raw is None or raw.height == 0 or "key" not in raw.columns:
        return None
    parts = raw.select(pl.col("key").cast(pl.Utf8).str.extract_groups(r"^(.*),([^,]*),([^,]*)$").alias("k"),
                       pl.col("dual").cast(pl.Float64)).unnest("k")
    names = parts.columns[:3]
    return (parts.drop_nulls(names)
            .select(*(pl.col(c).str.strip_chars("'").alias(a) for c, a in zip(names, ("g", "d", step))), "dual"))


def capacity_margin_report(d, sol, *, scale_the_objective: "float | None" = None,
                           duals_valid: bool = True) -> "tuple[pl.DataFrame, pl.DataFrame] | None":
    """The capacity margin of a solved solve, per group and investment period, at the row's binding step:
    ``(summary, entity)``; None when the solve has no capacity margin.

    One evaluation of the row's terms at the solution, from the class frames the row is built from
    (:func:`capacity_margin_unit_arcs`, :func:`_counted_terms`, ``_balance_terms.balance_flow_values``):

        firm, vre   = Σ_{arcs of F(g) / V(g)} (existing_count + Σ invest − Σ divest − divested_built + extended)
                      · unitsize · κ   (per unit; divested_built the model-built capacity retired so far, extended
                      the life extensions in service)
        storage_flow, unit_flow, connections_net, consumption
                    = the B¬FV terms of the storage-backed units' output, the other by-flow unit outputs
                      (converters inside g, conversion_flow_coeff 0), the connections (both ends, reverse
                      flows) and the unit inputs from N(g), each signed as in the node balance
        dumped      = − Σ_{n ∈ N(g)} vq_state_down
        counted     = the sum of these (the row's left-hand side without the slack)
        requirement = M + demand,  demand = Σ_{n ∈ N(g)} −inflow_real / Δt
        deficit[t]  = requirement − counted (0 within the floors of the counted terms, process_outputs._solver_noise);
                      binding step = argmax_t deficit (the first of equal ones)
        shortfall   = vq_capacity_margin · group_capacity_for_scaling   (= max(0, max_t deficit) at the optimum;
                      the slack exactly 0 within the solver's noise, engine.output._solution_noise)
        penalty_cost = shortfall · penalty_capacity_margin · 1000 · inflation_op / 1e6                 [M CUR]
        capacity_price = Σ_t dual(capacityMargin[g,d,t]) · icap / s / (1000 · inflation_op · bw)      [CUR/kW/a]

    A group whose row is one row per coarse step (the row rule) is evaluated at the Δt-weighted mean of each coarse
    step (weights ``w`` of ``coarse_row_partition``), as its LP row is; its binding step is the coarse step's first
    fine step.  ``penalty_cost`` follows the output cost tables (``calc_slacks``: the run's operations inflation, no
    branch weight).  ``capacity_price`` is the shadow price of the margin: it equals penalty_capacity_margin while
    there is a shortfall, and is null when the duals are not valid (``duals_valid`` False, a MIP).

    ``summary``: ``(group, period, binding_time, margin, peak_demand, demand, requirement, firm, vre, storage_flow,
    unit_flow, connections_net, consumption, dumped, counted, shortfall, penalty_cost, capacity_price)`` [MW
    unless named above], ``binding_time`` the binding step.
    ``entity``: ``(group, period, binding_time, class, entity, value)``: each entity's contribution at the binding step
    (``class`` of :data:`CAPACITY_MARGIN_CLASSES`; ``entity`` a unit, connection or, for ``dumped``, a node); its
    values sum to ``counted``.
    """
    if not has_capacity_margin(d) or "vq_capacity_margin" not in getattr(sol, "_vars", {}):
        return None
    resolve_capacity_margin(d)
    dt_inv = d.dt.join(_capacity_margin_periods(d), on="d", how="semi")
    from flextool.engine.preprocess._step_relations import step_position

    steps = step_position(dt_inv).rename({"pos": "__order"})
    groups = pl.DataFrame({"g": _names(d.groupCapacityMargin, "g")}, schema={"g": pl.Utf8})
    gn = capacity_margin_nodes(d)
    gn_u = _as_utf8(gn) if gn is not None else pl.DataFrame(schema={"g": pl.Utf8, "n": pl.Utf8})
    contrib: list[pl.DataFrame] = []
    cols = ["g", "d", "t", "cls", "entity", "value", "floor"]
    from flextool.engine.output._solution_noise import family_threshold

    # F and V: the counted arcs at capacity.
    arcs, kappa = _counted_terms(d, gn, dt_inv)
    if arcs is not None:
        kap = _as_utf8(kappa.frame).rename({"value": "kappa"})
        cap = with_units_in_service(d, sol, kap)
        cls = (capacity_margin_unit_arcs(d).filter(pl.col("cls").is_in(["firm", "vre"]))
               .select("g", "p", "source", "sink", "cls").unique(["g", "p", "source", "sink"]))
        us = _param_utf8(d.p_unitsize, ("p",), "us")
        decisions = sum(family_threshold(sol, f) for f in ("v_invest_p", "v_divest_p", "v_divest_built_p",
                                                           "v_extend_p"))
        cap = (cap.join(us, on="p", how="inner").join(cls, on=["g", "p", "source", "sink"], how="inner")
               .with_columns(value=(pl.col("exist").fill_null(0.0) + pl.col("inv").fill_null(0.0)
                                    - pl.col("div").fill_null(0.0)) * pl.col("us") * pl.col("kappa"),
                             floor=(pl.col("us") * pl.col("kappa")).abs() * decisions))
        contrib.append(cap.select("g", "d", "t", "cls", pl.col("p").alias("entity"), "value", "floor"))

    # B¬FV: the other flows at N(g), by their value.
    if gn is not None:
        flows = _balance_terms.balance_flow_values(d, sol, group_nodes=gn, exclude_arcs=_excluded_arcs(d, gn, arcs),
                                                   with_floor=True)
        flows = flows.join(steps.select("d", "t"), on=["d", "t"], how="semi")
        unit_names = _names(getattr(d, "process_unit", None), "p")
        by_flow = capacity_margin_unit_arcs(d)
        by_flow = (by_flow.filter(~pl.col("cls").is_in(["firm", "vre"]))
                   .select("g", "p", "source", "sink", pl.col("cls").alias("__ucls"))
                   if by_flow is not None else pl.DataFrame(schema={c: pl.Utf8 for c in
                                                                    ("g", "p", "source", "sink", "__ucls")}))
        flows = flows.join(by_flow.unique(["g", "p", "source", "sink"]), on=["g", "p", "source", "sink"],
                           how="left")
        is_unit = pl.col("p").is_in(unit_names)
        flows = flows.with_columns(cls=pl.when(~is_unit).then(pl.lit("connection"))
                                   .when(pl.col("term") != "sink_flow").then(pl.lit("consumption"))
                                   .when(pl.col("__ucls") == "storage").then(pl.lit("storage"))
                                   .otherwise(pl.lit("unit_by_flow")))
        contrib.append(flows.select("g", "d", "t", "cls", pl.col("p").alias("entity"), "value", "floor"))
        if "vq_state_down" in getattr(sol, "_vars", {}):
            dump = _as_utf8(sol.value("vq_state_down")).join(gn_u, on="n", how="inner")
            dump = dump.join(steps.select("d", "t"), on=["d", "t"], how="semi")
            contrib.append(dump.select("g", "d", "t", pl.lit("dumped").alias("cls"), pl.col("n").alias("entity"),
                                       (0.0 - pl.col("value").cast(pl.Float64)).alias("value"),
                                       pl.lit(family_threshold(sol, "vq_state_down")).alias("floor")))
    # The slack energy of the storage nodes feeding g, taken back at every step (÷ Δt).
    pairs = capacity_margin_storage_slack_nodes(d)
    if pairs is not None and "v_capacity_margin_slack_energy" in getattr(sol, "_vars", {}):
        energy = _as_utf8(sol.value("v_capacity_margin_slack_energy")).select(
            "n", "d", pl.col("value").cast(pl.Float64).alias("energy"))
        sd = _param_utf8(d.p_step_duration, ("d", "t"), "dt")
        se = (pairs.join(energy, on="n", how="inner").join(steps.select("d", "t"), on="d", how="inner")
              .join(sd, on=["d", "t"], how="inner"))
        contrib.append(se.select("g", "d", "t", pl.lit("storage_slack").alias("cls"), pl.col("n").alias("entity"),
                                 (0.0 - pl.col("energy") / pl.col("dt")).alias("value"),
                                 (family_threshold(sol, "v_capacity_margin_slack_energy") / pl.col("dt").abs())
                                 .alias("floor")))
    contrib_df = (pl.concat([c.select(cols) for c in contrib]) if contrib
                  else pl.DataFrame(schema={**{c: pl.Utf8 for c in cols[:-2]}, "value": pl.Float64,
                                            "floor": pl.Float64}))
    # Fixed summation order: an entity's rows (several arcs / terms) carry nothing beyond the value to
    # order them by, so the value itself breaks the tie (equal rows add the same whatever their order).
    contrib_df = (contrib_df.join(groups, on="g", how="semi")
                  .sort("g", "d", "t", "cls", "entity", "value")
                  .group_by("g", "d", "t", "cls", "entity", maintain_order=True)
                  .agg(pl.col("value").sum(), pl.col("floor").sum()))

    # The requirement per step: M + the real demand of N(g); a (g, d) without a row (margin -inf) is not reported.
    base = groups.join(steps, how="cross")
    cm_rows = capacity_margin_rows(d)
    cm_keys = (_as_utf8(cm_rows.select("g", "d")) if cm_rows is not None
               else pl.DataFrame(schema={"g": pl.Utf8, "d": pl.Utf8}))
    base = base.join(cm_keys, on=["g", "d"], how="semi")
    margin = _param_utf8(d.pdGroup_capacity_margin, ("g", "d"), "margin")
    base = (base.join(margin, on=["g", "d"], how="left") if margin is not None
            else base.with_columns(margin=pl.lit(None, dtype=pl.Float64)))
    base = base.with_columns(pl.col("margin").fill_null(0.0))
    inflow = _param_utf8(getattr(d, "pdtNodeInflow_per_step", None), ("n", "d", "t"), "inflow")
    if inflow is not None and gn_u.height > 0:
        dem = (gn_u.join(inflow, on="n", how="inner").sort("g", "d", "t", "n")
               .group_by("g", "d", "t", maintain_order=True)
               .agg((-pl.col("inflow")).sum().alias("demand")))
        base = base.join(dem, on=["g", "d", "t"], how="left")
    else:
        base = base.with_columns(demand=pl.lit(None, dtype=pl.Float64))
    base = base.with_columns(pl.col("demand").fill_null(0.0))

    # The row rule: a coarse group's rows are the Δt-weighted means of its coarse steps.
    part = None
    if _has_rows(getattr(d, "process_coarse_step", None)):
        from flextool.engine.preprocess.flex_data import coarse_row_partition

        part = coarse_row_partition(d, "capacity_margin")
        part = None if part is None or part.height == 0 else part.select(
            *(pl.col(c).cast(pl.Utf8) for c in ("g", "d", "b_first", "t")), pl.col("w").cast(pl.Float64))
    if part is not None:
        def coarse(frame: pl.DataFrame, keys: list[str], values: list[str]) -> pl.DataFrame:
            j = frame.join(part, on=["g", "d", "t"], how="left")
            fine = j.filter(pl.col("b_first").is_null()).select(frame.columns)
            agg = (j.filter(pl.col("b_first").is_not_null())
                   .sort(*keys)  # unique per row: a fixed summation order over the fine steps
                   .group_by(*[k for k in keys if k != "t"], "b_first", maintain_order=True)
                   .agg(*((pl.col(v) * pl.col("w")).sum().alias(v) for v in values))
                   .rename({"b_first": "t"}))
            return pl.concat([fine, agg.select(frame.columns)])
        contrib_df = coarse(contrib_df, ["g", "d", "t", "cls", "entity"], ["value", "floor"])
        base = base.drop("__order")
        base = coarse(base, ["g", "d", "t"], ["margin", "demand"]).join(steps, on=["d", "t"], how="left")

    sums = (contrib_df.with_columns(col=pl.col("cls").replace_strict(CAPACITY_MARGIN_CLASSES, default=None))
            .sort("g", "d", "t", "col", "cls", "entity")  # fixed summation order
            .group_by("g", "d", "t", "col", maintain_order=True).agg(pl.col("value").sum()))
    wide = base.with_columns(requirement=pl.col("margin") + pl.col("demand"))
    class_cols = list(dict.fromkeys(CAPACITY_MARGIN_CLASSES.values()))
    for col in class_cols:
        wide = wide.join(sums.filter(pl.col("col") == col).select("g", "d", "t", pl.col("value").alias(col)),
                         on=["g", "d", "t"], how="left").with_columns(pl.col(col).fill_null(0.0))
    wide = wide.with_columns(counted=pl.sum_horizontal(class_cols))
    # A deficit within the floors of the counted terms is 0 (process_outputs._solver_noise), so steps where the
    # margin binds tie and the first of them is the binding step, not the one the solver's noise favours.
    from flextool.process_outputs._solver_noise import snap_within_expr

    floor = (contrib_df.group_by("g", "d", "t").agg(pl.col("floor").sum().alias("__floor")))
    wide = (wide.join(floor, on=["g", "d", "t"], how="left")
            .with_columns(__deficit=snap_within_expr(pl.col("requirement") - pl.col("counted"), pl.col("__floor")))
            .drop("__floor"))
    binding = (wide.sort("g", "d", "__deficit", "__order", descending=[False, False, True, False])
               .unique(["g", "d"], keep="first", maintain_order=True))

    # The slack, its penalty and the shadow price.
    vq = _as_utf8(sol.value("vq_capacity_margin")).select("g", "d", pl.col("value").cast(pl.Float64).alias("vq"))
    gcs = _param_utf8(d.p_group_capacity_for_scaling, ("g", "d"), "gcs")
    pen = _param_utf8(d.pdGroup_penalty_capacity_margin, ("g", "d"), "penalty")
    infl_run_param = getattr(d, "p_inflation_op_run", None)
    infl_run = _param_utf8(infl_run_param if infl_run_param is not None else d.p_inflation_op, ("d",), "infl_run")
    infl = _param_utf8(d.p_inflation_op, ("d",), "infl")
    peak = _param_utf8(getattr(d, "pdGroup_peak_demand", None), ("g", "d"), "peak_demand")
    out = binding.join(vq, on=["g", "d"], how="left").join(gcs, on=["g", "d"], how="left")
    # The slack is exactly 0 within the solver's noise where the solution is read (engine.output._solution_noise).
    out = out.with_columns(shortfall=pl.col("vq").fill_null(0.0) * pl.col("gcs").fill_null(1.0) + 0.0)
    for frame, on in ((pen, ["g", "d"]), (infl_run, ["d"]), (infl, ["d"]), (peak, ["g", "d"])):
        if frame is not None:
            out = out.join(frame, on=on, how="left")
    for c in ("penalty", "infl_run", "infl", "peak_demand"):
        if c not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    out = out.with_columns(penalty_cost=pl.col("shortfall") * pl.col("penalty").fill_null(0.0) * 1000.0
                           * pl.col("infl_run").fill_null(1.0) / 1e6)
    price = None
    if duals_valid:
        duals = [f for f in (_row_duals(sol, "capacityMargin", "t"), _row_duals(sol, "capacityMargin_coarse", "t"))
                 if f is not None]
        if duals:
            bw = _capacity_margin_branch_weight(d)
            bw_u = (_param_utf8(bw, ("d",), "bw") if bw is not None
                    else pl.DataFrame(schema={"d": pl.Utf8, "bw": pl.Float64}))
            icap = _param_utf8(d.p_inv_group_cap, ("g", "d"), "icap")
            s_obj = 1.0 if scale_the_objective is None or scale_the_objective <= 0 else float(scale_the_objective)
            price = (pl.concat(duals).sort("g", "d", "t", "dual")  # fixed summation order
                     .group_by("g", "d", maintain_order=True).agg(pl.col("dual").sum())
                     .join(icap, on=["g", "d"], how="left").join(infl, on="d", how="left")
                     .join(bw_u, on="d", how="left")
                     .with_columns(capacity_price=pl.col("dual") * pl.col("icap") / s_obj
                                   / (1000.0 * pl.col("infl").fill_null(1.0) * pl.col("bw").fill_null(1.0)))
                     .select("g", "d", "capacity_price"))
    out = (out.join(price, on=["g", "d"], how="left") if price is not None
           else out.with_columns(capacity_price=pl.lit(None, dtype=pl.Float64)))
    out = out.sort("g", "__order")
    # + 0.0 turns a −0.0 (a negated zero term) into 0.0.
    measures = ["margin", "peak_demand", "demand", "requirement", *class_cols, "counted", "shortfall",
                "penalty_cost", "capacity_price"]
    summary = out.select(pl.col("g").alias("group"), pl.col("d").alias("period"), pl.col("t").alias("binding_time"),
                         *((pl.col(c) + 0.0).alias(c) for c in measures))
    # The nodes that dumped nothing and the storage nodes whose slack made nothing are left out of the entity table.
    quiet = pl.col("cls").is_in(["dumped", "storage_slack"]) & (pl.col("value") == 0.0)
    entity = (contrib_df.filter(~quiet).with_columns(pl.col("value") + 0.0)
              .join(out.select("g", "d", "t", "__order"), on=["g", "d", "t"], how="inner")
              .sort("g", "__order", "cls", "entity")
              .select(pl.col("g").alias("group"), pl.col("d").alias("period"), pl.col("t").alias("binding_time"),
                      pl.col("cls").alias("class"), "entity", "value"))
    return summary, entity


def write_capacity_margin_report(sol: "Solution", flex_data, *, output_dir: Path, solve_name: str,
                                 scale_the_objective: "float | None" = None) -> "tuple[pl.DataFrame, pl.DataFrame] | None":
    """Evaluate, persist and print the capacity margin of one solve (module docstring); returns ``(summary,
    entity)`` with a leading ``solve`` column, or None when the solve has no capacity margin."""
    from flextool.engine.output._horizon_dump import _duals_valid

    if flex_data is None or sol is None:
        return None
    report = capacity_margin_report(flex_data, sol, scale_the_objective=scale_the_objective,
                                    duals_valid=_duals_valid(sol))
    if report is None:
        return None
    summary, entity = (frame.select(pl.lit(solve_name, dtype=pl.Utf8).alias("solve"), pl.all()) for frame in report)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.write_parquet(output_dir / f"{REPORT_PREFIX}__{solve_name}.parquet")
    entity.write_parquet(output_dir / f"{ENTITY_PREFIX}__{solve_name}.parquet")
    found = shortfalls(summary)
    if found:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0530", list(found), solve=solve_name, details=found)
    return summary, entity


def read_capacity_margin_parts(output_dir: Path, prefix: str, solve_order: "dict[str, int] | None" = None
                               ) -> "pl.DataFrame | None":
    """The per-solve parquets ``<prefix>__<solve>.parquet`` of ``output_dir`` concatenated in solve order (no
    dedup: each solve keeps its own rows); None without any."""
    parts = sorted(Path(output_dir).glob(f"{prefix}__*.parquet"))
    if not parts:
        return None
    frames = [pl.read_parquet(p) for p in parts]
    frames = [f for f in frames if f.height > 0]
    if not frames:
        return None
    order = solve_order or {}
    frames.sort(key=lambda f: order.get(str(f["solve"][0]), -1))
    return pl.concat(frames, how="vertical_relaxed")
