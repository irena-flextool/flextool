"""The reserve requirement of each reserve group: its per-solve tables and the run-log line of a broken check.

At the per-roll write hook (:func:`flextool.engine.output._writer.write_outputs_for_solve`), while the solution is
live, :func:`write_reserve_report` evaluates the solve's reserve requirement rows
(:func:`reserve_requirement_report`) and

* writes the report ``reserve_group`` (one row per reserve, direction, group and step: the
  requirement of each method, the binding row, the reserve provided and counted, the shortfall) and
  the report ``reserve_group_provider`` (each provider's counted reserve), filtered to the steps
  the solve realizes.  :func:`read_reserve_report_parts` unions them over the solves, a step taken from the last
  solve that realizes it (as the other per-step outputs);
* prints one line per group step whose shortfall does not match its largest deficit (the row evaluation and the LP
  disagree), at most :data:`MAX_CHECK_LINES` per solve and then a count of the rest::

      reserve requirement check: solve <s>, reserve <r> <ud>, group <g>, step (<d>, <t>): deficit <X> MW, shortfall <Y> MW

  ``print(flush=True)``: the solve site's logger output does not reach the console.  An accepted near-optimal
  solve (an interior point without crossover) can miss the tolerance without being wrong: its lines say so and
  are logged as a warning, not an error.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import keys_utf8, non_value_utf8

from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.model import _dc_power_flow, _reserve_market
from flextool.engine.model._common import _connection_procs, _has_rows
from flextool.engine.model._non_anticipativity import reference_forecasts
from flextool.engine.model._reserve import (
    _back_arcs, _group_nodes, _n_1_failing, _providers_by_group, group_demand_requirement, reserve_penalty,
    reserve_shortfall_scale,
)

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.process_outputs.roll_store import RollBlock, StoredRolls

_logger = logging.getLogger(__name__)

REPORT_PREFIX = "reserve_group"
PROVIDER_PREFIX = "reserve_group_provider"
#: The row keys of each raw frame below the solve; the step is (period, time).
REPORT_KEYS = ("reserve", "updown", "node_group", "period", "time")
PROVIDER_KEYS = ("reserve", "updown", "node_group", "process", "node", "period", "time")


#: The provider frame of the steps a solve realizes, the one the variable writer filters by
#: (:func:`flextool.process_outputs.read_highs_solution._index._load_realized_list`).
REALIZED_DISPATCH_KEY = "solve_data/realized_dispatch"


def _realized_steps(flex_data, provider=None) -> "pl.DataFrame | None":
    """``(period, time)`` of the steps the solve realizes, Utf8: the provider's ``solve_data/realized_dispatch``
    (as the variable writer; empty for a forecast fan solve that realizes no step), else
    ``flex_data.realized_dispatch``; both are keyed ``(period, step)``.  None when neither says (every step is
    kept)."""
    rd = provider.get(REALIZED_DISPATCH_KEY) if provider is not None and provider.has(REALIZED_DISPATCH_KEY) else None
    if rd is None:
        rd = getattr(flex_data, "realized_dispatch", None)
    if rd is None:
        return None
    if rd.height == 0:
        return pl.DataFrame(schema={"period": pl.Utf8, "time": pl.Utf8})
    time_col = "step" if "step" in rd.columns else "time"
    return rd.select(pl.col("period").cast(pl.Utf8), pl.col(time_col).cast(pl.Utf8).alias("time")).unique()


#: The most broken-check lines one solve prints; the rest are counted in one closing line.
MAX_CHECK_LINES = 10


def check_lines(violations: pl.DataFrame, solve_name: str, *, near_optimal: bool) -> list[str]:
    """The run-log lines of the broken checks ``violations`` (:func:`reserve_requirement_report`): the first
    :data:`MAX_CHECK_LINES` group steps, then ``... and N more group steps`` for the rest."""
    note = " (accepted near-optimal solve)" if near_optimal else ""
    lines = [f"reserve requirement check: solve {solve_name}, reserve {r['reserve']} {r['updown']}, group "
             f"{r['node_group']}, step ({r['period']}, {r['time']}): deficit {max(r['deficit'], 0.0):.6g} MW, "
             f"shortfall {r['shortfall']:.6g} MW{note}"
             for r in violations.head(MAX_CHECK_LINES).iter_rows(named=True)]
    if violations.height > MAX_CHECK_LINES:
        lines.append(f"reserve requirement check: solve {solve_name}: ... and "
                     f"{violations.height - MAX_CHECK_LINES} more group steps{note}")
    return lines


# ---------------------------------------------------------------------------
# Output: the requirement rows evaluated at the solution

#: The requirement methods in the tie-break order of the binding row (the first of equal deficits).
REQUIREMENT_METHODS = ("timeseries", "dynamic", "n_1")
_GROUP_STEP = ["r", "ud", "g", "d", "t"]
#: A deficit check fails above ``REPORT_TOLERANCE · max(1, need)`` MW (an absolute floor of 1e-6 MW), need = the requirement of the row itself in the step, not the
#: largest that the group could have: the tolerance of a consistency check between the LP's shortfall and the deficit rebuilt from the requirement rows
#: (a warning gate, like the solve acceptance), not a noise floor of a reported value.
REPORT_TOLERANCE = 1e-6


def _frame_u8(frame: "pl.DataFrame | pl.LazyFrame | None") -> "pl.DataFrame | None":
    """``frame`` collected, its key columns (all but ``value``) Utf8 and ``value`` Float64; None when absent."""
    if frame is None:
        return None
    frame = non_value_utf8(frame.collect() if isinstance(frame, pl.LazyFrame) else frame)
    return frame.with_columns(pl.col("value").cast(pl.Float64)) if "value" in frame.columns else frame


def _sol_values(sol, d, name: str, processes: "list[str] | None" = None) -> "pl.DataFrame | None":
    """``name``'s values on every solve step (a coarse process's on each fine step, as the requirement rows read
    them: ``engine.output._coarse_flows.var_values``), Utf8 keys; None without the variable or rows.  With
    ``processes``, only the rows of those ``p`` (filtered before the keys are cast)."""
    from flextool.engine.output._coarse_flows import var_values

    frame = var_values(sol, d, name)
    if frame is not None and processes is not None:
        frame = frame.filter(pl.col("p").cast(pl.Utf8).is_in(processes))
    if frame is None or frame.height == 0:
        return None
    return _frame_u8(frame)


def _param_on_dt(param, d, keys: list[str], alias: str) -> "pl.DataFrame | None":
    """``param`` on the solve steps (``promote_param_to_dt``) as ``(*keys, alias)``, Utf8 keys; None without it."""
    if param is None:
        return None
    frame = _frame_u8(promote_param_to_dt(param, d.dt))
    return frame.select(*keys, pl.col("value").alias(alias))


def _flows_at_nodes(d, sol, processes: list[str]) -> pl.DataFrame:
    """``(p, n, kind, d, t, value)``: the flow of process p at node n in MW, as the requirement rows count it, for
    the ``processes`` whose flow a requirement row has (an ``increase_reserve_ratio`` or a ``large_failure_ratio``;
    the other arcs are dropped before any join).

    ``kind`` ``into``: what arrives at n, ``v_flow · unitsize`` of the arcs whose sink is n and ``v_flow_back ·
    unitsize`` (· slope on an arc of process_source_sink_eff) of the one-variable / DC arcs whose source is n.
    ``kind`` ``drawn``: what leaves n, per arc whose source is n ``v_flow · unitsize · slope`` (plus ``v_online ·
    section · unitsize`` of a min_load_efficiency unit with online variables) on an arc of process_source_sink_eff,
    else ``v_flow · unitsize``, and ``v_flow_back · unitsize`` of the one-variable / DC arcs whose sink is n
    (:func:`_drawn_terms`, :func:`_back_in_terms` and the back terms of the dynamic and n-1 rows)."""
    cols = ["p", "n", "kind", "d", "t", "value"]
    parts: list[pl.DataFrame] = []
    us = _frame_u8(d.p_unitsize.frame).select("p", pl.col("value").alias("__us"))
    pss = getattr(d, "process_source_sink", None)
    vf = _sol_values(sol, d, "v_flow", processes) if _has_rows(pss) else None
    if vf is not None:
        vf = vf.join(us, on="p", how="inner").with_columns(__mw=pl.col("value") * pl.col("__us"))
        parts.append(vf.select("p", pl.col("sink").alias("n"), pl.lit("into").alias("kind"), "d", "t",
                               pl.col("__mw").alias("value")))
        eff = getattr(d, "process_source_sink_eff", None)
        slope = _param_on_dt(getattr(d, "p_slope", None), d, ["p", "d", "t"], "__slope")
        if not _has_rows(eff) or slope is None:
            parts.append(vf.select("p", pl.col("source").alias("n"), pl.lit("drawn").alias("kind"), "d", "t",
                                   pl.col("__mw").alias("value")))
        else:
            arc = ["p", "source", "sink"]
            eff_arcs = _frame_u8(eff.select(arc)).unique().join(_frame_u8(pss.select(arc)), on=arc, how="semi")
            on_eff = vf.join(eff_arcs, on=arc, how="semi")
            parts.append(vf.join(eff_arcs, on=arc, how="anti").select(
                "p", pl.col("source").alias("n"), pl.lit("drawn").alias("kind"), "d", "t",
                pl.col("__mw").alias("value")))
            parts.append(on_eff.join(slope, on=["p", "d", "t"], how="inner").select(
                "p", pl.col("source").alias("n"), pl.lit("drawn").alias("kind"), "d", "t",
                (pl.col("__mw") * pl.col("__slope")).alias("value")))
            pml = getattr(d, "process_min_load_eff", None)
            section = _param_on_dt(getattr(d, "p_section", None), d, ["p", "d", "t"], "__sec")
            if _has_rows(pml) and section is not None:
                sec_arcs = eff_arcs.join(_frame_u8(pml.select("p")).unique(), on="p", how="semi")
                for var in ("v_online_linear", "v_online_integer"):
                    online = _sol_values(sol, d, var, processes)
                    if online is None or sec_arcs.height == 0:
                        continue
                    parts.append(sec_arcs.join(online, on="p", how="inner")
                                 .join(section, on=["p", "d", "t"], how="inner").join(us, on="p", how="inner")
                                 .select("p", pl.col("source").alias("n"), pl.lit("drawn").alias("kind"), "d", "t",
                                         (pl.col("value") * pl.col("__sec") * pl.col("__us")).alias("value")))
    back = _back_arcs(d)
    vb = _sol_values(sol, d, "v_flow_back", processes) if back is not None else None
    if vb is not None:
        vb = (vb.join(_frame_u8(back.select("p", "source", "sink")).unique(), on=["p", "source", "sink"], how="semi")
              .join(us, on="p", how="inner").with_columns(__mw=pl.col("value") * pl.col("__us")))
        parts.append(vb.select("p", pl.col("sink").alias("n"), pl.lit("drawn").alias("kind"), "d", "t",
                               pl.col("__mw").alias("value")))
        # The reverse flow arrives at the source × slope on an arc of process_source_sink_eff (nodeBalance_eq).
        sloped, plain = _dc_power_flow.split_by_slope_at_source(vb, d)
        slope = _param_on_dt(getattr(d, "p_slope", None), d, ["p", "d", "t"], "__slope")
        if sloped is not None and slope is not None:
            parts.append(sloped.join(slope, on=["p", "d", "t"], how="inner").select(
                "p", pl.col("source").alias("n"), pl.lit("into").alias("kind"), "d", "t",
                (pl.col("__mw") * pl.col("__slope")).alias("value")))
        else:
            plain = vb
        parts.append(plain.select("p", pl.col("source").alias("n"), pl.lit("into").alias("kind"), "d", "t",
                                  pl.col("__mw").alias("value")))
    if not parts:
        return pl.DataFrame(schema={**{c: pl.Utf8 for c in cols[:-1]}, "value": pl.Float64})
    # Fixed summation order: the parts in list order, and within a part (two arcs of p at n) the value.
    return (pl.concat([p.select(cols).with_columns(__part=pl.lit(i)) for i, p in enumerate(parts)])
            .sort("p", "n", "kind", "d", "t", "__part", "value")
            .group_by("p", "n", "kind", "d", "t", maintain_order=True).agg(pl.col("value").sum()))


def _net_of_connections(flows: pl.DataFrame, d) -> pl.DataFrame:
    """*flows* (:func:`_flows_at_nodes`) with what a connection brings to a node less what it takes there at the same time (``into``), or the
    other way round (``drawn``), at least 0.  The two directions of a connection can both be above 0 where that costs nothing."""
    keys = ["p", "n", "d", "t"]
    procs = _connection_procs(d)
    if procs is None:
        return flows
    both = flows.join(procs, on="p", how="semi")
    against = both.select(*keys, pl.when(pl.col("kind") == "into").then(pl.lit("drawn")).otherwise(pl.lit("into")).alias("kind"),
                          pl.col("value").alias("__other"))
    net = both.join(against, on=[*keys, "kind"], how="left", maintain_order="left").with_columns(
        value=(pl.col("value") - pl.col("__other").fill_null(0.0)).clip(lower_bound=0.0)).drop("__other")
    return pl.concat([flows.join(procs, on="p", how="anti", maintain_order="left"), net])


def _ratio_flows(flows: pl.DataFrame, rel: pl.DataFrame, ratio, kinds: tuple[str, ...]) -> "pl.DataFrame | None":
    """``(r, ud, g, p, d, t, value)``: Σ_n flow[p,n] (of ``kinds``) · ratio[p,r,ud,n] over the relationships ``rel``
    (p, r, ud, n, g); None without a ratio."""
    if ratio is None:
        return None
    ratio_u = _frame_u8(ratio.frame).select("p", "r", "ud", "n", pl.col("value").alias("__ratio"))
    return (_frame_u8(rel.select("p", "r", "ud", "n", "g")).join(ratio_u, on=["p", "r", "ud", "n"], how="inner")
            .join(flows.filter(pl.col("kind").is_in(list(kinds))), on=["p", "n"], how="inner")
            .sort("r", "ud", "g", "p", "d", "t", "n", "kind")  # fixed summation order
            .group_by("r", "ud", "g", "p", "d", "t", maintain_order=True)
            .agg((pl.col("value") * pl.col("__ratio")).sum()))


def reserve_requirement_rows(d, sol, *, net: bool = False) -> "pl.DataFrame | None":
    """``(r, ud, g, method, f, d, t, need, own_share, full, beside, full_fails, need_lp)``: the right-hand side of every reserve
    requirement row of the solve at the solution, one row per LP row (``method`` timeseries / dynamic / n_1; ``f`` the failing process of an
    n-1 row, else null; none at the cells a market realization releases), Utf8 keys, need in MW.  None when the solve has no reserve
    requirement.

        timeseries: need = reservation (0 where none is authored)
        dynamic:    need = Σ_{(p,n) ∈ irr_g} flow[p,n] · increase_reserve_ratio[p,r,ud,n] + group_demand
                    (flow: what arrives at n and what leaves it, :func:`_flows_at_nodes`)
        n-1 of f:   need = Σ_{n : (f,r,ud,n) ∈ lfr_g} flow[f,n] · large_failure_ratio[f,r,ud,n] · own_share
                    (up: what f brings into n; down: what f draws from n), or one full subunit (``model._failure.full_subunit``),
                    with *full_subunit_when_online* where one is online
    ``own_share``: the part of f's flow and own reserve that fails: 1, or 1/n with an equal share; 0 where a full subunit fails, whose reserve is
    in need; null in the other rows.
    ``full`` = X, ``beside`` = T − X and ``full_fails``, the value of v_full_unit_fails: only for *exact_subunit* (``model._failure``), whose need
    includes f's own reserve (:func:`_one_full_unit`); there need is that of the whole plant and own_share 1 before that.  0 at the steps where
    such a unit has one subunit.  Null in the other rows.
    ``need_lp``: where a full subunit fails, need with the solver's yes/no variable (v_any_subunit_online) in place of the units online.
    *net*: with the net flow of each connection (:func:`_net_of_connections`), which is what its failure takes away; the LP rows have each
    direction on its own.
    """
    if not _has_rows(getattr(d, "reserve_upDown_group", None)):
        return None
    dt_u = _frame_u8(d.dt.select("d", "t"))
    gn = _group_nodes(d)
    method_dyn = getattr(d, "reserve_upDown_group_method_dynamic", None)
    irr_set = getattr(d, "process_reserve_upDown_node_increase_reserve_ratio", None)
    irr_g = (irr_set.join(gn, on="n", how="inner")
             .join(method_dyn.select("r", "ud", "g").unique(), on=["r", "ud", "g"], how="inner")
             if _has_rows(method_dyn) and _has_rows(irr_set) else None)
    n_1 = _n_1_failing(d, gn)
    # Only the processes a row multiplies by a ratio: the flows of every other arc are never read.
    ratio_p = [f["p"] for f in (irr_g, *(part["lfr_g"] for part in n_1.values())) if f is not None]
    processes = (pl.concat([p.cast(pl.Utf8) for p in ratio_p]).unique().to_list() if ratio_p else [])
    flows = (_flows_at_nodes(d, sol, processes)
             if processes and getattr(sol, "_vars", {}).get("v_flow") is not None else None)
    if net and flows is not None:
        flows = _net_of_connections(flows, d)
    rows: list[pl.DataFrame] = []
    row_cols = ["r", "ud", "g", "method", "f", "d", "t", "need", "own_share", "full", "beside", "full_fails", "need_lp"]
    no_exact_rule = [pl.lit(None, dtype=pl.Float64).alias(c) for c in ("full", "beside", "full_fails", "need_lp")]

    def _over_dt(groups: pl.DataFrame, method: str) -> pl.DataFrame:
        return (_frame_u8(groups.select("r", "ud", "g")).unique()
                .join(dt_u.select("d", "t"), how="cross")
                .with_columns(method=pl.lit(method), f=pl.lit(None, dtype=pl.Utf8), own_share=pl.lit(None, dtype=pl.Float64))
                .with_columns(no_exact_rule))

    def _plus(base: pl.DataFrame, part: "pl.DataFrame | None", keys: list[str]) -> pl.DataFrame:
        if part is None or part.height == 0:
            return base
        return (base.join(part.select(*keys, pl.col("value").alias("__add")), on=keys, how="left")
                .with_columns(need=pl.col("need") + pl.col("__add").fill_null(0.0)).drop("__add"))

    method_ts = getattr(d, "reserve_upDown_group_method_timeseries", None)
    if _has_rows(method_ts):
        ts = _over_dt(method_ts, "timeseries").with_columns(need=pl.lit(0.0))
        res = _param_on_dt(getattr(d, "pdtReserve_upDown_group_reservation", None), d, _GROUP_STEP, "value")
        rows.append(_plus(ts, res, _GROUP_STEP).select(row_cols))
    if _has_rows(method_dyn):
        dyn = _over_dt(method_dyn, "dynamic").with_columns(need=pl.lit(0.0))
        if flows is not None and irr_g is not None:
            by_flow = _ratio_flows(flows, irr_g, getattr(d, "p_process_reserve_upDown_node_increase_reserve_ratio_value",
                                                         None), ("into", "drawn"))
            if by_flow is not None:
                dyn = _plus(dyn, by_flow.sort(*_GROUP_STEP, "p").group_by(_GROUP_STEP, maintain_order=True)
                            .agg(pl.col("value").sum()), _GROUP_STEP)
        demand = group_demand_requirement(d)
        if demand is not None:
            dyn = _plus(dyn, _frame_u8(demand.frame), _GROUP_STEP)
        rows.append(dyn.select(row_cols))
    lfr_param = getattr(d, "p_process_reserve_upDown_node_large_failure_ratio_value", None)
    for ud_filter, part in (n_1.items() if flows is not None else ()):
        fail = (_frame_u8(part["fail_g"]).rename({"p_fail": "f"})
                .join(dt_u.select("d", "t"), how="cross")
                .with_columns(method=pl.lit("n_1"), need=pl.lit(0.0)))
        failing = _ratio_flows(flows, part["lfr_g"], lfr_param, ("into",) if ud_filter == "up" else ("drawn",))
        if failing is not None:
            fail = _plus(fail, failing.rename({"p": "f"}), [*_GROUP_STEP, "f"])
        if part["share"] is None:
            fail = fail.with_columns(own_share=pl.lit(1.0))
        else:
            fail = (fail.join(_frame_u8(part["share"].frame).rename({"p_fail": "f", "value": "own_share"}), on=["f", "d", "t"],
                              how="inner")
                    .with_columns(pl.col("need") * pl.col("own_share")))
        rows.append(_exact_rule(d, sol, fail, part["exact"]).select(row_cols))
        if part["full"] is not None:
            rows.append(_full_subunits(d, sol, part["full"]).with_columns(no_exact_rule[:-1]).select(row_cols))
    # No row where a market realization releases the reserve (_reserve_market).
    return _reserve_market.requirement_over(d, pl.concat(rows)) if rows else None


def held_reserve(d, sol) -> pl.DataFrame:
    """``(r, ud, g, p, n, d, t, value)`` MW, Utf8 keys: the reserve of each provider of each group as the requirement rows count it, v_reserve ·
    unitsize · reliability; in a fixed order (the joins leave the row order unspecified)."""
    columns = ["r", "ud", "g", "p", "n", "d", "t", "value"]
    providers = _providers_by_group(d, _group_nodes(d))
    reliability = getattr(d, "p_process_reserve_upDown_node_reliability", None)
    held = _sol_values(sol, d, "v_reserve")
    if reliability is None or providers.height == 0 or held is None:
        return pl.DataFrame(schema={**dict.fromkeys(columns[:-1], pl.Utf8), "value": pl.Float64})
    size = _frame_u8(d.p_unitsize.frame).select("p", pl.col("value").alias("__us"))
    counts = _frame_u8(reliability.frame).select("p", "r", "ud", "n", pl.col("value").alias("__rel"))
    return (_frame_u8(providers).join(held, on=["p", "r", "ud", "n"], how="inner")
            .join(size, on="p", how="inner").join(counts, on=["p", "r", "ud", "n"], how="inner")
            .with_columns(value=pl.col("value") * pl.col("__us") * pl.col("__rel"))
            .select(columns).sort(*_GROUP_STEP, "p", "n"))


def with_free_reserve(held: pl.DataFrame, d, sol) -> pl.DataFrame:
    """*held* (:func:`held_reserve`) with the most upward reserve that each unit could hold for one requirement beside its flow and all the reserve that it holds
    already, the rest of the solution unchanged::

        value + reliability · max(0, min( limit − v_flow · size − Σ_r v_reserve[p,r,up,n] · size,
                                          max_share · capacity − v_reserve[p,r,up,n] · size ))                          MW
        limit = max_share_of_capacity · min(capacity · availability, v_online · size)

    Never more than the rows of the model allow: a unit keeps its value where they have more to say than its capacity (a ramp limit, a profile, several outputs, a
    split flow, coarse steps, an input from a storage), and so do all units where forecasts or fixed awards tie the reserves, connections, and downward reserve."""
    from flextool.process_outputs._derived_params import entity_capacity_long

    flow, reserve = _sol_values(sol, d, "v_flow"), _sol_values(sol, d, "v_reserve")
    if (held.height == 0 or flow is None or reserve is None or not _has_rows(d.process_unit) or d.p_fix_reserve is not None
            or d.p_process_reserve_upDown_node_max_share is None or any(len(forecasts) > 1 for _anchor, forecasts in reference_forecasts(d))):
        return held
    arcs = _frame_u8(d.process_source_sink).select("p", "source", "sink")
    sinks, sources = arcs.filter(pl.col("sink") != pl.col("p")), arcs.filter(pl.col("source") != pl.col("p"))
    more_to_say = [sinks.group_by("p").len().filter(pl.col("len") > 1), d.processCoarse, d.pd_neg_cap, d.process_profile_upper, d.process_profile_fixed]
    more_to_say += [getattr(d, f"process_source_sink_ramp_limit_{side}_{way}") for side in ("sink", "source") for way in ("up", "down")]
    more_to_say += [None if d.p_arc_fixed_flow_share is None else d.p_arc_fixed_flow_share.frame]
    if _has_rows(d.nodeState):
        more_to_say.append(sources.join(_frame_u8(d.nodeState).select(source="n"), on="source", how="semi"))
    simple = sinks.join(_frame_u8(d.process_unit).select("p"), on="p", how="semi")
    for frame in more_to_say:
        if _has_rows(frame):
            simple = simple.join(_frame_u8(frame.select("p")).unique(), on="p", how="anti")
    size = _frame_u8(d.p_unitsize.frame).select("p", __size="value")
    cells = simple.join(_frame_u8(d.dt).select("d", "t"), how="cross").join(size, on="p")
    cells = cells.join(entity_capacity_long(d, sol).select("d", p="e", __capacity="total"), on=["p", "d"])
    available = _param_on_dt(d.p_process_availability, d, ["p", "d", "t"], "__available")
    share = None if d.p_arc_max_cap_coef is None else _frame_u8(d.p_arc_max_cap_coef.frame).select("p", "source", "sink", __share="value")
    online = [x for x in (_sol_values(sol, d, name) for name in ("v_online_linear", "v_online_integer")) if x is not None]
    online = pl.concat([x.select("p", "d", "t", __online="value") for x in online]) if online else None
    for frame, keys, name in ((available, ["p", "d", "t"], "__available"), (share, ["p", "source", "sink"], "__share"), (online, ["p", "d", "t"], "__online"),
                              (flow.rename({"value": "__flow"}), ["p", "source", "sink", "d", "t"], "__flow")):
        cells = cells.with_columns(pl.lit(None, dtype=pl.Float64).alias(name)) if frame is None else cells.join(frame, on=keys, how="left")
    up = reserve.filter(pl.col("ud") == "up")
    cells = (cells.rename({"sink": "n"}).join(up.group_by("p", "n", "d", "t").agg(__all=pl.col("value").sum()), on=["p", "n", "d", "t"], how="left")
             .with_columns(__most=pl.min_horizontal(pl.col("__capacity") * pl.col("__available").fill_null(1.0), pl.col("__online") * pl.col("__size")))
             .select("p", "n", "d", "t", "__size", "__capacity", __room=pl.col("__share").fill_null(1.0) * pl.col("__most")
                     - (pl.col("__flow").fill_null(0.0) + pl.col("__all").fill_null(0.0)) * pl.col("__size")))
    keys = ["p", "r", "ud", "n"]
    of_share, of_reliability = (_frame_u8(param.frame).select(*keys, pl.col("value").alias(name)) for param, name in (
        (d.p_process_reserve_upDown_node_max_share, "__max_share"), (d.p_process_reserve_upDown_node_reliability, "__rel")))
    more = (up.rename({"value": "__v"}).join(cells, on=["p", "n", "d", "t"]).join(of_share, on=keys).join(of_reliability, on=keys)
            .select(*keys, "d", "t", __more=pl.col("__rel") * pl.min_horizontal(
                "__room", pl.col("__max_share") * pl.col("__capacity") - pl.col("__v") * pl.col("__size")).clip(0.0)))
    return (held.join(more, on=[*keys, "d", "t"], how="left", maintain_order="left").with_columns(value=pl.col("value") + pl.col("__more").fill_null(0.0))
            .drop("__more"))


def free_capacity(d, sol) -> "pl.DataFrame | None":
    """``(r, ud, g, f, d, t, value)`` MW, Utf8 keys: what new lines in whole units beside the failing line f can take over of its flow, which counts beside the reserve in
    the requirement row of f: the right side of the row reserve_free_capacity (``model._free_capacity``), the smaller one of a line with a ratio at both ends in the
    group.  None without such lines."""
    lines = getattr(d, "reserve_free_line", None)
    parts = _n_1_failing(d, _group_nodes(d)) if _has_rows(lines) else {}
    if not parts:
        return None
    ratio = _frame_u8(d.p_process_reserve_upDown_node_large_failure_ratio_value.frame).select("p", "r", "ud", "n", pl.col("value").alias("__ratio"))
    lfr = pl.concat([_frame_u8(part["lfr_g"].select("p", "r", "ud", "n", "g")) for part in parts.values()]).join(ratio, on=["p", "r", "ud", "n"]).rename({"p": "f"})
    cells = lines.rename({"p_fail": "f"}).join(lfr.drop("__ratio"), on=["f", "n"])
    if cells.height == 0:
        return None
    flows = _flows_at_nodes(d, sol, cells["f"].unique().to_list())
    down = pl.col("ud") == "down"
    held = held_reserve(d, sol).select("r", "ud", "g", "p", "d", "t", node="n", __held="value")
    of_line = (free_of_lines(d, sol, cells).join(held, on=["r", "ud", "g", "p", "node", "d", "t"], how="left")
               .with_columns(pl.col("value") - pl.col("__held").fill_null(0.0)))
    free = of_line.sort(*_GROUP_STEP, "f", "n", "p").group_by(*_GROUP_STEP, "f", "n", maintain_order=True).agg(pl.col("value").sum())
    lost = (lfr.join(flows.rename({"p": "f"}), on=["f", "n"]).filter(pl.col("kind") == pl.when(down).then(pl.lit("drawn")).otherwise(pl.lit("into")))
            .select(*_GROUP_STEP, "f", "__ratio", "value", __other="n"))
    elsewhere = (free.select(*_GROUP_STEP, "f", "n").join(lost, on=[*_GROUP_STEP, "f"]).filter(pl.col("__other") != pl.col("n"))
                 .group_by(*_GROUP_STEP, "f", "n").agg(__away=(pl.col("value") * pl.col("__ratio")).sum()))
    return (free.join(elsewhere, on=[*_GROUP_STEP, "f", "n"], how="left").with_columns(pl.col("value") + pl.col("__away").fill_null(0.0))
            .group_by(*_GROUP_STEP, "f").agg(pl.col("value").min().clip(lower_bound=0.0)).sort(*_GROUP_STEP, "f"))


def free_of_lines(d, sol, cells: pl.DataFrame) -> pl.DataFrame:
    """*cells* ``(p, node, ud, d, t, …)`` of ``reserve_free_line`` with ``value``, MW: what the new line p has free into its node (upward) or out of it, the reserve that it holds itself
    included."""
    from flextool.process_outputs._derived_params import entity_capacity_long

    signed = _flows_at_nodes(d, sol, cells["p"].unique().to_list()).with_columns(pl.when(pl.col("kind") == "into").then(pl.col("value")).otherwise(-pl.col("value")))
    into = signed.group_by("p", "d", "t", node="n").agg(__into=pl.col("value").sum())
    capacity = entity_capacity_long(d, sol).select("d", p="e", __mw="total")
    return (cells.join(_frame_u8(d.p_reserve_free_rate.frame).rename({"value": "__rate"}), on=["p", "d", "t"]).join(capacity, on=["p", "d"], how="left")
            .join(into, on=["p", "node", "d", "t"], how="left").with_columns(pl.col("__mw", "__into").fill_null(0.0))
            .with_columns(value=pl.col("__rate") * pl.col("__mw") - pl.when(pl.col("ud") == "down").then(-pl.col("__into")).otherwise(pl.col("__into")))
            .drop("__rate", "__mw", "__into"))


def _with_free_capacity(req: pl.DataFrame, d, sol) -> pl.DataFrame:
    """*req* with ``provided`` of the n-1 rows of a line that splits the network, and what the new lines beside it have free (:func:`free_capacity`)."""
    free = free_capacity(d, sol)
    if free is None:
        return req
    beside = pl.when(pl.col("method") == "n_1").then(pl.col("__free").fill_null(0.0)).otherwise(0.0)
    return req.join(free.rename({"value": "__free"}), on=[*_GROUP_STEP, "f"], how="left").with_columns(pl.col("provided").fill_null(0.0) + beside).drop("__free")


def _own_reserve(held: pl.DataFrame) -> pl.DataFrame:
    """``(r, ud, g, f, d, t, __own)``: what each process f holds itself for a group, of *held* (:func:`held_reserve`)."""
    return (held.group_by("r", "ud", "g", "p", "d", "t", maintain_order=True).agg(pl.col("value").sum().alias("__own")).rename({"p": "f"}))


def failure_losses(d, sol, held: pl.DataFrame) -> "pl.DataFrame | None":
    """``(r, ud, g, f, n, d, t, lost, need, own_left)``: what the failure of f takes away, as the n-1 requirement of (r, ud, g) counts it
    (:func:`reserve_requirement_rows`), but with the net flow of a connection, in the steps where f brings something or a full subunit counts:

        need      = loss + own reserve of what fails, at all nodes together                                    MW
        lost      = its loss at node n, × large_failure_ratio: the loss, by the part of the flow of f at n      MW
        own_left  = the part of the reserve of f (*held*, :func:`held_reserve`) that is left

        by the flow      loss = x,  own reserve lost = own;  × 1/n with an equal share
        full subunit     loss = need, also of a plant that stands still (then by large_failure_ratio at the nodes): it holds no reserve
        exact_subunit    loss = min(x, max(X, x − (T − X))),  the rest of need (:func:`_one_full_unit`) is own reserve

    None without such a requirement."""
    rows = reserve_requirement_rows(d, sol, net=True)
    rows = rows.filter(pl.col("method") == "n_1") if rows is not None else None
    if not _has_rows(rows):
        return None
    keys = [*_GROUP_STEP, "f"]
    flow, exact = pl.col("need"), pl.col("full").is_not_null()
    alone = pl.col("full") == 0.0       # one unit: all of it fails
    loss = pl.when(exact & ~alone).then(pl.min_horizontal(flow, pl.max_horizontal(pl.col("full"), flow - pl.col("beside")))).otherwise(flow)
    rows = (rows.with_columns(loss=loss).join(_own_reserve(held), on=keys, how="left").with_columns(pl.col("__own").fill_null(0.0), provided=0.0)
            .pipe(_one_full_unit).with_columns(all=pl.col("need") + pl.col("own_share") * pl.col("__own"))
            .with_columns(own_left=pl.when(pl.col("__own") > 0.0).then(1.0 - ((pl.col("all") - pl.col("loss")) / pl.col("__own")).clip(0.0, 1.0)).otherwise(1.0))
            .select(*keys, "loss", "own_left", need="all", subunit=pl.col("need_lp").is_not_null()).sort(keys))
    flows = _net_of_connections(_flows_at_nodes(d, sol, rows["f"].unique().to_list()), d)
    ratio = _frame_u8(d.p_process_reserve_upDown_node_large_failure_ratio_value.frame).select("p", "r", "ud", "n", pl.col("value").alias("__ratio"))
    at_node = []
    for ud, part in _n_1_failing(d, _group_nodes(d)).items():
        links = _frame_u8(part["lfr_g"].select("p", "r", "ud", "n", "g")).join(ratio, on=["p", "r", "ud", "n"]).rename({"p": "f"})
        at_node.append(links.join(rows.filter(pl.col("ud") == ud), on=["r", "ud", "g", "f"])
                       .join(flows.filter(pl.col("kind") == ("into" if ud == "up" else "drawn")).select("n", "d", "t", "value", f="p"), on=["f", "n", "d", "t"], how="left")
                       .with_columns(value=pl.col("value").fill_null(0.0) * pl.col("__ratio")))
    whole = pl.when(pl.col("__all") > 0.0)
    return (pl.concat(at_node).with_columns(__all=pl.col("value").sum().over(keys), __ratios=pl.col("__ratio").sum().over(keys))
            .filter((pl.col("__all") > 0.0) | pl.col("subunit") & (pl.col("loss") > 0.0))
            .select("r", "ud", "g", "f", "n", "d", "t", "need", "own_left", lost=pl.col("loss") * whole.then(pl.col("value")).otherwise(pl.col("__ratio"))
                    / whole.then(pl.col("__all")).otherwise(pl.col("__ratios"))))


def _full_subunits(d, sol, full: pl.DataFrame) -> pl.DataFrame:
    """The n-1 rows of the steps *full* (``_failure.full_subunit``): ``need`` X, or X where a subunit is online, and ``need_lp``, which has the solver's
    yes/no variable for that."""
    rows = keys_utf8(full.rename({"p_fail": "f"}), [*_GROUP_STEP, "f"]).with_columns(method=pl.lit("n_1"), own_share=pl.lit(0.0))
    for name, column in (("v_online_integer", "__on"), ("v_any_subunit_online", "__z")):
        values = _sol_values(sol, d, name)
        rows = (rows.with_columns(pl.lit(None, dtype=pl.Float64).alias(column)) if values is None else
                rows.join(values.select("d", "t", f="p", **{column: "value"}), on=["f", "d", "t"], how="left"))
    always, on = pl.col("units").is_null(), pl.col("__on").fill_null(0.0)
    return rows.with_columns(need=pl.when(always | (on > 0.5)).then(pl.col("value")).otherwise(0.0),
                             need_lp=pl.when(always).then(pl.col("value")).otherwise(pl.col("value") * pl.coalesce("__z", on)))


def _exact_rule(d, sol, fail: pl.DataFrame, full: "pl.DataFrame | None") -> pl.DataFrame:
    """The n-1 rows *fail* with ``full``, ``beside`` and ``full_fails`` (:func:`reserve_requirement_rows`) from *full*
    (``_failure.exact_subunit``); null without any."""
    fail = fail.with_columns(need_lp=pl.lit(None, dtype=pl.Float64))
    if full is None:
        return fail.with_columns(pl.lit(None, dtype=pl.Float64).alias(c) for c in ("full", "beside", "full_fails"))
    keys = [*_GROUP_STEP, "f"]
    cells = keys_utf8(full.rename({"p_fail": "f"}), keys)
    binary = _sol_values(sol, d, "v_full_unit_fails")
    cells = (cells.join(binary.rename({"p": "f", "value": "__z"}), on=keys, how="left") if binary is not None
             else cells.with_columns(__z=pl.lit(None, dtype=pl.Float64)))
    cells = cells.select(*keys, "full", "beside", full_fails=pl.when(pl.col("certain")).then(1.0).otherwise(pl.col("__z")))
    # The steps of the same processes with one unit: v_reserve_failure holds the whole of it there, its own reserve included.
    processes = cells.select("r", "ud", "g", "f").unique().with_columns(__exact=pl.lit(True))
    alone = pl.col("__exact") & pl.col("full").is_null()
    return (fail.join(cells, on=keys, how="left").join(processes, on=["r", "ud", "g", "f"], how="left")
            .with_columns(pl.when(alone).then(0.0).otherwise(pl.col(c)).alias(c) for c in ("full", "beside", "full_fails"))
            .drop("__exact"))


def _deliverable(req: pl.DataFrame, d, sol) -> pl.DataFrame:
    """*req* with ``provided`` of the n-1 rows whose failure is not covered because the reserve cannot reach the node of the outage through the
    lines of a DC power-flow network: only what can (``model._n_1_flows.uncovered_losses``)."""
    from flextool.engine.model._n_1_flows import Steps, uncovered_losses

    missing = None if getattr(d, "n_1_injection", None) is None else uncovered_losses(d, sol, Steps(d, None))
    if missing is None:
        return req
    keys = [*_GROUP_STEP, "f"]
    reaches = missing.group_by(keys).agg(__reaches=(pl.col("need") - pl.col("uncovered")).min(), __missing=pl.col("uncovered").max())
    # The loss there is the net flow of a connection.  A line that carries power both ways at once has a larger need here, as in the LP row, and as much more counts for it.
    by_flow = pl.col("need") + pl.col("own_share").fill_null(0.0) * pl.col("__own").fill_null(0.0) - pl.col("__missing")
    return (req.join(reaches, on=keys, how="left")
            .with_columns(provided=pl.min_horizontal("provided", pl.when(pl.col("full").is_null()).then(by_flow).otherwise(pl.col("__reaches")))).drop("__reaches", "__missing"))


def _one_full_unit(req: pl.DataFrame) -> pl.DataFrame:
    """*req* (:func:`reserve_requirement_rows` with ``provided`` and ``__own``) with ``need`` and ``own_share`` of *exact_subunit* filled in, and
    ``counted``, ``deficit`` and ``deficit_lp`` [MW]:

        need = min(x + own, max(X, x + own − (T − X)))       v_reserve_failure: the whole plant with its reserve, or one full subunit
        own_share = 0                                       need holds the reserve of what fails
        deficit   = need − (provided − own_share · own)

    ``deficit_lp`` is the same with the solver's choice (``full_fails``, or ``need_lp``) in place of the smaller one: they differ only where a
    mixed-integer solve stopped within its gap, and only a larger shortfall can follow from it."""
    own, provided = pl.col("__own").fill_null(0.0), pl.col("provided").fill_null(0.0)
    with_own = pl.col("need") + own
    one = pl.max_horizontal(pl.col("full"), with_own - pl.col("beside"))
    exact = pl.col("full").is_not_null()
    z = pl.col("full_fails")
    by_solver = pl.max_horizontal(with_own - pl.col("beside") * z, pl.col("full") * z) - provided
    counted = provided - own * pl.col("own_share").fill_null(0.0)
    return (req.with_columns(__lp=pl.when(exact & z.is_not_null()).then(by_solver).otherwise(pl.col("need_lp") - provided), __exact=exact)
            .with_columns(need=pl.when(pl.col("__exact")).then(pl.min_horizontal(one, with_own)).otherwise(pl.col("need")),
                          own_share=pl.when(pl.col("__exact")).then(0.0).otherwise(pl.col("own_share")))
            .with_columns(counted=counted)
            .with_columns(deficit=pl.col("need") - pl.col("counted"))
            .with_columns(deficit_lp=pl.coalesce("__lp", "deficit")))


def reserve_requirement_report(d, sol) -> "tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame] | None":
    """The reserve requirement of each reserve group at each solve step, evaluated at the solution:
    ``(summary, provider, violations)``; None when the solve has no reserve requirement.

    Each requirement row k of the group (reserveBalance_timeseries_eq, reserveBalance_dynamic_eq, one
    reserveBalance_{up,down}_n_1_eq per failing process f) is evaluated from the frames the row is built from
    (:func:`_providers_by_group`, :func:`_n_1_failing`, :func:`group_demand_requirement`, the arcs of
    :func:`_drawn_terms`):

        need_k     = the right-hand side: the reservation; Σ flow · increase_reserve_ratio + group_demand; the
                     failing flow of f · large_failure_ratio, / n with an equal share; one full subunit; with *exact_subunit* the flow of
                     f and the reserve it holds, or one full subunit where that is less (:func:`_one_full_unit`)
                     (:func:`reserve_requirement_rows`; flows by :func:`_flows_at_nodes`)
        counted_k  = reserve_sum (Σ_{providers of g} v_reserve · unitsize · reliability) for the timeseries and
                     dynamic rows; reserve_sum − own_share · own_f for an n-1 row of f (the own reserve of the unit
                     that fails does not count; own_share 0 where need_k holds it).
                     From v_reserve, not v_reserve_total, which is only bounded above by reserve_sum.  Of a failure that is not
                     covered because the reserve cannot reach it through the lines of a DC power-flow network, what can (:func:`_deliverable`).
                     Of a line that splits the network with the free capacity of the new lines beside it (:func:`free_capacity`)
        binding row = argmax_k (need_k − counted_k), the first of equal ones in the order timeseries, dynamic,
                     n-1 (f by name)

    ``summary`` ``(reserve, updown, node_group, period, time, requirement, requirement_timeseries,
    requirement_dynamic, requirement_n_1, n_1_process, binding_method, binding_process, provided, counted,
    shortfall)`` [MW]: ``requirement`` / ``counted`` are the binding row's need and counted reserve (so
    shortfall = requirement − counted when there is a shortfall), ``requirement_<method>`` the method's need
    (null where the group does not have it; n-1: the largest failure, ``n_1_process`` its process),
    ``binding_method`` / ``binding_process`` the binding row (the failing process of an n-1 row, else null),
    ``provided`` = reserve_sum and ``shortfall`` = vq_reserve · scale (the slack exactly 0 within the solver's
    noise, ``engine.output._solution_noise``).
    ``provider`` ``(reserve, updown, node_group, process, node, period, time, value)``: v_reserve · unitsize ·
    reliability of each provider of the group (a provider at node n counts in every group with n); its values
    sum to ``provided``.
    ``violations``: the group steps where some need_k − counted_k is above the shortfall by more than ``REPORT_TOLERANCE · max(1, need_k)``, or the shortfall above
    max(0, max_k (need_k − counted_k)) by more than that share of the requirement (only when penalty_reserve > 0), with columns ``(reserve, updown, node_group, period, time, deficit, shortfall)``.
    """
    rug = getattr(d, "reserve_upDown_group", None)
    if not _has_rows(rug) or "vq_reserve" not in getattr(sol, "_vars", {}):
        return None
    req = reserve_requirement_rows(d, sol)
    if req is None:
        return None
    from flextool.engine.preprocess._step_relations import step_position

    dt_u = step_position(d.dt).rename({"pos": "__order"})

    # The reserve the rows count: each provider's v_reserve · unitsize · reliability.
    provider = held_reserve(d, sol)
    provided = provider.group_by(_GROUP_STEP, maintain_order=True).agg(pl.col("value").sum().alias("provided"))
    own = _own_reserve(provider)
    # The shortfall the LP priced, vq_reserve · scale (0 where the group step has no scale: no vq term).
    short = pl.DataFrame(schema={**dict.fromkeys(_GROUP_STEP, pl.Utf8), "__short": pl.Float64})
    vq = _sol_values(sol, d, "vq_reserve")
    scale = _param_on_dt(reserve_shortfall_scale(d), d, _GROUP_STEP, "__scale")
    if scale is not None:
        short = scale if vq is None else scale.join(vq.select(*_GROUP_STEP, pl.col("value").alias("__vq")), on=_GROUP_STEP, how="left")
        short = short.select(*_GROUP_STEP, (pl.col("__vq").fill_null(0.0) * pl.col("__scale")).alias("__short") if vq is not None
                             else pl.lit(0.0).alias("__short"))
    req = (req.join(provided, on=_GROUP_STEP, how="left")
           .join(own, on=[*_GROUP_STEP, "f"], how="left")
           .pipe(_with_free_capacity, d, sol)
           .pipe(_deliverable, d, sol)
           .with_columns(__m=pl.col("method").replace_strict({m: i for i, m in enumerate(REQUIREMENT_METHODS)},
                                                             return_dtype=pl.Int32))
           .pipe(_one_full_unit))

    binding = (req.sort(*_GROUP_STEP, "deficit", "__m", "f", "need",
                        descending=[False] * 5 + [True, False, False, True], nulls_last=True)
               .unique(_GROUP_STEP, keep="first", maintain_order=True)
               .select(*_GROUP_STEP, pl.col("need").alias("requirement"), "counted", "deficit",
                       pl.col("method").alias("binding_method"),
                       pl.when(pl.col("method") == "n_1").then(pl.col("f")).alias("binding_process"))
               .join(provided, on=_GROUP_STEP, how="left").with_columns(pl.col("provided").fill_null(0.0)))
    per_method = [req.filter(pl.col("method") == m).select(*_GROUP_STEP, pl.col("need").alias(f"requirement_{m}"))
                  for m in ("timeseries", "dynamic")]
    largest = (req.filter(pl.col("method") == "n_1")
               .sort(*_GROUP_STEP, "need", "f", descending=[False] * 5 + [True, False])
               .unique(_GROUP_STEP, keep="first", maintain_order=True)
               .select(*_GROUP_STEP, pl.col("need").alias("requirement_n_1"), pl.col("f").alias("n_1_process")))
    out = binding
    # Each row by its own need: the largest deficit can be the noise of a much larger row than one that is broken.
    rows = req.join(short.select(*_GROUP_STEP, "__short"), on=_GROUP_STEP, how="left").group_by(_GROUP_STEP).agg(
        pl.col("deficit_lp").max(), __above=(pl.col("deficit") - pl.col("__short").fill_null(0.0) > REPORT_TOLERANCE * pl.max_horizontal(pl.lit(1.0), "need")).any())
    for frame in (*per_method, largest, rows):
        out = out.join(frame, on=_GROUP_STEP, how="left")

    out = out.join(short, on=_GROUP_STEP, how="left")
    pen = _frame_u8(reserve_penalty(d).frame).select("r", "ud", "g", pl.col("value").alias("__pen"))
    out = (out.join(pen, on=["r", "ud", "g"], how="left")
           .with_columns(shortfall=pl.col("__short").fill_null(0.0) + 0.0,
                         __tol=REPORT_TOLERANCE * pl.max_horizontal(pl.lit(1.0), "requirement")))
    in_the_lp = pl.col("deficit_lp").clip(lower_bound=0.0)
    broken = (pl.col("__above")
              | ((pl.col("shortfall") > in_the_lp + pl.col("__tol")) & (pl.col("__pen").fill_null(0.0) > 0.0)))
    names = {"r": "reserve", "ud": "updown", "g": "node_group", "d": "period", "t": "time"}
    out = out.join(dt_u, on=["d", "t"], how="left").sort("r", "ud", "g", "__order")
    violations = (out.filter(broken)
                  .select(*(pl.col(k).alias(v) for k, v in names.items()), "deficit", "shortfall"))
    measures = ["requirement", "requirement_timeseries", "requirement_dynamic", "requirement_n_1"]
    summary = out.select(*(pl.col(k).alias(v) for k, v in names.items()),
                         *((pl.col(c) + 0.0).alias(c) for c in measures),
                         "n_1_process", "binding_method", "binding_process",
                         *((pl.col(c) + 0.0).alias(c) for c in ("provided", "counted", "shortfall")))
    provider = (provider.join(dt_u, on=["d", "t"], how="left").sort("r", "ud", "g", "p", "n", "__order")
                .select(*(pl.col(k).alias(v) for k, v in names.items() if k in ("r", "ud", "g")),
                        pl.col("p").alias("process"), pl.col("n").alias("node"),
                        pl.col("d").alias("period"), pl.col("t").alias("time"), pl.col("value") + 0.0))
    return summary, provider, violations


def write_reserve_report(sol: "Solution", flex_data, *, block: "RollBlock", solve_name: str, provider=None
                         ) -> "tuple[pl.DataFrame, pl.DataFrame] | None":
    """Evaluate, persist and check the reserve requirement of one solve (module docstring); returns ``(summary,
    provider)`` with a leading ``solve`` column, filtered to the realized steps, or None when the solve has no
    reserve requirement."""
    if flex_data is None or sol is None:
        return None
    report = reserve_requirement_report(flex_data, sol)
    if report is None:
        return None
    steps = _realized_steps(flex_data, provider)
    summary, provider, violations = report
    if steps is not None:
        summary, provider, violations = (frame.join(steps, on=["period", "time"], how="semi")
                                         for frame in (summary, provider, violations))
    summary, provider = (frame.select(pl.lit(solve_name, dtype=pl.Utf8).alias("solve"), pl.all())
                         for frame in (summary, provider))
    block.report(REPORT_PREFIX, summary)
    block.report(PROVIDER_PREFIX, provider)
    near_optimal = not getattr(sol, "optimal", True)
    for line in check_lines(violations, solve_name, near_optimal=near_optimal):
        print(line, flush=True)
        (_logger.warning if near_optimal else _logger.error)(line)
    return summary, provider


def read_reserve_report_parts(rolls: "StoredRolls", prefix: str) -> "pl.DataFrame | None":
    """The report *prefix* of the solves of *rolls* unioned: each ``(period, time)`` step from the last solve that has
    it, as the other per-step outputs (``drop_levels``, keep last).  None without any row."""
    frames = [f for f in rolls.reports(prefix) if f.height > 0]
    if not frames:
        return None
    union = pl.concat([f.with_columns(__part=pl.lit(i, dtype=pl.Int32)) for i, f in enumerate(frames)],
                      how="vertical_relaxed")
    owner = union.group_by("period", "time").agg(pl.col("__part").max())
    return union.join(owner, on=["period", "time", "__part"], how="semi").drop("__part")
