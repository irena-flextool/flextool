"""Reserves: capacity held back from the energy market to cover a reserve requirement of a node group.

Owns the variables v_reserve (reserve held per process, reserve, direction and node), vq_reserve (the
shortfall of each reserve requirement), v_reserve_total (the total reserve of a group with n-1 rows) and
v_reserve_failure (what one failing subunit takes away, *exact_subunit*) with the binary v_full_unit_fails, the binary
v_any_subunit_online (*full_subunit_when_online*), the requirement rows reserveBalance_timeseries_eq, reserveBalance_dynamic_eq and reserveBalance_{up,down}_n_1_eq,
the rows reserve_failure_{share,full}_{up,down} and reserve_failure_any_online (how much fails: ``_failure``), the bound reserve_total_upper, the per-process limits
reserve_process_{upward,downward}, the storage energy rows reserve_storage_up_floor /
reserve_storage_down_headroom, and the shortfall penalty in the objective.  A realization solve does not pin
v_reserve: it meets the reserve requirements with its own data, from the units online it decides and every other
reserve provider (a market stage holds the reserve awards an earlier stage fixed, ``reserve_fix_eq``).  The coupling
of units' v_reserve to process capacity (maxFlow, maxOutputSum, maxFlow_online, maxOutputSum_online,
maxInputFlow_online, profile limits, unit floors) lives with those families.  The connection rows
connection_reserve_{up,down}[_online_*|_exact] (a connection's reserve limited by its net position at the node) are
in ``_reserve_connection``; the requirement rows evaluated at the solution (the reserve report) in
``engine/output/_reserve_report``.
"""

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where
from polar_high.engine import Var

from flextool.engine.input._axis_enums import frame_of, keys_utf8, rename_to_axis, schema_dtype
from flextool.engine.preprocess._provider_io import _provider_get
from flextool.engine.model import _capacity, _coarse_flows, _dc_power_flow, _failure, _fixed_shares, _reserve_market
from flextool.engine.model._common import (
    _drop_uncapped, _flow_node_view, _has_rows, _indirect_input_cap, _utf8_keys, _var_view,
)
from flextool.engine.model._reserve_connection import _add_connection_reserve_constraints
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.preprocess.flex_data._node_power import bounds_apply, flows_above_capacity, most_brought, most_power
from flextool.engine.preprocess.flex_data._line_capacity import ONE_UNIT

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build


def _check(d, fields: tuple[str, ...]) -> None:
    """Raise when the reserve feature is active but one of ``fields`` is not populated."""
    missing = [f for f in fields if getattr(d, f, None) is None]
    if missing:
        raise ValueError(
            f"_reserve: feature is active but data fields are not populated "
            f"(None): {missing}.  Populate them via _reserve.load_data()."
        )


# ---------------------------------------------------------------------------
# Loader


def _empty(cols: tuple[str, ...]) -> pl.DataFrame:
    """Empty frame with the axis dtype of every column in ``cols``."""
    return pl.DataFrame(schema={c: schema_dtype(None, c) for c in cols})


_PRUN = {"process": "p", "reserve": "r", "upDown": "ud", "node": "n"}
_RUG = {"reserve": "r", "upDown": "ud", "group": "g"}


def load_data(inp: Path | str, sd: Path | str, dt: pl.DataFrame | None = None, *, provider=None) -> dict:
    """Reserve sets and the reservation timeseries, as ``field_name -> DataFrame | Param``.

    The caller merges the dict into FlexData.  Empty when ``reserve__upDown__group`` has no rows (the
    feature is off).  ``inp`` / ``sd`` are the input and solve_data directories (files are read through
    ``provider``); ``dt`` clips the reservation to the steps of the horizon (None keeps every row).
    The remaining reserve fields (prundt, process_reserve_upDown_node_active, reliability, penalty,
    max_share, ratio values) are filled by the derived- and direct-parameter passes; ``group_node`` comes from
    ``_group_slack.load_data`` (None when no group has a node).
    """
    inp = Path(inp)
    sd = Path(sd)
    out: dict = {}

    rug = _provider_get(provider, sd / "reserve__upDown__group.csv")
    if rug is None or rug.height == 0:
        return out
    out["reserve_upDown_group"] = rug.pipe(rename_to_axis, _RUG).select("r", "ud", "g")

    # Requirement method partitions of reserve__upDown__group (always present, possibly empty).
    for method in ("timeseries", "dynamic", "n_1"):
        df = _provider_get(provider, sd / f"reserve__upDown__group__method_{method}.csv")
        if df is not None and df.height > 0:
            df = df.pipe(rename_to_axis, _RUG).select("r", "ud", "g", "method")
        else:
            df = pl.DataFrame(schema={"r": schema_dtype(None, "r"), "ud": schema_dtype(None, "ud"),
                                      "g": schema_dtype(None, "g"), "method": pl.Utf8})
        out[f"reserve_upDown_group_method_{method}"] = df

    # Processes whose flow drives a dynamic requirement / whose failure sets an n-1 requirement.
    for name in ("process_reserve_upDown_node_increase_reserve_ratio",
                 "process_reserve_upDown_node_large_failure_ratio"):
        df = _provider_get(provider, sd / f"{name}.csv")
        if df is not None:
            out[name] = (df.pipe(rename_to_axis, _PRUN).select("p", "r", "ud", "n") if df.height > 0
                         else _empty(("p", "r", "ud", "n")))

    # Reservation timeseries (r, ud, g, d, t), from the long-format pdtReserve_upDown_group.
    pdtR = _provider_get(provider, sd / "pdtReserve_upDown_group.csv")
    if pdtR is not None and pdtR.height > 0:
        pdtR = pdtR.pipe(rename_to_axis, {"reserve": "r", "upDown": "ud", "group": "g", "period": "d", "time": "t"})
        res_only = (pdtR.filter(pl.col("param") == "reservation")
                    .select("r", "ud", "g", "d", "t", "value")
                    .with_columns(value=pl.col("value").cast(pl.Float64, strict=False).fill_null(0.0)))
        if dt is not None and dt.height > 0:
            res_only = res_only.join(dt, on=["d", "t"], how="inner")
        out["pdtReserve_upDown_group_reservation"] = Param(("r", "ud", "g", "d", "t"), res_only)

    # A market stage's fixed reserve awards and a realization's released reserves (_reserve_market).
    out["reserve_released_dt"] = _reserve_market.load_release(provider)
    out["p_fix_reserve"] = _reserve_market.load_fix(provider, out["reserve_released_dt"])
    return out


# Reserve fields keyed on (r, ud, g): the requirement sets and the group parameters.
_RUG_SETS = ("reserve_upDown_group", "reserve_upDown_group_method_timeseries",
             "reserve_upDown_group_method_dynamic", "reserve_upDown_group_method_n_1")
_RUG_PARAMS = ("pdtReserve_upDown_group_reservation", "p_reserve_upDown_group_penalty_reserve",
               "p_reserve_upDown_group_reserve_duration", "p_reserve_upDown_group_increase_reserve_ratio")


def drop_groups_without_nodes(d) -> None:
    """Leave out the reserves of groups that have no node in the solve (no ``group__node`` row), with a warning
    naming the groups that have a reserve_method other than no_reserve.

    No node of such a group can hold its reserve, and no flow of the solve drives or fails into it, so its
    requirement has nothing to act on; written, it would be met by shortfall only, at the reserve penalty.  The
    requirement sets and the (r, ud, g) parameters keep the other groups; with none left the reserve fields are
    None (the feature is off), as for a model without reserves.  Changes ``d`` in place.
    """
    from flextool import run_warnings

    rug = getattr(d, "reserve_upDown_group", None)
    if not _has_rows(rug):
        return
    gn = getattr(d, "group_node", None)
    with_nodes = (set(gn.get_column("g").cast(pl.Utf8).unique().to_list()) if _has_rows(gn) else set())
    empty = sorted(set(rug.get_column("g").cast(pl.Utf8).unique().to_list()) - with_nodes)
    if not empty:
        return
    # A group with reserve_method no_reserve (the default) has no requirement to lose: left out silently.
    required = {str(g) for name in _RUG_SETS[1:] if _has_rows(getattr(d, name, None))
                for g in getattr(d, name).get_column("g").cast(pl.Utf8).unique().to_list()}
    run_warnings.warn_grouped("W-0586", [g for g in empty if g in required], per_run=True)
    keep = pl.col("g").cast(pl.Utf8).is_in(sorted(with_nodes))
    kept = rug.filter(keep)
    for name in _RUG_SETS:
        frame = getattr(d, name, None)
        if frame is not None:
            setattr(d, name, frame.filter(keep) if kept.height > 0 else None)
    for name in _RUG_PARAMS:
        param = getattr(d, name, None)
        if param is not None:
            setattr(d, name, Param(param.dims, param.frame.filter(keep), name=param.name)
                    if kept.height > 0 else None)


# ---------------------------------------------------------------------------
# Shortfall scale and penalty (shared with the output layer)


def _flow_requirement_bound(d, ratio_set, ratio_param, rug_sel, side: str, *, per_process_max: bool = False,
                            share: "Param | None" = None, part: "dict | None" = None, of_each: bool = False) -> "pl.LazyFrame | None":
    """Largest value of one flow-driven reserve requirement, per ``(r, ud, g, d, t)`` (Utf8 keys).

    The requirement Σ v_flow · unitsize · ratio over the arcs whose ``side`` (``"sink"`` or ``"source"``)
    is a node n of group g with ``(p, r, ud, n)`` in ``ratio_set``, with v_flow replaced by its
    structural upper bound p_flow_upper (per unitsize: existing + the most the process can invest by that period
    in a solve that invests, the capacity in service in one that cannot; max_flow_for_unconstrained_variables for
    unlimited invest and conversion_flow_coeff = 0 arcs).  With ``per_process_max`` the bound is summed over each process's own arcs and the result is
    the max over processes (the n-1 requirement: one row per failing process), each × its ``share`` ``(p, d, t)``
    (the part of it that fails, ``_failure.failing_share``; 1 without a row); of *part* (:func:`_n_1_failing`) at most ``most`` of its row in
    ``exact``, and in place of the flow the ``value`` of its row in ``full``, a full subunit; otherwise the sum over
    all arcs (the dynamic requirement).  With *of_each* the bound of each process: ``p`` is a key too.  An AC line in whole units carries no more than the units that it can have
    (``_node_power.most_power``), also without limits of its own.  On the source side the bound of an arc in process_source_sink_eff is
    multiplied by the full-load draw per unit of flow, ``slope + section`` (:func:`_with_full_load_draw`):
    the requirement counts the flow drawn from the node, ``v_flow · slope + v_online · section``, and
    ``v_online ≤ p_flow_upper``.  In a solve with N-1 security or lines in whole units that can add capacity, the flows of a process at one node are together at most what can
    leave the node, or reach it (``_node_power.most_brought``), × ``ratio``.  None when there is nothing to sum.
    """
    if (ratio_set is None or ratio_set.height == 0 or ratio_param is None
            or rug_sel is None or rug_sel.height == 0):
        return None
    gn = getattr(d, "group_node", None)
    pss = getattr(d, "process_source_sink", None)
    fu = getattr(d, "p_flow_upper", None)
    us = getattr(d, "p_unitsize", None)
    if gn is None or gn.height == 0 or pss is None or pss.height == 0:
        return None
    if fu is None or us is None:
        raise ValueError(
            "_reserve: a dynamic / n-1 reserve requirement needs "
            "p_flow_upper and p_unitsize to size its shortfall variable.")
    sel = (keys_utf8(ratio_set.lazy().select("p", "r", "ud", "n"), ["p", "r", "ud", "n"])
           .join(keys_utf8(gn.lazy().select("g", "n"), ["g", "n"]), on="n", how="inner")
           .join(keys_utf8(rug_sel.lazy().select("r", "ud", "g"), ["r", "ud", "g"]), on=["r", "ud", "g"], how="inner")
           .join(keys_utf8(ratio_param.frame.lazy().select("p", "r", "ud", "n", "value"), ["p", "r", "ud", "n"])
                 .rename({"value": "__ratio"}),
                 on=["p", "r", "ud", "n"], how="inner"))
    arcs = keys_utf8(pss.lazy().select("p", "source", "sink"), ["p", "source", "sink"]).with_columns(pl.col(side).alias("n"))
    upper = promote_param_to_dt(fu, d.dt)
    upper = keys_utf8(upper.select("p", "source", "sink", "d", "t", "value"), ["p", "source", "sink", "d", "t"])
    us_lf = keys_utf8(us.frame.lazy().select("p", "value"), ["p"]).rename({"value": "__us"})
    upper = _within_whole_units(d, upper)
    bound = (sel.join(arcs, on=["p", "n"], how="inner")
             .join(upper, on=["p", "source", "sink"], how="inner")
             .join(us_lf, on="p", how="inner")
             .with_columns((pl.col("value") * pl.col("__us") * pl.col("__ratio")).abs().alias("value")))
    if side == "source":
        bound = _with_full_load_draw(d, bound)
    # The reverse flow v_flow_back of one-variable and DC arcs arrives at the arc's source and leaves its sink;
    # its bound is the arc's (maxFlow_back), lossless (no full-load draw factor).
    back = _back_arcs(d)
    if back is not None:
        other = "source" if side == "sink" else "sink"
        b_arcs = keys_utf8(back.lazy().select("p", "source", "sink"), ["p", "source", "sink"]).with_columns(
            pl.col(other).alias("n"))
        b_bound = (sel.join(b_arcs, on=["p", "n"], how="inner")
                   .join(upper, on=["p", "source", "sink"], how="inner")
                   .join(us_lf, on="p", how="inner")
                   .with_columns((pl.col("value") * pl.col("__us") * pl.col("__ratio")).abs().alias("value")))
        bound = pl.concat([bound, b_bound.select(bound.collect_schema().names())])
    # Fixed summation order over the arcs (the joins leave row order unspecified); a forward and a reverse
    # arc of one process at one node differ only in n, the value breaks any remaining tie.
    bound = bound.sort("r", "ud", "g", "d", "t", "p", "source", "sink", "n", "value")
    if (above := flows_above_capacity(d)) is not None:
        bound = bound.join(above, on=["p", "d"], how="left", maintain_order="left").with_columns(value=pl.col("value") * pl.col("above").fill_null(1.0)).drop("above")
    if bounds_apply(d):
        bound = _within_node(d, bound, ratio_param, taken=side == "source")
    if per_process_max:
        by_process = bound.group_by("r", "ud", "g", "p", "d", "t", maintain_order=True).agg(pl.col("value").sum())
        if share is not None:
            by_process = (by_process.join(share.frame.lazy().rename({"value": "__share"}), on=["p", "d", "t"], how="left")
                          .with_columns(pl.col("value") * pl.col("__share").fill_null(1.0)))
        keys = ["r", "ud", "g", "p", "d", "t"]
        exact, full = (part["exact"], part["full"]) if part is not None else (None, None)
        if exact is not None:
            most = keys_utf8(exact.lazy().rename({"p_fail": "p"}).select(*keys, "most"), keys)
            by_process = (by_process.join(most, on=keys, how="left")
                          .with_columns(pl.min_horizontal(pl.col("value"), pl.col("most"))))
        if full is not None:
            subunit = keys_utf8(full.lazy().rename({"p_fail": "p"}).select(*keys, "value"), keys)
            by_process = pl.concat([by_process.select(*keys, "value").join(subunit, on=keys, how="anti"), subunit])
        if of_each:
            return by_process.select(*keys, "value")
        return (by_process.group_by("r", "ud", "g", "d", "t").agg(pl.col("value").max()))
    return bound.group_by("r", "ud", "g", "d", "t", maintain_order=True).agg(pl.col("value").sum())


def _within_whole_units(d, upper: pl.LazyFrame) -> pl.LazyFrame:
    """*upper* ``(p, source, sink, d, t, value)`` [units of unitsize], with the value of the AC lines whose whole units a row bounds (``line_in_service_max``) at most what these can
    carry.  Without a limit of its own such a line has ``max_flow_for_unconstrained_variables`` in p_flow_upper."""
    bounded = [frame for units in (getattr(d, "p_new_line_one_unit", None), getattr(d, "p_dc_line_most_units", None)) if (frame := frame_of(units, nonempty=True)) is not None]
    if not bounded:
        return upper
    lines = pl.concat([keys_utf8(frame.select("p"), ["p"]) for frame in bounded]).unique()
    most = (most_power(d, lines).join(keys_utf8(d.p_unitsize.frame, ["p"]).select("p", size="value"), on="p").select("p", "d", __most=pl.col("most") / pl.col("size")))
    return upper.join(most.lazy(), on=["p", "d"], how="left").with_columns(value=pl.min_horizontal("value", "__most")).drop("__most")


def _within_node(d, bound: pl.LazyFrame, ratio: Param, *, taken: bool) -> pl.LazyFrame:
    """The rows *bound* ``(r, ud, g, d, t, p, source, sink, n, value)`` [MW × *ratio*] added up per process and node, each at most what the process can bring to the node (or take from
    it) × its ratio."""
    keys = ["r", "ud", "g", "d", "t", "p", "n"]
    rows = bound.group_by(keys, maintain_order=True).agg(pl.col("value").sum()).collect()
    most = most_brought(d, rows.select("p", "n").unique(), taken)
    of_ratio = keys_utf8(ratio.frame.lazy().select("p", "r", "ud", "n", __ratio="value").collect(), ["p", "r", "ud", "n"])
    return (rows.join(most, on=["p", "n", "d"], how="left", maintain_order="left").join(of_ratio, on=["p", "r", "ud", "n"], how="left", maintain_order="left")
            .with_columns(value=pl.min_horizontal("value", pl.col("most") * pl.col("__ratio").abs())).select(*keys, "value").lazy())


def _back_arcs(d) -> "pl.DataFrame | None":
    """(p, source, sink) of the arcs with a reverse-flow variable v_flow_back (one-variable and DC arcs), as
    model/core/ declares them; None when there are none."""
    from flextool.engine.model.core._prepare import _two_way_one_var_arcs

    if not _has_rows(getattr(d, "process_source_sink", None)):
        return None
    arcs = _two_way_one_var_arcs(d)
    return arcs if _has_rows(arcs) else None


def _with_full_load_draw(d, bound: "pl.LazyFrame") -> "pl.LazyFrame":
    """``bound`` (Utf8 keys p, source, sink, d, t; ``value``) with ``value`` × (slope + section) on the arcs of
    process_source_sink_eff: the input drawn at full load per unit of flow.  slope 1 where p_slope has no row;
    section only for min_load_efficiency units with online variables (as in nodeBalance_eq).  Unchanged
    without process_source_sink_eff or p_slope (hand-built data)."""
    eff = getattr(d, "process_source_sink_eff", None)
    slope = getattr(d, "p_slope", None)
    if eff is None or eff.height == 0 or slope is None:
        return bound
    keys = ["p", "source", "sink"]
    eff_lf = keys_utf8(eff.lazy().select(keys), keys).unique().with_columns(pl.lit(True).alias("__eff"))
    slope_lf = keys_utf8(promote_param_to_dt(slope, d.dt).select("p", "d", "t", pl.col("value").alias("__slope")),
                   ["p", "d", "t"])
    out = (bound.join(eff_lf, on=keys, how="left")
           .join(slope_lf, on=["p", "d", "t"], how="left"))
    out = _with_section(d, out.rename({"p": "__p"})).rename({"__p": "p"})
    factor = pl.col("__slope").fill_null(1.0) + pl.col("__sec").fill_null(0.0)
    return (out.with_columns(pl.when(pl.col("__eff").fill_null(False)).then(pl.col("value") * factor)
                             .otherwise(pl.col("value")).alias("value"))
            .drop("__eff", "__slope", "__sec"))


def group_demand_requirement(d) -> "Param | None":
    """The demand term of the dynamic requirement, MW per ``(r, ud, g, d, t)``.

    group_demand[r,ud,g,d,t] = ratio_g[r,ud,g] · Σ_{n : (g,n) ∈ group_node} max(−inflow[n,d,t], 0) / Δt[d,t]
    for the groups of ``reserve_upDown_group_method_dynamic`` with a ``reserve__upDown__group``
    ``increase_reserve_ratio`` (``p_reserve_upDown_group_increase_reserve_ratio``).  ``inflow`` is MWh per
    step (``nodeBalance_eq``), so dividing by the step duration gives MW in the step.  The demand of each
    node is its negative inflow (``p_negative_inflow``: the real demand, before the invest-solve energy
    margin, which is an adequacy device and not load), clipped per node before the group sum, so a node with
    positive inflow neither counts nor offsets another node's demand.  Zero rows are dropped.  Shared by
    the reserveBalance_dynamic_eq row and the shortfall scale.  None when no group has a ratio.
    """
    ratio = getattr(d, "p_reserve_upDown_group_increase_reserve_ratio", None)
    method_dyn = getattr(d, "reserve_upDown_group_method_dynamic", None)
    gn = getattr(d, "group_node", None)
    neg = getattr(d, "p_negative_inflow", None)
    step = getattr(d, "p_step_duration", None)
    if (ratio is None or method_dyn is None or method_dyn.height == 0 or gn is None or gn.height == 0
            or neg is None or step is None):
        return None
    keys = ["r", "ud", "g", "d", "t"]
    dyn_rug = method_dyn.select("r", "ud", "g").unique()
    sel = (keys_utf8(ratio.frame.lazy().select("r", "ud", "g", pl.col("value").alias("__ratio")), ["r", "ud", "g"])
           .join(keys_utf8(dyn_rug.lazy(), ["r", "ud", "g"]), on=["r", "ud", "g"], how="semi")
           .join(keys_utf8(gn.lazy().select("g", "n"), ["g", "n"]).unique(), on="g", how="inner"))
    dt_u = keys_utf8(d.dt.lazy().select("d", "t"), ["d", "t"])
    demand = (keys_utf8(neg.frame.lazy().select("n", "d", "t", "value"), ["n", "d", "t"])
              .join(dt_u, on=["d", "t"], how="semi")
              .with_columns((-pl.col("value")).clip(lower_bound=0.0).alias("__dem")))
    step_lf = keys_utf8(step.frame.lazy().select("d", "t", pl.col("value").alias("__dt")), ["d", "t"])
    comp = (sel.join(demand, on="n", how="inner")
            .sort("r", "ud", "g", "d", "t", "n")  # fixed summation order over the nodes
            .group_by("r", "ud", "g", "d", "t", "__ratio", maintain_order=True).agg(pl.col("__dem").sum())
            .join(step_lf, on=["d", "t"], how="inner")
            .select("r", "ud", "g", "d", "t", value=pl.col("__ratio") * pl.col("__dem") / pl.col("__dt"))
            .filter(pl.col("value") != 0.0))
    base = dyn_rug.join(d.dt.select("d", "t"), how="cross")
    frame = (base.with_columns([pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in keys])
             .lazy()
             .join(comp.rename({k: f"__{k}" for k in keys}), on=[f"__{k}" for k in keys], how="inner")
             .select(*keys, "value")
             .sort(keys)
             .collect())
    if frame.height == 0:
        return None
    return Param(tuple(keys), frame)


def largest_failures(d) -> pl.DataFrame:
    """``(r, ud, g, p, d, t, value)`` (Utf8 keys), MW: the most that the failure of each process p can take away in the n-1 requirement of (r, ud, g), its own reserve included: what
    :func:`reserve_shortfall_scale` takes the largest of."""
    share, failing = _failure.failing_share(d), _n_1_failing(d, _group_nodes(d))
    parts = [_flow_requirement_bound(d, d.process_reserve_upDown_node_large_failure_ratio, d.p_process_reserve_upDown_node_large_failure_ratio_value, failing[ud]["n1_rug"], side,
                                     per_process_max=True, share=share, part=failing[ud], of_each=True) for ud, side in (("up", "sink"), ("down", "source")) if ud in failing]
    return pl.concat([part.collect() for part in parts if part is not None])


def reserve_shortfall_scale(d) -> "Param | None":
    """Per-``(r, ud, g, d, t)`` multiplier of ``vq_reserve``.

    vq_reserve is a fraction in [0, 1] (bounded for numerics); the shortfall in MW is
    vq_reserve · scale, used identically in every reserveBalance row, in the objective penalty and in the
    output reconstruction.  scale is the largest requirement the group can have, so the shortfall can
    always cover the whole requirement:

    * reservation wherever it is authored (a timeseries-only model has scale = reservation);
    * dynamic groups: Σ over the flows that drive the requirement of
      p_flow_upper · unitsize · increase_reserve_ratio (× slope + section for a flow drawn on an
      efficiency arc), plus the group's demand term (:func:`group_demand_requirement`, exact);
    * n-1 groups: the max over failing processes of Σ over that process's large-failure flows of
      p_flow_upper · unitsize · large_failure_ratio, or what its large_failure_method takes of it: × 1/n, one full subunit, or
      at most one full subunit and the capacity that the solve can build (``_failure``) — the largest single n-1 row
      (one row per failing process);
    * a group combining methods sums the applicable components.

    Returns the reservation Param itself when no dynamic / n-1 group exists; None when there is nothing
    to scale by.
    """
    rug = getattr(d, "reserve_upDown_group", None)
    if rug is None or rug.height == 0:
        return None
    res = getattr(d, "pdtReserve_upDown_group_reservation", None)
    irr_set = getattr(d, "process_reserve_upDown_node_increase_reserve_ratio", None)
    irr_val = getattr(d, "p_process_reserve_upDown_node_increase_reserve_ratio_value", None)
    lfr_set = getattr(d, "process_reserve_upDown_node_large_failure_ratio", None)
    lfr_val = getattr(d, "p_process_reserve_upDown_node_large_failure_ratio_value", None)
    parts: list = []
    method_dyn = getattr(d, "reserve_upDown_group_method_dynamic", None)
    if method_dyn is not None and method_dyn.height > 0:
        dyn_rug = method_dyn.select("r", "ud", "g").unique()
        for side in ("sink", "source"):
            part = _flow_requirement_bound(d, irr_set, irr_val, dyn_rug, side)
            if part is not None:
                parts.append(part)
        demand = group_demand_requirement(d)
        if demand is not None:
            parts.append(keys_utf8(demand.frame.lazy(), ["r", "ud", "g", "d", "t"]))
    method_n1 = getattr(d, "reserve_upDown_group_method_n_1", None)
    if method_n1 is not None and method_n1.height > 0:
        share = _failure.failing_share(d)
        capped = _n_1_failing(d, _group_nodes(d)) if _failure.has_caps(d) else {}
        for ud, side in (("up", "sink"), ("down", "source")):
            n1_rug = method_n1.filter(pl.col("ud").cast(pl.Utf8) == ud).select("r", "ud", "g").unique()
            part = _flow_requirement_bound(d, lfr_set, lfr_val, n1_rug, side, per_process_max=True, share=share,
                                           part=capped.get(ud))
            if part is not None:
                parts.append(part)
    if not parts:
        return res
    keys = ["r", "ud", "g", "d", "t"]
    if res is not None and res.frame.height > 0:
        parts.append(keys_utf8(promote_param_to_dt(res, d.dt).select(*keys, "value"), keys))
    # Fixed summation order: the parts in list order within each key.
    comp = (pl.concat([p.select(*keys, pl.col("value").cast(pl.Float64), pl.lit(i).alias("__part"))
                       for i, p in enumerate(parts)])
            .sort(*keys, "__part")
            .group_by(keys, maintain_order=True).agg(pl.col("value").sum()))
    base = rug.select("r", "ud", "g").join(d.dt.select("d", "t"), how="cross")
    frame = (keys_utf8(base.lazy(), ["r", "ud", "g"])
             .with_columns(pl.col("d").cast(pl.Utf8).alias("__d"), pl.col("t").cast(pl.Utf8).alias("__t"))
             .join(comp.rename({"d": "__d", "t": "__t"})
                   .with_columns(pl.col("__d").cast(pl.Utf8), pl.col("__t").cast(pl.Utf8)),
                   on=["r", "ud", "g", "__d", "__t"], how="left")
             .with_columns(pl.col("value").fill_null(0.0))
             .filter(pl.col("value") != 0.0)
             .collect())
    if frame.height == 0:
        return None
    # Restore the key dtypes of ``base`` (Enum axes).
    frame = (base.with_columns(pl.col("r").cast(pl.Utf8).alias("__r"),
                               pl.col("ud").cast(pl.Utf8).alias("__ud"),
                               pl.col("g").cast(pl.Utf8).alias("__g"),
                               pl.col("d").cast(pl.Utf8).alias("__d"),
                               pl.col("t").cast(pl.Utf8).alias("__t"))
             .join(frame.select(pl.col("r").alias("__r"), pl.col("ud").alias("__ud"), pl.col("g").alias("__g"),
                                "__d", "__t", "value"),
                   on=["__r", "__ud", "__g", "__d", "__t"], how="inner")
             .select(*keys, "value"))
    return Param(tuple(keys), frame)


def reserve_penalty(d) -> "Param | None":
    """``penalty_reserve`` dense over ``reserve_upDown_group``.

    Every ``(r, ud, g)`` gets a penalty: the authored ``p_reserve_upDown_group_penalty_reserve`` where
    present, else :data:`~flextool.engine.preprocess.params._direct.PENALTY_RESERVE_DEFAULT` — a group with a
    requirement but no authored penalty must not get a free shortfall.  None only when the feature is off.
    """
    from flextool.engine.preprocess.params._direct import PENALTY_RESERVE_DEFAULT

    rug = getattr(d, "reserve_upDown_group", None)
    if rug is None or rug.height == 0:
        return None
    keys = ["r", "ud", "g"]
    base = rug.lazy().select(keys).unique(maintain_order=True)
    pen = getattr(d, "p_reserve_upDown_group_penalty_reserve", None)
    if pen is not None:
        authored = keys_utf8(pen.frame.lazy().select(*keys, "value"), keys)
        base = (base.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in keys)
                .join(authored.rename({k: f"__{k}" for k in keys}), on=[f"__{k}" for k in keys], how="left")
                .drop([f"__{k}" for k in keys]))
    else:
        base = base.with_columns(value=pl.lit(None, dtype=pl.Float64))
    out = base.with_columns(pl.col("value").cast(pl.Float64).fill_null(PENALTY_RESERVE_DEFAULT)).collect()
    return Param(("r", "ud", "g"), out.lazy())


# ---------------------------------------------------------------------------
# Index sets shared by the variables and the rows

# (ud, n-1 row family, side of the failing flow that is a group node, the other side)
_N_1_DIRECTIONS = (("up", "reserveBalance_up_n_1_eq", "sink", "source"),
                   ("down", "reserveBalance_down_n_1_eq", "source", "sink"))


def _group_nodes(d) -> pl.DataFrame:
    """(g, n) of group_node, n cast to the node axis."""
    return d.group_node.pipe(rename_to_axis, {"n": "n"})


def _providers_by_group(d, gn: pl.DataFrame) -> pl.DataFrame:
    """pruna_g (p, r, ud, n, g): the reserve providers of each reserve group, at the group's nodes."""
    return (d.process_reserve_upDown_node_active
            .join(gn, on="n", how="inner")
            .join(d.reserve_upDown_group, on=["r", "ud", "g"], how="inner")
            .select("p", "r", "ud", "n", "g"))


def providers_of_failures(d) -> pl.DataFrame:
    """The rows ``(p, r, ud, n, g)`` of :func:`_providers_by_group` whose reserve can replace power that a failure takes from a DC power-flow network with N-1
    security: all but the AC lines of the network.  A line makes no power, it brings it from its other node, and what it has free is in the flows after the outage.  An ``is_DC``
    connection can, where its other node is in no part of the network that lines can join to that of the failure (``_n_1_injection._replacing``)."""
    providers, lines = _providers_by_group(d, _group_nodes(d)), getattr(d, "dc_line_period", None)
    return providers if lines is None else providers.join(lines.select("p").unique(), on="p", how="anti", maintain_order="left")


def _n_1_failing(d, gn: pl.DataFrame) -> "dict[str, dict[str, pl.DataFrame]]":
    """Failing processes of the n-1 groups, per direction ``ud``.

    Each entry has ``n1_rug`` (r, ud, g) of the n-1 groups of that direction, ``lfr_g`` (p, r, ud, n, g) the
    large-failure relationships at the group's nodes, ``fail_arcs`` the failing v_flow arcs (p_fail and the arc's
    nodes, the group-side node as n), ``fail_back_arcs`` the failing v_flow_back arcs (the group-side node, the
    arc's source for up and its sink for down, as n; None without any), ``fail_g`` (r, ud, g, p_fail) sorted, and how
    much of each process fails (``_failure``): ``share`` (p_fail, d, t), the part of its flow and its own reserve, None when all fail whole, without
    the steps of ``full`` (r, ud, g, p_fail, d, t), where a full subunit fails whatever the flow is (``_failure.full_subunit``), or None, and
    ``exact`` (``_failure.exact_subunit``), or None.
    Empty when the n-1 method has no group, ratio or failing arc.  The caller checks that v_flow exists.
    """
    method_n1 = getattr(d, "reserve_upDown_group_method_n_1", None)
    lfr_set = getattr(d, "process_reserve_upDown_node_large_failure_ratio", None)
    lfr_param = getattr(d, "p_process_reserve_upDown_node_large_failure_ratio_value", None)
    if (method_n1 is None or method_n1.height == 0 or lfr_set is None or lfr_set.height == 0
            or lfr_param is None or d.process_source_sink is None):
        return {}
    unit_share = _failure.failing_share(d)
    providers = _providers_by_group(d, gn)
    out: dict[str, dict[str, pl.DataFrame]] = {}
    for ud_filter, _name, side, _other in _N_1_DIRECTIONS:
        n1_rug = method_n1.filter(pl.col("ud") == ud_filter).select("r", "ud", "g").unique()
        if n1_rug.height == 0:
            continue
        lfr_g = (lfr_set.join(gn, on="n", how="inner")
                 .join(n1_rug, on=["r", "ud", "g"], how="inner")
                 .select("p", "r", "ud", "n", "g"))
        if lfr_g.height == 0:
            continue
        # n is the sink of the failing flow (up) or its source (down).
        pss_idx = (d.process_source_sink.pipe(rename_to_axis, {side: "n"})
                   .select("p", *(("source", "n") if side == "sink" else ("n", "sink"))))
        fail_arcs = pss_idx.join(lfr_g, on=["p", "n"], how="inner").pipe(rename_to_axis, {"p": "p_fail"})
        # The reverse flow v_flow_back of a one-variable / DC arc arrives at the arc's source (up) and leaves its
        # sink (down): n is the other side of the arc, keyed on the large-failure relationship's (p, n).
        other = "source" if side == "sink" else "sink"
        fail_back_arcs = None
        back = _back_arcs(d)
        if back is not None:
            back_idx = (back.pipe(rename_to_axis, {other: "n"})
                        .select("p", *(("n", "sink") if other == "source" else ("source", "n"))))
            fail_back_arcs = (back_idx.join(lfr_g, on=["p", "n"], how="inner")
                              .pipe(rename_to_axis, {"p": "p_fail"}))
            if fail_back_arcs.height == 0:
                fail_back_arcs = None
        if fail_arcs.height == 0 and fail_back_arcs is None:
            continue
        failing = [fail_arcs.select("r", "ud", "g", "p_fail")]
        if fail_back_arcs is not None:
            failing.append(fail_back_arcs.select("r", "ud", "g", "p_fail"))
        fail_g = (pl.concat(failing)
                  .unique(maintain_order=True)
                  .sort("r", "ud", "g", "p_fail"))
        full = _failure.full_subunit(d, fail_g, lfr_g, providers, side, lfr_param)
        out[ud_filter] = {"n1_rug": n1_rug, "lfr_g": lfr_g, "fail_arcs": fail_arcs, "fail_back_arcs": fail_back_arcs,
                          "fail_g": fail_g, "share": _failure.share_of(unit_share, fail_g, d.dt, full), "full": full,
                          "exact": _failure.exact_subunit(d, fail_g, lfr_g, providers, side, lfr_param)}
    return out


def _reserve_total_rug(d, pruna_g: pl.DataFrame,
                       n1: "dict[str, dict[str, pl.DataFrame]]") -> "pl.DataFrame | None":
    """rug_total (r, ud, g), sorted: the groups with an n-1 row and at least one provider.

    The domain of v_reserve_total and reserve_total_upper.  None without reliability data (the reserve
    term is then left out of every reserveBalance row) or when no group qualifies.
    """
    if d.p_process_reserve_upDown_node_reliability is None or not n1 or pruna_g.height == 0:
        return None
    rug_total = (pl.concat([part["fail_g"].select("r", "ud", "g") for part in n1.values()])
                 .join(pruna_g.select("r", "ud", "g"), on=["r", "ud", "g"], how="semi")
                 .unique(maintain_order=True)
                 .sort("r", "ud", "g"))
    return rug_total if rug_total.height > 0 else None


def _by_variable(part: "dict[str, pl.DataFrame]") -> "pl.DataFrame | None":
    """fail_unit (r, ud, g, p_fail): the rows of ``fail_g`` of one direction of :func:`_n_1_failing` whose loss is the variable
    v_reserve_failure: those with *exact_subunit*.  None without any."""
    if part["exact"] is None:
        return None
    keys = ["r", "ud", "g", "p_fail"]
    return part["fail_g"].join(part["exact"].select(keys).unique(), on=keys, how="semi", maintain_order="left")


def _by_flow(part: "dict[str, pl.DataFrame]") -> pl.DataFrame:
    """The rows of ``fail_g`` whose flow counts in some step: not a full subunit in all of them (``full``)."""
    if part["full"] is None:
        return part["fail_g"]
    return part["fail_g"].join(part["share"].frame.lazy().select("p_fail").unique().collect(), on="p_fail", how="semi", maintain_order="left")


def _rug_set(frame: pl.DataFrame) -> set[tuple[str, str, str]]:
    """(r, ud, g) of ``frame`` as label tuples."""
    return set(frame.select(pl.col(c).cast(pl.Utf8) for c in ("r", "ud", "g")).iter_rows())


# ---------------------------------------------------------------------------
# Variables


def add_variables(b: "_Build") -> None:
    """Declare v_reserve, vq_reserve, v_reserve_total, v_reserve_failure, v_full_unit_fails and v_any_subunit_online."""
    if not b.has_reserve:
        return
    m, d = b.m, b.d
    _check(d, ("reserve_upDown_group", "prundt", "dt", "process_reserve_upDown_node_active", "group_node"))

    # ─── VAR. ─── v_reserve ──────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_reserve[p,r,ud,n,d,t] ≥ 0   ∀ (p,r,ud,n,d,t) ∈ prundt
    # Reserve r in direction ud (up / down) that process p holds for node n,
    # in units of unitsize like v_flow: MW = v_reserve · unitsize[p].
    # ─── VAR. ─── v_reserve (coarse processes) ───────────────────────────────
    # v_reserve[p,r,ud,n,d,b] ≥ 0   ∀ p ∈ processCoarse, (p,r,ud,n) of prundt, (d,b) the coarse steps of p
    #   (b = its first fine step b_first)
    # One reserve per coarse step, held over its fine steps (a level: b.v_reserve is indexed on every fine step,
    # _coarse_flows.alias); the requirement rows still read it at every solve step.
    b.prundt_rows = _coarse_flows.domain(b, d.prundt)
    b.v_reserve = _coarse_flows.alias(
        b, m.add_var("v_reserve", ("p", "r", "ud", "n", "d", "t"), b.prundt_rows, lower=0.0), d.prundt)

    # ─── VAR. ─── vq_reserve ─────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # 0 ≤ vq_reserve[r,ud,g,d,t] ≤ 1 (or no upper bound, below)   ∀ (r,ud,g) ∈ reserve_upDown_group, (d,t) ∈ dt
    # Shortfall of the reserve requirement of group g, as a fraction of the
    # largest requirement: MW = vq_reserve · scale[r,ud,g,d,t]
    # (reserve_shortfall_scale).  No upper bound where the scale is what can leave the node of a new plant (_node_power.bounds_apply): power that is
    # dumped there can make the requirement larger.
    b.vq_reserve = m.add_var("vq_reserve", ("r", "ud", "g", "d", "t"),
                             d.reserve_upDown_group.join(d.dt, how="cross"), lower=0.0, upper=float("inf") if bounds_apply(d) else 1.0)

    # ─── VAR. ─── v_reserve_total ────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_reserve_total[r,ud,g,d,t] ≥ 0   ∀ (r,ud,g) ∈ rug_total, (d,t) ∈ dt
    #   rug_total = (r,ud,g) with an n-1 row (in fail_g) and at least one provider in pruna_g
    # Reserve held for group g by all its providers, MW: at most reserve_sum
    # (reserve_total_upper).  Lets each n-1 row subtract the failing
    # process's own reserve instead of repeating every other provider, and
    # replaces reserve_sum in the timeseries / dynamic rows of the same
    # group.  No cost.
    if b.v_flow is not None:
        gn = _group_nodes(d)
        n1 = _n_1_failing(d, gn)
        rug_total = _reserve_total_rug(d, _providers_by_group(d, gn), n1)
        if rug_total is not None:
            b.v_reserve_total = m.add_var("v_reserve_total", ("r", "ud", "g", "d", "t"),
                                          rug_total.join(d.dt, how="cross"), lower=0.0)

        # ─── VAR. ─── v_reserve_failure ──────────────────────────────────────
        # ─────────────────────────────────────────────────────────────────────
        # v_reserve_failure[r,ud,g,f,d,t] ≥ 0   ∀ (r,ud,g,f) ∈ fail_unit, (d,t) ∈ dt with a requirement row
        #   fail_unit = the failing units f with large_failure_method exact_subunit that can lose more than one full subunit in some step
        #               (_failure.exact_subunit)
        # What the failure of one subunit of f takes away from group g, MW: the flow it loses and the reserve it held.  At least
        # its lower bounds, reserve_failure_share and reserve_failure_full; the requirement row covers it.  No cost.
        failing = [_reserve_market.requirement_over(d, fail_unit.join(d.dt, how="cross"))
                   for part in n1.values() if (fail_unit := _by_variable(part)) is not None]
        if failing:
            b.v_reserve_failure = m.add_var("v_reserve_failure", ("r", "ud", "g", "p_fail", "d", "t"), pl.concat(failing),
                                            lower=0.0)

        # ─── VAR. ─── v_full_unit_fails ──────────────────────────────────────
        # ─────────────────────────────────────────────────────────────────────
        # v_full_unit_fails[f,r,ud,g,d,t] ∈ {0, 1}   ∀ (r,ud,g,f,d,t) ∈ exact, not certain
        #   exact   = the steps where a failing unit f with exact_subunit can lose more than one full subunit (_failure.exact_subunit)
        #   certain = a profile keeps the output of f at one full subunit or more: 1, no variable
        # 1: the failing subunit of f runs at full output (and holds no reserve); 0: it is the only one that runs, and holds all
        # of f's reserve.  No cost, no inter-temporal link.
        # ─── VAR. ─── v_full_unit_fails (coarse processes) ───────────────────
        # v_full_unit_fails[f,r,ud,g,d,b] ∈ {0, 1}   ∀ f ∈ processCoarse, (d,b) the coarse steps of f (b = its first fine step)
        # One per coarse step, held over its fine steps (a level, _coarse_flows.alias), as the flow and the reserve of f.
        undecided = [part["exact"].filter(~pl.col("certain")).pipe(rename_to_axis, {"p_fail": "p"}).select("p", "r", "ud", "g", "d", "t")
                     for part in n1.values() if part["exact"] is not None]
        if (index := _with_requirement(b, undecided, ("p", "r", "ud", "g", "d", "t"))) is not None:
            b.v_full_unit_fails = _coarse_flows.alias(
                b, m.add_var("v_full_unit_fails", ("p", "r", "ud", "g", "d", "t"), _coarse_flows.domain(b, index), lower=0.0, upper=1.0,
                             integer=True), index)

        # ─── VAR. ─── v_any_subunit_online ───────────────────────────────────
        # ─────────────────────────────────────────────────────────────────────
        # v_any_subunit_online[f,d,t] ∈ {0, 1}   ∀ failing units f with large_failure_method full_subunit_when_online of which more than one
        #   subunit can be online, (d,t) with a requirement row
        # 1 where a subunit of f is online (reserve_failure_any_online); a full subunit then fails.  One for all requirements of f.
        # No cost, no inter-temporal link.
        # ─── VAR. ─── v_any_subunit_online (coarse processes) ────────────────
        # v_any_subunit_online[f,d,b] ∈ {0, 1}   ∀ f ∈ processCoarse, (d,b) the coarse steps of f (b = its first fine step)
        # One per coarse step, held over its fine steps, as the units online of f.
        several = [part["full"].filter(pl.col("units") > ONE_UNIT).pipe(rename_to_axis, {"p_fail": "p"}).select("p", "r", "ud", "g", "d", "t")
                   for part in n1.values() if part["full"] is not None]
        if (index := _with_requirement(b, several, ("p", "d", "t"))) is not None:
            b.v_any_subunit_online = _coarse_flows.alias(
                b, m.add_var("v_any_subunit_online", ("p", "d", "t"), _coarse_flows.domain(b, index), lower=0.0, upper=1.0, integer=True), index)
        _failure.note_methods(b, n1)


def _with_requirement(b: "_Build", index: "list[pl.DataFrame]", dims: tuple[str, ...]) -> "pl.DataFrame | None":
    """The rows *dims* of a yes/no variable of the *index* frames ``(p, r, ud, g, d, t)``, without the steps in which no requirement row is written (but
    where a process is coarse).  None without any."""
    if not index:
        return None
    rows = pl.concat(index)
    if not b.has_coarse_proc:
        rows = _reserve_market.requirement_over(b.d, rows)
    rows = rows.select(dims).unique(maintain_order=True)
    return rows if rows.height > 0 else None


# ---------------------------------------------------------------------------
# Constraints


def _back_in_terms(b: "_Build", back_view: Var, arcs: pl.DataFrame, us, ratio, *, p_col: str,
                   over: tuple[str, ...], key: str) -> dict:
    """Σ over ``arcs`` (``p_col``, n, sink, ...; n the arc's source) of the reverse flow arriving at n, × ``ratio``,
    MW: ``v_flow_back · unitsize · slope`` on an arc of process_source_sink_eff, as in nodeBalance_eq, else
    ``v_flow_back · unitsize`` (``_dc_power_flow.split_by_slope_at_source``).  Keys ``key`` and ``<key>_noEff``."""
    sloped, plain = _dc_power_flow.split_by_slope_at_source(arcs, b.d, p_col=p_col, source_col="n")
    terms: dict = {}
    if sloped is not None:
        slope = b.d.p_slope
        if p_col != "p":
            slope = Param((p_col, *slope.dims[1:]), slope.frame.pipe(rename_to_axis, {"p": p_col}))
        terms[key] = Sum(Where(back_view * us * slope * ratio, sloped), over=over)
    if plain.height > 0:
        terms[key if sloped is None else f"{key}_noEff"] = Sum(Where(back_view * us * ratio, plain), over=over)
    return terms


def _drawn_terms(b: "_Build", flow_view: Var, arcs: pl.DataFrame, us, ratio, *, p_col: str,
                 over: tuple[str, ...]) -> dict:
    """Σ over ``arcs`` of the flow a process draws from the arc's source node n, × ``ratio``, MW.

    ``arcs`` holds ``(p_col, n, sink, ...)`` with n the source node; ``flow_view`` is v_flow with its source
    relabelled n (and p relabelled ``p_col``).  As in nodeBalance_eq, an arc in process_source_sink_eff
    draws ``v_flow · unitsize · slope`` plus, for a min_load_efficiency unit with online variables,
    ``v_online · section · unitsize``; any other arc draws ``v_flow · unitsize``.  Keys ``noEff``, ``eff``,
    ``section_linear`` / ``section_integer``.  Without process_source_sink_eff or p_slope (hand-built data)
    every arc draws ``v_flow · unitsize``.
    """
    d = b.d

    def _flows(frame: pl.DataFrame, slope=None):
        expr = flow_view * us
        if slope is not None:
            expr = expr * slope
        return Sum(Where(expr * ratio, frame), over=over)

    eff = getattr(d, "process_source_sink_eff", None)
    slope = getattr(d, "p_slope", None)
    if eff is None or eff.height == 0 or slope is None:
        return {"noEff": _flows(arcs)}
    eff_keys = (eff.pipe(rename_to_axis, {"p": p_col, "source": "n"}).select(p_col, "n", "sink").unique())
    arcs_eff = arcs.join(eff_keys, on=[p_col, "n", "sink"], how="semi")
    if arcs_eff.height == 0:
        return {"noEff": _flows(arcs)}
    arcs_no = arcs.join(eff_keys, on=[p_col, "n", "sink"], how="anti")

    def _on_p(param: Param) -> Param:
        if p_col == "p":
            return param
        return Param((p_col, *param.dims[1:]), param.frame.pipe(rename_to_axis, {"p": p_col}))

    terms: dict = {}
    if arcs_no.height > 0:
        terms["noEff"] = _flows(arcs_no)
    terms["eff"] = _flows(arcs_eff, _on_p(slope))
    section = getattr(d, "p_section", None)
    pml = getattr(d, "process_min_load_eff", None)
    if b.has_minload_eff and section is not None and pml is not None:
        pml_p = pml.pipe(rename_to_axis, {"p": p_col}) if p_col != "p" else pml
        for kind, v_online in (("linear", b.v_online_linear), ("integer", b.v_online_integer)):
            if v_online is None:
                continue
            v_on = v_online if p_col == "p" else _var_view(v_online, "", {"p": p_col}, to_axis=True)
            terms[f"section_{kind}"] = Sum(Where(Where(v_on, pml_p) * _on_p(section) * us * ratio, arcs_eff),
                                           over=over)
    return terms


def failing_flow_terms(b: "_Build", ud: str, fail_arcs: "pl.DataFrame | None", fail_back: "pl.DataFrame | None",
                       share: "Param | None") -> dict:
    """The flow that is lost, x of the reserveBalance_{up,down}_n_1_eq header, × *share* ``(p_fail, d, t)``, only where it has a row: of the arcs *fail_arcs* and
    *fail_back* of :func:`_n_1_failing` (or some of them; a further key column of theirs stays open)."""
    side, other = {name: ends for name, _row, *ends in _N_1_DIRECTIONS}[ud]
    d = b.d
    # The failing process f is the dim p_fail: unitsize and ratio re-keyed on it.
    us_fail = Param(("p_fail",), d.p_unitsize.frame.pipe(rename_to_axis, {"p": "p_fail"}))
    ratio_fail = Param(("p_fail", "r", "ud", "n"),
                       d.p_process_reserve_upDown_node_large_failure_ratio_value.frame.pipe(rename_to_axis, {"p": "p_fail"}))
    terms: dict = {}
    if ud == "down" and _has_rows(fail_arcs):
        terms = _drawn_terms(b, _flow_node_view(b.v_flow, side, {"p": "p_fail"}), fail_arcs, us_fail,
                             ratio_fail, p_col="p_fail", over=(other, "n"))
        terms = {("n_1_failure" if k == "noEff" else f"n_1_failure_{k}"): v for k, v in terms.items()}
    elif _has_rows(fail_arcs):
        terms = {"n_1_failure": Sum(Where(_flow_node_view(b.v_flow, side, {"p": "p_fail"}) * us_fail
                                          * ratio_fail, fail_arcs), over=(other, "n"))}
    if fail_back is not None and b.v_flow_back is not None and other == "source":
        terms |= _back_in_terms(b, _flow_node_view(b.v_flow_back, other, {"p": "p_fail"}), fail_back,
                                us_fail, ratio_fail, p_col="p_fail", over=(side, "n"),
                                key="n_1_failure_back")
    elif fail_back is not None and b.v_flow_back is not None:
        terms["n_1_failure_back"] = Sum(
            Where(_flow_node_view(b.v_flow_back, other, {"p": "p_fail"}) * us_fail * ratio_fail, fail_back),
            over=(side, "n"))
    return terms if share is None else {k: v * share for k, v in terms.items()}


def own_reserve(b: "_Build", own: pl.DataFrame, share: "Param | None"):
    """own of the reserveBalance_{up,down}_n_1_eq header, × *share* ``(p_fail, d, t)``: the reserve of the providers *own*
    ``(p, r, ud, n, g, p_fail)`` with p = p_fail."""
    held = Sum(Where(b.v_reserve * b.d.p_unitsize * b.d.p_process_reserve_upDown_node_reliability, own), over=("p", "n"))
    return held if share is None else held * share


def _counted_reserve(b: "_Build", total: pl.DataFrame, fail_g: pl.DataFrame) -> dict:
    """The reserve that counts for each failing process of *fail_g*: v_reserve_total of the groups *total* ``(r, ud, g)``, or
    v_n_1_replaced where the process has one."""
    if b.v_n_1_replaced is None:
        return {"total": Where(b.v_reserve_total, total)}
    keys = ["r", "ud", "g", "p_fail", "d", "t"]
    cells = fail_g.join(total, on=["r", "ud", "g"], how="semi").join(b.d.dt.select("d", "t"), how="cross")
    replaced = cells.join(b.v_n_1_replaced.frame.select(keys), on=keys, how="semi", maintain_order="left")
    rest = cells.join(b.v_n_1_replaced.frame.select(keys), on=keys, how="anti", maintain_order="left")
    terms: dict = {}
    if rest.height > 0:
        terms["total"] = Where(b.v_reserve_total, rest)
    if replaced.height > 0:
        terms["replaced"] = Where(b.v_n_1_replaced, replaced)
    return terms


def _beside_the_failing_line(b: "_Build", fail_g: pl.DataFrame) -> dict:
    """v_free_capacity in the rows of *fail_g* that have the group's reserve; v_n_1_replaced has it already."""
    if b.v_free_capacity is None:
        return {}
    keys = ["r", "ud", "g", "p_fail", "d", "t"]
    cells = b.v_free_capacity.frame.select(keys).join(fail_g, on=["r", "ud", "g", "p_fail"], how="semi", maintain_order="left")
    if b.v_n_1_replaced is not None:
        cells = cells.join(b.v_n_1_replaced.frame.select(keys), on=keys, how="anti", maintain_order="left")
    return {"free_capacity": Where(b.v_free_capacity, cells)} if cells.height > 0 else {}


def add_constraints(b: "_Build") -> None:
    """Reserve requirements of the node groups, per-process reserve limits and the storage energy rows."""
    if not b.has_reserve:
        return
    m, d = b.m, b.d
    _check(d, ("reserve_upDown_group", "prundt", "dt", "process_reserve_upDown_node_active", "group_node"))
    v_reserve, vq_reserve, v_flow = b.v_reserve, b.vq_reserve, b.v_flow
    p_unitsize = d.p_unitsize
    gn = _group_nodes(d)                                   # (g, n), n cast to the node axis

    # Left-hand side shared by every reserveBalance row, per (r, ud, g, d, t):
    #   reserve_sum = Σ_{(p,n) : (p,r,ud,n) ∈ process_reserve_upDown_node_active, (g,n) ∈ group_node}
    #                   v_reserve[p,r,ud,n,d,t] · unitsize[p] · reliability[p,r,ud,n]
    #   vq_term     = vq_reserve[r,ud,g,d,t] · scale[r,ud,g,d,t]
    pruna_g = _providers_by_group(d, gn)
    reserve_sum = None
    if d.p_process_reserve_upDown_node_reliability is not None and pruna_g.height > 0:
        reserve_sum = Sum(Where(v_reserve * p_unitsize * d.p_process_reserve_upDown_node_reliability, pruna_g),
                          over=("p", "n"))
    scale = reserve_shortfall_scale(d)
    lhs_vq = vq_reserve * scale if scale is not None else None

    # Groups with n-1 rows (rug_total) carry their total reserve in v_reserve_total (see the n-1 rows below).
    n1 = _n_1_failing(d, gn) if v_flow is not None else {}
    rug_total = _reserve_total_rug(d, pruna_g, n1)
    total_rugs = _rug_set(rug_total) if rug_total is not None else set()
    declared = (_rug_set(b.v_reserve_total.frame) if b.v_reserve_total is not None else set())
    if total_rugs != declared:
        raise ValueError(
            f"_reserve: v_reserve_total is declared for groups {sorted(declared)} but the n-1 rows need it "
            f"for {sorted(total_rugs)}; add_variables and add_constraints must use the same domain.")

    def _reserve_terms(rug_sel: pl.DataFrame) -> dict:
        """The reserve term of the timeseries / dynamic rows of ``rug_sel``: v_reserve_total for the groups in
        rug_total, reserve_sum for the others."""
        if reserve_sum is None:
            return {}
        with_total = (rug_sel.join(rug_total, on=["r", "ud", "g"], how="semi")
                      if rug_total is not None else None)
        if with_total is None or with_total.height == 0:
            return {"reserve_sum": Where(reserve_sum, rug_sel)}
        terms = {"reserve_total": Where(b.v_reserve_total, with_total)}
        without = rug_sel.join(rug_total, on=["r", "ud", "g"], how="anti")
        if without.height > 0:
            terms["reserve_sum"] = Where(reserve_sum, without)
        return terms

    # ─── EQ. ─── reserveBalance_timeseries_eq ────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # reserve_sum[r,ud,g,d,t] + vq_term[r,ud,g,d,t]  ≥ reservation[r,ud,g,d,t]
    #   ∀ (r,ud,g) ∈ reserve_upDown_group_method_timeseries, (d,t) ∈ dt
    #   reserve_sum is replaced by v_reserve_total for (r,ud,g) ∈ rug_total
    #   no row at the cells a market realization releases ((r,d,t) ∈ reserve_released_dt, _reserve_market)
    # Reserve held for a group covers its authored reservation timeseries,
    # or the shortfall is penalised.  RHS 0 when no reservation is authored.
    # Reserve of every provider counts at full MW (no efficiency slope).
    # A group that also has n-1 rows uses its total v_reserve_total: it is
    # at most reserve_sum, enters only ≥ rows and has no cost, so the rows
    # are equivalent (same optimal value for every right-hand side).
    method_ts = d.reserve_upDown_group_method_timeseries
    if method_ts is not None and method_ts.height > 0:
        ts_rug = method_ts.select("r", "ud", "g").unique()
        rhs = (d.pdtReserve_upDown_group_reservation
               if d.pdtReserve_upDown_group_reservation is not None else 0.0)
        lhs_terms = {}
        if lhs_vq is not None:
            lhs_terms["vq_term"] = lhs_vq
        lhs_terms |= _reserve_terms(ts_rug)
        m.add_cstr("reserveBalance_timeseries_eq", over=_reserve_market.requirement_over(d, ts_rug.join(d.dt, how="cross")),
                   sense=">=",
                   lhs_terms=lhs_terms, rhs_terms={"demand": rhs})

    # ─── EQ. ─── reserveBalance_dynamic_eq ───────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # reserve_sum[r,ud,g,d,t] + vq_term[r,ud,g,d,t]
    #   ≥ Σ_{(p,s,n) ∈ process_source_sink, (p,r,ud,n) ∈ irr_g} v_flow[p,s,n,d,t] · unitsize[p] · ratio[p,r,ud,n]
    #   + Σ_{(p,n,k) ∈ eff_out, (p,r,ud,n) ∈ irr_g}
    #       (v_flow[p,n,k,d,t] · unitsize[p] · slope[p,d,t] + v_online[p,d,t] · section[p,d,t] · unitsize[p])
    #       · ratio[p,r,ud,n]
    #   + Σ_{(p,n,k) ∈ process_source_sink \ eff_out, (p,r,ud,n) ∈ irr_g} v_flow[p,n,k,d,t] · unitsize[p]
    #       · ratio[p,r,ud,n]
    #   + Σ_{(p,n,k) ∈ twoway1var_arcs, (p,r,ud,n) ∈ irr_g} v_flow_back[p,n,k,d,t] · unitsize[p] · σ[p,d,t]
    #       · ratio[p,r,ud,n]
    #   + Σ_{(p,s,n) ∈ twoway1var_arcs, (p,r,ud,n) ∈ irr_g} v_flow_back[p,s,n,d,t] · unitsize[p] · ratio[p,r,ud,n]
    #   + group_demand[r,ud,g,d,t]
    #   ∀ (r,ud,g) ∈ reserve_upDown_group_method_dynamic, (d,t) ∈ dt
    #   group_demand = ratio_g[r,ud,g] · Σ_{n : (g,n) ∈ group_node} max(−inflow[n,d,t], 0) / Δt[d,t]
    #   ratio_g = reserve__upDown__group.increase_reserve_ratio;  inflow in MWh per step without the
    #             energy margin (p_negative_inflow, the real demand), so group_demand is MW in the step
    #   irr_g   = process_reserve_upDown_node_increase_reserve_ratio with n ∈ group g
    #   ratio   = increase_reserve_ratio;   eff_out = process_source_sink_eff
    #   σ       = slope[p,d,t] on an arc of eff_out, else 1 (the reverse flow arrives as in nodeBalance_eq)
    #   section term only for min_load_efficiency units with online variables (v_online_linear / _integer)
    #   reserve_sum is replaced by v_reserve_total for (r,ud,g) ∈ rug_total
    #   no row at the cells a market realization releases ((r,d,t) ∈ reserve_released_dt, _reserve_market)
    # The requirement grows with the flows into and out of the group's nodes
    # (e.g. variable generation and consumption), in the upward and the downward
    # rows alike: the ratio stands for the flow's variability, which can go
    # either way (unlike large_failure, which is directional).  A flow out of a node counts
    # as drawn from it, as in nodeBalance_eq: on an efficiency arc the input is
    # v_flow · slope plus the min-load section (_drawn_terms).  The reverse flow
    # of a one-variable (and DC) arc arrives at the arc's source and leaves its
    # sink, as in nodeBalance_eq (lossless, no slope).  The group
    # term adds the demand of the group's nodes (negative inflow only; a
    # node with positive inflow does not count) times the group's ratio
    # (group_demand_requirement).  RHS 0 when nothing drives it.  A group that also has n-1 rows uses
    # v_reserve_total, as in the timeseries rows.
    method_dyn = d.reserve_upDown_group_method_dynamic
    if method_dyn is not None and method_dyn.height > 0:
        dyn_rug = method_dyn.select("r", "ud", "g").unique()
        rhs_terms: dict = {}
        irr_set = getattr(d, "process_reserve_upDown_node_increase_reserve_ratio", None)
        irr_param = getattr(d, "p_process_reserve_upDown_node_increase_reserve_ratio_value", None)
        if (v_flow is not None and irr_set is not None and irr_set.height > 0
                and irr_param is not None and d.process_source_sink is not None):
            irr_g = (irr_set.join(gn, on="n", how="inner")
                     .join(dyn_rug, on=["r", "ud", "g"], how="inner")
                     .select("p", "r", "ud", "n", "g"))
            if irr_g.height > 0:
                pss = d.process_source_sink
                pss_as_sink = pss.pipe(rename_to_axis, {"sink": "n"}).select("p", "source", "n")
                into_n = Sum(Where(_flow_node_view(v_flow, "sink") * p_unitsize * irr_param,
                                   pss_as_sink.join(irr_g, on=["p", "n"], how="inner")),
                             over=("p", "source", "n"))
                pss_as_source = pss.pipe(rename_to_axis, {"source": "n"}).select("p", "n", "sink")
                drawn = _drawn_terms(b, _flow_node_view(v_flow, "source"),
                                     pss_as_source.join(irr_g, on=["p", "n"], how="inner"), p_unitsize, irr_param,
                                     p_col="p", over=("p", "sink", "n"))
                rhs_terms["dynamic_flow"] = into_n + drawn.pop("noEff") if "noEff" in drawn else into_n
                rhs_terms |= {f"dynamic_{k}": v for k, v in drawn.items()}
                if b.v_flow_back is not None and _has_rows(b.twoway1var_arcs):
                    back = b.twoway1var_arcs
                    # Reverse flow arrives at the arc's source (into n) and leaves its sink (drawn from n).
                    back_in = back.pipe(rename_to_axis, {"source": "n"}).select("p", "n", "sink").join(
                        irr_g, on=["p", "n"], how="inner")
                    back_out = back.pipe(rename_to_axis, {"sink": "n"}).select("p", "source", "n").join(
                        irr_g, on=["p", "n"], how="inner")
                    rhs_terms |= _back_in_terms(b, _flow_node_view(b.v_flow_back, "source"), back_in, p_unitsize,
                                                irr_param, p_col="p", over=("p", "n", "sink"), key="dynamic_back_in")
                    if back_out.height > 0:
                        rhs_terms["dynamic_back_out"] = Sum(Where(
                            _flow_node_view(b.v_flow_back, "sink") * p_unitsize * irr_param, back_out),
                            over=("p", "source", "n"))
        demand = group_demand_requirement(d)
        if demand is not None:
            rhs_terms["group_demand"] = demand
        if not rhs_terms:
            rhs_terms = {"zero": 0.0}
        lhs_terms = {}
        if lhs_vq is not None:
            lhs_terms["vq_term"] = Where(lhs_vq, dyn_rug)
        lhs_terms |= _reserve_terms(dyn_rug)
        m.add_cstr("reserveBalance_dynamic_eq", over=_reserve_market.requirement_over(d, dyn_rug.join(d.dt, how="cross")),
                   sense=">=",
                   lhs_terms=lhs_terms, rhs_terms=rhs_terms)

    # ─── EQ. ─── reserveBalance_up_n_1_eq / reserveBalance_down_n_1_eq ───────
    # ─────────────────────────────────────────────────────────────────────────
    # v_reserve_total[r,ud,g,d,t] + vq_term[r,ud,g,d,t]  ≥  F[r,ud,g,f,d,t]        ∀ (r,ud,g,f) ∈ fail_g, (d,t) ∈ dt
    #   F = what the failure of f takes away, by its large_failure_method (_failure; what works as another method in a solve: methods_in_use):
    #     whole_flow                                x + own                      own is on the left: − own[f,r,ud,g,d,t]
    #     equal_subunit_share, equal_circuit_share  (1/n[f,d,t]) · (x + own)     as well
    #     full_subunit_always                       X[r,ud,g,f,d,t]              x + own where the solve decides whether f has a subunit
    #     full_subunit_when_online                  X[r,ud,g,f,d,t] · v_any_subunit_online[f,d,t],   v_online_integer in its place where
    #                                               no more than one subunit can be online
    #     exact_subunit                             v_reserve_failure[r,ud,g,f,d,t]      ∀ (r,ud,g,f) ∈ fail_unit; else x + own
    #   own = Σ_{n : (f,r,ud,n) ∈ pruna_g} v_reserve[f,r,ud,n,d,t] · unitsize[f] · reliability[f,r,ud,n]
    #   x = up:   Σ_{(f,s,n) ∈ process_source_sink, (f,r,ud,n) ∈ lfr_g} v_flow[f,s,n,d,t] · unitsize[f] · ratio[f,r,ud,n]
    #     down: Σ_{(f,n,k) ∈ eff_out, (f,r,ud,n) ∈ lfr_g} (v_flow[f,n,k,d,t] · unitsize[f] · slope[f,d,t]
    #                                                    + v_online[f,d,t] · section[f,d,t] · unitsize[f])
    #                                                   · ratio[f,r,ud,n]
    #           + Σ_{(f,n,k) ∈ process_source_sink \ eff_out, (f,r,ud,n) ∈ lfr_g} v_flow[f,n,k,d,t] · unitsize[f]
    #               · ratio[f,r,ud,n]
    #   + up:   Σ_{(f,n,k) ∈ twoway1var_arcs, (f,r,ud,n) ∈ lfr_g} v_flow_back[f,n,k,d,t] · unitsize[f] · σ[f,d,t]
    #               · ratio[f,r,ud,n]
    #     down: Σ_{(f,s,n) ∈ twoway1var_arcs, (f,r,ud,n) ∈ lfr_g} v_flow_back[f,s,n,d,t] · unitsize[f] · ratio[f,r,ud,n]
    #   n       = the subunits of f in service in the step (availability · existing, at least 1)
    #   X       = the most x + own of one full subunit, × min(1, availability · existing)   (_failure.full_subunit)
    #   pruna_g = the providers of the reserve_sum above, per group
    #   v_n_1_replaced[r,ud,g,f,d,t] in place of v_reserve_total where it exists: N-1 security of a DC power-flow network, in which
    #             only the reserve counts that the lines can carry to the node of f; of a line that splits the network that of the side
    #             which loses its power (_n_1_injection)
    #   + v_free_capacity[r,ud,g,f,d,t] beside v_reserve_total where it exists: what new lines in whole units that join the same two sides as the line f
    #             can take over of its flow (_free_capacity); v_n_1_replaced has it already
    #   lfr_g   = process_reserve_upDown_node_large_failure_ratio with n ∈ group g,
    #             (r,ud,g) ∈ reserve_upDown_group_method_n_1 with ud = up / down
    #   fail_g  = (r,ud,g,f): f in lfr_g with a flow (v_flow or v_flow_back) into (up) / out of (down) a node of g
    #   ratio   = large_failure_ratio;   f is the row dim p_fail;   eff_out, section, σ as in the dynamic row
    #   no row at the cells a market realization releases ((r,d,t) ∈ reserve_released_dt, _reserve_market)
    # Reserve covers the failure of each large process f separately (the largest
    # failure binds): upward reserve the loss of its output into the group,
    # downward reserve the loss of its consumption from the group.  The reserve that fails with it,
    # at every node of the group, does not count: it is subtracted from the group total or, with a full subunit, part of X.  All rows of a group
    # share vq_term, so the priced shortfall is the largest deficit.  The
    # lost consumption is the flow the process draws from the node, as in
    # nodeBalance_eq (output · slope plus the min-load section on an
    # efficiency arc); a lost output counts at unitsize.  A one-variable (or DC)
    # connection also fails while flowing backwards: its v_flow_back arrives at
    # the arc's source and leaves its sink (lossless).  No row for a group
    # without a failing process; a group without providers (or without
    # reliability data) has no v_reserve_total term.  Nonzeros grow with
    # providers + failing processes per group.
    # ─── EQ. ─── reserve_failure_share_up / reserve_failure_share_down ───────
    # ─────────────────────────────────────────────────────────────────────────
    # v_reserve_failure[r,ud,g,f,d,t] − own[f,r,ud,g,d,t] + (T − X)[r,ud,g,f,d,t] · v_full_unit_fails[f,r,ud,g,d,t]  ≥  x[f,r,ud,g,d,t]
    #   ∀ (r,ud,g,f) ∈ fail_unit with ud = up / down, (d,t) ∈ dt;   own, x as above
    #   X = the most that one full subunit of f loses, its own reserve included (_failure.exact_subunit)
    #   T = the most that all subunits built before the solve lose: n · X, and more for a consumer whose units online draw a
    #       section although they are not available
    #   the binary's term only where T > X; the constant T − X where the data say 1 (certain)
    # With the binary 0 one subunit has all of the flow and of the reserve; with 1 the subunits beside the full one can have the rest.
    # x + own ≤ T, so the row then asks for X at most.
    # ─── EQ. ─── reserve_failure_full_up / reserve_failure_full_down ─────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_reserve_failure[r,ud,g,f,d,t]  ≥  X[r,ud,g,f,d,t] · v_full_unit_fails[f,r,ud,g,d,t]
    #   ∀ (r,ud,g,f,d,t) with exact_subunit and T > X, ud = up / down;   the constant X on the right where certain
    # A full subunit loses X and holds no reserve.  The lower of the two choices is min(x + own, X), the loss of one subunit
    # when each runs as full as it can.
    # ─── EQ. ─── reserve_failure_any_online ──────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # N[f,d,t] · v_any_subunit_online[f,d,t] − v_online_integer[f,d,t]  ≥  0
    #   ∀ (f,d,t) of v_any_subunit_online (a coarse process: one row per coarse step)
    #   N = the most subunits of f that can be online: existing, with what the solve can build
    # A subunit online makes the yes/no variable 1, and the requirement row then asks for a full subunit.
    if n1:
        for ud_filter, name, _side, _other in _N_1_DIRECTIONS:
            if ud_filter not in n1:
                continue
            part = n1[ud_filter]
            n1_rug, fail_g, share, exact = part["n1_rug"], part["fail_g"], part["share"], part["exact"]
            fail_unit, by_flow = _by_variable(part), _by_flow(part)

            def _of(frame: "pl.DataFrame | None", by_variable: bool) -> "pl.DataFrame | None":
                """The rows of ``frame`` of the failing processes in fail_unit, or of the others whose flow counts."""
                keys = ["r", "ud", "g", "p_fail"]
                if frame is None or by_variable and fail_unit is None:
                    return None
                if part["full"] is not None:
                    frame = frame.join(by_flow, on=keys, how="semi", maintain_order="left")
                if fail_unit is not None:
                    frame = frame.join(fail_unit, on=keys, how="semi" if by_variable else "anti", maintain_order="left")
                return frame if frame.height > 0 else None

            def _failing_flow(by_variable: bool) -> dict:
                """x of the header, × 1/n of the equal shares."""
                return failing_flow_terms(b, ud_filter, _of(part["fail_arcs"], by_variable), _of(part["fail_back_arcs"], by_variable), share)

            def _own_reserve(by_variable: bool) -> dict:
                """−own of the header, × 1/n of the equal shares (p and p_fail compared on their labels)."""
                failing = _of(fail_g, by_variable)
                if rug_total is None or failing is None:
                    return {}
                pruna_own = (pruna_g.join(failing, on=["r", "ud", "g"], how="inner")
                             .filter(pl.col("p").cast(pl.Utf8) == pl.col("p_fail").cast(pl.Utf8)))
                if pruna_own.height == 0:
                    return {}
                return {"reserve_own_neg": -own_reserve(b, pruna_own, share)}

            lhs_terms = {}
            if lhs_vq is not None:
                lhs_terms["vq_term"] = Where(lhs_vq, n1_rug)
            if rug_total is not None:
                total_ud = rug_total.join(n1_rug, on=["r", "ud", "g"], how="semi")
                if total_ud.height > 0:
                    lhs_terms |= _counted_reserve(b, total_ud, fail_g)
                    lhs_terms |= _own_reserve(False)
            lhs_terms |= _beside_the_failing_line(b, fail_g)
            failure_terms = _failing_flow(False) | _failure.full_subunit_terms(b, part["full"])
            if fail_unit is not None:
                failure_terms["one_unit"] = Where(b.v_reserve_failure, fail_unit)
                beside, one = _failure.exact_subunit_terms(b, exact)
                rows = _reserve_market.requirement_over(d, fail_unit.join(d.dt, how="cross"))
                m.add_cstr(f"reserve_failure_share_{ud_filter}", over=rows, sense=">=",
                           lhs_terms={"one_unit": b.v_reserve_failure} | _own_reserve(True) | beside.get("lhs", {}),
                           rhs_terms=_failing_flow(True) | beside.get("rhs", {}))
                m.add_cstr(f"reserve_failure_full_{ud_filter}", sense=">=",
                           over=_reserve_market.requirement_over(d, exact.select("r", "ud", "g", "p_fail", "d", "t")),
                           lhs_terms={"one_unit": b.v_reserve_failure} | one.get("lhs", {}), rhs_terms=one.get("rhs", {}))
            m.add_cstr(name, over=_reserve_market.requirement_over(d, fail_g.join(d.dt, how="cross")), sense=">=",
                       lhs_terms=lhs_terms, rhs_terms=failure_terms or {"zero": 0.0})
        if b.v_any_subunit_online is not None:
            most = pl.concat([part["full"].filter(pl.col("units") > ONE_UNIT).pipe(rename_to_axis, {"p_fail": "p"}).select("p", "d", "t", "units")
                              for part in n1.values() if part["full"] is not None]).group_by("p", "d", "t").agg(value=pl.col("units").max())
            index = b.v_any_subunit_online.frame.select("p", "d", "t")
            m.add_cstr("reserve_failure_any_online", over=_coarse_flows.domain(b, index), sense=">=",
                       lhs_terms={"any_online": b.v_any_subunit_online * Param(("p", "d", "t"), most), "online_neg": -b.v_online_integer},
                       rhs_terms={"zero": 0.0})

    # ─── EQ. ─── reserve_total_upper ─────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_reserve_total[r,ud,g,d,t] − reserve_sum[r,ud,g,d,t]  ≤  0   ∀ (r,ud,g) ∈ rug_total, (d,t) ∈ dt
    # v_reserve_total enters only ≥ requirement rows, with a positive sign,
    # and has no cost, so an upper bound is enough: the n-1 rows above are
    # exactly the per-provider form (one row per failing process, its own
    # reserve not counted) with v_reserve_total = reserve_sum, and the
    # timeseries / dynamic rows of the group are those with reserve_sum.
    # This needs reserve_sum ≥ 0, which holds because providers have
    # reliability > 0 (process_reserve_upDown_node_active) and unitsize > 0;
    # otherwise v_reserve_total ≥ 0 would add a constraint.  When
    # v_reserve_total > 0, the magnitude of this row's dual is the sum of the
    # duals of the group-step's rows that use v_reserve_total (opposite sign
    # convention: ≤ row against ≥ rows).
    if rug_total is not None:
        m.add_cstr("reserve_total_upper", over=rug_total.join(d.dt, how="cross"), sense="<=",
                   lhs_terms={"total": b.v_reserve_total, "reserve_neg": -Where(reserve_sum, rug_total)},
                   rhs_terms={"zero": 0.0})

    # ─── EQ. ─── reserve_process_upward / reserve_process_downward ───────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_reserve[p,r,ud,n,d,t] − max_share[p,r,ud,n] · c[p,n,d,t] · invested[p,d]
    #   + max_share[p,r,ud,n] · c[p,n,d,t] · retired[p,d]
    #   ≤ max_share[p,r,ud,n] · c[p,n,d,t] · existing_count[p,d]
    #   ∀ (p,r,ud,n,d,t) ∈ prundt with ud = up / down (a coarse process: reserve_process_{upward,downward}_coarse,
    #     the row's mean over each coarse step, _coarse_flows.add_cstr: one reserve per step under the step-mean c)
    #   c = 1 at a node the process feeds, and for connections;
    #   at an input node n of a unit (n the source of one of its arcs and not a sink):
    #     c = input_cap[p,n,p,d,t]           indirect unit (input_share_max × full-load input per unit)
    #     c = slope[p,d,t] + section[p,d,t]  direct unit's input→output arc (full-load input = capacity /
    #                                        efficiency; section only for min_load_efficiency units with
    #                                        online variables)
    #     c = 1                              sink-less unit (its capacity is the input), and
    #                                        conversion_flow_coeff = 0 inputs
    # A process holds at most max_share of the built capacity of its flow at
    # that node as reserve (units of unitsize; built = existing + invested −
    # retired, also for units with online variables).  At an input node the
    # capacity is the input's (_input_capacity_factor).  A link whose
    # max_share is 0 holds no reserve (RHS 0).
    # The nodes with a fixed_flow_share D: one row, at the node with the largest share where p holds (r,ud), divided by it
    #   (_fixed_shares.reserve_limits_at_one_node).
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    max_share = getattr(d, "p_process_reserve_upDown_node_max_share", None)
    if max_share is None and d.prundt.height > 0:
        # Data without any max_share (a link of a database has at least the default): no reserve, all rows at 0.
        max_share = Param(("p", "r", "ud", "n"),
                          d.prundt.select("p", "r", "ud", "n").unique().with_columns(pl.lit(0.0).alias("value")))
    existing = b.cap.existing_count_p
    if max_share is not None and d.prundt.height > 0 and existing is not None:
        for ud_filter, name in (("up", "reserve_process_upward"), ("down", "reserve_process_downward")):
            idx = d.prundt.filter(pl.col("ud") == ud_filter)
            if idx.height == 0:
                continue
            rhs_param = max_share * existing
            c = _input_capacity_factor(d, idx)
            share = max_share if c is None else max_share * c
            if c is not None:
                rhs_param = share * existing
            lhs: dict = {"reserve": v_reserve}
            invested, retired = _capacity.process_in_service(b, idx.select("p").unique(), f"_{name}")
            if invested is not None:
                lhs["invest_neg"] = -(invested * share)
            if retired is not None:
                lhs["divest"] = retired * share
            rows, lhs, most = _fixed_shares.reserve_limits_at_one_node(d, idx, lhs, {"max": rhs_param})
            _coarse_flows.add_cstr(b, name, over=rows, sense="<=", lhs_terms=lhs, rhs_terms=most)

    _add_fixed_shares(b)
    _add_connection_reserve_constraints(b)
    _add_storage_energy_constraints(b)


def _add_fixed_shares(b: "_Build") -> None:
    """The reserve of a unit at the nodes of a ``fixed_flow_share``."""
    d = b.d
    shares = getattr(d, "p_arc_fixed_flow_share", None)
    if shares is None or d.prundt.height == 0:
        return
    # ─── EQ. ─── fixed_reserve_share ─────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # (D[k*] / D[k]) · v_reserve[p,r,ud,k,d,t] − v_reserve[p,r,ud,k*,d,t]  =  0      D[k] > 0
    #                  v_reserve[p,r,ud,k,d,t]                             =  0      D[k] = 0
    #   ∀ (p,r,ud,k,d,t) ∈ prundt, k ≠ k* a node of p with a share D (fixed_flow_share)
    #   k*: the node with the largest share among those of the same side of p, its outputs or its inputs, where p can hold (r,ud);
    #   a node on both sides counts as an output
    # A deployed reserve is a change of the unit's flow, and that keeps the shares: so does the reserve that it holds.
    p, source, sink = (pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink"))
    of_node = (shares.frame.select(__p=p, __out=source == p, __n=pl.when(source == p).then(sink).otherwise(source), __share="value")
               .sort("__p", "__n", "__out", descending=[False, False, True]).unique(["__p", "__n"], keep="first", maintain_order=True))
    link = ["p", "r", "ud", "n"]
    held = (d.prundt.select(link).unique().with_columns(__p=pl.col("p").cast(pl.Utf8), __n=pl.col("n").cast(pl.Utf8))
            .join(of_node, on=["__p", "__n"], how="inner").sort("__share", *link, descending=[True, *[False] * 4])
            .with_columns(__first=pl.col("n").first().over("p", "r", "ud", "__out"), __most=pl.col("__share").first().over("p", "r", "ud", "__out")))
    rows = held.filter(pl.col("n") != pl.col("__first")).sort(link)
    if rows.height == 0:
        return
    factor = pl.when(pl.col("__share") > 0.0).then(pl.col("__most") / pl.col("__share")).otherwise(1.0)
    lhs: dict = {"reserve": b.v_reserve * Param(tuple(link), rows.select(*link, value=factor))}
    tied = rows.filter(pl.col("__share") > 0.0)
    if tied.height > 0:
        largest = _var_view(b.v_reserve, "", {"n": "n_largest"})
        lhs["largest"] = Sum(largest * Param((*link, "n_largest"), tied.select(*link, n_largest="__first", value=pl.lit(-1.0))), over=("n_largest",))
    _coarse_flows.add_cstr(b, "fixed_reserve_share", over=d.prundt.join(rows.select(link), on=link, how="semi"), sense="==",
                           lhs_terms=lhs, rhs_terms={"zero": 0.0})


def _input_capacity_factor(d, idx: pl.DataFrame) -> "Param | None":
    """``c[p, n, d, t]`` of reserve_process_*: the capacity of the unit's flow at node n per unit of capacity,
    dense over the ``(p, n)`` of ``idx`` × dt with the dtypes of ``idx``.

    1 at a node the process feeds and for connections.  At an input node of a unit (n the source of one of
    its arcs and not the sink of any): ``p_indirect_input_cap[p, n, p]`` for an indirect unit, ``slope +
    section`` (section only for min_load_efficiency units with online variables) for a direct unit's
    input→output arc, 1 for a sink-less unit and conversion_flow_coeff = 0 inputs (they have no capacity).  A
    missing input cap of a capped indirect input raises (``_common._indirect_input_cap``).  A node that is both an
    input and an output of the same unit keeps the output rule.  A direct unit with several outputs has one
    arc per output from the same input; ``(p, n)`` is de-duplicated so each row gets one factor.  None when no
    row is at an input node (the rows keep the plain ``max_share`` form) or the data to tell is missing
    (hand-built FlexData).
    """
    from flextool.engine.model._unit_floors import all_unit_arcs

    arcs = all_unit_arcs(d)
    if arcs is None:
        return None
    keys = ["p", "source", "sink"]
    a = keys_utf8(arcs.lazy(), keys)
    sinks = a.select("p", pl.col("sink").alias("n")).unique()
    inputs = (a.filter(pl.col("source") != pl.col("p"))
              .select("p", pl.col("source").alias("n"), "sink")
              .join(sinks, on=["p", "n"], how="anti"))
    rows = (idx.select("p", "n").unique(maintain_order=True)
            .with_columns(pl.col("p").cast(pl.Utf8).alias("__p"), pl.col("n").cast(pl.Utf8).alias("__n")))
    in_rows = rows.lazy().join(inputs.select(pl.col("p").alias("__p"), pl.col("n").alias("__n")).unique(),
                               on=["__p", "__n"], how="semi").collect()
    if in_rows.height == 0:
        return None
    dt_u = keys_utf8(d.dt.lazy().select("d", "t"), ["d", "t"])
    # (p, n) → arc class: an input arc (sink == p: indirect / sink-less) or a direct arc; one per (p, n).
    kind = (inputs.with_columns((pl.col("sink") == pl.col("p")).alias("__in_arc"))
            .group_by("p", "n").agg(pl.col("__in_arc").all())
            .rename({"p": "__p", "n": "__n"}))
    indirect = getattr(d, "process_indirect", None)
    ind_p = (keys_utf8(indirect.lazy().select("p"), ["p"]).unique().rename({"p": "__p"})
             .with_columns(pl.lit(True).alias("__ind"))
             if indirect is not None and indirect.height > 0 else None)
    grid = (in_rows.lazy().select("__p", "__n").join(dt_u, how="cross")
            .join(kind, on=["__p", "__n"], how="left"))
    grid = (grid.join(ind_p, on="__p", how="left") if ind_p is not None
            else grid.with_columns(pl.lit(None, pl.Boolean).alias("__ind")))
    # Capped input arcs of indirect units in the rows: their p_indirect_input_cap (raises when missing, as
    # maxInputFlow_online does).  conversion_flow_coeff = 0 inputs have no cap: factor 1 (__unc).
    ind_in = (inputs.filter(pl.col("sink") == pl.col("p"))
              .join(in_rows.lazy().select(pl.col("__p").alias("p"), pl.col("__n").alias("n")), on=["p", "n"],
                    how="semi"))
    if ind_p is not None:
        ind_in = ind_in.join(ind_p.select(pl.col("__p").alias("p")), on="p", how="semi")
    else:
        ind_in = ind_in.head(0)
    ind_in = ind_in.select("p", pl.col("n").alias("source"), "sink").collect()
    unc = getattr(d, "process_source_sink_uncapped", None)
    unc_keys = (keys_utf8(unc.lazy().select(keys), keys).select(pl.col("p").alias("__p"), pl.col("source").alias("__n"))
                .unique().with_columns(pl.lit(True).alias("__unc"))
                if unc is not None and unc.height > 0 else None)
    capped_in = _drop_uncapped(d, ind_in)
    if capped_in.height > 0:
        cap = (keys_utf8(_indirect_input_cap(d, capped_in).lazy(), [*keys, "d", "t"])
               .select(pl.col("p").alias("__p"), pl.col("source").alias("__n"), "d", "t",
                       pl.col("value").alias("__cap")))
        grid = grid.join(cap, on=["__p", "__n", "d", "t"], how="left")
    else:
        grid = grid.with_columns(pl.lit(None, pl.Float64).alias("__cap"))
    grid = (grid.join(unc_keys, on=["__p", "__n"], how="left") if unc_keys is not None
            else grid.with_columns(pl.lit(None, pl.Boolean).alias("__unc")))
    slope = getattr(d, "p_slope", None)
    if slope is not None:
        grid = grid.join(keys_utf8(promote_param_to_dt(slope, d.dt).select(pl.col("p").alias("__p"), "d", "t",
                                                                      pl.col("value").alias("__slope")),
                             ["__p", "d", "t"]), on=["__p", "d", "t"], how="left")
    else:
        grid = grid.with_columns(pl.lit(None, pl.Float64).alias("__slope"))
    grid = _with_section(d, grid)
    direct_c = pl.col("__slope").fill_null(1.0) + pl.col("__sec").fill_null(0.0)
    value = (pl.when(pl.col("__in_arc") & pl.col("__ind").fill_null(False) & ~pl.col("__unc").fill_null(False))
             .then(pl.col("__cap"))
             .when(pl.col("__in_arc")).then(pl.lit(1.0))
             .otherwise(direct_c))
    c_in = grid.select("__p", "__n", "d", "t", value.alias("value"))
    base = rows.join(d.dt.select("d", "t"), how="cross")
    frame = (base.with_columns(pl.col("d").cast(pl.Utf8).alias("__d"), pl.col("t").cast(pl.Utf8).alias("__t"))
             .lazy()
             .join(c_in.rename({"d": "__d", "t": "__t"}), on=["__p", "__n", "__d", "__t"], how="left")
             .with_columns(pl.col("value").fill_null(1.0))
             .select("p", "n", "d", "t", "value")
             .collect())
    return Param(("p", "n", "d", "t"), frame)


def _with_section(d, grid: "pl.LazyFrame") -> "pl.LazyFrame":
    """``grid`` (Utf8 ``__p``, ``d``, ``t``) with ``__sec``: p_section of min_load_efficiency units with online
    variables, null elsewhere."""
    section = getattr(d, "p_section", None)
    pml = getattr(d, "process_min_load_eff", None)
    online = [f for f in (getattr(d, "process_online_linear", None), getattr(d, "process_online_integer", None))
              if f is not None and f.height > 0]
    if section is None or pml is None or pml.height == 0 or not online:
        return grid.with_columns(pl.lit(None, pl.Float64).alias("__sec"))
    on_p = pl.concat([keys_utf8(f.lazy().select("p"), ["p"]) for f in online]).unique()
    sec = (keys_utf8(promote_param_to_dt(section, d.dt).select("p", "d", "t", pl.col("value").alias("__sec")),
               ["p", "d", "t"])
           .join(keys_utf8(pml.lazy().select("p"), ["p"]).unique(), on="p", how="semi")
           .join(on_p, on="p", how="semi")
           .rename({"p": "__p"}))
    return grid.join(sec, on=["__p", "d", "t"], how="left")


def _storage_partition(b: "_Build", providers: pl.DataFrame, over: pl.DataFrame) -> "pl.DataFrame | None":
    """The coarse steps of the storage nodes n of ``providers`` ``(p, …, n, …)`` whose reserve-energy row has only
    coarse members (the state of n and every provider p, :func:`_coarse_flows.row_partition`); ``None`` without."""
    if not b.has_coarse_proc:
        return None
    pn = providers.select(pl.col("n").cast(pl.Utf8), pl.col("p").cast(pl.Utf8)).unique()
    members = pl.concat([
        pn.select("n", kind=pl.lit("n"), e=pl.col("n")).unique(),
        pn.select("n", kind=pl.lit("p"), e=pl.col("p")),
    ]).sort("n", "kind", "e")
    return _coarse_flows.row_partition(b, members, over)


def _single_input_curve_pairs(d) -> "pl.DataFrame | None":
    """``(p, source, sink)`` in the dtypes of ``process_source_sink``: each one-input, one-output
    ``piecewise_linear`` unit with two or more lines (``process_piecewise_remap``) as the one arc input node →
    output node of the direct unit it would be without its curve (also when ``reduce_unit_detail_method`` online*
    left its lines out: it then runs at its full-load ``p_slope``); None without such units."""
    remap = getattr(d, "process_piecewise_remap", None)
    if not _has_rows(remap):
        return None
    pss = d.process_source_sink
    keys = ["p", "source", "sink"]
    u = _utf8_keys(pss.lazy().select(keys), keys).join(
        _utf8_keys(remap.lazy().select("p"), ["p"]).select("_p").unique(), on="_p", how="semi")
    ins = u.filter((pl.col("_sink") == pl.col("_p")) & (pl.col("_source") != pl.col("_p"))).select(
        "_p", pl.col("source"))
    outs = u.filter((pl.col("_source") == pl.col("_p")) & (pl.col("_sink") != pl.col("_p"))).select(
        "_p", "p", pl.col("sink"))
    out = outs.join(ins, on="_p", how="inner").select(keys).collect()
    if out.height == 0:
        return None
    return out.with_columns(pl.col(c).cast(pss.schema[c]) for c in keys)


def _indirect_flows(d, paired: "pl.DataFrame | None") -> "tuple[pl.LazyFrame, pl.LazyFrame] | None":
    """``(inputs, outputs)`` of each indirect unit, the units of ``paired`` (:func:`_single_input_curve_pairs`) left out:
    ``(_p, _source, source, __in)`` and ``(_p, _sink, p, sink, __out)``, the inputs and outputs conversion_indirect sums
    (``process_input_flows`` / ``process_output_flows``: an arc with a 0 conversion_flow_coeff moves no energy through the
    conversion and is not among them), restricted to the arcs with a flow variable, with their conversion_flow_coeff
    (default 1).  ``_p`` … are Utf8 keys, the others in the dtypes of ``process_source_sink``.  None without such units."""
    indirect = getattr(d, "process_indirect", None)
    in_flows = getattr(d, "process_input_flows", None)
    out_flows = getattr(d, "process_output_flows", None)
    if not (_has_rows(indirect) and _has_rows(getattr(d, "process_source_sink", None)) and _has_rows(in_flows)
            and _has_rows(out_flows)):
        return None
    keys = ["p", "source", "sink"]
    arcs = _utf8_keys(d.process_source_sink.lazy().select(keys), keys).select("_p", "_source", "_sink", *keys)

    def _of(flows: pl.DataFrame, side: str, col: str) -> pl.LazyFrame:
        u = (_utf8_keys(flows.lazy().select(keys), keys).select("_p", "_source", "_sink")
             .join(arcs, on=["_p", "_source", "_sink"], how="inner")
             .join(_utf8_keys(indirect.lazy().select("p"), ["p"]).select("_p").unique(), on="_p", how="semi"))
        if paired is not None:
            u = u.join(_utf8_keys(paired.lazy().select("p"), ["p"]).select("_p").unique(), on="_p", how="anti")
        coeff = getattr(d, f"p_process_{side}_conversion_flow_coeff", None)
        if coeff is None:
            return u.with_columns(pl.lit(1.0).alias(col))
        frame = _utf8_keys(coeff.frame.lazy().select("p", side, "value"), ["p", side]).select(
            "_p", f"_{side}", pl.col("value").cast(pl.Float64).alias(col))
        return u.join(frame, on=["_p", f"_{side}"], how="left").with_columns(pl.col(col).fill_null(1.0))

    return (_of(in_flows, "source", "__in").select("_p", "_source", "source", "__in"),
            _of(out_flows, "sink", "__out").select("_p", "_sink", "p", "sink", "__out"))


def _indirect_pairs(d, paired: "pl.DataFrame | None") -> "pl.DataFrame | None":
    """``(p, source, sink, __conv)``, keys in the dtypes of ``process_source_sink``: each indirect unit's input node
    × output node (:func:`_indirect_flows`).  ``__conv = conv_out[p,sink] / conv_in[p,source]``
    (conversion_flow_coeff, default 1): the weighted input a unit of output at sink needs, per unit of flow at
    source, before the slope.  None without such pairs."""
    flows = _indirect_flows(d, paired)
    if flows is None:
        return None
    ins, outs = flows
    out = (outs.join(ins, on="_p", how="inner").sort("_p", "_source", "_sink")
           .select("p", "source", "sink", (pl.col("__out") / pl.col("__in")).alias("__conv")).collect())
    if out.height == 0:
        return None
    pss = d.process_source_sink
    return out.with_columns(pl.col(c).cast(pss.schema[c]) for c in ("p", "source", "sink"))


def with_unit_slope(d, grid: pl.DataFrame, *, smallest: bool) -> pl.DataFrame:
    """*grid* ``(p, …, d, t)`` with ``value``: the input per unit of output of each unit, ``p_slope`` (1 where it has none).  A
    piecewise_linear unit takes the slope of one of its curve's lines, ``min_g`` (*smallest*) or ``max_g pw_slope[p,g,d]``: the
    least or the most input that one more unit of output can need."""
    if d.p_slope is not None:
        grid = grid.join(d.p_slope.frame, on=["p", "d", "t"], how="left")
        val = pl.col("value").fill_null(1.0)
    else:
        val = pl.lit(1.0)
    if getattr(d, "p_piecewise_slope", None) is not None:
        agg = pl.col("value").min() if smallest else pl.col("value").max()
        pw = (d.p_piecewise_slope.frame.lazy()
              .select(pl.col("p").cast(pl.Utf8).alias("__pp"), pl.col("d").cast(pl.Utf8).alias("__pd"),
                      pl.col("value").cast(pl.Float64))
              .group_by("__pp", "__pd").agg(agg.alias("__pw")).collect())
        grid = (grid.with_columns(pl.col("p").cast(pl.Utf8).alias("__pp"), pl.col("d").cast(pl.Utf8).alias("__pd"))
                .join(pw, on=["__pp", "__pd"], how="left", maintain_order="left"))
        val = pl.when(pl.col("__pw").is_not_null()).then(pl.col("__pw")).otherwise(val)
    return grid.with_columns(value=val)


def _add_storage_energy_constraints(b: "_Build") -> None:
    """Storage-backed reserve providers hold the energy to sustain their reserve for reserve_duration."""
    d = b.d
    dur = getattr(d, "p_reserve_upDown_group_reserve_duration", None)
    if (dur is None or not _has_rows(d.nodeState) or not _has_rows(d.process_source_sink)
            or b.v_state is None or d.p_state_unitsize is None):
        return
    v_state = b.v_state
    us_n = d.p_state_unitsize
    dt = d.dt
    gn = d.group_node.pipe(rename_to_axis, {"n": "n"})     # (g, n), n cast to the node axis
    paired = _single_input_curve_pairs(d)
    indirect = _indirect_pairs(d, paired)
    dur_set = dur.frame.select("r", "ud", "g")

    def _providers(ud_val: str, balance_side: str, storage_side: str) -> "pl.DataFrame | None":
        """(p, r, ud, nb, n, g): providers of reserve ud for balance node nb drawing on storage node n.

        ``ud`` is filtered before the topology join so the two orientations of a reversible battery do
        not mix.  Groups without a reserve_duration drop out.  ``__back`` marks a reverse-flow arc, ``__conv``
        the conversion-coefficient ratio of an indirect unit's pair (1 elsewhere); both columns are left out
        when no row needs them.
        """
        pr = d.process_reserve_upDown_node_active.filter(pl.col("ud") == ud_val)
        if pr.height == 0:
            return None
        parts = []
        orientations = [(d.process_source_sink, balance_side, storage_side, False)]
        if paired is not None:
            # A one-input piecewise_linear unit (two flows) provides as the direct unit it would be without its
            # curve: its input node and output node paired into one arc.
            orientations.append((paired, balance_side, storage_side, False))
        if indirect is not None:
            # An indirect unit (several inputs or outputs) provides as the unit drawing on (charging) its storage
            # input (output) node: each input node paired with each output node.
            orientations.append((indirect, balance_side, storage_side, False))
        back = _back_arcs(d)
        if back is not None:
            # The reverse flow of a one-variable / DC arc runs from its sink to its source.
            orientations.append((back, storage_side, balance_side, True))
        for arcs, bal, sto, is_back in orientations:
            j = arcs.pipe(rename_to_axis, {bal: "n"}).join(pr, on=["p", "n"], how="inner")
            if j.height == 0:
                continue
            # Upward (storage = source): conv_out[p,nb] / conv_in[p,n]; downward (storage = sink): its inverse.
            conv = ((pl.col("__conv") if sto == "source" else 1.0 / pl.col("__conv")) if "__conv" in j.columns
                    else pl.lit(1.0))
            parts.append(j.rename({"n": "nb"})
                         .pipe(rename_to_axis, {sto: "n"})
                         .join(gn.rename({"n": "nb"}), on="nb", how="inner")
                         .join(d.reserve_upDown_group, on=["r", "ud", "g"], how="inner")
                         .join(dur_set, on=["r", "ud", "g"], how="inner")
                         .join(d.nodeState.select("n"), on="n", how="semi")
                         .select("p", "r", "ud", "nb", "n", "g", conv.cast(pl.Float64).alias("__conv"))
                         .with_columns(pl.lit(is_back).alias("__back"),
                                       pl.lit("__conv" in j.columns).alias("__ind")))
        if not parts:
            return None
        j = pl.concat(parts).unique(subset=["p", "r", "ud", "nb", "n", "g"], keep="first", maintain_order=True)
        if j.height == 0:
            return None
        if not j["__ind"].any():
            j = j.drop("__conv")
        j = j.drop("__ind")
        if not j["__back"].any() and "__conv" not in j.columns:
            # Byte-identical to the v_flow-only rows (row set and order).
            j = j.drop("__back").unique()
        return j

    def _slope_factor(providers: pl.DataFrame, reciprocal: bool, back: "pl.DataFrame | None" = None) -> Param:
        """slope[p,d,t] over the providers × dt, 1.0 where p_slope has no value (noEff providers) and for the
        providers in ``back`` (reverse flow of a one-variable / DC arc: lossless); 1 / slope when ``reciprocal``.
        A piecewise_linear unit (paired one-input or indirect) takes the slope of its curve's lines that is safe
        for the row:
        the largest (upward, energy drawn per MW of output) or the smallest (downward, ``reciprocal``: energy
        stored per MW of input), ``max_g`` / ``min_g pw_slope[p,g,d]``."""
        grid = with_unit_slope(d, providers.join(dt, how="cross"), smallest=reciprocal)
        val = pl.col("value")
        if back is not None and back.height > 0:
            grid = grid.with_columns(pl.col("p").is_in(back["p"].implode()).alias("__b"))
            val = pl.when(pl.col("__b")).then(pl.lit(1.0)).otherwise(val)
        if reciprocal:
            val = 1.0 / val
        return Param(("p", "d", "t"), grid.with_columns(value=val).select("p", "d", "t", "value"))

    def _conv_factor(providers: pl.DataFrame) -> Param:
        """conv[p,nb,n] of the providers (the ``__conv`` column of :func:`_providers`)."""
        return Param(("p", "nb", "n"), providers.select("p", "nb", "n", pl.col("__conv").alias("value"))
                     .unique(subset=["p", "nb", "n"], maintain_order=True))

    # v_reserve with its balance node relabelled nb: the storage node n added by the providers join is
    # the only n left after the sum, aligned with v_state.
    v_res_nb = Var(name=b.v_reserve.name,
                   dims=tuple("nb" if c == "n" else c for c in b.v_reserve.dims),
                   frame=b.v_reserve.frame.rename({"n": "nb"}))

    # ─── EQ. ─── reserve_storage_up_floor ────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_state[n,d,t] · state_unitsize[n]
    #   − Σ_{(p,r,ud,nb,g) ∈ providers_up(n)} v_reserve[p,r,ud,nb,d,t] · unitsize[p] · duration[r,ud,g] · slope[p,d,t]
    #                                          · conv[p,nb,n]
    #   ≥ 0
    #   ∀ n ∈ storage nodes of upward providers, (d,t) ∈ dt
    #   providers_up: upward reserve for nb by a process with source n ∈ nodeState and sink nb, by an indirect
    #     unit with an input n ∈ nodeState and an output nb (× conv[p,nb,n] = conv_out[p,nb] / conv_in[p,n]: the
    #     whole extra input drawn from n, the safe side), or by a one-variable / DC connection whose arc runs
    #     nb → n (its reverse flow v_flow_back runs n → nb; slope 1); conv = 1 for the others
    # Upward reserve from storage is backed by stored energy (MWh) for the
    # reserve duration (hours); slope = 1/η converts output to energy drawn.
    # Reliability is not applied: the energy matches the full committed MW.
    # No slack: with v_reserve = 0 the row is v_state ≥ 0, so a provider
    # that cannot sustain the duration commits less and the group pays the
    # shortfall penalty.  Couples to the intra-period state v_state only,
    # not to the representative-period state v_state_inter.
    # Row rule: a storage node n whose state is coarse (constant within its coarse step, stateConstantCoarse_eq) and
    # whose providers are all coarse processes gets one row per coarse step, reserve_storage_up_floor_coarse (the
    # row's mean over the step of the providers' partition, _coarse_flows.add_cstr): the reserve, the state and the
    # step-mean slope are then all one value per step.  Otherwise the row stays per solve step and reads a coarse
    # provider's reserve at its constant value.  The same for reserve_storage_down_headroom.
    join_up = _providers("up", balance_side="sink", storage_side="source")
    if join_up is not None:
        back_up = None
        if "__back" in join_up.columns:
            back_up = join_up.filter(pl.col("__back")).select("p").unique()
            join_up = join_up.drop("__back")
        slope_up = _slope_factor(join_up.select("p").unique(), reciprocal=False, back=back_up)
        energy_up = v_res_nb * d.p_unitsize * dur * slope_up
        if "__conv" in join_up.columns:
            energy_up = energy_up * _conv_factor(join_up)
            join_up = join_up.drop("__conv")
        e_up = Sum(Where(energy_up, join_up), over=("p", "r", "ud", "nb", "g"))
        over_up = join_up.select("n").unique().join(dt, how="cross")
        _coarse_flows.add_cstr(b, "reserve_storage_up_floor", over=over_up, sense=">=",
                               lhs_terms={"state": v_state * us_n, "energy_neg": -e_up}, rhs_terms={"zero": 0.0},
                               partition=_storage_partition(b, join_up, over_up))

    # ─── EQ. ─── reserve_storage_down_headroom ───────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_state[n,d,t] · state_unitsize[n]
    #   + Σ_{(p,r,ud,nb,g) ∈ providers_down(n)} v_reserve[p,r,ud,nb,d,t] · unitsize[p] · duration[r,ud,g] / slope[p,d,t]
    #                                            · conv[p,nb,n]
    #   + retired[n,d] · state_unitsize[n]
    #   − invested[n,d] · state_unitsize[n]
    #   ≤ state_upper[n,d,t] · state_unitsize[n]
    #   ∀ n ∈ storage nodes of downward providers, (d,t) ∈ dt
    #   providers_down: downward reserve for nb by a process with source nb and sink n ∈ nodeState, by an
    #     indirect unit with an input nb and an output n ∈ nodeState (× conv[p,nb,n] = conv_in[p,nb] / conv_out[p,n]:
    #     the whole extra output stored in n), or by a one-variable / DC connection whose arc runs n → nb (its
    #     reverse flow runs nb → n; slope 1); conv = 1 for the others
    # Downward reserve into storage needs free storage capacity (MWh) for the
    # reserve duration; 1/slope = η converts input to energy stored.  The
    # capacity terms are those of maxState, in MWh.  Same notes as the floor.
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    join_dn = _providers("down", balance_side="source", storage_side="sink")
    if join_dn is not None:
        back_dn = None
        if "__back" in join_dn.columns:
            back_dn = join_dn.filter(pl.col("__back")).select("p").unique()
            join_dn = join_dn.drop("__back")
        slope_dn = _slope_factor(join_dn.select("p").unique(), reciprocal=True, back=back_dn)
        energy_dn = v_res_nb * d.p_unitsize * dur * slope_dn
        if "__conv" in join_dn.columns:
            energy_dn = energy_dn * _conv_factor(join_dn)
            join_dn = join_dn.drop("__conv")
        e_dn = Sum(Where(energy_dn, join_dn), over=("p", "r", "ud", "nb", "g"))
        state_lhs: dict = {"state": v_state * us_n, "energy": e_dn}
        invested_n, retired_n = _capacity.node_in_service(b, d.nodeState, "_reserve_down", coef=us_n)
        if retired_n is not None:
            state_lhs["divest"] = retired_n
        if invested_n is not None:
            state_lhs["invest_neg"] = -invested_n
        over_dn = join_dn.select("n").unique().join(dt, how="cross")
        _coarse_flows.add_cstr(b, "reserve_storage_down_headroom", over=over_dn, sense="<=", lhs_terms=state_lhs,
                               rhs_terms={"upper": d.p_state_upper * us_n},
                               partition=_storage_partition(b, join_dn, over_dn))


# ---------------------------------------------------------------------------
# Objective


def objective_terms(b: "_Build"):
    """Penalty of the reserve shortfall."""
    if not b.has_reserve:
        return None
    d = b.d

    # ─── OBJ. ─── reserve shortfall ──────────────────────────────────────────
    # names: reserve_shortfall_penalty
    # ─────────────────────────────────────────────────────────────────────────
    # + Σ_{(r,ud,g,d,t)} vq_reserve[r,ud,g,d,t] · scale[r,ud,g,d,t] · penalty_reserve[r,ud,g] · w_op[d,t]
    # Prices the shortfall in MW (vq_reserve · scale, the multiplier of the
    # reserveBalance rows) per hour of operation.  penalty_reserve is the
    # authored value, else the default (reserve_penalty).  w_op = b.op_factor.
    scale = reserve_shortfall_scale(d)
    pen = reserve_penalty(d)
    if scale is None or pen is None:
        return None
    return Sum(b.vq_reserve * scale * pen * b.op_factor)
