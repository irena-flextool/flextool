"""N-1 security of the DC power flow: the flows after each outage stay within the lines' ratings after an outage.

Preventive: the dispatch is not changed after an outage, so the flows after it follow from those before it with fixed factors
(``FlexData.n_1_pair``, ``preprocess/flex_data/_n_1_security.py``).  Owns the variables vq_n_1_overload_{forward,back} and the
rows n_1_rating_{forward,back}.

:func:`rows_to_write` is the one place that says which rows (line, outage, step) are written; :func:`add_constraints` writes the
rows of the list it gets and makes no choice of its own.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where

from flextool import run_warnings
from flextool.engine.input._axis_enums import frame_of, join_aligned
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _capacity, _coarse_flows
from flextool.engine.model._common import _has_rows, _var_view, net_flow
from flextool.engine.model._dc_power_flow import dc_arcs_frame
from flextool.engine.preprocess._line_graph import network_of
from flextool.engine.preprocess.flex_data._n_1_factors import ZERO
from flextool.engine.preprocess.params._cohorts import in_service

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build
    from flextool.engine.preprocess.flex_data import FlexData

#: More rows than this in one solve give note W-0409.
MANY_ROWS = 5_000_000


def has_feature(d) -> bool:
    return _has_rows(getattr(d, "n_1_pair", None))


# ---------------------------------------------------------------------------
# Which rows


def _on_steps(param: "Param | None", procs: pl.DataFrame, d, default: float) -> pl.DataFrame:
    """``(p, d, t, value)`` (p Utf8) of *param* over *procs* ``(p)`` × dt, *default* where it has no row."""
    grid = procs.select(pl.col("p").cast(pl.Utf8)).unique().join(d.dt.select("d", "t"), how="cross")
    if param is None:
        return grid.with_columns(value=pl.lit(default))
    rows = promote_param_to_dt(param, d.dt).with_columns(pl.col("p").cast(pl.Utf8)).select("p", "d", "t", "value").collect()
    return grid.join(rows, on=["p", "d", "t"], how="left").with_columns(pl.col("value").cast(pl.Float64).fill_null(default))


def _existing_mw(d, procs: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, mw)`` (Utf8): the existing capacity of *procs*, 0 without any."""
    periods = d.dt.select(pl.col("d").cast(pl.Utf8)).unique()
    out = procs.select(pl.col("p").cast(pl.Utf8)).unique().join(periods, how="cross")
    size = d.p_unitsize.frame.select(pl.col("p").cast(pl.Utf8), pl.col("value").alias("size"))
    count = frame_of(d.p_process_existing_count)
    if count is None:
        return out.with_columns(mw=pl.lit(0.0))
    count = count.select(pl.col("p").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), pl.col("value").alias("n"))
    return (out.join(count, on=["p", "d"], how="left").join(size, on="p", how="left")
            .select("p", "d", mw=(pl.col("n") * pl.col("size")).fill_null(0.0)))


def rows_to_write(d: "FlexData") -> pl.DataFrame:
    """``(p, o, d, t)``: the lines p, outages o and steps whose two rows are written: every pair of ``n_1_pair`` × the
    steps of its period, without

    * the lines with unlimited capacity (existing inf), and
    * the rows that cannot bind while the flows before the outage are within the capacities C (they are, by maxFlow):
      ``|factor| · max_t C[o] ≤ min_t (r − 1) · C[p]`` for another line, r = the rating after an outage divided by the capacity,
      and ``own ≤ min_t r · share`` for the circuits left of the line itself.  Not with a capacity that this solve can
      raise (o) or retire (p), nor for a coarse line (its capacity holds on average over a coarse step).
    """
    pairs = d.n_1_pair.with_columns(pl.col("p").cast(pl.Utf8), pl.col("o").cast(pl.Utf8), pl.col("d").cast(pl.Utf8))
    failing = d.n_1_outage_arc.select(pl.col("o").cast(pl.Utf8), pl.col("p").cast(pl.Utf8)).unique()
    procs = pl.concat([pairs.select("p"), failing.select("p")]).unique()
    available = _on_steps(d.p_process_availability, procs, d, 1.0)
    ratio = _on_steps(d.p_post_outage_rating_ratio, procs, d, 1.0)
    limits = (available.join(ratio, on=["p", "d", "t"], suffix="_r")
              .with_columns(pl.col("d").cast(pl.Utf8))
              .group_by("p", "d").agg(least=(pl.col("value") * (pl.col("value_r") - 1.0)).min(),
                                      most=pl.col("value").max(), ratio=pl.col("value_r").min())
              .join(_existing_mw(d, procs), on=["p", "d"]))
    built = in_service(d).alive.select(pl.col("e").cast(pl.Utf8).alias("p"), pl.col("d").cast(pl.Utf8)).unique()
    changing = {str(p) for f in (d.pd_divest_set, d.processCoarse) if _has_rows(f) for p in f["p"].to_list()}
    largest = (failing.join(limits, on="p")
               .join(built.with_columns(grows=pl.lit(True)), on=["p", "d"], how="left")
               .select("o", "d", largest=pl.when(pl.col("grows")).then(float("inf")).otherwise(
                   pl.col("most") * pl.col("mw"))))
    kept = (pairs.join(limits, on=["p", "d"]).join(largest, on=["o", "d"])
            .filter(pl.col("mw").is_finite())
            .filter(~pl.when(pl.col("p").is_in(sorted(changing))).then(False)
                    .when(pl.col("share") != 1.0).then(pl.col("own") <= pl.col("ratio") * pl.col("share") + ZERO)
                    .otherwise(pl.col("factor").abs() * pl.col("largest") <= (pl.col("least") + ZERO) * pl.col("mw")))
            .select("p", "o", "d"))
    keyed = d.dt.select("d", "t").with_columns(_d=pl.col("d").cast(pl.Utf8))
    line = d.n_1_pair.schema["p"]
    return (kept.rename({"d": "_d"}).join(keyed, on="_d").select(pl.col("p").cast(line), "o", "d", "t")
            .sort("p", "o", "d", "t"))


def _refuse_new_lines(d) -> None:
    """Raise when this solve can build a DC line from zero in the network of a protected line: the factors are those of
    the lines in service, so they cannot tell a line that may or may not be there."""
    arcs = dc_arcs_frame(d)
    arcs = arcs.select(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink"))
    there = d.dc_line_period.select(pl.col("p").cast(pl.Utf8), pl.col("d").cast(pl.Utf8))
    new = there.join(_existing_mw(d, there), on=["p", "d"]).filter(pl.col("mw") <= 0.0)
    if new.height == 0:
        return
    protected = set(d.n_1_pair["p"].cast(pl.Utf8).to_list())
    nodes = {str(n) for n in d.node_dc_power_flow["n"].to_list()}
    network = network_of(nodes, arcs.select("source", "sink").rows())
    with_n_1 = {network[s] for p, s, _k in arcs.rows() if p in protected}
    refused = sorted({p for p, s, _k in arcs.join(new, on="p", how="semi").rows() if network[s] in with_n_1})
    if refused:
        raise FlexToolConfigError(
            "N-1 security (transfer_method dc_power_flow_n_1) with new lines that this solve can build from zero: "
            f"{', '.join(refused)}.  N-1 security cannot plan a line that does not exist yet.  Give the line an existing "
            "capacity (its investments then raise it), take away its invest_method, or leave N-1 security out of this solve "
            "(reduce_network_detail_method n_1).")


# ---------------------------------------------------------------------------
# Variables


def add_variables(b: "_Build") -> None:
    """Choose the rows (``b.n_1_rows``) and declare the overloads of their lines."""
    d = b.d
    if not has_feature(d) or not b.has_proc:
        return
    _refuse_new_lines(d)
    rows = rows_to_write(d)
    if rows.height == 0:
        return
    b.n_1_rows = rows
    if 2 * rows.height > MANY_ROWS:
        run_warnings.note("W-0409", rows=2 * rows.height, lines=rows["p"].n_unique(), outages=rows["o"].n_unique(),
                          steps=d.dt.height)
    index = rows.select("p", "d", "t").unique().sort("p", "d", "t")
    b.n_1_partition = _partition(b, rows)

    # ─── VAR. ─── vq_n_1_overload_forward / vq_n_1_overload_back ─────────────
    # ─────────────────────────────────────────────────────────────────────────
    # vq_n_1_overload_forward[p,d,t], vq_n_1_overload_back[p,d,t] ≥ 0   ∀ (p,o,d,t) ∈ rows_to_write
    # Flow of line p after the worst outage above its rating after an outage, MW, in the direction of the line
    # and against it.  Any overload means that the network is not N-1 secure.  A line whose every row is averaged
    # over coarse steps has one per coarse step.
    steps = _line_steps(b, rows)
    b.vq_n_1_overload = tuple(
        _coarse_flows.alias(b, b.m.add_var(name, ("p", "d", "t"), _coarse_flows.domain(b, index, steps), lower=0.0),
                            index, steps)
        for name in ("vq_n_1_overload_forward", "vq_n_1_overload_back"))


def _partition(b: "_Build", rows: pl.DataFrame) -> "pl.DataFrame | None":
    """The coarse steps ``(p, o, d, b_first, t, w)`` of the rows whose line and failing part are both coarse."""
    if not b.has_coarse_proc:
        return None
    keys = rows.select(pl.col("p").cast(pl.Utf8), pl.col("o").cast(pl.Utf8)).unique()
    failing = b.d.n_1_outage_arc.select(pl.col("o").cast(pl.Utf8), pl.col("p").cast(pl.Utf8).alias("e")).unique()
    members = pl.concat([keys.with_columns(kind=pl.lit("p"), e=pl.col("p")),
                         keys.join(failing, on="o").select("p", "o", kind=pl.lit("p"), e="e")]).sort("p", "o", "kind", "e")
    return _coarse_flows.row_partition(b, members, rows)


def _line_steps(b: "_Build", rows: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, b_first, t)`` of the lines whose every row is in the partition; empty without any."""
    part = b.n_1_partition
    if part is None or part.height == 0:
        return pl.DataFrame(schema={c: pl.Utf8 for c in ("p", "d", "b_first", "t")})
    fine = rows.join(part.select("p", "o").unique(), on=["p", "o"], how="anti").select("p").unique()
    return part.join(fine, on="p", how="anti").select("p", "d", "b_first", "t").unique().sort("p", "d", "b_first", "t")


# ---------------------------------------------------------------------------
# Constraints


def _flow_after(b: "_Build", rows: pl.DataFrame) -> dict:
    """The flow of line p after outage o, MW, open dims (p, o, d, t): the terms of the rows' left side."""
    d = b.d
    pairs = join_aligned(d.n_1_pair, rows.select("p", "o", "d").unique(), on=["p", "o", "d"], how="semi")
    own = Param(("p", "o", "d"), pairs.select("p", "o", "d", pl.col("own").alias("value")))
    lines = dc_arcs_frame(d)
    lines = join_aligned(lines, pairs.select("p").unique(), on="p", how="semi")
    terms = {"flow": Sum(Where(net_flow(b, lines), lines) * d.p_unitsize * own, over=("source", "sink"))}

    # The flow of what fails, its process and nodes under names of their own.
    moved = pairs.filter(pl.col("factor") != 0.0)
    if moved.height == 0:
        return terms
    factor = Param(("p", "o", "d"), moved.select("p", "o", "d", pl.col("factor").alias("value")))
    names = {"p": "p_out", "source": "source_out", "sink": "sink_out"}
    arcs = d.n_1_outage_arc.join(moved.select("o").unique(), on="o", how="semi").rename(names)
    keys = ("o", *names.values())
    sign = Param(keys, arcs.select(*keys, pl.col("sign").alias("value")))
    size = Param(("p_out",), d.p_unitsize.frame.rename({"p": "p_out"}))
    for key, var, direction in (("flow_lost", b.v_flow, 1.0), ("flow_back_lost", b.v_flow_back, -1.0)):
        if var is None:
            continue
        view = _var_view(var, "__of_outage", names)
        at = join_aligned(arcs.select(keys), view.frame.select(*names.values()).unique(), on=list(names.values()), how="semi")
        if at.height > 0:
            terms[key] = Sum(Where(view, at) * sign * size * direction * factor, over=tuple(names.values()))
    return terms


def add_constraints(b: "_Build") -> None:
    """n_1_rating_forward and n_1_rating_back over the rows of ``b.n_1_rows``."""
    if b.vq_n_1_overload is None:
        return
    d, rows = b.d, b.n_1_rows
    lines = rows.select("p").unique()
    pairs = join_aligned(d.n_1_pair, rows.select("p", "o", "d").unique(), on=["p", "o", "d"], how="semi")
    share = Param(("p", "o", "d"), pairs.select("p", "o", "d", pl.col("share").alias("value")))
    rate = (_on_steps(d.p_process_availability, lines, d, 1.0)
            .join(_on_steps(d.p_post_outage_rating_ratio, lines, d, 1.0), on=["p", "d", "t"], suffix="_r")
            .select(pl.col("p").cast(rows.schema["p"]), "d", "t", value=pl.col("value") * pl.col("value_r")))
    rating = Param(("p", "d", "t"), rate) * d.p_unitsize

    # ─── EQ. ─── n_1_rating_forward / n_1_rating_back ────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # ± (own[p,o,d] · f[p,d,t] + factor[p,o,d] · f[o,d,t]) − vq_n_1_overload_{forward,back}[p,d,t]
    #   − share[p,o,d] · R[p,d,t] · (invested[p,d] − retired[p,d])
    #   ≤ share[p,o,d] · R[p,d,t] · existing_count[p,d]
    #   ∀ (p,o,d,t) ∈ rows_to_write   (+: forward, −: back)
    #   f[p,d,t] = (v_flow − v_flow_back)[p,s,k,d,t] · unitsize[p], the flow before the outage, first to second node, MW
    #   f[o,d,t] = Σ_{(o,q,s,k) ∈ n_1_outage_arc} sign · (v_flow − v_flow_back)[q,s,k,d,t] · unitsize[q]
    #   R[p,d,t] = post_outage_rating_ratio[p,d,t] · availability[p,d,t] · unitsize[p]
    #   own, factor, share: FlexData.n_1_pair (preprocess/flex_data/_n_1_security.py)
    # The flow of a protected line after an outage, with the dispatch of before it, stays within the line's rating
    # after an outage, or the overload is priced.  All rows of a line, direction and step share one overload: the one
    # of the worst outage.  Investments raise the rating, not the factors.  A failing line of several circuits loses
    # one of them: the circuits left carry own · f of the line on share of its rating.
    # Row rule (coarse steps): n_1_rating_{forward,back}_coarse where the line and what fails are both coarse.
    after = _flow_after(b, rows)
    invested, retired = _capacity.process_in_service(b, lines, "_n_1_rating")
    for name, overload, sense in (("n_1_rating_forward", b.vq_n_1_overload[0], 1.0),
                                  ("n_1_rating_back", b.vq_n_1_overload[1], -1.0)):
        lhs = {key: (term if sense > 0 else -term) for key, term in after.items()}
        lhs["overload"] = -overload
        if invested is not None:
            lhs["invest_neg"] = -(invested * rating * share)
        if retired is not None:
            lhs["divest"] = retired * rating * share
        rhs = {} if b.cap.existing_count_p is None else {"rating": rating * b.cap.existing_count_p * share}
        _coarse_flows.add_row_rule_cstr(b, name, over=rows, sense="<=", lhs_terms=lhs, rhs_terms=rhs,
                                        partition=b.n_1_partition)


# ---------------------------------------------------------------------------
# Objective


def objective_terms(b: "_Build"):
    """Penalty of the overloads after an outage."""
    if b.vq_n_1_overload is None or b.d.pdGroup_penalty_n_1_overload is None:
        return None
    d = b.d

    # ─── OBJ. ─── N-1 overload ───────────────────────────────────────────────
    # names: n_1_overload_penalty
    # ─────────────────────────────────────────────────────────────────────────
    # + Σ_{(p,d,t)} (vq_n_1_overload_forward[p,d,t] + vq_n_1_overload_back[p,d,t]) · penalty_n_1_overload[g(p),d] · w_op[d,t]
    #   g(p) = the dc_power_flow_n_1 group of line p (n_1_line_group);  w_op = b.op_factor
    # Prices the overload of the worst outage per MW and hour of operation.
    price = Param(("p", "d"), join_aligned(d.n_1_line_group, d.pdGroup_penalty_n_1_overload.frame, on="g")
                  .select("p", "d", "value"))
    forward, back = b.vq_n_1_overload
    return Sum(forward * price * b.op_factor) + Sum(back * price * b.op_factor)
