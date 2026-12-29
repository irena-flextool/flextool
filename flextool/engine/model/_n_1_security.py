"""N-1 security of the DC power flow: the flows after each outage stay within the lines' ratings after an outage.

Preventive: the dispatch is not changed after an outage, so the flows after it follow from those before it with fixed factors
(``FlexData.n_1_pair``, ``preprocess/flex_data/_n_1_security.py``).  Owns the variables vq_n_1_overload_{forward,back} and the
rows n_1_rating_{forward,back}.

:func:`rows_to_write` is the one place that says which rows (line, outage, step) are written: those of ``FlexData.n_1_rows`` when it
is set, else all that can bind (:func:`candidates`).  :func:`add_constraints` writes the rows of the list it gets and makes no choice
of its own.  A solve that is repeated with only the rows that matter sets ``n_1_rows``: :mod:`._n_1_check` finds them,
``solve/_orchestration/_n_1_rounds.py`` repeats the solve.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where

from flextool import run_warnings
from flextool.engine.input._axis_enums import join_aligned
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _capacity, _coarse_flows
from flextool.engine.model._common import _has_rows, _var_view, net_flow
from flextool.engine.model._dc_power_flow import dc_arcs_frame
from flextool.engine.preprocess._line_graph import network_of
from flextool.engine.preprocess.flex_data import coarse_row_partition
from flextool.engine.preprocess.flex_data._line_capacity import from_zero, line_capacity
from flextool.engine.preprocess.flex_data._n_1_factors import ZERO
from flextool.run_record import write_log_only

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


def line_rates(d, procs: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, t, available, rate)`` (p Utf8): ``availability`` and ``availability · post_outage_rating_ratio``, the capacity and
    the rating after an outage per unit of capacity.  Those of a coarse process are the means over its coarse step, in every
    row: its flow is constant over the step, and its capacity holds for that mean (maxFlow_coarse)."""
    out = (_on_steps(d.p_process_availability, procs, d, 1.0)
           .join(_on_steps(d.p_post_outage_rating_ratio, procs, d, 1.0), on=["p", "d", "t"], suffix="_r")
           .select("p", "d", "t", available="value", rate=pl.col("value") * pl.col("value_r")))
    steps = getattr(d, "process_coarse_step", None)
    if not _has_rows(steps):
        return out
    steps = steps.select(*(pl.col(c).cast(pl.Utf8) for c in ("p", "d", "b_first", "t")), pl.col("w").cast(pl.Float64))
    keyed = out.with_columns(__d=pl.col("d").cast(pl.Utf8), __t=pl.col("t").cast(pl.Utf8))
    joined = keyed.join(steps.rename({"d": "__d", "t": "__t"}), on=["p", "__d", "__t"], how="left")
    return joined.with_columns(
        pl.when(pl.col("w").is_null()).then(pl.col(c)).otherwise(
            (pl.col(c) * pl.col("w")).sum().over("p", "__d", "b_first")).alias(c)
        for c in ("available", "rate")).select(out.columns)


def candidates(d: "FlexData") -> pl.DataFrame:
    """``(p, o, d, c)`` (Utf8 keys): the pairs (line, outage) of ``n_1_pair`` whose rows can bind, without

    * the lines with unlimited capacity (existing inf), and
    * the rows that cannot bind while the flows before the outage are within the capacities C (they are, by maxFlow):
      ``|factor| · max_t C[o] ≤ min_t (r − 1) · C[p]`` for another line, r = the rating after an outage divided by the capacity
      (both of :func:`line_rates`, as in the rows),
      and ``own ≤ min_t r · share`` for the circuits left of the line itself.  Not with a capacity that this solve can
      raise (o: an investment, a life extension) or lower (p: a retirement).
    """
    pairs = d.n_1_pair.with_columns(pl.col("p").cast(pl.Utf8), pl.col("o").cast(pl.Utf8), pl.col("d").cast(pl.Utf8))
    failing = d.n_1_outage_arc.select(pl.col("o").cast(pl.Utf8), pl.col("p").cast(pl.Utf8)).unique()
    procs = pl.concat([pairs.select("p"), failing.select("p")]).unique()
    limits = (line_rates(d, procs)
              .with_columns(pl.col("d").cast(pl.Utf8))
              .filter(pl.col("available") > 0.0)    # out of service at 0: no row of the line in the step
              .group_by("p", "d").agg(least=(pl.col("rate") - pl.col("available")).min(),
                                      most=pl.col("available").max(),
                                      ratio=(pl.col("rate") / pl.col("available")).min())
              .join(line_capacity(d, procs), on=["p", "d"]))
    largest = (failing.join(limits, on="p")
               .select("o", "d", largest=pl.when(pl.col("built") | pl.col("extended")).then(float("inf")).otherwise(
                   pl.col("most") * pl.col("mw"))))
    return (pairs.join(limits, on=["p", "d"]).join(largest, on=["o", "d"])
            .filter(pl.col("mw").is_finite())
            .filter(~pl.when(pl.col("shrinks")).then(False)
                    .when(pl.col("share") != 1.0).then(pl.col("own") <= pl.col("ratio") * pl.col("share") + ZERO)
                    .otherwise(pl.col("factor").abs() * pl.col("largest") <= (pl.col("least") + ZERO) * pl.col("mw")))
            .select("p", "o", "d", "c"))


def rows_to_write(d: "FlexData") -> pl.DataFrame:
    """``(p, o, d, t)``: the lines p, outages o and steps whose two rows are written: ``n_1_rows`` when it is set, else the
    :func:`candidates` × the steps of their case (``n_1_case``)."""
    if d.n_1_rows is not None:
        return d.n_1_rows.select("p", "o", "d", "t").sort("p", "o", "d", "t")
    return _on_steps_of_cases(d, candidates(d))


def _on_steps_of_cases(d: "FlexData", pairs: pl.DataFrame) -> pl.DataFrame:
    """``(p, o, d, t)`` of the *pairs* ``(p, o, d, c)`` in the steps of their case, in the dtypes of the rows."""
    keyed = d.dt.select("d", "t").with_columns(_d=pl.col("d").cast(pl.Utf8), _t=pl.col("t").cast(pl.Utf8)).join(
        d.n_1_case.select(pl.col("d").cast(pl.Utf8).alias("_d"), pl.col("t").cast(pl.Utf8).alias("_t"), "c"),
        on=["_d", "_t"])
    return (pairs.rename({"d": "_d"}).join(keyed, on=["_d", "c"])
            .select(pl.col("p").cast(d.n_1_pair.schema["p"]), "o", "d", "t").sort("p", "o", "d", "t"))


def _refuse_new_lines(d) -> None:
    """Raise when this solve can build a DC line from zero in the network of a protected line: the factors are those of
    the lines in service, so they cannot tell a line that may or may not be there."""
    arcs = dc_arcs_frame(d)
    arcs = arcs.select(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink"))
    new = line_capacity(d, arcs.select("p")).filter(from_zero())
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
    if d.n_1_rows is None:      # a solve with chosen rows says how many it has itself
        size = dict(rows=2 * rows.height, lines=rows["p"].n_unique(), outages=rows["o"].n_unique(), steps=d.dt.height)
        write_log_only("N-1 security of solve {solve}: {lines} lines x {outages} outages x {steps} steps, {rows} rows (two "
                       "directions, without the rows that cannot matter)".format(solve=b.solve_name, **size))
        if size["rows"] > MANY_ROWS:
            run_warnings.note("W-0409", [run_warnings.complete_solve(b.solve_name)], per_run=True, **size)
    index = rows.select("p", "d", "t").unique().sort("p", "d", "t")
    b.n_1_partition = _partition(d, rows)

    # ─── VAR. ─── vq_n_1_overload_forward / vq_n_1_overload_back ─────────────
    # ─────────────────────────────────────────────────────────────────────────
    # vq_n_1_overload_forward[p,d,t], vq_n_1_overload_back[p,d,t] ≥ 0   ∀ (p,o,d,t) ∈ rows_to_write
    # Flow of line p after the worst outage above its rating after an outage, MW, in the direction of the line
    # and against it.  Any overload means that the network is not N-1 secure.  A line whose every row is averaged
    # over coarse steps has one per coarse step, also when only some of its rows are written (n_1_rows): it is the same
    # overload that the rows left out would have.
    steps = _line_steps(*_rows_of_the_lines(d, rows, b.n_1_partition))
    b.vq_n_1_overload = tuple(
        _coarse_flows.alias(b, b.m.add_var(name, ("p", "d", "t"), _coarse_flows.domain(b, index, steps), lower=0.0),
                            index, steps)
        for name in ("vq_n_1_overload_forward", "vq_n_1_overload_back"))


def _partition(d: "FlexData", rows: pl.DataFrame) -> "pl.DataFrame | None":
    """The coarse steps ``(p, o, d, b_first, t, w)`` of the rows whose line and failing part are both coarse, the keys in the
    dtypes of *rows*."""
    if not _has_rows(getattr(d, "processCoarse", None)) or not _has_rows(getattr(d, "process_coarse_step", None)):
        return None
    keys = rows.select(pl.col("p").cast(pl.Utf8), pl.col("o").cast(pl.Utf8)).unique()
    failing = d.n_1_outage_arc.select(pl.col("o").cast(pl.Utf8), pl.col("p").cast(pl.Utf8).alias("e")).unique()
    members = pl.concat([keys.with_columns(kind=pl.lit("p"), e=pl.col("p")),
                         keys.join(failing, on="o").select("p", "o", kind=pl.lit("p"), e="e")]).sort("p", "o", "kind", "e")
    steps = coarse_row_partition(d, "n_1_rating", members)
    return steps.with_columns(pl.col(c).cast(rows.schema[c]) for c in ("p", "o", "d", "t")) if steps.height > 0 else None


def coarse_classes(d: "FlexData", pairs: pl.DataFrame) -> "tuple[pl.DataFrame, pl.DataFrame]":
    """The coarse steps of the rows of *pairs* ``(p, o)`` (Utf8) without a list pair × step: ``(p, o, k)`` with the class k of each
    pair, and ``(k, d, b_first, t, w)`` (:func:`_partition`) of the classes whose rows can be averaged over coarse steps.  The pairs of a
    class have the same coarse steps: their lines have, and so do the parts that fail."""
    def numbered(frame: pl.DataFrame, key: str, name: str) -> pl.DataFrame:
        """*frame* with *name*, the number of its *key* (from 1), in its place."""
        numbers = frame.select(key).unique().sort(key).with_row_index(name, offset=1).with_columns(pl.col(name).cast(pl.Int64))
        return frame.join(numbers, on=key).drop(key)

    steps = d.process_coarse_step.select(pl.col("p", "d", "b_first", "t").cast(pl.Utf8)).sort("p", "d", "t")
    layout = numbered(steps.group_by("p", maintain_order=True).agg(
        pl.concat_str("d", "b_first", "t", separator=" ").str.join(",").alias("steps")), "steps", "layout")
    of_line = pairs.select("p").unique().join(layout, on="p", how="left").select("p", line=pl.col("layout").fill_null(0))
    of_outage = (d.n_1_outage_arc.select(pl.col("o", "p").cast(pl.Utf8)).unique().join(layout, on="p", how="left")
                 .group_by("o").agg(pl.col("layout").fill_null(0).unique().sort().cast(pl.Utf8).str.join(",").alias("lost")))
    classed = numbered(pairs.join(of_line, on="p").join(of_outage, on="o")
                       .select("p", "o", like=pl.concat_str("line", "lost", separator="|")), "like", "k")
    one = classed.sort("k", "p", "o").unique("k", keep="first", maintain_order=True)
    part = _partition(d, one.select("p", "o").join(d.dt.select("d", "t").head(1), how="cross"))
    if part is None:
        return classed, pl.DataFrame(schema={"k": pl.Int64, "d": pl.Utf8, "b_first": pl.Utf8, "t": pl.Utf8, "w": pl.Float64})
    return classed, part.join(one, on=["p", "o"]).select("k", pl.col("d", "b_first", "t").cast(pl.Utf8), "w")


def _rows_of_the_lines(d: "FlexData", rows: pl.DataFrame, part: "pl.DataFrame | None") -> "tuple[pl.DataFrame, pl.DataFrame | None]":
    """All rows of the lines in the chosen *rows*, and their coarse steps *part*, as far as :func:`_line_steps` needs them: of the
    pairs of a line with the same coarse steps and the same cases one."""
    if d.n_1_rows is None or part is None:
        return rows, part
    chosen = candidates(d).join(rows.select(pl.col("p").cast(pl.Utf8)).unique(), on="p", how="semi")
    classed, _steps = coarse_classes(d, chosen.select("p", "o").unique())
    cases = chosen.sort("d", "c").group_by("p", "o", maintain_order=True).agg(
        pl.concat_str("d", "c", separator=" ").str.join(",").alias("cases"))
    one = classed.join(cases, on=["p", "o"]).sort("p", "o").unique(["p", "k", "cases"], keep="first")
    all_rows = _on_steps_of_cases(d, chosen.join(one, on=["p", "o"], how="semi"))
    return all_rows, _partition(d, all_rows)


def overload_cells(d: "FlexData") -> pl.DataFrame:
    """``(p, d, t)`` (Utf8) of every line and step with a row, per line in the order of the steps: those that an overload
    holds for.  Made without the list of the rows (line × outage × step), unless ``n_1_rows`` gives it."""
    if d.n_1_rows is not None:
        order = d.dt.select(pl.col("d", "t").cast(pl.Utf8)).with_row_index("step")
        return (d.n_1_rows.select(pl.col("p", "d", "t").cast(pl.Utf8)).unique().join(order, on=["d", "t"])
                .sort("p", "step").select("p", "d", "t"))
    lines = candidates(d).select("p", "d", "c").unique()
    steps = (d.dt.select(pl.col("d", "t").cast(pl.Utf8)).with_row_index("step")
             .join(d.n_1_case.select(pl.col("d", "t").cast(pl.Utf8), "c"), on=["d", "t"]))
    return steps.join(lines, on=["d", "c"]).sort("p", "step").select("p", "d", "t")


def _line_steps(rows: pl.DataFrame, part: "pl.DataFrame | None") -> pl.DataFrame:
    """``(p, d, b_first, t)`` of the lines whose every row is in the partition *part*; empty without any.  Where the rows of a line
    have coarse steps of several lengths (what fails has shorter ones than the line), the shortest."""
    if part is None or part.height == 0:
        return pl.DataFrame(schema={c: pl.Utf8 for c in ("p", "d", "b_first", "t")})
    covered = _coarse_flows.covered_steps(rows, part)
    fine = rows.join(covered.select("p", "o", "d", "t"), on=["p", "o", "d", "t"], how="anti").select("p").unique()
    steps = covered.join(fine, on="p", how="anti").select("p", "d", "b_first", "t").unique()
    return (steps.with_columns(__n=pl.len().over("p", "d", "b_first")).sort("p", "d", "t", "__n")
            .unique(["p", "d", "t"], keep="first").drop("__n").sort("p", "d", "b_first", "t"))


# ---------------------------------------------------------------------------
# Constraints


def _coefficient(d, rows: pl.DataFrame, column: str) -> Param:
    """The *column* of ``n_1_pair`` on the pairs of *rows*: per (p, o, d), or per (p, o, d, t) when the lines in service
    change within a period."""
    if int(d.n_1_case["c"].max()) == 0:
        pairs = join_aligned(d.n_1_pair, rows.select("p", "o", "d").unique(), on=["p", "o", "d"], how="semi")
        return Param(("p", "o", "d"), pairs.select("p", "o", "d", pl.col(column).alias("value")))
    cells = join_aligned(join_aligned(rows, d.n_1_case, on=["d", "t"]), d.n_1_pair, on=["p", "o", "d", "c"])
    return Param(("p", "o", "d", "t"), cells.select("p", "o", "d", "t", pl.col(column).alias("value")))


def _flow_after(b: "_Build", rows: pl.DataFrame) -> dict:
    """The flow of line p after outage o, MW, open dims (p, o, d, t): the terms of the rows' left side."""
    d = b.d
    lines = join_aligned(dc_arcs_frame(d), rows.select("p").unique(), on="p", how="semi")
    terms = {"flow": Sum(Where(net_flow(b, lines), lines) * d.p_unitsize * _coefficient(d, rows, "own"),
                         over=("source", "sink"))}

    # The flow of what fails, its process and nodes under names of their own.
    factor = _coefficient(d, rows, "factor")
    moved = factor.frame.filter(pl.col("value") != 0.0)
    if moved.height == 0:
        return terms
    factor = Param(factor.dims, moved)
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
    share = _coefficient(d, rows, "share")
    rate = line_rates(d, lines).select(pl.col("p").cast(rows.schema["p"]), "d", "t", value="rate")
    rating = Param(("p", "d", "t"), rate) * d.p_unitsize

    # ─── EQ. ─── n_1_rating_forward / n_1_rating_back ────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # ± (own[p,o,d] · f[p,d,t] + factor[p,o,d] · f[o,d,t]) − vq_n_1_overload_{forward,back}[p,d,t]
    #   − share[p,o,d] · R[p,d,t] · (invested[p,d] − retired[p,d])
    #   ≤ share[p,o,d] · R[p,d,t] · existing_count[p,d]
    #   ∀ (p,o,d,t) ∈ rows_to_write   (+: forward, −: back): all that can bind, or in a solve that is repeated with the
    #   violated rows (solve.n_1_solve_method) those chosen so far (_n_1_check)
    #   f[p,d,t] = (v_flow − v_flow_back)[p,s,k,d,t] · unitsize[p], the flow before the outage, first to second node, MW
    #   f[o,d,t] = Σ_{(o,q,s,k) ∈ n_1_outage_arc} sign · (v_flow − v_flow_back)[q,s,k,d,t] · unitsize[q]
    #   R[p,d,t] = post_outage_rating_ratio[p,d,t] · availability[p,d,t] · unitsize[p], of a coarse line the
    #              Δt-weighted mean of it over the coarse step of t (line_rates), in the rows per solve step too
    #   own, factor, share: FlexData.n_1_pair in the case of the step (preprocess/flex_data/_n_1_security.py)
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
