"""N-1 security of the DC power flow: the flows after each outage stay within the lines' ratings after an outage.

Preventive: the dispatch is not changed after an outage, so the flows after it follow from those before it with fixed factors
(``FlexData.n_1_pair``, ``preprocess/flex_data/_n_1_security.py``).  After an outage that takes power from the network the reserve that
replaces it flows too (:mod:`._n_1_injection`, which has the deployments).  Owns the variables vq_n_1_overload_{forward,back} and the
rows n_1_rating_{forward,back} and n_1_injection_rating_{forward,back}.  With lines in whole units that the solve can build or take out of
service the flows after an outage depend on what is built: :mod:`._n_1_switched` has the unknowns for it and their rows.

:func:`rows_to_write` is the one place that says which rows (line, outage, step) of the outages of lines and links are written: those of ``FlexData.n_1_rows`` when it
is set, else all that can bind (:func:`candidates`).  :func:`add_constraints` writes the rows of the list it gets and makes no choice
of its own.  A solve that is repeated with only the rows that matter sets ``n_1_rows``: :mod:`._n_1_check` finds them,
``solve/_orchestration/_n_1_rounds.py`` repeats the solve.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where

from flextool import run_warnings
from flextool.engine.input._axis_enums import frame_of, join_aligned, keys_utf8
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _capacity, _coarse_flows, _n_1_injection, _n_1_switched
from flextool.engine.model._common import _has_rows, _var_view, net_flow
from flextool.engine.model._dc_power_flow import dc_arcs_frame
from flextool.engine.preprocess._line_graph import network_of
from flextool.engine.preprocess.flex_data import coarse_row_partition
from flextool.engine.preprocess.flex_data._dc_network import most_power
from flextool.engine.preprocess.flex_data._line_capacity import from_zero, line_capacity
from flextool.engine.preprocess.flex_data._n_1_factors import ZERO
from flextool.run_record import write_log_only

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build
    from flextool.engine.preprocess.flex_data import FlexData

#: More rows than this in one solve give note W-0409.
MANY_ROWS = 5_000_000


def has_pairs(d) -> bool:
    """Outages of lines or links inside the network, whose rows can be chosen (``n_1_rows``)."""
    return _has_rows(getattr(d, "n_1_pair", None))


def has_feature(d) -> bool:
    return has_pairs(d) or _n_1_injection.has_outages(d) or _n_1_switched.has_feature(d)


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


def line_limits(d, procs: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, least, most, ratio, mw, built, extended, shrinks)`` (Utf8 keys): of the steps of the period in which *procs* ``(p)`` are in
    service (:func:`line_rates`), the least of rating after an outage − capacity, the most capacity and the least rating / capacity, each per
    unit of capacity, and the capacity of the period (``_line_capacity.line_capacity``)."""
    return (line_rates(d, procs)
            .with_columns(pl.col("d").cast(pl.Utf8))
            .filter(pl.col("available") > 0.0)    # out of service at 0: no row of the line in the step
            .group_by("p", "d").agg(least=(pl.col("rate") - pl.col("available")).min(),
                                    most=pl.col("available").max(),
                                    ratio=(pl.col("rate") / pl.col("available")).min())
            .join(line_capacity(d, procs), on=["p", "d"]))


def injection_plan(d: "FlexData") -> "_n_1_injection.InjectionPlan | None":
    """The outages that take power from the network, with the lines whose rows can bind; None without any."""
    return _n_1_injection.plan(d, lambda lines: line_limits(d, lines))


def candidates(d: "FlexData") -> pl.DataFrame:
    """``(p, o, d, c)`` (Utf8 keys): the pairs (line, outage) of ``n_1_pair`` whose rows can bind, without

    * the lines with unlimited capacity (existing inf), and
    * the rows that cannot bind while the flows before the outage are within the capacities C (they are, by maxFlow):
      ``|factor| · max_t C[o] ≤ min_t (r − 1) · C[p]`` for another line, r = the rating after an outage divided by the capacity
      (both of :func:`line_rates`, as in the rows),
      and ``own ≤ min_t r · share`` for the circuits left of the line itself.  Not with a capacity that this solve can
      raise (o: an investment, a life extension) or lower (p: a retirement).

    Where the flow of p after o depends on the lines in whole units that are there, the most that it changes, whatever is built
    (``n_1_switched_pair``), takes the place of |factor| · max_t C[o].
    """
    if not has_pairs(d):
        return pl.DataFrame(schema={"p": pl.Utf8, "o": pl.Utf8, "d": pl.Utf8, "c": pl.Int64})
    pairs = d.n_1_pair.with_columns(pl.col("p").cast(pl.Utf8), pl.col("o").cast(pl.Utf8), pl.col("d").cast(pl.Utf8))
    failing = d.n_1_outage_arc.select(pl.col("o").cast(pl.Utf8), pl.col("p").cast(pl.Utf8)).unique()
    procs = pl.concat([pairs.select("p"), failing.select("p")]).unique()
    if unknown := set(pairs["o"].to_list()) - set(failing["o"].to_list()):
        raise ValueError(f"N-1 security: no flow of what fails in {', '.join(sorted(unknown))}")
    limits = line_limits(d, procs)
    largest = (failing.join(limits, on="p")
               .select("o", "d", largest=pl.when(pl.col("built") | pl.col("extended")).then(float("inf")).otherwise(
                   pl.col("most") * pl.col("mw"))))
    if getattr(d, "n_1_switched_pair", None) is None:
        pairs = pairs.with_columns(changes=pl.lit(None, dtype=pl.Float64))
    else:
        pairs = pairs.join(keys_utf8(d.n_1_switched_pair, ["p", "d"]).rename({"most": "changes"}), on=["p", "o", "d", "c"], how="left")
    return (pairs.join(limits, on=["p", "d"]).join(largest, on=["o", "d"])
            .filter(pl.col("mw").is_finite())
            .filter(~pl.when(pl.col("shrinks")).then(False)
                    .when(pl.col("changes").is_not_null()).then(pl.col("changes") <= (pl.col("least") + ZERO) * pl.col("mw"))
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
            .select(pl.col("p").cast(d.n_1_line_group.schema["p"]), "o", "d", "t").sort("p", "o", "d", "t"))


def _refuse_what_is_not_planned(d) -> None:
    """Raise for two things in the network of a protected line: an AC line of any size (*linear*) that this solve can build from zero, whose row holds the
    angles of its nodes equal and whose rating is 0 until it is built, so that each outage would overload it; and outages that reserve has to
    replace beside lines in whole units that the solve can build or take out of service."""
    arcs = dc_arcs_frame(d)
    if arcs is None:
        return
    arcs = arcs.select(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink"))
    switched = [] if d.dc_line_switched is None else d.dc_line_switched["p"].cast(pl.Utf8).unique().to_list()
    new = line_capacity(d, arcs.select("p")).filter(from_zero() & ~pl.col("p").is_in(switched))["p"].unique().to_list()
    if not new and (not switched or not _n_1_injection.has_outages(d)):
        return
    protected = set(d.n_1_line_group["p"].cast(pl.Utf8).to_list())
    nodes = {str(n) for n in d.node_dc_power_flow["n"].to_list()}
    network = network_of(nodes, arcs.select("source", "sink").rows())
    of_line = {p: network[s] for p, s, _k in arcs.rows()}
    with_n_1 = {of_line[p] for p in protected if p in of_line}
    if refused := sorted(p for p in new if of_line[p] in with_n_1):
        raise FlexToolConfigError(
            "N-1 security (transfer_method dc_power_flow_n_1) with new lines that this solve can build from zero: "
            f"{', '.join(refused)}.  Two ways out: build them in whole units (capacity_integrality_method integer, with virtual_unitsize), which N-1 security can "
            "plan; or leave N-1 security out of the solve that invests (its reduce_network_detail_method n_1) and have it in the dispatch solve "
            "after it.")
    lines = sorted(p for p in switched if of_line[p] in with_n_1)
    there = {of_line[p] for p in lines}
    replaced = d.n_1_injection.select(pl.col("o", "n").cast(pl.Utf8)).unique().sort("o").rows() if lines and _n_1_injection.has_outages(d) else []
    if refused := [o for o, n in replaced if network.get(n) in there]:
        raise FlexToolConfigError(
            "N-1 security (transfer_method dc_power_flow_n_1) cannot yet combine lines that the solve builds, retires or extends in whole units "
            f"({', '.join(lines)}) with outages that reserve has to replace ({', '.join(refused)}) in one network.  Take these outages out of this solve (n_1_outage_method "
            "lines, or list the outages of the group: group__connection, group__unit, group__storage), use capacity_integrality_method linear for lines that exist, or leave N-1 security "
            "out of the solve that invests (its reduce_network_detail_method n_1) and have it in the dispatch solve after it.")


# ---------------------------------------------------------------------------
# Variables


def add_variables(b: "_Build") -> None:
    """Choose the rows (``b.n_1_rows``) and declare the overloads of their lines."""
    d = b.d
    if not has_feature(d) or not b.has_proc:
        return
    _refuse_what_is_not_planned(d)
    rows, b.n_1_injection = rows_to_write(d), injection_plan(d)
    if b.n_1_injection is not None:
        b.n_1_injection_rows = b.n_1_injection.rows().with_columns(
            pl.col(c).cast(rows.schema[c]) for c in ("p", "d", "t"))
        _n_1_injection.add_variables(b)
    injection_rows = b.n_1_injection_rows if b.n_1_injection_rows is not None else rows.clear()
    b.n_1_rows, b.n_1_partition = rows, _partition(d, rows)
    _n_1_switched.add_variables(b)
    if rows.height + injection_rows.height == 0:
        return
    if d.n_1_rows is None:      # a solve with chosen rows says how many it has itself
        size = dict(rows=2 * (_rows_in_the_lp(rows, b.n_1_partition) + injection_rows.height),
                    lines=pl.concat([rows["p"], injection_rows["p"]]).n_unique(),
                    outages=rows["o"].n_unique() + injection_rows["o"].n_unique(), steps=d.dt.height)
        write_log_only("N-1 security of solve {solve}: {lines} lines x {outages} outages x {steps} steps, {rows} rows (two "
                       "directions, without the rows that cannot matter)".format(solve=b.solve_name, **size))
        if size["rows"] > MANY_ROWS:
            run_warnings.note("W-0409", [run_warnings.complete_solve(b.solve_name)], per_run=True, **size)
    if injection_rows.height > 0:
        deployed = b.v_n_1_deployed.frame.height
        write_log_only(f"N-1 security of solve {b.solve_name}: {2 * injection_rows.height} of the rows are of the outages of units, storages, "
                       f"links that leave the network and lines that split it ({injection_rows['o'].n_unique()}), with {deployed} variables for the reserve that replaces "
                       "their power")
    index = pl.concat([rows.select("p", "d", "t"), injection_rows.select("p", "d", "t")]).unique().sort("p", "d", "t")

    # ─── VAR. ─── vq_n_1_overload_forward / vq_n_1_overload_back ─────────────
    # ─────────────────────────────────────────────────────────────────────────
    # vq_n_1_overload_forward[p,d,t], vq_n_1_overload_back[p,d,t] ≥ 0   ∀ (p,o,d,t) ∈ rows_to_write, or in a row of an outage
    #   that takes power from the network (_n_1_injection.InjectionPlan.rows)
    # Flow of line p after the worst outage above its rating after an outage, MW, in the direction of the line
    # and against it.  Any overload means that the network is not N-1 secure.  A line whose every row is averaged
    # over coarse steps has one per coarse step, also when only some of its rows are written (n_1_rows): it is the same
    # overload that the rows left out would have.  A line with a row of the second kind, which are all per solve step, has one per solve step.
    steps = _line_steps(*_rows_of_the_lines(d, rows, b.n_1_partition))
    steps = steps.join(injection_rows.select(pl.col("p").cast(pl.Utf8)).unique(), on="p", how="anti", maintain_order="left")
    b.vq_n_1_overload = tuple(
        _coarse_flows.alias(b, b.m.add_var(name, ("p", "d", "t"), _coarse_flows.domain(b, index, steps), lower=0.0),
                            index, steps)
        for name in ("vq_n_1_overload_forward", "vq_n_1_overload_back"))


def _partition(d: "FlexData", rows: pl.DataFrame) -> "pl.DataFrame | None":
    """The coarse steps ``(p, o, d, b_first, t, w)`` of the rows whose line and failing part are both coarse, the keys in the
    dtypes of *rows*."""
    if rows.height == 0 or not _has_rows(getattr(d, "processCoarse", None)) or not _has_rows(getattr(d, "process_coarse_step", None)):
        return None
    keys = rows.select(pl.col("p").cast(pl.Utf8), pl.col("o").cast(pl.Utf8)).unique()
    failing = d.n_1_outage_arc.select(pl.col("o").cast(pl.Utf8), pl.col("p").cast(pl.Utf8).alias("e")).unique()
    members = pl.concat([keys.with_columns(kind=pl.lit("p"), e=pl.col("p")),
                         keys.join(failing, on="o").select("p", "o", kind=pl.lit("p"), e="e")]).sort("p", "o", "kind", "e")
    steps = coarse_row_partition(d, "n_1_rating", members)
    return steps.with_columns(pl.col(c).cast(rows.schema[c]) for c in ("p", "o", "d", "t")) if steps.height > 0 else None


def _rows_in_the_lp(rows: pl.DataFrame, part: "pl.DataFrame | None") -> int:
    """How many rows of one direction the *rows* are: one for a coarse step of *part* (:func:`_partition`) that they have all steps of."""
    if part is None:
        return rows.height
    steps = _coarse_flows.covered_steps(rows, part)
    return rows.height - steps.height + steps.select("p", "o", "d", "b_first").n_unique()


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
    injection = injection_plan(d)
    of_injection = [] if injection is None else [injection.rows().select("p", "d", "t").unique()]
    order = d.dt.select(pl.col("d", "t").cast(pl.Utf8)).with_row_index("step")
    if d.n_1_rows is not None:
        of_pairs = d.n_1_rows.select(pl.col("p", "d", "t").cast(pl.Utf8)).unique()
    else:
        of_pairs = (order.join(d.n_1_case.select(pl.col("d", "t").cast(pl.Utf8), "c"), on=["d", "t"])
                    .join(candidates(d).select("p", "d", "c").unique(), on=["d", "c"]).select("p", "d", "t"))
    return pl.concat([of_pairs, *of_injection]).unique().join(order, on=["d", "t"]).sort("p", "step").select("p", "d", "t")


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


def coefficient(d, rows: pl.DataFrame, column: str, table: "pl.DataFrame | None" = None, other: tuple[str, ...] = ()) -> Param:
    """The *column* of *table* (default ``n_1_pair``) on the pairs of *rows*: per (p, o, *other*, d), or per (p, o, *other*, d, t) when the lines in
    service change within a period."""
    table = d.n_1_pair if table is None else table
    keys = ("p", "o", *other, "d")
    if int(d.n_1_case["c"].max()) == 0:
        pairs = join_aligned(table, rows.select("p", "o", "d").unique(), on=["p", "o", "d"], how="semi")
        return Param(keys, pairs.select(*keys, pl.col(column).alias("value")))
    cells = join_aligned(join_aligned(rows, d.n_1_case, on=["d", "t"]), table, on=["p", "o", "d", "c"])
    return Param((*keys, "t"), cells.select(*keys, "t", pl.col(column).alias("value")))


def flow_after(b: "_Build", rows: pl.DataFrame, *, injection: bool = False, table: "pl.DataFrame | None" = None) -> dict:
    """The flow of line p after outage o, MW, open dims (p, o, d, t): the terms of the rows' left side.  *injection*: *rows* are those of
    the outages that take power from the network, after which the reserve that replaces it flows as well.  *table*: the columns ``own`` and ``factor``
    of its pairs, default ``n_1_pair``."""
    d = b.d
    lines = join_aligned(dc_arcs_frame(d), rows.select("p").unique(), on="p", how="semi")
    before = Where(net_flow(b, lines), lines) * d.p_unitsize
    if injection:
        return {"flow": Sum(before, over=("source", "sink"))} | _n_1_injection.flow_shift(b)
    return ({"flow": Sum(before * coefficient(d, rows, "own", table), over=("source", "sink"))}
            | flow_lost(b, coefficient(d, rows, "factor", table)) | _n_1_switched.flow_shift(b, rows))


def flow_lost(b: "_Build", factor: Param) -> dict:
    """*factor* ``(p, o, d[, t])`` times the flow of what fails in o before the outage, MW, open dims (p, o, d, t)."""
    d, terms = b.d, {}
    # The flow of what fails, its process and nodes under names of their own.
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


def multiple_of_rows(b: "_Build", rows: pl.DataFrame, table: "pl.DataFrame | None" = None, columns: tuple[str, ...] = ("factor",)) -> "Param | None":
    """What the *rows* ``(p, o, d, t)`` are multiplied by, per (p, o, d): a power of two in the rows in which one of the *columns* of *table* (default
    ``n_1_pair``), a share of the flow of what fails, would be lost although the flow can matter; None when there is no such row.  One number for all cases of the
    period, since a coarse row is the mean of its steps.

    That flow is counted in units of its line or link, so its coefficient is the share times the size of a unit, and the build makes 0 what is below
    ``small_number_threshold``.  A line of many small units can then lose a share that is far more MW than that.  In these rows the coefficient is brought up to the
    threshold; in the others it stands for less than the threshold in MW in all."""
    d = b.d
    table = d.n_1_pair if table is None else table
    size = keys_utf8(frame_of(d.p_unitsize), ["p"]).select("p", size="value")
    failing = d.n_1_outage_arc.select(pl.col("o", "p").cast(pl.Utf8)).unique()
    most = failing.join(most_power(d, failing.select("p").unique()), on="p").join(size, on="p").select("o", "d", "most", "size")
    threshold = b.m.coef_zero_threshold
    lost = keys_utf8(table.select("p", "o", "d", "c", *columns), ["p", "o", "d"]).join(most, on=["o", "d"])
    times = [pl.when((pl.col(c).abs() * pl.col("size") < threshold) & (pl.col(c).abs() * pl.col("most") >= threshold)).then(
        threshold / (pl.col(c).abs() * pl.col("size"))).otherwise(1.0) for c in columns]
    keys = ["p", "o", "d"]
    found = (lost.join(keys_utf8(rows.select(keys).unique(), keys), on=keys, how="semi").with_columns(times=pl.max_horizontal(times)).group_by(keys)
             .agg(value=pl.lit(2.0).pow(pl.col("times").max().log(2.0).ceil())))
    if (found["value"] <= 1.0).all():
        return None
    return Param(tuple(keys), found.select(*(pl.col(c).cast(rows.schema[c]) for c in keys), "value").sort(keys))


def _add_rating_rows(b: "_Build", family: str, rows: pl.DataFrame, after: dict, share: "Param | None", partition: "pl.DataFrame | None",
                     multiple: "Param | None" = None) -> None:
    """The rows ``<family>_forward`` and ``<family>_back``: ± the flow *after* the outage − the overload ≤ *share* (1 without it) · the
    rating of the line after an outage; both sides times *multiple* (:func:`multiple_of_rows`)."""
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
    # all of them or one (large_failure_method): in the row of the line itself the circuits left of it when one fails carry own · f of the line on share of its
    # rating.  With the outage of all, that of one has only this row: the others follow from those of all (preprocess/flex_data/_n_1_security.py).
    # With lines in whole units that the solve can bring into the network or out of it (dc_line_switched) the flow after the outage also has
    #   + Σ_q flow[p,o,q,d] · unit[q,o,d] · v_n_1_switched_flow[q,o,d,t]      (_n_1_switched, n_1_switched_factor, n_1_switched)
    # and the factors are those of the network without the new ones.
    # A row in which the build would lose a factor that matters is written times a power of two (multiple_of_rows).
    # Row rule (coarse steps): n_1_rating_{forward,back}_coarse where the line and what fails are both coarse.
    # ─── EQ. ─── n_1_injection_rating_forward / n_1_injection_rating_back ────
    # ─────────────────────────────────────────────────────────────────────────
    # ± (f[p,d,t] + Σ_n S[p,o,n,d] · unit[o,d] · v_n_1_deployed[o,n,d,t]) − vq_n_1_overload_{forward,back}[p,d,t]
    #   − R[p,d,t] · (invested[p,d] − retired[p,d])  ≤  R[p,d,t] · existing_count[p,d]
    #   ∀ (p,o,d,t): the outages o of a unit, a storage or a link that leaves the network, or of a line with a large_failure_ratio in the steps
    #   where its outage splits the network, and the lines p (of such a line: on the side of u) that their replacement can overload
    #   (_n_1_injection.InjectionPlan.rows);   f, R as above
    #   S[p,o,n,d] = Φ[p,n] − Φ[p,u] for upward, the opposite for downward reserve, in the case of the step;  u = the node of what fails
    #   Φ[p,n] = the share of an injection at node n that flows on p (FlexData.n_1_transfer)
    # The power lost at u comes from the reserve deployed at the nodes n: the flows are those of before it plus the transfer from n to
    # u, and stay within the rating after an outage, or the overload is priced: the same overload as after the outages above.  What is
    # not replaced (the shortfall, a large_failure_ratio below 1) stays unserved at u and changes no flow.  Always per solve step.
    d, lines = b.d, rows.select("p").unique()
    rate = line_rates(d, lines).select(pl.col("p").cast(rows.schema["p"]), "d", "t", value="rate")
    rating = Param(("p", "d", "t"), rate) * d.p_unitsize

    def of_share(term):
        return term if share is None else term * share

    invested, retired = _capacity.process_in_service(b, lines, f"_{family}")
    for name, overload, sense in ((f"{family}_forward", b.vq_n_1_overload[0], 1.0), (f"{family}_back", b.vq_n_1_overload[1], -1.0)):
        lhs = {key: (term if sense > 0 else -term) for key, term in after.items()}
        lhs["overload"] = -overload
        if invested is not None:
            lhs["invest_neg"] = -of_share(invested * rating)
        if retired is not None:
            lhs["divest"] = of_share(retired * rating)
        rhs = {} if b.cap.existing_count_p is None else {"rating": of_share(rating * b.cap.existing_count_p)}
        if multiple is not None:
            lhs, rhs = ({key: term * multiple for key, term in side.items()} for side in (lhs, rhs))
        _coarse_flows.add_row_rule_cstr(b, name, over=rows, sense="<=", lhs_terms=lhs, rhs_terms=rhs, partition=partition)


def add_constraints(b: "_Build") -> None:
    """n_1_rating_{forward,back} over the rows of ``b.n_1_rows``, n_1_injection_rating_{forward,back} over those of ``b.n_1_injection_rows``,
    and the rows of the reserve that replaces the power (:mod:`._n_1_injection`)."""
    _n_1_injection.add_constraints(b)
    _n_1_switched.add_constraints(b)
    if b.vq_n_1_overload is None:
        return

    rows = b.n_1_rows
    if rows.height > 0:
        _add_rating_rows(b, "n_1_rating", rows, flow_after(b, rows), coefficient(b.d, rows, "share"), b.n_1_partition, multiple_of_rows(b, rows))
    if b.n_1_injection_rows is not None and b.n_1_injection_rows.height > 0:
        _add_rating_rows(b, "n_1_injection_rating", b.n_1_injection_rows, flow_after(b, b.n_1_injection_rows, injection=True), None, None)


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
