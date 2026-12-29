"""Where a connection has capacity, or can get it: the one place that goes through every route of capacity in service.

The DC power-flow network (:mod:`._dc_network`), the N-1 factors (:mod:`._n_1_security`) and the choice of the N-1 rows
(``model/_n_1_security``) all read it, so that they agree about a line.  The capacity in service of a process in a period is
(``model/_capacity``)::

    existing (what earlier solves built and retired included; an automatic replacement continues it)
      + invested in this solve
      + extended beyond its end of life in this solve
      − retired in this solve, of the existing capacity or of what the model built

:func:`units_in_service` says of how many units (the circuits of a line, the poles of a link) that capacity is when one of them fails: the one
number for the N-1 factors and for the reserve that a large failure asks for (``model/_failure``).
"""
from __future__ import annotations

import polars as pl

from polar_high import Param

from flextool.engine.input._axis_enums import frame_of, keys_utf8, utf8_select
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.params._cohorts import in_service
from flextool.engine.preprocess.params._lifetime_inputs import _per_entity_param_lf
from flextool.engine.preprocess.params._run_calendar import read_run_calendar

#: Capacity below this [MW] is the rounding of a capacity of 0 (an earlier solve that retired all of it).
NO_CAPACITY = 1e-6
#: No more units than this above 1 are one unit: the rounding of a capacity divided by the size of a unit.
ONE_UNIT = 1.0 + 1e-9
#: With more units than this a tenth of a unit could pass as none: a MIP solver takes a binary of 1e-6 for 0.
TOO_MANY_UNITS = 1e5
_PDT = ["p", "d", "t"]


def _cells(frame: "pl.DataFrame | None", entity: str, flag: str) -> pl.DataFrame:
    """``(p, d, flag)``: the (entity, period) of *frame*, True in the column *flag*."""
    if frame is None:
        return pl.DataFrame(schema={"p": pl.Utf8, "d": pl.Utf8, flag: pl.Boolean})
    return (frame.select(pl.col(entity).cast(pl.Utf8).alias("p"), pl.col("d").cast(pl.Utf8)).unique()
            .with_columns(pl.lit(True).alias(flag)))


def line_capacity(flex_data: FlexData, procs: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, mw, built, extended, shrinks)`` (Utf8 keys): each process of *procs* ``(p)`` in each period of the solve.

    ``mw`` is the existing capacity (0 below :data:`NO_CAPACITY`), ``built`` / ``extended`` whether an investment / a life
    extension of this solve can add to it in the period, ``shrinks`` whether a retirement of this solve can take from it."""
    d = flex_data
    grid = (procs.select(pl.col("p").cast(pl.Utf8)).unique()
            .join(d.dt.select(pl.col("d").cast(pl.Utf8)).unique(), how="cross"))
    size = frame_of(d.p_unitsize).select(pl.col("p").cast(pl.Utf8), pl.col("value").alias("__size"))
    count = frame_of(d.p_process_existing_count)
    if count is None:
        grid = grid.with_columns(mw=pl.lit(0.0))
    else:
        count = count.select(pl.col("p").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), pl.col("value").alias("__n"))
        grid = (grid.join(count, on=["p", "d"], how="left").join(size, on="p", how="left")
                .select("p", "d", mw=(pl.col("__n") * pl.col("__size")).fill_null(0.0)))
    frames = in_service(d)
    retired = pl.concat([_cells(frames.retired_p, "p", "shrinks"), _cells(d.cdd_divest_built, "e", "shrinks")]).unique()
    for part in (_cells(frames.alive, "e", "built"), _cells(d.cdd_extend, "e", "extended"), retired):
        grid = grid.join(part, on=["p", "d"], how="left")
    return grid.with_columns(
        pl.when(pl.col("mw").abs() < NO_CAPACITY).then(0.0).otherwise(pl.col("mw")).alias("mw"),
        *(pl.col(flag).fill_null(False) for flag in ("built", "extended", "shrinks"))).sort("p", "d")


def most_capacity(flex_data: FlexData, procs: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, most)`` (Utf8 keys), MW: the most capacity that each connection of *procs* ``(p)`` can have in each period: the largest
    that any plan of this solve can leave in service there within the connection's own limits, what is retired and built again included
    (``p_flow_upper``; ``max_flow_for_unconstrained_variables`` on top of ``existing`` without a limit)."""
    keys = ["p", "d"]
    size = keys_utf8(frame_of(flex_data.p_unitsize).lazy().select("p", size="value"), ["p"])
    return (keys_utf8(promote_param_to_dt(flex_data.p_flow_upper, flex_data.dt).select(*keys, "value"), keys)
            .join(keys_utf8(procs.lazy().select("p").unique(), ["p"]), on="p", how="semi")
            .group_by(keys).agg(pl.col("value").max()).join(size, on="p", how="left")
            .select(*keys, most=pl.col("value") * pl.col("size")).sort(keys).collect())


def in_network() -> pl.Expr:
    """Over :func:`line_capacity`: the line has capacity in the period, or this solve can give it some."""
    return (pl.col("mw") > 0.0) | pl.col("built") | pl.col("extended")


def from_zero() -> pl.Expr:
    """Over :func:`line_capacity`: only an investment of this solve can give the line capacity in the period (a new line)."""
    return (pl.col("mw") <= 0.0) & pl.col("built") & ~pl.col("extended")


def former_count(flex_data: FlexData, provider, source, procs: set[str]) -> "Param | None":
    """``(p, d)``: the number of units of the connections *procs* in the periods in which only this solve gives them capacity that they had
    before: it extends the life of the line, or builds again what is gone.  The user's ``existing`` of the period, also after the end of its
    lifetime; where that is 0 or missing, of the last period before with a count.  No row for a new connection.  A forecast branch
    period has the count of its period.  None without any."""
    without = (line_capacity(flex_data, pl.DataFrame({"p": sorted(procs)}, schema={"p": pl.Utf8}))
               .filter((pl.col("mw") <= 0.0) & (pl.col("built") | pl.col("extended"))).select("p", "d"))
    if without.height == 0:
        return None
    given = (_per_entity_param_lf(source, "existing").filter(pl.col("value") > 0.0)
             .select(pl.col("e").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), "value", "is_scalar")
             .filter(pl.col("e").is_in(without["p"].unique().to_list())).collect())
    constant = {e: v for e, _d, v, scalar in given.iter_rows() if scalar}
    by_period: dict[str, dict[str, float]] = {}
    for e, d, v, scalar in given.iter_rows():
        if not scalar:
            by_period.setdefault(e, {})[d] = v
    calendar = read_run_calendar(provider)
    order = (sorted(calendar.years, key=calendar.years.get) if calendar is not None
             else flex_data.dt["d"].cast(pl.Utf8).unique(maintain_order=True).to_list())
    branches = utf8_select(flex_data.period_branch_full, ("d", "b"))
    anchor = dict(branches.select("b", "d").iter_rows()) if branches is not None else {}
    rows = []
    for e, d in without.iter_rows():
        own = d if d in order else anchor.get(d, d)
        until = order[:order.index(own) + 1] if own in order else [own]
        counts = by_period.get(e, {})
        count = constant.get(e) or next((counts[x] for x in reversed(until) if x in counts), None)
        if count is not None:
            rows.append((e, d, float(count)))
    return Param(("p", "d"), pl.DataFrame(rows, schema={"p": pl.Utf8, "d": pl.Utf8, "value": pl.Float64}, orient="row")) if rows else None


def units_in_service(d: FlexData, members: pl.DataFrame) -> "pl.LazyFrame | None":
    """``(p, d, t, built, available, value)`` (Utf8 keys) of the *members* ``(p)``, which are of several units::

        built       the units there before this solve decides: the user's ``existing``, plus what earlier solves built, less what they retired
                    and what is past its lifetime (p_process_existing_count).  Of a line or link without any, the units it had
                    (p_connection_former_count, :func:`former_count`)
        available   ``availability`` of the step; of a coarse step its mean
        value       built · available

    max(1, value) units are in service, and one of them fails (at a value up to :data:`ONE_UNIT` all that there is).  None without rows."""
    count = getattr(d, "p_process_existing_count", None)
    if members is None or members.height == 0 or count is None:
        return None
    members = keys_utf8(members.select("p"), ["p"]).unique()

    def on_steps(param: Param, name: str) -> pl.LazyFrame:
        return (keys_utf8(promote_param_to_dt(param, d.dt).select(*_PDT, pl.col("value").alias(name)), _PDT)
                .join(members.lazy(), on="p", how="semi"))

    units = on_steps(count, "built")
    former = getattr(d, "p_connection_former_count", None)
    if former is not None:
        units = (units.join(on_steps(former, "__former"), on=_PDT, how="full", coalesce=True)
                 .with_columns(built=pl.coalesce("__former", "built")).drop("__former"))
    if getattr(d, "p_process_availability", None) is None:
        return units.with_columns(available=pl.lit(1.0), value=pl.col("built"))
    units = (units.join(on_steps(d.p_process_availability, "available"), on=_PDT, how="left")
             .with_columns(pl.col("available").cast(pl.Float64).fill_null(1.0)))
    coarse = getattr(d, "process_coarse_step", None)
    if coarse is not None and coarse.height > 0:
        weights = keys_utf8(coarse.lazy().select(*_PDT, "b_first", "w"), [*_PDT, "b_first"])
        mean = (pl.col("available") * pl.col("w")).sum().over("p", "d", "b_first")
        units = (units.join(weights, on=_PDT, how="left").sort(*_PDT)
                 .with_columns(available=pl.when(pl.col("b_first").is_null()).then(pl.col("available")).otherwise(mean))
                 .drop("b_first", "w"))
    return units.with_columns(value=pl.col("built") * pl.col("available"))


def fewest_units(d: FlexData, procs: set[str]) -> "pl.DataFrame | None":
    """``(p, d, left)`` (Utf8 keys): of the *procs* in whole units (``process_whole_units``) with units that this solve decides on, the fewest that it can
    leave in service: of those that are there what its own limits of retirement (``retire_max_total``, ``retire_max_period`` of all periods together) keep;
    0 where it can retire them all, and where only an extension or an investment of the solve gives it capacity.  None without any."""
    whole = utf8_select(d.process_whole_units, ("p",))
    if whole is None or not procs:
        return None
    there = line_capacity(d, whole.filter(pl.col("p").is_in(sorted(procs)))).filter(
        pl.when(pl.col("mw") > 0.0).then(pl.col("shrinks")).otherwise(pl.col("built") | pl.col("extended")))
    if there.height == 0:
        return None

    def most_retired(param: "Param | None", members: "pl.DataFrame | None") -> pl.DataFrame:
        """``(p, mw)`` of the *members* that have the limit."""
        if param is None or members is None:
            return pl.DataFrame(schema={"p": pl.Utf8, "mw": pl.Float64})
        rows = keys_utf8(param.frame, ["e"]).join(keys_utf8(members.select("e").unique(), ["e"]), on="e", how="semi")
        return rows.group_by(p="e").agg(mw=pl.col("value").sum())

    size = keys_utf8(frame_of(d.p_unitsize), ["p"]).select("p", size="value")
    limits = pl.concat([most_retired(d.e_divest_max_total, d.e_divest_total), most_retired(d.ed_divest_max_period, d.ed_divest_period_set)])
    return (there.join(size, on="p").join(limits.group_by("p").agg(most=pl.col("mw").min()), on="p", how="left")
            .select("p", "d", left=pl.max_horizontal(pl.lit(0.0), pl.col("mw") / pl.col("size") - pl.when(pl.col("most").is_finite()).then(
                (pl.col("most") / pl.col("size") + 1e-9).floor()).otherwise(pl.col("mw") / pl.col("size")))))


def _on_steps(param: "Param | None", procs: pl.DataFrame, d: FlexData, default: float) -> pl.DataFrame:
    """``(p, d, t, value)`` (p Utf8) of *param* over *procs* ``(p)`` × dt, *default* where it has no row."""
    grid = procs.select(pl.col("p").cast(pl.Utf8)).unique().join(d.dt.select("d", "t"), how="cross")
    if param is None:
        return grid.with_columns(value=pl.lit(default))
    rows = promote_param_to_dt(param, d.dt).with_columns(pl.col("p").cast(pl.Utf8)).select("p", "d", "t", "value").collect()
    return grid.join(rows, on=["p", "d", "t"], how="left").with_columns(pl.col("value").cast(pl.Float64).fill_null(default))


def line_rates(d: FlexData, procs: pl.DataFrame, ratio: "Param | None") -> pl.DataFrame:
    """``(p, d, t, available, rate)`` (p Utf8): ``availability`` and ``availability`` · *ratio* (post_outage_rating_ratio), the capacity and
    the rating after an outage per unit of capacity.  Those of a coarse process are the means over its coarse step, in every
    row: its flow is constant over the step, and its capacity holds for that mean (maxFlow_coarse)."""
    out = (_on_steps(d.p_process_availability, procs, d, 1.0)
           .join(_on_steps(ratio, procs, d, 1.0), on=["p", "d", "t"], suffix="_r")
           .select("p", "d", "t", available="value", rate=pl.col("value") * pl.col("value_r")))
    steps = getattr(d, "process_coarse_step", None)
    if steps is None or steps.height == 0:
        return out
    steps = steps.select(*(pl.col(c).cast(pl.Utf8) for c in ("p", "d", "b_first", "t")), pl.col("w").cast(pl.Float64))
    keyed = out.with_columns(__d=pl.col("d").cast(pl.Utf8), __t=pl.col("t").cast(pl.Utf8))
    joined = keyed.join(steps.rename({"d": "__d", "t": "__t"}), on=["p", "__d", "__t"], how="left")
    return joined.with_columns(
        pl.when(pl.col("w").is_null()).then(pl.col(c)).otherwise(
            (pl.col(c) * pl.col("w")).sum().over("p", "__d", "b_first")).alias(c)
        for c in ("available", "rate")).select(out.columns)


__all__ = ["NO_CAPACITY", "ONE_UNIT", "fewest_units", "former_count", "from_zero", "in_network", "line_capacity", "line_rates", "most_capacity", "units_in_service"]
