"""How much of a plant, a connection or a storage fails at once: one unit of ``virtual_unitsize``.

The large-failure requirement (``_reserve``: ``reserveBalance_{up,down}_n_1_eq`` and its shortfall scale) and the reserve report
(``engine/output/_reserve_report``) count the failure with these rules.  For a failing process f with the flow x = Σ flow · ratio at the
nodes of the group, ``own`` = Σ reserve · reliability that it holds itself for the requirement and X = the largest x + own of one unit::

    n[f,d,t]  = max(1, availability[f,d,t] · existing_count[f,d])      the units available in the step

``existing_count`` holds the investments of earlier solves, not those of this one: the plant then fails as the units that it has before
the solve, and a new plant as a whole.  Nor does it hold what a life extension decided in this solve keeps: such a plant fails as a new one
from the end of its lifetime.  n is 1 without ``virtual_unitsize`` (``process_reserve_failing_unit``): the process fails whole.  So does a line
of an N-1 secure DC power-flow network in the steps where the outage of all its circuits splits the network (:func:`_split_lines`).
On the coarse step of a coarse process, whose flow is one mean, ``availability`` is its mean too, as in its capacity rows.

**The linear rule** (every process but the next)::

    loss + own of the unit ≥ (x + own) / n                             the units share the flow and the reserve equally

It is right when the units available run alike or are full, and too low when one of few units online is full.  It is above X by at most
section · (N − n) / n for a consumer with a min_load_efficiency of which units in maintenance stay online (below).  Units with a continuous
number online and a minimum output give a second lower bound: u units online produce at least ``floor · u``, so (:func:`online_minimum`)::

    loss + own of the unit ≥ floor · min(1, M / N) · u        N = the most units that can be online in the solve
                                                              M = the output of a full unit / its floor

It never exceeds x (≥ floor · u) nor X (= floor · M, and u ≤ N).  N counts the units built, whatever their availability, because
``maxOnline`` does.

**The exact rule** (processes with integer units online, in a solve that does not relax integers) has a binary z, "one unit is full"
(:func:`full_unit`)::

    loss + own of the unit ≥ x + own − (T − X) · z                      T = the most x + own of the units built before the solve
    loss + own of the unit ≥ X · z                                      so it is min(x + own, X)

z = 0: all of the plant's output is one unit's, which holds all of its reserve; z = 1: one unit is full, and the first row asks for no more
than X.  The result is exact for every T that is large enough, also with an n that is no whole number.  T is n · X, but for

* a consumer with a min_load_efficiency: it draws slope · output + section · units online.  ``availability`` limits the output, not the units
  online (a minimum uptime or an earlier solve can keep a unit online that is not available), so x can be above n · X by section · (N − n);
* a link with integer start-ups: a circuit carries one direction, but the rows let both directions run at once: T is n · the sum of both.

More can only come from capacity that the same solve builds: it fails with the unit, the safe side.  No row limits x: the variable for the
loss is free upwards, and the shortfall covers it.  In a solve that relaxes integers z is any number ≥ 0 and T is n · X: the two rows give
z = (x + own) / (n · X), the linear rule.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param

from flextool.engine.input._axis_enums import keys_utf8
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.model._common import _availability_factor, _connection_procs, _has_rows, _var_view

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build

_ARC = ["p", "source", "sink"]
_PDT = ["p", "d", "t"]


def _units(d) -> "pl.LazyFrame | None":
    """``(p, d, t, built, available, value)`` (Utf8 keys) of the processes that fail by one unit: the units built before the solve, the
    ``availability`` (of a coarse step its mean) and value = built · available; None without rows.  Without the cells of :func:`_split_lines`."""
    members, count = getattr(d, "process_reserve_failing_unit", None), getattr(d, "p_process_existing_count", None)
    if not _has_rows(members) or count is None:
        return None
    members = keys_utf8(members, ["p"])
    units = (keys_utf8(promote_param_to_dt(count, d.dt).select(*_PDT, pl.col("value").alias("built")), _PDT)
             .join(members.lazy(), on="p", how="semi"))
    if (whole := _split_lines(d)) is not None:
        units = units.join(whole.lazy(), on=_PDT, how="anti")
    if getattr(d, "p_process_availability", None) is None:
        return units.with_columns(available=pl.lit(1.0), value=pl.col("built"))
    available = keys_utf8(_availability_factor(d, members).frame.lazy().select(*_PDT, pl.col("value").alias("__av")), _PDT)
    coarse = getattr(d, "process_coarse_step", None)
    if _has_rows(coarse):
        weights = keys_utf8(coarse.lazy().select(*_PDT, "b_first", "w"), [*_PDT, "b_first"])
        mean = (pl.col("__av") * pl.col("w")).sum().over("p", "d", "b_first")
        available = (available.join(weights, on=_PDT, how="left").sort(*_PDT)
                     .select(*_PDT, pl.when(pl.col("b_first").is_null()).then(pl.col("__av")).otherwise(mean).alias("__av")))
    return (units.join(available, on=_PDT, how="left").with_columns(available=pl.col("__av").fill_null(1.0)).drop("__av")
            .with_columns(value=pl.col("built") * pl.col("available")))


def _split_lines(d) -> "pl.DataFrame | None":
    """``(p, d, t)`` (Utf8 keys): the lines whose outage splits the network in the step and has to be replaced (``FlexData.n_1_side``): all circuits in
    service fail at once.  Not the links, of which one unit fails.  None without any."""
    if not _has_rows(getattr(d, "n_1_side", None)):
        return None
    lines = d.n_1_injection.join(d.n_1_outage.filter(pl.col("kind").is_in(["line", "circuit", "all_circuits"])), on="o", how="semi").select("o", "p")
    cases = d.n_1_side.select("o", "d", "c").unique().join(lines, on="o").select("p", "d", "c").unique()
    cells = keys_utf8(cases, ["p", "d"]).join(keys_utf8(d.n_1_case, ["d", "t"]), on=["d", "c"]).select(_PDT)
    return cells if cells.height > 0 else None


def _units_available(d) -> "pl.DataFrame | None":
    """``(p, d, t, value)`` (Utf8 keys, sorted): n (module docstring) of the processes that fail by one unit, only where n > 1; None
    without rows."""
    units = _units(d)
    if units is None:
        return None
    out = units.select(*_PDT, "value").filter(pl.col("value") > 1.0 + 1e-9).sort(_PDT).collect()
    return out if out.height > 0 else None


def _integer(d) -> "list[str]":
    """The processes with integer units online, relaxed or not."""
    integer = getattr(d, "process_online_integer", None)
    return integer["p"].cast(pl.Utf8).unique().to_list() if _has_rows(integer) else []


def exact_units(d) -> "list[str]":
    """The processes with the exact rule: integer units online that the solve does not relax."""
    return [] if getattr(d, "relax_integrality", False) else _integer(d)


def failing_share(d, *, of_rows: bool = False) -> "Param | None":
    """``1 / n[p,d,t]`` (module docstring) of the processes with the linear rule, only where n > 1; None when there are none.  *of_rows*:
    without the relaxed integer processes, whose rows give the share through their relaxed binary."""
    units = _units_available(d)
    if units is None:
        return None
    frame = units.filter(~pl.col("p").is_in(_integer(d) if of_rows else exact_units(d))).with_columns(value=1.0 / pl.col("value"))
    return Param(tuple(_PDT), frame) if frame.height > 0 else None


def full_unit(d, fail_g: pl.DataFrame, lfr_g: pl.DataFrame, providers: pl.DataFrame, side: str, ratio: Param) -> "pl.DataFrame | None":
    """``(r, ud, g, p_fail, d, t, full, beside, most, certain)`` of the failing processes with integer units online, where the process can lose
    more than one full unit (keys in the dtypes of *fail_g* and the steps); None without rows.

    ``full`` = X, MW: the most x + own of one unit (module docstring), ``beside`` = T − X: the most of the units beside a full one,
    ``most`` = X + T₁ · (the units that the solve can build), MW: the most that the exact rule asks for (its scale), ``certain``: the data
    alone say that one unit can be full, a lower-limit or fixed profile keeps x at X or more (:func:`_least_output`); never where the solve
    relaxes integers.

    *fail_g* ``(r, ud, g, p_fail)``, *lfr_g* and *providers* ``(p, r, ud, n, g)`` as in ``_reserve._n_1_failing``.  With *side* (``sink`` for
    up, ``source`` for down) the node of the group that the arc's failing flow is at::

        near_a  = unitsize · max(ratio[n], reliability[n]) · full_a       a ∈ N: side of a = n ∈ g
        other_a = unitsize · reliability[n] · full_a                      a ∈ O: other side of a = n ∈ g
        T₁ = Σ_{a ∈ N} near_a + Σ_{a ∈ O} other_a,   T = n · T₁, the part of the inputs × m instead of n
        X  = T₁                                                                             a unit
             max_{a ∈ N with a ratio, at n} (near_a + Σ_{b ∈ N ∪ O, not at n} own_b)         a connection: one circuit carries one direction
             own_b = unitsize · reliability · full_b: what the circuit holds at its other end, where it can stop its flow and turn it
        m  = max(n, N · a),  a = the input drawn at ``availability`` per unit of full-load input, all units online (:func:`_input_units`)

    full_a = the largest flow of one unit at node n of the arc (``max_share_of_capacity``; for an input its draw at full load).  The outputs
    of an indirect unit are together at most 1, its inputs at most the full-load draw (:func:`_full_flows`): both are filled up to that from
    the arc that counts most.  Reserve held by an input that takes more is limited per input only (maxInputFlow_online), so it is not
    filled: the inputs then count reliability · full_a each, and the fill adds what a lost flow counts above it.  reliability counts only
    where the process can hold the reserve (``max_share`` above 0).  A weight of max(ratio, reliability) is never too low; it is too high for
    a unit that could hold reserve but holds none, where reliability > ratio."""
    units = _units(d)
    integer = set(_integer(d)) & set(fail_g["p_fail"].cast(pl.Utf8).to_list())
    if units is None or not integer:
        return None
    units = units.filter(pl.col("p").is_in(sorted(integer))).sort(_PDT).collect()
    relaxed = not exact_units(d)
    units = _input_units(d, units, relaxed)
    if units.height == 0:
        return None
    group = ["r", "ud", "g", "p"]
    failing = keys_utf8(fail_g.rename({"p_fail": "p"}).select(group), group)
    link = ["p", "r", "ud", "n"]

    def weights(links: pl.DataFrame, value: "Param | None", name: str) -> pl.DataFrame:
        out = keys_utf8(links.select(*link, "g"), [*link, "g"]).join(failing, on=group, how="semi")
        if value is None:
            return out.head(0).with_columns(pl.lit(0.0).alias(name))
        return out.join(keys_utf8(value.frame.lazy().select(*link, pl.col("value").alias(name)).collect(), link), on=link, how="inner")

    held = weights(providers, d.p_process_reserve_upDown_node_reliability, "__held")
    share = getattr(d, "p_process_reserve_upDown_node_max_share", None)
    held = held.head(0) if share is None else held.join(
        keys_utf8(share.frame.lazy().filter(pl.col("value") > 0.0).select(link).collect(), link), on=link, how="semi")
    lost = weights(lfr_g, ratio, "__lost")
    near = (lost.join(held, on=[*link, "g"], how="full", coalesce=True)
            .with_columns(pl.col("__lost").fill_null(0.0), pl.col("__held").fill_null(0.0))
            .with_columns(__weight=pl.max_horizontal("__lost", "__held")))
    other = "source" if side == "sink" else "sink"
    arcs = _full_flows(d, units, side)
    parts = [near.join(arcs.filter(pl.col("at") == side), on=["p", "n"], how="inner"),
             held.with_columns(__weight=pl.col("__held"), __lost=pl.lit(0.0)).join(arcs.filter(pl.col("at") == other), on=["p", "n"], how="inner")]
    cells = [*group, "d", "t"]
    # Inputs that can take more to hold reserve: reliability · full each, and the fill of what the lost flow counts above it.
    more = (pl.col("__fill") == "in") & (pl.col("at") == side)
    filled = (pl.concat([p.select(*cells, "n", "__weight", "__held", "__lost", "__full", "__fill", "__part", "__can", *_ARC[1:], "at") for p in parts])
              .with_columns(__each=pl.when(more).then(pl.col("__held") * pl.col("__full")).otherwise(0.0),
                            __rate=pl.when(more).then(pl.col("__weight") - pl.col("__held")).otherwise(pl.col("__weight"))
                            * pl.when(pl.col("__fill") == "").then(pl.col("__full"))
                            .when(pl.col("__part") > 0.0).then(pl.col("__full") / pl.col("__part")).otherwise(0.0))
              .sort(*cells, "__fill", "__rate", *_ARC[1:], "at", descending=[False] * 7 + [True] + [False] * 3)
              .with_columns(__before=pl.col("__part").cum_sum().over(*cells, "__fill") - pl.col("__part"))
              .with_columns(__mw=pl.col("__each") + pl.col("__rate") * pl.when(pl.col("__fill") == "").then(1.0).otherwise(
                  pl.min_horizontal(pl.col("__part"), (1.0 - pl.col("__before")).clip(lower_bound=0.0)))))
    sums = (filled.group_by(cells, maintain_order=True)
            .agg(__sum=pl.col("__mw").sum(), __in=pl.col("__mw").filter(pl.col("at") == "source").sum(), __can=pl.col("__can").max()))
    out = (sums.join(_one_direction(d, filled, cells, side), on=cells, how="left")
           .join(keys_utf8(d.p_unitsize.frame.lazy().select("p", pl.col("value").alias("__us")).collect(), ["p"]), on="p")
           .join(units, on=_PDT, how="inner")
           .with_columns(full=pl.col("__one").fill_null(pl.col("__sum")) * pl.col("__us"),
                         __both=(pl.col("__sum") - pl.col("__one")).fill_null(0.0) * pl.col("__us"))
           .filter((pl.col("full") > 0.0) & ((pl.col("value") > 1.0) | (pl.col("inputs") > 1.0) & (pl.col("__in") > 0.0)))
           .with_columns(beside=(pl.col("value") - 1.0) * pl.col("full")
                         + (pl.lit(0.0) if relaxed else pl.col("value") * pl.col("__both")
                            + (pl.col("inputs") - pl.col("value")) * pl.col("__in") * pl.col("__us")),
                         most=pl.col("full") * (1.0 + (1.0 + pl.col("__both") / pl.col("full"))
                                                * (pl.col("__can") - pl.col("built")).fill_null(0.0).clip(lower_bound=0.0))))
    least = _least_output(d, lost) if side == "sink" and not relaxed else None
    if least is None:
        out = out.with_columns(certain=pl.lit(False))
    else:
        out = (out.join(least, on=cells, how="left")
               .with_columns(certain=(pl.col("__least") >= pl.col("full") * (1.0 - 1e-9)).fill_null(False)))
    if out.height == 0:
        return None
    keys = ["r", "ud", "g", "p_fail", "d", "t"]
    native = fail_g.select(keys[:4]).unique(maintain_order=True).join(d.dt.select("d", "t"), how="cross")
    return (native.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in keys)
            .join(out.rename({"p": "p_fail"}).select(*(pl.col(k).alias(f"__{k}") for k in keys), "full", "beside", "most", "certain"),
                  on=[f"__{k}" for k in keys], how="inner", maintain_order="left")
            .select(*keys, "full", "beside", "most", "certain"))


def _one_direction(d, filled: pl.DataFrame, cells: list[str], side: str) -> pl.DataFrame:
    """``(*cells, __one)``: X per unitsize of the connections of *filled* (:func:`full_unit`), the larger of the two directions of a circuit."""
    conns = _connection_procs(d)
    if not _has_rows(conns):
        return filled.head(0).select(cells).with_columns(__one=pl.lit(0.0))
    rows = filled.join(keys_utf8(conns.select("p"), ["p"]).unique(), on="p", how="semi")
    held = rows.group_by(*cells, "n").agg(__own=(pl.col("__held") * pl.col("__full")).sum())
    one = rows.filter((pl.col("at") == side) & (pl.col("__lost") > 0.0)).select(*cells, "n", "__mw")
    ends = (one.join(held.rename({"n": "__m"}), on=cells, how="left").filter(pl.col("__m") != pl.col("n"))
            .group_by(*cells, "n").agg(pl.col("__own").sum()))
    return (one.join(ends, on=[*cells, "n"], how="left")
            .group_by(cells).agg(__one=(pl.col("__mw") + pl.col("__own").fill_null(0.0)).max()))


def _input_units(d, units: pl.DataFrame, relaxed: bool) -> pl.DataFrame:
    """The rows of *units* (:func:`_units`) where more than one unit is available (value > 1) or its inputs can be more than one full unit's,
    with ``value`` = n and ``inputs`` = m, the most that the inputs of the units built can take in full-load inputs of one unit::

        m = max(n, N · a)
        a = (slope · availability + section) / (slope + section)         a direct unit with a positive section
        a = x(availability) of ``_online._fuel_share``                   an indirect unit: the limit of its inputs (maxFlow)

    With all N units online while availability derates the output, a is above availability.  *relaxed*: m = n."""
    from flextool.engine.model import _online
    from flextool.engine.model._reserve import _with_section

    more = pl.col("value") > 1.0 + 1e-9
    if relaxed:
        return units.filter(more).with_columns(inputs=pl.col("value"))
    keys = {"p": "__p"}
    rows = _with_section(d, units.lazy().rename(keys)).rename({"__p": "p"})
    slope = getattr(d, "p_slope", None)
    rows = (rows.with_columns(__slope=pl.lit(1.0)) if slope is None else
            rows.join(keys_utf8(promote_param_to_dt(slope, d.dt).select(*_PDT, pl.col("value").alias("__slope")), _PDT), on=_PDT, how="left")
            .with_columns(pl.col("__slope").fill_null(1.0)))
    section = pl.col("__sec").fill_null(0.0)
    rows = rows.with_columns(__a=pl.when(section > 0.0).then(
        (pl.col("__slope") * pl.col("available") + section) / (pl.col("__slope") + section)))
    indirect = getattr(d, "process_indirect", None)
    if _has_rows(indirect):
        levels = units.lazy().join(keys_utf8(indirect.lazy().select("p"), ["p"]).unique(), on="p", how="semi")
        drawn = _online._fuel_share(d, levels.select(_p="p", _d="d", _t="t", __y="available"))
        rows = (rows.join(drawn.select(p="_p", d="_d", t="_t", __x="__x"), on=_PDT, how="left")
                .with_columns(__a=pl.coalesce("__x", "__a")))
    # Rounding of a = availability must not show in the rows.
    above = pl.col("__a") > pl.col("available") * (1.0 + 1e-9)
    n = pl.when(more).then(pl.col("value")).otherwise(1.0)
    out = (rows.with_columns(value=n, inputs=pl.when(above).then(pl.max_horizontal(n, pl.col("built") * pl.col("__a"))).otherwise(n))
           .filter((pl.col("value") > 1.0) | (pl.col("inputs") > 1.0 + 1e-9)))
    return out.select(units.columns + ["inputs"]).sort(_PDT).collect()


def _full_flows(d, units: pl.DataFrame, side: str) -> pl.DataFrame:
    """``(p, source, sink, at, n, d, t, __full, __fill, __part, __can)`` of every arc of the processes at the cells ``(p, d, t)`` of *units*, once
    for each end: ``__full`` the largest flow of one unit at the node n of the end *at* (``source`` or ``sink``), per unitsize; ``__can``: the
    units that can be online in the solve (p_flow_upper).  ``__fill``: the flows that one unit fills together, ``__part`` the part of it that
    ``__full`` takes, together at most 1: ``out``, the outputs of an indirect unit (``maxOutputSum_online``); ``in``, its inputs, whose part is
    ``input_share_max`` of the full-load draw (``conversion_indirect``); "" for the others.  The inputs of a unit with a delay (they arrive at
    several steps), several lines of a part-load curve (it can burn more than the curve asks for) or a negative ``conversion_flow_coeff`` are
    not tied to the full-load draw of one step, and count in full each.  The reverse flow of a one-variable connection is an arc of its own."""
    from flextool.engine.model._common import _indirect_sum_arcs
    from flextool.engine.model._reserve import _back_arcs, _with_full_load_draw

    cells = [*_ARC, "d", "t"]
    mine = units.select("p").unique()
    arcs = keys_utf8(d.process_source_sink.select(_ARC), _ARC).join(mine, on="p", how="semi").join(units.select(_PDT), on="p", how="inner")
    out = arcs.with_columns(value=pl.lit(1.0))
    full, inputs, free = (getattr(d, k, None) for k in ("p_arc_max_cap_coef", "p_indirect_input_cap", "process_source_sink_uncapped"))
    for param, keys in ((full, _ARC), (inputs, cells)):
        if param is not None:
            frame = keys_utf8(param.frame.lazy().select(*keys, pl.col("value").alias("__v")).collect(), keys)
            out = out.join(frame, on=keys, how="left").with_columns(value=pl.col("__v").fill_null(pl.col("value"))).drop("__v")
    upper = keys_utf8(promote_param_to_dt(d.p_flow_upper, d.dt).select(*cells, pl.col("value").alias("__v")), cells).collect()
    out = (out.join(upper, on=cells, how="left")
           .with_columns(__can=pl.when(pl.col("value") > 0.0).then(pl.col("__v") / pl.col("value")).otherwise(0.0)))
    if _has_rows(free):
        no_limit = keys_utf8(free.select(_ARC), _ARC).unique()
        out = pl.concat([out.join(no_limit, on=_ARC, how="anti"),
                         out.join(no_limit, on=_ARC, how="semi").with_columns(value=pl.col("__v"), __can=pl.lit(0.0))])
    out = out.drop("__v")

    def among(frame: "pl.DataFrame | None") -> pl.Expr:
        if not _has_rows(frame):
            return pl.lit(False)
        return pl.struct(_ARC).is_in(keys_utf8(frame.select(_ARC), _ARC).select(pl.struct(_ARC)).to_series().implode())

    summed = pl.when(among(_indirect_sum_arcs(d))).then(pl.lit("out")).otherwise(pl.lit(""))
    drawn = _with_full_load_draw(d, out.lazy()).collect().select(out.columns)
    together = _inputs_together(d)
    share = getattr(d, "p_process_source_input_share_max", None)
    part = (pl.DataFrame(schema={"p": pl.Utf8, "source": pl.Utf8, "__part": pl.Float64}) if share is None else
            keys_utf8(share.frame.lazy().select("p", "source", pl.col("value").alias("__part")).collect(), ["p", "source"]))
    ends = [out.with_columns(at=pl.lit("sink"), n=pl.col("sink"), __fill=summed, __part=pl.col("value")),
            drawn.join(part, on=["p", "source"], how="left")
            .with_columns(at=pl.lit("source"), n=pl.col("source"), __fill=pl.when(among(together)).then(pl.lit("in")).otherwise(pl.lit("")),
                          __part=pl.col("__part").fill_null(1.0))]
    ends[1] = ends[1].select(ends[0].columns)
    back = _back_arcs(d)
    if back is not None:
        reverse = out.join(keys_utf8(back.select(_ARC), _ARC), on=_ARC, how="semi")
        ends += [reverse.with_columns(at=pl.lit(at), n=pl.col(node), __fill=pl.lit(""), __part=pl.lit(1.0))
                 for at, node in (("sink", "source"), ("source", "sink"))]
    return pl.concat(ends).rename({"value": "__full"})


def _inputs_together(d) -> "pl.DataFrame | None":
    """``(p, source, sink)`` (Utf8 keys): the inputs that one unit fills together (:func:`_full_flows`)."""
    indirect, flows = getattr(d, "process_indirect", None), getattr(d, "process_input_flows", None)
    if not _has_rows(indirect) or not _has_rows(flows):
        return None
    out = keys_utf8(flows.select(_ARC), _ARC).join(keys_utf8(indirect.select("p"), ["p"]), on="p", how="semi")
    for left_out in ("process_piecewise", "process_delayed"):
        if _has_rows(getattr(d, left_out, None)):
            out = out.join(keys_utf8(getattr(d, left_out).select("p"), ["p"]), on="p", how="anti")
    coeff = getattr(d, "p_process_source_conversion_flow_coeff", None)
    if coeff is None:
        return out
    signs = keys_utf8(coeff.frame.lazy().select("p", "source", "value").collect(), ["p", "source"])
    return (out.join(signs.filter(pl.col("value") < 0.0).select("p"), on="p", how="anti")
            .join(signs.filter(pl.col("value") == 0.0), on=["p", "source"], how="anti"))


def _least_output(d, lost: pl.DataFrame) -> "pl.DataFrame | None":
    """``(r, ud, g, p, d, t, __least)``, MW: the x that a lower-limit or fixed profile asks of the outputs of a unit, over its failing nodes *lost*
    ``(p, r, ud, n, g, __lost)``: Σ ratio · profile · availability · existing capacity.  Only fine units that the solve cannot retire and
    that no fee lets below their profile; None without any."""
    limits = [f.select(*_ARC, "f") for f in (getattr(d, "process_profile_lower", None), getattr(d, "process_profile_fixed", None))
              if _has_rows(f) and "f" in f.columns]
    units, profile, count = getattr(d, "process_unit", None), getattr(d, "p_profile_value", None), getattr(d, "p_process_existing_count", None)
    if not limits or not _has_rows(units) or profile is None or count is None:
        return None
    keys = [*_ARC, "f"]
    arcs = pl.concat([keys_utf8(f, keys) for f in limits]).join(keys_utf8(units.select("p"), ["p"]), on="p", how="semi")
    for frame, name in (("pd_divest_set", "p"), ("cohort_divest_built", "e"), ("processCoarse", "p"), ("p_process_profile_fee_below", "p")):
        rows = getattr(d, frame, None)
        rows = rows.frame.lazy().collect() if isinstance(rows, Param) else rows
        if _has_rows(rows):
            arcs = arcs.join(keys_utf8(rows.select(p=name), ["p"]), on="p", how="anti")
    arcs = arcs.with_columns(n=pl.col("sink")).join(lost, on=["p", "n"], how="inner")
    if arcs.height == 0:
        return None
    member = arcs.select("p").unique()
    rows = (arcs.join(keys_utf8(profile.frame.lazy().select("f", "d", "t", pl.col("value").alias("__profile")).collect(), ["f", "d", "t"]),
                      on="f", how="inner")
            .join(keys_utf8(promote_param_to_dt(count, d.dt).select(*_PDT, pl.col("value").alias("__count")), _PDT).collect(), on=_PDT, how="inner")
            .join(keys_utf8(d.p_unitsize.frame.lazy().select("p", pl.col("value").alias("__us")).collect(), ["p"]), on="p", how="inner"))
    available = pl.lit(1.0)
    if getattr(d, "p_process_availability", None) is not None:
        rows = rows.join(keys_utf8(_availability_factor(d, member).frame.lazy().select(*_PDT, pl.col("value").alias("__av")), _PDT).collect(),
                         on=_PDT, how="left")
        available = pl.col("__av").fill_null(1.0)
    cell = ["r", "ud", "g", *_PDT]
    return (rows.with_columns(__mw=pl.col("__lost") * pl.col("__profile") * available * pl.col("__count") * pl.col("__us"))
            .group_by(*cell, *_ARC[1:]).agg(pl.col("__mw").max())
            .sort(*cell, *_ARC[1:]).group_by(cell, maintain_order=True).agg(__least=pl.col("__mw").sum()))


def full_unit_terms(b: "_Build", full: "pl.DataFrame | None") -> "tuple[dict, dict]":
    """The terms ``{"lhs": …, "rhs": …}`` of the cells *full* (:func:`full_unit`) in the rows reserve_failure_share, (T − X) · z on
    the left, and reserve_failure_full, −X · z on the left; the constant on the right where z is certain to be 1."""
    keys = ("r", "ud", "g", "p_fail", "d", "t")
    out: tuple[dict, dict] = ({}, {})
    if full is None:
        return out
    z = None if b.v_full_unit_fails is None else _var_view(b.v_full_unit_fails, "", {"p": "p_fail"}, to_axis=True)
    for terms, value in zip(out, (pl.col("beside"), -pl.col("full"))):
        coef = {certain: full.filter(pl.col("certain") == certain).select(*keys, value=value) for certain in (False, True)}
        if z is not None and coef[False].height > 0:
            terms["lhs"] = {"full_unit": z * Param(keys, coef[False])}
        terms["rhs"] = ({"full_unit_certain": Param(keys, coef[True].with_columns(-pl.col("value")))} if coef[True].height > 0
                        else {"zero": 0.0})
    return out


def share_of(share: "Param | None", failing: pl.DataFrame, dt: pl.DataFrame) -> "Param | None":
    """*share* on every step *dt* of the processes ``p_fail`` of *failing*, 1 where a process fails whole, in their dtypes with the
    dims ``(p_fail, d, t)``; None when all of them always do."""
    if share is None:
        return None
    rows = failing.select("p_fail").unique(maintain_order=True).join(dt.select("d", "t"), how="cross")
    utf = rows.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in ("p_fail", "d", "t"))
    out = utf.join(share.frame.lazy().collect().rename({"p": "__p_fail", "d": "__d", "t": "__t"}), on=["__p_fail", "__d", "__t"],
                   how="left", maintain_order="left").select(*rows.columns, "value")
    if out["value"].null_count() == out.height:
        return None
    return Param(("p_fail", "d", "t"), out.with_columns(pl.col("value").fill_null(1.0)))


def online_minimum(d, share: "Param | None", fail_arcs: pl.DataFrame, side: str, ratio: Param) -> "Param | None":
    """``c[r,ud,g,p_fail,d,t]``, MW per unit online: ``c · v_online`` is the least that one failing unit loses, its own reserve included, for
    the processes of *share* with units online: linear ones, and integer ones that the solve relaxes (module docstring).

    *fail_arcs* ``(p_fail, r, ud, g, n, …)`` are the failing v_flow arcs with *side* (``sink`` for up, ``source`` for down) as n.  A = the
    arcs of the unit's output (``_unit_floors.unit_measured_arcs``), F_a = the floor of arc a per unit online (``arc_floor_share``: min_load
    of the only arc, min_load · min_share_of_min_load of one of several), m = min_load, the floor of all of A together::

        up    c = unitsize · Σ_{a failing} ratio_a · F_a · λ(Σ F)
              c = unitsize · (Σ_a ratio_a · F_a + min_a ratio_a · (m − Σ_a F_a)) · λ(m)         every arc of A failing; the larger c counts
        down  c = unitsize · Σ_a ratio_a · (slope · F_a · λ(Σ F) + σ)                           a direct unit
              c = unitsize · min_s (ratio_s / conv_s) · (slope · w · λ(m) + σ)                  an indirect unit, every input s failing
        λ(y)  = min(1, min(1 / y, min_a full_a / F_a) / N),   N = max_a p_flow_upper_a / full_a
        σ     = section · min(1, 1/N)     (as ``_reserve._drawn_terms``; a negative section in full)
        w     = Σ_a conv_a · F_a + min_a conv_a · (m − Σ_a F_a),  conv = conversion_flow_coeff

    full = the largest flow of one unit on the arc (``max_share_of_capacity``); on a coarse step the floors have their least value.  Only
    where λ > 1/n: elsewhere the bound follows from x / n.  No bound for several outputs without floors of their own, or inputs, of
    which some are outside the group (they can take the whole minimum), and for an indirect unit with a delay or a part-load curve
    (``piecewise_linear``).  None without rows."""
    from flextool.engine.model._unit_floors import arc_floor_share, unit_measured_arcs

    minload = getattr(d, "process_minload", None)
    classes = [f.select("p") for f in (getattr(d, "process_online_linear", None), getattr(d, "process_online_integer", None)) if _has_rows(f)]
    if share is None or not classes or not _has_rows(minload) or d.p_min_load is None or fail_arcs.height == 0:
        return None
    shares = keys_utf8(share.frame.lazy().collect(), _PDT)
    online = (pl.concat([keys_utf8(f, ["p"]) for f in classes]).unique()
              .join(keys_utf8(minload.select("p"), ["p"]), on="p", how="semi")
              .join(shares, on="p", how="semi")
              .join(keys_utf8(fail_arcs.select(p="p_fail"), ["p"]), on="p", how="semi"))
    measured = unit_measured_arcs(d) if online.height > 0 else None
    if measured is None:
        return None
    measured = measured.filter(pl.col("p").cast(pl.Utf8).is_in(online["p"].to_list()))
    arcs = _floors(d, measured, arc_floor_share(d, measured))
    if arcs.height == 0:
        return None
    of_unit = (arcs.group_by(_PDT)
               .agg(__m=pl.col("__m").first(), __sum=pl.col("__floor").sum(), __arcs=pl.len(),
                    __cap=(pl.col("__full") / pl.col("__floor")).filter(pl.col("__floor") > 0.0).min(),
                    __n=(pl.col("__upper") / pl.col("__full")).max())
               .join(shares.rename({"value": "__share"}), on=_PDT, how="inner"))
    # min_horizontal skips the null of a unit without a floor on an arc of its own.
    scale = {name: pl.min_horizontal(pl.lit(1.0), pl.min_horizontal(1.0 / pl.col(y), pl.col("__cap")) / pl.col("__n"))
             for name, y in (("__own", "__sum"), ("__all", "__m"))}
    of_unit = of_unit.with_columns(__one=pl.min_horizontal(pl.lit(1.0), 1.0 / pl.col("__n")),
                                   **{name: pl.when(value > pl.col("__share") * (1.0 + 1e-9)).then(value).otherwise(0.0)
                                      for name, value in scale.items()})
    other = "source" if side == "sink" else "sink"
    failing = (keys_utf8(fail_arcs.select("r", "ud", "g", "n", other, p="p_fail"), ["r", "ud", "g", "n", other, "p"])
               .with_columns(pl.col("n").alias(side))
               .join(keys_utf8(ratio.frame.lazy().select("p", "r", "ud", "n", pl.col("value").alias("__ratio")).collect(),
                               ["p", "r", "ud", "n"]), on=["p", "r", "ud", "n"], how="inner"))
    row = ["r", "ud", "g", *_PDT]
    rows = (failing.join(arcs, on=_ARC, how="inner").join(of_unit.drop("__m"), on=_PDT, how="inner")
            .with_columns(__mw=pl.col("__floor") * pl.col("__own")))
    if side == "source":
        rows = _drawn(d, rows.filter(pl.col("__own") > 0.0))
    own = (rows.sort(*row, *_ARC[1:])  # fixed summation order
           .group_by(row, maintain_order=True)
           .agg(value=(pl.col("__mw") * pl.col("__ratio")).sum()))
    if side == "sink":
        # Every output of the unit fails: the rest of min_load is lost too, at the smallest ratio.
        rest = pl.col("__m").first() - pl.col("__sum").first()
        together = (rows.sort(*row, *_ARC[1:]).group_by(row, maintain_order=True)
                    .agg(value=((pl.col("__floor") * pl.col("__ratio")).sum() + pl.col("__ratio").min() * rest.clip(lower_bound=0.0))
                         * pl.col("__all").first(), __every=pl.len() == pl.col("__arcs").first())
                    .filter(pl.col("__every")).drop("__every"))
    else:
        together = _drawn_together(d, failing, arcs, of_unit)
    out = (pl.concat([own, together.select(own.columns)]).group_by(row).agg(pl.col("value").max())
           .join(keys_utf8(d.p_unitsize.frame.lazy().select("p", pl.col("value").alias("__us")).collect(), ["p"]), on="p")
           .with_columns(pl.col("value") * pl.col("__us"))
           .filter(pl.col("value") > 0.0))
    if out.height == 0:
        return None
    # The key dtypes of the failing arcs and the steps.
    keys = ["r", "ud", "g", "p_fail", "d", "t"]
    native = fail_arcs.select("r", "ud", "g", "p_fail").unique(maintain_order=True).join(d.dt.select("d", "t"), how="cross")
    utf = native.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in keys)
    frame = (utf.join(out.rename({"p": "p_fail"}).rename({k: f"__{k}" for k in keys}), on=[f"__{k}" for k in keys], how="inner",
                      maintain_order="left").select(*keys, "value"))
    return Param(tuple(keys), frame)


def _floors(d, measured: pl.DataFrame, own: "pl.DataFrame | None") -> pl.DataFrame:
    """The output arcs *measured* of units with a min_load × the steps where it is above 0 (Utf8 keys): ``__m`` the min_load, ``__floor``
    the floor of the arc itself (*own*, ``arc_floor_share``; 0 without one), both at their least over a coarse step, ``__upper`` =
    p_flow_upper and ``__full``, the largest flow of one unit; no arc that cannot flow."""
    minimum = keys_utf8(promote_param_to_dt(d.p_min_load, d.dt).select(*_PDT, pl.col("value").alias("__m")), _PDT).collect()
    out = keys_utf8(measured.select(_ARC), _ARC).join(minimum, on="p", how="inner").filter(pl.col("__m") > 0.0)
    if own is None:
        out = out.with_columns(__floor=pl.lit(0.0))
    else:
        out = (out.join(keys_utf8(own, [*_ARC, "d", "t"]).rename({"value": "__floor"}), on=[*_ARC, "d", "t"], how="left")
               .with_columns(pl.col("__floor").fill_null(0.0)))
    coarse = getattr(d, "process_coarse_step", None)
    if _has_rows(coarse):
        step = [*_ARC, "d", pl.col("b_first").fill_null(pl.col("t"))]
        out = (out.join(keys_utf8(coarse.select(*_PDT, "b_first"), [*_PDT, "b_first"]), on=_PDT, how="left")
               .with_columns(pl.col("__floor").min().over(step), pl.col("__m").min().over(step)).drop("b_first"))
    upper = keys_utf8(promote_param_to_dt(d.p_flow_upper, d.dt).select(*_ARC, "d", "t", pl.col("value").alias("__upper")),
                      [*_ARC, "d", "t"]).collect()
    out = out.join(upper, on=[*_ARC, "d", "t"], how="inner")
    full = getattr(d, "p_arc_max_cap_coef", None)
    if full is None:
        return out.with_columns(__full=pl.lit(1.0))
    out = out.join(keys_utf8(full.frame.lazy().select(*_ARC, pl.col("value").alias("__full")), _ARC).collect(), on=_ARC, how="left")
    return out.with_columns(pl.col("__full").fill_null(1.0)).filter(pl.col("__full") > 0.0)


def _drawn_together(d, failing: pl.DataFrame, arcs: pl.DataFrame, of_unit: pl.DataFrame) -> pl.DataFrame:
    """``(r, ud, g, p, d, t, value)``: the least input of one indirect unit of which every input fails, per unitsize and unit online
    (:func:`online_minimum`, down).  *failing*: its failing input arcs with ``__ratio``; *arcs*, *of_unit*: its outputs and their sums."""
    row = ["r", "ud", "g", *_PDT]
    empty = pl.DataFrame(schema={**{k: pl.Utf8 for k in row}, "value": pl.Float64})
    indirect, flows = getattr(d, "process_indirect", None), getattr(d, "process_input_flows", None)
    if not _has_rows(indirect) or not _has_rows(flows):
        return empty
    units = keys_utf8(indirect.select("p"), ["p"]).unique()
    for left_out in ("process_piecewise", "process_delayed"):
        if _has_rows(getattr(d, left_out, None)):
            units = units.join(keys_utf8(getattr(d, left_out).select("p"), ["p"]), on="p", how="anti")

    def conversion(side: str) -> pl.DataFrame:
        coeff = getattr(d, f"p_process_{side}_conversion_flow_coeff", None)
        if coeff is None:
            return pl.DataFrame(schema={"p": pl.Utf8, side: pl.Utf8, "__conv": pl.Float64})
        return keys_utf8(coeff.frame.lazy().select("p", side, pl.col("value").alias("__conv")).collect(), ["p", side])

    inputs = (keys_utf8(flows.select(_ARC), _ARC).join(units, on="p", how="semi")
              .join(conversion("source"), on=["p", "source"], how="left").with_columns(pl.col("__conv").fill_null(1.0)))
    group = ["r", "ud", "g", "p"]
    lost = (failing.join(inputs, on=_ARC, how="inner")
            .group_by(group).agg(__len=pl.len(), __lost=(pl.col("__ratio") / pl.col("__conv")).min(), __least=pl.col("__conv").min())
            .join(inputs.group_by("p").agg(__inputs=pl.len()), on="p")
            .filter((pl.col("__len") == pl.col("__inputs")) & (pl.col("__least") > 0.0)).select(*group, "__lost"))
    if lost.height == 0:
        return empty
    rest = pl.col("__m").first() - pl.col("__floor").sum()
    weighted = (arcs.join(lost, on="p", how="semi").join(conversion("sink"), on=["p", "sink"], how="left")
                .with_columns(pl.col("__conv").fill_null(1.0)).sort(*_PDT, "sink")
                .group_by(_PDT, maintain_order=True)
                .agg(__w=(pl.col("__conv") * pl.col("__floor")).sum() + pl.col("__conv").min() * rest.clip(lower_bound=0.0))
                .join(of_unit.filter(pl.col("__all") > 0.0).select(*_PDT, "__all", "__one"), on=_PDT, how="inner"))
    rows = (lost.join(weighted, on="p", how="inner")
            .with_columns(__mw=pl.col("__w") * pl.col("__all"), source=pl.col("p"), sink=pl.col("p")))
    return _drawn(d, rows, every=True).select(*row, value=pl.col("__mw") * pl.col("__lost"))


def _drawn(d, rows: pl.DataFrame, *, every: bool = False) -> pl.DataFrame:
    """*rows* (arcs × steps with ``__mw``, the output per unit online, and ``__one`` = min(1, 1/N)) with ``__mw`` as the input drawn for it
    on the arcs of process_source_sink_eff (*every* row): × slope, plus the section of a min_load_efficiency unit (a negative one in
    full)."""
    eff, slope = getattr(d, "process_source_sink_eff", None), getattr(d, "p_slope", None)
    if slope is None or not (every or _has_rows(eff)):
        return rows
    if every:
        rows = rows.with_columns(__eff=pl.lit(True))
    else:
        rows = rows.join(keys_utf8(eff.select(_ARC), _ARC).unique().with_columns(__eff=pl.lit(True)), on=_ARC, how="left")
    columns = [(slope, "__slope", None)]
    section, with_section = getattr(d, "p_section", None), getattr(d, "process_min_load_eff", None)
    if section is not None and _has_rows(with_section):
        columns.append((section, "__section", keys_utf8(with_section.select("p"), ["p"]).unique()))
    for param, name, members in columns:
        values = keys_utf8(promote_param_to_dt(param, d.dt).select(*_PDT, pl.col("value").alias(name)), _PDT).collect()
        rows = rows.join(values if members is None else values.join(members, on="p", how="semi"), on=_PDT, how="left")
    if "__section" not in rows.columns:
        rows = rows.with_columns(__section=pl.lit(0.0))
    extra = pl.col("__section").fill_null(0.0)
    drawn = pl.col("__mw") * pl.col("__slope") + pl.when(extra > 0.0).then(extra * pl.col("__one")).otherwise(extra)
    return rows.with_columns(__mw=pl.when(pl.col("__eff").fill_null(False)).then(drawn).otherwise(pl.col("__mw")))
