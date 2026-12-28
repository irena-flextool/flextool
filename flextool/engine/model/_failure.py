"""How much of a plant, a connection or a storage fails at once: one unit of ``virtual_unitsize``.

The large-failure requirement (``_reserve``: ``reserveBalance_{up,down}_n_1_eq`` and its shortfall scale) and the reserve report
(``engine/output/_reserve_report``) count the failure with these rules.  For a failing process f with the flow x = Σ flow · ratio at the
nodes of the group, ``own`` = the reserve it holds itself and X = the largest x of one unit::

    n[f,d,t]  = max(1, availability[f,d,t] · existing_count[f,d])      the units available in the step
    loss      ≥ x / n                                                  the units share the flow equally, and ``own`` too

On the coarse step of a coarse process, whose flow is one mean, ``availability`` is its mean too, as in its capacity rows.
``existing_count`` holds the investments of earlier solves, not those of this one: the plant then fails as the units that it has before
the solve, and a new plant as a whole.  n is 1 without ``virtual_unitsize`` (``process_reserve_failing_unit``), and for processes with integer
units online, which fail whole.

x / n is right when the units available run alike or are full, and too low when one of few units online is full.  Linear units with a
minimum output give a second lower bound: u units online produce at least ``floor · u``, so (:func:`online_minimum`)::

    loss + own of the unit ≥ floor · min(1, M / N) · u        N = the most units that can be online in the solve
                                                              M = the output of a full unit / its floor

It never exceeds x (≥ floor · u) nor X (= floor · M, and u ≤ N).  N counts the units built, whatever their availability, because
``maxOnline`` does.
"""
from __future__ import annotations

import polars as pl
from polar_high import Param

from flextool.engine.input._axis_enums import keys_utf8
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.model._common import _availability_factor, _has_rows

_ARC = ["p", "source", "sink"]
_PDT = ["p", "d", "t"]


def failing_share(d) -> "Param | None":
    """``1 / n[p,d,t]`` (module docstring) of the processes that fail by one unit, only where n > 1; None when there are none."""
    members, count = getattr(d, "process_reserve_failing_unit", None), getattr(d, "p_process_existing_count", None)
    integer = getattr(d, "process_online_integer", None)
    if _has_rows(members) and _has_rows(integer):
        members = keys_utf8(members, ["p"]).join(keys_utf8(integer.select("p"), ["p"]), on="p", how="anti")
    if not _has_rows(members) or count is None:
        return None
    members = keys_utf8(members, ["p"])
    units = keys_utf8(promote_param_to_dt(count, d.dt).select(*_PDT, "value"), _PDT).join(members.lazy(), on="p", how="semi")
    if getattr(d, "p_process_availability", None) is not None:
        available = keys_utf8(_availability_factor(d, members).frame.lazy().select(*_PDT, pl.col("value").alias("__av")), _PDT)
        coarse = getattr(d, "process_coarse_step", None)
        if _has_rows(coarse):
            weights = keys_utf8(coarse.lazy().select(*_PDT, "b_first", "w"), [*_PDT, "b_first"])
            mean = (pl.col("__av") * pl.col("w")).sum().over("p", "d", "b_first")
            available = (available.join(weights, on=_PDT, how="left").sort(*_PDT)
                         .select(*_PDT, pl.when(pl.col("b_first").is_null()).then(pl.col("__av")).otherwise(mean).alias("__av")))
        units = units.join(available, on=_PDT, how="left").with_columns(pl.col("value") * pl.col("__av").fill_null(1.0))
    frame = (units.filter(pl.col("value") > 1.0).select(*_PDT, value=1.0 / pl.col("value"))
             .sort(_PDT).collect())
    return Param(tuple(_PDT), frame) if frame.height > 0 else None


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
    """``c[r,ud,g,p_fail,d,t]``, MW per unit online: ``c · v_online_linear`` is the least that one failing unit loses, its own reserve
    included (module docstring).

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
    which some are outside the group (they can take the whole minimum), for an indirect unit with a delay or a part-load curve
    (``piecewise_linear``), and for a process with a life extension option (its units are not in p_flow_upper).  None without rows."""
    from flextool.engine.model._unit_floors import arc_floor_share, unit_measured_arcs

    linear, minload = getattr(d, "process_online_linear", None), getattr(d, "process_minload", None)
    if share is None or not _has_rows(linear) or not _has_rows(minload) or d.p_min_load is None or fail_arcs.height == 0:
        return None
    shares = keys_utf8(share.frame.lazy().collect(), _PDT)
    online = (keys_utf8(linear.select("p"), ["p"]).unique()
              .join(keys_utf8(minload.select("p"), ["p"]), on="p", how="semi")
              .join(shares, on="p", how="semi")
              .join(keys_utf8(fail_arcs.select(p="p_fail"), ["p"]), on="p", how="semi"))
    if _has_rows(getattr(d, "cd_extend", None)):
        online = online.join(keys_utf8(d.cd_extend.select(p="e"), ["p"]), on="p", how="anti")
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
