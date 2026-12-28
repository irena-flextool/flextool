"""How much of a plant, a connection or a storage fails at once: one unit of ``virtual_unitsize``.

The large-failure requirement (``_reserve``: ``reserveBalance_{up,down}_n_1_eq`` and its shortfall scale) and the reserve report
(``engine/output/_reserve_report``) count the failure with these rules.  For a failing process f with the flow x = Σ flow · ratio at the
nodes of the group, ``own`` = the reserve it holds itself and X = the largest x of one unit::

    n[f,d,t]  = max(1, availability[f,d,t] · existing_count[f,d])      the units available in the step
    loss      ≥ x / n                                                  the units share the flow equally, and ``own`` too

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

    *fail_arcs* ``(p_fail, r, ud, g, n, …)`` are the failing v_flow arcs with *side* (``sink`` for up, ``source`` for down) as n::

        up    c = unitsize · Σ_arcs ratio · floor · λ
        down  c = unitsize · Σ_arcs ratio · (slope · floor · λ + section · min(1, 1/N))     (as ``_reserve._drawn_terms``)
        λ     = min(1, M / N),   M = min(1 / Σ_a floor_a, min_a full_a / floor_a),   N = max_a p_flow_upper_a / full_a

    over the arcs with a floor of their own (``_unit_floors.arc_floor_share``; on a coarse step its least value), full = the largest
    flow of one unit on the arc (``max_share_of_capacity``).  Only where λ > 1/n: elsewhere the bound follows from x / n.  A process
    with a life extension option has none (its units are not in p_flow_upper).  None without rows."""
    from flextool.engine.model._unit_floors import arc_floor_share

    linear, pss = getattr(d, "process_online_linear", None), getattr(d, "process_source_sink", None)
    if share is None or not _has_rows(linear) or not _has_rows(pss) or fail_arcs.height == 0:
        return None
    shares = keys_utf8(share.frame.lazy().collect(), _PDT)
    online = (keys_utf8(linear.select("p"), ["p"]).unique()
              .join(shares, on="p", how="semi")
              .join(keys_utf8(fail_arcs.select(p="p_fail"), ["p"]), on="p", how="semi"))
    if _has_rows(getattr(d, "cd_extend", None)):
        online = online.join(keys_utf8(d.cd_extend.select(p="e"), ["p"]), on="p", how="anti")
    arcs = pss.filter(pl.col("p").cast(pl.Utf8).is_in(online["p"].to_list()))
    floors = arc_floor_share(d, arcs)
    if floors is None:
        return None
    floors = keys_utf8(floors, [*_ARC, "d", "t"]).rename({"value": "__floor"})
    coarse = getattr(d, "process_coarse_step", None)
    if _has_rows(coarse):
        floors = (floors.join(keys_utf8(coarse.select(*_PDT, "b_first"), [*_PDT, "b_first"]), on=_PDT, how="left")
                  .with_columns(pl.col("__floor").min().over(*_ARC, "d", pl.col("b_first").fill_null(pl.col("t")))).drop("b_first"))
    upper = keys_utf8(promote_param_to_dt(d.p_flow_upper, d.dt).select(*_ARC, "d", "t", pl.col("value").alias("__upper")),
                      [*_ARC, "d", "t"]).collect()
    floors = floors.join(upper, on=[*_ARC, "d", "t"], how="inner")
    full = getattr(d, "p_arc_max_cap_coef", None)
    if full is not None:
        floors = floors.join(keys_utf8(full.frame.lazy().select(*_ARC, pl.col("value").alias("__full")), _ARC).collect(), on=_ARC,
                             how="left")
    else:
        floors = floors.with_columns(__full=pl.lit(1.0))
    floors = floors.with_columns(pl.col("__full").fill_null(1.0)).filter(pl.col("__full") > 0.0)
    of_unit = (floors.group_by(_PDT)
               .agg(__m=pl.min_horizontal(1.0 / pl.col("__floor").sum(), (pl.col("__full") / pl.col("__floor")).min()),
                    __n=(pl.col("__upper") / pl.col("__full")).max())
               .with_columns(__scale=pl.min_horizontal(pl.lit(1.0), pl.col("__m") / pl.col("__n")),
                             __one=pl.min_horizontal(pl.lit(1.0), 1.0 / pl.col("__n")))
               .join(shares, on=_PDT, how="inner")
               .filter(pl.col("__scale") > pl.col("value") * (1.0 + 1e-9)))
    if of_unit.height == 0:
        return None
    keys = ["r", "ud", "g", "p_fail", "d", "t"]
    other = "source" if side == "sink" else "sink"
    rows = (keys_utf8(fail_arcs.select("r", "ud", "g", "n", other, p="p_fail"), ["r", "ud", "g", "n", other, "p"])
            .with_columns(pl.col("n").alias(side))
            .join(floors, on=_ARC, how="inner").join(of_unit.select(*_PDT, "__scale", "__one"), on=_PDT, how="inner")
            .join(keys_utf8(ratio.frame.lazy().select("p", "r", "ud", "n", pl.col("value").alias("__ratio")).collect(),
                            ["p", "r", "ud", "n"]), on=["p", "r", "ud", "n"], how="inner")
            .join(keys_utf8(d.p_unitsize.frame.lazy().select("p", pl.col("value").alias("__us")).collect(), ["p"]), on="p"))
    rows = rows.with_columns(__mw=pl.col("__floor") * pl.col("__scale"))
    if side == "source":
        rows = _drawn(d, rows)
    out = (rows.sort("r", "ud", "g", "p", "d", "t", *_ARC[1:])  # fixed summation order
           .group_by("r", "ud", "g", "p", "d", "t", maintain_order=True)
           .agg(value=(pl.col("__mw") * pl.col("__ratio") * pl.col("__us")).sum())
           .filter(pl.col("value") > 0.0))
    if out.height == 0:
        return None
    # The key dtypes of the failing arcs and the steps.
    native = fail_arcs.select("r", "ud", "g", "p_fail").unique(maintain_order=True).join(d.dt.select("d", "t"), how="cross")
    utf = native.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in keys)
    frame = (utf.join(out.rename({"p": "p_fail"}).rename({k: f"__{k}" for k in keys}), on=[f"__{k}" for k in keys], how="inner",
                      maintain_order="left").select(*keys, "value"))
    return Param(tuple(keys), frame)


def _drawn(d, rows: pl.DataFrame) -> pl.DataFrame:
    """*rows* (arcs × steps with ``__mw``, the output per unit online, and ``__one`` = min(1, 1/N)) with ``__mw`` as the input drawn for it
    on the arcs of process_source_sink_eff: × slope, plus the section of a min_load_efficiency unit (a negative one in full)."""
    eff, slope = getattr(d, "process_source_sink_eff", None), getattr(d, "p_slope", None)
    if not _has_rows(eff) or slope is None:
        return rows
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
