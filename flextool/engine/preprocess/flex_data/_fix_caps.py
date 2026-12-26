"""Fixes of a market design yield to the data of the stage that reads them (``specs/market_simulation/design.md``
§4 rules 1–2, ``m2a/spec.md``).

A roll of a market stage holds the fixes of the earlier planning rolls of its design (``p_fix_flow`` MW,
``p_fix_online`` units; ``solve._fix_ledger``).  Its own data (availability, a profile, the units an outage leaves)
may not meet them.  On the roll's loaded data, after its ``reduce_unit_detail_method`` and its coarse process
frames, and next to :func:`flex_data._load_ramp_online.carried_obligations_yield_to_outages` (W-0592):

1. :func:`market_fixes_yield_to_stage_data` lowers each fix, per entity and step, to what the roll's data allow,
   keeping its sign (never raising it), in one pass whose result is consistent:

   * *flow caps* — |F| ≤ the arc's ``maxFlow`` RHS (existing × capacity coefficient × availability; the same bound
     on the reverse of a 2-way 1-variable arc); F > 0 ≤ an ``upper_limit`` / ``fixed`` profile ×
     availability × existing, and F < 0 (the reverse flow of such an arc) ≥ a ``lower_limit`` / ``fixed`` one, 0 where the
     limit has the other sign; the fixed outputs of an indirect unit ≤ its ``maxOutputSum`` (scaled down together).
     A flow fix below a ``lower_limit`` or ``fixed`` profile, or above a negative ``upper_limit`` or ``fixed`` one (a
     connection with one signed flow), is released there (the stage decides it): it could only be met by raising it;
   * *online caps* — ≤ the units built and ≤ the units the derated capacity holds at min load
     (``params._mintime.online_limit_cells``, the W-0592 limit); whole units for an integer unit unless the solve
     relaxes integers (the fix is the rounded mean, as ``online_fix_eq_integer`` holds it);
   * *min load* — where every arc of a unit's output measure A_p is flow-fixed, its units online
     n′ = min(n, Σ_{A_p} F / (min_load · unitsize)) (whole units: floor), n the online fix or, when online is free,
     the most units the stage allows; an online fix is lowered to n′; then the fixed flows of A_p ≤ what n′ units
     hold (capacity coefficient · n′ per arc, κ · n′ on an indirect unit's sum, κ as in ``online_limit_cells``).
     So Σ F ≥ min_load · n′ and F ≤ κ · n′: ``minFlow_minload`` and ``maxFlow_online`` both hold.  An indirect
     unit's inputs are not fixed: they follow the lowered outputs and units online through its conversion.

   * *reserve caps* — a reserve award ≤ the reserve capability ``max_share · c · existing_count · availability ·
     unitsize`` (``reserve_process_*`` with availability; c the input-side capacity factor; no ``max_share``: 0).
     Its coupling with the flow and online of the same unit is left to the slack of ``reserve_fix_eq``.

   A coarse process is judged on the Δt-weighted means of its limits over each coarse step (its rows are).  The
   lowered cells are noted (W-0599) and returned, so the fix ledger keeps the lowered value (one-way).
2. :func:`market_min_time_rows_between_fixes` leaves out the minimum up / down time rows whose start-ups or
   shut-downs follow from fixed values only (the fixing stage respected them; a lowered value may not).  The ramp
   rows between two fixed flows are left out where they are built (``model.core._ramp``).

After the min load coupling :func:`flex_data._fix_storage.storage_forward_check` follows each storage's level
forward from the realized start (design §4 rule 3): a discharge (charge) that would take it below its minimum (above
its maximum) is lowered, or, where flows at the storage are free or several fixed arcs could be lowered, the fixes of
the storage's processes are released for the rest of their window; the min load coupling then runs again on the
lowered flows.  The per-output floor of a multi-output unit (``min_share_of_min_load``) is part of the min load
coupling: n′ ≤ F_k / (min_load · min_share_of_min_load_k · unitsize) on each fixed output k.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param

from flextool.engine.input._axis_enums import frame_of, keys_utf8

if TYPE_CHECKING:
    from flextool.engine.preprocess.flex_data._container import FlexData

#: Relative tolerance of a comparison with a limit (the fixes are means of solver values).
_TOL = 1e-6
_ARC = ["p", "source", "sink"]
_FLOW = [*_ARC, "d", "t"]
_ONLINE = ["p", "d", "t"]
_RESERVE = ["p", "r", "ud", "n", "d", "t"]


def _set(frame: "pl.DataFrame | None") -> "pl.DataFrame | None":
    return None if frame is None or frame.height == 0 else frame.select(pl.col("p").cast(pl.Utf8)).unique()


def _over(value: str, cap: str) -> pl.Expr:
    return pl.col(value) > pl.col(cap) + _TOL * pl.max_horizontal(pl.lit(1.0), pl.col(cap).abs())


def _coarse_mean(cells: pl.DataFrame, keys: list[str], fd: "FlexData") -> pl.DataFrame:
    """*cells* ``(keys…, d, t, cap)`` (Utf8) with the ``cap`` of each coarse process's fine steps replaced by its
    w-weighted mean over the coarse step (``process_coarse_step`` ``(p, d, b_first, t, w)``)."""
    coarse = getattr(fd, "process_coarse_step", None)
    if coarse is None or coarse.height == 0 or cells.height == 0:
        return cells
    steps = keys_utf8(coarse.select("p", "d", "b_first", "t", pl.col("w").cast(pl.Float64)))
    with_b = cells.join(steps, on=["p", "d", "t"], how="left")
    mean = (with_b.filter(pl.col("b_first").is_not_null())
            .group_by(*keys, "d", "b_first")
            .agg(((pl.col("cap") * pl.col("w")).sum() / pl.col("w").sum()).alias("__mean")))
    return (with_b.join(mean, on=[*keys, "d", "b_first"], how="left")
            .select(*keys, "d", "t", pl.coalesce("__mean", "cap").alias("cap")))


def _at_fine_steps(cells: pl.DataFrame, fd: "FlexData") -> pl.DataFrame:
    """*cells* ``(p, d, t, cap)`` whose coarse processes have a row only at the first fine step of each coarse step
    (``params._mintime.online_limit_cells``), with that row on every fine step of the coarse step."""
    coarse = getattr(fd, "process_coarse_step", None)
    if coarse is None or coarse.height == 0:
        return cells
    steps = keys_utf8(coarse.select("p", "d", "b_first", "t"))
    coarse_p = steps.select("p").unique()
    spread = (cells.join(coarse_p, on="p", how="semi").rename({"t": "b_first"})
              .join(steps, on=["p", "d", "b_first"], how="inner").select(cells.columns))
    return pl.concat([cells.join(coarse_p, on="p", how="anti"), spread])


def _per_unit(fd: "FlexData") -> pl.DataFrame:
    return keys_utf8(fd.p_unitsize.frame.select("p", pl.col("value").cast(pl.Float64).alias("us")))


def _dt_frame(param: "Param | None", fd: "FlexData", name: str) -> "pl.DataFrame | None":
    """*param* on the solve's ``(d, t)`` (``promote_param_to_dt``), Utf8 keys, its value as *name*."""
    from flextool.engine.input._param_shapes import promote_param_to_dt

    if param is None or param.frame.height == 0:
        return None
    keys = [k for k in param.dims if k not in ("d", "t")]
    return keys_utf8(promote_param_to_dt(param, fd.dt).select(*keys, "d", "t", pl.col("value").cast(pl.Float64).alias(name))
                 .collect())


def _availability(fd: "FlexData", procs: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, t, av)`` of *procs* ``(p,)``, 1 where not authored."""
    from flextool.engine.model._common import _availability_factor

    base = procs.join(keys_utf8(fd.dt.select("d", "t")).unique(), how="cross")
    if getattr(fd, "p_process_availability", None) is None:
        return base.with_columns(av=pl.lit(1.0))
    av = keys_utf8(_availability_factor(fd, procs).frame).select(*_ONLINE, pl.col("value").alias("av"))
    return base.join(av, on=_ONLINE, how="left").with_columns(pl.col("av").fill_null(1.0))


class _Lowering:
    """The cells a pass lowers or releases, for the note and the ledger."""

    def __init__(self) -> None:
        self.lines: dict[str, list[str]] = {}

    def record(self, frame: pl.DataFrame, keys: list[str], unit: str, why: str) -> None:
        for row in frame.iter_rows(named=True):
            entity = (row["p"] if keys == _ONLINE else f"{row['p']} {row['r']} {row['ud']} at {row['n']}"
                      if keys == _RESERVE else f"{row['p']} ({row['source']} -> {row['sink']})")
            after = "released" if row.get("__after") is None else f"{row['__after']:.6g} {unit}"
            self.lines.setdefault(row["p"], []).append(
                f"step ({row['d']}, {row['t']}) {entity}: {row['__before']:.6g} -> {after} ({why})")


def _apply(frame: pl.DataFrame, cap: pl.DataFrame, keys: list[str], log: _Lowering, unit: str, why: str,
           sign: "float | None" = 1.0) -> pl.DataFrame:
    """*frame* ``(keys…, value, __before)`` with ``value`` limited to *cap* ``(keys…, cap)`` (Utf8): a value of the *sign*
    to cap, or to 0 where cap has the other sign; |value| to cap when *sign* is None.  The lowered cells are recorded."""
    joined = frame.join(cap.select(*keys, "cap"), on=keys, how="left")
    size = pl.col("value").abs() if sign is None else sign * pl.col("value")
    limit = pl.max_horizontal((1.0 if sign is None else sign) * pl.col("cap"), pl.lit(0.0))
    hit = pl.col("cap").is_not_null() & (size > 0.0) & (size > limit + _TOL * pl.max_horizontal(pl.lit(1.0), limit))
    new = pl.when(hit).then(pl.col("value").sign() * limit + 0.0).otherwise(pl.col("value"))      # + 0.0: no −0
    joined = joined.with_columns(__hit=hit, __new=new)
    lowered = joined.filter(pl.col("__hit"))
    if lowered.height > 0:
        log.record(lowered.with_columns(pl.col("__new").alias("__after")), keys, unit, why)
    return joined.select(*keys, pl.col("__new").alias("value"), "__before")


def _profile_cells(fd: "FlexData", flows: pl.DataFrame, kind: str) -> "pl.DataFrame | None":
    """``(p, source, sink, d, t, cap)`` (MW) of the profile rows of *kind* (``upper`` / ``lower`` /
    ``fixed``) on the fixed arcs: profile × availability × existing × unitsize, coarse processes at their means."""
    idx = getattr(fd, f"process_profile_{kind}", None)
    prof = getattr(fd, "p_profile_value", None)
    count = _dt_frame(getattr(fd, "p_process_existing_count", None), fd, "count")
    if idx is None or idx.height == 0 or prof is None or count is None:
        return None
    fcol = "f" if "f" in idx.columns else "profile"
    idx = keys_utf8(idx.select(*_ARC, pl.col(fcol).alias("f")))
    idx = idx.join(flows.select(_ARC).unique(), on=_ARC, how="semi")
    if idx.height == 0:
        return None
    pv = _dt_frame(prof, fd, "pv").rename({k: "f" for k in prof.dims if k not in ("d", "t")})
    cells = (idx.join(pv, on="f", how="inner")
             .join(_availability(fd, idx.select("p").unique()), on=_ONLINE, how="left")
             .join(count, on=_ONLINE, how="inner").join(_per_unit(fd), on="p", how="left")
             .with_columns(cap=pl.col("pv") * pl.col("av").fill_null(1.0) * pl.col("count") * pl.col("us").fill_null(1.0))
             .group_by(_FLOW).agg(pl.col("cap").min() if kind != "lower" else pl.col("cap").max()))
    return _coarse_mean(cells, _ARC, fd)


def _flow_caps(fd: "FlexData", flows: pl.DataFrame, log: _Lowering) -> pl.DataFrame:
    """*flows* ``(p, source, sink, d, t, value, __before)`` MW, lowered to the capacity, the profiles and an
    indirect unit's output sum; released below a floor (rows dropped)."""
    from flextool.engine.model._common import _indirect_sum_arcs
    from flextool.engine.model.core._flows import _max_flow_rhs

    us = _per_unit(fd)
    rhs = keys_utf8(_max_flow_rhs(fd)[0].frame).select(*_FLOW, pl.col("value").cast(pl.Float64).alias("cap"))
    rhs = rhs.join(flows.select(_FLOW), on=_FLOW, how="semi").filter(pl.col("cap") < float("inf"))
    neg = getattr(fd, "pd_neg_cap", None)
    if neg is not None and neg.height > 0:
        rhs = rhs.join(keys_utf8(neg.select("p", "d")), on=["p", "d"], how="anti")
    rhs = _coarse_mean(rhs.join(us, on="p", how="left")
                       .select(*_FLOW, (pl.col("cap") * pl.col("us").fill_null(1.0)).alias("cap")), _ARC, fd)
    flows = _apply(flows, rhs, _FLOW, log, "MW", "capacity x availability", sign=None)
    for kind, sign, why in (("upper", 1.0, "profile upper limit"), ("fixed", 1.0, "fixed profile"),
                            ("lower", -1.0, "profile lower limit"), ("fixed", -1.0, "fixed profile")):
        cap = _profile_cells(fd, flows, kind) if sign > 0.0 or (flows["value"] < 0.0).any() else None
        if cap is not None:
            flows = _apply(flows, cap, _FLOW, log, "MW", why, sign=sign)
    # Released where the profile asks for more flow than the fix; on a one-variable connection, whose flow has a sign, also
    # backwards (a negative limit).
    signed = getattr(fd, "process_source_sink_2way_1var", None)
    signed = keys_utf8(signed.select(_ARC)) if signed is not None and signed.height > 0 else None
    for kind, sign, why in (("lower", 1.0, "below the lower-limit profile"), ("fixed", 1.0, "below the fixed profile"),
                            ("upper", -1.0, "above the upper-limit profile"), ("fixed", -1.0, "above the fixed profile")):
        limit = _profile_cells(fd, flows, kind) if sign > 0.0 or signed is not None else None
        if limit is None:
            continue
        if sign < 0.0:
            limit = limit.join(signed, on=_ARC, how="semi")
        asks_more = (flows.join(limit, on=_FLOW, how="inner").filter(
            sign * pl.col("value") < sign * pl.col("cap") - _TOL * pl.max_horizontal(pl.lit(1.0), pl.col("cap").abs())))
        if asks_more.height > 0:
            log.record(asks_more.with_columns(__after=pl.lit(None, pl.Float64)), _FLOW, "MW", why)
            flows = flows.join(asks_more.select(_FLOW), on=_FLOW, how="anti")
    sum_arcs = _indirect_sum_arcs(fd)
    fue = getattr(fd, "p_flow_upper_existing", None)
    if sum_arcs is not None and fue is not None:
        arcs = keys_utf8(sum_arcs.select(_ARC))
        existing = (keys_utf8(fue.frame).join(arcs, on=_ARC, how="semi")
                    .group_by("p", "d").agg(pl.col("value").max().alias("__ex")))
        if neg is not None and neg.height > 0:
            existing = existing.join(keys_utf8(neg.select("p", "d")), on=["p", "d"], how="anti")
        cap = (existing.join(_availability(fd, existing.select("p").unique()), on=["p", "d"], how="inner")
               .join(us, on="p", how="left")
               .select(*_ONLINE, (pl.col("__ex") * pl.col("av") * pl.col("us").fill_null(1.0)).alias("cap")))
        flows = _scale_sums(flows, arcs, _coarse_mean(cap, ["p"], fd), log, "indirect unit output sum")
    return flows


def _scale_sums(flows: pl.DataFrame, arcs: pl.DataFrame, cap: pl.DataFrame, log: _Lowering, why: str) -> pl.DataFrame:
    """The fixed flows of *arcs* of each ``(p, d, t)`` scaled down together where their sum exceeds *cap*
    ``(p, d, t, cap)`` (MW)."""
    on = flows.join(arcs, on=_ARC, how="semi")
    sums = on.group_by(_ONLINE).agg(pl.col("value").sum().alias("__sum")).join(cap, on=_ONLINE, how="inner")
    over = sums.filter((pl.col("__sum") > 0.0) & _over("__sum", "cap")).select(
        *_ONLINE, (pl.max_horizontal(pl.col("cap"), pl.lit(0.0)) / pl.col("__sum")).alias("__k"))
    if over.height == 0:
        return flows
    hit = on.join(over, on=_ONLINE, how="inner").with_columns((pl.col("value") * pl.col("__k")).alias("__after"))
    log.record(hit, _FLOW, "MW", why)
    return (flows.join(hit.select(*_FLOW, "__after"), on=_FLOW, how="left")
            .select(*_FLOW, pl.coalesce("__after", "value").alias("value"), "__before"))


def _online_units(fd: "FlexData", unit_level: str) -> "pl.DataFrame | None":
    """``(p, d, t, cap, integer)``: the most units online of each online process the solve's data allow (the units
    built, and ``online_limit_cells`` where the derated capacity holds fewer; whole units for an integer process
    unless the solve relaxes integers)."""
    from flextool.engine.preprocess._reduce_detail import unit_parts
    from flextool.engine.preprocess.params._mintime import online_limit_cells

    count = _dt_frame(getattr(fd, "p_process_existing_count", None), fd, "cap")
    lin, ints = _set(getattr(fd, "process_online_linear", None)), _set(getattr(fd, "process_online_integer", None))
    procs = [f for f in (lin, ints) if f is not None]
    if count is None or not procs:
        return None
    cap = count.join(pl.concat(procs).unique(), on="p", how="semi")
    if "min_limits" not in unit_parts(unit_level):
        limit = online_limit_cells(fd)
        if limit is not None:
            cap = (cap.join(_at_fine_steps(limit.rename({"cap": "__lim"}), fd), on=_ONLINE, how="left")
                   .select(*_ONLINE, pl.min_horizontal("cap", "__lim").alias("cap")))
    whole = ints if ints is not None and not fd.relax_integrality else pl.DataFrame(schema={"p": pl.Utf8})
    return cap.with_columns(integer=pl.col("p").is_in(whole["p"].implode()))


def _held(value: str = "value") -> pl.Expr:
    """The units online an online fix holds: the rounded mean for a whole-unit process (``online_fix_eq_integer``)."""
    return pl.when(pl.col("integer")).then((pl.col(value) + 0.5).floor()).otherwise(pl.col(value))


def _whole(expr: pl.Expr) -> pl.Expr:
    return pl.when(pl.col("integer")).then((expr + 1e-9).floor()).otherwise(expr)


def _online_caps(online: pl.DataFrame, units: "pl.DataFrame | None", log: _Lowering) -> pl.DataFrame:
    if units is None or online.height == 0:
        return online
    joined = online.join(units, on=_ONLINE, how="left").with_columns(pl.col("integer").fill_null(False))
    hit = pl.col("cap").is_not_null() & (_held() > _whole(pl.col("cap")) + _TOL * pl.max_horizontal(
        pl.lit(1.0), pl.col("cap")))
    # A whole-unit fix whose mean is above the limit but rounds to a count within it holds that count: it is stored
    # as the count (the LP is the same), so the outage rule (cells_over_limit, on the stored value) finds nothing to
    # cut; not a lowering (the ledger keeps the mean: __before follows).
    held = pl.col("cap").is_not_null() & ~hit & pl.col("integer") & _over("value", "cap")
    joined = joined.with_columns(__hit=hit, __new=pl.when(hit).then(_whole(pl.col("cap")))
                                 .when(held).then(_held()).otherwise(pl.col("value")))
    lowered = joined.filter(pl.col("__hit"))
    if lowered.height > 0:
        log.record(lowered.with_columns(pl.col("__new").alias("__after")), _ONLINE, "units", "units available")
    return joined.select(*_ONLINE, pl.col("__new").alias("value"),
                         pl.when(held).then(pl.col("__new")).otherwise(pl.col("__before")).alias("__before"))


def _min_load(fd: "FlexData", flows: pl.DataFrame, online: pl.DataFrame, units: "pl.DataFrame | None",
              unit_level: str, log: _Lowering) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The units online n′ of each unit with online variables at a step where its online is fixed or its whole
    output measure A_p is flow-fixed (min load: n′ ≤ Σ_{A_p} F / (min_load · unitsize)); the online fix lowered to
    n′, the fixed flows of A_p to what n′ units hold."""
    from flextool.engine.model._common import _coef_factor
    from flextool.engine.model._unit_floors import unit_measured_arcs
    from flextool.engine.preprocess._reduce_detail import unit_parts

    if units is None or flows.height == 0:
        return flows, online
    online_p = units.select("p").unique()
    measured = unit_measured_arcs(fd)
    arcs = (keys_utf8(measured.select(_ARC)).join(online_p, on="p", how="semi") if measured is not None
            else pl.DataFrame(schema=dict.fromkeys(_ARC, pl.Utf8)))
    # The fixed arcs of an online process without an output measure (a connection): maxFlow_online on each arc.
    other = flows.select(_ARC).unique().join(online_p, on="p", how="semi").join(arcs.select("p").unique(), on="p",
                                                                                 how="anti")
    cap_arcs = pl.concat([arcs, other])
    if cap_arcs.height == 0:
        return flows, online
    us = _per_unit(fd)
    coef = getattr(fd, "p_arc_max_cap_coef", None)
    coef = (keys_utf8(_coef_factor(cap_arcs, coef, _ARC).frame).select(*_ARC, pl.col("value").alias("coef"))
            if coef is not None else cap_arcs.with_columns(coef=pl.lit(1.0)))
    kappa = coef.join(arcs, on=_ARC, how="semi").group_by("p").agg(pl.col("coef").sum().alias("kappa"))
    indirect = _set(getattr(fd, "process_indirect", None))
    if indirect is not None:
        kappa = kappa.with_columns(pl.when(pl.col("p").is_in(indirect["p"].implode()))
                                   .then(pl.min_horizontal("kappa", pl.lit(1.0))).otherwise(pl.col("kappa")))
    n_arcs = arcs.group_by("p").agg(pl.len().alias("__n"))
    fixed = flows.join(arcs, on=_ARC, how="semi").join(us, on="p", how="left")
    sums = (fixed.group_by(_ONLINE).agg((pl.col("value") / pl.col("us").fill_null(1.0)).sum().alias("__flow"),
                                        pl.len().alias("__got"))
            .join(n_arcs, on="p", how="inner").filter(pl.col("__got") == pl.col("__n")).select(*_ONLINE, "__flow"))
    ml = _dt_frame(getattr(fd, "p_min_load", None), fd, "cap")
    minload = _set(getattr(fd, "process_minload", None))
    if ml is not None and minload is not None and "min_limits" not in unit_parts(unit_level):
        ml = _coarse_mean(ml.join(minload, on="p", how="semi"), ["p"], fd).rename({"cap": "__ml"})
        ml = ml.filter(pl.col("__ml") > 0.0)
        sums = sums.join(ml, on=_ONLINE, how="inner")
    else:
        ml = pl.DataFrame(schema={**dict.fromkeys(_ONLINE, pl.Utf8), "__ml": pl.Float64})
        sums = sums.head(0).with_columns(__ml=pl.lit(None, pl.Float64))
    floors = _output_floor_units(fd, flows, arcs, n_arcs, us, ml)
    # Only the processes that keep online variables in this solve: a fix of one whose online the solve's
    # reduce_unit_detail_method leaves out holds nothing (online_fix_eq has no cell for it).
    held = online.join(units.select(*_ONLINE, "integer"), on=_ONLINE, how="inner").with_columns(__n=_held())
    cells = (sums.join(units, on=_ONLINE, how="inner")
             .join(held.select(*_ONLINE, "__n"), on=_ONLINE, how="left")
             .with_columns(pl.coalesce("__n", _whole(pl.col("cap"))).alias("__hi"))
             .select(*_ONLINE, "integer", "__n", pl.min_horizontal(
                 "__hi", _whole(pl.col("__flow") / pl.col("__ml"))).alias("__units")))
    fixed_online = held.filter(pl.col("__n").is_not_null()).select(*_ONLINE, "integer", "__n",
                                                                     pl.col("__n").alias("__units"))
    cells = pl.concat([cells, fixed_online.join(cells.select(_ONLINE), on=_ONLINE, how="anti")],
                      how="vertical_relaxed")
    if floors is not None:
        cells = (cells.join(floors, on=_ONLINE, how="left")
                 .with_columns(pl.min_horizontal("__units", _whole(pl.col("__floor"))).alias("__units"))
                 .drop("__floor"))
    lower = cells.filter(pl.col("__n").is_not_null()
                         & (pl.col("__units") < pl.col("__n") - _TOL * pl.max_horizontal(pl.lit(1.0), pl.col("__n"))))
    if lower.height > 0:
        hit = online.join(lower.select(*_ONLINE, pl.col("__units").alias("__after")), on=_ONLINE, how="inner")
        log.record(hit, _ONLINE, "units", "min load of the fixed flow")
        online = (online.join(lower.select(*_ONLINE, "__units"), on=_ONLINE, how="left")
                  .select(*_ONLINE, pl.coalesce("__units", "value").alias("value"), "__before"))
    units_at = cells.select(*_ONLINE, "__units").join(us, on="p", how="left")
    arc_cap = (coef.join(units_at, on="p", how="inner")
               .select(*_FLOW, (pl.col("coef") * pl.col("__units") * pl.col("us").fill_null(1.0)).alias("cap")))
    flows = _apply(flows, arc_cap, _FLOW, log, "MW", "capacity of the units online", sign=None)
    if indirect is not None:
        sum_cap = (units_at.join(kappa.join(indirect, on="p", how="semi"), on="p", how="inner")
                   .select(*_ONLINE, (pl.col("kappa") * pl.col("__units") * pl.col("us").fill_null(1.0)).alias("cap")))
        flows = _scale_sums(flows, arcs, sum_cap, log, "output sum of the units online")
    return flows, online


def _output_floor_units(fd: "FlexData", flows: pl.DataFrame, arcs: pl.DataFrame, n_arcs: pl.DataFrame,
                        us: pl.DataFrame, ml: pl.DataFrame) -> "pl.DataFrame | None":
    """``(p, d, t, __floor)``: the units online the fixed outputs of a multi-output unit keep above their per-output
    floor (``minFlow_output_floor``: F_k ≥ n · min_load · min_share_of_min_load_k · unitsize), n ≤ min_k F_k /
    (min_load · min_share_of_min_load_k · unitsize) over its fixed outputs k; ``None`` without any."""
    cmin = getattr(fd, "p_process_sink_min_share_of_min_load", None)
    if cmin is None or cmin.frame.height == 0 or ml.height == 0:
        return None
    multi = arcs.join(n_arcs.filter(pl.col("__n") >= 2).select("p"), on="p", how="semi")
    coef = (keys_utf8(cmin.frame.select("p", "sink", pl.col("value").cast(pl.Float64).alias("__c")))
            .filter(pl.col("__c") > 0.0).join(multi, on=["p", "sink"], how="inner"))
    if coef.height == 0:
        return None
    floors = (flows.join(coef.select(*_ARC, "__c"), on=_ARC, how="inner").join(us, on="p", how="left")
              .join(ml, on=_ONLINE, how="inner")
              .group_by(_ONLINE).agg((pl.col("value") / pl.col("us").fill_null(1.0)
                                      / (pl.col("__ml") * pl.col("__c"))).min().alias("__floor")))
    return floors if floors.height > 0 else None


def _reserve_caps(fd: "FlexData", awards: pl.DataFrame, log: _Lowering) -> pl.DataFrame:
    """*awards* ``(p, r, ud, n, d, t, value, __before)`` MW lowered to the reserve capability of each provider
    (module docstring); an award of a cell the stage does not declare (no ``prundt`` row) is left as it is (it
    holds nothing)."""
    from flextool.engine.model._reserve import _input_capacity_factor

    prundt = getattr(fd, "prundt", None)
    count = _dt_frame(getattr(fd, "p_process_existing_count", None), fd, "__count")
    if prundt is None or prundt.height == 0 or awards.height == 0:
        return awards
    marked = prundt.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in _RESERVE)
    idx = (marked.join(keys_utf8(awards.select(_RESERVE)).rename({k: f"__{k}" for k in _RESERVE}),
                       on=[f"__{k}" for k in _RESERVE], how="semi")
           .select(prundt.columns))
    if idx.height == 0:
        return awards
    cells = keys_utf8(idx.select(_RESERVE))
    share = getattr(fd, "p_process_reserve_upDown_node_max_share", None)
    if share is not None and share.frame.height > 0:
        cells = cells.join(keys_utf8(share.frame.select("p", "r", "ud", "n", pl.col("value").cast(pl.Float64)
                                                    .alias("__share"))), on=["p", "r", "ud", "n"], how="left")
    else:
        cells = cells.with_columns(__share=pl.lit(None, pl.Float64))
    c = _input_capacity_factor(fd, idx)
    if c is not None:
        c_frame = c.frame
        cells = cells.join(keys_utf8(c_frame.select("p", "n", "d", "t", pl.col("value").cast(pl.Float64).alias("__c"))),
                           on=["p", "n", "d", "t"], how="left")
    else:
        cells = cells.with_columns(__c=pl.lit(1.0))
    cells = cells.join(_availability(fd, cells.select("p").unique()), on=_ONLINE, how="left")
    cells = (cells.join(count, on=_ONLINE, how="left") if count is not None
             else cells.with_columns(__count=pl.lit(None, pl.Float64)))
    cap = (cells.join(_per_unit(fd), on="p", how="left")
           .select(*_RESERVE, (pl.col("__share").fill_null(0.0) * pl.col("__c").fill_null(1.0)
                               * pl.col("__count").fill_null(0.0) * pl.col("av").fill_null(1.0)
                               * pl.col("us").fill_null(1.0)).alias("cap")))
    cap = _coarse_mean(cap, ["p", "r", "ud", "n"], fd)
    return _apply(awards, cap, _RESERVE, log, "MW", "reserve capability")


def fixed_arcs(pss: pl.DataFrame) -> pl.DataFrame:
    """``(p, source, sink)`` (Utf8) of the arcs a flow fix holds: the arcs into a node (sink not the process), and
    the arcs from a node of a process that has none."""
    arcs = keys_utf8(pss.select("p", "source", "sink")).unique()
    into = arcs.filter(pl.col("sink") != pl.col("p"))
    rest = (arcs.filter(pl.col("source") != pl.col("p"))
            .join(into.select("p").unique(), on="p", how="anti"))
    return pl.concat([into, rest]).unique().sort("p", "source", "sink")


def market_fixes_yield_to_stage_data(fd: "FlexData", roll: str, stage: str,
                                     unit_level: str = "none") -> "dict[str, pl.DataFrame] | None":
    """Lower the market fixes of the roll *roll* of the stage *stage* (``p_fix_flow``, ``p_fix_online``) to what
    its data allow (module docstring); note W-0599.  The reserve awards (``p_fix_reserve``) are lowered to the reserve
    capability.  Returns, for the fix ledger, ``{"lowered": {"flow": [process, source, sink, period, step, before,
    after], "online": [process, period, step, before, after], "reserve": [process, reserve, upDown, node, period,
    step, before, after]}, "released":
    {"flow": [process, source, sink, period, step], "online": [process, period, step]}}`` (``RealizedTimeline.lower``;
    ``RealizedTimeline.release``: the storage fixes released for the rest of their window, at their first released step),
    ``None`` when nothing is lowered or released.  A cell released below a profile floor is in neither (the next roll judges it again)."""
    flow0, online0 = frame_of(getattr(fd, "p_fix_flow", None), nonempty=True), frame_of(getattr(fd, "p_fix_online", None), nonempty=True)
    reserve0 = frame_of(getattr(fd, "p_fix_reserve", None), nonempty=True)
    if flow0 is None and online0 is None and reserve0 is None:
        return None
    log = _Lowering()
    flows = (keys_utf8(flow0).select(*_FLOW, pl.col("value").cast(pl.Float64)) if flow0 is not None
             else pl.DataFrame(schema={**dict.fromkeys(_FLOW, pl.Utf8), "value": pl.Float64}))
    online = (keys_utf8(online0).select(*_ONLINE, pl.col("value").cast(pl.Float64)) if online0 is not None
              else pl.DataFrame(schema={**dict.fromkeys(_ONLINE, pl.Utf8), "value": pl.Float64}))
    flows, online = flows.with_columns(__before=pl.col("value")), online.with_columns(__before=pl.col("value"))
    if flows.height > 0:
        flows = _flow_caps(fd, flows, log)
    units = _online_units(fd, unit_level)
    online = _online_caps(online, units, log)
    flows, online = _min_load(fd, flows, online, units, unit_level, log)
    from flextool.engine.preprocess.flex_data._fix_storage import storage_forward_check
    checked, checked_online, released, released_online = storage_forward_check(fd, flows, online, log)
    if (released.height > 0 or released_online.height > 0
            or not checked.select("value").equals(flows.select("value"))):
        # A lowered discharge may fall below the min load of fixed units online: the coupling again.
        flows, online = _min_load(fd, checked, checked_online, units, unit_level, log)
    awards = None
    if reserve0 is not None:
        awards = _reserve_caps(fd, keys_utf8(reserve0).select(*_RESERVE, pl.col("value").cast(pl.Float64))
                               .with_columns(__before=pl.col("value")), log)
    if not log.lines:
        return None
    if awards is not None:
        fd.p_fix_reserve = Param(tuple(_RESERVE), awards.select(*_RESERVE, "value"))
    if flow0 is not None:
        fd.p_fix_flow = Param(tuple(_FLOW), flows.select(*_FLOW, "value")) if flows.height > 0 else None
    if online0 is not None:
        fd.p_fix_online = Param(tuple(_ONLINE), online.select(*_ONLINE, "value")) if online.height > 0 else None
    from flextool import run_warnings
    run_warnings.note("W-0599", sorted(log.lines), solve=stage, run_log=True,
                      details={p: "\n".join(f"{roll}: {line}" for line in lines) for p, lines in log.lines.items()})

    def lowered(frame: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
        return (frame.filter(pl.col("value").abs() < pl.col("__before").abs() - 1e-12)
                .select(*keys, "__before", "value")
                .rename({"p": "process", "d": "period", "t": "step", "__before": "before", "value": "after"}))

    return {"lowered": {"flow": lowered(flows, _FLOW), "online": lowered(online, _ONLINE),
                        "reserve": (lowered(awards, _RESERVE).rename({"r": "reserve", "ud": "upDown", "n": "node"})
                                    if awards is not None else None)},
            "released": {"flow": released.rename({"p": "process", "d": "period", "t": "step"}),
                         "online": released_online.rename({"p": "process", "d": "period", "t": "step"})}}


def market_min_time_rows_between_fixes(fd: "FlexData") -> None:
    """Leave out the ``minimum_uptime`` / ``minimum_downtime`` rows at ``(p, d, t)`` where the units online of p are
    fixed (``p_fix_online``, a market stage's fixes after lowering) at t, at every step of the row's look-back and
    at the online predecessor of each of them (``dt_ramp_link``, ``dt_online_wrap``; a carried or free start is a
    known value): the row's start-ups / shut-downs follow from fixed values only.  A row where a fixed step meets a
    free step stays."""
    fixed = frame_of(getattr(fd, "p_fix_online", None), nonempty=True)
    if fixed is None:
        return
    fixed = keys_utf8(fixed.select(_ONLINE)).with_columns(__fixed=pl.lit(True))
    preds = [keys_utf8(f.select("d", "t", "d_previous", "t_previous"))
             for f in (getattr(fd, "dt_ramp_link", None), getattr(fd, "dt_online_wrap", None))
             if f is not None and f.height > 0]
    pred = (pl.concat(preds).unique(subset=["d", "t"], keep="first") if preds
            else pl.DataFrame(schema=dict.fromkeys(["d", "t", "d_previous", "t_previous"], pl.Utf8)))
    for field, set_field in (("uptime_lookback", "pdt_uptime_set"), ("downtime_lookback", "pdt_downtime_set")):
        lb = getattr(fd, field, None)
        if lb is None or lb.height == 0:
            continue
        rows = keys_utf8(lb.select("p", "d", "t", "d_back", "t_back"))
        back = (rows.join(pred.rename({"d": "d_back", "t": "t_back"}), on=["d_back", "t_back"], how="left")
                .join(fixed.rename({"d": "d_back", "t": "t_back", "__fixed": "__fb"}), on=["p", "d_back", "t_back"],
                      how="left")
                .join(fixed.rename({"d": "d_previous", "t": "t_previous", "__fixed": "__fp"}),
                      on=["p", "d_previous", "t_previous"], how="left")
                .with_columns(__known=pl.col("__fb").fill_null(False)
                              & (pl.col("d_previous").is_null() | pl.col("__fp").fill_null(False))))
        drop = (back.group_by("p", "d", "t").agg(pl.col("__known").all())
                .filter(pl.col("__known")).join(fixed, on=_ONLINE, how="semi").select(_ONLINE))
        if drop.height == 0:
            continue
        setattr(fd, field, _without(lb, drop))
        setattr(fd, set_field, _without(getattr(fd, set_field, None), drop))


def _without(frame: "pl.DataFrame | None", cells: pl.DataFrame) -> "pl.DataFrame | None":
    """*frame* ``(p, d, t, …)`` without the rows of *cells* ``(p, d, t)`` (Utf8), in order; ``None`` when empty."""
    if frame is None or frame.height == 0:
        return frame
    utf = frame.with_columns(pl.col(c).cast(pl.Utf8).alias(f"__{c}") for c in _ONLINE)
    kept = (utf.join(cells.rename({c: f"__{c}" for c in _ONLINE}), on=[f"__{c}" for c in _ONLINE], how="anti",
                     maintain_order="left").select(frame.columns))
    return kept if kept.height > 0 else None


__all__ = ["fixed_arcs", "market_fixes_yield_to_stage_data", "market_min_time_rows_between_fixes"]
