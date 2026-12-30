"""Reserves in the stages of a market design: the reserve awards a planning stage fixes for the later stages.

A planning stage fixes the reserve awards ``v_reserve`` of the units and connections its ``fixes`` ``reserve``
selects (``solve._fix_ledger``); every later roll of any stage holds them (``p_fix_reserve``, MW, after the lowering
of ``flex_data._fix_caps``) in ``reserve_fix_eq``, with a last-resort slack ``vq_reserve_fix`` priced at the reserve's
penalty.  The requirement rows stay as the stage's own data make them: the award is not resized to the stage's
requirement (more than needed is held; a higher requirement is met by the providers the stage decides, or short).

In a roll of a design's realization stage, a reserve whose ``realization_release_method`` is ``release`` is released
at the roll's realized steps (``reserve_released_dt``): its requirement rows are left out there
(:func:`requirement_over`, used by ``_reserve``) and every award of it is held at 0, so the capacity the earlier stages
held back produces energy (the Backbone pattern; no reserve cost).  The steps of the roll's horizon after the realized
ones keep the requirement and the fixes.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where

from flextool.engine.model import _coarse_flows, _fixed_shares
from flextool.engine.preprocess import _provider_keys as K
from flextool.engine.model._common import _utf8_keys
from flextool.engine.preprocess._provider_io import _provider_get

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build

_KEYS = ["p", "r", "ud", "n", "d", "t"]
#: The input frame of the authored ``reserve.realization_release_method`` (``input_derivation._specs``).
RELEASE_INPUT = "input/reserve__release_method"
RELEASE = "release"


def load_release(provider) -> "pl.DataFrame | None":
    """``reserve_released_dt`` ``(r, d, t)`` (Utf8): the reserves with ``realization_release_method`` ``release`` at
    the realized steps of a roll of a market design's realization stage (``solve_data/market_reserve_release``);
    ``None`` when there are none."""
    steps = _provider_get(provider, K.SOLVE_DATA_MARKET_RESERVE_RELEASE, nonempty=True)
    methods = _provider_get(provider, RELEASE_INPUT, nonempty=True)
    if steps is None or methods is None:
        return None
    released = (methods.select(pl.col("reserve").cast(pl.Utf8).alias("r"), pl.col("method").cast(pl.Utf8))
                .filter(pl.col("method") == RELEASE).select("r").unique())
    if released.height == 0:
        return None
    return (released.join(steps.select(pl.col("period").cast(pl.Utf8).alias("d"), pl.col("step").cast(pl.Utf8)
                                       .alias("t")), how="cross")
            .sort("r", "d", "t"))


def load_fix(provider, released: "pl.DataFrame | None") -> "Param | None":
    """``p_fix_reserve`` ``(p, r, ud, n, d, t)`` (MW, Utf8 keys): the reserve awards a roll of a market stage holds
    (``solve_data/market_fix_reserve``, the fix ledger's duration-weighted mean over each step), without the cells of
    *released* ``(r, d, t)``; ``None`` when there are none."""
    frame = _provider_get(provider, K.SOLVE_DATA_MARKET_FIX_RESERVE, nonempty=True)
    if frame is None:
        return None
    frame = frame.select(pl.col("process").cast(pl.Utf8).alias("p"), pl.col("reserve").cast(pl.Utf8).alias("r"),
                         pl.col("upDown").cast(pl.Utf8).alias("ud"), pl.col("node").cast(pl.Utf8).alias("n"),
                         pl.col("period").cast(pl.Utf8).alias("d"), pl.col("step").cast(pl.Utf8).alias("t"),
                         pl.col("value").cast(pl.Float64))
    if released is not None:
        frame = frame.join(released, on=["r", "d", "t"], how="anti")
    return Param(tuple(_KEYS), frame) if frame.height > 0 else None


def keep_fixed_providers(d) -> None:
    """Give every fixed award (``p_fix_reserve``) its ``v_reserve`` columns: a roll whose own data demand no reserve
    of ``(r, ud)`` over its steps has no columns for it (``prundt``, ``_reserve_methods.demanded_reserves``), but the
    award an earlier stage procured holds whatever the roll's requirement.  The relationship ``(p, r, ud, n)`` of each
    fixed award without columns joins ``prundt`` × the roll's steps (and ``process_reserve_upDown_node_active`` where
    it is not there; its ``max_share`` and ``reliability`` cover every relationship).  Only for a reserve with a group
    (``reserve_upDown_group``).  Changes ``d`` in place."""
    fix = getattr(d, "p_fix_reserve", None)
    rug = getattr(d, "reserve_upDown_group", None)
    if fix is None or fix.frame.height == 0 or rug is None or rug.height == 0:
        return
    keys = ["p", "r", "ud", "n"]
    awards = (fix.frame.select(*(pl.col(k).cast(pl.Utf8) for k in keys)).unique()
              .join(rug.select(pl.col("r").cast(pl.Utf8), pl.col("ud").cast(pl.Utf8)).unique(), on=["r", "ud"],
                    how="semi"))
    prundt = getattr(d, "prundt", None)
    if prundt is not None and prundt.height > 0:
        awards = awards.join(prundt.select(*(pl.col(k).cast(pl.Utf8) for k in keys)).unique(), on=keys, how="anti")
    if awards.height == 0:
        return
    awards = awards.sort(keys)

    def typed(frame: pl.DataFrame, like: "pl.DataFrame | None") -> pl.DataFrame:
        if like is None:
            return frame
        return frame.select(pl.col(c).cast(like.schema[c]) for c in like.columns)

    active = getattr(d, "process_reserve_upDown_node_active", None)
    new = (awards.join(active.select(*(pl.col(k).cast(pl.Utf8) for k in keys)), on=keys, how="anti")
           if active is not None else awards)
    if new.height > 0:
        d.process_reserve_upDown_node_active = (pl.concat([active, typed(new, active)]) if active is not None
                                                else new)
    steps = awards.join(d.dt.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)), how="cross")
    d.prundt = (pl.concat([prundt, typed(steps.select(*keys, "d", "t"), prundt)]).sort(*keys, "d", "t")
                if prundt is not None else steps.select(*keys, "d", "t"))


def requirement_over(d, over: pl.DataFrame) -> pl.DataFrame:
    """*over* (the rows of a reserve requirement family, with ``r``, ``d``, ``t``) without the cells a realization
    releases (``reserve_released_dt``); unchanged (the same frame) without any."""
    released = getattr(d, "reserve_released_dt", None)
    if released is None or released.height == 0 or over.height == 0:
        return over
    keys = ("r", "d", "t")
    utf = over.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in keys)
    return (utf.join(released.rename({k: f"__{k}" for k in keys}), on=[f"__{k}" for k in keys], how="anti",
                     maintain_order="left")
            .select(over.columns))


def _cells(b: "_Build") -> "pl.DataFrame | None":
    """``(p, r, ud, n, d, t, value)``: the declared ``v_reserve`` cells (a coarse process: the first fine step of each
    coarse step) a roll holds, in the dtypes of ``prundt``, ``value`` in units of unitsize — the fixed awards
    (``p_fix_reserve`` / unitsize) and 0 at every cell of a released reserve (``reserve_released_dt``)."""
    d = b.d
    fix = getattr(d, "p_fix_reserve", None)
    released = getattr(d, "reserve_released_dt", None)
    has_fix = fix is not None and fix.frame.height > 0
    has_released = released is not None and released.height > 0
    if not (has_fix or has_released) or d.prundt is None or d.prundt.height == 0:
        return None
    domain = _utf8_keys(_coarse_flows.domain(b, d.prundt.select(_KEYS)), _KEYS)
    parts = []
    if has_fix:
        unitsize = d.p_unitsize.frame.select(pl.col("p").cast(pl.Utf8).alias("_p"),
                                             pl.col("value").cast(pl.Float64).alias("__us"))
        fixed = fix.frame.select(*(pl.col(k).cast(pl.Utf8).alias(f"_{k}") for k in _KEYS),
                                 pl.col("value").cast(pl.Float64).alias("__mw"))
        parts.append(domain.join(fixed, on=[f"_{k}" for k in _KEYS], how="inner")
                     .join(unitsize, on="_p", how="left")
                     .select(*_KEYS, (pl.col("__mw") / pl.col("__us").fill_null(1.0)).alias("value")))
    if has_released:
        rel = released.select(pl.col("r").alias("_r"), pl.col("d").alias("_d"), pl.col("t").alias("_t"))
        parts.append(domain.join(rel, on=["_r", "_d", "_t"], how="inner").select(*_KEYS, value=pl.lit(0.0)))
    cells = pl.concat(parts).unique(subset=_KEYS, keep="last", maintain_order=True).sort(_KEYS)
    return cells if cells.height > 0 else None


def reserve_fix_penalty(d, cells: pl.DataFrame) -> pl.DataFrame:
    """``(p, r, ud, n, d, t, value, __price)`` of the *cells* (``reserve_fix_eq`` cells, ``value`` the award in unitsize
    units) with an award > 0 whose reserve has a group at n: the largest ``penalty_reserve`` of the reserve's groups at
    n (``reserve_penalty``) × unitsize (OBJ. reserve_fix_slack).  The model and the cost report (``engine.output.
    _market_report``) price the slack with it.  Of a node with a ``fixed_flow_share`` Σ over the nodes of the split where the unit holds the reserve
    of their price × (share there / share at n): the slack lowers the reserve at all of them."""
    from flextool.engine.model._reserve import reserve_penalty

    pen = reserve_penalty(d)
    awards = cells.filter(pl.col("value") > 1e-12)
    if pen is None or awards.height == 0 or getattr(d, "group_node", None) is None:
        return awards.head(0).with_columns(__price=pl.lit(None, pl.Float64))
    pen_frame = pen.frame
    by_node = (pen_frame.select(*(pl.col(k).cast(pl.Utf8) for k in ("r", "ud", "g")), pl.col("value").cast(pl.Float64))
               .join(d.group_node.select(pl.col("g").cast(pl.Utf8), pl.col("n").cast(pl.Utf8)), on="g", how="inner")
               .group_by("r", "ud", "n").agg(pl.col("value").max().alias("__pen"))
               .rename({"r": "_r", "ud": "_ud", "n": "_n"}))
    unitsize = d.p_unitsize.frame.select(pl.col("p").cast(pl.Utf8).alias("_p"),
                                         pl.col("value").cast(pl.Float64).alias("__us"))
    cells_of = _utf8_keys(awards, ("p", "r", "ud", "n"))
    split = getattr(d, "p_arc_fixed_flow_share", None) is not None
    if split:
        cells_of = _fixed_shares.at_all_nodes(d, cells_of.rename({"p": "__p", "r": "__r", "ud": "__ud", "_p": "p", "_r": "r", "_ud": "ud"}), "_n", "reserve")
        cells_of = cells_of.rename({"p": "_p", "r": "_r", "ud": "_ud"}).rename({"__p": "p", "__r": "r", "__ud": "ud"})
    out = (cells_of.join(by_node, on=["_r", "_ud", "_n"], how="inner")
           .join(unitsize, on="_p", how="left")
           .select(*_KEYS, "value", (pl.col("__pen") * pl.col("__us").fill_null(1.0)).alias("__price"), *(["__weight"] if split else [])))
    return out if not split else out.group_by(*_KEYS, "value", maintain_order=True).agg((pl.col("__price") * pl.col("__weight")).sum().alias("__price"))


def _on_fine_steps(b: "_Build", cells: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """*cells* (keyed at the first fine step of a coarse process's coarse step) on every fine step of the step,
    with their *cols*."""
    if not b.has_coarse_proc:
        return cells.select(*_KEYS, *cols)
    t_dtype = cells.schema["t"]
    with_b = _coarse_flows._step_of(b, b.d.prundt.select(_KEYS).join(cells.select(_KEYS[:4]).unique(),
                                                                       on=_KEYS[:4], how="semi"))
    return (with_b.with_columns(pl.coalesce(pl.col("b_first").cast(t_dtype, strict=False), pl.col("t")).alias("__t"))
            .join(cells.select(*_KEYS[:5], pl.col("t").alias("__t"), *cols), on=[*_KEYS[:5], "__t"], how="inner")
            .select(*_KEYS, *cols))


def add_constraints(b: "_Build") -> None:
    """``reserve_fix_eq`` and its slack ``vq_reserve_fix`` (EQ. / VAR. headers)."""
    if not b.has_reserve or b.v_reserve is None:
        return
    cells = _cells(b)
    if cells is None:
        return
    # ─── EQ. ─── reserve_fix_eq ──────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_reserve[p,r,ud,n,d,t] + vq_reserve_fix[p,r,ud,n,d,t] = R[p,r,ud,n,d,t] / unitsize[p]
    #   ∀ (p,r,ud,n,d,t) ∈ prundt with a p_fix_reserve value R (MW; a coarse process: the first fine step of each
    #   coarse step), and with R = 0 ∀ (p,r,ud,n,d,t) ∈ prundt with (r,d,t) ∈ reserve_released_dt
    # vq_reserve_fix only where R > 0 and the reserve has a group at n (VAR. vq_reserve_fix).
    # In a roll of a market stage, holds the reserve awards (MW) an earlier planning roll of its design fixed for
    # this step (solve._fix_ledger: the v_reserve of the units and connections its fixes select; the duration-weighted
    # mean over the step).  Only declared v_reserve cells are held.  Before the build each award is lowered to the
    # roll's reserve capability, max_share · c · existing_count · availability · unitsize (flex_data._fix_caps; c as
    # in reserve_process_*); what that does not see (the flow and online of the same unit, its ramp room, the storage
    # energy of the reserve) the slack takes: it only brings the award from the fix towards 0.  The requirement rows
    # stay as the roll's data make them: the award is not resized (more than needed is held, a higher requirement is
    # met by the other providers or short).  The nodes of a fixed_flow_share have one row and one slack, as in flow_fix_eq.  In a roll of a design's realization, a reserve whose
    # realization_release_method is release is released at the realized steps (reserve_released_dt): its awards are
    # held at 0 and its requirement rows left out there (reserveBalance_*), so the capacity held back produces energy.
    over = cells.select(_KEYS)
    lhs: dict = {"reserve": Where(b.v_reserve, over)}
    one_row = _fixed_shares.reserve_limits_at_one_node(b.d, over)[0]
    priced = reserve_fix_penalty(b.d, cells if one_row is over else cells.join(one_row, on=_KEYS, how="semi", maintain_order="left"))
    if priced.height > 0:
        # ─── VAR. ─── vq_reserve_fix ─────────────────────────────────────────
        # ─────────────────────────────────────────────────────────────────────
        # 0 ≤ vq_reserve_fix[p,r,ud,n,d,t] ≤ R[p,r,ud,n,d,t] / unitsize[p]
        #   ∀ (p,r,ud,n,d,t) a reserve_fix_eq row with R > 0 whose reserve r has a group g at n ((g,n) ∈ group_node,
        #   (r,ud,g) ∈ reserve_upDown_group)
        # The part of a market stage's reserve award the roll cannot hold, in units of unitsize: the last resort after
        # the lowering to the reserve capability.  A coarse process has one column per coarse step, held over its
        # fine steps (_coarse_flows.alias), as its reserve.
        fine = _on_fine_steps(b, priced, ["value", "__price"])
        bound = Param(tuple(_KEYS), priced.select(*_KEYS, "value"))
        var = b.m.add_var("vq_reserve_fix", tuple(_KEYS), _coarse_flows.domain(b, fine.select(_KEYS)), lower=0.0,
                          upper=bound)
        b.vq_reserve_fix = _coarse_flows.alias(b, var, fine.select(_KEYS))
        b.reserve_fix_price = Param(tuple(_KEYS), fine.select(*_KEYS, pl.col("__price").alias("value")))
        lhs["fix_slack"] = Where(var, priced.select(_KEYS))
    over, lhs, target = _fixed_shares.reserve_limits_at_one_node(b.d, over, lhs, {"target": Param(tuple(_KEYS), cells)})
    b.m.add_cstr("reserve_fix_eq", over=over, sense="==", lhs_terms=lhs, rhs_terms=target)


def objective_terms(b: "_Build"):
    """Penalty on the last-resort slack of a market stage's reserve awards."""
    if b.vq_reserve_fix is None:
        return None
    # ─── OBJ. ─── reserve_fix_slack ──────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{(p,r,ud,n,d,t)} vq_reserve_fix[p,r,ud,n,d,t] · unitsize[p] · max_g penalty_reserve[r,ud,g] · w_op[d,t]
    #   ∀ (p,r,ud,n,d,t) of vq_reserve_fix (every fine step of a coarse process); g over the groups of r at n
    # Prices the part of an award the roll cannot hold at the reserve's own shortfall penalty (currency/MWh): a broken
    # award costs what a shortfall of it would, no new parameter.
    return Sum(b.vq_reserve_fix * b.reserve_fix_price * b.op_factor)


__all__ = ["RELEASE", "RELEASE_INPUT", "add_constraints", "keep_fixed_providers", "load_fix", "load_release",
           "objective_terms", "requirement_over", "reserve_fix_penalty"]
