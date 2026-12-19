"""The investment ties of built-in storages: energy and flow capacity invested and retired together.

A built-in storage (a ``round_trip_*``, ``charge_only`` or ``discharge_only`` ``storage_method``) is an internal
state node (energy, ``v_invest_n``) and an internal connection (flow, ``v_invest_p``), each counted in units of its own
unit size (``unit_size_energy``, ``unit_size_flow``; the storage view, ``engine/input/_storage_view.py``).  When the storage view ties the two
(``storage_tie``: ``tie_energy_power_ratio_method``, else no ``invest_cost_energy`` or no ``invest_cost_flow``; D48),
one storage unit is one energy unit and one flow unit, so the tie is an equality of counts: the investment, the
retirement of existing capacity, the retirement of each model-built cohort and the life extension of each cohort.
The investment and retirement limits are the state node's (energy, MWh); the connection follows through these rows.

Owns the rows ``storageInvestTie``, ``storageDivestTie``, ``storageDivestBuiltTie`` and ``storageExtendTie``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum

from flextool.engine.input._axis_enums import align_join_dtypes
from flextool.engine.model._common import _has_rows

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build


def _ties(b: "_Build", var_p, var_n) -> pl.DataFrame | None:
    """``[p, n, value]`` of the tied pairs (value 1) on the dtypes of ``var_p`` / ``var_n``; None without one."""
    tie = getattr(b.d, "storage_tie", None)
    if not _has_rows(tie):
        return None
    pairs = tie.select(pl.col("p").cast(var_p.frame.schema["p"], strict=False),
                       pl.col("n").cast(var_n.frame.schema["n"], strict=False)).drop_nulls()
    return pairs.with_columns(value=pl.lit(1.0)) if pairs.height > 0 else None


def _tie(b: "_Build", name: str, var_p, var_n, keys: tuple[str, ...]) -> None:
    """``var_p[p,*keys] − Σ_n tie[p,n]·var_n[n,*keys] = 0`` over the tied pairs; both sides must have the same
    cells (the view copies the lifecycle to the connection, so they have the same periods and cohorts)."""
    if var_p is None and var_n is None:
        return
    if var_p is None or var_n is None:
        ties = getattr(b.d, "storage_tie", None)
        if not _has_rows(ties):
            return
        present = var_p if var_p is not None else var_n
        axis, col = ("p", "p") if var_p is not None else ("n", "n")
        names = set(ties[col].cast(pl.Utf8).to_list())
        if present.frame.filter(pl.col(axis).cast(pl.Utf8).is_in(list(names))).height > 0:
            raise ValueError(f"{name}: a tied built-in storage has {present.name} cells but no counterpart on the "
                             "other side; the energy and flow parts must have the same investment periods")
        return
    pairs = _ties(b, var_p, var_n)
    if pairs is None:
        return
    flow = var_p.frame.select("p", *keys).join(pairs.select("p", "n"), on="p", how="inner")
    energy = var_n.frame.select("n", *keys).join(pairs.select("n"), on="n", how="semi")
    flow_k, energy_k = align_join_dtypes(flow, energy, ["n", *keys])
    over = flow_k.join(energy_k, on=["n", *keys], how="inner")
    if over.height != flow_k.height or over.height != energy_k.height:
        raise ValueError(f"{name}: the energy and flow parts of a tied built-in storage have different "
                         f"{', '.join(keys)} cells; they must share the investment periods and cohorts")
    if over.height == 0:
        return
    b.m.add_cstr(
        name,
        over      = over.select("p", *keys),
        sense     = "==",
        lhs_terms = {"flow": var_p,
                     "energy_neg": -Sum(var_n * Param(("p", "n"), pairs), over=("n",))},
        rhs_terms = {},
    )


def add_constraints(b: "_Build") -> None:
    """storageInvestTie, storageDivestTie, storageDivestBuiltTie and storageExtendTie."""
    if not _has_rows(getattr(b.d, "storage_tie", None)):
        return

    # ─── EQ. ─── storageInvestTie ────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_invest_p[p,d] − Σ_n storage_tie[p,n] · v_invest_n[n,d] = 0
    #   ∀ (p,d) ∈ pd_invest_set, p ∈ storage_tie
    #   storage_tie = {(p,n) : the internal connection p and state node n of a built-in storage whose energy and
    #     flow are invested together (tie_energy_power_ratio_method, else at most one of invest_cost_energy /
    #     invest_cost_flow given; D48)}
    # One storage unit is one energy unit (unit_size_energy) and one flow unit (unit_size_flow), so the flow
    # investment follows the energy investment, whose limits bind.
    _tie(b, "storageInvestTie", getattr(b, "v_invest_p", None), getattr(b, "v_invest_n", None), ("d",))

    # ─── EQ. ─── storageDivestTie ────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_divest_p[p,d] − Σ_n storage_tie[p,n] · v_divest_n[n,d] = 0
    #   ∀ (p,d) ∈ pd_divest_set, p ∈ storage_tie
    # The existing capacity of a tied storage retires as one plant (D21).
    _tie(b, "storageDivestTie", getattr(b, "v_divest_p", None), getattr(b, "v_divest_n", None), ("d",))

    # ─── EQ. ─── storageDivestBuiltTie ───────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_divest_built_p[p,c,d] − Σ_n storage_tie[p,n] · v_divest_built_n[n,c,d] = 0
    #   ∀ (p,c,d) ∈ cd_divest_built, p ∈ storage_tie
    # Each model-built cohort of a tied storage retires as one plant (D21).
    _tie(b, "storageDivestBuiltTie", getattr(b, "v_divest_built_p", None), getattr(b, "v_divest_built_n", None),
         ("cohort", "d"))

    # ─── EQ. ─── storageExtendTie ────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_extend_p[p,c,d] − Σ_n storage_tie[p,n] · v_extend_n[n,c,d] = 0
    #   ∀ (p,c,d) ∈ cd_extend, p ∈ storage_tie
    # A life extension extends the whole storage (life_extension_years needs the tie; the storage view).
    _tie(b, "storageExtendTie", getattr(b, "v_extend_p", None), getattr(b, "v_extend_n", None), ("cohort", "d"))
