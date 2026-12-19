"""Priced limits: the shared rule of a limit row whose sides carry a compliance fee.

A limit row compares an expression x with a target b.  Its two sides, *above* (x > b) and *below* (x < b), are each
hard (not allowed), free (allowed at no cost) or priced (allowed at a fee per unit of deviation).  The family's sense
fixes which sides are hard and which free; a fee on a side makes it priced:

    above \\ below   hard          free          priced
    hard            x = b         x ≤ b         x + s⁻ = b
    free            x ≥ b         (no row)      x + s⁻ ≥ b
    priced          x − s⁺ = b    x − s⁺ ≤ b    x − s⁺ + s⁻ = b

s = Σ_tier s_tier, 0 ≤ s_tier ≤ quantity_tier, priced Σ_tier fee_tier·s_tier times the family's weight.  A fee read
in any shape is a ladder (``params/_fees.fee_from_source``; a constant is one unlimited tier), so this module has one
code path.  Non-decreasing fees fill the tiers in order without integers.

*Determined deviation.*  When one side is hard and the other, free by the sense, is priced with a single unlimited
tier, the hard row fixes the deviation: s = b − x (or x − b), ≥ 0 by the row itself.  A family whose deviation is a
cheap expression of the row's own terms can then keep its row unchanged and add fee·(b − x′) to the objective
(:attr:`SidePlan.determined`; x′ may differ from the row's x, e.g. a profile charged on the flow without its reserve
terms).  A family that does not use the shortcut (``use_determined=False``) gives that side a variable instead.

The free side of a row that becomes priced turns the row into an equality: polar-high has one sense per row family,
so such rows go to the sibling family :func:`family_with_fee` of the family they came from.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum
from polar_high.engine import Expr

from flextool.engine.input._axis_enums import align_join_dtypes

if TYPE_CHECKING:
    from polar_high import Var

    from flextool.engine.model.core._context import _Build

SIDES: tuple[str, ...] = ("above", "below")
#: The tier column of the fee Params and of the deviation variables (``params/_fees.TIER``).
TIER = "tier"
#: The sense of a row by its hard sides (both hard: equality; no hard side: no row).
_SENSE_OF_HARD: dict[frozenset[str], str] = {
    frozenset(SIDES): "==", frozenset(("above",)): "<=", frozenset(("below",)): ">=",
}


@dataclass(frozen=True)
class SidePlan:
    """How a limit row with priced sides is written (module docstring).

    ``sense``: the row's sense; ``variables``: the sides that get deviation variables (s⁺ above enters as −s, s⁻
    below as +s); ``determined``: the side whose deviation the hard row fixes (no variable, objective term
    fee·deviation), or None; ``moved``: the free side that became priced, so the row became an equality and leaves
    its family for :func:`family_with_fee`, or None."""

    sense: str
    variables: tuple[str, ...]
    determined: str | None
    moved: str | None


def plan_sides(hard: "frozenset[str] | set[str] | tuple[str, ...]", priced: "frozenset[str] | set[str] | tuple[str, ...]",
               *, single_tier: bool = False, use_determined: bool = False) -> SidePlan:
    """The :class:`SidePlan` of a row whose sense makes ``hard`` hard (the other sides free) and whose fees price
    ``priced``.  ``single_tier``: the free side's fee is one unlimited tier (a constant, period or time fee);
    ``use_determined``: the family writes a determined deviation in the objective instead of a variable."""
    hard, priced = frozenset(hard), frozenset(priced)
    if not hard:
        raise ValueError("plan_sides: a limit row needs a hard side (with none it has no row)")
    free_priced = priced - hard
    if (use_determined and single_tier and len(hard) == 1 and len(free_priced) == 1
            and not priced & hard):
        return SidePlan(_SENSE_OF_HARD[hard], (), next(iter(free_priced)), None)
    sides = tuple(s for s in SIDES if s in priced)
    if free_priced:
        return SidePlan("==", sides, None, next(iter(free_priced)))
    return SidePlan(_SENSE_OF_HARD[hard], sides, None, None)


def family_with_fee(family: str, plan: SidePlan) -> str:
    """The row family of a row of ``family`` written by ``plan``: ``family`` itself, or for a moved row
    ``<family>_with_fee_<free side>`` (e.g. ``process_constraint_less_than_with_fee_below``)."""
    return f"{family}_with_fee_{plan.moved}" if plan.moved else family


def fee_keys(fee: "Param | None", keys: "tuple[str, ...]") -> "pl.DataFrame | None":
    """The distinct ``keys`` of the rows that have a fee tier (``fee``'s ``keys`` columns, Utf8); None without a
    fee."""
    if fee is None:
        return None
    frame = fee.frame.collect() if isinstance(fee.frame, pl.LazyFrame) else fee.frame
    return frame.select(*(pl.col(k).cast(pl.Utf8) for k in keys)).unique(maintain_order=True)


def priced(rows: pl.DataFrame, keys: "pl.DataFrame | None") -> pl.Series:
    """Whether each row of ``rows`` has a key of ``keys`` (:func:`fee_keys`): a boolean mask."""
    if keys is None or keys.height == 0 or rows.height == 0:
        return pl.repeat(False, rows.height, eager=True)
    on = keys.columns
    key = pl.concat_str([pl.col(c).cast(pl.Utf8) for c in on], separator="\x1f")
    have = set(keys.select(key.alias("k")).get_column("k").to_list())
    return rows.select(key.is_in(sorted(have)).alias("k")).get_column("k")


def add_deviation(b: "_Build", name: str, rows: pl.DataFrame, quantity: Param, *,
                  steps: "pl.DataFrame | None" = None) -> "Var":
    """The deviation variable ``name`` of the rows ``rows`` (dims = its columns; ``t`` last for a per-step family)
    on every tier of each row, ``0 ≤ s[…, tier] ≤ quantity[key, d, tier]`` (an unlimited tier: no bound).  Dims:
    the rows' key columns, ``tier``, then ``d`` (and ``t``).  ``steps`` ``(key, d, b_first, t)``: the coarse steps of
    rows averaged over a coarse step (``_coarse_flows.row_partition``): one column per coarse step, held over its
    fine steps (:func:`_coarse_flows.alias`).  Returns the variable indexed on every row (the alias)."""
    from flextool.engine.model import _coarse_flows

    if steps is None:
        steps = pl.DataFrame()  # no coarse row: the deviation rows are keyed by their row keys, never by a process
    qty = quantity.frame.collect() if isinstance(quantity.frame, pl.LazyFrame) else quantity.frame
    keys = [c for c in quantity.dims if c != TIER]
    step_cols = [c for c in ("d", "t") if c in rows.columns]
    lead = [c for c in rows.columns if c not in step_cols]
    left, right = align_join_dtypes(rows, qty.select(*keys, TIER), keys)
    index = left.join(right, on=keys, how="inner").select(*lead, TIER, *step_cols)
    dims = tuple(index.columns)
    upper = qty.filter(pl.col("value").is_finite())
    bound = Param((*keys, TIER), upper) if upper.height > 0 else float("inf")
    # ─── VAR. ─── vq_constraint_above, vq_constraint_below ───────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # vq_constraint_{above,below}[cn,tier,d,t] ∈ [0, quantity[cn,d,tier]]
    #   ∀ (cn,d,t) a row of process_constraint_* (per step) with fee_above / fee_below in d, tier its fee's tiers
    #   (a constant, period or time fee: one unlimited tier "1"; quantity inf: no upper bound)
    # The deviation of the row's left side above (below) its constant, in the constraint's unit, split into the
    # tiers of the fee ladder.  Coarse rows (process_constraint_*_coarse): one column per coarse step, held over its
    # fine steps (_coarse_flows.alias), as the row it relaxes.
    # ─── VAR. ─── vq_constraint_above_period, vq_constraint_below_period ─────
    # vq_constraint_{above,below}_period[cn,tier,d] ∈ [0, quantity[cn,d,tier]]
    #   ∀ (cn,d) a row of process_constraint_*_period (capacity terms only) with a fee on that side in d
    # ─── VAR. ─── vq_constraint_above_period_total, vq_constraint_below_period_total ─
    # vq_constraint_{above,below}_period_total[cn,tier,d] ∈ [0, quantity[cn,d,tier]]
    #   ∀ (cn,d) a row of process_constraint_*_period_total with a fee on that side in d
    # The deviation of an annualised row: in the constraint's unit per year.
    # (The deviation variables of every priced-limit family are declared here; their rows are the families'.)
    var = b.m.add_var(name, dims, _coarse_flows.domain(b, index, steps), lower=0.0, upper=bound)
    return _coarse_flows.alias(b, var, index, steps)


def deviation(var: "Var") -> Expr:
    """Σ_tier ``var`` (open dims: the row's)."""
    return Sum(var, over=(TIER,))


def fee_cost(var: "Var", fee: Param, weight: "Param | Expr") -> Expr:
    """Σ ``var``·fee·weight over every cell of ``var`` (the objective term of a priced side)."""
    return Sum(var * fee * weight)


def window_share(b: "_Build", periods: pl.DataFrame) -> Param:
    """``(d,)`` the share of each period of ``periods`` that this solve covers (``p_window_fraction``: 1 for a solve
    that holds the period whole, a roll's window over the complete solve's period; 1 where it has no row).  A
    per-period fee on a row that every roll builds (a row of capacity terms only) is charged by it, so the rolls of a
    period pay one year's fee between them over their realized parts, as the operating costs (each roll's
    objective also pays its look-ahead, as for the operating costs)."""
    per = periods.select("d").unique(maintain_order=True)
    wf = getattr(b.d, "p_window_fraction", None)
    if wf is None:
        return Param(("d",), per.with_columns(value=pl.lit(1.0)))
    frame = wf.frame.collect() if isinstance(wf.frame, pl.LazyFrame) else wf.frame
    left, right = align_join_dtypes(per, frame.select("d", pl.col("value").cast(pl.Float64)), ("d",))
    return Param(("d",), left.join(right, on="d", how="left").with_columns(pl.col("value").fill_null(1.0)))


def period_weight(b: "_Build", periods: pl.DataFrame) -> Param:
    """``(d,)`` weight of a per-period fee: inflation_op[d]·bw[d] over ``periods`` (``d``), bw = pd_branch_weight
    (1 where it has no row).  The fee of a per-period row is per year: inflation_op sums the discounted years the
    period stands for.  Raises when a period has no inflation_op (its fee would be dropped from the objective)."""
    d = b.d
    per = periods.select("d").unique(maintain_order=True)
    if d.p_inflation_op is None:
        raise ValueError("priced limits: a per-period fee needs p_inflation_op")
    infl = d.p_inflation_op.frame
    infl = infl.collect() if isinstance(infl, pl.LazyFrame) else infl
    left, right = align_join_dtypes(per, infl.select("d", pl.col("value").alias("__i")), ("d",))
    frame = left.join(right, on="d", how="left")
    if frame.get_column("__i").is_null().any():
        missing = frame.filter(pl.col("__i").is_null()).get_column("d").cast(pl.Utf8).to_list()
        raise ValueError(f"priced limits: no inflation_op for period(s) {missing} of a per-period fee")
    bw = getattr(d, "pd_branch_weight", None)
    if bw is not None:
        bw_frame = bw.frame.collect() if isinstance(bw.frame, pl.LazyFrame) else bw.frame
        frame, right = align_join_dtypes(frame, bw_frame.select("d", pl.col("value").alias("__w")), ("d",))
        frame = frame.join(right, on="d", how="left").with_columns(pl.col("__w").fill_null(1.0))
    else:
        frame = frame.with_columns(__w=pl.lit(1.0))
    return Param(("d",), frame.select("d", (pl.col("__i") * pl.col("__w")).alias("value")))
