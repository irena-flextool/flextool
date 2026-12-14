"""Loss of load shared in proportion to demand where its placement costs nothing.

Every node's upward balance slack (vq_state_up, loss of load) is priced by its own penalty_up, and nodes usually
share the same penalty, so a shortage that the network can move freely has many optimal placements.  This module
bounds each slack by L[d,t] × the node's demand in the step and prices L, the largest relative shortage, at a tiny
fraction of the penalty: among the placements of equal real cost the LP picks the one with the smallest largest
ratio, which spreads the shortage in proportion to demand.  Totals and every real cost are unchanged (L has no
upper bound, so no placement feasible before is cut off).

Owns the variable v_loss_of_load_share, the rows lossOfLoadShare and the objective term loss_of_load_share.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where
from polar_high.engine import Expr

from flextool.engine.input._axis_enums import align_join_dtypes

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build

#: The tie-break weight relative to the loss-of-load penalty: moving 1 MWh of shortage changes the objective by at
#: least LOSS_OF_LOAD_SHARE_WEIGHT × penalty_up.  10× above HiGHS' default dual feasibility tolerance (1e-7)
#: relative to the penalty (autoscale keeps the penalties near the top of the cost range), far below any cost a
#: modeller sets on purpose.
LOSS_OF_LOAD_SHARE_WEIGHT = 1e-6


def share_rows(b: _Build) -> pl.DataFrame | None:
    """``(n, d, t, value)``: the cells of vq_state_up whose node has demand in a step where at least two nodes
    have, value = the demand D = −inflow > 0 (MWh in the step, the inflow of the node balance row); None without
    any.  A step with one demand node has nothing to share.

        LS = { (n,d,t) ∈ vq_state_up : inflow[n,d,t] < 0, |{n′ : (n′,d,t) ∈ vq_state_up, inflow[n′,d,t] < 0}| ≥ 2 }"""
    if b.vq_state_up is None:
        return None
    return _rows_of(b.vq_state_up.frame.select("n", "d", "t"), b.d)


def _rows_of(cells: pl.DataFrame, d) -> pl.DataFrame | None:
    """:func:`share_rows` of the vq_state_up cells ``cells`` (n, d, t)."""
    if cells.height == 0 or d.p_inflow is None:
        return None
    inflow = d.p_inflow.frame.select("n", "d", "t", "value").filter(pl.col("value") < 0.0)
    cells, inflow = align_join_dtypes(cells, inflow, ("n", "d", "t"))
    rows = (cells.join(inflow, on=["n", "d", "t"], how="inner")
            .with_columns(value=-pl.col("value"))
            .filter(pl.len().over("d", "t") >= 2)
            .sort("n", "d", "t"))
    return rows if rows.height > 0 else None


def add_variables(b: _Build) -> None:
    """Declare v_loss_of_load_share in the steps where two or more nodes with an upward slack have demand."""
    rows = share_rows(b)
    if rows is None:
        return
    b.loss_of_load_share_rows = rows

    # ─── VAR. ─── v_loss_of_load_share ───────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_loss_of_load_share[d,t] ≥ 0   ∀ (d,t) ∈ LS_dt
    #   LS = { (n,d,t) ∈ vq_state_up : inflow[n,d,t] < 0 } without the (d,t) where only one node is in it
    #   (balance nodes with penalty_method ≠ off, period and coarse nodes included, stochastic branches by their own
    #   d);   LS_dt = the (d,t) of LS
    # The largest relative shortage of the step: loss of load over demand, of the node where it is largest.  One
    # value per step over all nodes; no upper bound, so it never limits the slacks, it only prices their spread.
    b.v_loss_of_load_share = b.m.add_var("v_loss_of_load_share", ("d", "t"),
                                         rows.select("d", "t").unique().sort("d", "t"), lower=0.0)


def add_constraints(b: _Build) -> None:
    """Bound every node's loss of load by L × its demand."""
    rows = b.loss_of_load_share_rows
    if rows is None:
        return
    d = b.d

    # ─── EQ. ─── lossOfLoadShare ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # vq_state_up[n,d,t]·Δt[d,t] − D[n,d,t]·v_loss_of_load_share[d,t] ≤ 0
    #   ∀ (n,d,t) ∈ LS;   D[n,d,t] = −inflow[n,d,t] (MWh, > 0 on LS);   Δt = step_duration[d,t]
    # The loss of load of a node in a step is at most the step's largest relative shortage times the node's
    # demand.  With the tie-break price on v_loss_of_load_share (OBJ. loss_of_load_share), equally priced loss of
    # load that the network can move is spread over the nodes in proportion to their demand.  A node without
    # demand in the step (inflow ≥ 0) or without an upward slack has no row, nor has a step with one demand node.
    over = rows.select("n", "d", "t")
    b.m.add_cstr(
        "lossOfLoadShare",
        over      = over,
        sense     = "<=",
        lhs_terms = {"slack": Where(b.vq_state_up, over) * d.p_step_duration,
                     "share": -(b.v_loss_of_load_share * Param(("n", "d", "t"), rows))},
        rhs_terms = {},
    )


def _price_frame(rows: pl.DataFrame, d) -> pl.DataFrame:
    """``(d, t, value)``: ε · P[d,t] · Dsum[d,t] of the rows ``rows`` (CUR per unit of v_loss_of_load_share, before
    the event weight)."""
    pen = d.p_penalty_up.frame.select("n", "d", "t", "value").rename({"value": "pen"})
    keyed, pen = align_join_dtypes(rows, pen, ("n", "d", "t"))
    priced = keyed.join(pen, on=["n", "d", "t"], how="left").with_columns(pl.col("pen").fill_null(0.0))
    ncs = d.p_node_capacity_for_scaling
    if ncs is not None:
        scale = ncs.frame.select("n", "d", "value").rename({"value": "ncs"})
        priced, scale = align_join_dtypes(priced, scale, ("n", "d"))
        priced = (priced.join(scale, on=["n", "d"], how="left")
                  .with_columns(pen=pl.col("pen") * pl.col("ncs").fill_null(1.0)))
    return (priced.group_by(["d", "t"])
            .agg(pl.col("value").sum().alias("dsum"), pl.col("pen").min().alias("p"))
            .sort("d", "t")
            .select("d", "t", value=LOSS_OF_LOAD_SHARE_WEIGHT * pl.col("p").clip(lower_bound=0.0) * pl.col("dsum")))


def _tiebreak_price(b: _Build) -> Param:
    """``(d, t)``: ε · P[d,t] · Dsum[d,t] as a Param (:func:`_price_frame`)."""
    return Param(("d", "t"), _price_frame(b.loss_of_load_share_rows, b.d))


def _times(left: pl.DataFrame, param, on: tuple[str, ...]) -> pl.DataFrame:
    """``left`` (…, value) × ``param`` (on…, value), inner joined as a Param product."""
    right = param.frame.select(*on, pl.col("value").alias("_f"))
    left, right = align_join_dtypes(left, right, on)
    return (left.join(right, on=list(on), how="inner")
            .with_columns(value=pl.col("value") * pl.col("_f")).drop("_f"))


def tiebreak_cost(sol, d) -> float:
    """The value of OBJ. loss_of_load_share in the solution ``sol`` of the LP built from ``d`` (currency, without
    the objective scale): Σ ε·P·Dsum·w_ev·v_loss_of_load_share.  0 when the LP has no v_loss_of_load_share.  The
    output writer leaves it out of the reported objective, which then holds the costs alone."""
    try:
        share = sol.value("v_loss_of_load_share")
        cells = sol.value("vq_state_up")
    except (KeyError, ValueError):
        return 0.0
    if share is None or cells is None or share.height == 0:
        return 0.0
    rows = _rows_of(cells.select("n", "d", "t"), d)
    if rows is None:
        return 0.0
    priced = _price_frame(rows, d)
    priced = _times(priced, d.p_timestep_weight, ("d", "t"))
    priced = _times(priced, d.p_inflation_op, ("d",))
    period_share = Param(("d",), d.p_period_share.frame.select("d", value=1.0 / pl.col("value")))
    priced = _times(priced, period_share, ("d",))
    if d.pdt_branch_weight is not None:
        priced = _times(priced, d.pdt_branch_weight, ("d", "t"))
    priced = _times(priced, Param(("d", "t"), share.select("d", "t", "value")), ("d", "t"))
    return float(priced["value"].sum())


def objective_terms(b: _Build) -> Expr | None:
    """The tie-break price on the largest relative shortage."""
    if b.loss_of_load_share_rows is None:
        return None

    # ─── OBJ. ─── loss_of_load_share ─────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{(d,t) ∈ LS_dt} ε · P[d,t] · Dsum[d,t] · w_ev[d,t] · v_loss_of_load_share[d,t]
    #   ε = 1e-6;   Dsum[d,t] = Σ_{n:(n,d,t) ∈ LS} D[n,d,t] (MWh)
    #   P[d,t] = max(0, min_{n:(n,d,t) ∈ LS} penalty_up[n,d,t]·ncs[n,d])   (ncs = node_capacity_for_scaling, 1 when
    #   absent);   w_ev = timestep_weight · inflation_op / period_share · branch_weight
    # Tie-break among placements of loss of load of equal real cost.  With every short node able to share,
    # L·Dsum is the total loss of load (MWh), so the term is ε × its penalty cost; moving 1 MWh of shortage out of
    # the nodes at the largest ratio saves at least ε·P, which no real cost difference of that size is traded
    # against.  More loss of load in total costs the full penalty, so totals never change.
    return Sum(b.v_loss_of_load_share * _tiebreak_price(b) * b.ev_factor)
