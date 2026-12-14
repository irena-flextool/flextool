"""Loss of load shared in proportion to demand where its placement costs nothing.

Every node's upward balance slack (vq_state_up, loss of load) is priced by its own penalty_up, and nodes usually
share the same penalty, so a shortage that the network can move freely has many optimal placements.  This module
bounds each slack by L[d,t] × the node's demand in the step plus an unshared part, and prices L, the largest relative
shortage, and the unshared part at tiny fractions of the penalty: among the placements of equal real cost the LP
picks the one with the smallest largest ratio, which spreads the shortage in proportion to demand.  The unshared
part caps the tie-break at κ·ε·P per MWh wherever L would cost more (a node with little demand, a shortage larger
than the node's own demand, a congested pocket with a small share of the step's demand), so the tie-break never
weighs more than that against a real cost.  No placement feasible before is cut off (L and the unshared part have
no upper bound).

Owns the variables v_loss_of_load_share and v_loss_of_load_unshared, the rows lossOfLoadShare and the objective
term loss_of_load_share.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where
from polar_high.engine import Expr

from flextool.engine.input._axis_enums import align_join_dtypes

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build

#: ε, the tie-break weight of the shared shortage relative to the loss-of-load penalty: with every short node able to
#: share, moving 1 MWh of shortage changes the objective by ε × penalty_up.  10× above HiGHS' default dual
#: feasibility tolerance (1e-7) relative to the penalty (autoscale keeps the penalties near the top of the cost range).
LOSS_OF_LOAD_SHARE_WEIGHT = 1e-6
#: κ, the price of the unshared shortage relative to ε: the tie-break never weighs more than κ·ε·P per MWh, and a
#: group of nodes holding more than 1/κ of the step's demand still shares through L.
LOSS_OF_LOAD_UNSHARED_FACTOR = 10.0
#: A node whose demand in a step is below this share of the step's largest demand gets no row: its demand is noise
#: (e.g. a net load that is almost 0), and its coefficient would stretch the column of L.
LOSS_OF_LOAD_SHARE_MIN_DEMAND = 1e-6


def share_rows(b: _Build) -> pl.DataFrame | None:
    """``(n, d, t, value, pen)``: the rows of lossOfLoadShare, value = the demand D = −inflow (MWh in the step, the
    inflow of the node balance row), pen = penalty_up × node_capacity_for_scaling; None without any.

        LS = { (n,d,t) ∈ vq_state_up : D[n,d,t] ≥ 1e-6 · max_{n′} D[n′,d,t] > 0, pen[n,d,t] > 0 }, without the (d,t)
             with fewer than two such nodes (one node has nothing to share)"""
    if b.vq_state_up is None:
        return None
    return _rows_of(b.vq_state_up.frame.select("n", "d", "t"), b.d)


def _rows_of(cells: pl.DataFrame, d) -> pl.DataFrame | None:
    """:func:`share_rows` of the vq_state_up cells ``cells`` (n, d, t)."""
    if cells.height == 0 or d.p_inflow is None:
        return None
    inflow = d.p_inflow.frame.select("n", "d", "t", "value").filter(pl.col("value") < 0.0)
    cells, inflow = align_join_dtypes(cells, inflow, ("n", "d", "t"))
    rows = cells.join(inflow, on=["n", "d", "t"], how="inner").with_columns(value=-pl.col("value"))
    pen = d.p_penalty_up.frame.select("n", "d", "t", pl.col("value").alias("pen"))
    rows, pen = align_join_dtypes(rows, pen, ("n", "d", "t"))
    rows = rows.join(pen, on=["n", "d", "t"], how="left").with_columns(pl.col("pen").fill_null(0.0))
    ncs = d.p_node_capacity_for_scaling
    if ncs is not None:
        scale = ncs.frame.select("n", "d", pl.col("value").alias("_ncs"))
        rows, scale = align_join_dtypes(rows, scale, ("n", "d"))
        rows = (rows.join(scale, on=["n", "d"], how="left")
                .with_columns(pen=pl.col("pen") * pl.col("_ncs").fill_null(1.0)).drop("_ncs"))
    rows = (rows.filter((pl.col("pen") > 0.0)
                        & (pl.col("value") >= LOSS_OF_LOAD_SHARE_MIN_DEMAND * pl.col("value").max().over("d", "t")))
            .filter(pl.len().over("d", "t") >= 2)
            .select("n", "d", "t", "value", "pen")
            .sort("n", "d", "t"))
    return rows if rows.height > 0 else None


def add_variables(b: _Build) -> None:
    """Declare v_loss_of_load_share and v_loss_of_load_unshared where nodes share (:func:`share_rows`)."""
    rows = share_rows(b)
    if rows is None:
        return
    b.loss_of_load_share_rows = rows

    # ─── VAR. ─── v_loss_of_load_share / v_loss_of_load_unshared ─────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_loss_of_load_share[d,t] ≥ 0     ∀ (d,t) ∈ LS_dt
    # v_loss_of_load_unshared[n,d,t] ≥ 0   ∀ (n,d,t) ∈ LS
    #   LS = { (n,d,t) ∈ vq_state_up : D[n,d,t] ≥ 1e-6 · max_{n′} D[n′,d,t] > 0, pen[n,d,t] > 0 }, without the (d,t)
    #   with fewer than two such nodes;   D = −inflow (MWh);   pen = penalty_up·ncs;   LS_dt = the (d,t) of LS
    #   (balance nodes with penalty_method ≠ off, period and coarse nodes included, stochastic branches by their own d)
    # v_loss_of_load_share: the largest relative shortage of the step (loss of load over demand) among the shortage
    # the nodes share.  v_loss_of_load_unshared: the loss of load of a node beyond that share, MWh.  No upper bounds,
    # so they never limit the slacks, they only price their spread.
    b.v_loss_of_load_share = b.m.add_var("v_loss_of_load_share", ("d", "t"),
                                         rows.select("d", "t").unique().sort("d", "t"), lower=0.0)
    b.v_loss_of_load_unshared = b.m.add_var("v_loss_of_load_unshared", ("n", "d", "t"),
                                            rows.select("n", "d", "t"), lower=0.0)


def add_constraints(b: _Build) -> None:
    """Bound every node's loss of load by L × its demand plus its unshared part."""
    rows = b.loss_of_load_share_rows
    if rows is None:
        return
    d = b.d

    # ─── EQ. ─── lossOfLoadShare ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # vq_state_up[n,d,t]·Δt[d,t] − D[n,d,t]·v_loss_of_load_share[d,t] − v_loss_of_load_unshared[n,d,t] ≤ 0
    #   ∀ (n,d,t) ∈ LS;   D[n,d,t] = −inflow[n,d,t] (MWh);   Δt = step_duration[d,t]
    # The loss of load of a node in a step is at most the step's largest relative shortage times the node's demand,
    # plus its unshared part.  With the tie-break prices (OBJ. loss_of_load_share), equally priced loss of load
    # that the network can move is spread over the nodes in proportion to their demand.  A node without demand in
    # the step (inflow ≥ 0, or below 1e-6 of the step's largest), without an upward slack or with a penalty of 0
    # has no row, nor has a step with only one such node.
    over = rows.select("n", "d", "t")
    b.m.add_cstr(
        "lossOfLoadShare",
        over      = over,
        sense     = "<=",
        lhs_terms = {"slack": Where(b.vq_state_up, over) * d.p_step_duration,
                     "share": -(b.v_loss_of_load_share * Param(("n", "d", "t"), rows.select("n", "d", "t", "value"))),
                     "unshared": -b.v_loss_of_load_unshared},
        rhs_terms = {},
    )


def _step_prices(rows: pl.DataFrame) -> pl.DataFrame:
    """``(d, t, share, unshared)``: ε·P·Dsum (CUR per unit of v_loss_of_load_share) and κ·ε·P (CUR per MWh of
    v_loss_of_load_unshared) of each step, before the event weight; P = the smallest pen, Dsum = Σ D of the rows."""
    eps = LOSS_OF_LOAD_SHARE_WEIGHT
    return (rows.group_by(["d", "t"])
            .agg(pl.col("value").sum().alias("dsum"), pl.col("pen").min().alias("p"))
            .sort("d", "t")
            .select("d", "t", share=eps * pl.col("p") * pl.col("dsum"),
                    unshared=LOSS_OF_LOAD_UNSHARED_FACTOR * eps * pl.col("p")))


def _price(b: _Build, column: str) -> Param:
    """``(d, t)``: the ``column`` price of :func:`_step_prices` as a Param."""
    return Param(("d", "t"), _step_prices(b.loss_of_load_share_rows).select("d", "t", value=pl.col(column)))


def _times(left: pl.DataFrame, param, on: tuple[str, ...]) -> pl.DataFrame:
    """``left`` (…, value) × ``param`` (on…, value), inner joined as a Param product."""
    right = param.frame.select(*on, pl.col("value").alias("_f"))
    left, right = align_join_dtypes(left, right, on)
    return (left.join(right, on=list(on), how="inner")
            .with_columns(value=pl.col("value") * pl.col("_f")).drop("_f"))


def tiebreak_cost(sol, d) -> float:
    """The value of OBJ. loss_of_load_share in the solution ``sol`` of the LP built from ``d`` (currency, without
    the objective scale).  0 when the LP has no v_loss_of_load_share.  The output writer leaves it out of the
    reported objective, which then holds the costs alone."""
    try:
        share = sol.value("v_loss_of_load_share")
        unshared = sol.value("v_loss_of_load_unshared")
        cells = sol.value("vq_state_up")
    except (KeyError, ValueError):
        return 0.0
    if share is None or unshared is None or cells is None or share.height == 0:
        return 0.0
    rows = _rows_of(cells.select("n", "d", "t"), d)
    if rows is None:
        return 0.0
    prices = _step_prices(rows)
    weight = _times(prices.select("d", "t", value=pl.lit(1.0)), d.p_timestep_weight, ("d", "t"))
    weight = _times(weight, d.p_inflation_op, ("d",))
    weight = _times(weight, Param(("d",), d.p_period_share.frame.select("d", value=1.0 / pl.col("value"))), ("d",))
    if d.pdt_branch_weight is not None:
        weight = _times(weight, d.pdt_branch_weight, ("d", "t"))
    weight = Param(("d", "t"), weight)
    shared = _times(_times(prices.select("d", "t", value=pl.col("share")), weight, ("d", "t")),
                    Param(("d", "t"), share.select("d", "t", "value")), ("d", "t"))
    per_mwh = Param(("d", "t"), _times(prices.select("d", "t", value=pl.col("unshared")), weight, ("d", "t")))
    beyond = _times(unshared.select("n", "d", "t", "value"), per_mwh, ("d", "t"))
    return float(shared["value"].sum() + beyond["value"].sum())


def objective_terms(b: _Build) -> Expr | None:
    """The tie-break prices on the largest relative shortage and on the unshared shortage."""
    if b.loss_of_load_share_rows is None:
        return None

    # ─── OBJ. ─── loss_of_load_share ─────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{(d,t) ∈ LS_dt} ε·P[d,t]·w_ev[d,t]·(Dsum[d,t]·v_loss_of_load_share[d,t]
    #                                        + κ·Σ_{n:(n,d,t) ∈ LS} v_loss_of_load_unshared[n,d,t])
    #   ε = 1e-6;   κ = 10;   Dsum[d,t] = Σ_{n:(n,d,t) ∈ LS} D[n,d,t] (MWh);   P[d,t] = min_{n:(n,d,t) ∈ LS} pen[n,d,t]
    #   pen = penalty_up·ncs (ncs = node_capacity_for_scaling, 1 when absent);
    #   w_ev = timestep_weight · inflation_op / period_share · branch_weight
    # Tie-break among placements of loss of load of equal real cost.  1 MWh more shortage costs ε·P·Dsum/D_B through
    # L (D_B: the demand of the nodes at the largest ratio; ε·P when every short node shares) or κ·ε·P unshared,
    # whichever is less, so the tie-break never weighs more than κ·ε·P = 1e-5 × the penalty per MWh against a real
    # cost, and more loss of load in total (the full penalty) never pays.  A group holding more than 1/κ of the step's
    # demand shares through L; a smaller one (a small node, a congested pocket) takes its shortage unshared and does
    # not set L for the rest.
    return (Sum(b.v_loss_of_load_share * _price(b, "share") * b.ev_factor)
            + Sum(b.v_loss_of_load_unshared * _price(b, "unshared") * b.ev_factor))
