"""N-1 security with lines in whole units that the solve can build, retire or extend (``dc_line_switched``).

The flows after an outage depend on which lines are there, which the solve decides.  A line that is not there is a transfer between its two nodes that
makes up for what the network of the factors has wrong (``preprocess/flex_data/_n_1_switched.py`` has the derivation); after each
outage the transfer is another one.  Owns the variables v_n_1_switched_flow, that change, and v_n_1_area_angle, the shift of the angles of a
part of the network that only new lines connect, and the rows n_1_switched_in_service_{forward,back}, n_1_switched_angle_{max,min} and
n_1_area_balance.  The rows n_1_rating_* of the protected lines read the change (:func:`flow_shift`).

An outage and step gets its block of variables and rows when the model has a row n_1_rating_* of it that depends on them (:func:`_cells`): with
``n_1_rows`` the first chosen one.  A solve without such lines has none of this.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where

from flextool.engine.input._axis_enums import join_aligned
from flextool.engine.model import _dc_power_flow
from flextool.engine.model._common import _has_rows, _var_view, net_flow

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build
    from flextool.engine.preprocess.flex_data import FlexData


def has_feature(d: "FlexData") -> bool:
    return _has_rows(getattr(d, "n_1_switched", None))


def _cells(d: "FlexData", rows: pl.DataFrame) -> pl.DataFrame:
    """``(p, o, d, t, c)``: the switched lines p in the network of each outage o, in the steps in which one of the *rows* ``(p, o, d, t)`` depends on them."""
    keys = ["p", "o", "d", "c"]
    blocks = (join_aligned(join_aligned(rows, d.n_1_case, on=["d", "t"]), d.n_1_switched_pair, on=keys, how="semi").select("o", "d", "t", "c").unique())
    return join_aligned(blocks, d.n_1_switched.select(keys), on=["o", "d", "c"]).select("p", "o", "d", "t", "c").sort("p", "o", "d", "t")


def add_variables(b: "_Build") -> None:
    """The variables of the blocks that ``b.n_1_rows`` need."""
    d = b.d
    if not has_feature(d) or b.n_1_rows.height == 0:
        return
    cells = _cells(d, b.n_1_rows)
    if cells.height == 0:
        return
    b.n_1_switched_cells = cells

    # ─── VAR. ─── v_n_1_switched_flow ────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_switched_flow[p,o,d,t]  free, MW   ∀ (p,d) ∈ dc_line_switched in the network of outage o, p not what fails as a whole, (o,d,t) with a
    #   row n_1_rating_* that depends on it
    # Δu[p,o] = the transfer u of line p after outage o less that before it;  u = −f_p of a new line, susceptance · Δangle − f_p of one that exists.
    # What outage o changes in the power that a line takes from its first node and brings to its second, against the network of the
    # factors.  Always per solve step.
    b.v_n_1_switched_flow = b.m.add_var("v_n_1_switched_flow", ("p", "o", "d", "t"), cells.select("p", "o", "d", "t"), lower=float("-inf"))
    if not _has_rows(d.n_1_switched_area):
        return

    # ─── VAR. ─── v_n_1_area_angle ───────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_area_angle[n,o,d,t]  free, radians   ∀ areas n (the first node of a part of the network without the new lines) that a line p of the
    #   block of (o,d,t) leaves or enters, but for one area of each network (n_1_switched_area)
    # Shift of all angles of the area after outage o, against the change that its own lines give them.
    index = join_aligned(cells, d.n_1_switched_area, on=["p", "d", "c"]).select("n", "o", "d", "t").unique().sort("n", "o", "d", "t")
    if index.height > 0:
        b.v_n_1_area_angle = b.m.add_var("v_n_1_area_angle", ("n", "o", "d", "t"), index, lower=float("-inf"))


def _shift(b: "_Build", rows: pl.DataFrame, column: str) -> dict:
    """Σ_q *column*[p,o,q] · Δu[q,o] on the *rows* ``(p, o, d, t)``, open dims (p, o, d, t)."""
    from flextool.engine.model._n_1_security import coefficient

    factor = coefficient(b.d, rows, column, b.d.n_1_switched_factor, ("p_switched",))
    factor = Param(factor.dims, factor.frame.filter(pl.col("value") != 0.0))
    if factor.frame.height == 0:
        return {}
    return {"switched": Sum(_var_view(b.v_n_1_switched_flow, "__of_line", {"p": "p_switched"}) * factor, over=("p_switched",))}


def flow_shift(b: "_Build", rows: pl.DataFrame) -> dict:
    """What the lines in whole units add to the flow of line p after outage o, MW, open dims (p, o, d, t)."""
    return {} if b.v_n_1_switched_flow is None else _shift(b, rows, "flow")


def add_constraints(b: "_Build") -> None:
    """The rows of the blocks: a line that is there follows the angles after the outage, one that is not carries nothing."""
    if b.v_n_1_switched_flow is None:
        return
    from flextool.engine.model._n_1_security import coefficient, flow_after, flow_lost

    m, d, table = b.m, b.d, b.d.n_1_switched
    cells = b.n_1_switched_cells.select("p", "o", "d", "t")

    def of_line(column: str) -> Param:
        return coefficient(d, cells, column, table)

    # ─── EQ. ─── n_1_switched_in_service_forward / n_1_switched_in_service_back ──
    # ─────────────────────────────────────────────────────────────────────────
    # ± (own[p,o,d] · f[p,d,t] + factor[p,o,d] · f[o,d,t] + Σ_q flow[p,o,q,d] · v_n_1_switched_flow[q,o,d,t])
    #   ≤ most_flow[p,o,d] · v_line_in_service[p,d]        ∀ (p,o,d,t) of v_n_1_switched_flow      (+: forward, −: back)
    #   f as in n_1_rating_*;  own, factor, most_flow: n_1_switched, flow: n_1_switched_factor, in the case of the step
    #   most_flow = the most that p can carry before the outage (capacity · availability, at most susceptance · 2 · the bound of v_angle) + the most
    #     that the outage moves (the same of what fails)
    # A line that is not there carries nothing after an outage, not even at the price of an overload.  most_flow is no rating: no flow
    # reaches it, since what an outage moves changes the flow of no line by more than itself.
    in_service = b.v_line_in_service * of_line("most_flow")
    after = flow_after(b, cells, table=table)
    for name, sign in (("n_1_switched_in_service_forward", 1.0), ("n_1_switched_in_service_back", -1.0)):
        m.add_cstr(name, over=cells, sense="<=", lhs_terms={**{key: term * sign for key, term in after.items()}, "in_service": -in_service},
                   rhs_terms={"zero": 0.0})

    # ─── EQ. ─── n_1_switched_angle_max / n_1_switched_angle_min ─────────────
    # ─────────────────────────────────────────────────────────────────────────
    # ± (angle_own[p,o,d] · (susceptance[p] · (v_angle[s,d,t] − v_angle[k,d,t]) − f[p,d,t]) + angle_factor[p,o,d] · f[o,d,t]
    #    + Σ_q angle[p,o,q,d] · v_n_1_switched_flow[q,o,d,t] + susceptance[p] · Σ_n leaves[p,n,d] · v_n_1_area_angle[n,o,d,t])
    #   ≤ big_m[p,o,d] · (1 − v_line_in_service[p,d])      ∀ (p,o,d,t) of v_n_1_switched_flow      (+: _max, −: _min)
    #   (s,k) = the nodes of p;  leaves = 1 for the area of s, −1 for that of k (n_1_switched_area);  angle_own, angle_factor, big_m: n_1_switched
    #   big_m = p_dc_line_big_m + susceptance · the most that the outage moves · the largest reactance between the nodes of what fails, whatever
    #     else is built (preprocess/flex_data/_n_1_switched._Case._bounds)
    # In brackets: susceptance · the angle difference of p after the outage − its flow after it.  A line that is there follows the angles after the
    # outage too; one that is not leaves them free.
    lines = join_aligned(_dc_power_flow.dc_arcs_frame(d), cells.select("p").unique(), on="p", how="semi")
    at_source, at_sink = _dc_power_flow.angles_at_ends(b, lines)
    own = d.p_connection_susceptance * of_line("angle_own")
    left = {"at_source": Sum(at_source * own, over=("source",)), "at_sink": -Sum(at_sink * own, over=("sink",)),
            "flow": -Sum(Where(net_flow(b, lines), lines) * d.p_unitsize * of_line("angle_own"), over=("source", "sink")),
            **flow_lost(b, of_line("angle_factor")), **_shift(b, cells, "angle")}
    big_m = of_line("big_m")
    if b.v_n_1_area_angle is not None:
        leaves = _of_areas(b)
        left["area"] = Sum(b.v_n_1_area_angle * leaves * d.p_connection_susceptance, over=("n",))
    for name, sign in (("n_1_switched_angle_max", 1.0), ("n_1_switched_angle_min", -1.0)):
        m.add_cstr(name, over=cells, sense="<=", lhs_terms={**{key: term * sign for key, term in left.items()}, "in_service": b.v_line_in_service * big_m},
                   rhs_terms={"bound": big_m})
    if b.v_n_1_area_angle is None:
        return

    # ─── EQ. ─── n_1_area_balance ────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_p leaves[p,n,d] · v_n_1_switched_flow[p,o,d,t] = 0      ∀ (n,o,d,t) of v_n_1_area_angle
    # An outage inside an area changes nothing of what the area needs from the others: the changes of the new lines between them add up to 0.
    m.add_cstr("n_1_area_balance", over=b.v_n_1_area_angle.frame.select("n", "o", "d", "t"), sense="==",
               lhs_terms={"change": Sum(b.v_n_1_switched_flow * leaves, over=("p",))}, rhs_terms={"zero": 0.0})


def _of_areas(b: "_Build") -> Param:
    """``leaves[p,n,d]``, or per step when the lines in service change within a period."""
    d = b.d
    areas = d.n_1_switched_area
    if int(d.n_1_case["c"].max()) == 0:
        return Param(("p", "n", "d"), areas.select("p", "n", "d", "value"))
    return Param(("p", "n", "d", "t"), join_aligned(d.n_1_case, areas, on=["d", "c"]).select("p", "n", "d", "t", "value"))


__all__ = ["add_constraints", "add_variables", "flow_shift", "has_feature"]
