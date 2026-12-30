"""N-1 security with lines in whole units that the solve can build, retire or extend (``dc_line_switched``).

The flows after an outage depend on which lines are there, which the solve decides.  A line that is not there is a transfer between its two nodes that
makes up for what the network of the factors has wrong (``preprocess/flex_data/_n_1_switched.py`` has the derivation); after each
outage the transfer is another one.  Owns the variables v_n_1_switched_flow, that change, and v_n_1_area_angle, the shift of the angles of a
part of the network that only new lines connect, and the rows n_1_switched_in_service_{forward,back}, n_1_switched_angle_{max,min} and
n_1_area_balance.  The rows n_1_rating_* of the protected lines read the change (:func:`flow_shift`).

An outage and step gets its block of variables and rows (:func:`_cells`) when the model has a row n_1_rating_* of it that depends on them: with
``n_1_rows`` the first chosen one; with the outage of a unit, a storage, a link that leaves the network or a line with a ``large_failure_ratio`` that splits it
where a line has a row or the solve can cut the reserve off, if the block of the outage is written (:mod:`._n_1_injection`); and for its own sake when a retirement can leave what fails as the only way between two parts of the network
(``n_1_switched_block``; with ``n_1_rows`` those of ``n_1_blocks``): the power flow after the outage then has no solution but with nothing on
it, and no rating says so.  A solve without such lines has none of this.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where

from flextool import run_warnings
from flextool.engine.input._axis_enums import join_aligned
from flextool.engine.model import _dc_power_flow, _n_1_injection
from flextool.engine.model._common import _has_rows, _var_view, net_flow
from flextool.engine.preprocess.flex_data._node_power import TOO_MUCH_LOST, most_power, without_real_limit
from flextool.input_derivation._n_1_security import LINK, LINK_ALL_UNITS, LINK_UNIT

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build
    from flextool.engine.preprocess.flex_data import FlexData


def has_feature(d: "FlexData") -> bool:
    return _has_rows(getattr(d, "n_1_switched", None)) or _has_rows(getattr(d, "n_1_switched_injection", None))


def _table(b: "_Build") -> pl.DataFrame:
    """``FlexData.n_1_switched``, with the lines after the outages that reserve replaces (``InjectionPlan.switched``)."""
    parts = [frame for frame in (b.d.n_1_switched, None if b.n_1_injection is None else b.n_1_injection.switched) if _has_rows(frame)]
    return pl.concat(parts)


def _own_blocks(d: "FlexData") -> pl.DataFrame:
    """``(o, d, t, c)``: the blocks that are written for their own sake."""
    steps = d.n_1_case if d.n_1_blocks is None else join_aligned(d.n_1_case, d.n_1_blocks, on=["d", "t"])
    on = ["d", "c"] if d.n_1_blocks is None else ["o", "d", "c"]
    return join_aligned(steps, d.n_1_switched_block, on=on).select("o", "d", "t", "c")


def _cells(b: "_Build") -> pl.DataFrame:
    """``(p, o, d, t, c)``: the switched lines p in the network of each outage o, in the steps in which one of the rows ``b.n_1_rows`` depends on them, those
    of :func:`_own_blocks`, and those of the outages that reserve replaces."""
    keys = ["p", "o", "d", "c"]
    d, rows = b.d, b.n_1_rows
    blocks = []
    if _has_rows(d.n_1_switched_pair) and rows.height > 0:
        blocks.append(join_aligned(join_aligned(rows, d.n_1_case, on=["d", "t"]), d.n_1_switched_pair, on=keys, how="semi").select("o", "d", "t", "c"))
    if _has_rows(d.n_1_switched_block) and (d.n_1_rows is None or _has_rows(d.n_1_blocks)):
        blocks.append(_own_blocks(d))
    if b.n_1_injection is not None and b.n_1_injection.switched.height > 0:
        replaced = b.n_1_injection.switched.select("o", "d", "c").unique().join(b.n_1_injection.written, on=["o", "d", "c"]).select("o", "d", "t", "c")
        blocks.append(replaced)
    if not blocks:
        return pl.DataFrame(schema=dict.fromkeys(("p", "o", "d", "t"), pl.Utf8) | {"c": pl.Int64})
    blocks = pl.concat([block.with_columns(pl.col(c).cast(rows.schema[c]) for c in ("o", "d", "t")) for block in blocks]).unique()
    return join_aligned(blocks, _table(b).select(keys), on=["o", "d", "c"]).select("p", "o", "d", "t", "c").sort("p", "o", "d", "t")


def _warn_of_losses_without_limit(b: "_Build") -> None:
    """W-0418: a plant or a link whose failure can take so much power away that the bounds of the switched lines after it say little, and one whose existing capacity stands for no limit:
    those bounds count what can leave its node (``_node_power``), and something other than a profile could make it give more."""
    plan, links = b.n_1_injection, None if b.d.n_1_switched is None else b.d.n_1_outage.filter(pl.col("kind").is_in([LINK, LINK_UNIT, LINK_ALL_UNITS]))
    parts = []
    if plan is not None and plan.switched.height > 0:
        parts.append(plan.outages.join(plan.switched, on="o", how="semi").join(plan.units, on="o").select(p="p_fail", mw="value"))
    if _has_rows(links):
        parts.append(most_power(b.d, links.select("p").unique()).select("p", mw="most"))
    if not parts:
        return
    most = dict(pl.concat(parts).group_by("p").agg(pl.col("mw").max()).sort("p").iter_rows())
    large, existing = {p for p, mw in most.items() if mw >= TOO_MUCH_LOST}, most.keys() & set(without_real_limit(b.d))
    for size, names in (("its existing capacity stands for no limit", sorted(large & existing)), ("its investment has no limit", sorted(large - existing)),
                        ("its existing stands for none, so what can leave its node counts", sorted(existing - large))):
        if names:
            run_warnings.warn("W-0418", names, per_run=True, size=size, details={p: f"up to {most[p]:.3g} MW" for p in names})


def add_variables(b: "_Build") -> None:
    """The variables of the blocks that ``b.n_1_rows`` need."""
    d = b.d
    if not has_feature(d):
        return
    cells = _cells(b)
    if cells.height == 0:
        return
    b.n_1_switched_cells = cells
    _warn_of_losses_without_limit(b)

    # ─── VAR. ─── v_n_1_switched_flow ────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_switched_flow[p,o,d,t]  free, in units of unit[p,o,d] MW   ∀ (p,d) ∈ dc_line_switched in the network of outage o, p not what fails as a whole,
    #   (o,d,t) with a row n_1_rating_* that depends on it, or of an outage that a retirement can turn into a split (n_1_switched_block)
    # Δu[p,o] = unit[p,o] · v_n_1_switched_flow[p,o] = the transfer u of line p after outage o less that before it;  u = −f_p of a new line, susceptance ·
    # Δangle − f_p of one that exists.  For the failing line itself (p = o, one of its circuits, the share a of it) u after the outage less (1 − a) · u before
    # it when the line exists (the factors take the share a of its flow and of its u away), and u after it less u before it when it is new.
    # What outage o changes in the power that a line takes from its first node and brings to its second, against the network of the
    # factors.  Always per solve step.
    # unit = the power of two from the most that Δu can be (n_1_switched): a coefficient below small_number_threshold, which the build makes 0, then
    # stands for no more than that many MW.  The most is b[p] · the change of an angle difference, 1e6 MW for a line with a reactance of 1e-5, so that a factor of 1e-4
    # is 100 MW.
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
    """Σ_q *column*[p,o,q] · Δu[q,o] on the *rows* ``(p, o, d, t)``, MW, open dims (p, o, d, t)."""
    from flextool.engine.model._n_1_security import coefficient

    unit = _table(b).select("o", "d", "c", "unit", p_switched=pl.col("p").cast(b.d.n_1_switched_factor.schema["p_switched"]))
    table = join_aligned(b.d.n_1_switched_factor, unit, on=["p_switched", "o", "d", "c"]).with_columns(pl.col(column) * pl.col("unit"))
    factor = coefficient(b.d, rows, column, table, ("p_switched",))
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
    from flextool.engine.model._n_1_security import coefficient, flow_after, flow_lost, multiple_of_rows

    m, d, table = b.m, b.d, _table(b)
    cells = b.n_1_switched_cells.select("p", "o", "d", "t")

    def of_line(column: str) -> Param:
        return coefficient(d, cells, column, table)

    # ─── EQ. ─── n_1_switched_in_service_forward / n_1_switched_in_service_back ──
    # ─────────────────────────────────────────────────────────────────────────
    # ± (own[p,o,d] · f[p,d,t] + factor[p,o,d] · f[o,d,t] + Σ_q flow[p,o,q,d] · Δu[q,o,d,t])
    #   ≤ most_flow[p,o,d] · v_line_in_service[p,d]        ∀ (p,o,d,t) of v_n_1_switched_flow      (+: forward, −: back)
    #   f as in n_1_rating_*;  Δu = unit · v_n_1_switched_flow;  own, factor, most_flow: n_1_switched, flow: n_1_switched_factor, in the case of the step
    #   most_flow = the most that p can carry before the outage (capacity · availability, at most susceptance · 2 · the bound of v_angle) + the most
    #     that the outage moves (the same of what fails)
    # Both sides times a power of two where the build would lose a factor of f[o] that matters (_n_1_security.multiple_of_rows), as in the rows below.
    # After an outage that takes power from the network the flow also has + Σ_n s · (Φ[p,n] − Φ[p,u]) · unit[o] · v_n_1_deployed[o,n], for a line that exists, and what the
    # outage moves is its largest loss (InjectionPlan.switched, .deployed).
    # A line that is not there carries nothing after an outage, not even at the price of an overload.  most_flow is no rating: no flow
    # reaches it, since what an outage moves changes the flow of no line by more than itself.
    multiple = multiple_of_rows(b, cells, table, ("factor", "angle_factor"))

    def whole_row(terms: dict) -> dict:
        return terms if multiple is None else {key: term * multiple for key, term in terms.items()}

    in_service = b.v_line_in_service * of_line("most_flow")
    after = flow_after(b, cells, table=table) | _n_1_injection.shift_of_switched(b, "flow")
    for name, sign in (("n_1_switched_in_service_forward", 1.0), ("n_1_switched_in_service_back", -1.0)):
        m.add_cstr(name, over=cells, sense="<=", lhs_terms=whole_row({**{key: term * sign for key, term in after.items()}, "in_service": -in_service}),
                   rhs_terms={"zero": 0.0})

    # ─── EQ. ─── n_1_switched_angle_max / n_1_switched_angle_min ─────────────
    # ─────────────────────────────────────────────────────────────────────────
    # ± (angle_own[p,o,d] · (susceptance[p] · (v_angle[s,d,t] − v_angle[k,d,t]) − f[p,d,t]) + angle_factor[p,o,d] · f[o,d,t]
    #    + Σ_q angle[p,o,q,d] · Δu[q,o,d,t] + angle_own[p,o,d] · susceptance[p] · Σ_n leaves[p,n,d] · v_n_1_area_angle[n,o,d,t])
    #   ≤ big_m[p,o,d] · (1 − v_line_in_service[p,d])      ∀ (p,o,d,t) of v_n_1_switched_flow      (+: _max, −: _min)
    #   (s,k) = the nodes of p;  leaves = 1 for the area of s, −1 for that of k (n_1_switched_area);  angle_own, angle_factor, big_m: n_1_switched
    #   big_m = p_dc_line_big_m + susceptance · the most that the outage moves · the largest reactance between the nodes of what fails, whatever
    #     else is built (preprocess/flex_data/_n_1_switched._Case._bounds)
    # After an outage that takes power from the network: + Σ_n s · (Φ[p,n] − Φ[p,u]) · unit[o] · v_n_1_deployed[o,n], for a new line: what the reserve does to its angles.
    # In brackets: susceptance · the angle difference of p after the outage − its flow after it.  A line that is there follows the angles after the
    # outage too; one that is not leaves them free.
    lines = join_aligned(_dc_power_flow.dc_arcs_frame(d), cells.select("p").unique(), on="p", how="semi")
    at_source, at_sink = _dc_power_flow.angles_at_ends(b, lines)
    own = d.p_connection_susceptance * of_line("angle_own")
    left = {"at_source": Sum(at_source * own, over=("source",)), "at_sink": -Sum(at_sink * own, over=("sink",)),
            "flow": -Sum(Where(net_flow(b, lines), lines) * d.p_unitsize * of_line("angle_own"), over=("source", "sink")),
            **flow_lost(b, of_line("angle_factor")), **_shift(b, cells, "angle"), **_n_1_injection.shift_of_switched(b, "angle")}
    big_m = of_line("big_m")
    if b.v_n_1_area_angle is not None:
        leaves = _of_areas(b)
        left["area"] = Sum(b.v_n_1_area_angle * leaves * d.p_connection_susceptance * of_line("angle_own"), over=("n",))
    for name, sign in (("n_1_switched_angle_max", 1.0), ("n_1_switched_angle_min", -1.0)):
        m.add_cstr(name, over=cells, sense="<=", lhs_terms=whole_row({**{key: term * sign for key, term in left.items()}, "in_service": b.v_line_in_service * big_m}),
                   rhs_terms=whole_row({"bound": big_m}))
    if b.v_n_1_area_angle is None:
        return

    # ─── EQ. ─── n_1_area_balance ────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_p leaves[p,n,d] · Δu[p,o,d,t] + Σ_{n'} s · (1 where n' is in the area − 1 where u is) · unit[o] · v_n_1_deployed[o,n',d,t] = 0      ∀ (n,o,d,t) of v_n_1_area_angle
    #   Δu = unit · v_n_1_switched_flow;  the second sum only of an outage that takes power from the network at u (InjectionPlan.to_area; s = −1 for downward reserve)
    # An outage inside an area changes nothing of what the area needs from the others: the changes of the new lines between them add up to 0.  Reserve that is
    # deployed in one area for the loss in another goes over these lines.
    m.add_cstr("n_1_area_balance", over=b.v_n_1_area_angle.frame.select("n", "o", "d", "t"), sense="==",
               lhs_terms={"change": Sum(b.v_n_1_switched_flow * of_line("unit") * leaves, over=("p",)), **_n_1_injection.into_area(b)}, rhs_terms={"zero": 0.0})


def _of_areas(b: "_Build") -> Param:
    """``leaves[p,n,d]``, or per step when the lines in service change within a period."""
    d = b.d
    areas = d.n_1_switched_area
    if int(d.n_1_case["c"].max()) == 0:
        return Param(("p", "n", "d"), areas.select("p", "n", "d", "value"))
    return Param(("p", "n", "d", "t"), join_aligned(d.n_1_case, areas, on=["d", "c"]).select("p", "n", "d", "t", "value"))


__all__ = ["add_constraints", "add_variables", "flow_shift", "has_feature"]
