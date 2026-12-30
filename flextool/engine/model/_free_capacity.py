"""New AC lines beside a line that splits the network: what they have free counts beside the reserve for its outage.

``FlexData.reserve_free_line`` says which line q can take over a part of the flow of which failing line (or link) f, towards which node u of f
(``preprocess/flex_data/_free_capacity.py``).  After the outage of f it can bring to the side of u, with the flow g that it has before it::

    free[q,u] = rate[q] · capacity[q] − g[q → side of u]          upward reserve: f brought power to u
    free[q,u] = rate[q] · capacity[q] − g[side of u → q]          downward: f took power away from u        rate = availability · post_outage_rating_ratio

0 for a line that is not built, and never negative.  Owns the variable v_free_capacity and the row reserve_free_capacity, for the requirement row of f
(reserveBalance_{up,down}_n_1_eq, :mod:`._reserve`), with N-1 security or without it.  In a solve with N-1 security in which f splits the network
the line is one more provider at its node, and what it brings must fit through the lines there: :mod:`._n_1_injection` has the same terms in its own rows.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where

from flextool.engine.input._axis_enums import keys_utf8
from flextool.engine.model import _capacity, _reserve, _reserve_market
from flextool.engine.model._common import _has_rows, net_flow

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build
    from flextool.engine.preprocess.flex_data import FlexData

_ROW = ["r", "ud", "g", "p_fail"]


def _members(d: "FlexData") -> pl.DataFrame:
    """``(r, ud, g, p_fail, u, p, node, d, t)`` (Utf8): the lines p with free capacity for each requirement of f with a ``large_failure_ratio`` at its node u."""
    failing = _reserve._n_1_failing(d, _reserve._group_nodes(d))
    ratios = pl.concat([keys_utf8(part["lfr_g"].select("r", "ud", "g", p_fail="p", n="n")) for part in failing.values()]) if failing else None
    if ratios is None:
        return pl.DataFrame(schema=dict.fromkeys((*_ROW, "u", "p", "node", "d", "t"), pl.Utf8))
    return d.reserve_free_line.join(ratios, on=["p_fail", "n"]).select(*_ROW, "p", "node", "d", "t", u="n").sort(*_ROW, "u", "p", "d", "t")


def of_outages(d: "FlexData", steps: pl.DataFrame) -> pl.DataFrame:
    """``(o, d, c, p, n)``: the lines p with free capacity after the outages of *steps* ``(o, p_fail, u, d, t, c)`` that end at the node n on the side of u."""
    if d.reserve_free_line is None:
        return pl.DataFrame(schema={"o": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "p": pl.Utf8, "n": pl.Utf8})
    return steps.join(d.reserve_free_line.rename({"n": "u"}), on=["p_fail", "u", "d", "t"]).select("o", "d", "c", "p", n="node").unique()


def _on_axes(b: "_Build", frame: pl.DataFrame, *text: str) -> pl.DataFrame:
    """*frame* with the dtypes of the model's axes (``o`` and ``u`` stay Utf8, and the columns *text*)."""
    d = b.d
    like = {"p": d.p_unitsize.frame.schema["p"], "p_fail": d.p_unitsize.frame.schema["p"], "source": d.process_source_sink.schema["source"],
            "sink": d.process_source_sink.schema["sink"], "n": d.group_node.schema["n"], "g": d.reserve_upDown_group.schema["g"],
            **{c: d.reserve_upDown_group.schema[c] for c in ("r", "ud")}, "d": d.dt.schema["d"], "t": d.dt.schema["t"]}
    return frame.with_columns(pl.col(c).cast(like[c]) for c in frame.columns if c in like and c not in text)


def terms(b: "_Build", cells: pl.DataFrame, target: tuple[str, ...], tag: str) -> tuple[dict, dict]:
    """``(terms, constants)``: Σ_p free[p, node, d, t] of the *cells* ``(*target, ud, p, node, d, t)``, MW, open dims *target* (a node ``n`` of it stays Utf8), d, t.  The constants are what is there
    before the solve decides.  *tag* keeps the variable views of the callers apart."""
    if cells.height == 0:
        return {}, {}
    d, dims = b.d, (*target, "d", "t")
    lines = _on_axes(b, cells.select("p").unique().sort("p"))
    rate = keys_utf8(d.p_reserve_free_rate.frame, ["p", "d", "t"]).join(
        keys_utf8(d.p_unitsize.frame, ["p"]).rename({"value": "size"}), on="p").select("p", "d", "t", value=pl.col("value") * pl.col("size"))
    of_cell = cells.select(*target, "p", "d", "t").join(rate, on=["p", "d", "t"]).sort(*target, "p", "d", "t")
    counted = Param(("p", *dims), _on_axes(b, of_cell, "n"))
    out, constants = {}, {}
    invested, retired = _capacity.process_in_service(b, lines, f"_free{tag}")
    if invested is not None:
        out["free_built"] = Sum(invested * counted, over=("p",))
    if retired is not None:
        out["free_retired"] = -Sum(retired * counted, over=("p",))
    if b.cap.existing_count_p is not None:
        there = of_cell.join(keys_utf8(b.cap.existing_count_p.frame, ["p", "d"]).select("p", "d", count="value"), on=["p", "d"]).group_by(dims).agg(
            value=(pl.col("value") * pl.col("count")).sum()).filter(pl.col("value") != 0.0).sort(dims)
        if there.height > 0:
            constants["free_there"] = Param(dims, _on_axes(b, there, "n"))
    # The flow before the outage: into the side of u (up), out of it (down).
    arcs = keys_utf8(d.process_source_sink.select("p", "source", "sink"), ["p", "source", "sink"]).unique()
    into = pl.when(pl.col("sink") == pl.col("node")).then(1.0).otherwise(-1.0) * pl.when(pl.col("ud") == "down").then(-1.0).otherwise(1.0)
    on_arc = _on_axes(b, cells.join(arcs, on="p").select("p", "source", "sink", *dims, value=into).sort("p", "source", "sink", *dims), "n")
    flow = net_flow(b, on_arc.select("p", "source", "sink").unique()) * d.p_unitsize
    out["free_used"] = -Sum(flow * Param(("p", "source", "sink", *dims), on_arc), over=("p", "source", "sink"))
    return out, constants


def add_variables(b: "_Build") -> None:
    if not _has_rows(b.d.reserve_free_line) or b.v_flow is None:
        return
    rows = _reserve_market.requirement_over(b.d, _on_axes(b, _members(b.d).select(*_ROW, "d", "t").unique().sort(*_ROW, "d", "t")))
    if rows.height == 0:
        return

    # ─── VAR. ─── v_free_capacity ────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_free_capacity[r,ud,g,f,d,t] ≥ 0   ∀ failing lines f whose outage splits the network, (r,ud,g) = the requirements that cover it, with a new line in
    #   whole units beside f (reserve_free_line)
    # What new lines that join the same two sides can take over of the flow of f after its outage, MW: it counts beside the reserve for
    # this failure, in reserveBalance_{up,down}_n_1_eq.  At most reserve_free_capacity.  No cost.
    b.v_free_capacity = b.m.add_var("v_free_capacity", (*_ROW, "d", "t"), rows, lower=0.0)


def add_constraints(b: "_Build") -> None:
    if b.v_free_capacity is None:
        return
    d = b.d
    cells = _members(d).join(keys_utf8(b.v_free_capacity.frame.select(*_ROW, "d", "t")), on=[*_ROW, "d", "t"], how="semi")

    # ─── EQ. ─── reserve_free_capacity ───────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_free_capacity[r,ud,g,f,d,t]  ≤  Σ_{q : (f,u,q,node,d,t) ∈ reserve_free_line} (rate[q,d,t] · unitsize[q] · cap[q,d] − g[q,node,d,t] − held[q,r,ud,node,d,t])
    #                                 + x_e[r,ud,g,f,u,d,t]        ∀ (r,ud,g,f,d,t) of v_free_capacity, u = the nodes of f in g with a large_failure_ratio
    #   cap  = existing_count + invested − retired, the units in service
    #   rate = availability · post_outage_rating_ratio, of a coarse line its mean over the coarse step (p_reserve_free_rate)
    #   g    = up: the flow of q into node before the outage;  down: out of node.  In MW, negative where it goes the other way
    #   held = v_reserve[q,r,ud,node,d,t] · unitsize[q] · reliability[q,r,ud,node]: the reserve that q itself holds there, a part of what it has free and counted as
    #          reserve
    #   x_e  = what f loses at its other node, where that is in g with a ratio too: x of the requirement row (_reserve)
    # A new line takes over what fits on it.  A line has power for one of its nodes at a time: of the two rows of an f with a ratio at both, that of the node which
    # loses the power binds.
    lost = _other_node(b, cells)
    out, constants = terms(b, cells, (*_ROW, "u"), "_requirement")
    held = cells.select("p", "r", "ud", "g", "p_fail", "u", "d", "t", n="node").join(
        keys_utf8(d.process_reserve_upDown_node_active.select("p", "r", "ud", "n"), ["p", "r", "ud", "n"]).unique(), on=["p", "r", "ud", "n"], how="semi")
    if held.height > 0 and b.v_reserve is not None and d.p_process_reserve_upDown_node_reliability is not None:
        out["free_held"] = -Sum(Where(b.v_reserve * d.p_unitsize * d.p_process_reserve_upDown_node_reliability, _on_axes(b, held)), over=("p", "n"))
    b.m.add_cstr("reserve_free_capacity", over=_on_axes(b, cells.select(*_ROW, "u", "d", "t").unique().sort(*_ROW, "u", "d", "t")), sense="<=",
                 lhs_terms={"counted": b.v_free_capacity, **{key: -term for key, term in {**out, **lost}.items()}}, rhs_terms=constants or {"zero": 0.0})


def _other_node(b: "_Build", cells: pl.DataFrame) -> dict:
    """The terms x_e of the row: open dims (r, ud, g, p_fail, u, d, t)."""
    of_row = _on_axes(b, cells.select(*_ROW, "u").unique())
    out = {}
    for ud, part in _reserve._n_1_failing(b.d, _reserve._group_nodes(b.d)).items():
        away = [None if arcs is None else arcs.join(of_row, on=_ROW).filter(pl.col("n").cast(pl.Utf8) != pl.col("u")) for arcs in (part["fail_arcs"], part["fail_back_arcs"])]
        arcs, back = (frame if _has_rows(frame) else None for frame in away)
        if arcs is not None or back is not None:
            out |= {f"free_other_{ud}_{key}": term for key, term in _reserve.failing_flow_terms(b, ud, arcs, back, None).items()}
    return out


__all__ = ["add_constraints", "add_variables", "of_outages", "terms"]
