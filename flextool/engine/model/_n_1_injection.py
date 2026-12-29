"""N-1 security of the DC power flow: outages that take power from the network, and the reserve that replaces it.

After the outage of a unit, a storage or a link that leaves the network (``FlexData.n_1_injection``) its flow at its node u is lost.  The
reserve that covers it (a large-failure requirement, ``_reserve``) is somewhere else, and the lines must carry it to u.  Which provider
deploys how much is free: a set of variables for each outage and step, bounded by the reserve that the solution holds.  The deployment is
hypothetical: it changes no flow of the solution.  Owns the variables v_n_1_deployed and v_n_1_replaced and the rows n_1_deployment_limit,
n_1_replacement and n_1_replaced_upper; the limits on the lines (n_1_injection_rating_{forward,back}) are in :mod:`._n_1_security`, where
the flow after an outage is.

:func:`blocks_to_write` is the one place that says which blocks (outage, step) the model gets; :func:`plan` makes from them what the
rows need, from the data alone, for the build and for the report (:mod:`._n_1_flows`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where

from flextool.engine.input._axis_enums import keys_utf8, utf8_select
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _reserve, _reserve_market
from flextool.engine.model._common import _connection_procs, _has_rows
from flextool.engine.preprocess.flex_data._n_1_factors import ZERO

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build
    from flextool.engine.preprocess.flex_data import FlexData

#: One outage in the lines in service of one part of a period (a case).
CELL = ["o", "d", "c"]
_ROW = ["r", "ud", "g", "p_fail"]


@dataclass(frozen=True)
class InjectionPlan:
    """The injection outages of a solve (keys Utf8)."""

    #: ``(o, p_fail, u, r, ud, g)``: what fails, at which node, and the requirement that replaces it.
    outages: pl.DataFrame
    #: ``(o, d, t, c)``: the outages in the steps of the solve with the case of each (:func:`blocks_to_write`).
    steps: pl.DataFrame
    #: ``(o, d, c, p, n)``: the providers that can replace the power: in the network of u, and not by taking it from another node there.
    providers: pl.DataFrame
    #: ``(p, o, n, d, c, value)``: ± (Φ[p,n] − Φ[p,u]) of the lines and nodes with a variable, − for downward reserve.
    factors: pl.DataFrame
    #: ``(p, o, d, c)``: the lines whose rows are written.
    lines: pl.DataFrame
    #: ``(o, d, c)``: the cells with a block; elsewhere the requirement row of the reserve says the same.
    blocks: pl.DataFrame
    #: What fails, per direction (``_reserve._n_1_failing``).
    failing: dict

    def rows(self) -> pl.DataFrame:
        """``(p, o, d, t)``: the lines, outages and steps whose two rows are written."""
        return self.lines.join(self.steps, on=CELL).select("p", "o", "d", "t").sort("p", "o", "d", "t")


def has_outages(d) -> bool:
    """Injection outages in a solve that has the reserve that replaces them."""
    return (_has_rows(getattr(d, "n_1_injection", None)) and _has_rows(getattr(d, "reserve_upDown_group_method_n_1", None))
            and _has_rows(getattr(d, "process_reserve_upDown_node_active", None)) and d.process_source_sink is not None)


def blocks_to_write(d: "FlexData", outages: pl.DataFrame) -> pl.DataFrame:
    """``(o, d, t, c)``: the *outages* ``(o, r, …)`` and the steps that have a block, with the case of the step: all but those where a
    market realization has released the reserve."""
    steps = keys_utf8(d.dt.select("d", "t"), ["d", "t"]).join(keys_utf8(d.n_1_case, ["d", "t"]), on=["d", "t"], maintain_order="left")
    return _reserve_market.requirement_over(d, outages.select("o", "r").join(steps, how="cross")).select("o", "d", "t", "c")


def plan(d: "FlexData", limits) -> "InjectionPlan | None":
    """The injection outages of the solve; None without any.  *limits*: ``(p)`` → ``_n_1_security.line_limits``."""
    if not has_outages(d):
        return None
    gn = _reserve._group_nodes(d)
    failing = _reserve._n_1_failing(d, gn)
    if not failing:
        return None
    fails = pl.concat([keys_utf8(part["fail_g"], _ROW) for part in failing.values()])
    outages = (utf8_select(d.n_1_injection, ("o", "p", "n", "r", "ud", "g")).rename({"p": "p_fail", "n": "u"})
               .join(fails, on=_ROW, how="semi").sort("o"))
    steps = blocks_to_write(d, outages)
    if steps.height == 0:
        return None
    area = keys_utf8(d.n_1_area, ["n", "d"])
    cells = steps.select(CELL).unique().join(outages, on="o").join(area.rename({"n": "u"}), on=["u", "d", "c"])
    everyone = (keys_utf8(_reserve._providers_by_group(d, gn), ["p", "r", "ud", "n", "g"])
                .join(outages, on=["r", "ud", "g"]).filter(pl.col("p") != pl.col("p_fail")).select("o", "p", "n"))
    if d.p_process_reserve_upDown_node_reliability is None:
        everyone = everyone.clear()
    inside = everyone.join(cells.select(*CELL, "area"), on="o").join(area, on=["n", "d", "c", "area"])
    # A process that would take the power from another node of the network moves it, and replaces none.
    inside = (inside.join(inside.join(_other_ends(d), on=["p", "n"]).join(area.rename({"n": "m"}), on=["m", "d", "c", "area"]),
                          on=[*CELL, "p", "n"], how="anti").select(*CELL, "p", "n"))
    counted = cells.select(CELL).join(everyone.group_by("o").agg(all=pl.len()), on="o").join(
        inside.group_by(CELL).agg(near=pl.len()), on=CELL, how="left")
    short = counted.filter(pl.col("near").fill_null(0) < pl.col("all")).select(CELL)

    factors = shifts(d, inside.select(*CELL, "n").unique(), outages)
    most = _most_replaced(d, outages)
    limit = limits(factors.select("p").unique()).filter(pl.col("mw").is_finite())
    lines = (factors.group_by("p", *CELL).agg(most=pl.col("value").abs().max())
             .join(most, on=["o", "d"]).join(limit, on=["p", "d"])
             .filter(pl.col("shrinks") | (pl.col("most") * pl.col("mw_lost") > (pl.col("least") + ZERO) * pl.col("mw")))
             .select("p", *CELL).sort("p", *CELL))
    factors = factors.join(lines, on=["p", *CELL], how="semi").sort("p", "o", "n", "d", "c")
    blocks = pl.concat([lines.select(CELL), short]).unique().sort(CELL)
    return InjectionPlan(outages, steps, inside.sort(*CELL, "p", "n"), factors, lines, blocks, failing)


def _other_ends(d: "FlexData") -> pl.DataFrame:
    """``(p, n, m)``: the process p can bring power to node n by taking it from node m, or the other way round."""
    arcs = utf8_select(d.process_source_sink, ("p", "source", "sink"))
    nodes = pl.col("n").is_in(d.n_1_area["n"].cast(pl.Utf8).unique().to_list())
    into, out = (arcs.select("p", n=side).unique().filter(nodes) for side in ("sink", "source"))
    pairs = into.join(out.rename({"n": "m"}), on="p").filter(pl.col("n") != pl.col("m"))
    return pl.concat([pairs, pairs.select("p", n="m", m="n")]).unique()


def shifts(d: "FlexData", nodes: pl.DataFrame, outages: pl.DataFrame) -> pl.DataFrame:
    """``(p, o, n, d, c, value)``: the change of the flow of each monitored line p after outage o per MW deployed at the *nodes*
    ``(o, d, c, n)`` in place of the power lost at u: Φ[p,n] − Φ[p,u], the opposite for downward reserve.  Only where not 0."""
    transfer = keys_utf8(d.n_1_transfer, ["p", "n", "d"])
    at_n, at_u = transfer.rename({"value": "__n"}), transfer.rename({"n": "u", "value": "__u"})
    return (nodes.join(outages.select("o", "u", "ud"), on="o").filter(pl.col("n") != pl.col("u"))
            .join(utf8_select(d.n_1_injection_line, ("o", "p")), on="o")
            .join(at_n, on=["p", "n", "d", "c"], how="left").join(at_u, on=["p", "u", "d", "c"], how="left")
            .with_columns(value=(pl.col("__n").fill_null(0.0) - pl.col("__u").fill_null(0.0))
                          * pl.when(pl.col("ud") == "down").then(-1.0).otherwise(1.0))
            .filter(pl.col("value").abs() >= ZERO).select("p", "o", "n", "d", "c", "value"))


def _most_replaced(d: "FlexData", outages: pl.DataFrame) -> pl.DataFrame:
    """``(o, d, mw_lost)``: no outage loses more than the largest requirement of its reserve group."""
    scale = _reserve.reserve_shortfall_scale(d)
    if scale is None:
        return pl.DataFrame(schema={"o": pl.Utf8, "d": pl.Utf8, "mw_lost": pl.Float64})
    largest = keys_utf8(scale.frame, ["r", "ud", "g", "d"]).group_by("r", "ud", "g", "d").agg(mw_lost=pl.col("value").max())
    return outages.join(largest, on=["r", "ud", "g"]).select("o", "d", "mw_lost")


# ---------------------------------------------------------------------------
# Variables


def _on_axes(b: "_Build", frame: pl.DataFrame) -> pl.DataFrame:
    """*frame* with the dtypes of the model's axes (the names of the outages stay Utf8)."""
    d = b.d
    like = {"p": d.p_unitsize.frame.schema["p"], "p_fail": b.d.p_unitsize.frame.schema["p"], "n": b.v_reserve.frame.schema["n"],
            **{c: b.v_reserve.frame.schema[c] for c in ("r", "ud")}, "g": d.reserve_upDown_group.schema["g"],
            "d": d.dt.schema["d"], "t": d.dt.schema["t"]}
    return frame.with_columns(pl.col(c).cast(like[c]) for c in frame.columns if c in like)


def add_variables(b: "_Build") -> None:
    """The deployments of the blocks of ``b.n_1_injection`` and the reserve that they count for."""
    found = b.n_1_injection
    if found is None or found.blocks.height == 0:
        return

    # ─── VAR. ─── v_n_1_deployed ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_deployed[o,n,d,t] ≥ 0   ∀ outages o of a unit, a storage or a link that leaves the network, (d,t) with a block
    #   (blocks_to_write), n = the nodes with a provider whose deployment changes the flow of a line with a row
    # Reserve that the providers at node n would deploy after outage o, MW.  One set of values per outage: each is a state of
    # its own that never happens together with another.  No cost, and no flow of the solution changes.
    cells = found.factors.select(*CELL, "n").unique().join(found.steps, on=CELL).select("o", "n", "d", "t").sort("o", "n", "d", "t")
    if cells.height > 0:
        b.v_n_1_deployed = b.m.add_var("v_n_1_deployed", ("o", "n", "d", "t"), _on_axes(b, cells), lower=0.0)

    # ─── VAR. ─── v_n_1_replaced ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_replaced[r,ud,g,f,d,t] ≥ 0   ∀ failing processes f with a block, for each requirement (r,ud,g) that covers them
    # The reserve that counts for the failure of f, MW: what the providers hold and the lines can carry to the node of f.  It
    # takes the place of v_reserve_total in reserveBalance_{up,down}_n_1_eq of f, f's own reserve included as there.  No cost.
    index = (found.blocks.join(found.steps, on=CELL).join(found.outages, on="o").select(*_ROW, "d", "t").unique().sort(*_ROW, "d", "t"))
    b.v_n_1_replaced = b.m.add_var("v_n_1_replaced", (*_ROW, "d", "t"), _on_axes(b, index), lower=0.0)


# ---------------------------------------------------------------------------
# Constraints


def coefficient(b: "_Build", frame: pl.DataFrame, keys: tuple[str, ...]) -> Param:
    """*frame* ``(*keys, d, c, value)`` per period, or per step when the lines in service change within a period."""
    if int(b.d.n_1_case["c"].max()) == 0:
        return Param((*keys, "d"), _on_axes(b, frame.select(*keys, "d", "value")))
    steps = b.n_1_injection.steps
    return Param((*keys, "d", "t"), _on_axes(b, frame.join(steps, on=CELL).select(*keys, "d", "t", "value")))


def flow_shift(b: "_Build") -> dict:
    """What the deployment after outage o adds to the flow of line p, MW, open dims (p, o, d, t)."""
    if b.v_n_1_deployed is None:
        return {}
    return {"deployed": Sum(b.v_n_1_deployed * coefficient(b, b.n_1_injection.factors, ("p", "o", "n")), over=("n",))}


def add_constraints(b: "_Build") -> None:
    """n_1_deployment_limit, n_1_replacement and n_1_replaced_upper."""
    if b.v_n_1_replaced is None:
        return
    m, d, found = b.m, b.d, b.n_1_injection
    held = b.v_reserve * d.p_unitsize * d.p_process_reserve_upDown_node_reliability
    requirement = found.outages.select("o", *_ROW)
    with_variable = found.factors.select(*CELL, "n").unique()

    # ─── EQ. ─── n_1_deployment_limit ────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_deployed[o,n,d,t] − Σ_{p ≠ f : (p,r,ud,n) ∈ pruna_g} v_reserve[p,r,ud,n,d,t] · unitsize[p] · reliability[p,r,ud,n]  ≤  0
    #   ∀ (o,n,d,t) of v_n_1_deployed;   f, (r,ud,g) = what fails in o and the requirement that covers it
    #   pruna_g = the providers of g that can deploy at n (InjectionPlan.providers)
    # The providers at a node deploy no more than the reserve that they hold, as far as it counts.
    if b.v_n_1_deployed is not None:
        # Per step: a link between two nodes can deploy only in the steps where they are in different parts of the network.
        at_node = (found.providers.join(with_variable, on=[*CELL, "n"], how="semi").join(found.steps, on=CELL)
                   .join(requirement, on="o").select("o", "p", "n", "r", "ud", "d", "t").sort("o", "p", "n", "d", "t"))
        m.add_cstr("n_1_deployment_limit", over=b.v_n_1_deployed.frame.select("o", "n", "d", "t"), sense="<=",
                   lhs_terms={"deployed": b.v_n_1_deployed,
                              "reserve_neg": -Sum(Where(held, _on_axes(b, at_node)), over=("p", "r", "ud"))},
                   rhs_terms={"zero": 0.0})

    # ─── EQ. ─── n_1_replacement ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_n v_n_1_deployed[o,n,d,t] + Σ_{(p,n) ∈ direct} v_reserve[p,r,ud,n,d,t] · unitsize[p] · reliability[p,r,ud,n]
    #   + elsewhere[o,d,t] − v_n_1_replaced[r,ud,g,f,d,t]  ≥  0        ∀ (o,d,t) with a block
    #   direct    = the providers in the network of u that have no v_n_1_deployed (at u, or without effect on a line with a row), and
    #               the units of f itself: their reserve is at u and changes no flow
    #   elsewhere = what fails of f at the nodes of g outside this network, and the reserve that f loses there: (x_e + own_e) / n of the
    #               linear rule (_failure), also of a connection whose integer start-ups the solve relaxes (else it is an error:
    #               _elsewhere); 0 of a unit with v_reserve_failure (the safe side: more is then asked at u)
    # What counts for the failure of f is what can be brought to its node u.  With the requirement row of f
    # (v_n_1_replaced + shortfall ≥ loss) the deployments replace the loss but for the priced shortfall.
    # ─── EQ. ─── n_1_replaced_upper ──────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_replaced[r,ud,g,f,d,t] − v_reserve_total[r,ud,g,d,t]  ≤  0     ∀ (r,ud,g,f) of an elsewhere, (d,t) with a block
    # No more than the group holds.  Without an elsewhere the row above says so.
    cells = found.blocks.join(found.steps, on=CELL).join(requirement, on="o")
    over = _on_axes(b, cells.select("o", *_ROW, "d", "t").sort("o", "d", "t"))
    direct = pl.concat([
        found.providers.join(found.blocks, on=CELL, how="semi").join(with_variable, on=[*CELL, "n"], how="anti").select(*CELL, "p", "n"),
        found.blocks.join(found.outages, on="o").select(*CELL, p="p_fail", n="u").join(
            keys_utf8(d.process_reserve_upDown_node_active, ["p", "n"]), on=["p", "n"], how="semi")])
    direct = _on_axes(b, direct.join(cells, on=CELL).select("p", "r", "ud", "n", "o", "g", "p_fail", "d", "t").sort("o", "p", "n", "d", "t"))
    lhs: dict = {"replaced_neg": -b.v_n_1_replaced}
    if b.v_n_1_deployed is not None:
        lhs["deployed"] = Sum(b.v_n_1_deployed, over=("n",))
    if direct.height > 0:
        lhs["direct"] = Sum(Where(held, direct), over=("p", "n"))
    elsewhere, partly = _elsewhere(b)
    m.add_cstr("n_1_replacement", over=over, sense=">=", lhs_terms=lhs | elsewhere, rhs_terms={"zero": 0.0})
    if partly is not None and b.v_reserve_total is not None:
        both = b.v_n_1_replaced.frame.select(*_ROW, "d", "t").join(partly, on=_ROW, how="semi", maintain_order="left")
        if both.height > 0:
            m.add_cstr("n_1_replaced_upper", over=both, sense="<=",
                       lhs_terms={"replaced": b.v_n_1_replaced, "total_neg": -b.v_reserve_total}, rhs_terms={"zero": 0.0})


def _elsewhere(b: "_Build") -> "tuple[dict, pl.DataFrame | None]":
    """The terms ``elsewhere`` of n_1_replacement, and the ``(r, ud, g, p_fail)`` that have one.

    Raises for a connection of several units with integer start-ups: one full unit fails, but the rows let both directions run at once, so
    neither what is lost at one end nor a safe bound on it is a linear expression."""
    found, d = b.n_1_injection, b.d
    node = _on_axes(b, found.outages.select("o", *_ROW, __u=pl.col("u")))
    procs = _connection_procs(d)
    connections = [] if procs is None else procs["p"].cast(pl.Utf8).to_list()
    providers = _reserve._providers_by_group(d, _reserve._group_nodes(d)).with_columns(p_fail=pl.col("p"))
    terms: dict = {}
    rows: list[pl.DataFrame] = []
    for ud, part in found.failing.items():
        by_variable = _reserve._by_variable(part)
        integer = None if by_variable is None else by_variable.filter(pl.col("p_fail").cast(pl.Utf8).is_in(connections))
        if by_variable is not None:
            by_variable = by_variable.join(integer, on=_ROW, how="anti")

        def away(frame: "pl.DataFrame | None") -> "pl.DataFrame | None":
            """The rows of *frame* ``(p_fail, r, ud, g, n, …)`` at other nodes than that of the outage, with its name."""
            if frame is None:
                return None
            out = frame.join(node, on=_ROW).filter(pl.col("n").cast(pl.Utf8) != pl.col("__u").cast(pl.Utf8)).drop("__u")
            out = out if by_variable is None else out.join(by_variable, on=_ROW, how="anti")
            return out if out.height > 0 else None

        arcs, back = away(part["fail_arcs"]), away(part["fail_back_arcs"])
        here = [f.select(_ROW) for f in (arcs, back) if f is not None]
        if not here:
            continue
        ends = pl.concat(here).unique()
        if integer is not None and not d.relax_integrality:
            refused = ends.join(integer, on=_ROW, how="semi")["p_fail"].cast(pl.Utf8).unique().sort().to_list()
            if refused:
                raise FlexToolConfigError(
                    f"N-1 security: the outages of {', '.join(refused)} cannot be checked: a connection with integer start-ups and several units "
                    "has a large_failure_ratio at both ends in one reserve group.  Give each end a reserve group of its own (reserve__upDown__group), "
                    "or take the ratio away at one end.")
        rows.append(ends)
        flows = _reserve.failing_flow_terms(b, ud, arcs, back, part["share"])
        own = away(providers.join(ends, on=_ROW, how="semi"))
        if own is not None:
            flows["own"] = _reserve.own_reserve(b, own, part["share"])
        terms |= {f"elsewhere_{ud}_{key}": term for key, term in flows.items()}
    return terms, (pl.concat(rows).unique() if rows else None)


__all__ = ["CELL", "InjectionPlan", "add_constraints", "add_variables", "blocks_to_write", "coefficient", "flow_shift", "has_outages", "plan",
           "shifts"]
