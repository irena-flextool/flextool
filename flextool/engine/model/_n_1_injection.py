"""N-1 security of the DC power flow: outages that take power from the network, and the reserve that replaces it.

After the outage of a unit, a storage or a link that leaves the network (``FlexData.n_1_injection``) its flow at its node u is lost.  The
reserve that covers it (a large-failure requirement, ``_reserve``) is somewhere else, and the lines must carry it to u.  The outage of a line (the last of its circuits in service) that
splits the network is the same for each side with a ``large_failure_ratio`` at the line's node u there: the side loses what the line brought
or took away, and only the reserve on that side can replace it.  One requirement holds for it, the row reserveBalance_*_n_1_eq of the line with
v_n_1_replaced; it needs no variable where all reserve that it counts is on the side.  Which provider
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
from flextool.engine.preprocess.flex_data._n_1_switched import counted_in

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build
    from flextool.engine.preprocess.flex_data import FlexData

#: One outage in the lines in service of one part of a period (a case).
CELL = ["o", "d", "c"]
_ROW = ["r", "ud", "g", "p_fail"]


@dataclass(frozen=True)
class InjectionPlan:
    """The injection outages of a solve (keys Utf8)."""

    #: ``(o, p_fail, u, r, ud, g)``: what fails, at which node, and the requirement that replaces it.  A line has one for each side.
    outages: pl.DataFrame
    #: ``(o, d, t, c)``: the outages in the steps of the solve with the case of each (:func:`blocks_to_write`).
    steps: pl.DataFrame
    #: ``(o, d, c, p, n)``: the providers that can replace the power: in the network of u after the outage (:func:`_within_reach`), and not by
    #: taking it from another node there.
    providers: pl.DataFrame
    #: ``(p, o, n, d, c, value)``: ± (Φ[p,n] − Φ[p,u]) of the lines and nodes with a variable, − for downward reserve.
    factors: pl.DataFrame
    #: ``(o, d, value)``: what the deployments after each outage are counted in, MW: the power of two from the largest loss that they replace on.
    units: pl.DataFrame
    #: ``(p, o, d, c)``: the lines whose rows are written.
    lines: pl.DataFrame
    #: ``(o, d, c)``: the cells with a block: those with a line row, or with reserve that the requirement row of the group counts but that is
    #: not in the network of u (of another provider, or of the units left of what fails); elsewhere that row says the same.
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
    market realization has released the reserve, and of a line those where its outage does not split the network."""
    steps = keys_utf8(d.dt.select("d", "t"), ["d", "t"]).join(keys_utf8(d.n_1_case, ["d", "t"]), on=["d", "t"], maintain_order="left")
    cells = outages.select("o", "r").join(steps, how="cross")
    if d.n_1_side is not None:
        cells = pl.concat([cells.join(d.n_1_side, on="o", how="anti", maintain_order="left"),
                           cells.join(keys_utf8(d.n_1_side, ["d"]), on=CELL, how="semi", maintain_order="left")])
    return _reserve_market.requirement_over(d, cells).select("o", "d", "t", "c")


def _within_reach(d: "FlexData", cells: pl.DataFrame, nodes: list[str]) -> pl.DataFrame:
    """``(o, d, c, n)``: those of the *nodes* that lines join to the node u of the outage after it, for the *cells* ``(o, d, c, u)``: the
    network of u, or of a line its side of the split."""
    area = keys_utf8(d.n_1_area, ["n", "d"])
    split = pl.DataFrame(schema={"o": pl.Utf8, "n": pl.Utf8, "d": pl.Utf8, "c": pl.Int64}) if d.n_1_side is None else keys_utf8(d.n_1_side, ["n", "d"])
    there = (cells.join(split, on="o", how="anti").join(area.rename({"n": "u"}), on=["u", "d", "c"])
             .join(area.filter(pl.col("n").is_in(nodes)), on=["d", "c", "area"]))
    return pl.concat([there.select(*CELL, "n"), split.filter(pl.col("n").is_in(nodes)).join(cells, on=CELL, how="semi").select(*CELL, "n")])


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
    cells = steps.select(CELL).unique().join(outages, on="o")
    holders = keys_utf8(_reserve._providers_by_group(d, gn), ["p", "r", "ud", "n", "g"]).join(outages, on=["r", "ud", "g"])
    if d.p_process_reserve_upDown_node_reliability is None:
        holders = holders.clear()
    everyone = holders.filter(pl.col("p") != pl.col("p_fail")).select("o", "p", "n")
    ends = _other_ends(d).join(everyone, on=["p", "n"], how="semi")
    reach = _within_reach(d, cells, pl.concat([everyone["n"], ends["m"]]).unique().to_list())
    inside = everyone.join(reach, on=["o", "n"])
    # A process that would take the power from another node of the network moves it, and replaces none.
    inside = (inside.join(inside.join(ends, on=["p", "n"]).join(reach.rename({"n": "m"}), on=[*CELL, "m"], how="semi"),
                          on=[*CELL, "p", "n"], how="anti").select(*CELL, "p", "n"))
    counted = cells.select(CELL).join(everyone.group_by("o").agg(all=pl.len()), on="o").join(
        inside.group_by(CELL).agg(near=pl.len()), on=CELL, how="left")
    short = counted.filter(pl.col("near").fill_null(0) < pl.col("all")).select(CELL)
    # The units left of what fails hold reserve at another node than u: the requirement row counts it, but it is not there.
    left = (holders.filter((pl.col("p") == pl.col("p_fail")) & (pl.col("n") != pl.col("u"))).select("o", *_ROW).unique()
            .join(_with_units_left(failing), on=_ROW).select("o", "d").unique())
    short = pl.concat([short, cells.join(left, on=["o", "d"], how="semi").select(CELL)])

    factors = shifts(d, inside.select(*CELL, "n").unique(), outages)
    most = _most_replaced(d, outages, limits)
    limit = limits(factors.select("p").unique()).filter(pl.col("mw").is_finite())
    lines = (factors.group_by("p", *CELL).agg(most=pl.col("value").abs().max())
             .join(most, on=["o", "d"], how="left").join(limit, on=["p", "d"])
             # A loss that is not known can be any.
             .filter(pl.col("shrinks") | pl.col("mw_lost").is_null() | (pl.col("most") * pl.col("mw_lost") > (pl.col("least") + ZERO) * pl.col("mw")))
             .select("p", *CELL).sort("p", *CELL))
    factors = factors.join(lines, on=["p", *CELL], how="semi").sort("p", "o", "n", "d", "c")
    blocks = pl.concat([lines.select(CELL), short]).unique().sort(CELL)
    units = most.with_columns(value=pl.col("mw_lost").map_elements(counted_in, return_dtype=pl.Float64)).select("o", "d", "value")
    units = steps.select("o", "d").unique().join(units, on=["o", "d"], how="left").with_columns(pl.col("value").fill_null(1.0)).sort("o", "d")
    return InjectionPlan(outages, steps, inside.sort(*CELL, "p", "n"), factors, units, lines, blocks, failing)


def _with_units_left(failing: dict) -> pl.DataFrame:
    """``(r, ud, g, p_fail, d)``: the failing processes *failing* that can have more than one unit in some step of the period."""
    parts = []
    for part in failing.values():
        rows = keys_utf8(part["fail_g"], _ROW)
        if part["share"] is not None:
            several = part["share"].frame.lazy().filter(pl.col("value") < 1.0).select("p_fail", "d").unique().collect()
            parts.append(rows.join(keys_utf8(several, ["p_fail", "d"]), on="p_fail").select(*_ROW, "d"))
        if part["full"] is not None:
            parts.append(keys_utf8(part["full"].select(*_ROW, "d").unique(), [*_ROW, "d"]))
    return pl.concat(parts).unique() if parts else pl.DataFrame(schema=dict.fromkeys((*_ROW, "d"), pl.Utf8))


def nothing_elsewhere(d: "FlexData", part: dict) -> "pl.DataFrame | None":
    """``(r, ud, g, p_fail)`` of one direction *part* of ``_reserve._n_1_failing``: what fails is a variable there (v_reserve_failure) that does
    not say how much of it is at which node, so all of it is asked for at u, the safe side.  None without any."""
    by_variable = _reserve._by_variable(part)
    if by_variable is None or not d.relax_integrality:
        return by_variable
    # A connection's integer start-ups, relaxed, give the linear rule.
    return by_variable.filter(~pl.col("p_fail").cast(pl.Utf8).is_in(_connections(d)))


def _connections(d: "FlexData") -> list[str]:
    procs = _connection_procs(d)
    return [] if procs is None else procs["p"].cast(pl.Utf8).to_list()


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
            .join(d.n_1_injection_line.select(pl.col("o", "p").cast(pl.Utf8)), on="o")
            .join(at_n, on=["p", "n", "d", "c"], how="left").join(at_u, on=["p", "u", "d", "c"], how="left")
            .with_columns(value=(pl.col("__n").fill_null(0.0) - pl.col("__u").fill_null(0.0))
                          * pl.when(pl.col("ud") == "down").then(-1.0).otherwise(1.0))
            .filter(pl.col("value").abs() >= ZERO).select("p", "o", "n", "d", "c", "value"))


def _most_replaced(d: "FlexData", outages: pl.DataFrame, limits) -> pl.DataFrame:
    """``(o, d, mw_lost)``: no outage loses more than the largest requirement of its reserve group, and that of a line no more than its
    ``large_failure_ratio`` times its capacity, unless this solve can raise it."""
    scale = _reserve.reserve_shortfall_scale(d)
    if scale is None:
        return pl.DataFrame(schema={"o": pl.Utf8, "d": pl.Utf8, "mw_lost": pl.Float64})
    largest = keys_utf8(scale.frame, ["r", "ud", "g", "d"]).group_by("r", "ud", "g", "d").agg(mw_lost=pl.col("value").max())
    most = outages.join(largest, on=["r", "ud", "g"])
    if d.n_1_side is None:
        return most.select("o", "d", "mw_lost")
    ratio = keys_utf8(d.p_process_reserve_upDown_node_large_failure_ratio_value.frame.select("p", "r", "ud", "n", ratio="value"), ["p", "r", "ud", "n"])
    lines = outages.join(d.n_1_side, on="o", how="semi")
    capacity = limits(lines.select(p="p_fail").unique()).filter(~(pl.col("built") | pl.col("extended"))).select("p", "d", most=pl.col("most") * pl.col("mw"))
    of_line = (lines.join(capacity, left_on="p_fail", right_on="p").join(ratio, left_on=["p_fail", "r", "ud", "u"], right_on=["p", "r", "ud", "n"])
               .select("o", "d", carried=pl.col("ratio") * pl.col("most")))
    return most.join(of_line, on=["o", "d"], how="left").select("o", "d", mw_lost=pl.min_horizontal("mw_lost", "carried"))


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
    # v_n_1_deployed[o,n,d,t] ≥ 0, in units of unit[o,d] MW   ∀ outages o of a unit, a storage, a link that leaves the network or, for each side with a ratio, a line
    #   that splits it, (d,t) with a block (blocks_to_write), n = the nodes with a provider whose deployment changes the flow of a line with a row
    # Reserve that the providers at node n would deploy after outage o.  unit = the power of two from the largest loss on (InjectionPlan.units): a factor
    # that the build makes 0 (small_number_threshold) then stands for no more than that many MW.  One set of values per outage: each is a state of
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
    return {"deployed": Sum(_deployed(b) * coefficient(b, b.n_1_injection.factors, ("p", "o", "n")), over=("n",))}


def _deployed(b: "_Build"):
    """The deployments, MW."""
    return b.v_n_1_deployed * Param(("o", "d"), _on_axes(b, b.n_1_injection.units))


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
    # unit[o,d] · v_n_1_deployed[o,n,d,t] − Σ_{p ≠ f : (p,r,ud,n) ∈ pruna_g} v_reserve[p,r,ud,n,d,t] · unitsize[p] · reliability[p,r,ud,n]  ≤  0
    #   ∀ (o,n,d,t) of v_n_1_deployed;   f, (r,ud,g) = what fails in o and the requirement that covers it
    #   pruna_g = the providers of g that can deploy at n (InjectionPlan.providers)
    # The providers at a node deploy no more than the reserve that they hold, as far as it counts.
    if b.v_n_1_deployed is not None:
        # Per step: a link between two nodes can deploy only in the steps where they are in different parts of the network.
        at_node = (found.providers.join(with_variable, on=[*CELL, "n"], how="semi").join(found.steps, on=CELL)
                   .join(requirement, on="o").select("o", "p", "n", "r", "ud", "d", "t").sort("o", "p", "n", "d", "t"))
        m.add_cstr("n_1_deployment_limit", over=b.v_n_1_deployed.frame.select("o", "n", "d", "t"), sense="<=",
                   lhs_terms={"deployed": _deployed(b),
                              "reserve_neg": -Sum(Where(held, _on_axes(b, at_node)), over=("p", "r", "ud"))},
                   rhs_terms={"zero": 0.0})

    # ─── EQ. ─── n_1_replacement ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_n unit[o,d] · v_n_1_deployed[o,n,d,t] + Σ_{(p,n) ∈ direct} v_reserve[p,r,ud,n,d,t] · unitsize[p] · reliability[p,r,ud,n]
    #   + elsewhere[o,d,t] − v_n_1_replaced[r,ud,g,f,d,t]  ≥  0        ∀ (o,d,t) with a block
    #   direct    = the providers in the network of u (of a line: on the side of u, after the split) that have no v_n_1_deployed (at u, or without effect on a line with a row), and
    #               the units of f itself: their reserve is at u and changes no flow
    #   elsewhere = what fails of f at the nodes of g outside this network (those with a ratio; the other end of a line), and the reserve that f loses at any other
    #               node of g than u, with a ratio or not: (x_e + own_e) / n of the linear rule (_failure), also of a connection whose
    #               integer start-ups the solve relaxes.  0 with v_reserve_failure (nothing_elsewhere; the safe side: more is then asked
    #               at u), but a connection with a ratio at both ends is an error then (_elsewhere)
    # What counts for the failure of f is what can be brought to its node u.  With the requirement row of f
    # (v_n_1_replaced + shortfall ≥ loss) the deployments replace the loss but for the priced shortfall.
    # ─── EQ. ─── n_1_replaced_upper ──────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_replaced[r,ud,g,f,d,t] − v_reserve_total[r,ud,g,d,t]  ≤  0     ∀ (r,ud,g,f) with a flow x_e, (d,t) with a block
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
        lhs["deployed"] = Sum(_deployed(b), over=("n",))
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
    """The terms ``elsewhere`` of n_1_replacement, and the ``(r, ud, g, p_fail)`` that have a flow in one.

    Raises for a connection of several units with integer start-ups: one full unit fails, but the rows let both directions run at once, so
    neither what is lost at one end nor a safe bound on it is a linear expression."""
    found, d = b.n_1_injection, b.d
    node = _on_axes(b, found.outages.select("o", *_ROW, __u=pl.col("u")))
    providers = _reserve._providers_by_group(d, _reserve._group_nodes(d)).with_columns(p_fail=pl.col("p"))
    terms: dict = {}
    rows: list[pl.DataFrame] = []

    def away(frame: "pl.DataFrame | None") -> "pl.DataFrame | None":
        """The rows of *frame* ``(p_fail, r, ud, g, n, …)`` at other nodes than that of the outage, with its name."""
        if frame is None:
            return None
        out = frame.join(node, on=_ROW).filter(pl.col("n").cast(pl.Utf8) != pl.col("__u").cast(pl.Utf8)).drop("__u")
        return out if out.height > 0 else None

    for ud, part in found.failing.items():
        arcs, back = away(part["fail_arcs"]), away(part["fail_back_arcs"])
        own = away(providers.join(part["fail_g"], on=_ROW, how="semi"))
        at_u = nothing_elsewhere(d, part)
        if at_u is not None:
            refused = pl.concat([f.select(_ROW) for f in (arcs, back) if f is not None] or [at_u.clear()]).join(at_u, on=_ROW, how="semi")
            refused = refused.filter(pl.col("p_fail").cast(pl.Utf8).is_in(_connections(d)))["p_fail"].cast(pl.Utf8).unique().sort().to_list()
            if refused:
                raise FlexToolConfigError(
                    f"N-1 security: the outages of {', '.join(refused)} cannot be checked: a connection with integer start-ups and several units "
                    "has a large_failure_ratio at both ends in one reserve group.  Give each end a reserve group of its own (reserve__upDown__group), "
                    "or take the ratio away at one end.")
            arcs, back, own = (None if f is None else f.join(at_u, on=_ROW, how="anti") for f in (arcs, back, own))
        flows = {}
        if ends := [f.select(_ROW) for f in (arcs, back) if _has_rows(f)]:
            rows += ends
            flows = _reserve.failing_flow_terms(b, ud, arcs, back if _has_rows(back) else None, part["share"])
        if _has_rows(own):
            flows["own"] = _reserve.own_reserve(b, own, part["share"])
        terms |= {f"elsewhere_{ud}_{key}": term for key, term in flows.items()}
    return terms, (pl.concat(rows).unique() if rows else None)


__all__ = ["CELL", "InjectionPlan", "add_constraints", "add_variables", "blocks_to_write", "coefficient", "flow_shift", "has_outages", "plan",
           "shifts"]
