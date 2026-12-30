"""N-1 security of the DC power flow: outages that take power from the network, and the reserve that replaces it.

After the outage of a unit, a storage or a link that leaves the network (``FlexData.n_1_injection``) its flow at its node u is lost.  The
reserve that covers it (a large-failure requirement, ``_reserve``) is somewhere else, and the lines must carry it to u.  The outage of a line (all of its circuits in service) that
splits the network is the same for each side with a ``large_failure_ratio`` at the line's node u there: the side loses what the line brought
or took away, and only the reserve on that side can replace it.  One requirement holds for it, the row reserveBalance_*_n_1_eq of the line with
v_n_1_replaced; it needs no variable where all reserve that it counts is on the side.  A unit whose ``fixed_flow_share`` splits its flow over several nodes of the network
fails, and deploys its reserve, at its *split node* (``FlexData.n_1_split_node``): one node for u and for n, whose Φ is the mean of theirs by the shares.  Its flows and its reserve
keep the shares, so one number says what it brings to all of them (:func:`at_split_nodes`).  Which provider
deploys how much is free: a set of variables for each outage and step, bounded by the reserve that the solution holds.  The deployment is
hypothetical: it changes no flow of the solution.  Owns the variables v_n_1_deployed and v_n_1_replaced and the rows n_1_deployment_limit,
n_1_replacement and n_1_replaced_upper; the limits on the lines (n_1_injection_rating_{forward,back}) are in :mod:`._n_1_security`, where
the flow after an outage is.

A new line beside a line that splits the network counts with what it has free after the outage (``FlexData.reserve_free_line``, :mod:`._free_capacity`): one more
provider at its node on the side.  With lines in whole units that the solve can bring into the network or out of it, reserve can be behind a line that is not there: the
flows of these lines after the outage, and what an area gets, are unknowns of :mod:`._n_1_switched`, whose table for these outages :func:`plan` makes, with the largest loss.

:func:`plan` makes what the rows need, for every outage and step, from the data alone, for the build, for the check and for the report (:mod:`._n_1_flows`);
:func:`blocks_to_write` is the one place that says which blocks (outage, step) the model gets.  Where a block is left out the requirement row counts all reserve of the
group and the free capacity of the new lines, which allows all that the block allows: such a solve is a relaxation, and :mod:`._n_1_check` finds the outages whose block matters."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where

from flextool.engine.input._axis_enums import keys_utf8, utf8_select
from flextool.engine.model import _dc_power_flow, _failure, _free_capacity, _reserve, _reserve_market
from flextool.engine.model._common import _has_rows, _var_view
from flextool.engine.preprocess.flex_data._n_1_factors import ZERO
from flextool.engine.preprocess.flex_data._n_1_switched import counted_in
from flextool.engine.preprocess.flex_data._node_power import most_power

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build
    from flextool.engine.preprocess.flex_data import FlexData

#: One outage in the lines in service of one part of a period (a case).
CELL = ["o", "d", "c"]
_ROW = ["r", "ud", "g", "p_fail"]
_AT_NODE = [*CELL, "n"]


@dataclass(frozen=True)
class InjectionPlan:
    """The injection outages of a solve (keys Utf8)."""

    #: ``(o, p_fail, u, r, ud, g)``: what fails, at which node, and the requirement that replaces it.  A line has one for each side.  This node u, and n of a provider below,
    #: can be a split node.
    outages: pl.DataFrame
    #: ``(o, d, t, c)``: the outages in the steps of the solve with the case of each (:func:`steps_with_outages`).
    steps: pl.DataFrame
    #: Those of ``steps`` in which the solve has the block (:func:`blocks_to_write`).
    written: pl.DataFrame
    #: ``(o, d, c, p, n)``: the providers that can replace the power (:func:`_replacing`).
    providers: pl.DataFrame
    #: ``(o, d, c, p, n)``: the new lines p that count with their free capacity into the side of the outage at its node n; none is in ``providers``.
    free: pl.DataFrame
    #: ``(o, d, c, n)``: the nodes whose deployment is a variable: those that change a flow of ``factors`` or of a line in ``switched``, or that such a line joins to u.
    with_variable: pl.DataFrame
    #: ``(p, o, n, d, c, value)``: ± (Φ[p,n] − Φ[p,u]) of the lines and nodes with a variable, − for downward reserve.
    factors: pl.DataFrame
    #: ``(o, d, value)``: what the deployments after each outage are counted in, MW: the power of two from the largest loss that they replace on.
    units: pl.DataFrame
    #: ``(p, o, d, c)``: the lines whose rows can bind.
    lines: pl.DataFrame
    #: ``(p, o, d, t)``: those of their rows that the solve has (``FlexData.n_1_injection_rows``); None: all of the blocks that are written.
    chosen_rows: "pl.DataFrame | None"
    #: ``(o, d, c)``: the cells that need a block: those with a line row, or with reserve that the requirement row of the group counts but that is
    #: not in the network of u (of another provider, or of the units left of what fails); elsewhere that row says the same.
    blocks: pl.DataFrame
    #: As ``FlexData.n_1_switched``, of these outages: the lines in whole units that the solve can bring into the network or out of it; without rows where nothing depends on them.
    switched: pl.DataFrame
    #: ``(p, o, n, d, c, flow, angle)`` of ``FlexData.n_1_switched_deployed`` for ``switched`` and the nodes with a variable.
    deployed: pl.DataFrame
    #: ``(a, o, n, d, c, value)``: 1 where the node n of a variable is in the area a (its first node) and u is not, −1 the other way round, the opposite for downward reserve.
    to_area: pl.DataFrame
    #: What fails, per direction (``_reserve._n_1_failing``).
    failing: dict

    def for_solve(self, d: "FlexData") -> "InjectionPlan":
        """This plan with the blocks and rows that the solve of *d* has, data that differ from those of the plan in nothing else."""
        rows = None if d.n_1_injection_rows is None else keys_utf8(d.n_1_injection_rows, ["p", "o", "d", "t"])
        return replace(self, written=blocks_to_write(d, self.steps), chosen_rows=rows)

    def rows(self) -> pl.DataFrame:
        """``(p, o, d, t)``: the lines, outages and steps whose two rows are written."""
        rows = self.lines.join(self.written, on=CELL)
        if self.chosen_rows is not None:
            rows = rows.join(self.chosen_rows, on=["p", "o", "d", "t"], how="semi")
        return rows.select("p", "o", "d", "t").sort("p", "o", "d", "t")


def at_split_nodes(d: "FlexData", frame: pl.DataFrame, process: str = "p", node: str = "n") -> pl.DataFrame:
    """*frame* (Utf8 keys) with the split node in the column *node* where that is one of the nodes of a split of the *process*: such rows can then be equal."""
    if d.n_1_split_node is None:
        return frame
    split = keys_utf8(d.n_1_split_node, ["p", "u", "n"]).select(pl.col("p").alias(process), pl.col("n").alias(node), __at="u")
    return (frame.join(split, on=[process, node], how="left", maintain_order="left").with_columns(pl.coalesce("__at", node).alias(node)).drop("__at"))


def _with_flow_nodes(d: "FlexData", rows: pl.DataFrame) -> pl.DataFrame:
    """The *rows* ``(p, n, …)`` (Utf8 keys) with ``n_held``, the node of a flow of p: n itself, and of a split node each of its nodes."""
    if d.n_1_split_node is None:
        return rows.with_columns(n_held="n")
    split = keys_utf8(d.n_1_split_node, ["p", "u", "n"]).select("p", n="u", __k="n")
    return rows.join(split, on=["p", "n"], how="left", maintain_order="left").with_columns(n_held=pl.coalesce("__k", "n")).drop("__k")


def has_outages(d) -> bool:
    """Injection outages in a solve that has the reserve that replaces them."""
    return (_has_rows(getattr(d, "n_1_injection", None)) and _has_rows(getattr(d, "reserve_upDown_group_method_n_1", None))
            and _has_rows(getattr(d, "process_reserve_upDown_node_active", None)) and d.process_source_sink is not None)


def blocks_to_write(d: "FlexData", steps: pl.DataFrame) -> pl.DataFrame:
    """Those of *steps* ``(o, d, t, c)`` (:func:`steps_with_outages`) whose block the solve has, where the cell needs one: ``FlexData.n_1_injection_blocks`` when it is
    set (a solve that is repeated with those that matter, :mod:`._n_1_check`), else all."""
    if d.n_1_injection_blocks is None:
        return steps
    return steps.join(keys_utf8(d.n_1_injection_blocks, ["o", "d", "t"]), on=["o", "d", "t"], how="semi", maintain_order="left")


def steps_with_outages(d: "FlexData", outages: pl.DataFrame) -> pl.DataFrame:
    """``(o, d, t, c)``: the *outages* ``(o, r, …)`` in the steps, with the case of the step: all but those where a
    market realization has released the reserve, and of a line those where its outage does not split the network."""
    steps = keys_utf8(d.dt.select("d", "t"), ["d", "t"]).join(keys_utf8(d.n_1_case, ["d", "t"]), on=["d", "t"], maintain_order="left")
    cells = outages.select("o", "r").join(steps, how="cross")
    if d.n_1_side is not None:
        cells = pl.concat([cells.join(d.n_1_side, on="o", how="anti", maintain_order="left"),
                           cells.join(keys_utf8(d.n_1_side, ["d"]), on=CELL, how="semi", maintain_order="left")])
    return _reserve_market.requirement_over(d, cells).select("o", "d", "t", "c")


def _within_reach(d: "FlexData", cells: pl.DataFrame, nodes: list[str]) -> pl.DataFrame:
    """``(o, d, c, n)``: those of the *nodes* that lines join to the node u of the outage after it, for the *cells* ``(o, d, c, u)``: the
    network of u with every line that the solve may have, or of a line its side of the split."""
    area = keys_utf8(d.n_1_area, ["n", "d"])
    split = pl.DataFrame(schema={"o": pl.Utf8, "n": pl.Utf8, "d": pl.Utf8, "c": pl.Int64}) if d.n_1_side is None else keys_utf8(d.n_1_side, ["n", "d"])
    there = (cells.join(split, on="o", how="anti").join(area.rename({"n": "u"}), on=["u", "d", "c"])
             .join(area.filter(pl.col("n").is_in(nodes)), on=["d", "c", "area"]))
    return pl.concat([there.select(*CELL, "n"), split.filter(pl.col("n").is_in(nodes)).join(cells, on=CELL, how="semi").select(*CELL, "n")])


def _replacing(d: "FlexData", everyone: pl.DataFrame, reach: pl.DataFrame) -> pl.DataFrame:
    """``(o, d, c, p, n)``: who can provide reserve for each failure, of *everyone* ``(o, p, n)`` that holds some; the one place that says it, for the rows, the
    results and whether a solve is N-1 secure.  *reach*: :func:`_within_reach`, of the nodes n and of the other nodes of these processes.

    A provider is in the network of u after the outage (*reach*).  It is no AC line of the network (``_reserve.providers_of_failures``), and it does not take the power from a node
    that a line can join to u then, a new one included: it would move power, and replace none.  Which side a new line joins such a node to does not matter
    (``FlexData.n_1_side_open``)."""
    ends = _other_ends(d).join(everyone, on=["p", "n"], how="semi")
    can = at_split_nodes(d, keys_utf8(_reserve.providers_of_failures(d).select("p", "n").unique(), ["p", "n"]))
    may_join = reach if d.n_1_side_open is None else pl.concat([reach.select(_AT_NODE), keys_utf8(d.n_1_side_open, ["o", "n", "d"]).select(_AT_NODE)])
    inside = everyone.join(can, on=["p", "n"], how="semi").join(reach, on=["o", "n"])
    moves = inside.join(ends, on=["p", "n"]).join(may_join.rename({"n": "m"}), on=[*CELL, "m"], how="semi")
    return inside.join(moves, on=[*CELL, "p", "n"], how="anti").select(*CELL, "p", "n")


def plan(d: "FlexData", limits, of_model: "InjectionPlan | None" = None) -> "InjectionPlan | None":
    """The injection outages of the solve; None without any.  *limits*: ``(p)`` → ``_n_1_security.line_limits``.  *of_model*: d is the data of the network that a solution
    built (``_n_1_flows.as_built``) and this the plan that it was solved with, whose variables it has; an outage in a network of which nothing is known is left out."""
    if not has_outages(d):
        return None
    gn = _reserve._group_nodes(d)
    failing = _reserve._n_1_failing(d, gn)
    if not failing:
        return None
    fails = pl.concat([keys_utf8(part["fail_g"], _ROW) for part in failing.values()])
    outages = (utf8_select(d.n_1_injection, ("o", "p", "n", "r", "ud", "g")).rename({"p": "p_fail", "n": "u"})
               .join(fails, on=_ROW, how="semi").sort("o"))
    steps = steps_with_outages(d, outages)
    if of_model is not None:
        known = keys_utf8(d.n_1_area.select("n", "d", "c"), ["n", "d"]).join(outages.select("o", n="u"), on="n").select(CELL)
        steps = steps.join(known, on=CELL, how="semi", maintain_order="left")
    if steps.height == 0:
        return None
    cells = steps.select(CELL).unique().join(outages, on="o")
    providers = at_split_nodes(d, keys_utf8(_reserve._providers_by_group(d, gn), ["p", "r", "ud", "n", "g"]))
    holders = (providers if d.n_1_split_node is None else providers.unique(maintain_order=True)).join(outages, on=["r", "ud", "g"])
    if d.p_process_reserve_upDown_node_reliability is None:
        holders = holders.clear()
    everyone = holders.filter(pl.col("p") != pl.col("p_fail")).select("o", "p", "n")
    free = _free_capacity.of_outages(d, steps.join(outages, on="o"))
    ends = _other_ends(d).join(everyone, on=["p", "n"], how="semi")
    reach = _within_reach(d, cells, pl.concat([everyone["n"], ends["m"], free["n"]]).unique().to_list())
    free = free.join(reach, on=_AT_NODE, how="semi")
    inside = _replacing(d, everyone, reach)
    if of_model is not None:
        inside = inside.join(of_model.providers, on=[*CELL, "p", "n"], how="semi")
    counted = cells.select(CELL).join(everyone.group_by("o").agg(all=pl.len()), on="o").join(
        inside.group_by(CELL).agg(near=pl.len()), on=CELL, how="left")
    short = counted.filter(pl.col("near").fill_null(0) < pl.col("all")).select(CELL)
    # The units left of what fails hold reserve at another node than u: the requirement row counts it, but it is not there.
    left = (holders.filter((pl.col("p") == pl.col("p_fail")) & (pl.col("n") != pl.col("u"))).select("o", *_ROW).unique()
            .join(_with_units_left(d, failing), on=_ROW).select("o", "d").unique())
    short = pl.concat([short, cells.join(left, on=["o", "d"], how="semi").select(CELL)])

    nodes = pl.concat([inside.select(_AT_NODE), free.select(_AT_NODE)]).unique()
    factors = _on_the_side(d, shifts(d, nodes, outages))
    most = _most_replaced(d, outages, limits)
    switched, through = _switched_lines(d, nodes.join(outages.select("o", "u"), on="o").filter(pl.col("n") != pl.col("u")), most)
    changes = factors.group_by("p", *CELL).agg(most=pl.col("value").abs().max()).with_columns(through=pl.lit(0.0))
    if through.height > 0:
        changes = pl.concat([changes, through.with_columns(most=pl.lit(0.0)).select(changes.columns)]).group_by("p", *CELL).agg(pl.col("most", "through").sum())
    limit = limits(changes.select("p").unique()).filter(pl.col("mw").is_finite())
    # No flow changes by more than what is lost.
    changed = pl.min_horizontal(pl.col("most") * pl.col("mw_lost") + pl.col("through"), pl.when(pl.col("through").is_finite()).then(pl.col("mw_lost")))
    lines = (changes.join(most, on=["o", "d"], how="left").join(limit, on=["p", "d"])
             # A loss that is not known can be any.
             .filter(pl.col("shrinks") | pl.col("mw_lost").is_null() | (changed > (pl.col("least") + ZERO) * pl.col("mw")))
             .select("p", *CELL).sort("p", *CELL))
    if of_model is not None:        # no deployment can overload another line, whatever is built
        lines = lines.join(of_model.lines, on=["p", *CELL], how="semi", maintain_order="left")
    factors = factors.join(lines, on=["p", *CELL], how="semi").sort("p", "o", "n", "d", "c")
    units = most.with_columns(value=pl.col("mw_lost").map_elements(counted_in, return_dtype=pl.Float64)).select("o", "d", "value")
    units = steps.select("o", "d").unique().join(units, on=["o", "d"], how="left").with_columns(pl.col("value").fill_null(1.0)).sort("o", "d")
    with_variable = factors.select(_AT_NODE).unique()
    # Where the solve cannot cut a provider off from u and no line has a row, any deployment is possible, whatever is built.
    switched = pl.concat([switched.filter("apart"), switched.filter(~pl.col("apart")).join(lines, on=CELL, how="semi")]).sort("p", *CELL)
    deployed, to_area = _of_switched_lines(d, switched, nodes, outages)
    if switched.height > 0:
        with_variable = pl.concat([with_variable, deployed.select(_AT_NODE), to_area.select(_AT_NODE)]).unique()
    if of_model is not None:
        with_variable, units = of_model.with_variable, of_model.units
    blocks = pl.concat([lines.select(CELL), short, switched.select(CELL)]).unique().sort(CELL)
    return InjectionPlan(outages, steps, steps, inside.sort(*CELL, "p", "n"), free.sort(*CELL, "p", "n"), with_variable, factors, units, lines, None, blocks,
                         switched.drop("apart"), deployed, to_area, failing).for_solve(d)


def _switched_lines(d: "FlexData", nodes: pl.DataFrame, most: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The switched lines in the network of the outages and cases of *nodes* ``(o, d, c, n, u)``, the nodes beside u where something can be deployed: as ``FlexData.n_1_switched``, with
    ``apart`` of ``n_1_switched_injection``; and ``(p, o, d, c, through)``, by how much at most, MW, they change the flow of each protected line, infinite for one of them.

    *most* ``(o, d, mw_lost)``: more than the largest loss is never deployed for a reason (what replaces the loss, scaled down to it, breaks no row), and a requirement
    that is not there is never above 0."""
    columns = ("own", "factor", "angle_own", "angle_factor", "most_flow", "big_m", "unit")
    if d.n_1_switched_injection is None or nodes.height == 0:
        text = dict.fromkeys(("p", "o", "d"), pl.Utf8) | {"c": pl.Int64}
        return pl.DataFrame(schema=text | dict.fromkeys(columns, pl.Float64) | {"apart": pl.Boolean}), pl.DataFrame(schema=text | {"through": pl.Float64})
    lost = pl.col("mw_lost").fill_null(0.0)
    table = (keys_utf8(d.n_1_switched_injection, ["p", "o", "d"]).join(nodes, on=CELL, how="semi").join(most, on=["o", "d"], how="left")
             .with_columns(moved=pl.when("new").then(lost).otherwise(pl.col("per_lost") * lost))
             .with_columns(own=pl.lit(1.0), factor=pl.lit(0.0), angle_own=pl.lit(1.0), angle_factor=pl.lit(0.0), most_flow=pl.col("most") + lost,
                           big_m=pl.col("big_m") + pl.col("per_lost") * lost, unit=pl.col("moved").map_elements(counted_in, return_dtype=pl.Float64)).sort("p", *CELL))
    of_line = (keys_utf8(d.n_1_switched_factor, ["p", "o", "p_switched", "d"]).join(table.select(*CELL, "moved", p_switched="p"), on=[*CELL, "p_switched"])
               .filter(pl.col("flow") != 0.0).group_by("p", *CELL).agg(through=(pl.col("flow").abs() * pl.col("moved")).sum())
               .join(d.n_1_injection_line.select(pl.col("o", "p").cast(pl.Utf8)), on=["o", "p"], how="semi")
               .join(table.select("p", *CELL, itself=pl.lit(True)), on=["p", *CELL], how="left")
               .with_columns(through=pl.when(pl.col("itself")).then(float("inf")).otherwise(pl.col("through"))))
    return table.select("p", *CELL, *columns, "apart"), of_line.select("p", *CELL, "through")


def _of_switched_lines(d: "FlexData", switched: pl.DataFrame, nodes: pl.DataFrame, outages: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``deployed`` and ``to_area`` of :class:`InjectionPlan` for the lines *switched* and the *nodes* ``(o, d, c, n)``."""
    text = {"o": pl.Utf8, "n": pl.Utf8, "d": pl.Utf8, "c": pl.Int64}
    if switched.height == 0:
        return (pl.DataFrame(schema={"p": pl.Utf8, **text, "flow": pl.Float64, "angle": pl.Float64}), pl.DataFrame(schema={"a": pl.Utf8, **text, "value": pl.Float64}))
    nodes = nodes.join(switched, on=CELL, how="semi")
    deployed = (pl.DataFrame(schema={"p": pl.Utf8, **text, "flow": pl.Float64, "angle": pl.Float64}) if d.n_1_switched_deployed is None else
                keys_utf8(d.n_1_switched_deployed, ["p", "o", "n", "d"]).join(nodes, on=_AT_NODE, how="semi").sort("p", *_AT_NODE))
    base = keys_utf8(d.n_1_area.select("n", "d", "c", "base"), ["n", "d", "base"])
    sign = pl.when(pl.col("ud") == "down").then(-1.0).otherwise(1.0)
    across = (nodes.join(outages.select("o", "u", "ud"), on="o").join(base, on=["n", "d", "c"]).join(base.rename({"n": "u", "base": "of_u"}), on=["u", "d", "c"])
              .filter(pl.col("base") != pl.col("of_u")))
    return deployed, pl.concat([across.select(*_AT_NODE, a="base", value=sign), across.select(*_AT_NODE, a="of_u", value=-sign)]).select(
        "a", *text, "value").sort("a", *_AT_NODE)


def _with_units_left(d: "FlexData", failing: dict) -> pl.DataFrame:
    """``(r, ud, g, p_fail, d)``: the failing processes *failing* that can have more than one subunit in some step of the period, of which one fails."""
    several = _failure.periods_with_subunits_left(d)
    if several is None:
        return pl.DataFrame(schema=dict.fromkeys((*_ROW, "d"), pl.Utf8))
    rows = pl.concat([keys_utf8(part["fail_g"], _ROW) for part in failing.values()]).unique()
    return rows.join(several.rename({"p": "p_fail"}), on="p_fail").select(*_ROW, "d")


def nothing_elsewhere(part: dict) -> "pl.DataFrame | None":
    """``(r, ud, g, p_fail)`` of one direction *part* of ``_reserve._n_1_failing``: what fails is a full subunit or at most one there (``_failure``), which
    does not say how much of it is at which node, so all of it is asked for at u, the safe side.  None without any."""
    rows = [part[name].select(_ROW) for name in ("full", "exact") if part[name] is not None]
    return pl.concat(rows).unique(maintain_order=True) if rows else None


def _other_ends(d: "FlexData") -> pl.DataFrame:
    """``(p, n, m)``: the process p can bring power to node n (or a split node) by taking it from node m, or the other way round."""
    arcs = utf8_select(d.process_source_sink, ("p", "source", "sink"))
    nodes = pl.col("n").is_in(d.n_1_area["n"].cast(pl.Utf8).unique().to_list())
    into, out = (arcs.select("p", n=side).unique().filter(nodes) for side in ("sink", "source"))
    pairs = into.join(out.rename({"n": "m"}), on="p").filter(pl.col("n") != pl.col("m"))
    return at_split_nodes(d, pl.concat([pairs, pairs.select("p", n="m", m="n")])).unique()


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


def _on_the_side(d: "FlexData", rows: pl.DataFrame) -> pl.DataFrame:
    """The *rows* ``(p, o, d, c, …)`` without the lines that are not on the side of an outage that splits the network.  Without lines in whole units there is none: Φ is the same at all
    nodes of the side for a line outside it.  At a node that only a new line joins to the side it is not."""
    if d.n_1_side is None or d.n_1_switched_injection is None:
        return rows
    ends = utf8_select(_dc_power_flow.dc_arcs_frame(d), ("p", "source", "sink"))
    side = keys_utf8(d.n_1_side, ["o", "n", "d"])
    split = side.select(CELL).unique()
    inside = split.join(ends, how="cross")
    for end in ("source", "sink"):
        inside = inside.join(side.rename({"n": end}), on=[*CELL, end], how="semi")
    return pl.concat([rows.join(split, on=CELL, how="anti"), rows.join(inside, on=["p", *CELL], how="semi")])


def _most_replaced(d: "FlexData", outages: pl.DataFrame, limits) -> pl.DataFrame:
    """``(o, d, mw_lost)``: no outage loses more than the largest requirement of its reserve group, and that of a line no more than its
    ``large_failure_ratio`` times its capacity, unless this solve can raise it in any size."""
    scale = _reserve.reserve_shortfall_scale(d)
    if scale is None:
        return pl.DataFrame(schema={"o": pl.Utf8, "d": pl.Utf8, "mw_lost": pl.Float64})
    largest = keys_utf8(scale.frame, ["r", "ud", "g", "d"]).group_by("r", "ud", "g", "d").agg(mw_lost=pl.col("value").max())
    most = outages.join(largest, on=["r", "ud", "g"])
    if d.n_1_switched_injection is not None:
        # The bounds of the lines that may not be there follow from the loss, so it is that of each outage, not the largest of its group.
        of_each = _reserve.largest_failures(d).group_by("r", "ud", "g", "d", p_fail="p").agg(mw_lost=pl.col("value").max())
        most = outages.join(of_each, on=_ROW)
    if d.n_1_side is None:
        return most.select("o", "d", "mw_lost")
    ratio = keys_utf8(d.p_process_reserve_upDown_node_large_failure_ratio_value.frame.select("p", "r", "ud", "n", ratio="value"), ["p", "r", "ud", "n"])
    lines = outages.join(d.n_1_side, on="o", how="semi")
    capacity = limits(lines.select(p="p_fail").unique()).filter(~(pl.col("built") | pl.col("extended"))).select("p", "d", most=pl.col("most") * pl.col("mw"))
    if d.n_1_switched_injection is not None:
        # Of a line in whole units that the solve can build: the most that its limits allow.
        whole = lines.select(p="p_fail").unique().join(utf8_select(d.dc_line_switched, ("p",)), on="p", how="semi")
        capacity = pl.concat([capacity.join(whole, on="p", how="anti"), most_power(d, whole).select("p", "d", "most")])
    of_line = (lines.join(capacity, left_on="p_fail", right_on="p").join(ratio, left_on=["p_fail", "r", "ud", "u"], right_on=["p", "r", "ud", "n"])
               .select("o", "d", carried=pl.col("ratio") * pl.col("most")))
    return most.join(of_line, on=["o", "d"], how="left").select("o", "d", mw_lost=pl.min_horizontal("mw_lost", "carried"))


# ---------------------------------------------------------------------------
# Variables


def _on_axes(b: "_Build", frame: pl.DataFrame, *text: str) -> pl.DataFrame:
    """*frame* with the dtypes of the model's axes (the names of the outages stay Utf8, and the columns *text*: a split node is not on the node axis)."""
    d = b.d
    like = {"p": d.p_unitsize.frame.schema["p"], "p_fail": b.d.p_unitsize.frame.schema["p"], "n": b.v_reserve.frame.schema["n"], "n_held": b.v_reserve.frame.schema["n"],
            **{c: b.v_reserve.frame.schema[c] for c in ("r", "ud")}, "g": d.reserve_upDown_group.schema["g"],
            "d": d.dt.schema["d"], "t": d.dt.schema["t"]}
    return frame.with_columns(pl.col(c).cast(like[c]) for c in frame.columns if c in like and c not in text)


def add_variables(b: "_Build") -> None:
    """The deployments of the blocks of ``b.n_1_injection`` and the reserve that they count for."""
    found = b.n_1_injection
    if found is None or found.blocks.join(found.written, on=CELL, how="semi").height == 0:
        return

    # ─── VAR. ─── v_n_1_deployed ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_deployed[o,n,d,t] ≥ 0, in units of unit[o,d] MW   ∀ outages o of a unit, a storage, a link that leaves the network or, for each side with a ratio, a line
    #   that splits it, (d,t) with a block (blocks_to_write), n = the nodes with a provider whose deployment changes the flow of a line with a row, or the flow or the
    #   angle difference of a line in whole units that the solve decides on, or is in another area than the outage (InjectionPlan.with_variable)
    # Reserve that the providers at node n would deploy after outage o (n can be the split node of a unit with a fixed_flow_share, whose nodes get their shares of it), with what new lines that end at n bring from the other side of a split.  unit = the power of two from the largest loss on (InjectionPlan.units): a factor
    # that the build makes 0 (small_number_threshold) then stands for no more than that many MW.  One set of values per outage: each is a state of
    # its own that never happens together with another.  No cost, and no flow of the solution changes.
    cells = found.with_variable.join(found.written, on=CELL).select("o", "n", "d", "t").sort("o", "n", "d", "t")
    if cells.height > 0:
        b.v_n_1_deployed = b.m.add_var("v_n_1_deployed", ("o", "n", "d", "t"), _on_axes(b, cells, "n"), lower=0.0)

    # ─── VAR. ─── v_n_1_replaced ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_replaced[r,ud,g,f,d,t] ≥ 0   ∀ failing processes f with a block, for each requirement (r,ud,g) that covers them
    # The reserve that counts for the failure of f, MW: what the providers hold and the lines can carry to the node of f.  It
    # takes the place of v_reserve_total in reserveBalance_{up,down}_n_1_eq of f, f's own reserve included as there.  No cost.
    index = (found.blocks.join(found.written, on=CELL).join(found.outages, on="o").select(*_ROW, "d", "t").unique().sort(*_ROW, "d", "t"))
    b.v_n_1_replaced = b.m.add_var("v_n_1_replaced", (*_ROW, "d", "t"), _on_axes(b, index), lower=0.0)


# ---------------------------------------------------------------------------
# Constraints


def coefficient(b: "_Build", frame: pl.DataFrame, keys: tuple[str, ...], *text: str) -> Param:
    """*frame* ``(*keys, d, c, value)`` per period, or per step when the lines in service change within a period; the keys *text* stay Utf8."""
    if int(b.d.n_1_case["c"].max()) == 0:
        return Param((*keys, "d"), _on_axes(b, frame.select(*keys, "d", "value"), *text))
    steps = b.n_1_injection.written
    return Param((*keys, "d", "t"), _on_axes(b, frame.join(steps, on=CELL).select(*keys, "d", "t", "value"), *text))


def flow_shift(b: "_Build", rows: pl.DataFrame) -> dict:
    """What the deployment after outage o adds to the flow of line p on the *rows* ``(p, o, d, t)``, MW, open dims (p, o, d, t)."""
    if b.v_n_1_deployed is None:
        return {}
    factors = b.n_1_injection.factors.join(keys_utf8(rows.select("p", "o", "d").unique(), ["p", "o", "d"]), on=["p", "o", "d"], how="semi", maintain_order="left")
    return {"deployed": Sum(_deployed(b) * coefficient(b, factors, ("p", "o", "n"), "n"), over=("n",))} if factors.height > 0 else {}


def shift_of_switched(b: "_Build", column: str) -> dict:
    """The same for the lines of ``InjectionPlan.switched``: in the flow (*column* ``flow``), or in the susceptance · angle difference (``angle``)."""
    if b.v_n_1_deployed is None:       # no outage, or none with a block yet
        return {}
    factors = b.n_1_injection.deployed.filter(pl.col(column) != 0.0)
    if factors.height == 0:
        return {}
    return {"deployed": Sum(_deployed(b) * coefficient(b, factors.rename({column: "value"}), ("p", "o", "n"), "n"), over=("n",))}


def into_area(b: "_Build") -> dict:
    """What the deployments after outage o bring into the area ``n`` (its first node) less what they replace there, MW, open dims (n, o, d, t)."""
    if b.v_n_1_deployed is None or b.n_1_injection.to_area.height == 0:
        return {}
    at_node = coefficient(b, b.n_1_injection.to_area.rename({"n": "n_deployed", "a": "n"}), ("n", "o", "n_deployed"))
    return {"deployed": Sum(_var_view(b.v_n_1_deployed, "__by_area", {"n": "n_deployed"}) * Param(("o", "d"), _on_axes(b, b.n_1_injection.units)) * at_node, over=("n_deployed",))}


def _deployed(b: "_Build"):
    """The deployments, MW."""
    return b.v_n_1_deployed * Param(("o", "d"), _on_axes(b, b.n_1_injection.units))


def add_constraints(b: "_Build") -> None:
    """n_1_deployment_limit, n_1_replacement and n_1_replaced_upper."""
    if b.v_n_1_replaced is None:
        return
    m, d, found = b.m, b.d, b.n_1_injection
    held = b.v_reserve * d.p_unitsize * d.p_process_reserve_upDown_node_reliability
    of_node = {"n": "n_held"}
    held_at = _var_view(b.v_reserve, "", of_node) * d.p_unitsize * Param(
        ("p", "r", "ud", "n_held"), d.p_process_reserve_upDown_node_reliability.frame.rename(of_node))
    requirement = found.outages.select("o", *_ROW)
    with_variable = found.with_variable
    free = found.free.join(found.written, on=CELL).join(found.outages, on="o")

    # ─── EQ. ─── n_1_deployment_limit ────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # unit[o,d] · v_n_1_deployed[o,n,d,t] − Σ_{p ≠ f : (p,r,ud,n) ∈ pruna_g} Σ_{k ∈ nodes(p,n)} v_reserve[p,r,ud,k,d,t] · unitsize[p] · reliability[p,r,ud,k] − Σ_{q : (o,q,n) ∈ free} free[q,n,d,t]  ≤  0
    #   ∀ (o,n,d,t) of v_n_1_deployed;   f, (r,ud,g) = what fails in o and the requirement that covers it
    #   pruna_g = the providers of g that can deploy at n (InjectionPlan.providers);   nodes(p,n) = n, or the nodes of p with a fixed_flow_share where n is its split node
    #   free[q,n,d,t] = rate[q,d,t] · unitsize[q] · cap[q,d] − the flow of q into n (upward reserve; out of n for downward): the new lines q that join the side of the outage of a line
    #     to the other one at n (InjectionPlan.free, _free_capacity);  rate = availability · post_outage_rating_ratio
    # The providers at a node deploy no more than the reserve that they hold, as far as it counts, and a new line no more than it can carry beside its flow.
    if b.v_n_1_deployed is not None:
        # Per step: a link between two nodes can deploy only in the steps where they are in different parts of the network.
        at_node = (_with_flow_nodes(d, found.providers.join(with_variable, on=[*CELL, "n"], how="semi")).join(found.written, on=CELL)
                   .join(requirement, on="o").select("o", "p", "n", "n_held", "r", "ud", "d", "t").sort("o", "p", "n", "n_held", "d", "t"))
        limit = {"deployed": _deployed(b)}
        if at_node.height > 0:
            limit["reserve_neg"] = -Sum(Where(held_at, _on_axes(b, at_node, "n")), over=("p", "r", "ud", "n_held"))
        brought, built = _free_capacity.terms(b, free.join(with_variable, on=_AT_NODE, how="semi").with_columns(node="n"), ("o", "n"), "_at_node")
        m.add_cstr("n_1_deployment_limit", over=b.v_n_1_deployed.frame.select("o", "n", "d", "t"), sense="<=",
                   lhs_terms=limit | {f"{key}_neg": -term for key, term in brought.items()}, rhs_terms=built or {"zero": 0.0})

    # ─── EQ. ─── n_1_replacement ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_n unit[o,d] · v_n_1_deployed[o,n,d,t] + Σ_{(p,n) ∈ direct} v_reserve[p,r,ud,n,d,t] · unitsize[p] · reliability[p,r,ud,n] + Σ_{(q,n) ∈ free, no v_n_1_deployed at n} free[q,n,d,t]
    #   + elsewhere[o,d,t] − v_n_1_replaced[r,ud,g,f,d,t]  ≥  0        ∀ (o,d,t) with a block
    #   direct    = the providers, with each node of a split one, in the network of u (of a line: on the side of u, after the split) that have no v_n_1_deployed (at u, or without effect on a line with a row), and
    #               the units of f itself: their reserve is at u and changes no flow
    #   elsewhere = what fails of f at the nodes of g outside this network (those with a ratio; the other end of a line), and the reserve that f loses at any other
    #               node of g than u, with a ratio or not: x_e + own_e, or / n with an equal share (_failure).
    #               0 with the other methods (nothing_elsewhere; the safe side: more is then asked at u)
    # What counts for the failure of f is what can be brought to its node u.  With the requirement row of f
    # (v_n_1_replaced + shortfall ≥ loss) the deployments replace the loss but for the priced shortfall.
    # ─── EQ. ─── n_1_replaced_upper ──────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_n_1_replaced[r,ud,g,f,d,t] − v_reserve_total[r,ud,g,d,t] − v_free_capacity[r,ud,g,f,d,t]  ≤  0     ∀ (r,ud,g,f) with a flow x_e, (d,t) with a block
    # No more than the group holds, and than the new lines beside f can take over (_free_capacity).  Without an elsewhere the row above says so.
    cells = found.blocks.join(found.written, on=CELL).join(requirement, on="o")
    over = _on_axes(b, cells.select("o", *_ROW, "d", "t").sort("o", "d", "t"))
    direct = pl.concat([
        found.providers.join(found.blocks, on=CELL, how="semi").join(with_variable, on=[*CELL, "n"], how="anti").select(*CELL, "p", "n"),
        found.blocks.join(found.outages, on="o").select(*CELL, p="p_fail", n="u").join(
            at_split_nodes(d, keys_utf8(d.process_reserve_upDown_node_active, ["p", "n"])), on=["p", "n"], how="semi")])
    direct = _with_flow_nodes(d, direct).drop("n").rename({"n_held": "n"})
    direct = _on_axes(b, direct.join(cells, on=CELL).select("p", "r", "ud", "n", "o", "g", "p_fail", "d", "t").sort("o", "p", "n", "d", "t"))
    lhs: dict = {"replaced_neg": -b.v_n_1_replaced}
    if b.v_n_1_deployed is not None:
        lhs["deployed"] = Sum(_deployed(b), over=("n",))
    if direct.height > 0:
        lhs["direct"] = Sum(Where(held, direct), over=("p", "n"))
    elsewhere, partly = _elsewhere(b)
    brought, built = _free_capacity.terms(b, free.join(found.blocks, on=CELL, how="semi").join(with_variable, on=_AT_NODE, how="anti").rename({"n": "node"}), ("o", *_ROW), "_direct")
    m.add_cstr("n_1_replacement", over=over, sense=">=", lhs_terms=lhs | elsewhere | brought,
               rhs_terms={key: -term for key, term in built.items()} or {"zero": 0.0})
    if partly is not None and b.v_reserve_total is not None:
        both = b.v_n_1_replaced.frame.select(*_ROW, "d", "t").join(partly, on=_ROW, how="semi", maintain_order="left")
        if both.height > 0:
            taken = {} if b.v_free_capacity is None else {"free_neg": -b.v_free_capacity}
            m.add_cstr("n_1_replaced_upper", over=both, sense="<=",
                       lhs_terms={"replaced": b.v_n_1_replaced, "total_neg": -b.v_reserve_total, **taken}, rhs_terms={"zero": 0.0})


def _elsewhere(b: "_Build") -> "tuple[dict, pl.DataFrame | None]":
    """The terms ``elsewhere`` of n_1_replacement, and the ``(r, ud, g, p_fail)`` that have a flow in one."""
    found, d = b.n_1_injection, b.d
    node = _on_axes(b, found.outages.select("o", *_ROW, __u=pl.col("u")))
    providers = _reserve._providers_by_group(d, _reserve._group_nodes(d)).with_columns(p_fail=pl.col("p"))
    terms: dict = {}
    rows: list[pl.DataFrame] = []

    def away(frame: "pl.DataFrame | None") -> "pl.DataFrame | None":
        """The rows of *frame* ``(p_fail, r, ud, g, n, …)`` at other nodes than that of the outage, with its name."""
        if frame is None:
            return None
        named = at_split_nodes(d, frame.join(node, on=_ROW).with_columns(__p=pl.col("p_fail").cast(pl.Utf8), __n=pl.col("n").cast(pl.Utf8)), "__p", "__n")
        out = named.filter(pl.col("__n") != pl.col("__u").cast(pl.Utf8)).drop("__u", "__p", "__n")
        return out if out.height > 0 else None

    for ud, part in found.failing.items():
        arcs, back = away(part["fail_arcs"]), away(part["fail_back_arcs"])
        own = away(providers.join(part["fail_g"], on=_ROW, how="semi"))
        at_u = nothing_elsewhere(part)
        if at_u is not None:
            arcs, back, own = (None if f is None else f.join(at_u, on=_ROW, how="anti") for f in (arcs, back, own))
        flows = {}
        if ends := [f.select(_ROW) for f in (arcs, back) if _has_rows(f)]:
            rows += ends
            flows = _reserve.failing_flow_terms(b, ud, arcs, back if _has_rows(back) else None, part["share"])
        if _has_rows(own):
            flows["own"] = _reserve.own_reserve(b, own, part["share"])
        terms |= {f"elsewhere_{ud}_{key}": term for key, term in flows.items()}
    return terms, (pl.concat(rows).unique() if rows else None)


__all__ = ["CELL", "InjectionPlan", "add_constraints", "add_variables", "at_split_nodes", "blocks_to_write", "coefficient", "flow_shift", "has_outages", "plan",
           "into_area", "shift_of_switched", "shifts"]
