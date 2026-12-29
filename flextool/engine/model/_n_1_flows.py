"""The flows after each outage of N-1 security, from a solution.

:func:`flows_after_outages` gives them one outage at a time, so that a reader folds the product line × outage × step (which
can be hundreds of millions of values) to what it needs without ever holding it: arrays of line × step only.  The reader
chooses the pairs (line, outage) and the steps.

After an outage that takes power from the network (``FlexData.n_1_injection``) the reserve that replaces it flows as well.  Which
providers deploy it is what the solution chose (:func:`_deployments`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

import numpy as np
import polars as pl

from flextool.engine.model._dc_power_flow import dc_arcs_frame
from flextool.engine.model._n_1_injection import CELL, InjectionPlan, shifts
from flextool.engine.model._n_1_security import injection_plan, line_rates
from flextool.engine.model._reserve import reserve_shortfall_scale
from flextool.engine.output._coarse_flows import net_flow_values, var_values
from flextool.engine.output._reserve_report import one_unit_lost
from flextool.engine.preprocess.flex_data._line_capacity import NO_CAPACITY
from flextool.process_outputs._derived_params import entity_capacity_long

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData

ARC = ("p", "source", "sink")
#: A flow after an outage is above the rating of the line when it is more than this share of the rating above it: the noise of a solver.
#: The one limit for the rows that a solve is repeated with, for the tables and for the statement that a solve is N-1 secure.
TOLERANCE = 1e-6
#: What fails brings nothing in a step where it loses less than this, MW: the noise of a solver.
NO_LOSS = 1e-5


def named(frame: pl.DataFrame, *columns: str) -> pl.DataFrame:
    """*columns* of *frame*, the labels as Utf8."""
    return frame.select(pl.col(c) if frame.schema[c].is_numeric() else pl.col(c).cast(pl.Utf8) for c in columns)


class Steps:
    """The steps of a solve (*realized*: only these), with the case (the lines in service) of each."""

    def __init__(self, d: "FlexData", realized: "pl.DataFrame | None") -> None:
        steps = named(d.dt, "d", "t").join(named(d.n_1_case, "d", "t", "c"), on=["d", "t"], how="left", maintain_order="left")
        if realized is not None:
            steps = steps.join(realized.rename({"period": "d", "time": "t"}), on=["d", "t"], how="semi", maintain_order="left")
        self.frame = steps.with_row_index("step")
        self.of_case: dict[tuple[str, int], np.ndarray] = {
            key: group["step"].to_numpy() for key, group in self.frame.group_by("d", "c", maintain_order=True)}

    def grid(self, frame: "pl.DataFrame | None", labels: pl.DataFrame, value: str = "value", per: tuple[str, ...] = ("d", "t")) -> np.ndarray:
        """``[label, step]``: the *value* of *frame* (the columns of *labels*, and *per*: ``d``, ``t``, or ``d`` alone for a value per
        period), 0 where it has none."""
        out = np.zeros((labels.height, self.frame.height))
        if frame is None or frame.height == 0:
            return out
        cells = (named(frame, *labels.columns, *per, value).join(labels.with_row_index("label"), on=labels.columns)
                 .join(self.frame.select("step", *per), on=per))
        out[cells["label"].to_numpy(), cells["step"].to_numpy()] = cells[value].to_numpy()
        return out


def arc_flows(d: "FlexData", sol: "Solution", steps: Steps, arcs: pl.DataFrame) -> np.ndarray:
    """``[arc, step]`` MW of the flow arcs *arcs* ``(p, source, sink)``, from source to sink."""
    flow = net_flow_values(sol, d)
    if flow is None:
        return np.zeros((arcs.height, steps.frame.height))
    size = named(d.p_unitsize.frame, "p", "value").rename({"value": "size"})
    flow = (named(flow, *ARC, "d", "t", "value").join(arcs, on=ARC, how="semi").join(size, on="p")
            .with_columns(value=pl.col("value") * pl.col("size")))
    return steps.grid(flow, arcs)


@dataclass(frozen=True)
class OutageFlows:
    """The flows of the *lines* after the *outages* ``(p)`` / ``(o)``, both sorted by name.

    ``rating`` ``[line, step]``: the rating after an outage, MW, of all circuits (``R`` of the rows n_1_rating), with the
    capacity of the solution (invested, retired); infinite or NaN without a limit.  Iterating gives, per period, outage in the
    order of the names, and case,

        outage   the row of ``outages``
        at       the index of a ``[line, step]`` array for the lines and steps of this block
        after    own[l,o] · f_l + factor[l,o] · f_o     MW, first to second node, with the flows f before the outage; and after an
                 outage that takes power from the network f_l + Σ_n (± (Φ[l,n] − Φ[l,u])) · deployed[o,n], NaN in the steps where
                 what fails brings nothing: no outage there
        share    share[l,o], one column: the rating after this outage is ``share · rating[at]``

    ``scale`` ``[line, step]``, MW: the rating that differences are measured against (:func:`rating_scale`), also of a line that may carry
    nothing.  ``tolerance`` = :data:`TOLERANCE` · scale.
    """

    lines: pl.DataFrame
    outages: pl.DataFrame
    rating: np.ndarray
    scale: np.ndarray
    steps: Steps
    pairs: pl.DataFrame
    before: np.ndarray
    lost: np.ndarray
    deployed: "dict[int, _Deployed]"

    @property
    def tolerance(self) -> np.ndarray:
        """``[line, step]`` MW, a new array at each call."""
        return TOLERANCE * self.scale

    def __iter__(self) -> "Iterator[tuple[int, tuple[np.ndarray, np.ndarray], np.ndarray, np.ndarray]]":
        for (period, outage, case), pair in self.pairs.group_by("d", "outage", "c", maintain_order=True):
            at = np.ix_(pair["line"].to_numpy(), self.steps.of_case[period, case])
            after = (pair["own"].to_numpy()[:, None] * self.before[at]
                     + pair["factor"].to_numpy()[:, None] * self.lost[outage, at[1]])
            if outage in self.deployed:
                after = after + self.deployed[outage].shift(period, case, at)
            yield outage, at, after, pair["share"].to_numpy()[:, None]


@dataclass(frozen=True)
class _Deployed:
    """What replaces the power of one outage: ``mw`` ``[node, step]``, NaN in a step without a loss, and per ``(period, case)`` the change
    of the flow of each line per MW at each node, ``[line, node]``."""

    mw: np.ndarray
    factor: dict[tuple[str, int], np.ndarray]

    def shift(self, period: str, case: int, at: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """``[line, step]`` MW at the lines and steps *at*."""
        steps = at[1][0]
        lost = ~np.isnan(self.mw[0, steps])
        out = np.full((len(at[0]), len(steps)), np.nan)
        out[:, lost] = 0.0
        if (period, case) in self.factor:
            out[:, lost] = self.factor[period, case][at[0][:, 0]] @ self.mw[:, steps[lost]]
        return out


def _deployments(d: "FlexData", sol: "Solution", steps: Steps, outages: pl.DataFrame, lines: pl.DataFrame) -> "dict[int, _Deployed]":
    """The deployments after the *outages* ``(o)`` that take power from the network, keyed by their row, for the *lines* ``(p)``.

    Per outage and step, with the loss of the solution and R = loss − shortfall, at least 0, what has to come::

        at a node with a variable     v_n_1_deployed[o,n], all of them × R / their sum where that is more than R: a row that does not bind
                                      leaves the solver free to deploy more than is lost
        the rest of R                 the reserve of the other providers in the network (at the node of the outage, or without effect on a
                                      line with a row) and of the units left of what fails, each in proportion to what it holds

    The flows of the first are within the limits of the rows, also when they are scaled down: they lie between the flows before the outage and
    those of the variables.  The lines on which the second have an effect have no row because no deployment of the loss can overload them."""
    found = injection_plan(d)
    if found is None:
        return {}
    listed = found.outages.join(outages.with_row_index("outage"), on="o")
    if listed.height == 0:
        return {}
    losses = _losses(d, sol, steps, listed)
    held = _held(d, sol, steps, found)
    chosen = var_values(sol, d, "v_n_1_deployed")
    with_variable = found.factors.select(*CELL, "n").unique()
    out = {}
    for row in listed.sort("o").iter_rows(named=True):
        name, lost, short = row["o"], *losses[row["o"]]
        needed = np.maximum(lost - short, 0.0)
        there = found.providers.filter(pl.col("o") == name).select("d", "c", "p", "n")
        nodes = there.select("n").unique().sort("n")
        if nodes.height == 0:
            nodes = pl.DataFrame({"n": [row["u"]]})
        variable = np.zeros((nodes.height, steps.frame.height))
        if chosen is not None:
            variable = np.maximum(steps.grid(chosen.filter(pl.col("o").cast(pl.Utf8) == name), nodes), 0.0)
        total = variable.sum(axis=0)
        variable *= np.divide(needed, total, out=np.ones_like(total), where=total > needed)
        # The providers without a variable, per case, and what is left of the process itself (at the node u: no effect on a line).
        direct = np.zeros_like(variable)
        keys = [row[c] for c in ("r", "ud", "g")]
        for (period, case), group in there.group_by("d", "c", maintain_order=True):
            free = group.join(with_variable.filter(pl.col("o") == name), on=["d", "c", "n"], how="anti")
            if (period, case) not in steps.of_case or free.height == 0:
                continue
            at = steps.of_case[period, case]
            for p, n in free.select("p", "n").iter_rows():
                if (p, *keys[:2], n) in held:
                    direct[nodes["n"].index_of(n), at] += held[p, *keys[:2], n][at]
        own = held.get((row["p_fail"], *keys[:2], row["u"]), np.zeros(steps.frame.height))
        rest, left = needed - variable.sum(axis=0), direct.sum(axis=0) + own
        direct *= np.minimum(np.divide(rest, left, out=np.zeros_like(rest), where=left > 0.0), 1.0)
        mw = np.where(lost > NO_LOSS, variable + direct, np.nan)
        out[row["outage"]] = _Deployed(mw, _factors(d, there, found.outages.filter(pl.col("o") == name), nodes, lines))
    return out


def _factors(d: "FlexData", there: pl.DataFrame, outage: pl.DataFrame, nodes: pl.DataFrame, lines: pl.DataFrame) -> dict[tuple[str, int], np.ndarray]:
    """``{(period, case): [line, node]}``: the factors of one *outage* at the *nodes* where it has providers *there* ``(d, c, p, n)``."""
    cells = there.select("d", "c", "n").unique().with_columns(o=pl.lit(outage["o"][0]))
    shift = shifts(d, cells, outage).join(lines.with_row_index("line"), on="p").join(nodes.with_row_index("node"), on="n")
    out = {}
    for (period, case), group in shift.group_by("d", "c", maintain_order=True):
        out[period, case] = np.zeros((lines.height, nodes.height))
        out[period, case][group["line"].to_numpy(), group["node"].to_numpy()] = group["value"].to_numpy()
    return out


def _held(d: "FlexData", sol: "Solution", steps: Steps, found: InjectionPlan) -> "dict[tuple, np.ndarray]":
    """``{(p, r, ud, n): [step]}`` MW × reliability of the reserve that the providers of the outages, and what fails in them, hold."""
    keys = ["p", "r", "ud", "n"]
    values = var_values(sol, d, "v_reserve")
    if values is None or d.p_process_reserve_upDown_node_reliability is None:
        return {}
    wanted = pl.concat([found.providers.select("o", "p", "n").unique(), found.outages.select("o", p="p_fail", n="u")]).join(
        found.outages.select("o", "r", "ud"), on="o").select(keys).unique().sort(keys)
    size = named(d.p_unitsize.frame, "p", "value").rename({"value": "size"})
    share = named(d.p_process_reserve_upDown_node_reliability.frame, *keys, "value").rename({"value": "share"})
    mw = (named(values, *keys, "d", "t", "value").join(size, on="p").join(share, on=keys)
          .with_columns(value=pl.col("value") * pl.col("size") * pl.col("share")))
    grid = steps.grid(mw, wanted)
    return {key: grid[i] for i, key in enumerate(wanted.iter_rows())}


def _losses(d: "FlexData", sol: "Solution", steps: Steps, outages: pl.DataFrame) -> "dict[str, tuple[np.ndarray, np.ndarray]]":
    """``{outage: (lost, short)}`` ``[step]`` MW of the *outages* (``InjectionPlan.outages``): what one failing unit loses at the node of the
    outage, × large_failure_ratio, as the requirement of the reserve counts it, and the shortfall of that requirement."""
    lost = one_unit_lost(d, sol)
    scale, short = reserve_shortfall_scale(d), var_values(sol, d, "vq_reserve")
    keys = ["r", "ud", "g"]
    if scale is not None and short is not None:
        short = (named(short, *keys, "d", "t", "value").join(named(scale.frame, *keys, "d", "t", "value"), on=[*keys, "d", "t"], suffix="_scale")
                 .with_columns(value=pl.col("value") * pl.col("value_scale")))
    labels = outages.select(*keys, f="p_fail", n="u")
    of_loss, of_short = steps.grid(lost, labels), steps.grid(short, labels.select(keys).unique().sort(keys))
    group = {key: i for i, key in enumerate(labels.select(keys).unique().sort(keys).iter_rows())}
    return {o: (of_loss[i], of_short[group[tuple(key)]]) for i, (o, *key) in enumerate(outages.select("o", *keys).iter_rows())}


def checked_pairs(d: "FlexData") -> "pl.DataFrame | None":
    """Every pair that N-1 security checks, for :func:`flows_after_outages`: ``(p, o, d, c, own, factor, share)`` of ``n_1_pair``, one pair
    per line and case for the outages that change nothing, and every pair of the outages that take power from the network (whether they
    change something depends on the solution)."""
    unchanged = dict(own=1.0, factor=0.0, share=1.0)
    parts = [] if d.n_1_pair is None else [named(d.n_1_pair, "p", "o", "d", "c", "own", "factor", "share")]
    if d.n_1_unaffected is not None:
        parts.append(named(d.n_1_unaffected, "p", "o", "d", "c").with_columns(**unchanged))
    injection = injection_plan(d)
    if injection is not None:
        in_service = named(d.n_1_transfer, "p", "d", "c").unique()
        parts.append(named(d.n_1_injection_line, "o", "p").join(injection.steps.select("o", "d", "c").unique(), on="o")
                     .join(in_service, on=["p", "d", "c"]).select("p", "o", "d", "c").with_columns(**unchanged))
    return pl.concat(parts) if parts else None


def rating_scale(rating: np.ndarray, network: np.ndarray) -> np.ndarray:
    """``[line, step]``: the *rating*; where it is 0 the largest one (of a line with a limit) in the *network* ``[line]`` in the step, and 1 MW
    where that is 0 too."""
    limited = np.where(np.isfinite(rating), rating, 0.0)
    largest = np.zeros_like(rating)
    for one in np.unique(network):
        largest[network == one] = limited[network == one].max(axis=0)
    return np.where(rating > 0.0, rating, np.where(largest > 0.0, largest, 1.0))


def flows_after_outages(d: "FlexData", sol: "Solution", steps: Steps, pairs: pl.DataFrame) -> "OutageFlows | None":
    """The flows after the outages of *pairs* ``(p, o, d, c, own, factor, share)`` (:func:`named`; the columns of
    ``n_1_pair``; own 1 and factor 0 for the outages that take power from the network, which this function knows by their name) in the *steps*;
    None when no pair has a step."""
    pairs = pairs.join(steps.frame.select("d", "c").unique(), on=["d", "c"], how="semi")
    lines = pairs.select("p").unique().sort("p")
    outages = pairs.select("o").unique().sort("o")
    if lines.height == 0:
        return None
    line_arcs = named(dc_arcs_frame(d), *ARC).join(lines, on="p", how="semi")
    failing = (pl.DataFrame(schema={"o": pl.Utf8, **dict.fromkeys(ARC, pl.Utf8), "sign": pl.Float64}) if d.n_1_outage_arc is None
               else named(d.n_1_outage_arc, "o", *ARC, "sign").join(outages, on="o", how="semi"))
    arcs = pl.concat([line_arcs, failing.select(ARC)]).unique().sort(ARC)
    on_arc = arc_flows(d, sol, steps, arcs)
    place = arcs.with_row_index("arc")
    before = np.zeros((lines.height, steps.frame.height))
    for line, arc in line_arcs.join(place, on=ARC).join(lines.with_row_index("line"), on="p").select("line", "arc").iter_rows():
        before[line] += on_arc[arc]
    lost = np.zeros((outages.height, steps.frame.height))
    for outage, arc, sign in (failing.join(place, on=ARC).join(outages.with_row_index("outage"), on="o")
                              .select("outage", "arc", "sign").iter_rows()):
        lost[outage] += sign * on_arc[arc]

    capacity = entity_capacity_long(d, sol).select(p="e", d="d", value="total")
    with np.errstate(invalid="ignore"):         # an unlimited capacity in a step of rate 0
        rating = steps.grid(line_rates(d, lines), lines, "rate") * steps.grid(capacity, lines, per=("d",))
    rating = np.where(rating < NO_CAPACITY, 0.0, rating)
    network = (lines.join(named(d.n_1_line_group, "p", "g").sort("p", "g").unique("p", keep="first"), on="p", how="left", maintain_order="left")
               ["g"].fill_null("").rank("dense").to_numpy())
    pairs = (pairs.join(lines.with_row_index("line"), on="p").join(outages.with_row_index("outage"), on="o")
             .sort("d", "outage", "c", "line"))
    return OutageFlows(lines, outages, rating, rating_scale(rating, network), steps, pairs, before, lost, _deployments(d, sol, steps, outages, lines))
