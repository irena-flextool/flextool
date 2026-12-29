"""The flows after each outage of N-1 security, from a solution.

:func:`flows_after_outages` gives them one outage at a time, so that a reader folds the product line × outage × step (which
can be hundreds of millions of values) to what it needs without ever holding it: arrays of line × step only.  The reader
chooses the pairs (line, outage) and the steps."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

import numpy as np
import polars as pl

from flextool.engine.model._dc_power_flow import dc_arcs_frame
from flextool.engine.model._n_1_security import line_rates
from flextool.engine.output._coarse_flows import net_flow_values
from flextool.engine.preprocess.flex_data._line_capacity import NO_CAPACITY
from flextool.process_outputs._derived_params import entity_capacity_long

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData

ARC = ("p", "source", "sink")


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
        after    own[l,o] · f_l + factor[l,o] · f_o     MW, first to second node, with the flows f before the outage
        share    share[l,o], one column: the rating after this outage is ``share · rating[at]``
    """

    lines: pl.DataFrame
    outages: pl.DataFrame
    rating: np.ndarray
    steps: Steps
    pairs: pl.DataFrame
    before: np.ndarray
    lost: np.ndarray

    def __iter__(self) -> "Iterator[tuple[int, tuple[np.ndarray, np.ndarray], np.ndarray, np.ndarray]]":
        for (period, outage, case), pair in self.pairs.group_by("d", "outage", "c", maintain_order=True):
            at = np.ix_(pair["line"].to_numpy(), self.steps.of_case[period, case])
            after = (pair["own"].to_numpy()[:, None] * self.before[at]
                     + pair["factor"].to_numpy()[:, None] * self.lost[outage, at[1]])
            yield outage, at, after, pair["share"].to_numpy()[:, None]


def flows_after_outages(d: "FlexData", sol: "Solution", steps: Steps, pairs: pl.DataFrame) -> "OutageFlows | None":
    """The flows after the outages of *pairs* ``(p, o, d, c, own, factor, share)`` (:func:`named`; the columns of
    ``n_1_pair``) in the *steps*; None when no pair has a step."""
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
    pairs = (pairs.join(lines.with_row_index("line"), on="p").join(outages.with_row_index("outage"), on="o")
             .sort("d", "outage", "c", "line"))
    return OutageFlows(lines, outages, rating, steps, pairs, before, lost)
