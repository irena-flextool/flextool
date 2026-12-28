"""N-1 security in the results: how full each protected line is after its worst outage, and what the outages that split the network
lose.

At the per-roll write hook (:func:`flextool.engine.output._writer.write_outputs_for_solve`), while the solution is live,
:func:`write_n_1_report` writes two reports over the steps that the solve realizes:

* ``n_1_line``: per protected line and step the outage after which it is fullest, with the flow and the rating after it; the largest
  overload in MW, with the outage that causes it, which can be another one; and what the model priced;
* ``n_1_lost``: per step and outage that splits the network the power that is lost.

Loading and overload are those of the worst of *all* outages that N-1 security checks, not of the rows of the model: rows that cannot
bind are not written there (``model._n_1_security.rows_to_write``), and an outage without effect on a line leaves its flow as it was.
They come from the flows, not from the slack of the model, which is one for the two directions of a line and free within a coarse step.
The product line × outage × step is folded outage by outage to the worst ones; nothing here holds it as a whole.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from flextool.engine.model._dc_power_flow import dc_arcs_frame
from flextool.engine.model._n_1_security import line_rates
from flextool.engine.output._coarse_flows import net_flow_values, var_values
from flextool.engine.output._reserve_report import _realized_steps
from flextool.engine.output._solution_frames import step_hours
from flextool.engine.preprocess.flex_data._line_capacity import NO_CAPACITY
from flextool.process_outputs._derived_params import entity_capacity_long

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.process_outputs.roll_store import RollBlock

LINE_PREFIX = "n_1_line"
LOST_PREFIX = "n_1_lost"
#: An outage takes the place of an earlier one by name only when the line is fuller after it, or further above its rating, by more
#: than this (a share of the rating; MW on a line without rating), and an overload is more than this: a line that is exactly full, and
#: equal outages, differ by the rounding of the solver.
TIE = 1e-6
_ARC = ("p", "source", "sink")


def _named(frame: pl.DataFrame, *columns: str) -> pl.DataFrame:
    """*columns* of *frame*, the labels as Utf8."""
    return frame.select(pl.col(c) if frame.schema[c].is_numeric() else pl.col(c).cast(pl.Utf8) for c in columns)


class _Steps:
    """The realized steps of a solve, with the case (the lines in service) of each."""

    def __init__(self, d: "FlexData", realized: "pl.DataFrame | None") -> None:
        steps = _named(d.dt, "d", "t").join(_named(d.n_1_case, "d", "t", "c"), on=["d", "t"], how="left", maintain_order="left")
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
        cells = (_named(frame, *labels.columns, *per, value).join(labels.with_row_index("label"), on=labels.columns)
                 .join(self.frame.select("step", *per), on=per))
        out[cells["label"].to_numpy(), cells["step"].to_numpy()] = cells[value].to_numpy()
        return out


def _arc_flows(d: "FlexData", sol: "Solution", steps: _Steps, arcs: pl.DataFrame) -> np.ndarray:
    """``[arc, step]`` MW of the flow arcs *arcs* ``(p, source, sink)``, from source to sink."""
    flow = net_flow_values(sol, d)
    if flow is None:
        return np.zeros((arcs.height, steps.frame.height))
    size = _named(d.p_unitsize.frame, "p", "value").rename({"value": "size"})
    flow = (_named(flow, *_ARC, "d", "t", "value").join(arcs, on=_ARC, how="semi").join(size, on="p")
            .with_columns(value=pl.col("value") * pl.col("size")))
    return steps.grid(flow, arcs)


def _checked_pairs(d: "FlexData") -> "pl.DataFrame | None":
    """``(p, o, d, c, own, factor, share)`` of ``n_1_pair``, and one pair per line and case for the outages that change nothing."""
    parts = [] if d.n_1_pair is None else [_named(d.n_1_pair, "p", "o", "d", "c", "own", "factor", "share")]
    if d.n_1_unaffected is not None:
        parts.append(_named(d.n_1_unaffected, "p", "o", "d", "c").with_columns(own=1.0, factor=0.0, share=1.0))
    return pl.concat(parts) if parts else None


def line_report(d: "FlexData", sol: "Solution", steps: _Steps) -> "pl.DataFrame | None":
    """The rows of ``n_1_line`` ``(period, time, connection, flow_after, rating_after, outage, outage_kind, overload,
    overload_outage, overload_outage_kind, priced, hours, cost)``:

        flow_after   = own[l,o] · f_l + factor[l,o] · f_o     MW, first to second node, with the flows f before the outage
        rating_after = share[l,o] · R_l                       MW, R_l as in the rows of the model

    of the outage o with the largest |flow_after| / rating_after (|flow_after| where the rating is 0), and

        overload     = max_o (|flow_after| − rating_after)    MW, at least 0; its outage is empty where it is 0
        priced       = vq_n_1_overload_forward + _back        MW, what the model priced
        cost         = priced · penalty_n_1_overload[g(l)] · hours      CUR, g(l) the group of the line

    Of equal outages the first by name.  A line has no row in a step without a checked outage, and none at all with an unlimited
    capacity.  ``hours`` are those the step counts for: its duration times its weight."""
    pairs = _checked_pairs(d)
    if pairs is None or steps.frame.height == 0:
        return None
    pairs = pairs.join(steps.frame.select("d", "c").unique(), on=["d", "c"], how="semi")
    lines = pairs.select("p").unique().sort("p")
    outages = pairs.select("o").unique().sort("o")
    if lines.height == 0:
        return None
    line_arcs = _named(dc_arcs_frame(d), *_ARC).join(lines, on="p", how="semi")
    failing = (pl.DataFrame(schema={"o": pl.Utf8, **dict.fromkeys(_ARC, pl.Utf8), "sign": pl.Float64}) if d.n_1_outage_arc is None
               else _named(d.n_1_outage_arc, "o", *_ARC, "sign").join(outages, on="o", how="semi"))
    arcs = pl.concat([line_arcs, failing.select(_ARC)]).unique().sort(_ARC)
    on_arc = _arc_flows(d, sol, steps, arcs)
    place = arcs.with_row_index("arc")
    before = np.zeros((lines.height, steps.frame.height))
    for line, arc in line_arcs.join(place, on=_ARC).join(lines.with_row_index("line"), on="p").select("line", "arc").iter_rows():
        before[line] += on_arc[arc]
    lost = np.zeros((outages.height, steps.frame.height))
    for outage, arc, sign in (failing.join(place, on=_ARC).join(outages.with_row_index("outage"), on="o")
                              .select("outage", "arc", "sign").iter_rows()):
        lost[outage] += sign * on_arc[arc]

    capacity = entity_capacity_long(d, sol).select(p="e", d="d", value="total")
    with np.errstate(invalid="ignore"):         # an unlimited capacity in a step of rate 0
        rating = steps.grid(line_rates(d, lines), lines, "rate") * steps.grid(capacity, lines, per=("d",))
    rating = np.where(rating < NO_CAPACITY, 0.0, rating)
    limit = np.where(rating > 0.0, rating, 1.0)
    worst = np.full(before.shape, -1.0)
    flow_after, share_left = np.zeros(before.shape), np.ones(before.shape)
    after_outage = np.full(before.shape, -1, dtype=np.int64)
    overload, over_outage = np.zeros(before.shape), np.full(before.shape, -1, dtype=np.int64)
    # In the order of the names, so that the first of equal outages stays.
    pairs = (pairs.join(lines.with_row_index("line"), on="p").join(outages.with_row_index("outage"), on="o")
             .sort("d", "c", "outage", "line"))
    for (period, case, outage), pair in pairs.group_by("d", "c", "outage", maintain_order=True):
        at = np.ix_(pair["line"].to_numpy(), steps.of_case[period, case])
        share = pair["share"].to_numpy()[:, None]
        after = pair["own"].to_numpy()[:, None] * before[at] + pair["factor"].to_numpy()[:, None] * lost[outage, at[1]]
        loading = np.abs(after) / (share * limit[at])
        fuller = loading > worst[at] + TIE
        for whole, new in ((worst, loading), (flow_after, after), (share_left, np.broadcast_to(share, after.shape)),
                           (after_outage, np.full(after.shape, outage))):
            whole[at] = np.where(fuller, new, whole[at])
        above = np.abs(after) - share * rating[at]
        more = above > overload[at] + TIE * limit[at]
        overload[at] = np.where(more, above, overload[at])
        over_outage[at] = np.where(more, outage, over_outage[at])

    line, step = np.nonzero((after_outage >= 0) & np.isfinite(rating))
    if len(line) == 0:
        return None
    priced = sum(steps.grid(var_values(sol, d, f"vq_n_1_overload_{side}"), lines) for side in ("forward", "back"))
    hours = steps.frame.select("d", "t").join(step_hours(d), on=["d", "t"], how="left", maintain_order="left")["hours"]
    price = np.zeros(rating.shape)
    if d.n_1_line_group is not None and d.pdGroup_penalty_n_1_overload is not None:
        price = steps.grid(_named(d.n_1_line_group, "p", "g").join(_named(d.pdGroup_penalty_n_1_overload.frame, "g", "d", "value"), on="g"),
                           lines, per=("d",))
    kinds = outages.join(_named(d.n_1_outage, "o", "kind"), on="o", how="left", maintain_order="left")
    at = (line, step)
    over = pl.Series(over_outage[at])
    over = over.set(over < 0, None)
    return pl.DataFrame({
        "period": steps.frame["d"][step], "time": steps.frame["t"][step], "connection": lines["p"][line],
        "flow_after": flow_after[at], "rating_after": (share_left * rating)[at],
        "outage": kinds["o"][after_outage[at]], "outage_kind": kinds["kind"][after_outage[at]],
        "overload": overload[at], "overload_outage": kinds["o"].gather(over), "overload_outage_kind": kinds["kind"].gather(over),
        "priced": priced[at], "hours": hours[step], "cost": (priced * price)[at] * hours[step].to_numpy()})


def lost_report(d: "FlexData", sol: "Solution", steps: _Steps) -> "pl.DataFrame | None":
    """The rows of ``n_1_lost`` ``(period, time, outage, lost)`` [MW]: the flow of what fails, of each outage in the steps where it
    splits the network.  Nothing replaces it on the side that received it."""
    if d.n_1_split is None or steps.frame.height == 0:
        return None
    split = _named(d.n_1_split, "o", *_ARC, "sign", "share", "d", "c").join(steps.frame.select("d", "c").unique(), on=["d", "c"], how="semi")
    if split.height == 0:
        return None
    arcs = split.select(_ARC).unique().sort(_ARC)
    on_arc = _arc_flows(d, sol, steps, arcs)
    parts = []
    for (outage, period, case), rows in (split.join(arcs.with_row_index("arc"), on=_ARC)
                                         .sort("o", "d", "c", "arc").group_by("o", "d", "c", maintain_order=True)):
        at = steps.of_case[period, case]
        lost = np.abs((rows["sign"] * rows["share"]).to_numpy() @ on_arc[np.ix_(rows["arc"].to_numpy(), at)])
        parts.append(pl.DataFrame({"period": steps.frame["d"][at], "time": steps.frame["t"][at], "lost": lost})
                     .select("period", "time", pl.lit(outage).alias("outage"), "lost"))
    return pl.concat(parts)


def write_n_1_report(sol: "Solution", d: "FlexData", *, block: "RollBlock", solve_name: str, provider=None) -> None:
    """Write the two reports (module docstring) with a leading ``solve``; nothing of a solve without N-1 security."""
    if sol is None or d is None or d.n_1_case is None:
        return
    steps = _Steps(d, _realized_steps(d, provider))
    for prefix, report in ((LINE_PREFIX, line_report(d, sol, steps)), (LOST_PREFIX, lost_report(d, sol, steps))):
        if report is not None:
            block.report(prefix, report.select(pl.lit(solve_name, dtype=pl.Utf8).alias("solve"), pl.all()))
