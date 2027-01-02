"""N-1 security in the results: how full each protected line is after its worst outage, which losses the reserve does not cover, and what
the outages that split the network lose.

At the per-roll write hook (:func:`flextool.engine.output._writer.write_outputs_for_solve`), while the solution is live,
:func:`write_n_1_report` writes four reports over the steps that the solve realizes:

* ``n_1_line``: per protected line and step the outage after which it is fullest, with the flow and the rating after it; the largest
  overload in MW, with the outage that causes it, which can be another one; and what the model priced;
* ``n_1_uncovered``: per step and outage that reserve has to replace (of a unit, a storage, a link that leaves the network, a line that splits it
  and has a ``large_failure_ratio``) the part of its loss that no reserve covers;
* ``n_1_lost``: per step and outage that splits the network the power that is lost and not replaced;
* ``n_1_unserved``: per step and node the demand that is not served where N-1 security can be the cause.

A solve is N-1 secure when it has no overload and no uncovered loss (:func:`largest_overload`, :func:`largest_uncovered`).  The lost
power of an outage that splits the network does not count where nothing has to replace it.

Loading and overload are those of the worst of *all* outages that N-1 security checks, not of the rows of the model: rows that cannot
bind are not written there (``model._n_1_security.rows_to_write``), and an outage without effect on a line leaves its flow as it was.
Where the solve decided on lines in whole units the outages and the flows are those of the network that it built (``_n_1_flows.as_built``): an outage that
the solve did not check, because it splits the network without the new lines, counts here when a new line holds the network together.
Where a solve that leaves out whole units built a line in part, its network has no flows after an outage: its protected lines have rows without a loading and without an overload, and the
solve is not known to be N-1 secure.
They come from the flows, not from the slack of the model, which is one for the two directions of a line and free within a coarse step.
The flows after the outages come one outage at a time (:mod:`flextool.engine.model._n_1_flows`) and are folded to the worst ones.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from flextool.engine.model._n_1_flows import (
    ARC, SHORTFALL, TOLERANCE, OutageFlows, Steps, arc_flows, as_built, checked_pairs, flows_after_outages, named, replaced_after_split,
    unchecked_steps, uncovered_losses)
from flextool.engine.model._reserve import _back_arcs
from flextool.engine.output._coarse_flows import var_values
from flextool.engine.output._horizon_dump import _duals_valid
from flextool.engine.solve._solver_dispatch import integer_variables
from flextool.engine.output._prices import solution_node_prices
from flextool.engine.output._reserve_report import _flows_at_nodes, _net_of_connections, _param_on_dt, _realized_steps
from flextool.engine.output._solution_frames import step_hours
from flextool.engine.preprocess._line_graph import network_of
from flextool.engine.preprocess.flex_data._coarse import _dc_arcs_utf8
from flextool.engine.preprocess.flex_data._dc_network import lines_in_service
from flextool.process_outputs._derived_params import entity_capacity_long

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.process_outputs.roll_store import RollBlock

#: A line is full after an outage when its flow is less than this share of the rating below it.
FULL = 1e-4
#: Two prices are equal when they differ by less than this share.
EQUAL_PRICES = 1e-6

LINE_PREFIX = "n_1_line"
LOST_PREFIX = "n_1_lost"
UNCOVERED_PREFIX = "n_1_uncovered"
UNSERVED_PREFIX = "n_1_unserved"


class _Overloads:
    """The largest overload of each line and step over the outages that :meth:`add` gets, in the order of their names::

        mw       = max_o (|flow_after| − rating_after)    MW  ``[line, step]``, 0 where no outage is more than the tolerance above the rating
        outage   the row of the outage that causes it, −1 without one
    """

    def __init__(self, flows: OutageFlows) -> None:
        self._rating, self._tolerance = flows.rating, flows.tolerance
        self.mw, self.outage = np.zeros(flows.rating.shape), np.full(flows.rating.shape, -1, dtype=np.int64)

    def add(self, outage: int, at: tuple[np.ndarray, np.ndarray], after: np.ndarray, share: np.ndarray) -> None:
        above = np.abs(after) - share * self._rating[at]
        more = above > self.mw[at] + self._tolerance[at]
        line, step = np.nonzero(more)
        cells = at[0][line, 0], at[1][0, step]
        self.mw[cells], self.outage[cells] = above[more], outage


def largest_overload(d: "FlexData", sol: "Solution") -> "tuple[float, str, str] | None":
    """The largest *overload* of :func:`line_report` in all steps of the solve, realized or not: ``(MW, line, outage)``; None when no line is
    above its rating after any outage in any step."""
    d = as_built(d, sol)
    pairs = checked_pairs(d)
    flows = None if pairs is None else flows_after_outages(d, sol, Steps(d, None), pairs)
    if flows is None:
        return None
    overloads = _Overloads(flows)
    for block in flows:
        overloads.add(*block)
    line, step = np.unravel_index(int(overloads.mw.argmax()), overloads.mw.shape)
    if overloads.outage[line, step] < 0:
        return None
    return float(overloads.mw[line, step]), flows.lines["p"][int(line)], flows.outages["o"][int(overloads.outage[line, step])]


def largest_uncovered(d: "FlexData", sol: "Solution") -> "tuple[float, str] | None":
    """The largest *uncovered* loss of :func:`uncovered_report` in all steps of the solve, realized or not: ``(MW, outage)``; None without one."""
    report = uncovered_report(d, sol, Steps(d, None))
    if report is None:
        return None
    worst = report.sort("uncovered", "outage", descending=[True, False]).row(0, named=True)
    return worst["uncovered"], worst["outage"]


def uncovered_report(d: "FlexData", sol: "Solution", steps: Steps) -> "pl.DataFrame | None":
    """The rows of ``n_1_uncovered`` ``(period, time, outage, uncovered)`` [MW] (``_n_1_flows.uncovered_losses``).

    A requirement pays for its largest shortfall only, so beside that the solution may hold too little for its other outages at no cost.  An outage is left out in a step
    in which another one of its requirement misses as much or more, and the units could hold the reserve for it beside that of the solution.  Where that is not known
    (``_reserve_report.with_free_reserve``) it stays, and one outage always does: this never makes a solve secure."""
    missing = uncovered_losses(d, sol, steps)
    if missing is None:
        return None
    step = ["r", "ud", "g", "d", "t"]
    if missing.select(step).is_duplicated().any():
        short = uncovered_losses(d, sol, steps, with_free=True)
        short = missing.clear() if short is None else short
        missing = missing.join(short.select("o", *step, __itself=pl.lit(True)), on=["o", *step], how="left", maintain_order="left").with_columns(pl.col("__itself").fill_null(False))
        largest = pl.col("uncovered") >= (1.0 - SHORTFALL) * pl.col("uncovered").max().over(step)
        missing = missing.filter(pl.col("__itself") | largest & (~pl.col("__itself").any().over(step) | (largest.sum().over(step) == 1)))
    return missing.select(period="d", time="t", outage="o", uncovered="uncovered")


def unserved_report(d: "FlexData", sol: "Solution", steps: Steps, lines: "pl.DataFrame | None") -> "pl.DataFrame | None":
    """The rows of ``n_1_unserved`` ``(period, time, node, unserved)`` [MW]: the ``vq_state_up`` of the nodes of N-1 security in the steps where it can be the cause:

    * a protected line of the group of the node is at its rating after an outage or above it, or not checked (*lines*, :func:`line_report`);
    * the node is on the side of a line whose outage splits the network and that has a ``large_failure_ratio``: less demand there needs less reserve.

    In the other steps no row of N-1 security holds the solution back, so the energy is missing for another reason.  So it is where there is no more power anywhere in the network
    that lines in service join to the node (:func:`_networks_of_steps`), whatever they could carry: no node of it has a lower price than the node, or, in a solve with integers,
    nothing could bring more power to any of its nodes (:func:`_unused_power`).  Its prices are for the units online as they are, so they do not tell that another unit could start."""
    if (unserved := var_values(sol, d, "vq_state_up")) is None or steps.frame.height == 0:
        return None
    unserved = named(unserved, "n", "d", "t", "value").filter(pl.col("value") > 0.0).join(steps.frame.select("d", "t", "c"), on=["d", "t"])
    held_back = []
    if lines is not None and d.n_1_line_group is not None:
        full = pl.col("overload").is_null() | (pl.col("flow_after").abs() >= (1.0 - FULL) * pl.col("rating_after"))
        groups = lines.filter(full).select("period", "time", p="connection").join(named(d.n_1_line_group, "p", "g"), on="p")
        held_back.append(groups.join(named(d.group_node, "g", "n"), on="g").select("n", d="period", t="time"))
    if d.n_1_side is not None:
        held_back.append(named(d.n_1_side, "n", "d", "c").join(steps.frame.select("d", "t", "c"), on=["d", "c"]).select("n", "d", "t"))
    if not held_back:
        return None
    unserved = unserved.join(pl.concat(held_back).unique(), on=["n", "d", "t"], how="semi").sort("d", "t", "n")
    if unserved.height > 0:
        network = _networks_of_steps(d, steps, unserved)
        unserved = unserved.join(network, on=["n", "d", "t"], maintain_order="left")
        if _duals_valid(sol) and not integer_variables(sol):
            prices = solution_node_prices(sol, d, inv_scale=1.0).join(network, on=["n", "d", "t"])
            cheapest = prices.group_by("network", "d", "t").agg(__least=pl.col("price").min())
            unserved = (unserved.join(prices.drop("network"), on=["n", "d", "t"], how="left", maintain_order="left").join(cheapest, on=["network", "d", "t"], how="left", maintain_order="left")
                        .filter(pl.col("price").is_null() | (pl.col("__least") < (1.0 - EQUAL_PRICES) * pl.col("price"))))
        else:
            unserved = unserved.join(_unused_power(d, sol).join(network, on=["n", "d", "t"]), on=["network", "d", "t"], how="semi", maintain_order="left")
    return unserved.select(period="d", time="t", node="n", unserved="value") if unserved.height > 0 else None


def _networks_of_steps(d: "FlexData", steps: Steps, cells: pl.DataFrame) -> pl.DataFrame:
    """``(n, d, t, network)``: the connected DC power-flow network, by its first node, of each node in each step of *cells* ``(d, t)``, over the lines in service; from the data of the
    network that was built (``_n_1_flows.as_built``)."""
    nodes = named(d.node_dc_power_flow, "n")["n"].unique().to_list()
    ends = {p: (a, b) for p, a, b in _dc_arcs_utf8(d).select("p", "source", "sink").iter_rows()}
    at = steps.frame.join(cells.select("d", "t").unique(), on=["d", "t"], how="semi")
    if d.n_1_in_service is not None:
        of_case = {key: rows["p"].to_list() for key, rows in named(d.n_1_in_service, "p", "d", "c").group_by("d", "c")}
        lines = {(period, t): frozenset(of_case.get((period, c), ())) for period, t, c in at.select("d", "t", "c").iter_rows()}
    else:
        lines = lines_in_service(d, d.dc_line_period, [d.dc_line_out])
    networks: dict[frozenset[str], dict[str, str]] = {}
    rows = []
    for period, t in at.select("d", "t").iter_rows():
        there = lines[period, t]
        if there not in networks:
            networks[there] = network_of(nodes, [ends[p] for p in there if p in ends])
        rows += [(n, period, t, first) for n, first in networks[there].items()]
    return pl.DataFrame(rows, schema=dict.fromkeys(("n", "d", "t", "network"), pl.Utf8), orient="row")


def _unused_power(d: "FlexData", sol: "Solution") -> pl.DataFrame:
    """``(n, d, t)``: the nodes to which a unit, a storage or a connection that is no AC line could bring more power in the step: more than :data:`FULL` of

        capacity · availability · max_share_of_capacity · upper-limit profile          of its arcs to the node

    is not used.  A unit that is not online counts, for the solve could start it.  Not what comes from a storage without content, or from a node whose own demand is not served."""
    ways = named(d.process_source_sink, *ARC)
    if (back := _back_arcs(d)) is not None:
        ways = pl.concat([ways, named(back, *ARC).select("p", source="sink", sink="source")])
    ways = ways.filter(pl.col("sink") != pl.col("p")).unique()
    if (lines := _dc_arcs_utf8(d)) is not None:
        ways = ways.join(lines, on="p", how="anti")
    part = pl.lit(1.0)
    most = ways.join(named(d.dt, "d", "t"), how="cross").join(entity_capacity_long(d, sol).select("d", p="e", capacity="total"), on=["p", "d"])
    if d.process_profile_upper is not None and d.p_profile_value is not None:
        values = _param_on_dt(d.p_profile_value, d, ["f", "d", "t"], "profile")
        most = most.join(named(d.process_profile_upper, *ARC, "f").join(values, on="f").group_by(*ARC, "d", "t").agg(pl.col("profile").min()), on=[*ARC, "d", "t"], how="left")
        part = part * pl.col("profile").fill_null(1.0)
    if (available := _param_on_dt(d.p_process_availability, d, ["p", "d", "t"], "available")) is not None:
        most, part = most.join(available, on=["p", "d", "t"], how="left"), part * pl.col("available").fill_null(1.0)
    if d.p_arc_max_cap_coef is not None:
        most, part = most.join(named(d.p_arc_max_cap_coef.frame, *ARC, "value").rename({"value": "share"}), on=ARC, how="left"), part * pl.col("share").fill_null(1.0)
    for name, empty in (("v_state", pl.col("value") <= TOLERANCE), ("vq_state_up", pl.col("value") > TOLERANCE)):
        if (at_source := var_values(sol, d, name)) is not None:
            most = most.join(named(at_source, "n", "d", "t", "value").filter(empty), left_on=["source", "d", "t"], right_on=["n", "d", "t"], how="anti")
    most = most.group_by("p", "d", "t", n="sink").agg(most=(pl.col("capacity") * part).sum())
    used = _net_of_connections(_flows_at_nodes(d, sol, most["p"].unique().to_list()), d).filter(pl.col("kind") == "into").select("p", "n", "d", "t", used="value")
    return (most.join(used, on=["p", "n", "d", "t"], how="left").filter(pl.col("most") - pl.col("used").fill_null(0.0) > FULL * pl.col("most").clip(lower_bound=1.0))
            .select("n", "d", "t").unique())


def line_report(d: "FlexData", sol: "Solution", steps: Steps) -> "pl.DataFrame | None":
    """The rows of ``n_1_line`` ``(period, time, connection, flow_after, rating_after, outage, outage_kind, overload,
    overload_outage, overload_outage_kind, priced, hours, cost)``:

        flow_after   = own[l,o] · f_l + factor[l,o] · f_o     MW, first to second node, with the flows f before the outage; after an outage
                       that takes power from the network with the reserve that replaces it in the solution (``_n_1_flows``); 0 within the tolerance
        rating_after = share[l,o] · R_l                       MW, R_l as in the rows of the model

    of the outage o with the largest |flow_after| / rating_after (over the scale of the line where the rating is 0), and

        overload     = max_o (|flow_after| − rating_after)    MW, at least 0; its outage is empty where it is 0
        priced       = vq_n_1_overload_forward + _back        MW, what the model priced
        cost         = priced · penalty_n_1_overload[g(l)] · hours      CUR, g(l) the group of the line

    An outage takes the place of an earlier one by name only when the line is fuller after it, or further above its rating, by more than the
    tolerance of ``_n_1_flows``, and an overload is more than that: a line that is exactly full, and equal outages, differ by the rounding of
    the solver.  A line has no row in a step without a checked outage, and none at all with an unlimited
    capacity.  ``hours`` are those the step counts for: its duration times its weight.  A line that is not checked in a step
    (``_n_1_flows.unchecked_steps``) has a row with only ``priced``, ``hours`` and ``cost``."""
    d = as_built(d, sol)
    if steps.frame.height == 0:
        return None
    parts = [part for part in (_loadings(d, sol, steps), _not_checked(d, sol, steps)) if part is not None]
    return None if not parts else parts[0] if len(parts) == 1 else pl.concat(parts)


#: The columns of :func:`line_report`.
_LINE = {**dict.fromkeys(("period", "time", "connection"), pl.Utf8), "flow_after": pl.Float64, "rating_after": pl.Float64, "outage": pl.Utf8,
         "outage_kind": pl.Utf8, "overload": pl.Float64, "overload_outage": pl.Utf8, "overload_outage_kind": pl.Utf8,
         **dict.fromkeys(("priced", "hours", "cost"), pl.Float64)}


def _priced(d: "FlexData", sol: "Solution", steps: Steps, lines: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, pl.Series]:
    """``priced`` and its price [CUR/MWh], both ``[line, step]``, of the *lines* ``(p)``, and ``hours`` ``[step]`` of :func:`line_report`."""
    priced = sum(steps.grid(var_values(sol, d, f"vq_n_1_overload_{side}"), lines) for side in ("forward", "back"))
    hours = steps.frame.select("d", "t").join(step_hours(d), on=["d", "t"], how="left", maintain_order="left")["hours"]
    price = np.zeros(priced.shape)
    if d.n_1_line_group is not None and d.pdGroup_penalty_n_1_overload is not None:
        price = steps.grid(named(d.n_1_line_group, "p", "g").join(named(d.pdGroup_penalty_n_1_overload.frame, "g", "d", "value"), on="g"),
                           lines, per=("d",))
    return priced, price, hours


def _not_checked(d: "FlexData", sol: "Solution", steps: Steps) -> "pl.DataFrame | None":
    """The rows of :func:`line_report` of the lines that are not checked; None without any."""
    cells = unchecked_steps(d, steps)
    if cells is None:
        return None
    lines = cells.select("p").unique().sort("p")
    priced, price, hours = _priced(d, sol, steps, lines)
    at = cells.join(lines.with_row_index("line"), on="p", maintain_order="left").join(steps.frame.select("d", "t", "step"), on=["d", "t"], maintain_order="left")
    line, step = at["line"].to_numpy(), at["step"].to_numpy()
    hours = hours.to_numpy()[step]
    known = {"period": at["d"], "time": at["t"], "connection": at["p"], "priced": priced[line, step], "hours": hours, "cost": (priced * price)[line, step] * hours}
    return pl.DataFrame(known).select(pl.col(c) if c in known else pl.lit(None, dtype=dtype).alias(c) for c, dtype in _LINE.items())


def _loadings(d: "FlexData", sol: "Solution", steps: Steps) -> "pl.DataFrame | None":
    """The rows of :func:`line_report` of the lines that are checked, from the data of the network that was built; None without any."""
    pairs = checked_pairs(d)
    flows = None if pairs is None else flows_after_outages(d, sol, steps, pairs)
    if flows is None:
        return None
    lines, outages, rating = flows.lines, flows.outages, flows.rating
    worst = np.full(rating.shape, -1.0)
    flow_after, share_left = np.zeros(rating.shape), np.ones(rating.shape)
    after_outage = np.full(rating.shape, -1, dtype=np.int64)
    overloads = _Overloads(flows)
    # In the order of the names, so that the first of equal outages stays.
    for outage, at, after, share in flows:
        loading = np.abs(after) / (share * flows.scale[at])
        fuller = loading > worst[at] + TOLERANCE
        for whole, new in ((worst, loading), (flow_after, after), (share_left, np.broadcast_to(share, after.shape)),
                           (after_outage, np.full(after.shape, outage))):
            whole[at] = np.where(fuller, new, whole[at])
        overloads.add(outage, at, after, share)
    flow_after[np.abs(flow_after) <= flows.tolerance] = 0.0         # flows that cancel leave the noise of the solver, which ResultTable does not clear from a sum

    line, step = np.nonzero((after_outage >= 0) & np.isfinite(rating))
    if len(line) == 0:
        return None
    priced, price, hours = _priced(d, sol, steps, lines)
    kinds = outages.join(named(d.n_1_outage, "o", "kind"), on="o", how="left", maintain_order="left")
    at = (line, step)
    over = pl.Series(overloads.outage[at])
    over = over.set(over < 0, None)
    return pl.DataFrame({
        "period": steps.frame["d"][step], "time": steps.frame["t"][step], "connection": lines["p"][line],
        "flow_after": flow_after[at], "rating_after": (share_left * rating)[at],
        "outage": kinds["o"][after_outage[at]], "outage_kind": kinds["kind"][after_outage[at]],
        "overload": overloads.mw[at], "overload_outage": kinds["o"].gather(over), "overload_outage_kind": kinds["kind"].gather(over),
        "priced": priced[at], "hours": hours[step], "cost": (priced * price)[at] * hours[step].to_numpy()})


def lost_report(d: "FlexData", sol: "Solution", steps: Steps) -> "pl.DataFrame | None":
    """The rows of ``n_1_lost`` ``(period, time, outage, lost)`` [MW]: the flow of what fails, of each outage in the steps where it
    splits the network, less what reserve replaces on the side that received it (``_n_1_flows.replaced_after_split``)."""
    d = as_built(d, sol)
    if d.n_1_split is None or steps.frame.height == 0:
        return None
    split = named(d.n_1_split, "o", *ARC, "sign", "share", "d", "c").join(steps.frame.select("d", "c").unique(), on=["d", "c"], how="semi")
    if split.height == 0:
        return None
    arcs = split.select(ARC).unique().sort(ARC)
    on_arc, replaced = arc_flows(d, sol, steps, arcs), replaced_after_split(d, sol, steps)
    parts = []
    for (outage, period, case), rows in (split.join(arcs.with_row_index("arc"), on=ARC)
                                         .sort("o", "d", "c", "arc").group_by("o", "d", "c", maintain_order=True)):
        at = steps.of_case[period, case]
        lost = np.abs((rows["sign"] * rows["share"]).to_numpy() @ on_arc[np.ix_(rows["arc"].to_numpy(), at)])
        if (process := rows["p"][0]) in replaced:
            lost = np.maximum(lost - replaced[process][at], 0.0)
        parts.append(pl.DataFrame({"period": steps.frame["d"][at], "time": steps.frame["t"][at], "lost": lost})
                     .select("period", "time", pl.lit(outage).alias("outage"), "lost"))
    return pl.concat(parts)


def write_n_1_report(sol: "Solution", d: "FlexData", *, block: "RollBlock", solve_name: str, provider=None) -> None:
    """Write the reports (module docstring) with a leading ``solve``; nothing of a solve without N-1 security."""
    if sol is None or d is None or d.n_1_case is None:
        return
    d = as_built(d, sol)
    steps = Steps(d, _realized_steps(d, provider))
    lines = line_report(d, sol, steps)
    for prefix, report in ((LINE_PREFIX, lines), (UNCOVERED_PREFIX, uncovered_report(d, sol, steps)), (LOST_PREFIX, lost_report(d, sol, steps)),
                           (UNSERVED_PREFIX, unserved_report(d, sol, steps, lines))):
        if report is not None:
            block.report(prefix, report.select(pl.lit(solve_name, dtype=pl.Utf8).alias("solve"), pl.all()))
