"""The flows after each outage of N-1 security, from a solution.

:func:`flows_after_outages` gives them one outage at a time, so that a reader folds the product line × outage × step (which
can be hundreds of millions of values) to what it needs without ever holding it: arrays of line × step only.  The reader
chooses the pairs (line, outage) and the steps.

After an outage that takes power from the network (``FlexData.n_1_injection``), or a line that splits it from the side of the line's node, the
reserve that replaces it flows as well.  Which providers deploy it is what the solution chose, or in a solve without the block of the outage, or without all of its rows, a deployment
that the lines can carry (:func:`_replacements`); that also says how much of the loss nothing replaces (:func:`uncovered_losses`), and which outages the solution does not survive
(:func:`outages_not_covered`).

The factors are those of the network that the solution has: where the solve decided on lines in whole units, :func:`as_built` gives the data with
the network that it built."""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterator

import numpy as np
import polars as pl

from flextool.engine.model._dc_power_flow import dc_arcs_frame
from flextool.engine.model._n_1_deployment import most_deployed
from flextool.engine.model._n_1_injection import CELL, InjectionPlan, at_split_nodes, nothing_elsewhere, shifts
from flextool.engine.model._n_1_security import injection_plan, overload_cells
from flextool.engine.model._reserve import reserve_shortfall_scale
from flextool.engine.output._coarse_flows import net_flow_values, var_values
from flextool.engine.output._reserve_report import failure_losses, free_capacity, free_of_lines, held_reserve, with_free_reserve
from flextool.engine.preprocess.flex_data._line_capacity import NO_CAPACITY, line_rates
from flextool.engine.preprocess.flex_data._n_1_security import apply_built_network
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
#: A reserve requirement has a shortfall for an outage when it is more than this share of what the outage itself needs in the step (at least of 1 MW).  Never of the largest
#: requirement of the group: a plant beside it that could be very large says nothing about this one.
SHORTFALL = 1e-6
#: Where a requirement has no shortfall, a part of a loss that nothing can replace counts when it is more than this share of the need of the outage (at least of 1 MW):
#: the requirement row holds up to the noise of a solver, so more says that the reserve cannot come.
NOT_COVERED = 1e-5
#: ``v_line_in_service`` further than this from 0 and 1: a line that a solve without whole units built in part.  The noise of an integer solution is far below.
IN_PART = 1e-3


def as_built(d: "FlexData", sol: "Solution", plan: "InjectionPlan | None" = None) -> "FlexData":
    """The data with the factors of the network that the solution has (``preprocess/flex_data/_n_1_security.apply_built_network``); *d* itself where the solve
    decided on no line in whole units.  The rows of the model have the factors of the network without the new lines, and unknowns for the rest.

    A network in which a solve that leaves out whole units built a line in part has no flows after an outage in the period: its lines are ``n_1_unchecked``, and
    are never taken for lines that an outage leaves as they were.  ``n_1_plan_of_model`` is the plan of the outages that reserve replaces, whose variables the solution
    has (*plan*, if the caller has it): what they deploy was chosen for the network that it built.  ``n_1_data_of_model`` is *d*.  ``n_1_rows`` are the lines and steps that the solution
    has an overload for, which is read by them: the rows of the model do not follow from the network that was built."""
    if d.n_1_in_service is None or d.dc_line_switched is None:
        return d
    lines = named(var_values(sol, d, "v_line_in_service"), "p", "d", "value")
    built = copy.copy(d)
    built.n_1_rows = overload_cells(d).with_columns(o=pl.lit(""))
    built.n_1_plan_of_model, built.n_1_data_of_model = injection_plan(d) if plan is None else plan, d
    apply_built_network(built, lines.filter(pl.col("value") < IN_PART).select("p", "d"),
                        lines.filter(pl.col("value").is_between(IN_PART, 1.0 - IN_PART)).select("p", "d"))
    return built


def unchecked_steps(d: "FlexData", steps: "Steps") -> "pl.DataFrame | None":
    """``(p, d, t)``: the protected lines, and the *steps*, of which N-1 security knows nothing, from the data of the network that was built (:func:`as_built`);
    None without any."""
    if d.n_1_unchecked is None:
        return None
    rows = named(d.n_1_unchecked, "p", "d", "c").join(named(d.n_1_listed_line, "p"), on="p", how="semi").join(steps.frame, on=["d", "c"]).sort("step", "p").select("p", "d", "t")
    return rows if rows.height > 0 else None


def named(frame: pl.DataFrame, *columns: str) -> pl.DataFrame:
    """*columns* of *frame*, the labels as Utf8."""
    return frame.select(pl.col(c) if frame.schema[c].is_numeric() else pl.col(c).cast(pl.Utf8) for c in columns)


class Steps:
    """The steps of a solve (*realized*: only these), with the case (the lines and circuits in service) of each."""

    def __init__(self, d: "FlexData", realized: "pl.DataFrame | None") -> None:
        steps = named(d.dt, "d", "t").join(named(d.n_1_case, "d", "t", "c"), on=["d", "t"], how="left", maintain_order="left")
        if realized is not None:
            steps = steps.join(realized.rename({"period": "d", "time": "t"}), on=["d", "t"], how="semi", maintain_order="left")
        if steps["c"].null_count() > 0:
            raise ValueError("N-1 security: a step without the lines that are in service in it")
        self.frame = steps.with_row_index("step")
        self.of_case: dict[tuple[str, int], np.ndarray] = {
            key: group["step"].to_numpy() for key, group in self.frame.group_by("d", "c", maintain_order=True)}

    def at(self, cells: pl.DataFrame) -> np.ndarray:
        """``[step]``: whether the step is one of *cells* ``(d, t)``."""
        out = np.zeros(self.frame.height, dtype=bool)
        out[self.frame.join(cells.select("d", "t"), on=["d", "t"], how="semi")["step"].to_numpy()] = True
        return out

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
                 outage that takes power from the network f_l + Σ_n (± (Φ[l,n] − Φ[l,u])) · deployed[o,n] (:func:`_replacements`), NaN in
                 the steps where what fails brings nothing: no outage there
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
    """The deployments (:func:`_replacements`) after the *outages* ``(o)`` that take power from the network, keyed by their row, with their
    effect on the *lines* ``(p)``."""
    if d.n_1_injection is None or outages.join(d.n_1_injection.select(pl.col("o").cast(pl.Utf8)), on="o", how="semi").height == 0:
        return {}
    found = injection_plan(d)
    if found is None:
        return {}
    numbered = found.outages.join(outages.with_row_index("outage"), on="o").sort("o")
    out = {}
    for row, replaced in zip(numbered["outage"].to_list(), _replacements(d, sol, steps, found, numbered)):
        name = numbered.filter(pl.col("outage") == row)
        there = found.providers.join(name.select("o"), on="o", how="semi").select("d", "c", "p", "n")
        out[row] = _Deployed(replaced.mw, _factors(d, there, name, replaced.nodes, lines))
    return out


@dataclass(frozen=True)
class _Replaced:
    """What replaces the power of one outage in each step: ``mw`` ``[node, step]`` at the *nodes* ``(n)``, NaN in a step without a loss; and of
    ``need`` MW, the loss and the reserve that fails with it, the ``uncovered`` part ``[step]``.  *shown*: only for a solve that has chosen blocks."""

    nodes: pl.DataFrame
    mw: np.ndarray
    need: np.ndarray
    uncovered: np.ndarray
    shown: "_Shown | None"


@dataclass(frozen=True)
class _Shown:
    """What a deployment within the limits of all lines leaves to be asked for after one outage: ``short`` ``[step]`` MW, beyond the shortfall that the solution pays for, 0 where the outage
    does no harm; ``limiting`` ``[line, step]``, the *lines* (their places in :class:`_Room`) that keep more from coming there."""

    short: np.ndarray
    lines: np.ndarray
    limiting: np.ndarray


class _Room:
    """The room of the lines beside their flows before an outage, with the overload that the solution pays for, and what a deployment after an outage of the plan *found* adds."""

    def __init__(self, d: "FlexData", sol: "Solution", steps: Steps, found: InjectionPlan) -> None:
        self._steps = steps
        self.lines = found.factors.select("p").unique().sort("p")
        self._factors = {o: rows for (o,), rows in found.factors.join(self.lines.with_row_index("line"), on="p").group_by("o", maintain_order=True)}
        before, rating = _line_flows(d, sol, steps, self.lines), _ratings(d, sol, steps, self.lines)
        self.tolerance = TOLERANCE * rating_scale(rating, before, _networks(d, self.lines)) if self.lines.height > 0 else rating
        paid = [steps.grid(var_values(sol, d, f"vq_n_1_overload_{side}"), self.lines) for side in ("forward", "back")]
        rating = np.nan_to_num(rating, nan=np.inf)
        self.forward, self.back = rating + paid[0] - before, rating + paid[1] + before

    def of(self, outage: str, nodes: pl.DataFrame) -> tuple[np.ndarray, "list[tuple[np.ndarray, np.ndarray]]"]:
        """The places of the lines that a deployment at the *nodes* after the *outage* can overload, and per case its steps and ``[line, node]``, MW per MW."""
        if outage not in self._factors:
            return np.empty(0, dtype=np.int64), []
        cells = self._factors[outage].join(nodes.with_row_index("node"), on="n")
        lines = np.unique(cells["line"].to_numpy()).astype(np.int64)
        out = []
        for (period, case), rows in cells.group_by("d", "c", maintain_order=True):
            per_mw = np.zeros((len(lines), nodes.height))
            per_mw[np.searchsorted(lines, rows["line"].to_numpy()), rows["node"].to_numpy()] = rows["value"].to_numpy()
            out.append((self._steps.of_case.get((period, case), np.empty(0, dtype=np.int64)), per_mw))
        return lines, out


def _show(room: _Room, outage: str, nodes: pl.DataFrame, held: np.ndarray, variable: np.ndarray, target: np.ndarray, least: np.ndarray, in_model: np.ndarray, tolerance: np.ndarray) -> _Shown:
    """Put into *variable* ``[node, step]``, what the solution deploys, a deployment that all lines can carry, of *target* MW ``[step]`` where that is possible: the one of the solution in the
    steps *in_model*, in which it has the block; else in proportion to the reserve *held*; else the most that the lines can carry (:func:`._n_1_deployment.most_deployed`).
    The outage does no harm where that is *least* MW: then it is a value of what the solve left out, at no cost."""
    lines, cases = room.of(outage, nodes)
    limiting = np.zeros((len(lines), len(target)), dtype=bool)
    # Half of the tolerance: what is shown here is no overload for the reader of the flows, whatever the linear program adds to it.
    forward, back, slack = room.forward[lines], room.back[lines], 0.5 * room.tolerance[lines]
    has = held.sum(axis=0)
    even = held * np.minimum(np.divide(target, has, out=np.zeros_like(has), where=has > 0.0), 1.0)
    without = np.ones(len(target), dtype=bool)          # no line has a limit there
    for at, per_mw in cases:
        without[at] = False

        def holds(mw: np.ndarray) -> np.ndarray:
            flow = per_mw @ mw[:, at]
            return ((flow <= forward[:, at] + slack[:, at]) & (-flow <= back[:, at] + slack[:, at])).all(axis=0)

        by_share = holds(even)
        chosen = in_model[at] & holds(variable)
        variable[:, at[~chosen & by_share]] = even[:, at[~chosen & by_share]]
        rest = at[~chosen & ~by_share]
        if len(rest) > 0:
            variable[:, rest], limiting[:, rest] = most_deployed(per_mw, held[:, rest], target[rest], forward[:, rest] + slack[:, rest], back[:, rest] + slack[:, rest])
    variable[:, without & ~in_model] = even[:, without & ~in_model]
    missing = least - variable.sum(axis=0)
    return _Shown(np.where(missing > tolerance, missing, 0.0), lines, limiting)


def _replacements(d: "FlexData", sol: "Solution", steps: Steps, found: InjectionPlan, outages: pl.DataFrame, *, with_free: bool = False) -> "Iterator[_Replaced]":
    """What replaces the power of each of the *outages* (rows of ``InjectionPlan.outages``, in their order).

    Per outage and step, with the loss at u and the reserve that is left of what fails (``_reserve_report.failure_losses``)::

        at a node with a variable     v_n_1_deployed[o,n], all of them × R / their sum where that is more than R, the loss: a row that does not bind
                                      leaves the solver free to deploy more than is lost
        the rest of R                 the reserve of the other providers in the network (at the node of the outage, or without effect on a
                                      line with a row) and of the units left of what fails, each in proportion to what it holds

    Where the requirement has a shortfall, only the failure that sets it has variables that say what can come: the shortfall lets those of a
    smaller failure be less than possible.  So where they are less than the loss, the most that the lines can carry is used
    (:func:`._n_1_deployment.most_deployed`).  What then is missing is ``uncovered``, as the requirement row counts it.

    A solve with chosen blocks (``FlexData.n_1_injection_blocks``) has no variables, or no row of some lines, after the other outages: :func:`_show` finds a deployment for them.

    The flows of the first are within the limits of the rows, also when they are scaled down: they lie between the flows before the outage and
    those of the variables.  The lines on which the second have an effect have no row because no deployment of the loss can overload them.

    *with_free*: with the reserve that the units could hold beside that of the solution (:func:`_held_at_nodes`)."""
    if outages.height == 0:
        return
    held_mw = _held_at_nodes(d, sol, with_free=with_free)
    fails = _what_fails(d, sol, steps, outages, held_mw)
    noise = _noise(d, sol, steps, outages, fails)
    held, total = _held(steps, outages, held_mw)
    free, counted_free = _free(d, sol, steps, found, outages), _counted_free(d, sol, steps, outages)
    in_rounds = d.n_1_injection_blocks is not None
    if in_rounds:
        room, shortfall = _Room(d, sol, steps, found), _shortfalls(getattr(d, "n_1_data_of_model", d), sol, steps, outages)
    none = np.zeros(steps.frame.height)
    chosen = var_values(sol, d, "v_n_1_deployed")
    if chosen is not None:
        chosen = (named(chosen, "o", "n", "d", "t", "value").join(found.units.rename({"value": "unit"}), on=["o", "d"], how="left")
                  .with_columns(pl.col("value") * pl.col("unit")))
    at_u = {key for part in found.failing.values() if (rows := nothing_elsewhere(part)) is not None
            for key in rows.select(pl.col("r", "ud", "g", "p_fail").cast(pl.Utf8)).iter_rows()}
    for row in outages.iter_rows(named=True):
        name, group, process = row["o"], (row["r"], row["ud"], row["g"]), row["p_fail"]
        lost, need, left_share = fails[name]
        lost = np.where(steps.at(found.steps.filter(pl.col("o") == name)), lost, 0.0)      # a line where it does not split the network
        there = found.providers.filter(pl.col("o") == name).select("d", "c", "p", "n")
        beside = found.free.filter(pl.col("o") == name).select("d", "c", "p", "n")
        nodes = pl.concat([there.select("n"), beside.select("n")]).unique().sort("n")
        if nodes.height == 0:
            nodes = pl.DataFrame({"n": [row["u"]]})
        variable = np.zeros((nodes.height, steps.frame.height))
        if chosen is not None:
            variable = np.maximum(steps.grid(chosen.filter(pl.col("o") == name), nodes), 0.0)
        # The providers without a variable, per case.
        direct, behind = np.zeros_like(variable), np.zeros_like(variable)
        place = {n: i for i, n in enumerate(nodes["n"])}
        with_variable = found.with_variable.filter(pl.col("o") == name)
        for members, reserve in ((there, lambda p, n: held.get((*group, p, n), none)), (beside, lambda p, n: free[name, p, n])):
            for mw, how in ((direct, "anti"), (behind, "semi")):
                for period, case, p, n in members.join(with_variable, on=["d", "c", "n"], how=how, maintain_order="left").iter_rows():
                    at = steps.of_case.get((period, case), ())
                    if len(at) > 0:
                        mw[place[n], at] += reserve(p, n)[at]
        own = held.get((*group, process, row["u"]), none)
        left = left_share * own
        # What must come from others: at u, or all that the requirement asks for where it does not say where.
        asked = need - own if (*group, process) in at_u else lost - left
        shown = None
        if in_rounds:
            target = np.where(lost > NO_LOSS, np.maximum(asked - direct.sum(axis=0), 0.0), 0.0)
            deployed = variable.sum(axis=0)
            variable *= np.divide(target, deployed, out=np.ones_like(deployed), where=deployed > target)
            in_model = steps.at(found.written.filter(pl.col("o") == name))
            shown = _show(room, name, nodes, behind, variable, target, np.where(in_model, variable.sum(axis=0), target - shortfall[group]), in_model,
                          SHORTFALL * np.maximum(need, 1.0))
        incomplete = (lost > NO_LOSS) & (variable.sum(axis=0) + direct.sum(axis=0) < asked - noise[name])
        if incomplete.any() and chosen is not None:
            _deploy_the_most(d, sol, steps, found, row, nodes, incomplete, behind, asked - direct.sum(axis=0), variable)
        come = variable.sum(axis=0) + direct.sum(axis=0)
        missing = np.maximum(asked - come, need - total[group] - counted_free[name])
        uncovered = np.where((lost > NO_LOSS) & (missing > noise[name]), missing, 0.0)
        needed = np.maximum(lost, 0.0)
        deployed = variable.sum(axis=0)
        variable = variable * np.divide(needed, deployed, out=np.ones_like(deployed), where=deployed > needed)
        rest, others = needed - variable.sum(axis=0), direct.sum(axis=0) + left
        direct = direct * np.minimum(np.divide(rest, others, out=np.zeros_like(rest), where=others > 0.0), 1.0)
        yield _Replaced(nodes, np.where(lost > NO_LOSS, variable + direct, np.nan), need, uncovered, shown)


def _deploy_the_most(d: "FlexData", sol: "Solution", steps: Steps, found: InjectionPlan, outage: dict, nodes: pl.DataFrame,
                     where: np.ndarray, held: np.ndarray, most: np.ndarray, variable: np.ndarray) -> None:
    """Put into *variable* ``[node, step]``, in the steps *where*, the deployment of the *outage* that replaces the most, up to *most*, of the
    reserve *held* ``[node, step]`` at the nodes with a variable, within the ratings and the overloads that the solution has."""
    factors = found.factors.filter(pl.col("o") == outage["o"])
    lines = factors.select("p").unique().sort("p")
    before, rating = _line_flows(d, sol, steps, lines), _ratings(d, sol, steps, lines)
    room = [np.nan_to_num(rating, nan=np.inf) + steps.grid(var_values(sol, d, f"vq_n_1_overload_{side}"), lines) for side in ("forward", "back")]
    shift = factors.join(lines.with_row_index("line"), on="p").join(nodes.with_row_index("node"), on="n")
    for (period, case), at in steps.of_case.items():
        cells = shift.filter((pl.col("d") == period) & (pl.col("c") == case))
        at = at[where[at]]
        if cells.height == 0 or len(at) == 0:
            continue
        per_mw = np.zeros((lines.height, nodes.height))
        per_mw[cells["line"].to_numpy(), cells["node"].to_numpy()] = cells["value"].to_numpy()
        variable[:, at], _limiting = most_deployed(per_mw, held[:, at], most[at], room[0][:, at] - before[:, at], room[1][:, at] + before[:, at])


def _left_by_the_network(model: InjectionPlan, built: "InjectionPlan | None") -> pl.DataFrame:
    """``(o, d, t, c)``: the steps of the plan of the *model* in which its outage is none of the network that was *built*, or is in one of which nothing is known."""
    return model.steps if built is None else model.steps.join(built.steps, on=["o", "d", "t"], how="anti", maintain_order="left")


@dataclass(frozen=True)
class NotCovered:
    """An outage after which a solution of a solve with chosen blocks fails in some steps: ``short`` ``[step]`` MW that no deployment within the limits of all lines can bring, or that nothing is
    known of (``every_line``); ``limiting`` ``(p, step)``: the lines that keep more from coming."""

    outage: str
    short: np.ndarray
    limiting: pl.DataFrame
    every_line: bool = False


def outages_not_covered(d: "FlexData", built: "FlexData", sol: "Solution", steps: Steps, plan: InjectionPlan) -> "Iterator[NotCovered]":
    """How the solution of *d*, with the *plan* of all outages that reserve replaces, stands after each of them, in the network that it *built* (:func:`as_built`; *d* itself without lines
    in whole units).

    Where a new line keeps the network of the solution together after an outage that splits that of the plan, the model still asks for the reserve on the side, with what the new lines have free: then
    the factors of the plan hold, if no line in whole units is on the side.  With one, in a network with a line built in part, and where new lines brought nodes to the side that the model
    leaves out of it (``n_1_side_open``: it takes the flow of the lines to them as unchanged), nothing is shown: the block is needed where something is lost."""
    parts = [(built, plan if built is d else injection_plan(built))]
    if built is not d:
        of_built = parts[0][1]
        left = _left_by_the_network(plan, of_built)
        known = _with_the_factors_of_the_model(built, plan, left)
        unknown = left.join(known, on=["o", "d", "t"], how="anti", maintain_order="left")
        if of_built is not None and d.n_1_side is not None and built.n_1_side is not None:
            wider = named(built.n_1_side, "o", "n", "d", "c").join(named(d.n_1_side, "o", "n", "d", "c"), on=[*CELL, "n"], how="anti").select(CELL).unique()
            unknown = pl.concat([unknown, of_built.steps.join(wider, on=CELL, how="semi", maintain_order="left")])
            parts = [(built, replace(of_built, steps=of_built.steps.join(wider, on=CELL, how="anti", maintain_order="left")))]
        parts.append((d, replace(plan, steps=known)))
        outages = plan.outages.join(unknown, on="o", how="semi", maintain_order="left")
        if outages.height > 0:
            fails = _what_fails(d, sol, steps, outages, _held_at_nodes(d, sol))
            nothing = pl.DataFrame(schema={"p": pl.Utf8, "step": pl.Int64})
            for o in outages["o"]:
                lost = np.where(steps.at(unknown.filter(pl.col("o") == o)), fails[o][0], 0.0)
                yield NotCovered(o, np.where(lost > NO_LOSS, lost, 0.0), nothing, True)
    for data, found in parts:
        if found is None or found.steps.height == 0:
            continue
        outages = found.outages.join(found.steps, on="o", how="semi", maintain_order="left")
        names = found.factors.select("p").unique().sort("p")["p"]
        for o, replaced in zip(outages["o"], _replacements(data, sol, steps, found, outages)):
            shown, there = replaced.shown, steps.at(found.steps.filter(pl.col("o") == o))
            line, step = np.nonzero(shown.limiting & there)
            yield NotCovered(o, np.where(there, shown.short, 0.0), pl.DataFrame({"p": names.gather(shown.lines[line]), "step": step.astype(np.int64)}))


def _with_the_factors_of_the_model(built: "FlexData", model: InjectionPlan, left: pl.DataFrame) -> pl.DataFrame:
    """Those of the steps *left* ``(o, d, t, c)`` (:func:`_left_by_the_network`) in which the flows on the side of the outage follow from the factors of the plan of the *model*: no line in whole units
    is there, and none of the network of the outage is *built* in part."""
    in_whole = named(built.n_1_area, "n", "d", "c").join(model.outages.select("o", n="u"), on="n").select(CELL)
    return (left.join(model.switched.select(CELL).unique(), on=CELL, how="anti", maintain_order="left").join(in_whole, on=CELL, how="semi", maintain_order="left"))


def uncovered_losses(d: "FlexData", sol: "Solution", steps: Steps, *, with_free: bool = False) -> "pl.DataFrame | None":
    """``(o, r, ud, g, f, d, t, need, uncovered)`` MW: the outages of units, storages, links that leave the network and lines that split it, with the steps in
    which reserve does not cover them: of *need*, the loss and the reserve that fails with it, the part *uncovered* has nothing that can
    come to the node of the outage.  None without any.  Every outage and step is looked at, also without a shortfall: who can provide reserve is said by the rule of the
    rows (``_n_1_injection._replacing``) for the network that was built.  With lines in whole units: in the network that the solve built, and :func:`_uncovered_in_the_model`.
    *with_free*: that not even the reserve covers that the units could hold beside that of the solution."""
    d = as_built(d, sol)
    in_the_model = _uncovered_in_the_model(d, sol, steps, with_free=with_free)
    found = injection_plan(d)
    if found is None:
        return in_the_model
    parts = []
    for row, replaced in zip(found.outages.iter_rows(named=True), _replacements(d, sol, steps, found, found.outages, with_free=with_free)):
        at = np.flatnonzero(replaced.uncovered)
        if len(at) > 0:
            parts.append(steps.frame[at].select("d", "t").with_columns(
                *(pl.lit(row[c]).alias(name) for name, c in (("o", "o"), ("r", "r"), ("ud", "ud"), ("g", "g"), ("f", "p_fail"))),
                need=pl.Series(replaced.need[at]), uncovered=pl.Series(replaced.uncovered[at])))
    parts = [part.select(_UNCOVERED) for part in parts] + ([] if in_the_model is None else [in_the_model])
    return pl.concat(parts) if parts else None


_UNCOVERED = ("o", "r", "ud", "g", "f", "d", "t", "need", "uncovered")


def _uncovered_in_the_model(d: "FlexData", sol: "Solution", steps: Steps, *, with_free: bool) -> "pl.DataFrame | None":
    """The rows of :func:`uncovered_losses` that the network that was built does not say: of a line that splits the network for the model, but not with the new lines that it built,
    and of the outages in a network with a line built in part.  The reserve that counts for them is what the requirement row has, v_n_1_replaced, or without one the reserve of
    the group and what the new lines beside the line have free.  Where another failure sets the shortfall the row does not bind, and the part can be more than what is missing: the safe side."""
    model = getattr(d, "n_1_plan_of_model", None)
    if model is None:
        return None
    built = injection_plan(d)
    left = _left_by_the_network(model, built)
    left = left.join(steps.frame.select("d", "t"), on=["d", "t"], how="semi", maintain_order="left")
    outages = model.outages.join(left, on="o", how="semi", maintain_order="left")
    if outages.height == 0:
        return None
    held_mw = _held_at_nodes(d, sol, with_free=with_free)
    fails, total = _what_fails(d, sol, steps, outages, held_mw), _held(steps, outages, held_mw)[1]
    noise, beside = _noise(d, sol, steps, outages, fails), _counted_free(d, sol, steps, outages)
    label = outages.select("r", "ud", "g", "p_fail")
    replaced = var_values(sol, d, "v_n_1_replaced")
    in_a_block = np.zeros((label.height, steps.frame.height)) if replaced is None else steps.grid(replaced.with_columns(there=pl.lit(1.0)), label, "there")
    counted = steps.grid(replaced, label)
    # In a solve with chosen blocks the row says less than the block that it does without.
    by_flows = {}
    if d.n_1_injection_blocks is not None:
        known = _with_the_factors_of_the_model(d, model, left)
        here = outages.join(known, on="o", how="semi", maintain_order="left")
        by_flows = {o: (steps.at(known.filter(pl.col("o") == o)), replaced.uncovered) for o, replaced in zip(
            here["o"], _replacements(d.n_1_data_of_model, sol, steps, replace(model, steps=known), here, with_free=with_free))}
    parts = []
    for i, row in enumerate(outages.iter_rows(named=True)):
        lost, need, _left = fails[row["o"]]
        group = row["r"], row["ud"], row["g"]
        missing = need - np.where(in_a_block[i] > 0.0, counted[i], total[group] + beside[row["o"]])
        if row["o"] in by_flows:
            missing = np.where(by_flows[row["o"]][0] & (in_a_block[i] == 0.0), by_flows[row["o"]][1], missing)
        at = np.flatnonzero(steps.at(left.filter(pl.col("o") == row["o"])) & (lost > NO_LOSS) & (missing > noise[row["o"]]))
        if len(at) > 0:
            parts.append(steps.frame[at].select("d", "t").with_columns(
                *(pl.lit(row[c]).alias(name) for name, c in (("o", "o"), ("r", "r"), ("ud", "ud"), ("g", "g"), ("f", "p_fail"))),
                need=pl.Series(need[at]), uncovered=pl.Series(missing[at])).select(_UNCOVERED))
    return pl.concat(parts) if parts else None


def replaced_after_split(d: "FlexData", sol: "Solution", steps: Steps) -> dict[str, np.ndarray]:
    """``{line: [step]}`` MW: of the lines (and links inside the network) whose outage splits the network, the most that the reserve of one upward
    requirement replaces on the side that the line brought power to; 0 in the steps where nothing is lost there."""
    found = injection_plan(d)
    if found is None or d.n_1_side is None:
        return {}
    outages = found.outages.filter(pl.col("ud") == "up").join(d.n_1_side, on="o", how="semi", maintain_order="left")
    out: dict[str, np.ndarray] = {}
    for line, replaced in zip(outages["p_fail"], _replacements(d, sol, steps, found, outages)):
        mw = np.nan_to_num(replaced.mw).sum(axis=0)
        out[line] = np.maximum(out.get(line, 0.0), mw)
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


def _held_at_nodes(d: "FlexData", sol: "Solution", *, with_free: bool = False) -> pl.DataFrame:
    """``_reserve_report.held_reserve``, of a unit with a ``fixed_flow_share`` at its split node: the sum over its nodes.  *with_free*: with what the units could hold
    besides (``_reserve_report.with_free_reserve``)."""
    held = held_reserve(d, sol)
    if with_free:
        held = with_free_reserve(held, d, sol)
    if d.n_1_split_node is None:
        return held
    keys = [c for c in held.columns if c != "value"]
    return at_split_nodes(d, held).group_by(keys, maintain_order=True).agg(pl.col("value").sum()).sort("r", "ud", "g", "d", "t", "p", "n")


def _held(steps: Steps, outages: pl.DataFrame, held: pl.DataFrame) -> "tuple[dict[tuple, np.ndarray], dict[tuple, np.ndarray]]":
    """``{(r, ud, g, p, n): [step]}`` and ``{(r, ud, g): [step]}`` MW of *held* (:func:`_held_at_nodes`), of the requirements of the
    *outages*."""
    keys = ["r", "ud", "g"]
    held = held.join(outages.select(keys).unique(), on=keys, how="semi")
    wanted = held.select(*keys, "p", "n").unique().sort(*keys, "p", "n")
    grid = steps.grid(held, wanted)
    of_group = {key: np.zeros(steps.frame.height) for key in outages.select(keys).unique().iter_rows()}
    for i, key in enumerate(wanted.select(keys).iter_rows()):
        of_group[key] += grid[i]
    return {key: grid[i] for i, key in enumerate(wanted.iter_rows())}, of_group


def _what_fails(d: "FlexData", sol: "Solution", steps: Steps, outages: pl.DataFrame, held: pl.DataFrame
                ) -> "dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]":
    """``{outage: (lost, need, own_left)}`` ``[step]`` of ``_reserve_report.failure_losses`` at the node of each outage: ``lost`` of a split node is that of its nodes together."""
    fails = failure_losses(d, sol, held)
    if fails is None:
        raise ValueError(f"N-1 security: no loss is known of {', '.join(outages['o'])}")
    if d.n_1_split_node is not None:
        fails = (at_split_nodes(d, fails, "f").group_by("r", "ud", "g", "f", "n", "d", "t", maintain_order=True)
                 .agg(pl.col("lost").sum(), pl.col("need", "own_left").first()))
    labels = outages.select("r", "ud", "g", f="p_fail", n="u")
    values = [steps.grid(fails, labels, value) for value in ("lost", "need", "own_left")]
    return {o: tuple(value[i] for value in values) for i, o in enumerate(outages["o"])}


def _noise(d: "FlexData", sol: "Solution", steps: Steps, outages: pl.DataFrame, fails: "dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]") -> dict[str, np.ndarray]:
    """``{outage: [step]}`` MW: what is missing for its loss counts above this, a share of what the outage itself needs in the step (*fails*: :func:`_what_fails`).  The share is
    :data:`SHORTFALL` (at least :data:`NO_LOSS`) where the requirement has a shortfall, else the noise of its row (:data:`NOT_COVERED`)."""
    shortfall, out = _shortfalls(d, sol, steps, outages), {}
    for o, *group in outages.select("o", "r", "ud", "g").iter_rows():
        need = np.maximum(fails[o][1], 1.0)
        out[o] = np.where(shortfall[tuple(group)] > SHORTFALL * need, np.maximum(SHORTFALL * need, NO_LOSS), NOT_COVERED * need)
    return out


def _shortfalls(d: "FlexData", sol: "Solution", steps: Steps, outages: pl.DataFrame) -> "dict[tuple, np.ndarray]":
    """``{(r, ud, g): [step]}`` MW of the requirements of the *outages*: the shortfall that the solution pays for."""
    keys = ["r", "ud", "g"]
    groups = outages.select(keys).unique().sort(keys)
    scale = reserve_shortfall_scale(d)
    largest = np.zeros((groups.height, steps.frame.height)) if scale is None else steps.grid(scale.frame, groups)
    shortfall = steps.grid(var_values(sol, d, "vq_reserve"), groups) * largest
    return {key: shortfall[i] for i, key in enumerate(groups.iter_rows())}


def _counted_free(d: "FlexData", sol: "Solution", steps: Steps, outages: pl.DataFrame) -> dict[str, np.ndarray]:
    """``{outage: [step]}`` MW: what the requirement row of what fails counts beside the reserve, the free capacity of new lines (``_reserve_report.free_capacity``)."""
    free, label = free_capacity(d, sol), outages.select("r", "ud", "g", f="p_fail")
    mw = np.zeros((outages.height, steps.frame.height)) if free is None else steps.grid(free, label)
    return {o: mw[i] for i, o in enumerate(outages["o"])}


def _free(d: "FlexData", sol: "Solution", steps: Steps, found: InjectionPlan, outages: pl.DataFrame) -> "dict[tuple[str, str, str], np.ndarray]":
    """``{(o, p, n): [step]}`` MW: what the new lines of ``InjectionPlan.free`` can bring to their node after the *outages* beside their flow."""
    cells = found.free.join(outages.select("o", "ud"), on="o").select("o", "p", "ud", node="n").unique()
    if cells.height == 0:
        return {}
    mw = free_of_lines(d, sol, cells.join(steps.frame.select("d", "t"), how="cross"))
    grid = steps.grid(mw, cells.select("o", "p", "node"))
    return {key: np.maximum(grid[i], 0.0) for i, key in enumerate(cells.select("o", "p", "node").iter_rows())}


def checked_pairs(d: "FlexData") -> "pl.DataFrame | None":
    """Every pair that N-1 security checks, for :func:`flows_after_outages`: ``(p, o, d, c, own, factor, share)`` of ``n_1_pair``, one pair
    per line and case for the outages that change nothing, and every pair of the outages that take power from the network (whether they
    change something depends on the solution), of a line that splits it only with the lines on the side of the outage."""
    unchanged = dict(own=1.0, factor=0.0, share=1.0)
    parts = [] if d.n_1_pair is None else [named(d.n_1_pair, "p", "o", "d", "c", "own", "factor", "share")]
    if d.n_1_unaffected is not None:
        parts.append(named(d.n_1_unaffected, "p", "o", "d", "c").with_columns(**unchanged))
    injection = injection_plan(d)
    if injection is not None:
        in_service = named(d.n_1_transfer, "p", "d", "c").unique()
        pairs = (named(d.n_1_injection_line, "o", "p").join(injection.steps.select("o", "d", "c").unique(), on="o")
                 .join(in_service, on=["p", "d", "c"]).select("p", "o", "d", "c"))
        if d.n_1_side is not None:
            ends = named(dc_arcs_frame(d), "p", "source", "sink").unpivot(index="p", value_name="n").select("p", "n")
            side = named(d.n_1_side, "o", "n", "d", "c")
            # The line that fails has one end on the side.
            on_side = pairs.join(ends, on="p").join(side, on=["o", "n", "d", "c"], how="semi").group_by(pairs.columns).len().filter(pl.col("len") == 2)
            pairs = pl.concat([pairs.join(side, on="o", how="anti"), on_side.select(pairs.columns)])
        parts.append(pairs.with_columns(**unchanged))
    return pl.concat(parts) if parts else None


def rating_scale(rating: np.ndarray, before: np.ndarray, network: np.ndarray) -> np.ndarray:
    """``[line, step]``: the *rating*; where it is 0 the largest one (of a line with a limit) in the *network* ``[line]`` in the step, but no more than the largest flow
    there (*before* ``[line, step]``, at least 1 MW): the rating of a line that could carry any flow is no measure of a small one.  1 MW where that is 0 too."""
    limited, flow = np.where(np.isfinite(rating), rating, 0.0), np.abs(np.nan_to_num(before))
    largest = np.zeros_like(rating)
    for one in np.unique(network):
        largest[network == one] = np.minimum(limited[network == one].max(axis=0), np.maximum(flow[network == one].max(axis=0), 1.0))
    return np.where(rating > 0.0, rating, np.where(largest > 0.0, largest, 1.0))


def _line_flows(d: "FlexData", sol: "Solution", steps: Steps, lines: pl.DataFrame) -> np.ndarray:
    """``[line, step]`` MW of the DC power-flow *lines* ``(p)``, from the first node to the second."""
    arcs = named(dc_arcs_frame(d), *ARC).join(lines, on="p", how="semi").sort(ARC)
    out = np.zeros((lines.height, steps.frame.height))
    np.add.at(out, arcs.join(lines.with_row_index("line"), on="p", how="left", maintain_order="left")["line"].to_numpy(), arc_flows(d, sol, steps, arcs))
    return out


def _ratings(d: "FlexData", sol: "Solution", steps: Steps, lines: pl.DataFrame) -> np.ndarray:
    """``rating`` of :class:`OutageFlows` of the *lines* ``(p)``."""
    capacity = entity_capacity_long(d, sol).select(p="e", d="d", value="total")
    with np.errstate(invalid="ignore"):         # an unlimited capacity in a step of rate 0
        rating = steps.grid(line_rates(d, lines, d.p_post_outage_rating_ratio), lines, "rate") * steps.grid(capacity, lines, per=("d",))
    return np.where(rating < NO_CAPACITY, 0.0, rating)


def flows_after_outages(d: "FlexData", sol: "Solution", steps: Steps, pairs: pl.DataFrame) -> "OutageFlows | None":
    """The flows after the outages of *pairs* ``(p, o, d, c, own, factor, share)`` (:func:`named`; the columns of
    ``n_1_pair``; own 1 and factor 0 for the outages that take power from the network, which this function knows by their name) in the *steps*;
    None when no pair has a step.  Raises for an outage whose loss is not known."""
    pairs = pairs.join(steps.frame.select("d", "c").unique(), on=["d", "c"], how="semi")
    lines = pairs.select("p").unique().sort("p")
    outages = pairs.select("o").unique().sort("o")
    if lines.height == 0:
        return None
    failing = (pl.DataFrame(schema={"o": pl.Utf8, **dict.fromkeys(ARC, pl.Utf8), "sign": pl.Float64}) if d.n_1_outage_arc is None
               else named(d.n_1_outage_arc, "o", *ARC, "sign").join(outages, on="o", how="semi"))
    lost = np.zeros((outages.height, steps.frame.height))
    if failing.height > 0:
        arcs = failing.select(ARC).unique().sort(ARC)
        on_arc = arc_flows(d, sol, steps, arcs)
        for outage, arc, sign in (failing.join(arcs.with_row_index("arc"), on=ARC).join(outages.with_row_index("outage"), on="o")
                                  .select("outage", "arc", "sign").iter_rows()):
            lost[outage] += sign * on_arc[arc]
    before, rating = _line_flows(d, sol, steps, lines), _ratings(d, sol, steps, lines)
    pairs = (pairs.join(lines.with_row_index("line"), on="p").join(outages.with_row_index("outage"), on="o")
             .sort("d", "outage", "c", "line"))
    deployed = _deployments(d, sol, steps, outages, lines)
    _check_known(outages, pairs, failing, deployed, before, lost)
    for period, case, line in pairs.select("d", "c", "line").unique().iter_rows():
        if np.isnan(rating[line, steps.of_case[period, case]]).any():
            raise ValueError(f"N-1 security: the rating of {lines['p'][line]} is no number in period {period}")
    return OutageFlows(lines, outages, rating, rating_scale(rating, before, _networks(d, lines)), steps, pairs, before, lost, deployed)


def _networks(d: "FlexData", lines: pl.DataFrame) -> np.ndarray:
    """``[line]``: the number of the N-1 group of each of the *lines* ``(p)``."""
    return (lines.join(named(d.n_1_line_group, "p", "g").sort("p", "g").unique("p", keep="first"), on="p", how="left", maintain_order="left")
            ["g"].fill_null("").rank("dense").to_numpy())


def _check_known(outages: pl.DataFrame, pairs: pl.DataFrame, failing: pl.DataFrame, deployed: dict, before: np.ndarray, lost: np.ndarray) -> None:
    """Raise for an outage that changes a flow while nothing says what fails in it, and for a flow that is no number: both would look like an outage that does no
    harm."""
    moves = set(pairs.filter(pl.col("factor") != 0.0)["o"].to_list())
    unknown = sorted(moves - set(failing["o"].to_list()) - {outages["o"][row] for row in deployed})
    if unknown:
        raise ValueError(f"N-1 security: no flow of what fails in {', '.join(unknown)}")
    if np.isnan(before).any() or np.isnan(lost).any():
        raise ValueError("N-1 security: a flow of the solution is no number")
