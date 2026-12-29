"""Which outages a solution of a solve with N-1 security does not survive, among those whose rows it was solved without.

:class:`N1Check` is made once for a sub-solve; :meth:`N1Check.of` reads one solution of it and finds, for *every* pair (line, outage)
of :func:`._n_1_security.candidates`, direction and step, the *excess*: the left side of the row n_1_rating_{forward,back} minus its
right side, with the overload of the line in that direction, and the capacity, of the solution,

    excess = ± (own · f_l + factor · f_o) − overload_{forward,back}_l − share · R_l      MW

and of a coarse row (n_1_rating_{forward,back}_coarse) its Δt-weighted mean over the coarse step.  A pair is violated where that is more than
:func:`_tolerance`.  A row that the solution was solved with is not tested again: what is left of it is the solver's own tolerance.
The flows come from :mod:`._n_1_flows`, one outage at a time, so only arrays of line × step are held."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, Iterator

import numpy as np
import polars as pl

from flextool.engine.model._n_1_flows import OutageFlows, Steps, flows_after_outages, named
from flextool.engine.model._n_1_security import candidates, coarse_classes
from flextool.engine.output._coarse_flows import var_values

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData

#: A left-out row is violated above this share of the rating after the outage, and above this many MW.
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-5
#: A written row is at its limit when it is within this many tolerances of it.
AT_LIMIT = 100.0


def _tolerance(limit: np.ndarray) -> np.ndarray:
    return np.maximum(RELATIVE_TOLERANCE * limit, ABSOLUTE_TOLERANCE)


@dataclass(frozen=True)
class CheckResult:
    """What one solution does not survive."""

    #: The rows to add; empty: the solution holds for every outage.  Numbers of the check, for :meth:`N1Check.rows`.
    to_add: np.ndarray
    #: How many left-out rows (one direction, line, outage and step) are violated.
    violated: int
    #: The largest excess, MW, with its line and outage; 0 and empty names without one.
    worst: float
    line: str
    outage: str
    #: ``(p, o, steps)``: the pairs whose written row is at its limit, and in how many steps.
    at_limit: pl.DataFrame
    #: Some line is above its rating after some outage; where no row is violated, the solution pays for it.
    overloaded: bool


@dataclass(frozen=True)
class _CoarseStep:
    """The coarse steps of a class of pairs in the steps of a period: ``order`` the places (in the steps of the period) step by step of
    the coarse steps, ``starts`` where each begins in it, ``weight`` of each place in that order, ``number`` of the coarse step of each
    place in that order."""

    order: np.ndarray
    starts: np.ndarray
    weight: np.ndarray
    number: np.ndarray


class N1Check:
    """The candidates of a sub-solve with the data *d*, and the rows of them that its solutions leave out.

    A row (line l, outage o, step t) has the number ``(o · lines + l) · steps + t``; a set of rows is a sorted array of them."""

    def __init__(self, d: "FlexData") -> None:
        self._steps = Steps(d, None)
        cases = self._steps.frame.group_by("d", "c").agg(pl.len().cast(pl.Int64).alias("steps"))
        pairs = candidates(d).join(cases, on=["d", "c"])
        #: All rows that can bind, in both directions.
        self.size = 2 * int(pairs["steps"].sum())
        self._pairs = named(d.n_1_pair, "p", "o", "d", "c", "own", "factor", "share").join(
            pairs.select("p", "o", "d", "c"), on=["p", "o", "d", "c"], how="semi")
        self._lines = pairs.select("p").unique().sort("p").with_row_index("line")
        self._outages = pairs.select("o").unique().sort("o").with_row_index("outage")
        self._step_labels = d.dt.select("d", "t")
        self._line_dtype = d.n_1_pair.schema["p"]
        self._candidate_cases = (pairs.select("p", "o", "d", "c").join(self._lines, on="p").join(self._outages, on="o")
                                 .select("line", "outage", "d", "c"))
        #: With coarse rows: the class of each ``[line, outage]``, and per class and period its coarse steps.
        self._class: "np.ndarray | None" = None
        self._coarse: dict[tuple[int, str], _CoarseStep] = {}
        self._coarse_table = pl.DataFrame()
        steps = getattr(d, "process_coarse_step", None)
        if pairs.height > 0 and steps is not None and steps.height > 0:
            self._read_coarse_steps(*coarse_classes(d, pairs.select("p", "o").unique()))

    @property
    def lines(self) -> int:
        return self._lines.height

    @property
    def outages(self) -> int:
        return self._outages.height

    @property
    def steps(self) -> int:
        return self._steps.frame.height

    def _read_coarse_steps(self, classed: pl.DataFrame, steps: pl.DataFrame) -> None:
        if steps.height == 0:
            return
        self._class = np.zeros((self.lines, self.outages), dtype=np.int64)
        at = classed.join(self._lines, on="p").join(self._outages, on="o")
        self._class[at["line"].to_numpy(), at["outage"].to_numpy()] = at["k"].to_numpy()
        place = self._steps.frame.with_columns(place=pl.int_range(pl.len()).over("d")).select("d", "t", "c", "step", "place")
        table = steps.join(place, on=["d", "t"]).with_columns(begins=pl.col("step").min().over("k", "d", "b_first"))
        self._coarse_table = table.select("k", "begins", "step", "d", "c")
        for (k, d), group in table.sort("k", "d", "begins", "step").group_by("k", "d", maintain_order=True):
            begins = group["begins"].to_numpy()
            starts = np.flatnonzero(np.r_[True, begins[1:] != begins[:-1]])
            self._coarse[k, d] = _CoarseStep(group["place"].to_numpy(), starts, group["w"].to_numpy(),
                                             np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(begins)])))

    # --- sets of rows -----------------------------------------------------

    def rows(self, numbers: np.ndarray) -> pl.DataFrame:
        """``FlexData.n_1_rows`` of a set of rows."""
        pair, step = np.divmod(numbers, self.steps)
        outage, line = np.divmod(pair, self.lines)
        return pl.concat([
            self._lines["p"].gather(line).cast(self._line_dtype).to_frame(), self._outages["o"].gather(outage).to_frame(),
            self._step_labels[step]], how="horizontal")

    def rows_of_pairs(self, pairs: pl.DataFrame, limit: int) -> np.ndarray:
        """The rows of *pairs* ``(p, o, steps)`` in all their steps; names that are no candidates are left out, and of more than *limit*
        rows (both directions) those of the pairs with the fewest ``steps``."""
        there = (self._pairs.select("p", "o", "d", "c").join(self._steps.frame.select("d", "c", "step"), on=["d", "c"], how="inner")
                 if pairs.height > 0 else None)
        if there is None:
            return np.empty(0, dtype=np.int64)
        there = there.join(pairs, on=["p", "o"]).join(self._lines, on="p").join(self._outages, on="o")
        size = (there.group_by("p", "o", "steps").agg(rows=2 * pl.len()).sort(["steps", "p", "o"], descending=[True, False, False])
                .filter(pl.col("rows").cum_sum() <= limit))
        there = there.join(size, on=["p", "o"], how="semi")
        return np.sort(self._numbers(there["line"].to_numpy(), there["outage"].to_numpy(), there["step"].to_numpy()))

    def _numbers(self, line, outage, step) -> np.ndarray:
        return (np.asarray(outage, dtype=np.int64) * self.lines + line) * self.steps + step

    def _whole_coarse_steps(self, numbers: np.ndarray) -> np.ndarray:
        """*numbers* with all steps of the coarse steps that they are in, of the pairs that have one coarse row there: those that are
        candidates in every step of it."""
        if self._class is None or len(numbers) == 0:
            return numbers
        pair, step = np.divmod(numbers, self.steps)
        outage, line = np.divmod(pair, self.lines)
        chosen = pl.DataFrame({"line": line, "outage": outage, "k": self._class[line, outage], "step": step})
        table, keys = self._coarse_table.with_columns(pl.col("step").cast(pl.Int64)), ["line", "outage", "k", "begins"]
        whole = (chosen.join(table.select("k", "step", "begins"), on=["k", "step"]).select(keys).unique().join(table, on=["k", "begins"])
                 .join(self._candidate_cases.select(pl.col("line", "outage").cast(pl.Int64), "d", "c", there=True),
                       on=["line", "outage", "d", "c"], how="left")
                 .filter(pl.col("there").is_not_null().all().over(keys)))
        return np.union1d(numbers, self._numbers(whole["line"].to_numpy(), whole["outage"].to_numpy(), whole["step"].to_numpy()))

    # --- the check --------------------------------------------------------

    def of(self, d: "FlexData", solution: "Solution", written: np.ndarray, *, every: bool = False) -> CheckResult:
        """Check the *solution* of *d*, solved with the rows *written*.  To add are, per line, direction and step, the row with the
        largest excess, or with *every* all violated rows; of a coarse row all its steps."""
        flows = flows_after_outages(d, solution, self._steps, self._pairs)
        priced = [var_values(solution, d, f"vq_n_1_overload_{side}") for side in ("forward", "back")]
        overload = [None if values is None else self._steps.grid(values, flows.lines) for values in priced]
        shape = (2, self.lines, self.steps)         # per direction
        largest, cause = np.zeros(shape), np.full(shape, -1, dtype=np.int32)
        near = np.zeros((self.lines, self.outages), dtype=np.int64)
        all_violated: list[np.ndarray] = []
        # What is paid for can also follow from an outage that is not checked here (_n_1_injection): its rows are always there.
        violated_rows, overloaded = 0, any(values is not None and (values["value"] > ABSOLUTE_TOLERANCE).any() for values in priced)
        for outage, at, after, limit, coarse in self._blocks(flows):
            signed = np.stack([after, -after]) - limit
            if self._class is None and np.isnan(signed).any():
                raise ValueError("N-1 check: a flow or a rating of the solution is no number")
            paid = None if overload[0] is None else np.stack([side[at] for side in overload])
            for lines, steps in coarse:
                for values in (signed, paid, limit[None]):
                    if values is not None:
                        _average(values, lines, steps, ~np.isnan(limit))
            tolerance = _tolerance(limit)
            above = signed > tolerance              # False where the line is no candidate (NaN)
            overloaded = overloaded or bool(above.any())
            excess = signed if paid is None else signed - paid
            violated = above if paid is None else excess > tolerance
            line_at, step_at = at[0][:, 0], at[1][0]
            done = self._written_at(written, outage, line_at, step_at)
            if done is not None:
                near[line_at, outage] += (done & (excess >= -AT_LIMIT * tolerance).any(axis=0)).sum(axis=1)
                violated &= ~done
            side, line, step = np.nonzero(violated)
            if len(side) == 0:
                continue
            violated_rows += len(side)
            value, line, step = excess[side, line, step], line_at[line], step_at[step]
            more = value > largest[side, line, step]
            cell = (side[more], line[more], step[more])
            largest[cell], cause[cell] = value[more], outage
            if every:
                all_violated.append(np.unique(self._numbers(line, outage, step)))
        if every:
            to_add = np.concatenate([*all_violated, np.empty(0, dtype=np.int64)])
        else:
            _side, line, step = np.nonzero(cause >= 0)
            to_add = self._numbers(line, cause[_side, line, step], step)
        line, outage = np.nonzero(near)
        at_limit = pl.DataFrame({"p": self._lines["p"].gather(line), "o": self._outages["o"].gather(outage), "steps": near[line, outage]})
        _side, line, step = np.unravel_index(int(largest.argmax()), shape)
        worst = float(largest[_side, line, step])
        return CheckResult(self._whole_coarse_steps(np.unique(to_add)), violated_rows, worst, self._lines["p"][int(line)] if worst else "",
                           self._outages["o"][int(cause[_side, line, step])] if worst else "", at_limit, overloaded)

    def _written_at(self, written: np.ndarray, outage: int, lines: np.ndarray, steps: np.ndarray) -> "np.ndarray | None":
        """``[line, step]``: whether the row of the *outage* is in *written*; None when none is."""
        begin = outage * self.lines * self.steps
        first, last = np.searchsorted(written, [begin, begin + self.lines * self.steps])
        if first == last:
            return None
        line, step = np.divmod(written[first:last] - begin, self.steps)
        row, column = np.full(self.lines, -1), np.full(self.steps, -1)
        row[lines], column[steps] = np.arange(len(lines)), np.arange(len(steps))
        here = (row[line] >= 0) & (column[step] >= 0)
        out = np.zeros((len(lines), len(steps)), dtype=bool)
        out[row[line[here]], column[step[here]]] = True
        return out

    def _blocks(self, flows: OutageFlows) -> "Iterator[tuple]":
        """``(outage, at, after, limit, coarse)`` per period, outage and, without coarse rows, case: the flow after the outage and the
        limit on it, MW, at the lines and steps *at*, and ``[(places of lines, their coarse steps)]``.  A coarse step can have several cases,
        so with coarse rows the cases are together: a line that is no candidate in a step has NaN there."""
        if self._class is None:
            for outage, at, after, share in flows:
                yield outage, at, after, share * flows.rating[at], ()
            return
        period = self._steps.frame["d"].to_list()
        for (d, outage), blocks in groupby(flows, key=lambda block: (period[block[1][1][0, 0]], block[0])):
            blocks = list(blocks)
            lines = np.unique(np.concatenate([at[0][:, 0] for _o, at, _after, _share in blocks]))
            steps = self._steps.frame.filter(pl.col("d") == d)["step"].to_numpy()
            after = np.full((len(lines), len(steps)), np.nan)
            limit = after.copy()
            for _o, at, flow, share in blocks:
                here = np.ix_(np.searchsorted(lines, at[0][:, 0]), np.searchsorted(steps, at[1][0]))
                after[here], limit[here] = flow, share * flows.rating[at]
            if np.isnan(after[~np.isnan(limit)]).any():
                raise ValueError("N-1 check: a flow of the solution is no number")
            classes = self._class[lines, outage]
            coarse = [(np.flatnonzero(classes == k), self._coarse[k, d]) for k in np.unique(classes).tolist() if (k, d) in self._coarse]
            yield outage, np.ix_(lines, steps), after, limit, coarse


def _average(values: np.ndarray, lines: np.ndarray, steps: _CoarseStep, there: np.ndarray) -> None:
    """Put in the place of *values* ``[direction, line, step]`` of the *lines* their mean over each coarse step, where the line is *there*
    ``[line, step]`` in all of it."""
    cells = np.ix_(np.arange(len(values)), lines, steps.order)
    mean = np.add.reduceat(values[cells] * steps.weight, steps.starts, axis=2)[:, :, steps.number]
    whole = np.logical_and.reduceat(there[np.ix_(lines, steps.order)], steps.starts, axis=1)[:, steps.number]
    values[cells] = np.where(whole, mean, values[cells])
