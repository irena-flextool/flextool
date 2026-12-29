"""Which outages a solution of a solve with N-1 security does not survive, among those whose rows it was solved without.

:class:`N1Check` is made once for a sub-solve; :meth:`N1Check.of` reads one solution of it and finds, for *every* pair (line, outage)
of :func:`._n_1_security.candidates`, direction and step, the *excess*: the left side of the row n_1_rating_{forward,back} minus its
right side, with the overload of the line in that direction, and the capacity, of the solution,

    excess = ± (own · f_l + factor · f_o) − overload_{forward,back}_l − share · R_l      MW

and of a coarse row (n_1_rating_{forward,back}_coarse) its Δt-weighted mean over the coarse step.  A pair is violated where that is more than
the tolerance of :mod:`._n_1_flows`, a share of the line's rating.  A row that the solution was solved with is not tested again: what is left
of it is the solver's own tolerance.  Whether the network is secure is another question, as a mean can hide an overload in a step:
``output._n_1_report.largest_overload`` answers it.
Where the solve decides on lines in whole units, the factors are those of the network that the solution built (``_n_1_flows.as_built``), and one
more thing is a violation: a retirement that leaves what fails in o as the only way between two parts of the network, while it carries power.  What is
added then is the block of the outage and step (``n_1_blocks``), whatever lines are protected.
The unknowns of :mod:`._n_1_switched` have a value for every other left-out row: the flows of that network.  A pair without a factor there is no pair without an
effect: it is of a line or an outage that is not there, of an outage that splits the network, or it is not checked (:attr:`CheckResult.unchecked`); any other
is an error (:meth:`N1Check._factors_of`).
The flows come from :mod:`._n_1_flows`, one outage at a time, so only arrays of line × step are held."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, Iterator

import numpy as np
import polars as pl

from flextool.engine.model._n_1_flows import ARC, OutageFlows, Steps, arc_flows, as_built, flows_after_outages, named
from flextool.engine.model._n_1_security import candidates, coarse_classes
from flextool.engine.output._coarse_flows import var_values

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData

#: A written row is at its limit when it is within this many tolerances of it.
AT_LIMIT = 100.0


@dataclass(frozen=True)
class CheckResult:
    """What one solution does not survive."""

    #: The rows to add; empty: the solution holds for every outage.  Numbers of the check, for :meth:`N1Check.rows`.
    to_add: np.ndarray
    #: The blocks to add, for :meth:`N1Check.blocks`.
    blocks_to_add: np.ndarray
    #: How many left-out rows and blocks are violated.
    violated: int
    #: The largest excess, MW, with its line and outage; 0 and empty names without one.
    worst: float
    line: str
    outage: str
    #: The protected lines of which nothing is known in some step.
    unchecked: tuple[str, ...]
    #: ``(p, o, steps)``: the pairs whose written row is at its limit, and in how many steps.
    at_limit: pl.DataFrame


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

    A row (line l, outage o, step t) has the number ``(o · lines + l) · steps + t``; a set of rows is a sorted array of them.  A coarse row has the
    numbers of all its steps."""

    def __init__(self, d: "FlexData") -> None:
        self._steps = Steps(d, None)
        cases = self._steps.frame.group_by("d", "c").agg(pl.len().cast(pl.Int64).alias("steps"))
        pairs = candidates(d).join(cases, on=["d", "c"])
        self._pairs = named(d.n_1_pair, "p", "o", "d", "c", "own", "factor", "share").join(
            pairs.select("p", "o", "d", "c"), on=["p", "o", "d", "c"], how="semi")
        self._lines = pairs.select("p").unique().sort("p").with_row_index("line")
        self._outages = pairs.select("o").unique().sort("o").with_row_index("outage")
        self._step_labels = d.dt.select("d", "t")
        self._line_dtype = d.n_1_pair.schema["p"]
        #: With lines in whole units: ``(o, d, c, block)``, the outages and cases with a block of their own, numbered by outage.
        self._blocks_of = None if d.n_1_switched_block is None else named(d.n_1_switched_block, "o", "d", "c").with_columns(
            block=pl.col("o").rank("dense").cast(pl.Int64) - 1)
        self._process_of = dict(named(d.n_1_outage_arc, "o", "p").unique().iter_rows())
        self._candidate_cases = (pairs.select("p", "o", "d", "c").join(self._lines, on="p").join(self._outages, on="o")
                                 .select("line", "outage", "d", "c"))
        #: With coarse rows: the class of each ``[line, outage]``, and per class and period its coarse steps.
        self._class: "np.ndarray | None" = None
        self._coarse: dict[tuple[int, str], _CoarseStep] = {}
        self._coarse_table = pl.DataFrame()
        steps = getattr(d, "process_coarse_step", None)
        if pairs.height > 0 and steps is not None and steps.height > 0:
            self._read_coarse_steps(*coarse_classes(d, pairs.select("p", "o").unique()))
        #: ``(line, outage, rows)``: the rows of each pair with all its steps, in both directions.
        self._pair_rows = self._rows_of_each_pair(cases)
        #: All rows that can bind.
        self.size = int(self._pair_rows["rows"].sum())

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

    def _rows_of_each_pair(self, cases: pl.DataFrame) -> pl.DataFrame:
        """``(line, outage, rows)``, from the number of steps of the *cases* ``(d, c, steps)`` and without a table of pair × step."""
        keys = ["line", "outage"]
        rows = self._candidate_cases.join(cases, on=["d", "c"]).group_by(keys).agg(rows=pl.col("steps").sum())
        if self._class is not None:
            # The coarse steps of a class with the same cases are alike: a pair has one row in each of them when it is a candidate in all these cases.
            alike = (self._coarse_table.group_by("k", "d", "begins").agg(cases=pl.col("c").unique().sort(), less=pl.len().cast(pl.Int64) - 1)
                     .group_by("k", "d", "cases").agg(pl.col("less").sum()).with_row_index("alike")
                     .with_columns(needed=pl.col("cases").list.len()).explode("cases"))
            classed = self._candidate_cases.with_columns(k=pl.Series(self._class[tuple(self._candidate_cases[c].to_numpy() for c in keys)]))
            less = (classed.join(alike, left_on=["k", "d", "c"], right_on=["k", "d", "cases"]).group_by(*keys, "alike")
                    .agg(pl.col("less", "needed").first(), there=pl.len()).filter(pl.col("there") == pl.col("needed"))
                    .group_by(keys).agg(pl.col("less").sum()))
            rows = rows.join(less, on=keys, how="left").with_columns(pl.col("rows") - pl.col("less").fill_null(0))
        return rows.select(*keys, pl.col("rows") * 2)

    # --- sets of rows -----------------------------------------------------

    def rows(self, numbers: np.ndarray) -> pl.DataFrame:
        """``FlexData.n_1_rows`` of a set of rows."""
        pair, step = np.divmod(numbers, self.steps)
        outage, line = np.divmod(pair, self.lines)
        return pl.concat([
            self._lines["p"].gather(line).cast(self._line_dtype).to_frame(), self._outages["o"].gather(outage).to_frame(),
            self._step_labels[step]], how="horizontal")

    def blocks(self, numbers: np.ndarray) -> pl.DataFrame:
        """``FlexData.n_1_blocks`` of a set of blocks, numbered ``block · steps + t``."""
        names = pl.Series("o", [], dtype=pl.Utf8) if self._blocks_of is None else self._blocks_of.unique("block").sort("block")["o"]
        block, step = np.divmod(numbers, self.steps)
        return pl.concat([names.gather(block).to_frame(), self._step_labels[step]], how="horizontal")

    def rows_of_pairs(self, pairs: pl.DataFrame, limit: int) -> np.ndarray:
        """The rows of *pairs* ``(p, o, steps)`` in all their steps; names that are no candidates are left out, and of more than *limit*
        rows (both directions) those of the pairs with the fewest ``steps``."""
        chosen = (pairs.join(self._lines, on="p").join(self._outages, on="o").join(self._pair_rows, on=["line", "outage"])
                  .sort(["steps", "p", "o"], descending=[True, False, False]).filter(pl.col("rows").cum_sum() <= limit))
        # The steps last: all pairs × steps would be hundreds of millions of rows.
        there = (self._candidate_cases.join(chosen, on=["line", "outage"], how="semi")
                 .join(self._steps.frame.select("d", "c", "step"), on=["d", "c"]))
        return np.sort(self._numbers(there["line"].to_numpy(), there["outage"].to_numpy(), there["step"].to_numpy()))

    def _numbers(self, line, outage, step) -> np.ndarray:
        return (np.asarray(outage, dtype=np.int64) * self.lines + line) * self.steps + step

    def count(self, numbers: np.ndarray) -> int:
        """How many rows the set *numbers* is in the LP, in both directions: one per coarse step that it has all steps of."""
        if self._class is None or len(numbers) == 0:
            return 2 * len(numbers)
        pair, step = np.divmod(numbers, self.steps)
        outage, line = np.divmod(pair, self.lines)
        steps = self._coarse_table.select("k", "begins", pl.col("step").cast(pl.Int64), length=pl.len().over("k", "begins"))
        whole = (pl.DataFrame({"pair": pair, "k": self._class[line, outage], "step": step}).join(steps, on=["k", "step"])
                 .group_by("pair", "begins").agg(pl.col("length").first(), there=pl.len()).filter(pl.col("there") == pl.col("length")))
        return 2 * (len(numbers) - int(whole["length"].sum()) + whole.height)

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

    def _factors_of(self, built: "FlexData") -> tuple[pl.DataFrame, tuple[str, ...]]:
        """The candidates with the factors of the network that was *built*, and the lines of which some are not checked.

        A pair without a factor in it has own 1 and factor 0 only for a reason: the line or what fails is not there, it is the line that fails as a whole, the outage
        splits the network (:meth:`_lone_connections`, and the lost power of the results), or the line is one that is not checked, which the second result says."""
        keys, cell = ["p", "o", "d", "c"], ["d", "c"]
        factors = [] if built.n_1_pair is None else [named(built.n_1_pair, *keys, "own", "factor", "share")]
        pairs = self._pairs.select(keys).join(pl.concat([self._pairs.clear(), *factors]), on=keys, how="left", maintain_order="left")
        nothing = pl.DataFrame(schema={"p": pl.Utf8, "o": pl.Utf8, "d": pl.Utf8, "c": pl.Int64})
        missing = pairs.filter(pl.col("factor").is_null()).select(keys).with_columns(fails=pl.col("o").replace_strict(self._process_of, return_dtype=pl.Utf8))
        unchecked = nothing if built.n_1_unchecked is None else named(built.n_1_unchecked, "p", *cell)
        there = named(built.n_1_in_service, "p", *cell)
        split = nothing if built.n_1_split is None else named(built.n_1_split, "o", *cell)
        unknown = missing.join(unchecked, on=["p", *cell], how="semi")
        fails = dict(left_on=["fails", *cell], right_on=["p", *cell])
        unexplained = (missing.join(unknown, on=keys, how="anti").filter(pl.col("p") != pl.col("fails")).join(there, on=["p", *cell], how="semi")
                       .join(there, **fails, how="semi").join(split, on=["o", *cell], how="anti")
                       # What fails in a network that is not checked changes nothing in another one.
                       .join(unchecked, **fails, how="anti"))
        if unexplained.height > 0:
            p, o, period, *_rest = unexplained.sort(keys).row(0)
            raise ValueError(f"N-1 check: nothing is known about the flow of {p} after the outage of {o} in period {period}")
        return (pairs.with_columns(pl.col("own", "share").fill_null(1.0), pl.col("factor").fill_null(0.0)),
                tuple(unknown["p"].unique().sort().to_list()))

    def of(self, d: "FlexData", solution: "Solution", written: np.ndarray, blocks: "np.ndarray | None" = None, *, every: bool = False) -> CheckResult:
        """Check the *solution* of *d*, solved with the rows *written* and the *blocks*.  To add are, per line, direction and step, the row with the
        largest excess, or with *every* all violated rows; of a coarse row all its steps; and every violated block."""
        pairs, built, unchecked = self._pairs, as_built(d, solution), ()
        if built is not d:
            pairs, unchecked = self._factors_of(built)
        flows = flows_after_outages(built, solution, self._steps, pairs)
        priced = [var_values(solution, d, f"vq_n_1_overload_{side}") for side in ("forward", "back")]
        overload = [None if values is None else self._steps.grid(values, flows.lines) for values in priced]
        shape = (2, self.lines, self.steps)         # per direction
        largest, cause = np.zeros(shape), np.full(shape, -1, dtype=np.int32)
        near = np.zeros((self.lines, self.outages), dtype=np.int64)
        all_violated: list[np.ndarray] = []
        violated_rows, tolerance = 0, flows.tolerance
        for outage, at, after, limit, coarse in self._blocks(flows):
            excess = np.empty((2, *limit.shape))    # in place: more arrays of this size take longer than the arithmetic
            np.subtract(after, limit, out=excess[0])
            np.negative(np.add(after, limit, out=excess[1]), out=excess[1])
            if self._class is None and np.isnan(excess).any():
                raise ValueError("N-1 check: a flow or a rating of the solution is no number")
            if overload[0] is not None:
                for side, paid in enumerate(overload):
                    excess[side] -= paid[at]
            first = np.ones(limit.shape, dtype=bool)        # not the later steps of a coarse row
            for lines, steps in coarse:
                _average(excess, first, lines, steps, ~np.isnan(limit))
            line_at, step_at = at[0][:, 0], at[1][0]
            above = excess > 0.0                    # False where the line is no candidate (NaN)
            done = self._written_at(written, outage, line_at, step_at)
            if done is not None:
                line, step = np.nonzero(done)
                full = (excess[:, line, step] >= -AT_LIMIT * tolerance[line_at[line], step_at[step]]).any(axis=0)
                near[line_at, outage] += np.bincount(line[full], minlength=len(line_at))
                above &= ~done
            # The tolerance of the cells above the limit only: all of them for each outage would take as long as the rest of the check.
            side, line, step = np.nonzero(above)
            value = excess[side, line, step]
            violated = value > tolerance[line_at[line], step_at[step]]
            if not violated.any():
                continue
            side, line, step, value = side[violated], line[violated], step[violated], value[violated]
            violated_rows += int(first[line, step].sum())
            line, step = line_at[line], step_at[step]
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
        lone, lost = np.empty(0, dtype=np.int64), np.empty(0)
        if built is not d and self._blocks_of is not None:
            lone, lost = self._lone_connections(built, solution, tolerance)
            new = np.ones(len(lone), dtype=bool) if blocks is None else ~np.isin(lone, blocks)
            lone, lost = lone[new], lost[new]
        line, outage = np.nonzero(near)
        at_limit = pl.DataFrame({"p": self._lines["p"].gather(line), "o": self._outages["o"].gather(outage), "steps": near[line, outage]})
        _side, line, step = np.unravel_index(int(largest.argmax()), shape)
        worst = float(largest[_side, line, step])
        name, failing = (self._lines["p"][int(line)], self._outages["o"][int(cause[_side, line, step])]) if worst else ("", "")
        if len(lost) > 0 and float(lost.max()) > worst:
            worst, failing = float(lost.max()), self.blocks(lone[[int(lost.argmax())]])["o"][0]
            name = self._process_of[failing]
        return CheckResult(self._whole_coarse_steps(np.unique(to_add)), np.sort(lone), violated_rows + len(lone), worst, name, failing, unchecked, at_limit)

    def _lone_connections(self, built: "FlexData", solution: "Solution", tolerance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The number of the block of each outage and step, and the MW that the outage loses, where it splits the network that was *built* but not that of the
        factors, and loses more than the largest *tolerance* of the step."""
        split = named(built.n_1_split, "o", *ARC, "sign", "share", "d", "c") if built.n_1_split is not None else None
        if split is None:
            return np.empty(0, dtype=np.int64), np.empty(0)
        split = split.join(self._blocks_of, on=["o", "d", "c"])
        arcs = split.select(ARC).unique().sort(ARC)
        on_arc, limit = arc_flows(built, solution, self._steps, arcs), tolerance.max(axis=0)
        rows, values = [np.empty(0, dtype=np.int64)], [np.empty(0)]
        for (block, period, case), group in split.join(arcs.with_row_index("arc"), on=ARC).group_by("block", "d", "c", maintain_order=True):
            at = self._steps.of_case[period, case]
            lost = np.abs((group["sign"] * group["share"]).to_numpy() @ on_arc[np.ix_(group["arc"].to_numpy(), at)])
            above = lost > limit[at]
            rows.append(block * self.steps + at[above].astype(np.int64))
            values.append(lost[above])
        return np.concatenate(rows), np.concatenate(values)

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


def _average(values: np.ndarray, first: np.ndarray, lines: np.ndarray, steps: _CoarseStep, there: np.ndarray) -> None:
    """Put in the place of *values* ``[direction, line, step]`` of the *lines* their mean over each coarse step, where the line is *there*
    ``[line, step]`` in all of it, and False in the place of *first* ``[line, step]`` in the later steps of those."""
    cells = np.ix_(np.arange(len(values)), lines, steps.order)
    mean = np.add.reduceat(values[cells] * steps.weight, steps.starts, axis=2)[:, :, steps.number]
    whole = np.logical_and.reduceat(there[np.ix_(lines, steps.order)], steps.starts, axis=1)[:, steps.number]
    values[cells] = np.where(whole, mean, values[cells])
    later = np.ones(len(steps.order), dtype=bool)
    later[steps.starts] = False
    first[np.ix_(lines, steps.order)] &= ~(whole & later)
