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

**The outages that reserve replaces** (:class:`_Injections`).  A block of variables and rows (:mod:`._n_1_injection`) is left out only while each solution shows that it does no harm: a deployment of
the reserve that the solution holds covers the loss, but for the shortfall that is paid for, within the limits of all lines and the overloads that are paid for
(``_n_1_flows.outages_not_covered``).  That is a value of the variables that were left out, at no cost.  Where there is none, the block is added, with the rows of the lines that keep the reserve from coming: these rows and
the block alone rule the solution out, whatever is deployed.  Such a line gets its row after the outage in every step that has the block of the outage, now or later.  Plants at one node
can take turns: with the block of one the next takes its place, with a solve for each.  So where an outage needs a block after another one at its node has got one, all of them get theirs
(:meth:`_Injections._that_take_turns`).  The rows of the other lines of a block are checked in the same way, and a requirement row without a block counts all
that the row with it can count, so every solve is a relaxation of the one with all rows.
The flows come from :mod:`._n_1_flows`, one outage at a time, so only arrays of line × step are held."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import cached_property
from itertools import groupby
from typing import TYPE_CHECKING, Iterator

import numpy as np
import polars as pl

from flextool.engine.model._n_1_flows import ARC, NO_LOSS, OutageFlows, Steps, arc_flows, as_built, flows_after_outages, named, outages_not_covered
from flextool.engine.model._n_1_injection import CELL
from flextool.engine.model._reserve import largest_failures
from flextool.engine.input._axis_enums import keys_utf8
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.model._n_1_security import candidates, coarse_classes, injection_plan
from flextool.engine.output._coarse_flows import var_values

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.model._n_1_injection import InjectionPlan
    from flextool.engine.preprocess.flex_data import FlexData


#: A written row is at its limit when it is within this many tolerances of it.
AT_LIMIT = 100.0


def _none() -> np.ndarray:
    return np.empty(0, dtype=np.int64)


@dataclass(frozen=True)
class Chosen:
    """The rows and blocks of N-1 security that a solve has: sorted sets of numbers of the check, for :meth:`N1Check.fields`."""

    #: The rows of the outages of lines and links.
    rows: np.ndarray = field(default_factory=_none)
    #: The blocks for a retirement that can leave what fails alone (``n_1_switched_block``).
    blocks: np.ndarray = field(default_factory=_none)
    #: The rows of lines after the outages that reserve replaces, and the blocks of these outages.
    injection_rows: np.ndarray = field(default_factory=_none)
    injection_blocks: np.ndarray = field(default_factory=_none)

    def __or__(self, other: "Chosen") -> "Chosen":
        return Chosen(*(np.union1d(getattr(self, f.name), getattr(other, f.name)) for f in fields(self)))


@dataclass(frozen=True)
class CheckResult:
    """What one solution does not survive."""

    #: What to add; empty: the solution holds for every outage.
    to_add: Chosen
    #: How many left-out rows and blocks are violated.
    violated: int
    #: The largest excess, MW, or the most reserve that cannot come after an outage, with the line (empty: reserve) and the outage; 0 and empty names without one.
    worst: float
    line: str
    outage: str
    #: The protected lines of which nothing is known in some step.
    unchecked: tuple[str, ...]
    #: ``(p, o, steps)``: the pairs whose written row is at its limit, and in how many steps, a first guess for the next solve.  Of the outages that reserve replaces every pair with a written row:
    #: where the reserve is held changes from solve to solve, and with it the lines that are full.  p empty: a block without a row of a line.
    at_limit: pl.DataFrame

    @property
    def where(self) -> str:
        """What the MW of ``worst`` are, for a message: ``"on ab"``."""
        return f"on {self.line}" if self.line else "of reserve that cannot come"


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
        plan = injection_plan(d)
        self._injections = None if plan is None or plan.blocks.height == 0 else _Injections(d, plan, self._steps)
        cases = self._steps.frame.group_by("d", "c").agg(pl.len().cast(pl.Int64).alias("steps"))
        pairs = candidates(d).join(cases, on=["d", "c"])
        columns = ("p", "o", "d", "c", "own", "factor", "share")
        self._pairs = pairs.select("p", "o", "d", "c") if d.n_1_pair is None else named(d.n_1_pair, *columns).join(
            pairs.select("p", "o", "d", "c"), on=["p", "o", "d", "c"], how="semi")
        self._lines = pairs.select("p").unique().sort("p").with_row_index("line")
        self._outages = pairs.select("o").unique().sort("o").with_row_index("outage")
        self._step_labels = d.dt.select("d", "t")
        self._line_dtype = d.n_1_line_group.schema["p"]
        #: With lines in whole units: ``(o, d, c, block)``, the outages and cases with a block of their own, numbered by outage.
        self._blocks_of = None if d.n_1_switched_block is None else named(d.n_1_switched_block, "o", "d", "c").with_columns(
            block=pl.col("o").rank("dense").cast(pl.Int64) - 1)
        self._process_of = {} if d.n_1_outage_arc is None else dict(named(d.n_1_outage_arc, "o", "p").unique().iter_rows())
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
        #: All rows of lines that can bind.
        self.size = int(self._pair_rows["rows"].sum()) + (0 if self._injections is None else 2 * len(self._injections.all.injection_rows))

    @property
    def lines(self) -> int:
        """How many lines have a row."""
        return self._lines.height if self._injections is None else len({*self._lines["p"], *self._injections.lines})

    @property
    def outages(self) -> int:
        return self._outages.height + (0 if self._injections is None else len(self._injections.outages))

    @property
    def steps(self) -> int:
        return self._steps.frame.height

    def _read_coarse_steps(self, classed: pl.DataFrame, steps: pl.DataFrame) -> None:
        if steps.height == 0:
            return
        self._class = np.zeros((self._lines.height, self._outages.height), dtype=np.int64)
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

    def fields(self, chosen: Chosen) -> dict[str, pl.DataFrame]:
        """The fields of ``FlexData`` for a solve with only the *chosen* rows and blocks."""
        injections = None if self._injections is None else self._injections.fields(chosen)
        return {"n_1_rows": self.rows(chosen.rows), "n_1_blocks": self.blocks(chosen.blocks), **(injections or {})}

    def first_guess(self, pairs: pl.DataFrame, limit: int) -> Chosen:
        """The rows and blocks of the *pairs* at their limit (:attr:`CheckResult.at_limit`) in an earlier solve, at most *limit* rows of each of the two kinds of outages."""
        return Chosen(self.rows_of_pairs(pairs, limit)) | (Chosen() if self._injections is None else self._injections.of_pairs(pairs, limit))

    def rows(self, numbers: np.ndarray) -> pl.DataFrame:
        """``FlexData.n_1_rows`` of a set of rows."""
        pair, step = np.divmod(numbers, self.steps)
        outage, line = np.divmod(pair, self._lines.height)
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
        return (np.asarray(outage, dtype=np.int64) * self._lines.height + line) * self.steps + step

    def count(self, chosen: Chosen) -> int:
        """How many rows of lines *chosen* is in the LP, in both directions: one per coarse step that it has all steps of."""
        return self._count(chosen.rows) + 2 * len(chosen.injection_rows)

    def _count(self, numbers: np.ndarray) -> int:
        if self._class is None or len(numbers) == 0:
            return 2 * len(numbers)
        pair, step = np.divmod(numbers, self.steps)
        outage, line = np.divmod(pair, self._lines.height)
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
        outage, line = np.divmod(pair, self._lines.height)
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

    def of(self, d: "FlexData", solution: "Solution", written: Chosen, *, every: bool = False, in_full: bool = False) -> CheckResult:
        """Check the *solution* of *d*, solved with what is *written*.  To add are, per line, direction and step, the row with the
        largest excess, or with *every* all violated rows; of a coarse row all its steps; and every violated block.  With *in_full* the block of an outage that reserve replaces gets the
        rows of all its lines when it is broken again, and with *every* all such outages of its network get their blocks with all rows in the step."""
        injections = self._injections
        plan = None if injections is None else injections.plan.for_solve(d)
        built = as_built(d, solution, plan)
        found = self._of_pairs(d, built, solution, written.rows, written.blocks, every) if self._pairs.height > 0 else CheckResult(Chosen(), 0, 0.0, "", "", (), _AT_LIMIT)
        if injections is None:
            return found
        others = injections.of(d, built, solution, plan, written, in_full, every)
        worst = max(found, others, key=lambda one: one.worst)
        return CheckResult(found.to_add | others.to_add, found.violated + others.violated, worst.worst, worst.line, worst.outage, found.unchecked,
                           pl.concat([found.at_limit, others.at_limit]))

    def _of_pairs(self, d: "FlexData", built: "FlexData", solution: "Solution", written: np.ndarray, blocks: np.ndarray, every: bool) -> CheckResult:
        """:meth:`of` for the outages of lines and links."""
        pairs, unchecked = self._pairs, ()
        if built is not d:
            pairs, unchecked = self._factors_of(built)
        flows = flows_after_outages(built, solution, self._steps, pairs)
        priced = [var_values(solution, d, f"vq_n_1_overload_{side}") for side in ("forward", "back")]
        overload = [None if values is None else self._steps.grid(values, flows.lines) for values in priced]
        shape = (2, self._lines.height, self.steps)         # per direction
        largest, cause = np.zeros(shape), np.full(shape, -1, dtype=np.int32)
        near = np.zeros((self._lines.height, self._outages.height), dtype=np.int64)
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
            lone, lost = self._lone_connections(built, solution)
            new = ~np.isin(lone, blocks)
            lone, lost = lone[new], lost[new]
        line, outage = np.nonzero(near)
        at_limit = pl.DataFrame({"p": self._lines["p"].gather(line), "o": self._outages["o"].gather(outage), "steps": near[line, outage]}, schema=_AT_LIMIT.schema)
        _side, line, step = np.unravel_index(int(largest.argmax()), shape)
        worst = float(largest[_side, line, step])
        name, failing = (self._lines["p"][int(line)], self._outages["o"][int(cause[_side, line, step])]) if worst else ("", "")
        if len(lost) > 0 and float(lost.max()) > worst:
            worst, failing = float(lost.max()), self.blocks(lone[[int(lost.argmax())]])["o"][0]
            name = self._process_of[failing]
        return CheckResult(Chosen(self._whole_coarse_steps(np.unique(to_add)), np.sort(lone)), violated_rows + len(lone), worst, name, failing, unchecked, at_limit)

    def _lone_connections(self, built: "FlexData", solution: "Solution") -> tuple[np.ndarray, np.ndarray]:
        """The number of the block of each outage and step, and the MW that the outage loses, where it splits the network that was *built* but not that of the
        factors, and loses anything (:data:`._n_1_flows.NO_LOSS`)."""
        split = named(built.n_1_split, "o", *ARC, "sign", "share", "d", "c") if built.n_1_split is not None else None
        if split is None:
            return np.empty(0, dtype=np.int64), np.empty(0)
        split = split.join(self._blocks_of, on=["o", "d", "c"])
        arcs = split.select(ARC).unique().sort(ARC)
        on_arc = arc_flows(built, solution, self._steps, arcs)
        rows, values = [np.empty(0, dtype=np.int64)], [np.empty(0)]
        for (block, period, case), group in split.join(arcs.with_row_index("arc"), on=ARC).group_by("block", "d", "c", maintain_order=True):
            at = self._steps.of_case[period, case]
            lost = np.abs((group["sign"] * group["share"]).to_numpy() @ on_arc[np.ix_(group["arc"].to_numpy(), at)])
            above = lost > NO_LOSS
            rows.append(block * self.steps + at[above].astype(np.int64))
            values.append(lost[above])
        return np.concatenate(rows), np.concatenate(values)

    def _written_at(self, written: np.ndarray, outage: int, lines: np.ndarray, steps: np.ndarray) -> "np.ndarray | None":
        """``[line, step]``: whether the row of the *outage* is in *written*; None when none is."""
        begin = outage * self._lines.height * self.steps
        first, last = np.searchsorted(written, [begin, begin + self._lines.height * self.steps])
        if first == last:
            return None
        line, step = np.divmod(written[first:last] - begin, self.steps)
        row, column = np.full(self._lines.height, -1), np.full(self.steps, -1)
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


class _Injections:
    """The blocks and rows of the outages that reserve replaces, of the *plan* of a sub-solve.

    A block (outage o, step t) has the number ``o · steps + t``, a row of line l in it ``(o · lines + l) · steps + t``."""

    def __init__(self, d: "FlexData", plan: "InjectionPlan", steps: Steps) -> None:
        self._d, self.plan, self._steps, self._n = d, plan, steps, steps.frame.height
        self.outages = plan.blocks["o"].unique().sort().to_list()
        self.lines = plan.lines["p"].unique().sort().to_list()
        outage = pl.DataFrame({"o": self.outages, "outage": np.arange(len(self.outages))}, schema={"o": pl.Utf8, "outage": pl.Int64})
        line = pl.DataFrame({"p": self.lines, "line": np.arange(len(self.lines))}, schema={"p": pl.Utf8, "line": pl.Int64})
        there = plan.steps.join(steps.frame.select("d", "t", pl.col("step").cast(pl.Int64)), on=["d", "t"])
        cells = plan.blocks.join(there, on=CELL).join(outage, on="o")
        rows = plan.lines.join(there, on=CELL).join(outage, on="o").join(line, on="p")
        #: Every block and row.
        self.all = Chosen(injection_blocks=np.sort((cells["outage"] * self._n + cells["step"]).to_numpy()),
                          injection_rows=np.sort(((rows["outage"] * len(self.lines) + rows["line"]) * self._n + rows["step"]).to_numpy()))

    def fields(self, chosen: Chosen) -> dict[str, pl.DataFrame]:
        block, step = np.divmod(chosen.injection_blocks, self._n)
        labels, names, lines = self._steps.frame.select("d", "t"), pl.Series("o", self.outages, dtype=pl.Utf8), pl.Series("p", self.lines, dtype=pl.Utf8)
        blocks = pl.concat([names.gather(block).to_frame(), labels[step]], how="horizontal")
        pair, step = np.divmod(chosen.injection_rows, self._n)
        outage, line = np.divmod(pair, max(len(self.lines), 1))
        rows = pl.concat([lines.gather(line).to_frame(), names.gather(outage).to_frame(), labels[step]], how="horizontal")
        return {"n_1_injection_blocks": blocks, "n_1_injection_rows": rows}

    @cached_property
    def _beside(self) -> list[np.ndarray]:
        """For each outage the outages, itself included, at one of its nodes that the same requirement replaces.  A split node stands for each of its nodes."""
        at = self.plan.outages.select("o", "r", "ud", "g", "u", p="p_fail")
        if self._d.n_1_split_node is not None:
            split = keys_utf8(self._d.n_1_split_node.select("p", "u", "n"), ["p", "u", "n"]).unique()
            at = at.join(split, on=["p", "u"], how="left").with_columns(u=pl.coalesce("n", "u"))
        found: list[set[int]] = [set() for _o in self.outages]
        place = {o: i for i, o in enumerate(self.outages)}
        for _key, names in at.group_by("r", "ud", "g", "u"):
            here = {place[o] for o in names["o"] if o in place}
            for o in here:
                found[o] |= here
        return [np.array(sorted(here), dtype=np.int64) for here in found]

    @cached_property
    def _available(self) -> np.ndarray:
        """``[outage, step]``: whether what fails can bring or take anything in the step."""
        labels = self.plan.outages.join(pl.DataFrame({"o": self.outages}, schema={"o": pl.Utf8}), on="o", how="right", maintain_order="right").select("r", "ud", "g", p="p_fail")
        out = self._steps.grid(largest_failures(self._d), labels) > 0.0
        if self._d.p_process_availability is not None:
            zero = keys_utf8(promote_param_to_dt(self._d.p_process_availability, self._d.dt).filter(pl.col("value") <= 0.0).select("p", "d", "t"), ["p", "d", "t"]).collect()
            out &= self._steps.grid(zero.with_columns(value=pl.lit(1.0)), labels.select("p")) == 0.0
        return out

    @cached_property
    def _network(self) -> np.ndarray:
        """``[outage, step]``: the number of the network that the node of each outage is in; one of its own where that is not known."""
        area = keys_utf8(self._d.n_1_area.select("n", "d", "c", "area"), ["n", "d"]).select("d", "c", u="n", area=pl.col("area").cast(pl.Utf8))
        cells = self.plan.outages.select("o", "u").join(area, on="u").with_columns(value=pl.col("area").rank("dense").cast(pl.Float64)).select("o", "d", "c", "value")
        cells = cells.join(self._steps.frame.select("d", "t", "c"), on=["d", "c"])
        found = self._steps.grid(cells, pl.DataFrame({"o": self.outages}, schema={"o": pl.Utf8}))
        return np.where(found > 0.0, found, -1.0 - np.arange(len(self.outages))[:, None])

    def _that_take_turns(self, written: Chosen, added: Chosen, new: np.ndarray, again: np.ndarray, every: bool) -> Chosen:
        """What the other outages get with *added*, for the outages of the *new* blocks and of those that are broken *again*.

        * An outage beside others at its node (:attr:`_beside`) of which one had a block before it: all of these get theirs in the steps in which one has it, where their plants are
          available, with the rows of the lines that one of them has.  In the steps in which one of them is broken again and has got all rows, all of them.
        * With *every*: all outages of the network get their blocks, with all rows, in the steps of *new* and *again*."""
        n, lines = self._n, max(len(self.lines), 1)
        blocks, rows = self.all.injection_blocks, self.all.injection_rows
        outage, step = np.divmod(blocks, n)
        pair, row_step = np.divmod(rows, n)
        row_outage, row_line = np.divmod(pair, lines)
        have, before = written | added, np.unique(written.injection_blocks // n)
        wanted, wanted_rows = np.zeros(len(blocks), dtype=bool), np.zeros(len(rows), dtype=bool)
        with_all_rows = np.setdiff1d(again, self._block_of(np.setdiff1d(rows, have.injection_rows)))
        done = set()
        for o in np.unique(np.concatenate([new, again]) // n):
            beside = self._beside[o]
            if tuple(beside) in done or not np.isin(np.setdiff1d(beside, [o]), before).any():
                continue
            done.add(tuple(beside))
            steps, has = (np.zeros(size, dtype=bool) for size in (n, lines))
            theirs = have.injection_blocks[np.isin(have.injection_blocks // n, beside)]
            steps[theirs % n] = True
            pairs = have.injection_rows[np.isin(have.injection_rows // n // lines, beside)] // n
            has[pairs % lines] = True
            wanted |= np.isin(outage, beside) & steps[step] & self._available[outage, step]
            # Where one of them has all its rows the plant that takes its place needs them too.
            full = np.zeros(n, dtype=bool)
            full[with_all_rows[np.isin(with_all_rows // n, beside)] % n] = True
            wanted_rows |= np.isin(row_outage, beside) & (steps[row_step] & has[row_line] | full[row_step])
        if every:
            broken, t = np.divmod(np.concatenate([new, again]), n)
            there = np.zeros(self._network.shape, dtype=bool)
            for o in np.unique(broken):
                at = t[broken == o]
                there[:, at] |= self._network[:, at] == self._network[o, at]
            wanted |= there[outage, step]
            wanted_rows |= there[row_outage, row_step]
        blocks = np.union1d(added.injection_blocks, np.setdiff1d(blocks[wanted], written.injection_blocks))
        there = np.union1d(written.injection_blocks, blocks)
        more = rows[wanted_rows]
        more = more[np.isin(self._block_of(more), there)]
        return Chosen(injection_blocks=blocks, injection_rows=np.union1d(added.injection_rows, np.setdiff1d(more, written.injection_rows)))

    def _block_of(self, rows: np.ndarray) -> np.ndarray:
        """The blocks that the *rows* are in, one for each."""
        pair, step = np.divmod(rows, self._n)
        return pair // max(len(self.lines), 1) * self._n + step

    def of_pairs(self, pairs: pl.DataFrame, limit: int) -> Chosen:
        """The rows of the *pairs* ``(p, o, steps)`` in all their steps, at most *limit* (both directions), those with the most ``steps``; and the blocks of these and of the pairs without a line."""
        place, line = {o: i for i, o in enumerate(self.outages)}, {p: i for i, p in enumerate(self.lines)}
        wanted = [(place[o], line.get(p)) for p, o, _steps in pairs.sort("steps", "p", "o", descending=[True, False, False]).iter_rows() if o in place and (p in line or not p)]
        rows, blocks, left = [_none()], [_none()], limit // 2
        for o, p in wanted:
            here = _between(self.all.injection_blocks, o * self._n, self._n) if p is None else _between(self.all.injection_rows, (o * len(self.lines) + p) * self._n, self._n)
            if p is None:
                blocks.append(here)
            elif len(here) <= left:
                left -= len(here)
                rows.append(here)
                blocks.append(self._block_of(here))
        return Chosen(injection_rows=np.unique(np.concatenate(rows)), injection_blocks=np.unique(np.concatenate(blocks)))

    def of(self, d: "FlexData", built: "FlexData", solution: "Solution", plan: "InjectionPlan", written: Chosen, in_full: bool, every: bool) -> CheckResult:
        """The outages after which the *solution* has no deployment within the limits of all lines that covers the loss.  To add are :attr:`CheckResult.to_add`, with *in_full* all rows of a block that
        the solution was solved with, but that is broken again; and what :meth:`_that_take_turns` says of the other outages.

        What nothing but rows that the solution was solved with keeps from coming is their noise, as that of the rows of the other outages."""
        place = {o: i for i, o in enumerate(self.outages)}
        numbers = pl.DataFrame({"p": self.lines, "line": np.arange(len(self.lines))}, schema={"p": pl.Utf8, "line": pl.Int64})
        to_add, violated, worst = Chosen(), 0, (0.0, "", "")
        broken_new, broken_again = [_none()], [_none()]

        def rows_of(table: pl.DataFrame, o: int) -> np.ndarray:
            cells = table.join(numbers, on="p")
            return ((o * len(self.lines) + cells["line"].to_numpy()) * self._n + cells["step"].to_numpy()).astype(np.int64)

        for one in outages_not_covered(d, built, solution, self._steps, plan):
            o = place.get(one.outage)
            if o is None:       # the row of the requirement says the same as the block
                continue
            steps = np.flatnonzero(one.short)
            blocks = o * self._n + steps.astype(np.int64)
            steps, blocks = (x[np.isin(blocks, self.all.injection_blocks)] for x in (steps, blocks))
            new = blocks[~np.isin(blocks, written.injection_blocks)]
            has = _between(written.injection_rows, o * len(self.lines) * self._n, len(self.lines) * self._n)
            rows, of_outage = _none(), _between(self.all.injection_rows, o * len(self.lines) * self._n, len(self.lines) * self._n)
            if len(blocks) > 0:
                rows = of_outage if one.every_line else np.intersect1d(rows_of(one.limiting, o), of_outage)
                rows = rows[np.isin(self._block_of(rows), blocks) & ~np.isin(rows, has)]
            broken = np.union1d(new, self._block_of(rows))
            if len(broken) > 0:
                # The other steps with the block would ask for the row of the line one after the other, each with a solve of its own.
                line_of, block_of = of_outage // self._n, self._block_of(of_outage)
                wanted = np.isin(line_of, rows // self._n) & np.isin(block_of, np.union1d(new, _between(written.injection_blocks, o * self._n, self._n)))
                wanted |= np.isin(line_of, has // self._n) & np.isin(block_of, new)
                if in_full:
                    wanted |= np.isin(block_of, np.setdiff1d(broken, new))
                rows = np.setdiff1d(of_outage[wanted], has)
                to_add |= Chosen(injection_blocks=new, injection_rows=rows)
                broken_new.append(new)
                broken_again.append(np.setdiff1d(broken, new))
                violated += len(broken)
                mw = one.short[broken - o * self._n]
                if float(mw.max()) > worst[0]:
                    worst = float(mw.max()), "", one.outage
        if violated:
            to_add = self._that_take_turns(written, to_add, np.concatenate(broken_new), np.concatenate(broken_again), every)
        return CheckResult(to_add, violated, *worst, (), self._pairs_of(written))

    def _pairs_of(self, chosen: Chosen) -> pl.DataFrame:
        """``(p, o, steps)`` of the rows that are *chosen*, and of the blocks without one (p empty)."""
        pair, steps = np.unique(chosen.injection_rows // self._n, return_counts=True)
        alone, blocks = np.unique(np.setdiff1d(chosen.injection_blocks, self._block_of(chosen.injection_rows)) // self._n, return_counts=True)
        rows = [(self.lines[i % len(self.lines)], self.outages[i // len(self.lines)], n) for i, n in zip(pair.tolist(), steps.tolist())]
        return pl.DataFrame(rows + [("", self.outages[i], n) for i, n in zip(alone.tolist(), blocks.tolist())], schema=_AT_LIMIT.schema, orient="row")


#: ``CheckResult.at_limit`` without a row.
_AT_LIMIT = pl.DataFrame(schema={"p": pl.Utf8, "o": pl.Utf8, "steps": pl.Int64})


def _between(numbers: np.ndarray, first: int, count: int) -> np.ndarray:
    """Those of the sorted *numbers* from *first* on, up to *count* above it."""
    return numbers[slice(*np.searchsorted(numbers, [first, first + count]))]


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
