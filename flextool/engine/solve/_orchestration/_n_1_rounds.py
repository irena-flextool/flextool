"""Solve a sub-solve several times, each time with more N-1 rows, until its solution holds for every outage.

:func:`solve_until_done` repeats a solve: it knows nothing of N-1, only that a :class:`Rounds` gives the data of the first solve and,
from the outcome of each, the data of the next or None when it is done.  :class:`N1Rounds` is the one for N-1 security
(``solve.n_1_solve_method``): it starts with the rows of a first guess or none, and :mod:`flextool.engine.model._n_1_check` finds the rows
that the last solution breaks.

Every round is a relaxation of the LP with all rows, so its cost is a lower bound; the last solution breaks no row that was left out, so it
is a solution of that LP too, at the same cost.  Rows are never taken away, so the rounds end."""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import polars as pl

from flextool import run_warnings
from flextool.engine import _behaviour_changes
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._n_1_check import N1Check
from flextool.engine.model._n_1_security import has_feature, has_pairs
from flextool.engine.model._n_1_switched import has_feature as decides_lines
from flextool.engine.output._n_1_report import largest_overload, largest_uncovered
from flextool.run_record import write_log_only

if TYPE_CHECKING:
    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.engine.solve._orchestration._lp_solver import LpSolver, SolveOutcome, SolveSettings

#: *automatic* solves in rounds when all rows would be more than this.
AUTOMATIC_ROWS = 100_000
#: At most this many rows are written from the first guess.
FIRST_GUESS_ROWS = 100_000
#: From this solve on every violated row is added, not only the worst outage of each line, direction and step.
ADD_EVERY_FROM = 10
#: The run stops when a sub-solve is not done after this many solves.
MAX_SOLVES = 30


class Rounds(Protocol):
    """What a repeated solve changes between its solves."""

    def first(self) -> "FlexData":
        """The data of the first solve."""

    def next(self, outcome: "SolveOutcome") -> "FlexData | None":
        """The data of the solve after the accepted *outcome*; None: that was the last.  Keeps nothing of the outcome."""


def solve_until_done(solver: "LpSolver", rounds: Rounds, settings: "SolveSettings") -> "tuple[SolveOutcome, list[tuple[float, float]]]":
    """Solve until *rounds* has no more data or a solution is rejected: the last outcome, and when the solver started and ended in each solve.

    The messages of a solve that is not the last (its coded warnings and the scaling line) go to the run log only.  A solve that
    raises is the last: its messages are shown and the error goes on."""
    run_warnings.flush()        # what was gathered before the first solve
    settings = replace(settings, hold_scaling_line=True)
    data, spans = rounds.first(), []
    while True:
        once = _behaviour_changes.once_keys()
        with run_warnings.holding() as held:
            outcome = solver.solve(data, settings)
            spans.append((outcome.started, outcome.ended))
            data = rounds.next(outcome) if outcome.acceptance.accepted else None
        if data is None:
            outcome.print_scaling_line()
            held.show()
            return outcome, spans
        held.to_run_log(f"solve {len(spans)} of {settings.roll_label}, solved again: ")
        _behaviour_changes.restore_once_keys(once)      # the next solve says it again if it is still so
        # The solution holds a HiGHS model: it goes before the next one is built.
        del outcome


class N1Rounds:
    """The rounds of one sub-solve with N-1 security (:class:`Rounds`)."""

    def __init__(self, data: "FlexData", check: N1Check, label: str, guess: "pl.DataFrame | None") -> None:
        self._data, self._check, self._label = data, check, label
        self._written = np.empty(0, dtype=np.int64) if guess is None else check.rows_of_pairs(guess, FIRST_GUESS_ROWS)
        self._blocks = np.empty(0, dtype=np.int64)
        self._solves = 0
        #: ``(p, o, steps)``: the pairs whose row was at its limit in the last solution, the first guess of a later solve.
        self.at_limit: "pl.DataFrame | None" = None

    def first(self) -> "FlexData":
        size = self._check.size
        write_log_only(f"N-1 security of solve {self._label}: {self._check.lines} lines x {self._check.outages} outages x "
                       f"{self._check.steps} steps, {size} rows (two directions, without the rows that cannot matter); solved with "
                       "the rows that matter, again until no outage is left out (n_1_solve_method)")
        return self._with_rows()

    def next(self, outcome: "SolveOutcome") -> "FlexData | None":
        self._solves += 1
        rows = self._check.count(self._written)
        found = self._check.of(outcome.data, outcome.solution, self._written, self._blocks, every=self._solves >= ADD_EVERY_FROM)
        write_log_only(f"N-1 security of solve {self._label}, solve {self._solves}: {rows} rows, {outcome.ended - outcome.started:.1f} s; "
                       + (f"{found.violated} rows left out are violated, by up to {found.worst:.4g} MW on {found.line} after "
                          f"{found.outage}" if found.violated else "no row left out is violated"))
        if not found.violated:
            self.at_limit = found.at_limit
            self._say_done(largest_overload(outcome.data, outcome.solution), largest_uncovered(outcome.data, outcome.solution), found.unchecked, rows)
            return None
        if self._solves >= MAX_SOLVES:
            raise FlexToolConfigError(
                f"N-1 security of solve {self._label}: still not secure after {self._solves} solves with the violated outages. "
                f"The largest violation is {found.worst:.4g} MW on {found.line} after the outage of {found.outage}.  Set "
                "n_1_solve_method of the solve to all_constraints: one solve with every outage (it needs more time and memory).")
        self._written, self._blocks = np.union1d(self._written, found.to_add), np.union1d(self._blocks, found.blocks_to_add)
        return self._with_rows()

    def _with_rows(self) -> "FlexData":
        # Not dataclasses.replace: it loses the attributes for the outputs that are no fields.
        data = copy.copy(self._data)
        data.n_1_rows, data.n_1_blocks = self._check.rows(self._written), self._check.blocks(self._blocks)
        return data

    def _say_done(self, overload: "tuple[float, str, str] | None", uncovered: "tuple[float, str] | None", unchecked: tuple[str, ...], rows: int) -> None:
        solves = f"{self._solves} solve{'' if self._solves == 1 else 's'} ({rows} of {self._check.size} rows)"
        why = [] if overload is None else ["up to {:.4g} MW above the rating on {} after {}".format(*overload)]
        if uncovered is not None:
            why.append("up to {:.4g} MW not covered by reserve after {}".format(*uncovered))
        found = "not N-1 secure" if why else "not known to be N-1 secure" if unchecked else "N-1 secure"
        if unchecked:
            why.append(f"not checked: {', '.join(unchecked)}")
        print(f"N-1 security of solve {self._label}: {found} after {solves}" + (f": {'; '.join(why)}" if why else ""), flush=True)


def n_1_rounds(data: "FlexData", method: str, label: str, guess: "pl.DataFrame | None") -> "N1Rounds | None":
    """The rounds of the sub-solve *label* with *data*, or None for one solve with all rows: without outages of lines or links, with
    ``n_1_solve_method`` *all_constraints*, and with *automatic* up to :data:`AUTOMATIC_ROWS` rows.  *guess* ``(p, o, steps)``: the
    pairs at their limit in an earlier solve, whose rows the first solve gets; which they are has no effect on the result.

    Always all rows where relaxed integers can build a line in whole units in part: such a line has no power flow after an outage, so nothing could
    say that a row that was left out holds."""
    if method == "all_constraints" or not has_pairs(data):
        return None
    if data.relax_integrality and decides_lines(data):
        write_log_only(f"N-1 security of solve {label}: one solve with every outage, because relaxed integers can build a line in part, which has no "
                       "flows after an outage to check")
        return None
    check = N1Check(data)
    if check.size == 0 or (method == "automatic" and check.size <= AUTOMATIC_ROWS):
        return None
    return N1Rounds(data, check, label, guess)


def refuse_with_benders(data: Any, method: str, solve_name: str) -> None:
    """Raise for *violated_constraints* in a Benders solve with N-1 security: its master and regions have all rows."""
    if method == "violated_constraints" and has_feature(data):
        raise FlexToolConfigError(
            f"solve '{solve_name}': n_1_solve_method violated_constraints cannot be used with decomposition benders.  Use automatic or "
            "all_constraints (with benders both solve with every outage), or solve without benders.")
