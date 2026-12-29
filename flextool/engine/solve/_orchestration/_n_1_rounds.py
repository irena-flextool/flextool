"""Solve a sub-solve several times, each time with more N-1 rows, until its solution holds for every outage.

:func:`solve_until_done` repeats a solve: it knows nothing of N-1, only that a :class:`Rounds` asks for the first solve and,
from the outcome of each, for the next or for none when it is done.  :class:`N1Rounds` is the one for N-1 security
(``solve.n_1_solve_method``): it starts with the rows of a first guess or none, and :mod:`flextool.engine.model._n_1_check` finds the rows
that the last solution breaks.

Every round is a relaxation of the LP with all rows, so its cost is a lower bound; the last solution breaks no row that was left out, so it
is a solution of that LP too, at the same cost.  Rows are never taken away, so the rounds end.

A model with integers has the same end, up to its gap (``solver_mip_gap``), but each solve of it is dear and one more row can move its solution, so nearly
all rows are found by cheaper solves:

1. *Before it.*  Without integers, until such a solution breaks no row that is left out: with start-ups in whole units the flows are nearly the same.  Where the
   solve decides on AC lines in whole units they are not: a line built in part is no network.  There HiGHS stops at its first solution with whole numbers, the rows
   that hold for the integers of this are found by 3, and so on until a first solution breaks none (at most :data:`MAX_FIRST` times).
2. *The problem itself.*  If its solution breaks no row that is left out, that is the end.
3. *With the integers fixed* at the last solution, until that breaks no row.  The result is a solution of the problem with all rows.  What 2 proved of the
   lowest cost holds for that problem too, which only has more rows: if the cost is within the gap that was asked for, that is the end.  If not, 2 again, which
   starts from the best of these solutions.

1 only suggests rows, whatever comes of it.  Where 2 stopped at a limit of the user (time, nodes), 3 is the end whatever the gap, with the same warning."""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import polars as pl

from flextool import run_warnings
from flextool.engine import _behaviour_changes
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._common import _has_rows
from flextool.engine.model._n_1_check import CheckResult, N1Check
from flextool.engine.model._n_1_security import has_feature, has_pairs
from flextool.engine.model._n_1_switched import has_feature as decides_lines
from flextool.engine.model._whole_units import deciding
from flextool.engine.output._n_1_report import largest_overload, largest_uncovered
from flextool.engine.solve._orchestration._lp_solver import integer_values
from flextool.run_record import write_log_only

if TYPE_CHECKING:
    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.engine.solve._acceptance import Acceptance
    from flextool.engine.solve._orchestration._lp_solver import CostBound, LpSolver, SolveOutcome, SolveSettings

#: *automatic* solves in rounds when all rows would be more than this.
AUTOMATIC_ROWS = 100_000
#: The same for a problem with integers: every row makes each step of its search longer.
AUTOMATIC_ROWS_INTEGERS = 10_000
#: At most this many rows are written from the first guess.
FIRST_GUESS_ROWS = 100_000
#: From this solve on every violated row is added, not only the worst outage of each line, direction and step.
ADD_EVERY_FROM = 10
#: Of a relative gap, for the comparison with the one asked for: the rounding of the two costs.
ROUNDING = 1e-9
#: The run stops when a sub-solve is not done after this many solves of the problem itself.
MAX_SOLVES = 30
#: At most this many solves in a row without integers, or with fixed ones.
MAX_CHEAP = 10
#: At most this many first solutions before the problem itself is solved.
MAX_FIRST = 5


@dataclass(frozen=True)
class Request:
    """A solve that :class:`Rounds` asks for: its data, and what ``SolveSettings`` says of its integers."""

    data: "FlexData"
    relax_integers: bool = False
    fixed_integers: "dict[str, pl.DataFrame] | None" = None
    start_integers: "dict[str, pl.DataFrame] | None" = None
    first_solution: bool = False


class Rounds(Protocol):
    """What a repeated solve changes between its solves."""

    def first(self) -> Request:
        """The first solve."""

    def next(self, outcome: "SolveOutcome") -> "Request | SolveOutcome":
        """The solve after *outcome*, or the outcome to end with: this one, or a copy with another acceptance.  An outcome that is ``partial`` can be a rejected
        one.  Keeps nothing of the outcome."""


def solve_until_done(solver: "LpSolver", rounds: Rounds, settings: "SolveSettings") -> "tuple[SolveOutcome, list[tuple[float, float]]]":
    """Solve until *rounds* asks for no more or a solution is rejected: the last outcome, and when the solver started and ended in each solve.

    The messages of a solve that is not the last (its coded warnings and the scaling line) go to the run log only.  A solve that
    raises is the last: its messages are shown and the error goes on."""
    run_warnings.flush()        # what was gathered before the first solve
    settings = replace(settings, hold_scaling_line=True)
    request, spans = rounds.first(), []
    while True:
        once = _behaviour_changes.once_keys()
        with run_warnings.holding() as held:
            outcome = solver.solve(request.data, replace(settings, **{f.name: getattr(request, f.name) for f in fields(request) if f.name != "data"}))
            spans.append((outcome.started, outcome.ended))
            following = rounds.next(outcome) if outcome.acceptance.accepted or outcome.partial else outcome
        if not isinstance(following, Request):
            following.print_scaling_line()
            held.show()
            return following, spans
        held.to_run_log(f"solve {len(spans)} of {settings.roll_label}, solved again: ")
        _behaviour_changes.restore_once_keys(once)      # the next solve says it again if it is still so
        # The solution holds a HiGHS model: it goes before the next one is built.
        request = following
        del outcome, following


#: The kinds of solves, and what is said of them.
_RELAXED, _FIRST, _FIXED, _FULL = "without integers", "to the first solution", "with fixed integers", ""
_GOES_ON = "now with free integers"
#: The status of a solve that ended at its first solution.
_STOPPED_AT_FIRST = "kSolutionLimit"


def _with(kind: str) -> str:
    return f" {kind}" if kind else ""


@dataclass(frozen=True)
class _Integers:
    """The integers of a solution with free ones, what its solve proved of the lowest cost, its acceptance where a limit of the user stopped it, and how many
    left-out rows it *broke*."""

    values: "dict[str, pl.DataFrame]"
    bound: "CostBound | None"
    limited: "Acceptance | None"
    broken: int


class N1Rounds:
    """The rounds of one sub-solve with N-1 security (:class:`Rounds`)."""

    def __init__(self, data: "FlexData", check: N1Check, label: str, guess: "pl.DataFrame | None") -> None:
        self._data, self._check, self._label = data, check, label
        self._written = np.empty(0, dtype=np.int64) if guess is None else check.rows_of_pairs(guess, FIRST_GUESS_ROWS)
        self._blocks = np.empty(0, dtype=np.int64)
        #: How many solves of each kind there were.
        self._solves: "Counter[str]" = Counter()
        self._cheap = 0             # how many of the last solves in a row were without integers or with fixed ones
        self._firsts_left = MAX_FIRST if decides_lines(data) else 0
        #: The last solution with free integers.
        self._last: "_Integers | None" = None
        #: ``(cost, integers)`` of the best solution that breaks no row.
        self._best: "tuple[float, dict[str, pl.DataFrame]] | None" = None
        #: ``(p, o, steps)``: the pairs whose row was at its limit in the last solution, the first guess of a later solve.
        self.at_limit: "pl.DataFrame | None" = None

    def first(self) -> Request:
        size = self._check.size
        write_log_only(f"N-1 security of solve {self._label}: {self._check.lines} lines x {self._check.outages} outages x "
                       f"{self._check.steps} steps, {size} rows (two directions, without the rows that cannot matter); solved with "
                       "the rows that matter, again until no outage is left out (n_1_solve_method)")
        return self._free() if self._firsts_left else Request(self._with_rows(), relax_integers=True)

    @property
    def solved_in_full(self) -> int:
        """How many solves were of the problem itself."""
        return self._solves[_FULL]

    def next(self, outcome: "SolveOutcome") -> "Request | SolveOutcome":
        kind = _RELAXED if outcome.relaxed else _FIXED if outcome.fixed else _FIRST if outcome.first else _FULL
        self._solves[kind] += 1
        which, rows = f"solve {self._solves.total()}{_with(kind)}", self._check.count(self._written)
        if not outcome.acceptance.accepted:
            said = f"{which}: {rows} rows, no solution in {outcome.ended - outcome.started:.1f} s ({outcome.acceptance.message}); {_GOES_ON}"
            if kind == _FIXED:
                self._log(said)
            else:
                print(f"N-1 security of solve {self._label}, {said}", flush=True)
            self._firsts_left = 0
            return self._free()
        found = self._check.of(outcome.data, outcome.solution, self._written, self._blocks, every=kind == _FULL and self._solves.total() >= ADD_EVERY_FROM)
        said = (f"{which}: {rows} rows, {outcome.ended - outcome.started:.1f} s; "
                + (f"{found.violated} rows left out are violated, by up to {found.worst:.4g} MW on {found.line} after "
                   f"{found.outage}" if found.violated else "no row left out is violated"))
        self._written, self._blocks = np.union1d(self._written, found.to_add), np.union1d(self._blocks, found.blocks_to_add)
        if kind == _RELAXED:
            return self._after_relaxed(found, said)
        if kind == _FIXED:
            return self._after_fixed(outcome, found, said, rows)
        self._log(said)
        if kind == _FULL and not found.violated:
            return self._end(outcome, found, rows)
        if self.solved_in_full >= MAX_SOLVES:
            raise FlexToolConfigError(
                f"N-1 security of solve {self._label}: still not secure after {self._solves.total()} solves with the violated outages. "
                f"The largest violation is {found.worst:.4g} MW on {found.line} after the outage of {found.outage}.  Set "
                "n_1_solve_method of the solve to all_constraints: one solve with every outage (it needs more time and memory).")
        return self._after_free(outcome, found, kind)

    def _after_free(self, outcome: "SolveOutcome", found: CheckResult, kind: str) -> Request:
        """After the problem itself, of which the solution breaks a row, or after a first solution."""
        values = integer_values(outcome.solution)
        if not values:          # an LP
            return Request(self._with_rows())
        self._last = _Integers(values, outcome.bound, outcome.acceptance if kind == _FULL and outcome.acceptance.limit_stopped else None, found.violated)
        self._cheap = 0
        if kind == _FIRST and outcome.acceptance.model_status != _STOPPED_AT_FIRST:
            self._firsts_left = 0       # it took all the time that the user allows, say: so would the next
        if found.violated:
            return Request(self._with_rows(), fixed_integers=values)
        self._firsts_left = 0
        self._keep(outcome)
        return self._free()

    def _after_relaxed(self, found: CheckResult, said: str) -> Request:
        self._cheap += 1
        if found.violated and self._cheap < MAX_CHEAP:
            self._log(said)
            return Request(self._with_rows(), relax_integers=True)
        self._log(f"{said}; {_GOES_ON}")
        return self._free()

    def _after_fixed(self, outcome: "SolveOutcome", found: CheckResult, said: str, rows: int) -> "Request | SolveOutcome":
        self._cheap += 1
        if found.violated:
            again = self._cheap < MAX_CHEAP
            self._log(said if again else f"{said}; {_GOES_ON}")
            return Request(self._with_rows(), fixed_integers=self._last.values) if again else self._free()
        self._keep(outcome)
        bound, above = self._last.bound, ""
        if bound is not None:
            gap = bound.gap_of(outcome.solution)
            above = f"at most {gap:.3%} above the lowest cost"
            said = f"{said}; {above}"
            if self._last.limited is None and gap <= bound.asked + ROUNDING:
                self._log(said)
                return self._end(outcome, found, rows, above)
        if self._last.limited is not None:
            self._log(said)
            message = f"{self._last.limited.message}  It broke {self._last.broken} N-1 rows that were left out: its integers were kept and the rest was solved again"
            return replace(self._end(outcome, found, rows, above),
                           acceptance=replace(self._last.limited, message=message + (f", {above}." if above else ".")))
        self._log(f"{said}; {_GOES_ON}")
        return self._free()

    def _keep(self, outcome: "SolveOutcome") -> None:
        """The solution breaks no row: the integers to start from, if none before it cost less."""
        if self._best is None or outcome.solution.obj < self._best[0]:
            self._best = outcome.solution.obj, self._last.values

    def _log(self, said: str) -> None:
        write_log_only(f"N-1 security of solve {self._label}, {said}")

    def _free(self) -> Request:
        """The next solve with free integers: to the first solution, or the problem itself."""
        if self._firsts_left > 0:
            self._firsts_left -= 1
            return Request(self._with_rows(), first_solution=True)
        return Request(self._with_rows(), start_integers=None if self._best is None else self._best[1])

    def _end(self, outcome: "SolveOutcome", found: CheckResult, rows: int, above: str = "") -> "SolveOutcome":
        self.at_limit = found.at_limit
        self._say_done(largest_overload(outcome.data, outcome.solution), largest_uncovered(outcome.data, outcome.solution), found.unchecked, rows, above)
        return outcome

    def _with_rows(self) -> "FlexData":
        # Not dataclasses.replace: it loses the attributes for the outputs that are no fields.
        data = copy.copy(self._data)
        data.n_1_rows, data.n_1_blocks = self._check.rows(self._written), self._check.blocks(self._blocks)
        return data

    def _say_done(self, overload: "tuple[float, str, str] | None", uncovered: "tuple[float, str] | None", unchecked: tuple[str, ...], rows: int, above: str) -> None:
        total = self._solves.total()
        parts = [f"{n}{_with(kind)}" for kind, n in self._solves.items() if kind != _FULL] + [f"{rows} of {self._check.size} rows"] + ([above] if above else [])
        solves = f"{total} solve{'' if total == 1 else 's'} ({', '.join(parts)})"
        why = [] if overload is None else ["up to {:.4g} MW above the rating on {} after {}".format(*overload)]
        if uncovered is not None:
            why.append("up to {:.4g} MW not covered by reserve after {}".format(*uncovered))
        found = "not N-1 secure" if why else "not known to be N-1 secure" if unchecked else "N-1 secure"
        if unchecked:
            why.append(f"not checked: {', '.join(unchecked)}")
        print(f"N-1 security of solve {self._label}: {found} after {solves}" + (f": {'; '.join(why)}" if why else ""), flush=True)


def n_1_rounds(data: "FlexData", method: str, label: str, guess: "pl.DataFrame | None") -> "N1Rounds | None":
    """The rounds of the sub-solve *label* with *data*, or None for one solve with all rows: without outages of lines or links, with
    ``n_1_solve_method`` *all_constraints*, and with *automatic* up to :data:`AUTOMATIC_ROWS` rows (:data:`AUTOMATIC_ROWS_INTEGERS` with integers).  *guess* ``(p, o, steps)``: the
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
    if check.size == 0 or (method == "automatic" and check.size <= (AUTOMATIC_ROWS_INTEGERS if _has_integers(data) else AUTOMATIC_ROWS)):
        return None
    return N1Rounds(data, check, label, guess)


def _has_integers(data: "FlexData") -> bool:
    """Whether the solve has start-ups, capacity or connections with integers.  Those that only the reserve of a failure has come with start-ups."""
    return not data.relax_integrality and (_has_rows(data.process_online_integer) or _has_rows(data.process_exact) or bool(deciding(data)))


def refuse_with_benders(data: Any, method: str, solve_name: str) -> None:
    """Raise for *violated_constraints* in a Benders solve with N-1 security: its master and regions have all rows."""
    if method == "violated_constraints" and has_feature(data):
        raise FlexToolConfigError(
            f"solve '{solve_name}': n_1_solve_method violated_constraints cannot be used with decomposition benders.  Use automatic or "
            "all_constraints (with benders both solve with every outage), or solve without benders.")
