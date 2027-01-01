"""Solve a problem several times without a part of its rows, each time with those that the last solution breaks.

:func:`solve_until_done` is the driver.  It knows the solves and the integers of the problem, not what the rows are: that is the caller's
:class:`Problem`, which has the data, finds and adds what a solution breaks, and says what became of it (N-1 security: :mod:`._n_1_rounds`).

**Without integers** each solve is a relaxation of the problem with all rows, so its cost is a lower bound; the last solution breaks no row that was left
out, so it is a solution of that problem too, at the same cost.

**With integers** the end is the same, up to the gap that the user asked for (``solver_mip_gap``), but each solve of the problem is dear and one more row can move
its solution, so nearly all rows are found by cheaper solves:

1. *Before it.*  Without integers, until such a solution breaks no row that is left out.  Integers without which a solution says little of the rows that
   matter (``Problem.keep_integers``) stay: then HiGHS stops at its first solution with whole numbers for them, the rows that hold for these are found with them fixed, and
   so on until a first solution breaks none (at most :data:`MAX_FIRST` times).
2. *The problem itself.*  If its solution breaks no row that is left out, that is the end.
3. *With the integers fixed* at the last solution, until that breaks no row.  The result is a solution of the problem with all rows.  What 2 proved of the
   lowest cost holds for that problem too, which only has more rows: if the cost is within the gap that was asked for, that is the end.  If not, 2 again, which
   gets the best of the solutions of 3 to start from.

1 only suggests rows, whatever comes of it: no rule of the user on what to accept is for it.

**What is known** stays here, over all solves of the problem itself: the best solution that breaks no row (its integers and its cost) and the highest bound.  Both are in the
units of the model.  The solver never gets the bound, as it would compare it in units of its own, and "within the gap" is said only from the comparison made here; its
status is passed on as it is.  A solution that the solver calls the best, but that is not within the gap of what it proved, ends with a warning.

**A limit of the user** (time, nodes) that stops 2 is the end of the solves with free integers.  Its integers are kept and 3 follows; the result is the best solution that breaks no
row, that of an earlier 3 where this one is worse or there is none, with a warning that has the gap.  Without any the run stops with an error.
An earlier solution is solved again with its integers fixed: two solutions, each with a HiGHS model, would need the memory of two.

**Prices.**  The result of a solve with integers is the solution of a second solve, with the integers fixed (:mod:`._fixed_integers`), and that is the one that is checked.  It can break a
row that was left out where the integer solution breaks none.  Then 3 follows for the prices only: where it does not get to an end, the integer solution is the result, without prices, and
there is no other solve with free integers.

What a caller must keep to: rows are only added, never taken away or changed, and the costs stay as they are.  Else a bound does not hold for the next solve."""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from flextool import run_warnings
from flextool.engine import _behaviour_changes
from flextool.engine.solve._acceptance import Acceptance, near_optimal_enabled
from flextool.engine.solve._orchestration._lp_solver import cost_of, integer_values
from flextool.engine.solve._solver_dispatch import FlexToolSolveOutcomeError
from flextool.engine.solve._subprocess_solve import SolveOutcomeError
from flextool.run_record import write_log_only

if TYPE_CHECKING:
    import polars as pl

    from flextool.engine.solve._orchestration._lp_solver import CostBound, LpSolver, SolveOutcome, SolveSettings

#: The run stops when a sub-solve is not done after this many solves of the problem itself.
MAX_SOLVES = 30
#: At most this many solves in a row without integers, or with fixed ones where solves with free integers can follow.
MAX_CHEAP = 10
#: At most this many first solutions before the problem itself is solved.
MAX_FIRST = 5
#: A solution that the solver calls optimal can be this much further from the bound than the gap that was asked for, without a warning: the solver's own tolerances.
TOLERANCE = 1e-6


@dataclass(frozen=True)
class Broken:
    """The left-out rows that a solution breaks: how many, and a sentence on them for the log."""

    count: int
    said: str


@dataclass(frozen=True)
class Ending:
    """How a problem was solved in the end: the number of solves, those that were not of the problem itself by kind, and what is known of the cost."""

    solves: int
    cheap: tuple[str, ...]
    above: str


class Problem(Protocol):
    """A problem that is solved without a part of its rows."""

    #: What the lines of the log and the console begin with.
    title: str
    #: The names of the integer variables without which a solution does not break nearly the same rows as one with them.
    keep_integers: tuple[str, ...]

    def data(self) -> Any:
        """The data with the rows of now."""

    def size(self) -> str:
        """The number of rows of now, for the log: ``"12 rows"``."""

    def add_broken(self, outcome: "SolveOutcome") -> Broken:
        """Find what the solution breaks and add rows for it, at least one if it breaks any.  Keeps nothing of the outcome."""

    def holds(self, outcome: "SolveOutcome") -> bool:
        """Whether another solution of the problem that the last ``add_broken`` was for breaks no row that it left out.  Adds nothing."""

    def end(self, outcome: "SolveOutcome", ending: Ending) -> None:
        """The solution breaks nothing: say so."""

    def not_done(self, solves: int, stopped: str = "") -> Exception:
        """The error without a solution that breaks no row: after :data:`MAX_SOLVES` solves of the problem, or where a limit *stopped* it (what the solver step
        said of that) and none was found with its integers fixed either."""


def solve_until_done(solver: "LpSolver", problem: Problem, settings: "SolveSettings") -> "tuple[SolveOutcome, list[tuple[float, float]], int, float]":
    """Solve until nothing is broken or a solution is rejected: the last outcome, when the solver started and ended in each solve, how many
    solves were of the problem itself, and how many seconds of all of them were for the prices.

    The messages of a solve that is not the last (its coded warnings and the scaling line) go to the run log only.  A solve that
    raises is the last: its messages are shown and the error goes on."""
    run_warnings.flush()        # what was gathered before the first solve
    settings = replace(settings, hold_scaling_line=True, keep_integer_solution=True)
    steps, spans, for_prices = _Steps(problem, settings.solve_name), [], 0.0
    request: "dict[str, Any] | SolveOutcome" = steps.first()
    while True:
        once = _behaviour_changes.once_keys()
        with run_warnings.holding() as held:
            outcome, begun = None, time.perf_counter()
            try:
                outcome = solver.solve(problem.data(), replace(settings, **request))
            except (SolveOutcomeError, FlexToolSolveOutcomeError) as failed:
                request = steps.without_solution(failed)
                spans.append((begun, time.perf_counter()))
            else:
                spans.append((outcome.started, outcome.ended))
                for_prices += outcome.prices_seconds
                request = steps.next(outcome)
        if not isinstance(request, dict):
            request.print_scaling_line()
            held.show()
            return request, spans, steps.in_full, for_prices
        held.to_run_log(f"solve {len(spans)} of {settings.roll_label}, solved again: ")
        _behaviour_changes.restore_once_keys(once)      # the next solve says it again if it is still so
        # The solution holds a HiGHS model: it goes before the next one is built.
        outcome = None


#: The kinds of solves, and what is said of them.
_RELAXED, _FIRST, _FIXED, _FULL = "without integers", "to the first solution", "with fixed integers", ""
_GOES_ON = "now with free integers"
#: The statuses of a solve that ended at its first solution, or sooner than that with the best.
_QUICK = ("kSolutionLimit", "kOptimal")


def _warning(acceptance: "Acceptance", message: str) -> Acceptance:
    """The acceptance of a solution that is used without a proof, with the solver's status of the solve that *acceptance* is of."""
    return replace(acceptance, accepted=True, near_optimal=True, limit_stopped=True, message=message, scaling_hint=None)


def _with(kind: str) -> str:
    return f" {kind}" if kind else ""


class _Integers(NamedTuple):
    """The integers of a solution with free ones, and whether that was one of the problem itself."""

    values: "dict[str, pl.DataFrame]"
    in_full: bool


class _Best(NamedTuple):
    """A solution of the problem that breaks no row."""

    cost: float
    values: "dict[str, pl.DataFrame]"


class _Steps:
    """Which solve comes next: the fields of ``SolveSettings`` that it has of its own.  An empty one is the problem itself."""

    def __init__(self, problem: Problem, solve_name: str) -> None:
        self._problem, self._solve_name = problem, solve_name
        #: How many solves of each kind there were.
        self._solves: "Counter[str]" = Counter()
        self._cheap = 0             # how many of the last solves in a row were without integers or with fixed ones
        self._relaxed = {"relax_integers": True, "keep_integers": problem.keep_integers}
        self._firsts_left = MAX_FIRST if problem.keep_integers else 0
        #: Of the last solution with free integers, or those of the best where that is the result.
        self._last: "_Integers | None" = None
        self._best: "_Best | None" = None
        #: The highest bound that a solve of the problem itself proved.
        self._bound: "CostBound | None" = None
        #: Why no solve with free integers follows any more, for the warning, with the acceptance that it goes with.
        self._stopped: "tuple[Acceptance, str] | None" = None
        #: An integer solution that would be the end, but for the prices: the solution with its integers fixed breaks a row.  It holds no HiGHS model.
        self._kept: "SolveOutcome | None" = None

    @property
    def in_full(self) -> int:
        """How many solves were of the problem itself."""
        return self._solves[_FULL]

    def first(self) -> dict[str, Any]:
        return self._free() if self._firsts_left else self._relaxed

    def next(self, outcome: "SolveOutcome") -> "dict[str, Any] | SolveOutcome":
        """The next solve, or the outcome to end with: this one, or a copy with another acceptance."""
        kind = (_FIXED if outcome.fixed else _FIRST if outcome.first or outcome.relaxed and self._problem.keep_integers else _RELAXED if outcome.relaxed
                else _FULL)
        self._solves[kind] += 1
        if kind == _FULL and outcome.bound is not None and (self._bound is None or outcome.bound.lowest > self._bound.lowest):
            self._bound = outcome.bound
        which = f"solve {self._solves.total()}{_with(kind)}: {self._problem.size()}, "
        seconds = f"{outcome.ended - outcome.started:.1f} s"
        if not outcome.acceptance.accepted:
            if kind == _FULL and not self._can_fall_back:
                return outcome
            said = f"{which}no solution in {seconds} ({outcome.acceptance.message})"
            if kind == _FULL:
                return self._fall_back(outcome.acceptance, said)
            if kind == _FIXED:
                return self._fixed_failed(said)
            print(f"{self._problem.title}, {said}; {_GOES_ON}", flush=True)
            self._firsts_left = 0
            return self._free()
        broken = self._problem.add_broken(outcome)
        if broken.count and outcome.integer is not None and self._is_an_end(outcome.integer) and self._problem.holds(outcome.integer):
            self._kept = outcome.integer
        said = f"{which}{seconds}; {broken.said}"
        if kind == _RELAXED:
            return self._after_relaxed(broken, said)
        if kind == _FIXED:
            return self._after_fixed(outcome, broken, said)
        self._log(said)
        return self._after_free(outcome, broken, kind)

    def without_solution(self, failed: Exception) -> dict[str, Any]:
        """After a solve of the problem itself of which the solver gave no result at all: the best solution, or the error goes on."""
        if not self._can_fall_back:
            raise failed
        self._solves[_FULL] += 1
        return self._fall_back(Acceptance(True, True, str(failed), None), f"solve {self._solves.total()}: {self._problem.size()}, no solution ({failed})")

    def _after_free(self, outcome: "SolveOutcome", broken: Broken, kind: str) -> "dict[str, Any] | SolveOutcome":
        """After the problem itself or a first solution."""
        limited = kind == _FULL and outcome.acceptance.limit_stopped
        if kind == _FULL and not broken.count:
            if limited and self._best is not None and self._best.cost < cost_of(outcome.solution):
                return self._fall_back(outcome.acceptance, "an earlier solution costs less")
            return self._checked(outcome)
        if not limited and self.in_full >= MAX_SOLVES:
            if not self._can_fall_back:
                raise self._problem.not_done(self._solves.total())
            return self._fall_back(outcome.acceptance, "", f"{self._problem.title}: each of {self.in_full} solves with free integers broke rows that were left out")
        values = integer_values(outcome.solution)
        if not values:          # no integers at all
            return {}
        self._last = _Integers(values, kind == _FULL)
        self._cheap = 0
        if limited:
            self._stopped = outcome.acceptance, (f"{outcome.acceptance.message}  It broke {broken.count} rows that were left out: its integers were kept and the rest was "
                                                 "solved again")
        if kind == _FIRST and (not broken.count or outcome.acceptance.model_status not in _QUICK):
            self._firsts_left = 0       # it took all the time that the user allows, say: so would the next
        return self._fixed() if broken.count else self._free()

    def _is_an_end(self, integer: "SolveOutcome") -> bool:
        """Whether an integer solution that breaks no row ends the solves, and is better than the one that is kept."""
        cost = cost_of(integer.solution)
        if integer.fixed and not (self._last.in_full and (self._stopped is not None or self._bound is not None and self._bound.within(cost))):
            return False
        return self._kept is None or cost < cost_of(self._kept.solution)

    def _end_without_prices(self, said: str) -> "SolveOutcome":
        """The integer solution that is kept is the result."""
        self._log(f"{said}; the integer solution found before is the result, without prices")
        run_warnings.warn_grouped("W-0670", solve=self._solve_name, why="no N-1 secure solution", details=f"{self._problem.title}: {said}")
        kept = self._kept
        if not kept.fixed:
            return self._checked(kept)
        above = "" if self._bound is None else self._above(cost_of(kept.solution))
        ended = self._end(kept, above)
        if self._stopped is None:
            return ended
        acceptance, why = self._stopped
        return replace(ended, acceptance=_warning(acceptance, why + (f", {above}." if above else ".")))

    def _after_relaxed(self, broken: Broken, said: str) -> dict[str, Any]:
        self._cheap += 1
        if broken.count and self._cheap < MAX_CHEAP:
            self._log(said)
            return self._relaxed
        self._log(f"{said}; {_GOES_ON}")
        return self._free()

    def _after_fixed(self, outcome: "SolveOutcome", broken: Broken, said: str) -> "dict[str, Any] | SolveOutcome":
        self._cheap += 1
        if broken.count:
            if self._cheap < (MAX_CHEAP if self._stopped is None else MAX_SOLVES):
                self._log(said)
                return self._fixed()
            return self._fixed_failed(said)
        if not self._last.in_full:
            self._log(f"{said}; {_GOES_ON}")
            return self._free()
        cost = cost_of(outcome.solution)
        if self._best is None or cost < self._best.cost:
            self._best = _Best(cost, self._last.values)
        above = "" if self._bound is None else self._above(cost)
        said = f"{said}; {above}" if above else said
        if self._bound is not None and self._bound.within(cost):
            self._log(said)
            return self._end(outcome, above)
        earlier_is_better = self._last.values is not self._best.values
        if earlier_is_better and (self._stopped is not None or self._bound is not None and self._bound.within(self._best.cost)):
            return self._fall_back(outcome.acceptance if self._stopped is None else self._stopped[0], said)
        if self._kept is not None and self._stopped is None:
            return self._end_without_prices(said)
        if self._stopped is not None:
            self._log(said)
            acceptance, why = self._stopped
            return replace(self._end(outcome, above), acceptance=_warning(acceptance, why + (f", {above}." if above else ".")))
        self._log(f"{said}; {_GOES_ON}")
        return self._free()

    def _checked(self, outcome: "SolveOutcome") -> "SolveOutcome":
        """The end with a solution of the problem itself: that it is within the gap is not taken from the solver."""
        if self._bound is None:
            return self._end(outcome)
        cost = cost_of(outcome.solution)
        above = self._above(cost)
        if outcome.acceptance.limit_stopped:        # the solver's own message says so
            return self._end(outcome, above)
        if self._bound.within(cost) or self._bound.gap_of(cost) <= self._bound.asked + TOLERANCE:
            return self._end(outcome)
        said = f"{self._problem.title}: the solver says optimal, but the solution is {above} and not within the gap that was asked for ({self._bound.asked:.3%})."
        return replace(self._end(outcome, above), acceptance=_warning(outcome.acceptance, said))

    @property
    def _can_fall_back(self) -> bool:
        """Whether a solution is known that can be the result without a proof: a user can refuse such."""
        return self._best is not None and near_optimal_enabled()

    def _fall_back(self, acceptance: "Acceptance", said: str, why: str = "") -> dict[str, Any]:
        """The best solution is the result, as *why* or the message of *acceptance* tells: solve it again, with its integers fixed."""
        why = why or acceptance.message
        self._log(f"{said or why}; now with the integers of the best solution")
        self._stopped = acceptance, f"{why.rstrip('.')}.  The result is from an earlier solve: the best solution that breaks no row that was left out"
        self._last, self._cheap = _Integers(self._best.values, True), 0
        return self._fixed()

    def _fixed_failed(self, said: str) -> "dict[str, Any] | SolveOutcome":
        """No solution that breaks no row with these integers."""
        if self._kept is not None:
            return self._end_without_prices(said)
        if self._stopped is None:
            self._log(f"{said}; {_GOES_ON}")
            return self._free()
        if self._best is not None and self._last.values is not self._best.values:
            return self._fall_back(self._stopped[0], said)
        self._log(said)
        raise self._problem.not_done(self._solves.total(), self._stopped[0].message)

    def _above(self, cost: float) -> str:
        return f"at most {self._bound.gap_of(cost):.3%} above the lowest cost"

    def _fixed(self) -> dict[str, Any]:
        """The next solve has the integers of the last solution; those that this was solved without stay out."""
        return {**({} if self._last.in_full else self._relaxed), "fixed_integers": self._last.values}

    def _free(self) -> dict[str, Any]:
        """The next solve with free integers: to the first solution, or the problem itself."""
        if self._firsts_left > 0:
            self._firsts_left -= 1
            return {**self._relaxed, "first_solution": True}
        return {} if self._best is None else {"start": self._best.values}

    def _end(self, outcome: "SolveOutcome", above: str = "") -> "SolveOutcome":
        self._problem.end(outcome, Ending(self._solves.total(), tuple(f"{n}{_with(kind)}" for kind, n in self._solves.items() if kind != _FULL), above))
        return outcome

    def _log(self, said: str) -> None:
        write_log_only(f"{self._problem.title}, {said}")


__all__ = ["Broken", "Ending", "Problem", "solve_until_done"]
