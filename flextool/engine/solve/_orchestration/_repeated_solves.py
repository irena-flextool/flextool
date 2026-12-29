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
   gets the best of the solutions of 3 to start from, and the bound.

1 only suggests rows, whatever comes of it.  Where 2 stopped at a limit of the user (time, nodes), 3 is the end whatever the gap, with the same warning.

What a caller must keep to: rows are only added, never taken away or changed, and the costs stay as they are.  Else a bound does not hold for the next solve."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

from flextool import run_warnings
from flextool.engine import _behaviour_changes
from flextool.engine.solve._orchestration._lp_solver import integer_values
from flextool.run_record import write_log_only

if TYPE_CHECKING:
    import polars as pl

    from flextool.engine.solve._acceptance import Acceptance
    from flextool.engine.solve._orchestration._lp_solver import CostBound, LpSolver, SolveOutcome, SolveSettings

#: The run stops when a sub-solve is not done after this many solves of the problem itself.
MAX_SOLVES = 30
#: At most this many solves in a row without integers, or with fixed ones.
MAX_CHEAP = 10
#: At most this many first solutions before the problem itself is solved.
MAX_FIRST = 5
#: Of a relative gap, for the comparison with the one asked for: the rounding of the two costs.
ROUNDING = 1e-9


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

    def end(self, outcome: "SolveOutcome", ending: Ending) -> None:
        """The solution breaks nothing: say so."""

    def not_done(self, solves: int) -> Exception:
        """The error after :data:`MAX_SOLVES` solves of the problem, of which the last solution broke rows too."""


def solve_until_done(solver: "LpSolver", problem: Problem, settings: "SolveSettings") -> "tuple[SolveOutcome, list[tuple[float, float]], int]":
    """Solve until nothing is broken or a solution is rejected: the last outcome, when the solver started and ended in each solve, and how many
    solves were of the problem itself.

    The messages of a solve that is not the last (its coded warnings and the scaling line) go to the run log only.  A solve that
    raises is the last: its messages are shown and the error goes on."""
    run_warnings.flush()        # what was gathered before the first solve
    settings = replace(settings, hold_scaling_line=True)
    steps, spans = _Steps(problem), []
    request: "dict[str, Any] | SolveOutcome" = steps.first()
    while True:
        once = _behaviour_changes.once_keys()
        with run_warnings.holding() as held:
            outcome = solver.solve(problem.data(), replace(settings, **request))
            spans.append((outcome.started, outcome.ended))
            request = steps.next(outcome)
        if not isinstance(request, dict):
            request.print_scaling_line()
            held.show()
            return request, spans, steps.in_full
        held.to_run_log(f"solve {len(spans)} of {settings.roll_label}, solved again: ")
        _behaviour_changes.restore_once_keys(once)      # the next solve says it again if it is still so
        # The solution holds a HiGHS model: it goes before the next one is built.
        del outcome


#: The kinds of solves, and what is said of them.
_RELAXED, _FIRST, _FIXED, _FULL = "without integers", "to the first solution", "with fixed integers", ""
_GOES_ON = "now with free integers"
#: The statuses of a solve that ended at its first solution, or sooner than that with the best.
_QUICK = ("kSolutionLimit", "kOptimal")


def _with(kind: str) -> str:
    return f" {kind}" if kind else ""


@dataclass(frozen=True)
class _Integers:
    """The integers of a solution with free ones, whether that was one of the problem itself, what its solve proved of the lowest cost, its acceptance where a limit of the
    user stopped it, and how many left-out rows it *broke*."""

    values: "dict[str, pl.DataFrame]"
    in_full: bool
    bound: "CostBound | None"
    limited: "Acceptance | None"
    broken: int


class _Steps:
    """Which solve comes next: the fields of ``SolveSettings`` that it has of its own.  An empty one is the problem itself."""

    def __init__(self, problem: Problem) -> None:
        self._problem = problem
        #: How many solves of each kind there were.
        self._solves: "Counter[str]" = Counter()
        self._cheap = 0             # how many of the last solves in a row were without integers or with fixed ones
        self._relaxed = {"relax_integers": True, "keep_integers": problem.keep_integers}
        self._firsts_left = MAX_FIRST if problem.keep_integers else 0
        #: The last solution with free integers.
        self._last: "_Integers | None" = None
        #: ``(cost, integers)`` of the best solution of the problem that breaks no row.
        self._best: "tuple[float, dict[str, pl.DataFrame]] | None" = None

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
        if kind == _FULL and not outcome.acceptance.accepted:
            return outcome
        which = f"solve {self._solves.total()}{_with(kind)}: {self._problem.size()}, "
        seconds = f"{outcome.ended - outcome.started:.1f} s"
        if not outcome.acceptance.accepted:
            said = f"{which}no solution in {seconds} ({outcome.acceptance.message}); {_GOES_ON}"
            if kind == _FIXED:
                self._log(said)
            else:
                print(f"{self._problem.title}, {said}", flush=True)
            self._firsts_left = 0
            return self._free()
        broken = self._problem.add_broken(outcome)
        said = f"{which}{seconds}; {broken.said}"
        if kind == _RELAXED:
            return self._after_relaxed(broken, said)
        if kind == _FIXED:
            return self._after_fixed(outcome, broken, said)
        self._log(said)
        if kind == _FULL and not broken.count:
            return self._end(outcome)
        if self.in_full >= MAX_SOLVES:
            raise self._problem.not_done(self._solves.total())
        return self._after_free(outcome, broken, kind)

    def _after_free(self, outcome: "SolveOutcome", broken: Broken, kind: str) -> dict[str, Any]:
        """After the problem itself, of which the solution breaks a row, or after a first solution."""
        values = integer_values(outcome.solution)
        if not values:          # no integers at all
            return {}
        self._last = _Integers(values, kind == _FULL, outcome.bound, outcome.acceptance if kind == _FULL and outcome.acceptance.limit_stopped else None, broken.count)
        self._cheap = 0
        if kind == _FIRST and (not broken.count or outcome.acceptance.model_status not in _QUICK):
            self._firsts_left = 0       # it took all the time that the user allows, say: so would the next
        return self._fixed() if broken.count else self._free()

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
            again = self._cheap < MAX_CHEAP
            self._log(said if again else f"{said}; {_GOES_ON}")
            return self._fixed() if again else self._free()
        if not self._last.in_full:
            self._log(f"{said}; {_GOES_ON}")
            return self._free()
        if self._best is None or outcome.solution.obj < self._best[0]:
            self._best = outcome.solution.obj, self._last.values
        bound, above, near = self._last.bound, "", False
        if bound is not None:
            gap = bound.gap_of(outcome.solution)
            above, near = f"at most {gap:.3%} above the lowest cost", gap <= bound.asked + ROUNDING
            said = f"{said}; {above}"
        if self._last.limited is not None:
            self._log(said)
            message = f"{self._last.limited.message}  It broke {self._last.broken} rows that were left out: its integers were kept and the rest was solved again"
            return replace(self._end(outcome, above), acceptance=replace(self._last.limited, message=message + (f", {above}." if above else ".")))
        if near:
            self._log(said)
            return self._end(outcome, above)
        self._log(f"{said}; {_GOES_ON}")
        return self._free()

    def _fixed(self) -> dict[str, Any]:
        """The next solve has the integers of the last solution; those that this was solved without stay out."""
        return {**({} if self._last.in_full else self._relaxed), "fixed_integers": self._last.values}

    def _free(self) -> dict[str, Any]:
        """The next solve with free integers: to the first solution, or the problem itself."""
        if self._firsts_left > 0:
            self._firsts_left -= 1
            return {**self._relaxed, "first_solution": True}
        bound = self._last.bound if self._last is not None and self._last.in_full else None
        return {"start": None if self._best is None else self._best[1], "lower_bound": None if bound is None else bound.lowest}

    def _end(self, outcome: "SolveOutcome", above: str = "") -> "SolveOutcome":
        self._problem.end(outcome, Ending(self._solves.total(), tuple(f"{n}{_with(kind)}" for kind, n in self._solves.items() if kind != _FULL), above))
        return outcome

    def _log(self, said: str) -> None:
        write_log_only(f"{self._problem.title}, {said}")


__all__ = ["Broken", "Ending", "Problem", "solve_until_done"]
