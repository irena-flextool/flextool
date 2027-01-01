"""The driver of a problem that is solved without a part of its rows (``engine/solve/_orchestration/_repeated_solves.py``), with a solver and a problem that only say
what they are told to: which solve follows which, and what each gets."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import polars as pl
import pytest

from flextool.engine.solve._acceptance import Acceptance
from flextool.engine.solve._orchestration import _repeated_solves
from flextool.engine.solve._orchestration._lp_solver import CostBound, SolveOutcome, SolveSettings
from flextool.engine.solve._orchestration._repeated_solves import Broken, Ending, solve_until_done
from flextool.engine.solve._subprocess_solve import SolveOutcomeError

OPTIMAL = Acceptance(True, False, "optimal", None, model_status="kOptimal")
AT_LIMIT = Acceptance(True, True, "Stopped at its time limit.", None, model_status="kTimeLimit", limit_stopped=True)
FIRST = Acceptance(True, True, "first", None, model_status="kSolutionLimit", limit_stopped=True)
REJECTED = Acceptance(False, False, "no solution", None, model_status="kInfeasible")


class _Solution:
    """The cost and one integer variable, with the value *y* in its only column."""

    obj_offset = 0.0

    def __init__(self, cost: float, y: float) -> None:
        self.obj, self.y = cost, y
        self._vars = {"v_on": SimpleNamespace(integer=True, frame=pl.DataFrame({"p": ["a"]}))}

    def value(self, _name: str) -> pl.DataFrame:
        return pl.DataFrame({"p": ["a"], "value": [self.y]})


def _outcome(cost: float = 0.0, y: float = 0.0, *, acceptance: Acceptance = OPTIMAL, lowest: "float | None" = None, **kind: bool) -> SolveOutcome:
    bound = None if lowest is None else CostBound(lowest, 0.01)
    return SolveOutcome(None, _Solution(cost, y), acceptance, False, {}, None, 0.0, 1.0, bound=bound, **kind)


class _Told:
    """Both the solver, with its *outcomes*, and the problem, whose solutions break *broken* rows each."""

    title, label = "a problem", "s"

    def __init__(self, outcomes: list[SolveOutcome], broken: list[int], *, keep: tuple[str, ...] = ()) -> None:
        self.outcomes, self.broken, self.keep_integers = iter(outcomes), iter(broken), keep
        self.asked: list[dict] = []
        self.ending: "Ending | None" = None
        self.held: list[float] = []

    def solve(self, _data, settings: SolveSettings) -> SolveOutcome:
        ask = {"relax": settings.relax_integers, "keep": settings.keep_integers, "first": settings.first_solution,
               **{name: None if values is None else values["v_on"]["value"][0] for name, values in (("fixed", settings.fixed_integers), ("start", settings.start))}}
        self.asked.append({name: value for name, value in ask.items() if value not in (None, False, ())})
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def data(self) -> None:
        return None

    def size(self) -> str:
        return "0 rows"

    def add_broken(self, _outcome) -> Broken:
        return Broken(next(self.broken), "")

    def holds(self, outcome: SolveOutcome) -> bool:
        self.held.append(outcome.solution.obj)
        return True

    def end(self, _outcome, ending: Ending) -> None:
        self.ending = ending

    def not_done(self, solves: int, stopped: str = "") -> Exception:
        return RuntimeError(f"not done after {solves}: {stopped}")

    def run(self) -> tuple[SolveOutcome, int]:
        settings = SolveSettings(solve_name="s", base_name="s", roll_label="s", solver=None, scaling=None, objective_scale=1.0, reuse=False, save_memory=False)
        outcome, spans, in_full, _for_prices = solve_until_done(self, self, settings)
        assert len(spans) == len(self.asked) and next(self.outcomes, None) is None and next(self.broken, None) is None
        return outcome, in_full


def test_a_solution_with_fixed_integers_is_the_end_within_the_gap() -> None:
    """100.9 is 0.99 % above 99.9, at most 1 % is asked."""
    told = _Told([_outcome(90.0, 0.5, relaxed=True), _outcome(100.0, 1.0, lowest=99.9), _outcome(100.9, 1.0, fixed=True)], [0, 2, 0])
    outcome, in_full = told.run()
    assert told.asked == [{"relax": True}, {}, {"fixed": 1.0}]
    assert (outcome.solution.obj, in_full) == (100.9, 1)
    assert told.ending == Ending(3, ("1 without integers", "1 with fixed integers"), "at most 0.991% above the lowest cost")


def _with_integer(outcome: SolveOutcome, cost: float, **kind: bool) -> SolveOutcome:
    """The outcome of the LP with the integers fixed, with its integer solution of this cost beside it."""
    return dataclasses.replace(outcome, prices=OPTIMAL, integer=_outcome(cost, 1.0, acceptance=outcome.acceptance, **kind))


def test_the_prices_can_take_another_solve() -> None:
    """The integer solution breaks no row, the LP with its integers fixed breaks one: with that row it is the end, for it costs no more than the integer solution."""
    told = _Told([_outcome(90.0, 0.5, relaxed=True), _with_integer(_outcome(100.0, 1.0, lowest=99.9), 100.0), _outcome(100.0, 1.0, fixed=True)], [0, 1, 0])
    outcome, in_full = told.run()
    assert told.asked == [{"relax": True}, {}, {"fixed": 1.0}] and told.held == [100.0]
    assert (outcome.fixed, in_full) == (True, 1)


@pytest.mark.parametrize("stopped", [False, True], ids=["proved", "at_a_limit"])
@pytest.mark.parametrize("then", ["no_solution", "breaks_rows_for_ever"])
def test_an_integer_solution_that_breaks_nothing_is_never_lost(coded_log, stopped, then) -> None:
    """Where the solves for its prices do not get to an end, it is the result, as it was before there were prices, and there is no other search."""
    full = _with_integer(_outcome(99.99, 1.0, lowest=99.9 if not stopped else 50.0, acceptance=AT_LIMIT if stopped else OPTIMAL), 100.0)
    if then == "no_solution":
        after, broken = [_outcome(0.0, 1.0, fixed=True, acceptance=REJECTED)], []
    else:
        after = [_outcome(99.99, 1.0, fixed=True)] * (30 if stopped else 10)
        broken = [1] * len(after)
    told = _Told([_outcome(90.0, 0.5, relaxed=True), full, *after], [0, 1, *broken])
    outcome, in_full = told.run()
    assert (outcome.solution.obj, outcome.prices, outcome.fixed, in_full) == (100.0, None, False, 1)
    assert outcome.acceptance == (AT_LIMIT if stopped else OPTIMAL)
    assert "W-0670" in coded_log()


def test_beyond_the_gap_the_next_solve_starts_from_the_best() -> None:
    """105 is 4.8 % above 100, 103 is 2.9 %: the third solve starts from the integers of the second."""
    told = _Told([_outcome(90.0, 0.5, relaxed=True),
                  _outcome(100.0, 1.0, lowest=100.0), _outcome(105.0, 1.0, fixed=True),
                  _outcome(100.5, 2.0, lowest=100.0), _outcome(103.0, 2.0, fixed=True),
                  _outcome(102.0, 3.0, lowest=101.5)], [0, 1, 0, 1, 0, 0])
    outcome, in_full = told.run()
    assert told.asked[3:] == [{"start": 1.0}, {"fixed": 2.0}, {"start": 2.0}]
    assert (outcome.solution.obj, in_full, told.ending.above) == (102.0, 3, "")


def test_first_solutions_where_some_integers_have_to_stay() -> None:
    """The others are left out, also when those that stay are fixed.  Nothing of it is a start or a bound for the problem itself."""
    first = {"relax": True, "keep": ("v_on",), "first": True}
    told = _Told([_outcome(150.0, 1.0, acceptance=FIRST, first=True, relaxed=True), _outcome(151.0, 1.0, fixed=True, relaxed=True),
                  _outcome(140.0, 2.0, relaxed=True, lowest=139.9), _outcome(120.0, 3.0, lowest=119.9), _outcome(120.5, 3.0, fixed=True)], [3, 0, 0, 1, 0], keep=("v_on",))
    outcome, in_full = told.run()
    assert told.asked == [first, {"relax": True, "keep": ("v_on",), "fixed": 1.0}, first, {}, {"fixed": 3.0}]
    assert (outcome.solution.obj, in_full, told.ending.cheap) == (120.5, 1, ("2 to the first solution", "2 with fixed integers"))


def test_first_solutions_have_an_end() -> None:
    """Five times, or once where the first solution takes all the time that the user allows."""
    pair = [_outcome(150.0, 1.0, acceptance=FIRST, first=True), _outcome(151.0, 1.0, fixed=True)]
    told = _Told([*pair * 5, _outcome(120.0, 3.0)], [1, 0] * 5 + [0], keep=("v_on",))
    assert told.run()[1] == 1 and [ask.get("first", False) for ask in told.asked] == [True, False] * 5 + [False]
    slow = _outcome(150.0, 1.0, acceptance=AT_LIMIT, first=True)
    told = _Told([slow, pair[1], _outcome(120.0, 3.0)], [1, 0, 0], keep=("v_on",))
    outcome, _in_full = told.run()
    assert outcome.solution.obj == 120.0 and not outcome.acceptance.limit_stopped


def test_a_limit_of_the_user_ends_it_after_the_integers_are_fixed() -> None:
    """The problem stopped at its time limit 10 % above the bound: no other solve of it, and the warning says all of it."""
    told = _Told([_outcome(90.0, 0.5, relaxed=True), _outcome(100.0, 1.0, acceptance=AT_LIMIT, lowest=90.0), _outcome(101.0, 1.0, fixed=True)], [0, 4, 0])
    outcome, _in_full = told.run()
    assert outcome.solution.obj == 101.0 and outcome.acceptance.limit_stopped
    assert outcome.acceptance.message == ("Stopped at its time limit.  It broke 4 rows that were left out: its integers were kept and the rest was solved again, at most "
                                          "10.891% above the lowest cost.")


def test_what_the_solver_calls_optimal_is_compared_with_what_it_proved() -> None:
    """100 is 10 % above the 90 that the solver proved, and 1 % was asked: the solution stays, with a warning and the status of the solver.  So is 100 after a solve that
    proved 90, where an earlier one had proved 99.5: that one counts."""
    told = _Told([_outcome(80.0, 0.5, relaxed=True), _outcome(100.0, 1.0, lowest=90.0)], [0, 0])
    found = told.run()[0].acceptance
    assert (found.accepted, found.limit_stopped, found.model_status) == (True, True, "kOptimal")
    assert found.message == ("a problem: the solver says optimal, but the solution is at most 10.000% above the lowest cost and not within the gap that was asked for (1.000%).")
    told = _Told([_outcome(80.0, 0.5, relaxed=True), _outcome(99.5, 1.0, lowest=99.5), _outcome(110.0, 1.0, fixed=True), _outcome(100.0, 2.0, lowest=90.0)], [0, 1, 0, 0])
    assert told.run()[0].acceptance is OPTIMAL and told.ending.above == ""


NOTHING = Acceptance(False, False, "Hit the time limit without a solution", None, model_status="kTimeLimit")
#: The problem broke a row at 100; with its integers fixed 110 breaks none.
KNOWN = [_outcome(90.0, 0.5, relaxed=True), _outcome(100.0, 1.0, lowest=100.0), _outcome(110.0, 1.0, fixed=True)]


@pytest.mark.parametrize("later, broken, status", [
    ([_outcome(0.0, acceptance=NOTHING)], [], "kTimeLimit"),
    ([SolveOutcomeError("no result file")], [], None),
    ([_outcome(120.0, 2.0, acceptance=AT_LIMIT, lowest=100.0)], [0], "kTimeLimit"),
    ([_outcome(105.0, 2.0, acceptance=AT_LIMIT, lowest=100.0), _outcome(115.0, 2.0, fixed=True)], [3, 0], "kTimeLimit"),
    ([_outcome(105.0, 2.0, acceptance=AT_LIMIT, lowest=100.0), _outcome(acceptance=REJECTED, fixed=True)], [3], "kTimeLimit"),
], ids=["no_solution", "no_result", "a_worse_one", "a_worse_one_after_fixing", "none_after_fixing"])
def test_the_best_solution_is_kept_when_a_later_solve_stops_at_a_limit(monkeypatch, later, broken, status) -> None:
    """The third solve is stopped; the 110 of before, 9.1 % above the bound, is solved again and is the result, with a warning.  No more solves with free integers."""
    told = _Told([*KNOWN, *later, _outcome(110.0, 1.0, fixed=True)], [0, 1, 0, *broken, 0])
    outcome, in_full = told.run()
    assert (outcome.solution.obj, outcome.solution.y, in_full) == (110.0, 1.0, 2) and told.asked[-1] == {"fixed": 1.0}
    found = outcome.acceptance
    assert (found.accepted, found.near_optimal, found.limit_stopped, found.model_status) == (True, True, True, status)
    assert found.message.endswith(".  The result is from an earlier solve: the best solution that breaks no row that was left out, at most 9.091% above the lowest cost.")
    assert told.ending.above == "at most 9.091% above the lowest cost"
    # A user who wants nothing but what is proven gets the error of the solver.
    monkeypatch.setenv("FLEXTOOL_ACCEPT_NEAR_OPTIMAL", "0")
    if later[0] is not None and not isinstance(later[0], Exception) and later[0].acceptance is NOTHING:
        assert _Told([*KNOWN, *later], [0, 1, 0]).run()[0].acceptance is NOTHING
    elif isinstance(later[0], Exception):
        with pytest.raises(SolveOutcomeError, match="no result file"):
            _Told([*KNOWN, *later], [0, 1, 0]).run()


def test_a_bound_that_a_stopped_solve_proved_can_be_enough() -> None:
    """The stopped solve proved 109.5: 110 is within the 1 % that was asked, so there is nothing to warn of."""
    told = _Told([*KNOWN, _outcome(120.0, 2.0, acceptance=AT_LIMIT, lowest=109.5), _outcome(110.0, 1.0, fixed=True)], [0, 1, 0, 0, 0])
    assert told.run()[0].acceptance is OPTIMAL and told.ending.above == "at most 0.455% above the lowest cost"


def test_an_earlier_solution_within_a_later_bound_is_the_end() -> None:
    """111.5 is 1.8 % above the new bound and 110 is 0.5 %: the solution of before, without another solve with free integers and without a warning."""
    told = _Told([*KNOWN, _outcome(109.5, 2.0, lowest=109.5), _outcome(111.5, 2.0, fixed=True), _outcome(110.0, 1.0, fixed=True)], [0, 1, 0, 1, 0, 0])
    outcome, in_full = told.run()
    assert (outcome.solution.obj, in_full, outcome.acceptance) == (110.0, 2, OPTIMAL)


@pytest.mark.parametrize("fixed, broken", [([_outcome(acceptance=REJECTED, fixed=True)], []), ([_outcome(101.0, 1.0, fixed=True)] * 30, [1] * 30)], ids=["no_solution", "always_broken"])
def test_a_limit_without_a_solution_that_breaks_no_row_is_an_error(fixed, broken) -> None:
    """One solve with free integers, however often it would have to be solved again."""
    told = _Told([_outcome(90.0, 0.5, relaxed=True), _outcome(100.0, 1.0, acceptance=AT_LIMIT, lowest=90.0), *fixed], [0, 4, *broken])
    with pytest.raises(RuntimeError, match=f"not done after {2 + len(fixed)}: Stopped at its time limit"):
        told.run()
    assert sum(ask == {} for ask in told.asked) == 1


def test_after_the_last_solve_the_best_solution_is_the_result(monkeypatch) -> None:
    """Three solves are allowed, each breaks a row: the best of what was solved with their integers fixed, 110."""
    monkeypatch.setattr(_repeated_solves, "MAX_SOLVES", 3)
    more = [_outcome(100.0, 2.0, lowest=100.0), _outcome(115.0, 2.0, fixed=True), _outcome(100.0, 3.0, lowest=100.0)]
    told = _Told([*KNOWN, *more, _outcome(110.0, 1.0, fixed=True)], [0, 1, 0, 1, 0, 1, 0])
    outcome, in_full = told.run()
    assert (outcome.solution.obj, in_full, outcome.acceptance.limit_stopped) == (110.0, 3, True)
    assert outcome.acceptance.message.startswith("a problem: each of 3 solves with free integers broke rows that were left out.  The result is from an earlier solve")
    monkeypatch.setenv("FLEXTOOL_ACCEPT_NEAR_OPTIMAL", "0")
    with pytest.raises(RuntimeError, match="not done after 6"):
        _Told([*KNOWN, *more], [0, 1, 0, 1, 0, 1]).run()


def test_cheap_solves_can_fail_and_the_problem_itself_cannot() -> None:
    told = _Told([_outcome(acceptance=REJECTED, relaxed=True), _outcome(100.0, 1.0), _outcome(acceptance=REJECTED, fixed=True), _outcome(acceptance=REJECTED)], [1])
    outcome, _in_full = told.run()
    assert told.asked == [{"relax": True}, {}, {"fixed": 1.0}, {}]
    assert outcome.acceptance is REJECTED and not outcome.partial and told.ending is None


@pytest.mark.parametrize("lowest, highest, cost, gap", [(99.0, 100.0, 110.0, 0.1), (-101.0, -100.0, -100.0, 0.01), (0.0, 0.0, 5.0, 1.0)])
def test_the_gap_is_relative_to_the_cost(lowest, highest, cost, gap) -> None:
    """As HiGHS counts it: (cost - bound) / |cost|, also of a cost below 0."""
    bound = CostBound(lowest, 0.01)
    assert bound.gap_of(cost) == pytest.approx(gap) and bound.within(highest) and not bound.within(highest + 0.001)
    # Or a difference of 6.
    assert CostBound(lowest, 0.01, 6.0).within(lowest + 6.0) and not CostBound(lowest, 0.01, 6.0).within(lowest + 6.1)
