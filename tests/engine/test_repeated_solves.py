"""The driver of a problem that is solved without a part of its rows (``engine/solve/_orchestration/_repeated_solves.py``), with a solver and a problem that only say
what they are told to: which solve follows which, and what each gets."""
from __future__ import annotations

from types import SimpleNamespace

import polars as pl
import pytest

from flextool.engine.solve._acceptance import Acceptance
from flextool.engine.solve._orchestration._lp_solver import CostBound, SolveOutcome, SolveSettings
from flextool.engine.solve._orchestration._repeated_solves import Broken, Ending, solve_until_done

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

    def solve(self, _data, settings: SolveSettings) -> SolveOutcome:
        ask = {"relax": settings.relax_integers, "keep": settings.keep_integers, "first": settings.first_solution, "bound": settings.lower_bound,
               **{name: None if values is None else values["v_on"]["value"][0] for name, values in (("fixed", settings.fixed_integers), ("start", settings.start))}}
        self.asked.append({name: value for name, value in ask.items() if value not in (None, False, ())})
        return next(self.outcomes)

    def data(self) -> None:
        return None

    def size(self) -> str:
        return "0 rows"

    def add_broken(self, _outcome) -> Broken:
        return Broken(next(self.broken), "")

    def end(self, _outcome, ending: Ending) -> None:
        self.ending = ending

    def not_done(self, solves: int) -> Exception:
        return RuntimeError(f"not done after {solves}")

    def run(self) -> tuple[SolveOutcome, int]:
        settings = SolveSettings(solve_name="s", base_name="s", roll_label="s", solver=None, scaling=None, objective_scale=1.0, reuse=False, save_memory=False)
        outcome, spans, in_full = solve_until_done(self, self, settings)
        assert len(spans) == len(self.asked) and next(self.outcomes, None) is None and next(self.broken, None) is None
        return outcome, in_full


def test_a_solution_with_fixed_integers_is_the_end_within_the_gap() -> None:
    """100.9 is 0.99 % above 99.9, at most 1 % is asked."""
    told = _Told([_outcome(90.0, 0.5, relaxed=True), _outcome(100.0, 1.0, lowest=99.9), _outcome(100.9, 1.0, fixed=True)], [0, 2, 0])
    outcome, in_full = told.run()
    assert told.asked == [{"relax": True}, {}, {"fixed": 1.0}]
    assert (outcome.solution.obj, in_full) == (100.9, 1)
    assert told.ending == Ending(3, ("1 without integers", "1 with fixed integers"), "at most 0.991% above the lowest cost")


def test_beyond_the_gap_the_next_solve_gets_the_best_start_and_the_bound() -> None:
    """105 is 4.8 % above 100, 103 is 2.9 %: the third solve starts from the integers of the second."""
    told = _Told([_outcome(90.0, 0.5, relaxed=True),
                  _outcome(100.0, 1.0, lowest=100.0), _outcome(105.0, 1.0, fixed=True),
                  _outcome(100.5, 2.0, lowest=100.0), _outcome(103.0, 2.0, fixed=True),
                  _outcome(102.0, 3.0, lowest=101.5)], [0, 1, 0, 1, 0, 0])
    outcome, in_full = told.run()
    assert told.asked[3:] == [{"start": 1.0, "bound": 100.0}, {"fixed": 2.0}, {"start": 2.0, "bound": 100.0}]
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


def test_cheap_solves_can_fail_and_the_problem_itself_cannot() -> None:
    told = _Told([_outcome(acceptance=REJECTED, relaxed=True), _outcome(100.0, 1.0), _outcome(acceptance=REJECTED, fixed=True), _outcome(acceptance=REJECTED)], [1])
    outcome, _in_full = told.run()
    assert told.asked == [{"relax": True}, {}, {"fixed": 1.0}, {}]
    assert outcome.acceptance is REJECTED and not outcome.partial and told.ending is None


@pytest.mark.parametrize("lowest, highest, cost, gap", [(99.0, 100.0, 110.0, 0.1), (-101.0, -100.0, -100.0, 0.01), (0.0, 0.0, 5.0, 1.0)])
def test_the_gap_is_relative_to_the_cost(lowest, highest, cost, gap) -> None:
    """As HiGHS counts it: (cost - bound) / |cost|, also of a cost below 0."""
    bound = CostBound(lowest, 0.01)
    assert bound.highest == pytest.approx(highest) and bound.gap_of(_Solution(cost, 0.0)) == pytest.approx(gap)
