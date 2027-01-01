"""N-1 security of a model with integers, solved in rounds: cheap solves without the integers, to a first solution or with the integers fixed find
the rows, and the problem itself is solved as few times as possible (``engine/solve/_orchestration/_repeated_solves.py``).

Hand values, CUR per hour.  **V2 with units that are on or off.**  The network of ``test_n_1_rounds.py``: ab and cb 200 MW, ac 50, equal reactances; gA 20,
gB 50 and gC 30 CUR/MWh; 80 MW at B.  gC is one unit of 100 MW, off or at 60 to 100 MW.  A, B and C the outputs.

1. Without integers and rows: A = 80, 1600.  ab out: ac carries A = 80, 30 too much.
2. Without integers, with (ac, ab), A ≤ 50: A = 50, C = 30 with 0.3 to 0.5 units online: 1000 + 900 = 1900.  Every outage is survived.
3. With integers: C = 60 and A = 20: 400 + 1800 = 2200, or C = 0, A = 50, B = 30: 2500.  The first; cb out: ac carries -C = -60, 10 too much.
4. With (ac, cb), C ≤ 50, and gC fixed on: C = 60 and 10 MW of overload paid for, far above the 2200 that no solution can go below.
5. With (ac, cb) and free integers: C = 0: **2500**, secure."""
from __future__ import annotations

import dataclasses
import re

import numpy as np
import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.output._horizon_dump import _duals_valid
from flextool.engine.solve._orchestration import _lp_solver, _n_1_rounds, _repeated_solves
from flextool.engine.solve._orchestration._lp_solver import LpSolver
from flextool.engine.solve._orchestration._repeated_solves import Broken
from flextool.engine.solve._subprocess_solve import SolveOutcomeError
from flextool.run_record import RunRecorder, set_active, set_log_only_sink
from tests.engine._unit_db import b64, make_db, unitsize, utf8
from tests.model._n_1_db import ROLLING, SOLVE, STEPS, dc_model, names

pytestmark = pytest.mark.solver

VIOLATED = ["solve", SOLVE, "n_1_solve_method", b64("violated_constraints")]
UNIT_C = {"existing": 1.0, "virtual_unitsize": 100.0, "startup_method": "integer", "conversion_method": "min_load_efficiency", "min_load": 0.6,
          "efficiency_at_min_load": 1.0, "efficiency": 1.0}


def _model(*extra, unit_c: dict = UNIT_C, gap: float = 0.0, gb: float = 50.0) -> tuple[list, list]:
    lines = {name: (a, b, {"existing": mw, "reactance": 0.1}) for name, a, b, mw in (("ab", "A", "B", 200.0), ("ac", "A", "C", 50.0), ("cb", "C", "B", 200.0))}
    entities, values = dc_model(lines, 80.0, units={"gA": 20.0, "gB": gb, "gC": 30.0})
    values = [v for v in values if not (v[1] == "gC" and v[2] in unit_c)]
    return entities, [*values, *(["unit", "gC", name, b64(value)] for name, value in unit_c.items()), VIOLATED, ["solve", SOLVE, "solver_mip_gap", b64(gap)], *extra]


@pytest.fixture
def solves(monkeypatch) -> list[tuple[str, list, float]]:
    """``(kind, pairs written, cost as solved)`` of each solve of the run."""
    out, real = [], LpSolver.solve

    def solve(self, data, settings):
        outcome = real(self, data, settings)
        pairs = [] if data.n_1_rows is None else sorted(data.n_1_rows.select(pl.col("p", "o").cast(pl.Utf8)).unique().rows())
        kind = "relaxed" if outcome.relaxed else "fixed" if outcome.fixed else "first" if outcome.first else "full"
        out.append((kind, pairs, None if outcome.solution is None else outcome.solution.obj))
        return outcome

    monkeypatch.setattr(LpSolver, "solve", solve)
    return out


def _run(tmp_path_factory, alt: str, model: tuple[list, list]) -> list:
    url, scenario = make_db(tmp_path_factory, alt=alt, entities=model[0], values=model[1], base_chain=["init"])
    return list(run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(alt), keep_solutions=True).values())


def _outputs(step) -> dict[str, float]:
    rows = utf8(step.solution.value("v_flow")).filter(pl.col("t") == STEPS[0])
    return {u: round(rows.filter(pl.col("p") == u)["value"].sum() * unitsize(step, u), 3) for u in ("gA", "gB", "gC")}


def _said(capsys) -> list[str]:
    return [line.split(": ", 1)[1] for line in capsys.readouterr().out.splitlines() if line.startswith("N-1 security of solve ")]


AB, CB = ("ac", "ab"), ("ac", "cb")


@pytest.mark.parametrize("save_memory", [False, pytest.param(True, marks=pytest.mark.release_only)], ids=["in_process", "save_memory"])
def test_the_integer_problem_has_its_own_rounds(tmp_path_factory, monkeypatch, solves, capsys, save_memory) -> None:
    if save_memory:
        monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
    log: list[str] = []
    set_log_only_sink(log.append)
    try:
        [step] = _run(tmp_path_factory, f"integers_v2_{int(save_memory)}", _model())
    finally:
        set_log_only_sink(None)
    assert [(kind, pairs) for kind, pairs, _cost in solves] == [("relaxed", []), ("relaxed", [AB]), ("full", [AB]), ("fixed", [AB, CB]), ("full", [AB, CB])]
    cost = [1600.0 * found / solves[0][2] for *_rest, found in solves]
    assert [cost[0], cost[1], cost[2], cost[4]] == pytest.approx([1600.0, 1900.0, 2200.0, 2500.0], rel=1e-6) and cost[3] > 2500.0
    assert _outputs(step) == {"gA": 50.0, "gB": 30.0, "gC": 0.0}
    assert _said(capsys) == ["N-1 secure after 5 solves (2 without integers, 1 with fixed integers, 8 of 24 rows)"]
    rounds = [line.split(", solve ")[1] for line in log if line.startswith("N-1 security of solve") and ", solve " in line]
    assert [line.split(":")[0] for line in rounds] == ["1 without integers", "2 without integers", "3", "4 with fixed integers", "5"]
    assert "30 MW on ac after ab" in rounds[0] and rounds[1].endswith("no row left out is violated; now with free integers")
    assert "10 MW on ac after cb" in rounds[2] and "above the lowest cost; now with free integers" in rounds[3]
    assert rounds[4].endswith("no row left out is violated")


def test_the_search_beside_a_line_in_whole_units_stops_at_first_solutions(tmp_path_factory, monkeypatch, solves) -> None:
    """V2 and a new line A-B that is too dear to build: 2500.  The solves that look for rows leave out the units online, keep the line in whole units and ask HiGHS for its first solution only,
    which it found; FLEXTOOL_ACCEPT_NEAR_OPTIMAL=0 is a rule for results and does not judge them."""
    from tests.model.test_lines_in_service_reserve import new

    asked, judged, line, judge = [], [], LpSolver._solver_args_line, _lp_solver.classify_acceptance

    def args(self, pb, settings, commercial, own):
        asked.append((settings.first_solution, own.get("mip_max_improving_sols")))
        return line(self, pb, settings, commercial, own)

    def classify(*given, rules_of_user, **more):
        judged.append(rules_of_user)
        return judge(*given, rules_of_user=rules_of_user, **more)

    monkeypatch.setattr(LpSolver, "_solver_args_line", args)
    monkeypatch.setattr(_lp_solver, "classify_acceptance", classify)
    monkeypatch.setenv("FLEXTOOL_ACCEPT_NEAR_OPTIMAL", "0")
    entities, values = _model(*(["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")))
    entities = [*entities, ["connection", "q", None], ["connection__node__node", ["q", "A", "B"], None]]
    values = [*values, *(["connection", "q", name, b64(value)] for name, value in new(100.0, 1e5).items())]
    [step] = _run(tmp_path_factory, "integers_first", (entities, values))
    assert [kind for kind, *_rest in solves] == ["relaxed", "relaxed", "relaxed", "full", "fixed", "full"]
    # To a first solution, which breaks (ac, ab); with its line fixed, which breaks nothing more; to a first solution again, which breaks nothing; then the problem itself.
    # Each of the last three is judged twice: the solve with integers, and the one with them fixed that gives the prices.
    assert (asked, judged) == ([(True, 1), (False, None), (True, 1), (False, None), (False, None), (False, None)], [False] * 3 + [True] * 6)
    assert step.obj / 8760.0 == pytest.approx(2500.0, rel=1e-6)
    assert _outputs(step) == {"gA": 50.0, "gB": 30.0, "gC": 0.0}


def test_each_roll_has_its_own_rounds(tmp_path_factory, solves) -> None:
    """The second roll has the row that was at its limit from the start.  That of cb only kept gC off."""
    steps = _run(tmp_path_factory, "integers_rolls", _model(*ROLLING))
    assert [kind for kind, *_rest in solves] == ["relaxed", "relaxed", "full", "fixed", "full", "relaxed", "full", "fixed", "full"]
    assert solves[5][1] == [AB] and solves[4][2] == pytest.approx(solves[8][2], rel=1e-7) and len(steps) == 2


def test_warm_start_keeps_no_basis_of_a_problem_with_integers(tmp_path_factory, monkeypatch, solves) -> None:
    """--warm-start keeps a basis per set of names, which a problem with integers shares with its relaxation and with the LP that is left when the integers are fixed: none of them saves or loads one."""
    monkeypatch.setenv("FLEXTOOL_WARM_START", "1")
    monkeypatch.setenv("FLEXTOOL_BASIS_CACHE_DIR", str(tmp_path_factory.mktemp("bases")))
    used, load, save = [], LpSolver._load_basis, LpSolver._save_basis
    monkeypatch.setattr(LpSolver, "_load_basis", lambda self, pb, s: used.append(s.relax_integers or s.fixed_integers is not None) or load(self, pb, s))
    monkeypatch.setattr(LpSolver, "_save_basis", lambda self, sol, key, s: used.append(s.relax_integers or s.fixed_integers is not None) or save(self, sol, key, s))
    for turn in range(2):
        [step] = _run(tmp_path_factory, f"integers_warm_{turn}", _model())
        assert _outputs(step)["gB"] == 30.0
    assert used == []
    assert solves[:5] == [(r, p, pytest.approx(c, rel=1e-9)) for r, p, c in solves[5:]]


@pytest.mark.parametrize("how", [pytest.param("rejected", marks=pytest.mark.release_only), "raised"])
def test_a_relaxation_without_a_solution_is_no_end(tmp_path_factory, monkeypatch, solves, capsys, how) -> None:
    """The first phase stops, here at a time limit, with a rejected solution or, of a solver in a process of its own, with none: the integer problem finds all rows itself."""
    if how == "raised":
        monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
        real = LpSolver._solve_once

        def solve_once(self, pb, s, commercial, recheck, **how):
            if s.relax_integers:
                raise SolveOutcomeError("time limit")
            return real(self, pb, s, commercial, recheck, **how)

        monkeypatch.setattr(LpSolver, "_solve_once", solve_once)
    else:
        judge = _lp_solver.classify_acceptance

        def classify(sol, **kwargs):
            found = judge(sol, **kwargs)
            return found if any(v.integer for v in sol._vars.values()) else dataclasses.replace(found, accepted=False, message="time limit")

        monkeypatch.setattr(_lp_solver, "classify_acceptance", classify)
    [step] = _run(tmp_path_factory, f"integers_{how}", _model())
    assert [kind for kind, *_rest in solves].count("relaxed") == 1 and len(solves) > 2
    assert _outputs(step) == {"gA": 50.0, "gB": 30.0, "gC": 0.0}
    first, last = _said(capsys)
    assert first.startswith("0 rows, no solution in ") and first.endswith("(time limit); now with free integers")
    assert last.startswith(f"N-1 secure after {len(solves)} solves (1 without integers, ")


def test_the_first_phase_has_an_end(tmp_path_factory, monkeypatch, solves) -> None:
    monkeypatch.setattr(_repeated_solves, "MAX_CHEAP", 1)
    [step] = _run(tmp_path_factory, "integers_one", _model())
    # What the last relaxation breaks is written all the same.
    assert [(kind, pairs) for kind, pairs, _cost in solves] == [("relaxed", []), ("full", [AB]), ("fixed", [AB, CB]), ("full", [AB, CB])]
    assert _outputs(step)["gB"] == 30.0


@pytest.mark.parametrize("unit_c, limit, in_rounds", [(UNIT_C, 23, True), (UNIT_C, 24, False), ({"existing": 100.0}, 23, False)], ids=["above", "up_to", "no_integers"])
def test_automatic_has_a_lower_limit_with_integers(tmp_path_factory, monkeypatch, solves, unit_c, limit, in_rounds) -> None:
    """3 lines, 2 other outages each, 2 steps, 2 directions: 24 rows."""
    monkeypatch.setattr(_n_1_rounds, "AUTOMATIC_ROWS_INTEGERS", limit)
    entities, values = _model(unit_c=unit_c)
    [step] = _run(tmp_path_factory, f"integers_automatic_{limit}_{len(unit_c)}", (entities, [v for v in values if v != VIOLATED]))
    assert (step.flex_data.n_1_rows is not None) == in_rounds == (len(solves) > 1)


def test_a_solve_without_integers_has_no_first_phase(tmp_path_factory, solves) -> None:
    record = RunRecorder()
    record.folder = tmp_path_factory.mktemp("integers_status")
    record._status = {"schema": "flextool.run_status", "schema_version": 1, "run_id": record.run_id, "state": "running", "updated_at": None,
                      "outputs": {"parquet_state": "none"}, "solves": [], "solves_omitted": 0, "warnings": [], "warnings_omitted": 0}
    set_active(record)
    try:
        _run(tmp_path_factory, "integers_none", _model(unit_c={"existing": 100.0}))
        _run(tmp_path_factory, "integers_some", _model())
    finally:
        set_active(None)
    assert [kind for kind, *_rest in solves] == ["full", "full", "relaxed", "relaxed", "full", "fixed", "full"]
    assert [(entry["times_solved"], entry["times_solved_in_full"]) for entry in record._status["solves"]] == [(2, 2), (5, 2)]


def test_an_integer_solution_within_the_gap_is_the_end(tmp_path_factory, solves, capsys) -> None:
    """gB costs 100 CUR/MWh, an overload 81, 1 more than gB instead of gA, and a gap of 42 % is asked.  gC off costs 1000 + 3000 = 4000.  With gC fixed on, 10 MW too much
    on ac cost 2200 + 810 = 3010: 26.9 % above the 2200 with free integers, 36.9 % above the 1900 without any, and the solver proves something from 1900 to 2200.  No more solves with free integers.  The overload is there, and said."""
    [step] = _run(tmp_path_factory, "integers_gap", _model(["group", "net", "penalty_n_1_overload", b64(81.0)], gap=0.42, gb=100.0))
    assert solves[-1][0] == "fixed" and [kind for kind, *_rest in solves].count("full") == 1
    assert _outputs(step) == {"gA": 20.0, "gB": 0.0, "gC": 60.0}
    [said] = _said(capsys)
    assert 26.9 < float(re.search(r"at most ([\d.]+)% above the lowest cost", said)[1]) < 36.9
    assert "above the lowest cost): up to 10 MW above the rating on ac after cb" in said and said.startswith("not N-1 secure after ")
    # The prices are those of the last solve, with its integers fixed.
    assert _duals_valid(step.solution) and "v_online_integer" in _lp_solver.integer_values(step.solution)


@pytest.mark.parametrize("then", ["another_round", pytest.param("no_solution", marks=pytest.mark.release_only)])
def test_the_solution_with_the_prices_is_secure_too(tmp_path_factory, monkeypatch, solves, capsys, coded_log, then) -> None:
    """The LP with the integers fixed can break a row that the integer solution does not need.  Here it is made to: where the integer solution breaks nothing, the first check of the LP's solution is
    that of the insecure dispatch A = 80.  Another solve with the integers fixed follows and the end, 2500, is secure and has prices.  Where that has no solution, the integer solution is the
    result, without prices: the run ends as it did before there were any."""
    add, seen, judge = _n_1_rounds.N1Rounds.add_broken, [], _lp_solver.classify_acceptance

    def add_broken(self, outcome):
        found = add(self, outcome)
        if outcome.integer is not None and not found.count and not outcome.fixed and not seen:
            seen.append(self.holds(outcome.integer))
            return Broken(1, "1 row left out is violated")
        return found

    def classify(sol, **kwargs):
        found = judge(sol, **kwargs)
        return dataclasses.replace(found, accepted=False, message="No solution.") if seen and then == "no_solution" else found

    monkeypatch.setattr(_n_1_rounds.N1Rounds, "add_broken", add_broken)
    monkeypatch.setattr(_lp_solver, "classify_acceptance", classify)
    [step] = _run(tmp_path_factory, f"integers_prices_{then}", _model())
    assert seen == [True] and [kind for kind, *_rest in solves] == ["relaxed", "relaxed", "full", "fixed", "full", "fixed"]
    assert _outputs(step) == {"gA": 50.0, "gB": 30.0, "gC": 0.0} and _said(capsys)[-1].startswith("N-1 secure after 6 solves ")
    assert _duals_valid(step.solution) == (then == "another_round") == ("W-0670" not in coded_log())


def test_a_solve_that_stops_at_a_limit_is_checked_and_says_both(tmp_path_factory, monkeypatch, solves, capsys, caplog) -> None:
    """The problem itself always stops at the user's limit, with C = 60: that breaks a row.  Its integers are kept, the rest is solved again, and the warning of the
    limit stays."""
    judge = _lp_solver.classify_acceptance

    def classify(sol, **kwargs):
        found = judge(sol, **kwargs)
        free = any(v.integer and np.any(np.asarray(v.col_lower()) != np.asarray(v.col_upper())) for v in sol._vars.values())
        return dataclasses.replace(found, limit_stopped=True, near_optimal=True, model_status="kTimeLimit", message="Stopped at its time limit.") if free else found

    monkeypatch.setattr(_lp_solver, "classify_acceptance", classify)
    with caplog.at_level("WARNING"):
        [step] = _run(tmp_path_factory, "integers_limit", _model())
    assert [kind for kind, *_rest in solves] == ["relaxed", "relaxed", "full", "fixed"]
    assert _outputs(step)["gC"] == 60.0
    assert _said(capsys)[-1].startswith("not N-1 secure after 4 solves ")
    assert "Stopped at its time limit.  It broke 2 rows that were left out: its integers were kept and the rest was solved again, at most" in caplog.text


def _stop_free_solves(monkeypatch, *, after: int, options: dict) -> None:
    """The solves of the problem itself get *options* of HiGHS, but for the first *after*."""
    real, real_options, seen = LpSolver.solve, _lp_solver._solve_highs_options, []

    def solve(self, data, settings):
        free = not settings.relax_integers and settings.fixed_integers is None
        seen.extend([None] if free else [])
        with monkeypatch.context() as patch:
            if free and len(seen) > after:
                patch.setattr(_lp_solver, "_solve_highs_options", lambda *args, **kwargs: {**real_options(*args, **kwargs), **options})
            return real(self, data, settings)

    monkeypatch.setattr(LpSolver, "solve", solve)


def _overload(price: float) -> list:
    return ["group", "net", "penalty_n_1_overload", b64(price)]


#: HiGHS multiplies every limit by 2**-6 and every cost by 2**2, so it compares costs that are 1/16.
SCALES = ["solve", SOLVE, "solver_arguments", b64({"index_type": "str", "data": [["user_bound_scale", -6.0], ["user_objective_scale", 2.0]]}, "map")]


@pytest.mark.parametrize("end, save_memory", [
    *((end, False) for end in ("the_problem_itself", "within_the_gap", "limit")), ("limit_with_a_known_one", True),
    *(pytest.param(end, save_memory, marks=pytest.mark.release_only) for end, save_memory in (
        ("early", False), ("limit_with_a_known_one", False), *((end, True) for end in ("the_problem_itself", "within_the_gap", "early", "limit"))))])
def test_every_end_is_right_when_highs_scales_the_costs(tmp_path_factory, monkeypatch, solves, capsys, caplog, end, save_memory) -> None:
    """The hand values of the module text, at other prices.  An overload costs 1000, but where another price is named.

    *the_problem_itself*: 2500, gap 0.  *within_the_gap*: 3010 as in the test above, 81 per MW, 42 % asked.  *early*: 20 % asked and the solution need not be the best, but is within that of 2500.
    *limit*: the problem itself is stopped (a limit on the number of solutions) at C = 60, and with that 2200 + 10 000 = 12 200 is all there is: 81.97 % above the 2200, or a little more, as
    HiGHS need not have proved all of it.  *limit_with_a_known_one*: 100 per MW; 2200 + 1000 = 3200 is known, 31.25 % above, and the next solve has no time at all."""
    if save_memory:
        monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
    if end == "limit":
        judge = _lp_solver.classify_acceptance

        def classify(sol, **kwargs):
            found = judge(sol, **kwargs)
            free = any(v.integer and np.any(np.asarray(v.col_lower()) != np.asarray(v.col_upper())) for v in sol._vars.values())
            return dataclasses.replace(found, limit_stopped=True, near_optimal=True, model_status="kSolutionLimit", message="Stopped at its limit.") if free else found

        monkeypatch.setattr(_lp_solver, "classify_acceptance", classify)
    elif end == "limit_with_a_known_one":
        _stop_free_solves(monkeypatch, after=1, options={"time_limit": 0.0})
    model = {"within_the_gap": lambda: _model(_overload(81.0), SCALES, gap=0.42, gb=100.0), "early": lambda: _model(_overload(1000.0), SCALES, gap=0.2),
             "limit_with_a_known_one": lambda: _model(_overload(100.0), SCALES)}.get(end, lambda: _model(_overload(1000.0), SCALES))()
    with caplog.at_level("WARNING"):
        [step] = _run(tmp_path_factory, f"integers_scaled_{end}_{int(save_memory)}", model)
    kinds, cost, said = [kind for kind, *_rest in solves], 1600.0 * solves[-1][2] / solves[0][2], _said(capsys)[-1]
    above = float(found[1]) if (found := re.search(r"at most ([\d.]+)% above the lowest cost", said)) else None
    if end == "the_problem_itself":
        assert (kinds, above) == (["relaxed", "relaxed", "full", "fixed", "full"], None) and cost == pytest.approx(2500.0, rel=1e-6) and said.startswith("N-1 secure")
    elif end == "within_the_gap":
        assert kinds[-1] == "fixed" and kinds.count("full") == 1 and cost == pytest.approx(3010.0, rel=1e-6) and 26.9 < above < 36.9
    elif end == "early":
        assert 2500.0 * (1.0 - 1e-6) <= cost <= 2500.0 / 0.8
    elif end == "limit":
        assert kinds == ["relaxed", "relaxed", "full", "fixed"] and cost == pytest.approx(12200.0, rel=1e-6) and above == pytest.approx(81.967, abs=0.01)
        assert "Stopped at its limit.  It broke 2 rows" in caplog.text and f"at most {above:.3f}% above the lowest cost." in caplog.text
    else:
        assert kinds == ["relaxed", "relaxed", "full", "fixed", "full", "fixed"] and cost == pytest.approx(3200.0, rel=1e-6) and above == pytest.approx(31.25, abs=0.01)
        assert "hit the time limit" in caplog.text and "The result is from an earlier solve" in caplog.text and _outputs(step)["gC"] == 60.0
    if not save_memory:
        # 1e-6 of the objective that HiGHS gets, whatever it multiplies that by.
        assert step.solution.highs.getOptionValue("mip_abs_gap")[1] == pytest.approx(1e-6 / 16.0)


def test_a_large_limit_elsewhere_changes_nothing(tmp_path_factory, solves, capsys) -> None:
    """A node beside the network with a demand of 1e7 MW at 0.001 CUR/MWh, 10 000 CUR per hour: autoscale then scales the limits by itself."""
    entities, values = _model(_overload(1000.0))
    entities += [["node", "far", None], ["unit", "large", None], ["unit__outputNode", ["large", "far"], None]]
    values += [["node", "far", "node_type", b64("balance")], ["node", "far", "inflow", b64(-1e7)], ["node", "far", "penalty_up", b64(100.0)], ["node", "far", "penalty_down", b64(100.0)],
               ["unit", "large", "existing", b64(1e7)], ["unit", "large", "conversion_method", b64("none")], ["unit__outputNode", ["large", "far"], "other_operational_cost", b64(0.001)]]
    [step] = _run(tmp_path_factory, "integers_large", (entities, values))
    assert int(step.solution.highs.getOptionValue("user_bound_scale")[1]) < 0
    assert 11600.0 * solves[-1][2] / solves[0][2] == pytest.approx(12500.0, rel=1e-6) and _outputs(step) == {"gA": 50.0, "gB": 30.0, "gC": 0.0}
    assert _said(capsys)[-1].startswith("N-1 secure after 5 solves ")


def test_a_limit_without_a_secure_solution_stops_the_run(tmp_path_factory, monkeypatch, solves) -> None:
    """The problem itself stops at a limit, and with its integers fixed the solver finds nothing: an error that says so, and no more solves with free integers."""
    judge = _lp_solver.classify_acceptance

    def classify(sol, **kwargs):
        found = judge(sol, **kwargs)
        if not any(v.integer for v in sol._vars.values()):
            return found
        free = any(v.integer and np.any(np.asarray(v.col_lower()) != np.asarray(v.col_upper())) for v in sol._vars.values())
        return dataclasses.replace(found, accepted=free, limit_stopped=free, near_optimal=free, model_status="kTimeLimit", message="Stopped at its time limit.")

    monkeypatch.setattr(_lp_solver, "classify_acceptance", classify)
    with pytest.raises(FlexToolConfigError, match="no secure solution after 4 solves with the violated outages.  A limit stopped the solve with integers: Stopped at its time limit."):
        _run(tmp_path_factory, "integers_limit_error", _model())
    assert [kind for kind, *_rest in solves] == ["relaxed", "relaxed", "full", "fixed"]


@pytest.mark.nightly_heavy
def test_what_changes_without_integers_and_with_fixed_ones(tmp_path_factory, monkeypatch) -> None:
    """Plants whose large-failure reserve goes by units online (*exact_subunit*, *full_subunit_when_online*), a link that carries power one way at a time and V2: without
    integers it is the LP of the same variables and rows, not that of *full_subunit_always*, which a solve gets whose user leaves the integers out.  Its cost is a lower bound; with the integers fixed at
    the best solution, or started from it, the cost is that of the best."""
    from tests.model.test_n_1_random_reserves import _database, _network

    entities, values = _model()
    entities, values = [*entities, ["reserve", "fast", None], ["reserve", "slow", None]], [v for v in values if v != VIOLATED]
    for net in (_network(seed, integer=True) for seed in (34, 36, 44)):
        more = _database(net)
        entities, values = entities + more[0], values + more[1]
    entities += [["node", "far", None], ["connection", "one_way", None], ["connection__node__node", ["one_way", "far", net["outside"]], None]]
    values += [["node", "far", "node_type", b64("balance")], ["node", "far", "inflow", b64(5.0)], ["node", "far", "penalty_down", b64(1.0)],
               ["connection", "one_way", "transfer_method", b64("exclusive_mip")], ["connection", "one_way", "existing", b64(4.0)]]
    real, found = LpSolver.solve, {}

    def solve(self, data, settings):
        def variant(**changed):
            return real(self, data, dataclasses.replace(settings, **changed))
        relaxed = variant(relax_integers=True)
        found["relaxed"] = relaxed.relaxed, relaxed.solution.obj, relaxed.solution.col_names, relaxed.solution.row_names, relaxed.bound
        some = variant(relax_integers=True, keep_integers=("v_exact_forward",))
        found["some"] = some.relaxed, some.solution.obj, set(_lp_solver.integer_values(some.solution))
        best = variant()
        integers = _lp_solver.integer_values(best.solution)
        found["best"] = best.relaxed, best.solution.obj, best.solution.col_names, best.solution.row_names, best.bound
        found["families"] = set(integers)
        fixed = variant(fixed_integers=integers)
        found["fixed"] = fixed.fixed, fixed.solution.obj, _lp_solver.integer_values(fixed.solution)
        found["integers"] = integers
        found["started"] = variant(start=integers).solution.obj
        with pytest.raises(ValueError, match="no values to fix the integers of v_exact_forward"):
            variant(fixed_integers={name: frame for name, frame in integers.items() if name != "v_exact_forward"})
        # No solve uses a kept LP again: the integers of the first are fixed in its HiGHS model, for the prices.
        first, same, other = variant(reuse=True), variant(reuse=True), variant(reuse=True, relax_integers=True)
        found["reused"] = [(outcome.reused, outcome.relaxed) for outcome in (first, same, other)], other.solution.obj
        return best

    monkeypatch.setattr(LpSolver, "solve", solve)
    _run(tmp_path_factory, "integers_variants", (entities, values))
    relaxed, best = found["relaxed"], found["best"]
    assert (relaxed[0], best[0], found["fixed"][0]) == (True, False, True)
    assert {"v_online_integer", "v_exact_forward"} < found["families"] and len(found["families"]) > 3
    assert relaxed[2:4] == best[2:4] and relaxed[1] < best[1] * (1.0 - 1e-6)
    assert (found["some"][0], found["some"][2]) == (True, {"v_exact_forward"}) and relaxed[1] <= found["some"][1] * (1.0 + 1e-9) and found["some"][1] < best[1]
    assert relaxed[4] is None and best[4].asked == 0.0 and best[4].lowest == pytest.approx(best[1], rel=1e-6)
    assert found["fixed"][1] == pytest.approx(best[1], rel=1e-7) and found["started"] == pytest.approx(best[1], rel=1e-7)
    assert found["reused"] == ([(False, False), (False, False), (False, True)], pytest.approx(relaxed[1], rel=1e-7))
    assert all(frame.equals(found["fixed"][2][name]) for name, frame in found["integers"].items())


def test_forecasts_with_start_ups(tmp_path_factory, solves) -> None:
    """Two forecasts of the demand at B, 80 and 60 MW, each 0.5, and one dispatch for both, as no step tells them apart.  For 60 MW: A = 50, B = 10, 1500, and in the other forecast 20 MW
    are missing at 10 000: 101 500.  For 80 MW: 2500, and 20 MW too much in the other: 102 500.  With every row the same."""
    def index(name: str, data: dict) -> dict:
        return {"type": "map", "index_type": "str", "index_name": name, "data": [[k, v] for k, v in data.items()]}

    def as_value(map_: dict) -> list:
        return b64({k: v for k, v in map_.items() if k != "type"}, "map")

    demand = as_value(index("branch", {branch: index("analysis_time", {STEPS[0]: index("time", dict.fromkeys(STEPS, -mw))})
                                       for branch, mw in (("up", 80.0), ("down", 60.0))}))
    branches = as_value(index("period", {"p2020": index("branch", {
        branch: index("analysis_time", {STEPS[0]: index("realized", {"no": 0.5})}) for branch in ("up", "down")})}))
    entities, values = _model(["group", "forecast", "include_stochastics", b64("yes")], ["solve", SOLVE, "dispatch_realization_method", b64("within_solve")],
                              ["solve", SOLVE, "stochastic_branches", branches])
    entities += [["group", "forecast", None], ["group__node", ["forecast", "B"], None]]
    values = [v if v[:3] != ["node", "B", "inflow"] else ["node", "B", "inflow", demand] for v in values]
    [some] = _run(tmp_path_factory, "integers_forecasts", (entities, values))
    kinds = [kind for kind, *_rest in solves]
    assert kinds[0] == "relaxed" and "full" in kinds
    values = [v if v != VIOLATED else ["solve", SOLVE, "n_1_solve_method", b64("all_constraints")] for v in values]
    [every] = _run(tmp_path_factory, "integers_forecasts_all", (entities, values))
    assert some.obj == pytest.approx(every.obj, rel=1e-7) and every.flex_data.n_1_rows is None
    assert some.obj / 8760.0 == pytest.approx(101500.0, rel=1e-6)
