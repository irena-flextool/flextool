"""What of an earlier solve is freed, and when; what later solves read of it stays.

A run that builds every LP anew (``--save-memory``, or a cold run without it) frees its input data and solution before the next
solve is prepared.  A run that can use an LP again frees them, with the HiGHS model, before the next LP is built."""
from __future__ import annotations

import collections
import dataclasses
import gc
import weakref

import highspy
import pytest
from polar_high import Problem, Solution, WarmProblem

from flextool.engine import run_chain_from_db
from flextool.engine.preprocess import flex_data as flex_data_package
from flextool.engine.solve._orchestration import _cascade
from flextool.engine.solve._orchestration._lp_solver import LpSolver
from tests._support.result_files import result_files
from tests.engine._unit_db import COAL_ROLL_CHAIN, FULLYEAR_DAY_ROLLS, fullyear_first_periods, make_db
from tests.engine.test_inflow_scaling_rolls import NESTED_ROLLS

pytestmark = pytest.mark.solver


@pytest.fixture
def living(monkeypatch) -> list:
    """At the start of each solve's preparation: which earlier steps have living input data, and a living solution."""
    parked: list = []
    seen: list = []
    real_load, real_step = flex_data_package.load_flextool, _cascade.OrchestrationStep

    def step(**fields):
        made = real_step(**fields)
        parked.append((made.solve_name, weakref.ref(made.flex_data), weakref.ref(made.solution)))
        return made

    def load(*args, **kwargs):
        gc.collect()
        seen.append(([n for n, data, _s in parked if data() is not None],
                     [n for n, _d, solution in parked if solution() is not None]))
        return real_load(*args, **kwargs)
    monkeypatch.setattr(_cascade, "OrchestrationStep", step)
    monkeypatch.setattr(flex_data_package, "load_flextool", load)
    return seen


def _run(tmp_path_factory, url, scenario, **kwargs) -> dict:
    with result_files(False):
        return run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp("w"), **kwargs)


@pytest.fixture(scope="module")
def rolls(tmp_path_factory) -> tuple[str, str]:
    """Three rolls of a day in one period."""
    return make_db(tmp_path_factory, alt="esf_roll", base_chain=COAL_ROLL_CHAIN,
                   values=FULLYEAR_DAY_ROLLS + fullyear_first_periods(1, ("dispatch_fullYear_roll",)))


@pytest.mark.parametrize("mode", ["save_memory", "cold"])
def test_no_earlier_roll_is_alive_when_the_next_is_prepared(tmp_path_factory, monkeypatch, living, rolls, mode):
    if mode == "save_memory":
        monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
    steps = _run(tmp_path_factory, *rolls, warm=mode != "cold")
    assert living == [([], [])] * 3
    *earlier, last = steps.values()
    assert [(s.solution, s.flex_data, s.flex_data_provider) for s in earlier] == [(None, None, None)] * 2
    assert all(s.optimal and s.handoff is not None and s.obj is not None for s in steps.values())
    # The last step is what the outputs are written from.
    assert last.solution.value("v_flow").height > 0
    assert last.flex_data is not None and last.flex_data_provider is not None


def test_keep_solutions_keeps_every_roll(tmp_path_factory, monkeypatch, living, rolls):
    monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
    steps = _run(tmp_path_factory, *rolls, keep_solutions=True)
    names = list(steps)
    assert living == [(names[:i], names[:i]) for i in range(3)]
    assert all(s.solution.value("v_flow").height > 0 and s.flex_data is not None for s in steps.values())


def test_the_outer_solve_of_a_nested_run_keeps_what_its_next_roll_reads(tmp_path_factory, monkeypatch, living):
    """Three storage rolls, each containing two dispatch rolls: no earlier solve's data or solution lives on, but the
    storage rolls go on with one Provider and each step keeps its handoff and end state.  The objectives are those of
    the run that keeps everything."""
    from tests.engine.test_reduce_detail_chains import NESTED
    url, scenario = make_db(tmp_path_factory, alt="esf_nest", base_chain=NESTED,
                            values=NESTED_ROLLS + fullyear_first_periods(1))
    kept = _run(tmp_path_factory, url, scenario, keep_solutions=True, warm=False)
    objectives = {n: s.obj for n, s in kept.items()}
    del kept
    living.clear()
    monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
    outer: list = []
    same: list = []
    real = _cascade.OrchestrationStep

    def step(**fields):
        if "storage" in fields["solve_name"]:
            same.extend(ref() is fields["flex_data_provider"] for ref in outer[-1:])
            outer.append(weakref.ref(fields["flex_data_provider"]))
        return real(**fields)
    monkeypatch.setattr(_cascade, "OrchestrationStep", step)
    steps = _run(tmp_path_factory, url, scenario)
    assert len(steps) == 10                         # one investment solve, 3 storage rolls, 6 dispatch rolls
    assert living == [([], [])] * 10
    assert same == [True, True]
    gc.collect()
    assert outer[-1]() is None                      # freed when the last storage roll was done with it
    assert all(s.handoff is not None and s.realized_end is not None for s in steps.values())
    assert {n: s.obj for n, s in steps.items()} == pytest.approx(objectives, rel=1e-9)


def _count_new_models():
    """A function that counts, by type, the HiGHS models, built LPs, solutions and input data made since now.  It does not collect
    garbage first: what only the garbage collector frees is still there when the next LP is built."""
    kinds = (highspy.Highs, Problem, WarmProblem, Solution, flex_data_package.FlexData)

    def existing() -> list:
        return [o for o in gc.get_objects() if type(o) in kinds]

    others = existing()             # of other tests; held, so that no new object takes the address of one
    known = {id(o) for o in others}
    return lambda _others=others: dict(collections.Counter(type(o).__name__ for o in existing() if id(o) not in known))


@pytest.mark.parametrize("case", ["rolls", pytest.param("rolls_warm_start", marks=pytest.mark.release_only), "rolls_not_reusable", "nested"])
def test_no_solved_model_is_alive_when_the_next_lp_is_built(tmp_path_factory, monkeypatch, rolls, case) -> None:
    """HiGHS in this process: when a solve builds its LP, its own input data is there and nothing of an earlier solve.
    *not_reusable*: solves that keep no LP, as the final one of a Benders solve."""
    if case == "nested":
        from tests.engine.test_reduce_detail_chains import NESTED
        rolls = make_db(tmp_path_factory, alt="esf_nest_model", base_chain=NESTED, values=NESTED_ROLLS + fullyear_first_periods(1))
    if case == "rolls_warm_start":
        monkeypatch.setenv("FLEXTOOL_WARM_START", "1")
    models, alive = _count_new_models(), []
    build, solve = LpSolver._build, LpSolver.solve

    def building(self, data, settings):
        alive.append(models())
        return build(self, data, settings)

    monkeypatch.setattr(LpSolver, "_build", building)
    if case == "rolls_not_reusable":
        monkeypatch.setattr(LpSolver, "solve", lambda self, data, s: solve(self, data, dataclasses.replace(s, reuse=False)))
    steps = _run(tmp_path_factory, *rolls)
    assert alive == [{"FlexData": 1}] * (10 if case == "nested" else 3)
    # The last solve is there for the outputs: what the search looks for, it finds.
    last = list(steps.values())[-1].solution
    assert last.highs.getNumCol() == len(last.col_value) > 0 and last.value("v_flow").height > 0
    assert models().keys() >= {"FlexData", "Highs", "Solution"}


def test_no_solved_model_is_alive_when_a_benders_solve_starts(tmp_path_factory, monkeypatch) -> None:
    """A dispatch solve, then a Benders solve: the regions and the master are built without the model of the dispatch."""
    from flextool.engine.solve import _benders
    from tests.engine.test_benders_final_solve import INVEST_CHAIN, LAST_AFTER_DISPATCH, LH2_JSON

    url, scenario = make_db(tmp_path_factory, alt="esf_benders", values=LAST_AFTER_DISPATCH, base_chain=INVEST_CHAIN,
                            fixture_json=LH2_JSON)
    models, alive, real = _count_new_models(), [], _benders.solve_benders

    def solving(*args, **kwargs):
        alive.append(models())
        return real(*args, **kwargs)

    monkeypatch.setattr(_benders, "solve_benders", solving)
    monkeypatch.setenv("FLEXTOOL_BENDERS_FINAL_SOLVE", "off")
    assert len(_run(tmp_path_factory, url, scenario)) == 2
    assert alive == [{"FlexData": 1}]
