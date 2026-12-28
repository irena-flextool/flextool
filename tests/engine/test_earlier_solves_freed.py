"""An earlier solve's input data and solution are freed before the next solve is prepared, in a run that builds every
LP anew (``--save-memory``, or a cold run without it); what later solves read of it stays."""
from __future__ import annotations

import gc
import weakref

import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.preprocess import flex_data as flex_data_package
from flextool.engine.solve._orchestration import _cascade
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
