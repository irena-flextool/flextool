"""The native orchestrator: a model without solves, or with several models, is refused; a solved solve realizes its
simulated hours and CO2 tonnes.

That a run gives its steps with their solution and handoff is in ``test_slim_orchestration_step.py``, the objectives in
the scenario goldens.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import pytest

from flextool.engine import run_orchestration
from flextool.engine.input._solve_config import (
    SolveConfig,
    SolverSettings,
)
from flextool.engine.input._solve_state import (
    FlexToolConfigError,
    PathConfig,
    RunnerState,
)


# ---------------------------------------------------------------------------
# model_solve validation.
# ---------------------------------------------------------------------------


def _make_minimal_state(model_solve: dict | None = None) -> RunnerState:
    """Construct a minimal RunnerState for validation tests."""
    log = logging.getLogger("test_validation")
    sc = SolveConfig(
        model=["m"],
        model_solve=defaultdict(list, model_solve or {}),
        solve_modes={},
        rolling_times=defaultdict(list),
        solver_settings=SolverSettings(
            solvers={}, precommand={}, arguments={},
        ),
        solve_period_years_represented=defaultdict(list),
        contains_solves=defaultdict(list),
        stochastic_branches=defaultdict(list),
        periods_available={},
        delay_durations={},
        logger=log,
    )
    return RunnerState(
        paths=PathConfig(work_folder=Path(".")),
        solve=sc,
        logger=log,
    )


def test_run_orchestration_empty_model_solve_raises(tmp_path) -> None:
    """``run_orchestration`` raises FlexToolConfigError when model_solve
    is empty (no model / no solves) — line 78-86 of the flextool
    reference."""
    state = _make_minimal_state(model_solve={})
    with pytest.raises(FlexToolConfigError, match="solves"):
        run_orchestration(state, tmp_path)


def test_run_orchestration_multi_model_raises(tmp_path) -> None:
    """``run_orchestration`` raises FlexToolConfigError when model_solve
    has more than one model — line 634-637 of the flextool reference."""
    state = _make_minimal_state(
        model_solve={"m1": ["s1"], "m2": ["s2"]},
    )
    with pytest.raises(FlexToolConfigError, match="more than one model"):
        run_orchestration(state, tmp_path)


def test_run_orchestration_empty_solves_raises(tmp_path) -> None:
    """``run_orchestration`` raises FlexToolConfigError when the
    one-and-only model has no solves — line 83-86 of the reference."""
    state = _make_minimal_state(model_solve={"m": []})
    with pytest.raises(FlexToolConfigError, match="No solves"):
        run_orchestration(state, tmp_path)


# ---------------------------------------------------------------------------
# The totals a solve realizes.
# ---------------------------------------------------------------------------


def test_realized_totals_populate_from_the_solution(scenario_run) -> None:
    """The running totals a solved solve realizes (``realized_increments``: the parts it writes into the run's
    realized timeline) populate when their source is present: ``multi_year_one_solve_co2_limit`` realizes every
    step of its periods (simulated hours) and caps the CO2 of a group (realized tonnes); it has no ladder tier, so
    it buys no ladder commodity."""
    from polar_high import Problem
    from flextool.engine.preprocess.flex_data._realized_totals import realized_increments
    from flextool.engine.model.core import build_flextool
    from tests._support.load import clone_provider, load_scenario

    run = scenario_run("multi_year_one_solve_co2_limit")
    # The production call pair: load with the step's provider, then measure from the same provider (the cascade
    # passes ``current_provider``).  A clone, so the session-cached provider is never touched.
    provider = clone_provider(run.last.provider)
    data = load_scenario(run, provider=provider)
    pb = Problem()
    build_flextool(pb, data)
    sol = pb.solve()
    assert sol.optimal, "multi_year_one_solve_co2_limit: rebuilt LP not optimal"

    parts = realized_increments(data, sol, provider=provider, work_folder=run.load_folder)
    assert parts["sim_hours"] is not None and parts["sim_hours"].height > 0
    assert parts["co2"] is not None and parts["co2"].height > 0
    assert parts["commodity"] is None
