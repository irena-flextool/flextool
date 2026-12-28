"""A ``rolling_window`` solve needs a positive ``rolling_solve_horizon`` and ``rolling_solve_jump``, horizon ≥ jump,
and a ``rolling_duration`` above 0 where it gives one.

``SolveConfig.load_from_db`` stops with an error naming the solve and the parameter before anything is solved.
Before the check a missing value read as 0: a missing jump gave one-step rolls, both missing crashed in the roll
builder with an IndexError.  Databases are built from the schema JSON (``tests/engine/_tiny_model_db.py``);
nothing is solved.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_config import SolveConfig
from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine import _tiny_model_db as T


def _load(tmp_path, **rolling) -> SolveConfig:
    solve = T.dispatch_solve(solve_mode="rolling_window", **rolling)
    return SolveConfig.load_from_db_url(T.build_db(tmp_path, {"roll": solve}), T.SCENARIO)


@pytest.mark.parametrize(("rolling", "parameter", "problem"), [
    ({"rolling_solve_horizon": 2.0}, "rolling_solve_jump", "no value"),
    ({"rolling_solve_jump": 1.0}, "rolling_solve_horizon", "no value"),
    ({}, "rolling_solve_jump", "no value"),
    ({}, "rolling_solve_horizon", "no value"),
    ({"rolling_solve_horizon": 2.0, "rolling_solve_jump": 0.0}, "rolling_solve_jump", "0"),
    ({"rolling_solve_horizon": -2.0, "rolling_solve_jump": 1.0}, "rolling_solve_horizon", "-2"),
])
def test_a_missing_or_non_positive_rolling_time_stops(tmp_path, rolling, parameter, problem) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        _load(tmp_path, **rolling)
    msg = str(err.value)
    assert "solve 'roll'" in msg and parameter in msg and problem in msg


def test_a_horizon_shorter_than_the_jump_stops(tmp_path) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        _load(tmp_path, rolling_solve_horizon=1.0, rolling_solve_jump=2.0)
    msg = str(err.value)
    assert "solve 'roll'" in msg and "rolling_solve_horizon (1" in msg and "rolling_solve_jump (2" in msg


@pytest.mark.parametrize(("horizon", "jump"), [(2.0, 1.0), (2.0, 2.0)])
def test_positive_horizon_at_least_the_jump_loads(tmp_path, horizon, jump) -> None:
    cfg = _load(tmp_path, rolling_solve_horizon=horizon, rolling_solve_jump=jump)
    assert [float(v) for v in cfg.rolling_times["roll"][:2]] == [jump, horizon]


def test_a_single_solve_needs_no_rolling_times(tmp_path) -> None:
    cfg = SolveConfig.load_from_db_url(T.build_db(tmp_path, {"one": T.dispatch_solve()}), T.SCENARIO)
    assert "one" not in cfg.rolling_times


@pytest.mark.parametrize("duration", [0.0, -5.0])
def test_a_rolling_duration_of_zero_or_below_stops(tmp_path, duration) -> None:
    """Before, such a value ended the rolling after its first step: one roll of one step."""
    with pytest.raises(FlexToolConfigError) as err:
        _load(tmp_path, rolling_solve_horizon=2.0, rolling_solve_jump=1.0, rolling_duration=duration)
    assert str(err.value) == (f"solve 'roll' has rolling_duration {duration}: give a positive number of hours, or no "
                              "value for the whole timeline of the solve")


@pytest.mark.parametrize(("duration", "read"), [(None, -1.0), (-1.0, -1.0), (2.0, 2.0)])
def test_a_rolling_duration_or_none_loads(tmp_path, duration, read) -> None:
    """No value and -1 are the whole timeline."""
    given = {} if duration is None else {"rolling_duration": duration}
    cfg = _load(tmp_path, rolling_solve_horizon=2.0, rolling_solve_jump=1.0, **given)
    assert float(cfg.rolling_times["roll"][2]) == read


_ROLLS = dict(solve_mode="rolling_window", rolling_solve_horizon=2.0, rolling_solve_jump=1.0)


def _nested(tmp_path, outer: dict, *, model_solves=("outer",), **more) -> SolveConfig:
    """``outer`` contains ``inner``, a rolling solve with rolling_duration 0."""
    solves = {"outer": T.dispatch_solve(contains_solves=T.arr(["inner"]), **outer),
              "inner": T.dispatch_solve(**_ROLLS, rolling_duration=0.0), **more}
    return SolveConfig.load_from_db_url(T.build_db(tmp_path, solves, model_solves=list(model_solves)), T.SCENARIO)


def test_the_duration_of_a_solve_inside_a_rolling_solve_is_not_read(tmp_path) -> None:
    """The inner solve covers one jump of the outer one, whatever its own rolling_duration."""
    _nested(tmp_path, {**_ROLLS, "rolling_solve_jump": 2.0})


@pytest.mark.parametrize(("outer", "model_solves"), [
    ({"solve_mode": "single_solve"}, ("outer",)), ({**_ROLLS, "rolling_solve_jump": 2.0}, ("outer", "inner"))],
    ids=["in_a_single_solve", "also_on_its_own"])
def test_the_duration_of_a_solve_that_covers_its_own_time_is_read(tmp_path, outer, model_solves) -> None:
    with pytest.raises(FlexToolConfigError, match=r"^solve 'inner' has rolling_duration 0.0: "):
        _nested(tmp_path, outer, model_solves=model_solves)


def test_the_duration_of_a_solve_that_does_not_run_is_not_read(tmp_path) -> None:
    _nested(tmp_path, {"solve_mode": "single_solve"}, model_solves=("other",), other=T.dispatch_solve())


def test_a_single_solve_does_not_read_its_rolling_duration(tmp_path) -> None:
    solve = T.dispatch_solve(rolling_duration=0.0)
    SolveConfig.load_from_db_url(T.build_db(tmp_path, {"one": solve}), T.SCENARIO)
