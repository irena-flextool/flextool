"""A unit ``delay`` in hours across rolls: the flows a roll realizes reach the next roll's first steps through the
realized timeline, nothing wraps at the end of a roll, and the shift counts hours at any step length
(specs/release_4.8.0/realized_store/r5/spec.md, acceptance 1-3).

Fixture: ``tests.json`` + an override alternative (built from JSON).  ``coal_chp``: indirect, coal_market -> west +
heat, efficiency 0.9; west demand varies by hour so that a shift is visible.  ``y2020_2day_dispatch`` rolls over its
48 h period with horizon 24 h and jump 12 h: roll k holds hours 12k .. 12k+23 and realizes the first 12 of them.

Hand values: with a delay δ, the input reaching step t is the coal that left δ hours earlier, at the efficiency:
``out[t] = 0.9 · coal(t − δ)``.  A roll holds its period in part, so (1) its first δ hours take the coal the previous
roll realized there (roll 0: none, the model starts there) and (2) its last δ hours of coal feed nothing in that
roll.  At 2-h steps a 2-h delay is one step; a 1-h delay puts half of a step's coal into the same step and half
into the next: ``out[t] = 0.9 · (coal[t] + coal[t − 1]) / 2``.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import CHP, CHP_CHAIN, COAL, RunCache, b64, demand, flow, no_ratio_constraint, time_map, utf8

pytestmark = pytest.mark.solver

EFF = 0.9
SOLVE = "y2020_2day_dispatch"
WEST = {f"t{i:04d}": 300.0 + 10.0 * (i % 7) for i in range(1, 49)}
_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _rolls(tmp_path_factory, alt: str, delay: float, step_hours: float | None = None, horizon: float = 24.0,
           jump: float = 12.0) -> list:
    values = no_ratio_constraint() + [
        ["node", "west", "inflow", time_map({t: -v for t, v in WEST.items()}, -300.0)],
        demand("heat", 0.0),
        ["unit", CHP, "delay", b64(delay, "float")],
        ["solve", SOLVE, "solve_mode", b64("rolling_window", "str")],
        ["solve", SOLVE, "rolling_solve_horizon", b64(horizon, "float")],
        ["solve", SOLVE, "rolling_solve_jump", b64(jump, "float")],
    ]
    if step_hours is not None:
        values.append(["solve", SOLVE, "new_stepduration", b64(step_hours, "float")])
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=CHP_CHAIN)
    rolls = [steps[k] for k in steps if "_roll_" in k]
    assert len(rolls) >= 2, list(steps)
    return rolls


def _out_coal(step) -> tuple[list[float], list[float]]:
    out = flow(step, CHP, CHP, "west") + flow(step, CHP, CHP, "heat")
    return out.to_list(), flow(step, CHP, COAL, CHP).to_list()


def _realized(step) -> int:
    """The number of steps the roll realizes (its jump)."""
    return utf8(step.flex_data.realized_dispatch).height


def test_hourly_delay_continues_from_the_previous_roll(tmp_path_factory) -> None:
    """Acceptance 1: delay 2 h, 1-h steps.  Roll k ≥ 1: out[0], out[1] = 0.9 × the coal roll k−1 realized at its
    steps 10, 11 (t0 − 2, t0 − 1); out[t] = 0.9 · coal[t − 2] after that."""
    rolls = _rolls(tmp_path_factory, "dlh_2h", 2.0)
    for prev, roll in zip(rolls, rolls[1:]):
        out, coal = _out_coal(roll)
        _out_prev, coal_prev = _out_coal(prev)
        n = _realized(prev)
        assert n == 12
        assert out[:2] == pytest.approx([EFF * coal_prev[n - 2], EFF * coal_prev[n - 1]], rel=1e-6, abs=1e-6)
        assert out[2:] == pytest.approx([EFF * c for c in coal[:-2]], rel=1e-6, abs=1e-6)
        # The two first steps' input is the constant of the realized history (MW of coal, weight 1), not a variable.
        history = getattr(roll.flex_data, "p_delay_history_input", None)
        assert history is not None
        got = utf8(history.frame).sort("t")
        assert got["t"].to_list() == utf8(roll.flex_data.dt)["t"].to_list()[:2]
        assert got["value"].cast(pl.Float64).to_list() == pytest.approx([coal_prev[n - 2], coal_prev[n - 1]],
                                                                         rel=1e-9)


def test_nothing_wraps_at_the_start_or_the_end_of_a_roll(tmp_path_factory) -> None:
    """Acceptance 3: roll 0 has nothing before the model start (out[0] = out[1] = 0, no wrap from its end); in every
    roll the coal of its last 2 h reaches no step of the roll (no shift row from them: the input is dropped), and it
    is not bought."""
    rolls = _rolls(tmp_path_factory, "dlh_2h", 2.0)
    out, _coal = _out_coal(rolls[0])
    assert out[:2] == pytest.approx([0.0, 0.0], abs=1e-9)
    for roll in rolls:
        fd = roll.flex_data
        steps = utf8(fd.dt).get_column("t").to_list()
        shifts = utf8(fd.dtt__delay_duration)
        assert shifts.filter(pl.col("t_source").is_in(steps[-2:])).height == 0
        assert shifts.filter(pl.col("d_source") != pl.col("d")).height == 0
        assert set(fd.dtt__delay_duration["share"].to_list()) == {1.0}
        _out, coal = _out_coal(roll)
        assert coal[-2:] == pytest.approx([0.0, 0.0], abs=1e-9)


def test_two_hour_steps_shift_by_hours(tmp_path_factory) -> None:
    """Acceptance 2: 2-h steps (``new_stepduration``), delay 2 h = one step: out[0] = 0.9 × the coal roll k−1
    realized last, out[t] = 0.9 · coal[t − 1]."""
    rolls = _rolls(tmp_path_factory, "dlh_2h_steps", 2.0, step_hours=2.0)
    for prev, roll in zip(rolls, rolls[1:]):
        out, coal = _out_coal(roll)
        _out_prev, coal_prev = _out_coal(prev)
        n = _realized(prev)
        assert n == 6
        assert out[0] == pytest.approx(EFF * coal_prev[n - 1], rel=1e-6, abs=1e-6)
        assert out[1:] == pytest.approx([EFF * c for c in coal[:-1]], rel=1e-6, abs=1e-6)


def test_a_delay_shorter_than_a_step_splits_it(tmp_path_factory) -> None:
    """Acceptance 2 (half step): delay 1 h at 2-h steps: half of a step's coal arrives in the step itself, half in
    the next: out[t] = 0.9 · (coal[t] + coal[t − 1]) / 2, out[0] = 0.9 · (coal[0] + coal_{k−1}[last]) / 2."""
    rolls = _rolls(tmp_path_factory, "dlh_1h_2h_steps", 1.0, step_hours=2.0)
    for prev, roll in zip(rolls, rolls[1:]):
        out, coal = _out_coal(roll)
        _out_prev, coal_prev = _out_coal(prev)
        n = _realized(prev)
        assert out[0] == pytest.approx(EFF * (coal[0] + coal_prev[n - 1]) / 2, rel=1e-6, abs=1e-6)
        assert out[1:] == pytest.approx([EFF * (a + b) / 2 for a, b in zip(coal[1:], coal[:-1])], rel=1e-6,
                                        abs=1e-6)


def test_a_roll_whose_horizon_holds_the_period_does_not_wrap(tmp_path_factory) -> None:
    """Horizon 48 h, jump 24 h: roll 0 holds the whole 48 h period but realizes only its first day, so the period is
    held in part (the next roll continues it): no wrap from its last hours to its first steps (out[0] = out[1] = 0),
    and roll 1 starts from roll 0's realized coal at t0023, t0024."""
    rolls = _rolls(tmp_path_factory, "dlh_whole_horizon", 2.0, horizon=48.0, jump=24.0)
    out, _coal = _out_coal(rolls[0])
    assert len(out) == 48
    assert out[:2] == pytest.approx([0.0, 0.0], abs=1e-9)
    steps = utf8(rolls[0].flex_data.dt).get_column("t").to_list()
    assert utf8(rolls[0].flex_data.dtt__delay_duration).filter(pl.col("t_source").is_in(steps[-2:])).height == 0
    out1, _coal1 = _out_coal(rolls[1])
    _out0, coal0 = _out_coal(rolls[0])
    assert out1[:2] == pytest.approx([EFF * coal0[22], EFF * coal0[23]], rel=1e-6, abs=1e-6)
