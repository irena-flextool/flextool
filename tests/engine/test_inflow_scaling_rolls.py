"""The inflow scaling of a rolling solve belongs to the complete solve: every roll has the same one, calculated once.

``timeset_weights`` weigh each step by its share of the year (docs/reference/nodes.md, ``inflow_method``), so the sums use
the weights over the steps of the complete solve (``_run_model._step_weights``), also in the costs and results of a roll.
"""
from __future__ import annotations

import gc
import weakref
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import ActiveTimeEntry
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.preprocess.emit import _base_steps
from flextool.engine.preprocess.emit._inflow_scaling import _frames
from flextool.engine.solve._run_model._step_weights import StepWeights
from tests.engine._unit_db import (
    COAL_ROLL_CHAIN, FULLYEAR_DAY_ROLLS, TIMESTEPS, b64, fullyear_first_periods, make_db, run, time_map, utf8)
from tests.engine.test_inflow_scaling_weight_consistency import _cell, _provider

INP, SDD = Path("input"), Path("solve_data")
MULTIPLIER = "solve_data/period_flow_annual_multiplier.csv"

SCALED = [["node", "west", "inflow_method", b64("scale_to_annual_flow")],
          ["node", "west", "annual_flow", b64(9000000.0)]]
#: The storage solve in two or three rolls of a day (48 h window), each containing two dispatch rolls of 12 h.
NESTED_ROLLS = [["solve", "storage_fullYear_6h", "solve_mode", b64("rolling_window")],
                ["solve", "storage_fullYear_6h", "rolling_solve_horizon", b64(48.0)],
                ["solve", "storage_fullYear_6h", "rolling_solve_jump", b64(24.0)],
                ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", b64(24.0)],
                ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", b64(12.0)],
                ["storage", "battery", "storage_nested_method", b64("fix_nothing")]]


@pytest.fixture
def calculations(monkeypatch) -> list:
    """The periods in use of each calculation of the scaling, in order."""
    seen: list = []
    real = _frames._compute_inflow_scaling_outputs

    def counted(input_dir, solve_data_dir, provider):
        seen.append(provider.get("solve_data/period_in_use_set").to_series().to_list())
        return real(input_dir, solve_data_dir, provider)
    monkeypatch.setattr(_frames, "_compute_inflow_scaling_outputs", counted)
    return seen


@pytest.mark.solver
@pytest.mark.parametrize("weights", [None, 2.0], ids=["no_weights", "equal_weights"])
def test_one_calculation_for_the_rolls_of_a_solve(tmp_path_factory, calculations, weights):
    """Three rolls of one period, without ``timeset_weights`` and with."""
    values = SCALED + FULLYEAR_DAY_ROLLS + fullyear_first_periods(1, ("dispatch_fullYear_roll",))
    if weights is not None:
        values.append(["timeset", "fullYear", "timeset_weights", time_map({}, weights)])
    url, scenario = make_db(tmp_path_factory, alt="isr_one", base_chain=COAL_ROLL_CHAIN, values=values)
    assert len(run(tmp_path_factory, url, scenario)) == 3
    assert calculations == [["p2020"]]


@pytest.mark.solver
@pytest.mark.parametrize("rolling", [True, False], ids=["rolls", "single_solve"])
def test_unequal_weights_scale_every_roll_as_the_single_solve(tmp_path_factory, calculations, rolling):
    """72 h: inflow -100 with weight 1 in the first 36 h, -200 with weight 3 in the last 36 h; three rolls of 24 h, so
    the second has both.  Over the complete solve the weights have mean 1: 0.5 and 1.5.  The weighted inflow is
    36 * 100 * 0.5 + 36 * 200 * 1.5 = 12600 in 72 h of 8760.  ``annual_flow`` 3066000 asks for 3066000 * 72 / 8760 =
    25200, so the inflow is doubled: -200 and -400 in every roll.  (With the weights of the roll, all 1 in the first
    and the last one, the first roll had 25200 / 10800 = 2.33.)"""
    late = TIMESTEPS[36:]
    dispatch = "dispatch_fullYear_roll"
    values = [["node", "west", "inflow_method", b64("scale_to_annual_flow")],
              ["node", "west", "annual_flow", b64(3066000.0)],
              ["node", "west", "inflow", time_map(dict.fromkeys(late, -200.0), -100.0)],
              ["timeset", "fullYear", "timeset_weights", time_map(dict.fromkeys(late, 3.0), 1.0)],
              *fullyear_first_periods(1, (dispatch,)),
              *([["solve", dispatch, "rolling_solve_jump", b64(24.0)],
                 ["solve", dispatch, "rolling_solve_horizon", b64(24.0)]] if rolling else
                [["solve", dispatch, "solve_mode", b64("single_solve")]])]
    url, scenario = make_db(tmp_path_factory, alt="isr_unequal", base_chain=COAL_ROLL_CHAIN, values=values)
    steps = run(tmp_path_factory, url, scenario)
    assert len(steps) == (3 if rolling else 1)
    inflow = {t: v for step in steps.values() for n, _d, t, v in utf8(step.flex_data.p_inflow.frame).select(
        "n", "d", "t", "value").iter_rows() if n == "west"}
    assert inflow == pytest.approx({t: -400.0 if t in late else -200.0 for t in TIMESTEPS}, rel=1e-9)
    assert len(calculations) == 1


def _steps(*names) -> list[ActiveTimeEntry]:
    return [ActiveTimeEntry(timestep=t, index=i, duration="1.0") for i, t in enumerate(names)]


class _Timeline:
    """A timeline config with three steps of 1 h and one of 2 h; timeset ts has weights, plain has none."""
    timeset_weights = {"ts": {"t1": 1.0, "t2": 1.0, "t3": 4.0, "t4": 2.0}}
    new_step_durations: dict = {}
    timeset_durations = {"ts": [("t1", 4)], "plain": [("t1", 4)]}
    timelines = {"tl": [("t1", "1.0"), ("t2", "1.0"), ("t3", "1.0"), ("t4", "2.0")]}
    timesets__timeline = {"ts": "tl", "plain": "tl"}


class _Solves:
    timesets_used_by_solves = {"s": [("p1", "ts"), ("p2", "plain")]}


def test_the_weights_and_counted_hours_of_a_roll():
    """Weights 1, 1, 4, 2 have mean 2: 0.5, 0.5, 2, 1.  Weighted durations 1, 1, 4, 4 sum to 10 in 5 h, so the steps count for
    0.5, 0.5, 2 and 2 h.  The forecasts p1_a and p1_b have those of p1, p2 has none."""
    weights = StepWeights(_Solves, _Timeline, None)
    assert weights.complete_frame("s").rows() == [
        ("p1", "t1", "0.5"), ("p1", "t2", "0.5"), ("p1", "t3", "2"), ("p1", "t4", "1")]
    roll = {"p1": _steps("t1"), "p1_a": _steps("t3", "t4"), "p1_b": _steps("t3"), "p2": _steps("t1")}
    w, h = weights.roll_frames("s", roll, [("p1", "p1"), ("p1", "p1_a"), ("p1", "p1_b"), ("p2", "p2")])
    assert w.rows() == [("p1", "t1", "0.5"), ("p1_a", "t3", "2"), ("p1_a", "t4", "1"), ("p1_b", "t3", "2")]
    assert h.rows() == [("p1", "t1", "0.5"), ("p1_a", "t3", "2.0"), ("p1_a", "t4", "2.0"), ("p1_b", "t3", "2.0")]
    provider = FlexDataProvider()
    provider.put("solve_data/complete_timestep_weight", weights.complete_frame("s"))
    provider.put("solve_data/period__branch", pl.DataFrame(
        {"period": ["p1", "p1", "p2", "p2"], "branch": ["p1", "p1_a", "p2", "p2_a"]}))
    assert _base_steps.complete_step_weights(SDD, ["p1_a", "p2_a"], provider=provider) == {
        ("p1_a", "t1"): 0.5, ("p1_a", "t2"): 0.5, ("p1_a", "t3"): 2.0, ("p1_a", "t4"): 1.0}


class _Coarse(_Timeline):
    """The same steps in two solve steps: t1-t3 (3 h) and t4 (2 h)."""
    new_step_durations = {"s": 3.0}
    timelines = {"tl": [("t1", "3.0"), ("t4", "2.0")]}
    timeset_durations = {"ts": [("t1", 2)], "plain": [("t1", 2)]}
    solve_step_notes = None

    @staticmethod
    def base_steps_of_solve(_solve, _config, _logger) -> pl.DataFrame:
        return pl.DataFrame({"time": ["t1", "t2", "t3", "t4"], "new_step": ["t1", "t1", "t1", "t4"],
                             "value": [3.0, 3.0, 3.0, 1.0], "duration": [1.0, 1.0, 1.0, 2.0], "pos": [0, 1, 2, 3]})


@pytest.mark.parametrize("given, first, last", [
    ({"t1": 1.0, "t2": 1.0, "t3": 4.0, "t4": 5.0}, 2 / 2.75, 5 / 2.75),
    ({"t1": 1.0, "t4": 3.0}, 1 / 3, 3.0)], ids=["all", "steps_left_out"])
def test_a_coarse_step_weighs_the_mean_of_its_original_steps(monkeypatch, given, first, last):
    """Mean 1 over the four original steps (11 / 4 = 2.75): the first three give 2 / 2.75, the last 5 / 2.75.  A step without a value weighs 0:
    1, 0, 0, 3 have mean 1 and give 1/3 and 3.  Weight times hours: 3 * 1/3 + 2 * 3 = 7, as 1 * 1 + 2 * 3."""
    monkeypatch.setattr(_Coarse, "timeset_weights", {"ts": given})
    weights = StepWeights(_Solves, _Coarse, None)
    rows = weights.complete_frame("s").rows()
    assert [row[:2] for row in rows] == [("p1", "t1"), ("p1", "t4")]
    assert [float(w) for _p, _t, w in rows] == pytest.approx([first, last], rel=1e-15)


@pytest.mark.solver
def test_rolls_at_a_period_change_get_their_own_periods(tmp_path_factory, calculations):
    """Six rolls over two periods of 72 h, a day each with a 36 h window: the third looks 12 h into p2025.  The
    scaling has a row per period in use, so the roll over the change has its own."""
    url, scenario = make_db(tmp_path_factory, alt="isr_two", base_chain=COAL_ROLL_CHAIN, values=(
        SCALED + FULLYEAR_DAY_ROLLS + fullyear_first_periods(2, ("dispatch_fullYear_roll",))))
    assert len(run(tmp_path_factory, url, scenario)) == 6
    assert calculations == [["p2020"], ["p2020", "p2025"], ["p2025"]]


@pytest.mark.solver
def test_nested_rolls_do_not_displace_the_outer_solve(tmp_path_factory, calculations):
    """The rolls of the storage solve and the dispatch rolls they contain alternate: one calculation for each of the
    three solves, as each keeps its own."""
    from tests.engine.test_reduce_detail_chains import NESTED
    url, scenario = make_db(tmp_path_factory, alt="isr_nest", base_chain=NESTED,
                            values=NESTED_ROLLS + fullyear_first_periods(1))
    steps = run(tmp_path_factory, url, scenario)
    order = ["storage" if "storage" in name else "dispatch" if "dispatch" in name else "invest" for name in steps]
    assert order == ["invest", *["storage", "dispatch", "dispatch"] * 3]
    assert calculations == [["p2020"]] * 3


def _multiplier(provider) -> float:
    return _cell(_frames._inflow_scaling_outputs(INP, SDD, provider)[MULTIPLIER], ("annN", "d1"))


def _weigh(provider, rows: dict[str, float]) -> None:
    provider.put("solve_data/complete_timestep_weight", pl.DataFrame(
        {"period": ["d1"] * len(rows), "time": list(rows), "weight": [str(w) for w in rows.values()]},
        schema={"period": pl.Utf8, "time": pl.Utf8, "weight": pl.Utf8}))


def test_solves_with_other_weights_get_their_own_scaling(calculations):
    """Two solves on one Provider, inflow 10 and 30 in half a year, ``annual_flow`` 80.  The multiplier is
    0.5 * 80 / sum(inflow * weight): weights 1 and 1 give 40 / 40 = 1, weights 1 and 3 give 40 / 100 = 0.4."""
    provider, _times = _provider(weights=None, inflow=[10.0, 30.0], annual_flow=80.0, cpsoy=0.5)
    for weights, expected, count in (((1.0, 1.0), 1.0, 1), ((1.0, 1.0), 1.0, 1), ((1.0, 3.0), 0.4, 2),
                                     ((1.0, 3.0), 0.4, 2), ((1.0, 1.0), 1.0, 3)):
        _weigh(provider, dict(zip(("t1", "t2"), weights)))
        assert _multiplier(provider) == pytest.approx(expected, abs=1e-12)
        assert len(calculations) == count


def test_a_changed_annual_flow_is_a_new_scaling(calculations):
    """The next solve asks for 160 instead of 80: 0.5 * 160 / 40 = 2."""
    provider, _times = _provider(weights=None, inflow=[10.0, 30.0], annual_flow=80.0, cpsoy=0.5)
    assert _multiplier(provider) == pytest.approx(1.0, abs=1e-12)
    provider.put("solve_data/pdNode", pl.DataFrame(
        {"node": ["annN"], "param": ["annual_flow"], "period": ["d1"], "value": [160.0]}))
    assert _multiplier(provider) == pytest.approx(2.0, abs=1e-12)
    assert len(calculations) == 2


def test_solves_that_alternate_on_one_provider_keep_their_own(calculations):
    """The stages of a market design share a Provider and their rolls alternate: weights 1 and 1 give the one a
    multiplier of 1, weights 1 and 3 give the other 0.4, calculated once each."""
    provider, _times = _provider(weights=None, inflow=[10.0, 30.0], annual_flow=80.0, cpsoy=0.5)
    for _roll in range(3):
        for solve, last_weight, expected in (("uc", 1.0, 1.0), ("dispatch", 3.0, 0.4)):
            _weigh(provider, {"t1": 1.0, "t2": last_weight})
            out = _frames._inflow_scaling_outputs(INP, SDD, provider, solve)
            assert _cell(out[MULTIPLIER], ("annN", "d1")) == pytest.approx(expected, abs=1e-12)
    assert len(calculations) == 2


def test_the_kept_scaling_goes_with_its_provider():
    provider, _times = _provider(weights=None, inflow=[10.0, 30.0], annual_flow=80.0, cpsoy=0.5)
    out = weakref.ref(_frames._inflow_scaling_outputs(INP, SDD, provider)[MULTIPLIER])
    gc.collect()
    assert out() is not None
    del provider
    gc.collect()
    assert out() is None


DISPATCH = "dispatch_fullYear_roll"
#: 72 h in solve steps of 6 h.  The first hour of each step weighs 10 and the others 1 in the first 36 h (mean 2.5), all 1
#: in the last 36 h: over the 12 steps (mean 1.75) the weights are 10/7 and 4/7.  The inflow is -100 an hour, then -200:
#: -600 and -1200 a step.  Weighted sum: 6 * 600 * 10/7 + 6 * 1200 * 4/7 = 64800/7.
HOUR_WEIGHTS = {t: 10.0 if i % 6 == 0 else 1.0 for i, t in enumerate(TIMESTEPS[:36])}
FIRST, LAST = TIMESTEPS[:36:6], TIMESTEPS[36::6]
#: method: (annual_flow * 72 / 8760, inflow of a step in the first and in the last 36 h)
COARSE = {
    # twice the weighted sum
    "scale_to_annual_flow": (2 * 64800 / 7, -1200.0, -2400.0),
    # the timeset is the whole timeline, so the same
    "scale_in_proportion": (2 * 64800 / 7, -1200.0, -2400.0),
    # peak -500 an hour against -200: 2.5 (1 + c) v + 500 c * 6; with c = 0.5 a step has 3.75 * -600 + 1500 = -750 and
    # 3.75 * -1200 + 1500 = -3000 (the peak), weighted 6 * 750 * 10/7 + 6 * 3000 * 4/7 = 117000/7
    "scale_to_annual_and_peak_flow": (117000 / 7, -750.0, -3000.0),
}


@pytest.mark.solver
@pytest.mark.parametrize("rolling", [False, True], ids=["single_solve", "rolls"])
@pytest.mark.parametrize("method", COARSE)
def test_coarse_steps_weigh_the_mean_of_their_hours(tmp_path_factory, method, rolling):
    """The scaling, the costs and the results use the mean weight of the hours of a solve step, not the first one's (10
    of 5.5: 20/11 and 2/11), and *scale_to_annual_flow* divides by the weighted flow."""
    energy, early, late = COARSE[method]
    values = [["node", "west", "inflow_method", b64(method)],
              ["node", "west", "annual_flow", b64(energy * 8760 / 72)], ["node", "west", "peak_inflow", b64(-500.0)],
              ["node", "west", "inflow", time_map(dict.fromkeys(TIMESTEPS[:36], -100.0), -200.0)],
              ["timeset", "fullYear", "timeset_weights", time_map(HOUR_WEIGHTS, 1.0)],
              *fullyear_first_periods(1, (DISPATCH,)), ["solve", DISPATCH, "new_stepduration", b64(6.0)],
              *([["solve", DISPATCH, "rolling_solve_jump", b64(24.0)],
                 ["solve", DISPATCH, "rolling_solve_horizon", b64(24.0)]] if rolling else
                [["solve", DISPATCH, "solve_mode", b64("single_solve")]])]
    url, scenario = make_db(tmp_path_factory, alt="isr_coarse", base_chain=COAL_ROLL_CHAIN, values=values)
    steps = run(tmp_path_factory, url, scenario)
    assert len(steps) == (3 if rolling else 1)
    inflow, weight = {}, []
    for step in steps.values():
        inflow |= {t: v for n, t, v in utf8(step.flex_data.p_inflow.frame).select("n", "t", "value").iter_rows()
                   if n == "west"}
        weight.append({t: v for t, v in utf8(step.flex_data.p_timestep_weight.frame).select("t", "value").iter_rows()})
    assert inflow == pytest.approx({**dict.fromkeys(FIRST, early), **dict.fromkeys(LAST, late)}, rel=1e-9)
    # every roll has the weights of the complete solve, so the rolls together have annual_flow
    weights = {t: w for of_roll in weight for t, w in of_roll.items()}
    assert weights == pytest.approx({**dict.fromkeys(FIRST, 10 / 7), **dict.fromkeys(LAST, 4 / 7)}, rel=1e-9)
    assert sum(inflow[t] * weights[t] for t in inflow) == pytest.approx(-energy, rel=1e-9)
