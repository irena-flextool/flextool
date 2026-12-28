"""The inflow scaling of a rolling solve belongs to the complete solve: every roll has the same one, calculated once.

``timeset_weights`` weigh each step by its share of the year (docs/reference/nodes.md, ``inflow_method``), so the sums use
the weights over the steps of the complete solve (``complete_timestep_weight``), not those of the roll
(``timestep_weight``, mean 1 over the steps of the roll).
"""
from __future__ import annotations

import gc
import weakref
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import ActiveTimeEntry
from flextool.engine.preprocess.emit import _solve_writers
from flextool.engine.preprocess.emit._inflow_scaling import _frames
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
    """Three rolls of one period, without ``timeset_weights`` and with (each roll has its own ``timestep_weight``)."""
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


def test_the_complete_weights_of_a_forecast_branch_are_its_period_s():
    """Weights 1, 1, 4 have mean 2 over the three steps of p1: 0.5, 0.5, 2.  Its branch p1_wet has the same; p2 uses a
    timeset without weights and has no rows."""
    frame = _solve_writers.complete_timestep_weight(
        {"p1": _steps("t1", "t2", "t3"), "p2": _steps("t1", "t2", "t3")}, [("p1", "ts"), ("p2", "plain")],
        {"ts": {"t1": 1.0, "t2": 1.0, "t3": 4.0}}, period__branch=[("p1", "p1"), ("p1", "p1_wet"), ("p2", "p2")],
        timestep_weight=pl.DataFrame(), rp_periods=[])
    assert frame.rows() == [(p, t, w) for p in ("p1", "p1_wet") for t, w in (("t1", "0.5"), ("t2", "0.5"), ("t3", "2"))]


def test_the_complete_weights_of_representative_periods_are_the_solve_s():
    """p1 has representative periods, p2 ``timeset_weights`` 1 and 3 (mean 2: 0.5 and 1.5)."""
    solve = pl.DataFrame({"period": ["p1", "p2"], "time": ["t1", "t1"], "weight": ["7", "9"]})
    frame = _solve_writers.complete_timestep_weight(
        {"p1": _steps("t1"), "p2": _steps("t1", "t2")}, [("p1", "rp"), ("p2", "ts")], {"ts": {"t1": 1.0, "t2": 3.0}},
        period__branch=[("p1", "p1"), ("p2", "p2")], timestep_weight=solve, rp_periods=["p1"])
    assert frame.rows() == [("p1", "t1", "7"), ("p2", "t1", "0.5"), ("p2", "t2", "1.5")]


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
