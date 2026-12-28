"""The inflow scaling is calculated once for the rolls that need the same one, and anew for every other.

The scaling reads solve-level data, except ``timestep_weight``, which holds the steps of the roll.  A step without a
row there weighs 1, so rows of weight 1 do not count (``_frames._weights_that_count``).
"""
from __future__ import annotations

import gc
import weakref
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.preprocess.emit._inflow_scaling import _frames
from tests.engine._unit_db import (
    COAL_ROLL_CHAIN, FULLYEAR_DAY_ROLLS, b64, fullyear_first_periods, make_db, run, time_map)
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
    """Three rolls of one period; ``timeset_weights`` that are the same for every step weigh each step 1."""
    values = SCALED + FULLYEAR_DAY_ROLLS + fullyear_first_periods(1, ("dispatch_fullYear_roll",))
    if weights is not None:
        values.append(["timeset", "fullYear", "timeset_weights", time_map({}, weights)])
    url, scenario = make_db(tmp_path_factory, alt="isr_one", base_chain=COAL_ROLL_CHAIN, values=values)
    assert len(run(tmp_path_factory, url, scenario)) == 3
    assert calculations == [["p2020"]]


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
    provider.put("solve_data/timestep_weight", pl.DataFrame(
        {"period": ["d1"] * len(rows), "time": list(rows), "weight": [str(w) for w in rows.values()]},
        schema={"period": pl.Utf8, "time": pl.Utf8, "weight": pl.Utf8}))


def test_solves_with_other_weights_get_their_own_scaling(calculations):
    """Two solves on one Provider, inflow 10 and 30 in half a year, ``annual_flow`` 80.  The multiplier is
    0.5 * 80 / sum(inflow * weight): weights 1 and 1 give 40 / 40 = 1, weights 1 and 3 give 40 / 100 = 0.4."""
    provider, _times = _provider(weights=None, inflow=[10.0, 30.0], annual_flow=80.0, cpsoy=0.5)
    _weigh(provider, {"t1": 1.0})
    assert _multiplier(provider) == pytest.approx(1.0, abs=1e-12)
    _weigh(provider, {"t2": 1.0})                  # the next roll: another step, which weighs 1 too
    assert _multiplier(provider) == pytest.approx(1.0, abs=1e-12)
    assert len(calculations) == 1
    _weigh(provider, {"t1": 1.0, "t2": 3.0})
    assert _multiplier(provider) == pytest.approx(0.4, abs=1e-12)
    _weigh(provider, {"t2": 3.0})                  # t1 weighs 1 with or without its row
    assert _multiplier(provider) == pytest.approx(0.4, abs=1e-12)
    assert len(calculations) == 2
    _weigh(provider, {"t1": 1.0, "t2": 1.0})
    assert _multiplier(provider) == pytest.approx(1.0, abs=1e-12)
    assert len(calculations) == 3


def test_a_changed_annual_flow_is_a_new_scaling(calculations):
    """The next solve asks for 160 instead of 80: 0.5 * 160 / 40 = 2."""
    provider, _times = _provider(weights=None, inflow=[10.0, 30.0], annual_flow=80.0, cpsoy=0.5)
    assert _multiplier(provider) == pytest.approx(1.0, abs=1e-12)
    provider.put("solve_data/pdNode", pl.DataFrame(
        {"node": ["annN"], "param": ["annual_flow"], "period": ["d1"], "value": [160.0]}))
    assert _multiplier(provider) == pytest.approx(2.0, abs=1e-12)
    assert len(calculations) == 2


def test_weights_do_not_count_without_a_scaling_method(calculations):
    provider, _times = _provider(weights=None, inflow=[10.0, 30.0], annual_flow=80.0, cpsoy=0.5,
                                 method="use_original")
    for rows in ({"t1": 0.5}, {"t2": 1.5}):
        _weigh(provider, rows)
        assert _frames._inflow_scaling_outputs(INP, SDD, provider)[MULTIPLIER].height == 0
    assert len(calculations) == 1


def test_the_last_weight_of_a_step_counts():
    """A step with two rows has the weight of the last one, also when that is 1."""
    rows = pl.DataFrame({"period": ["d1"] * 3, "time": ["t1", "t1", "t2"], "weight": ["0.5", "1", "3"]})
    methods = pl.DataFrame({"node": ["n"], "method": ["scale_to_annual_flow"]})
    assert _frames._weights_that_count(rows, methods).rows() == [("d1", "t2", "3")]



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
