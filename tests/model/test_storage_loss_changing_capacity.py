"""A storage with a self_discharge_loss whose built capacity is retired, or whose life is extended, in a later period.

The start energy of such a storage (storage_state_start, or the baseline of a max holding time, × the capacity in service)
stands in the balance of one step only: the solve's first step, or the first step of the period where the baseline moves.
The parts of the retired built capacity (v_divested_built_n) and of the extended capacity (v_extended_n) used to stand
in every step of their period when the storage has a loss: a retirement drained the storage hour by hour, an extension
filled it.

Every case solves p2020 and p2025 (hourly steps t0001...; ``test_storage_holding``: node ``elec`` with a demand of 100 MW, unit
``gen`` of 200 MW at 30 CUR/MWh, a storage of units of 100 MWh and 30 MW at 11 CUR/MWh each way) with a loss of 0.05 per hour.
A cycle never pays, so the storage charges only what it must, as late as it may.  By hand, with h = ln 1.05 per step: a
step without a flow leaves S / 1.05; a step at a steady level S loses and charges h · S.
"""
from __future__ import annotations

import math

import polars as pl
import pytest

from tests.engine._unit_db import RunCache, b64, utf8
from tests.model.test_storage_holding import COST, TWO_PERIODS, _model, _storage

pytestmark = pytest.mark.solver

_RUNS = RunCache()
STATE = "S|state"
H = math.log(1.05)


def _pmap(p2020: float, p2025: float) -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [["p2020", p2020], ["p2025", p2025]]}, "map")


#: 0.5 × the capacity in service is the level to be at (max holding time 1 h: no shift lasts).
HOLDING = dict(storage_state_reference_value=0.5, storage_max_advance_time=1.0, storage_max_delay_time=1.0)
#: Building costs next to nothing, extending the life less than building.
BOUNDED = dict(lifetime_method="reinvest_choice", tie_energy_power_ratio_method="tie_by_unit_size", discount_rate=0.05)

CASES = {
    # Builds 300 MWh in p2020 and retires 100 in p2025, starts at 0.5 · 300 = 150 and must return the start of the built
    # capacity, 150 of the 200 MWh left (storage_state_end_match_share).  Three steps idle: 150 / 1.05 = 142.857143,
    # 136.054422 and, over the retirement, 129.575640; the last step charges up to 150.
    "fix_start_retired": (2, dict(
        storage_start_end_method="fix_start", storage_state_start=0.5, number_of_existing_storages=0.0,
        invest_method="invest_retire_period", invest_min_period=_pmap(300.0, 0.0), invest_max_period=_pmap(300.0, 0.0),
        retire_min_period=_pmap(0.0, 100.0), retire_max_period=_pmap(0.0, 100.0), invest_cost_energy=0.01,
        lifetime_technical=20.0, **BOUNDED), [142.857143, 136.054422], [129.575640, 150.0], (300.0, 100.0, 0.0)),
    # Builds 300 MWh in p2020 and keeps 100 in p2025: the baseline falls from 150 to 50.  Before: no solution.
    "holding_retired": (3, dict(
        number_of_existing_storages=0.0, invest_method="cumulative_limits", cumulative_min_capacity=_pmap(300.0, 100.0),
        cumulative_max_capacity=_pmap(300.0, 100.0), invest_cost_energy=0.01, lifetime_technical=20.0,
        **HOLDING, **BOUNDED), [150.0] * 3, [50.0] * 3, (300.0, 200.0, 0.0)),
    # 300 MWh whose life ends with p2020; 200 of them are kept on in p2025 (building costs far more): 150, then 100.
    "holding_extended": (3, dict(
        number_of_existing_storages=3.0, invest_method="cumulative_limits", cumulative_min_capacity=_pmap(300.0, 200.0),
        cumulative_max_capacity=_pmap(300.0, 200.0), invest_cost_energy=1000.0, lifetime_technical=5.0,
        life_extension_cost=0.001, life_extension_years=10.0, **HOLDING, **BOUNDED),
        [150.0] * 3, [100.0] * 3, (0.0, 0.0, 200.0)),
}


def _solve(tmp_path_factory, case: str):
    """``(step, work folder)`` of the case; p2020 is an investment period too, so its capacity is a decision."""
    steps, parameters, *_expected = CASES[case]
    entities, values = _storage(unit_size_energy=100.0, unit_size_flow=30.0, self_discharge_loss=0.05,
                                storage_solve_horizon_method="free", **COST, **parameters)
    model = _model(steps, {"gen": (200, 30.0)})
    periods = b64({"value_type": "str", "index_name": "period", "data": ["p2020", "p2025"]}, "array")
    out, wf, _scenario = _RUNS.get(
        tmp_path_factory, alt=f"loss_cap_{case}", entities=model[0] + entities, base_chain=["init"], results=True,
        values=model[1] + values + TWO_PERIODS + [["solve", "y2020_2day_dispatch", "invest_periods", periods]])
    return list(out.values())[-1], wf


def _by_step(frame: pl.DataFrame, factor: float) -> dict[tuple[str, str], float]:
    return {(d, t): v * factor for d, t, v in frame.select("d", "t", "value").iter_rows()}


def _levels(step) -> dict[tuple[str, str], float]:
    """The storage's level (MWh) at the end of each step."""
    return _by_step(utf8(step.solution.value("v_state")).filter(pl.col("n") == STATE).sort("d", "t"), 100.0)


def _decided(step, var: str) -> float:
    """MWh of the decision ``var`` over both periods."""
    if var not in step.solution._vars:
        return 0.0
    return 100.0 * float(utf8(step.solution.value(var)).filter(pl.col("n") == STATE)["value"].sum())


@pytest.mark.parametrize("case", list(CASES))
def test_the_start_energy_enters_once(tmp_path_factory, case) -> None:
    _steps, _parameters, p2020, p2025, (built, retired, extended) = CASES[case]
    step, _wf = _solve(tmp_path_factory, case)
    assert (_decided(step, "v_invest_n"), _decided(step, "v_divest_built_n"), _decided(step, "v_extend_n")) == (
        pytest.approx(built, abs=1e-6), pytest.approx(retired, abs=1e-6), pytest.approx(extended, abs=1e-6))
    assert list(_levels(step).values()) == pytest.approx(p2020 + p2025, abs=1e-6)


@pytest.mark.parametrize("case", list(CASES))
def test_the_reported_loss_closes_every_step(tmp_path_factory, case) -> None:
    """With the net energy E charged in a step and the level S at its end, the step lost (e^h − 1)·S + E·(1 − (e^h − 1)/h)
    (from S = e^{−h}·S⁻ + (1 − e^{−h})/h·E and loss = S⁻ + E − S): the reported loss is this in every step, without the
    capacity or the start level."""
    from flextool.lean_parquet import read_lean_parquet

    step, wf = _solve(tmp_path_factory, case)
    flows = utf8(step.solution.value("v_flow"))
    size = dict(utf8(step.flex_data.p_unitsize.frame).select("p", "value").iter_rows())
    net: dict[tuple[str, str], float] = {}
    for p, source, sink, d, t, v in flows.select("p", "source", "sink", "d", "t", "value").iter_rows():
        net[(d, t)] = net.get((d, t), 0.0) + v * size[p] * ((sink == STATE) - (source == STATE))
    reported = read_lean_parquet(wf / "output_raw" / f"v_self_discharge__{step.solve_name}.parquet")[STATE]
    assert len(reported) == 2 * CASES[case][0]
    grown = math.exp(H) - 1
    for (d, t), level in _levels(step).items():
        assert reported[(step.solve_name, d, t)] == pytest.approx(
            grown * level + net[(d, t)] * (1 - grown / H), abs=1e-6), (d, t)
