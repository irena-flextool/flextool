"""A storage with a fixed start and end gives no energy for being built, whatever its storage_binding_method.

With *fix_start_end* a storage starts at ``storage_state_start`` × its capacity, also the capacity that the solve builds in the
start period.  Where ``storage_state_end`` is lower, each MWh built would then give the difference for nothing.  The matching end
(storage_state_end_match_share) asks for it back: the level at the end is at least the start share of what was built.  It
used to hold for bind_forward_only only; the blocks of a *bind_intraperiod_blocks* storage chain forward too.

One tank (units of 100 MWh) with a start share of 0.6 and an end share of 0.4 over the steps t01..t16 (1 h each).  Its charger is
never available, so all it delivers is start energy.  Its load, over t09..t12, costs 10 000 per MWh not served; 16 steps stand
for a year and each period for 5 years, so 1 MWh in every period of the model weighs 8760 / 16 · 5 = 2737.5 MWh.  Building
costs 1 CUR/MWh, paid as an annuity in advance over 20 years at 5 %, 5 of them in the period.

By hand, with E MWh of existing and x MWh of built capacity:
  the end share is a pin:              S_end = 0.4 · (E + x)
  the matching end:                    S_end ≥ 0.6 · x           so  x ≤ 0.4 · E / (0.6 − 0.4) = 2 · E
  the tank delivers                    0.6 · (E + x) − S_end = 0.2 · (E + x)  ≤  0.6 · E, the start energy of what exists.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import utf8
from tests.engine.test_rolling_storage_scopes import arr, levels, run, tmap

pytestmark = pytest.mark.solver

METHODS = ("bind_forward_only", "bind_intraperiod_blocks")
NOT_SERVED = 10000.0 * 8760.0 / 16.0 * 5.0                              # CUR per MWh of load
BUILT = 5.0 * 0.05 / (1.0 - 1.05 ** -20) / 1.05                         # CUR per MWh of storage
TANK = dict(storage_start_end_method="fix_start_end", storage_state_start=0.6, storage_state_end=0.4,
            invest_method="invest_total", invest_max_total=1000.0, invest_cost_energy=0.001, discount_rate=0.05,
            lifetime_technical=20.0, lifetime_method="reinvest_choice")


def _solve(periods: tuple[str, ...], **extra) -> dict:
    return {"solve_mode": "single_solve", "period_timeset": tmap(dict.fromkeys(periods, "full"), "period"),
            "years_represented": tmap(dict.fromkeys(periods, 5.0), "period"), "invest_periods": arr(list(periods)),
            "realized_periods": arr(list(periods)), **extra}


def _run(tmp_path, solves: dict, method: str, *, existing: float, load: float, **tank) -> dict:
    """``existing`` MWh of storage; ``load`` MWh in each period."""
    return run(tmp_path, solves, gen={}, load={t: load / 4.0 for t in ("t09", "t10", "t11", "t12")},
               tank={**TANK, "number_of_existing_storages": existing / 100.0, "storage_binding_method": method, **tank})


def _mwh(step, var: str) -> dict[str, float]:
    """{period: MWh} of the capacity decision ``var``, without the zeros."""
    rows = utf8(step.solution.value(var)).filter(pl.col("n") == "tank").select(pl.nth(-2), "value").iter_rows()
    return {d: 100.0 * v for d, v in rows if abs(v) > 1e-9}


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("existing, load, built, end, cost", [
    # Nothing exists, so nothing can be built: the whole load of 20 MWh is missing.  (Each MWh built used to give
    # 0.2 MWh to a block storage: 100 MWh served the load for 38 CUR.)
    pytest.param(0.0, 20.0, {}, 0.0, 547_500_000.0, id="nothing_exists"),
    # x = 2 · 100 = 200 MWh: the tank delivers 0.2 · 300 = 60 of 80 MWh.  (A block storage built 300 MWh and served all.)
    pytest.param(100.0, 80.0, {"p1": 200.0}, 120.0, 547_500_000.0 + 200.0 * BUILT, id="100_MWh_exist"),
])
def test_built_storage_returns_its_start_energy(tmp_path, method, existing, load, built, end, cost) -> None:
    step = _run(tmp_path, {"sol": _solve(("p1",))}, method, existing=existing, load=load)["sol"]
    assert _mwh(step, "v_invest_n") == pytest.approx(built, abs=1e-4)
    assert levels(step)[("p1", "t16")] == pytest.approx(end, abs=1e-4)
    assert step.solution.obj == pytest.approx(cost, abs=0.1)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("tank", [
    pytest.param({}, id="built_in_either_period"),
    pytest.param({"invest_method": "invest_retire_no_limit"}, id="built_and_retired"),
])
def test_storage_of_a_later_period_gives_no_energy(tmp_path, method, tank) -> None:
    """Two periods with a load of 80 MWh each, 100 MWh exist.  Capacity built in p2 comes without energy and raises the end
    pin; capacity built in p1 and retired in p2 must return its start too.  So the tank delivers at most the start
    energy of what exists, 0.6 · 100 = 60 of 160 MWh.  It gets there by building 200 MWh in p1 (a pin of 0.4 · 300 and
    0.6 · 200 are both 120 MWh), or by retiring the 100 MWh in p2, which costs nothing: the pin is then 0."""
    step = _run(tmp_path, {"sol": _solve(("p1", "p2"))}, method, existing=100.0, load=80.0, **tank)["sol"]
    can_retire = bool(tank)
    assert _mwh(step, "v_invest_n") == pytest.approx({} if can_retire else {"p1": 200.0}, abs=1e-4)
    assert levels(step)[("p2", "t16")] == pytest.approx(0.0 if can_retire else 120.0, abs=1e-4)
    # The costs are not discounted (no discount rate in the model): the two periods weigh the same.
    assert step.solution.obj == pytest.approx(100.0 * NOT_SERVED + (0.0 if can_retire else 200.0 * BUILT * 2.0), abs=0.5)


@pytest.mark.parametrize("method", METHODS)
def test_a_solve_short_of_the_model_end_names_the_storage(tmp_path, coded_log, method) -> None:
    """Two investment solves, one per period: the first does not hold the end of the model, so it cannot ask for the start energy
    back; it says so."""
    _run(tmp_path, {"a": _solve(("p1",)), "b": _solve(("p2",))}, method, existing=0.0, load=20.0)
    named = [line for line in coded_log().splitlines() if line.endswith("[W-0535]")]
    assert len(named) == 1 and "('tank')" in named[0]
