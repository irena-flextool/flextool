"""The storage's marginal investment value ``dual_invest_effective_storage_d_e`` (CUR/kWh, positive: more capacity
would lower the cost) against the objective it predicts.

Model: ``tests/model/test_round_trip_storage.py``'s R3 (8 steps; cheap 10 CUR/MWh in the first four, a load of 10 MW
in the last four) with ``peak`` (100 CUR/MWh) available throughout, so the storage saves the price difference on what
it shifts.  The storage (E 100 MWh, F 100 MW per unit, ``invest_period``, lifetime 20 a) is either a ``round_trip``
storage whose flow capacity is tied to the energy (``invest_cost_energy`` only), or its twin, a
``node_is_the_storage`` storage on node ``bat`` charged through connection ``link`` (100 MW existing).

- Capped: ``invest_max_period`` 20 MWh at an invest cost of 1 CUR/kWh, well below the value of the 44.4 MWh the load
  would take, so it invests 20.  The objective is ``v_obj`` (CUR).  One more MWh of the cap lowers the objective by the marginal value: dual =
  (obj(20) − obj(21)) / 1 MWh / 1000 (per kWh).  Before, the dual sat on the parallel units cap
  (``maxInvest_var_bound_n``), which the output did not read: 0.
- Not built (round_trip): ``invest_cost_energy`` 1e7 CUR/kWh.  Forcing 1 MWh in (``invest_min_period``) raises the
  objective by minus the value: dual ≈ (obj(0) − obj(forced 1)) / 1000 (``invest_max_period`` 1000 MWh binds
  neither; the unbuilt optimum is degenerate, so the reduced cost bounds the change from one side).  Before, the tie
  (``storageInvestTie``) carried the reduced cost to the flow part, which the storage's value did not count: 0.
"""
from __future__ import annotations

import math

import pytest

from tests._support.result_frames import read_lean_parquet
from tests.engine._unit_db import RunCache, b64, write_run_outputs
from tests.model.test_round_trip_storage import R3_BASE, _base, _round_trip, _twin
from tests.process_outputs.test_round_trip_tables import _table

pytestmark = pytest.mark.solver

_RUNS = RunCache()
BASE = {**R3_BASE, "peak": True}
# lifetime_method reinvest_automatic: the default before data version 86, which these cases were written for.
SIZES = dict(unit_size_energy=100.0, unit_size_flow=100.0, lifetime_technical=20.0,
             lifetime_method="reinvest_automatic")


def _storage(kind: str, **params):
    if kind == "round_trip":
        return _round_trip(invest_method="invest_period", **SIZES, **params)
    return _twin(energy=100.0, flow=100.0, count=0.0, connection={"existing": 1.0}, invest_method="invest_period",
                 lifetime_technical=20.0, lifetime_method="reinvest_automatic", storage_state_start=0.0, **params)


def _solve(tmp_path_factory, name: str, part, outputs: bool = False):
    """``(objective in CUR (``v_obj``), the storage's dual in p2020 or None)``."""
    base = _base(**BASE)
    steps, wf, scen = _RUNS.get(tmp_path_factory, alt=name, values=base[1] + part[1], base_chain=["init"],
                                entities=base[0] + part[0], results=True)
    (path,) = (wf / "output_raw").glob("v_obj__*.parquet")
    objective = float(read_lean_parquet(path).iloc[0, 0])
    if not outputs:
        return objective, None
    folder = write_run_outputs(steps, wf, scen, tmp_path_factory.mktemp(f"{name}_out"))
    duals = _table(folder, "dual_invest_effective_storage_d_e")
    return objective, float(duals.iloc[0, 0])


@pytest.mark.parametrize("kind, storage", [("round_trip", "S"), ("twin", "bat")])
def test_capped_storage_value_is_the_objective_change(tmp_path_factory, kind, storage) -> None:
    obj20, dual = _solve(tmp_path_factory, f"cap20_{kind}", _storage(kind, invest_max_period=20.0,
                                                                     invest_cost_energy=1.0), outputs=True)
    obj21, _ = _solve(tmp_path_factory, f"cap21_{kind}", _storage(kind, invest_max_period=21.0, invest_cost_energy=1.0))
    assert obj20 - obj21 > 1.0
    assert dual == pytest.approx((obj20 - obj21) / 1000.0, rel=1e-6)


def test_unbuilt_tied_storage_value_is_the_objective_change(tmp_path_factory) -> None:
    obj0, dual = _solve(tmp_path_factory, "unbuilt", _storage("round_trip", invest_cost_energy=1e7,
                                                              invest_max_period=1000.0), outputs=True)
    obj1, _ = _solve(tmp_path_factory, "forced", _storage("round_trip", invest_cost_energy=1e7,
                                                         invest_max_period=1000.0, invest_min_period=1.0))
    assert obj1 - obj0 > 1.0
    # The unbuilt optimum is degenerate (the storage's flows are all 0), so the reduced cost is a bound on the
    # objective change rather than equal to it: forcing capacity in costs at least -dual per kWh (the dual stays
    # feasible with the floor's multiplier at the reduced cost), and here nearly exactly that.
    assert dual >= (obj0 - obj1) / 1000.0
    assert dual == pytest.approx((obj0 - obj1) / 1000.0, rel=1e-3)


@pytest.mark.parametrize("second_solve", [True, False], ids=["with_prices", "without_prices"])
def test_a_tied_storage_in_a_solve_with_integers(tmp_path_factory, monkeypatch, second_solve) -> None:
    """The unbuilt storage again, with integer start-ups of ``cheap``.  Its value is nearly all investment cost (1e7 CUR/kWh), which the units online do not change: that of the linear solve.
    Where the solve with the integers fixed fails it is not known, neither that of its state nor that of the flow tied to it."""
    from flextool.engine.solve._orchestration import _fixed_integers

    def fails(_sol):
        raise RuntimeError("no solution")

    if not second_solve:
        monkeypatch.setattr(_fixed_integers, "_solve", fails)
        monkeypatch.setitem(globals(), "_RUNS", RunCache())        # the other case has the same input
    entities, values = _storage("round_trip", invest_cost_energy=1e7, invest_max_period=1000.0)
    integers = [["unit", "cheap", "startup_method", b64("integer")], ["unit", "cheap", "min_load", b64(0.0005)]]
    _, dual = _solve(tmp_path_factory, f"unbuilt_mip_{second_solve}", (entities, values + integers), outputs=True)
    if not second_solve:
        assert math.isnan(dual)
        return
    obj0, _ = _solve(tmp_path_factory, "unbuilt", _storage("round_trip", invest_cost_energy=1e7, invest_max_period=1000.0))
    obj1, _ = _solve(tmp_path_factory, "forced", _storage("round_trip", invest_cost_energy=1e7, invest_max_period=1000.0, invest_min_period=1.0))
    assert dual == pytest.approx((obj0 - obj1) / 1000.0, rel=1e-3)
