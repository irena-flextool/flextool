"""The built-in storage methods' efficiency and availability (data version 85): a round trip loses the square root of
``efficiency`` each way, a one-way storage (``charge_only``, ``discharge_only``) all of it on its one way, and
``availability`` is the availability of the flow (power) capacity: it scales the flow capacity and the state profiles,
never the energy capacity.

The base is ST-3a's (``tests/model/test_round_trip_storage.py``): ``tests.json`` alternative ``init``, the timeset cut
to the first steps (1 h each), balance node ``elec`` (penalties 10 000 CUR/MWh), unit ``cheap`` (10 CUR/MWh, where
available) and unit ``peak`` (100 CUR/MWh, 200 MW).  The storage ``S`` sits on ``elec``.
"""
from __future__ import annotations

import pytest

from tests.engine._unit_db import RunCache
from tests.model.test_round_trip_storage import _base, _flows, _round_trip, _value
from tests.model.test_storage_flow_links import _profile

_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _run(tmp_path_factory, base, part, name: str, extra: tuple[list, list] = ([], [])):
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=name, values=base[1] + part[1] + extra[1],
                                  base_chain=["init"], entities=base[0] + part[0] + extra[0])
    return list(steps.values())[-1]


# ── one-way efficiency ───────────────────────────────────────────────────────────────────────────────────────────
#
# discharge_only, efficiency 0.9, full at the start (E 100 MWh, F 200 MW, not binding): 1 step, elec -200.  Every
# stored MWh gives 0.9 at elec and saves 100, so the storage empties: 100 MWh taken from the state give 90 MWh at elec;
# peak 110.  (A round trip of 0.9 would lose only sqrt(0.9) = 0.949 on the way out: 94.87.)
# charge_only, efficiency 0.8, empty (E 100, F 200): 1 step, elec +100 with no other outlet (a spill costs 10 000).
# The storage takes the whole surplus: 100 MWh drawn from elec store 80 MWh; no spill.


@pytest.mark.solver
def test_discharge_only_loses_its_efficiency_on_the_way_out(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, _base(1, [-200.0]),
                _round_trip(unit_size_energy=100.0, unit_size_flow=200.0, number_of_existing_storages=1.0,
                            storage_method="discharge_only", efficiency=0.9, storage_state_start=1.0),
                "sm_discharge_only")
    flows = _flows(step)
    assert flows[("S|flow", "S|state", "elec")][0] == pytest.approx(90.0, abs=1e-6)
    assert flows[("peak", "peak", "elec")][0] == pytest.approx(110.0, abs=1e-6)
    assert _value(step, "v_state", n="S|state")[0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.solver
def test_charge_only_loses_its_efficiency_on_the_way_in(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, _base(1, [100.0], peak=False),
                _round_trip(unit_size_energy=100.0, unit_size_flow=200.0, number_of_existing_storages=1.0,
                            storage_method="charge_only", efficiency=0.8),
                "sm_charge_only")
    assert _flows(step)[("S|flow", "elec", "S|state")][0] == pytest.approx(80.0, abs=1e-6)
    assert _value(step, "v_state", n="S|state")[0] * 100.0 == pytest.approx(80.0, abs=1e-6)
    assert _value(step, "vq_state_down", n="elec")[0] == pytest.approx(0.0, abs=1e-9)


# ── availability: the flow (power) capacity, not the energy ─────────────────────────────────────────────────────
#
# E 100 MWh, F 50 MW, efficiency 1, round_trip_combined_limit, empty at the start, availability 0.5; 8 steps: cheap in
# t1-t4, elec -80 in t5-t8 (peak covers the rest).  Each stored MWh saves 90.  Charge and discharge are each at most
# 0.5 x 50 = 25 MW, while the whole 100 MWh stays usable: 25 MWh charged in each of t1-t4 fills the storage (100 MWh)
# and 25 MW discharged in each of t5-t8 empties it (peak 55 each).

ENERGY_BASE = dict(steps=8, inflow=[0.0] * 4 + [-80.0] * 4, cheap_avail=[1.0] * 4 + [0.0] * 4)


@pytest.mark.solver
def test_availability_limits_the_flow_and_leaves_the_energy_usable(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, _base(**ENERGY_BASE), _round_trip(**AVAIL), "sm_availability_energy")
    flows = _flows(step)
    assert flows[("S|flow", "elec", "S|state")][:4] == pytest.approx([25.0] * 4, abs=1e-6)
    assert flows[("S|flow", "S|state", "elec")][4:] == pytest.approx([25.0] * 4, abs=1e-6)
    assert flows[("peak", "peak", "elec")][4:] == pytest.approx([55.0] * 4, abs=1e-6)
    assert _value(step, "v_state", n="S|state")[3] * 100.0 == pytest.approx(100.0, abs=1e-6)


# With a state profile:
# E 100 MWh, F 50 MW, efficiency 1, round_trip_combined_limit, empty at the start, availability 0.5; 5 steps: cheap in
# t1-t3, elec -80 in t4-t5 (peak covers the rest).  Each stored MWh saves 90.
#   The flow: charge and discharge each at most 0.5 x 50 = 25 MW: 25 into elec in t4 and t5 (peak 55 each).
#   The energy: with a state profile upper_limit 1, the state is at most 1 x 0.5 x 100 = 50 MWh: 50 MWh charged over
#   t1-t3 (any split, at most 25 per step) and 50 discharged.

AVAIL_BASE = dict(steps=5, inflow=[0.0, 0.0, 0.0, -80.0, -80.0], cheap_avail=[1.0, 1.0, 1.0, 0.0, 0.0])
AVAIL = dict(unit_size_energy=100.0, unit_size_flow=50.0, number_of_existing_storages=1.0, efficiency=1.0,
             availability=0.5)


@pytest.mark.solver
def test_availability_scales_the_flow_capacity_and_the_state_profile(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, _base(**AVAIL_BASE), _round_trip(**AVAIL), "sm_availability",
                _profile("storage__profile", ["S", "f"], [1.0] * 5, "upper_limit", "state"))
    flows = _flows(step)
    charge, discharge = flows[("S|flow", "elec", "S|state")], flows[("S|flow", "S|state", "elec")]
    assert max(charge[:3]) <= 25.0 + 1e-6
    assert sum(charge[:3]) == pytest.approx(50.0, abs=1e-6)
    assert discharge[3:5] == pytest.approx([25.0, 25.0], abs=1e-6)
    assert flows[("peak", "peak", "elec")][3:5] == pytest.approx([55.0, 55.0], abs=1e-6)
    assert max(_value(step, "v_state", n="S|state")) * 100.0 == pytest.approx(50.0, abs=1e-6)


def test_a_stochastic_availability_is_an_error_on_a_built_in_storage() -> None:
    """The connection takes the storage's availability, and a connection's takes no stochastic time."""
    from spinedb_api import Map

    from flextool.engine.input._solve_state import FlexToolConfigError
    from flextool.engine.input._storage_view import build_storage_view

    stochastic = Map(["b1"], [Map(["t0001"], [Map(["t0001"], [0.5], index_name="time")], index_name="analysis_time")],
                     index_name="branch")
    with pytest.raises(FlexToolConfigError, match="storage S: a built-in storage's availability takes"):
        build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": "round_trip_combined_limit"},
                           node_types={"elec": "balance"}, unit_sizes={"S": 100.0},
                           values={"unit_size_flow": {"S": 50.0}, "availability": {"S": stochastic}}, defaults={},
                           warn=False)
