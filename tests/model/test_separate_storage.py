"""Built-in storage ``storage_method = separate`` (data version 85): the hand-derived cases of
``specs/release_4.8.0/st4/spec.md`` and the twins against ``node_is_the_storage`` + a charging and a discharging unit.

The base is ST-3a's (``tests/model/test_round_trip_storage.py``): ``tests.json`` alternative ``init``, the timeset cut to
the first ``steps`` 1-h steps, balance node ``elec`` (penalties 10 000 CUR/MWh), unit ``cheap`` (10 CUR/MWh) and unit
``peak`` (100 CUR/MWh, 200 MW).  The storage ``S`` sits on ``elec`` with its state fixed at the start.

A separate storage charges through its internal unit ``S|charge`` (elec -> ``S|state``) and discharges through
``S|discharge`` (``S|state`` -> elec).  Each unit is measured at its output (D46): ``unit_size_charge`` C is the charge
into the storage, ``unit_size_discharge`` D the discharge into elec.  Charging c draws c / eta_c from elec and
discharging d draws d / eta_d from the storage.  Here E 100 MWh, C 20 MW, D 15 MW, eta_c 0.8, eta_d 0.75.

The objective counts each operating cost times one factor k (the share of the year and the discounting); the tests read
k from H1's known cost and check the other cases relative to it.
"""
from __future__ import annotations

import dataclasses

import polars as pl
import pytest

from tests.engine._unit_db import RunCache, b64, b64_auto, utf8
from tests.model.test_round_trip_storage import R3_BASE, STEPS, _base, _capacity, _flows, _obj, _short_map, _tmap, _value

_RUNS = RunCache()
ETA_C, ETA_D = 0.8, 0.75
SIZES = dict(unit_size_energy=100.0, unit_size_charge=20.0, unit_size_discharge=15.0, number_of_existing_storages=1.0)
NAMES = {"S|charge": "chg", "S|discharge": "dis", "S|state": "bat"}


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _separate(**parameters):
    """``(entities, values)`` of the built-in storage ``S`` on ``elec`` (``separate``)."""
    entities = [["storage", "S", None], ["storage__node", ["S", "elec"], None]]
    raw = {"storage_method": "separate", "charge_efficiency": ETA_C, "discharge_efficiency": ETA_D,
           "storage_start_end_method": "fix_start", "storage_state_start": 0.0, **parameters}
    values = [["storage", "S", k, v if isinstance(v, list) else b64_auto(v)] for k, v in raw.items() if v is not None]
    return entities, values


def _twin(*, energy: float = 100.0, charge: float | None = 20.0, discharge: float | None = 15.0,
          count: float | None = 1.0, eta_c=ETA_C, eta_d=ETA_D, unit: dict | None = None, arc: dict | None = None,
          node: dict | None = None, **storage):
    """``(entities, values)`` of the twin: a ``node_is_the_storage`` storage on node ``bat``, unit ``chg`` (elec ->
    bat, efficiency *eta_c*, unit size *charge*) and unit ``dis`` (bat -> elec, *eta_d*, *discharge*); None leaves
    the unit out.  *unit* values go on both units, *arc* values on both output arcs; *count* None: no existing."""
    from tests.db_utils import storage_rows

    ents, vals = storage_rows("bat", unit_size_energy=energy, number_of_existing_storages=count, pack=b64_auto,
                              described=True, storage_start_end_method="fix_start", **storage)
    entities = [["node", "bat", None], *ents]
    node_raw = {"node_type": "balance", "penalty_method": "off", **(node or {})}
    values = [*(["node", "bat", k, v if isinstance(v, list) else b64_auto(v)] for k, v in node_raw.items()), *vals]
    for name, size, eta, source, sink in (("chg", charge, eta_c, "elec", "bat"), ("dis", discharge, eta_d, "bat",
                                                                                  "elec")):
        if size is None:
            continue
        entities += [["unit", name, None], ["unit__inputNode", [name, source], None],
                     ["unit__outputNode", [name, sink], None]]
        raw = {"efficiency": eta, "virtual_unitsize": size, **({"existing": count} if count is not None else {}),
               **(unit or {})}
        values += [["unit", name, k, v if isinstance(v, list) else b64_auto(v)] for k, v in raw.items()]
        values += [["unit__outputNode", [name, sink], k, b64_auto(v)] for k, v in (arc or {}).items()]
    return entities, values


def _run(tmp_path_factory, base, part, name: str, extra: list | None = None):
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=name, values=base[1] + part[1] + (extra or []),
                                  base_chain=["init"], entities=base[0] + part[0])
    return list(steps.values())[-1]


# ── H1: arbitrage ────────────────────────────────────────────────────────────────────────────────────────────────
#
# 2 steps; elec inflow [0, -80]; cheap only in t1.  A stored MWh costs 10 / 0.8 = 12.5 and is worth 0.75 * 100 = 75 at
# elec.  t1: charge 20 into the storage (C binds), drawing 25 (cheap 25).  t2: discharge 15 at elec (D binds), drawing
# 15 / 0.75 = 20 from the storage: exactly what is stored.  Peak 65.  Cost 25 * 10 + 65 * 100 = 6750.

H1_BASE = dict(steps=2, inflow=[0.0, -80.0], cheap_avail=[1.0, 0.0])
H1_COST = 6750.0
METHODS = ("combined_limit", "simultaneous_allowed", "exclusive_mip")


def _h1(tmp_path_factory, name: str, **storage):
    return _run(tmp_path_factory, _base(**H1_BASE), _separate(**{**SIZES, **storage}), name)


def _k(tmp_path_factory) -> float:
    return _obj(_h1(tmp_path_factory, "h1_combined_limit", charge_discharge_method="combined_limit")) / H1_COST


@pytest.mark.solver
@pytest.mark.parametrize("method", METHODS)
def test_h1_arbitrage(tmp_path_factory, method) -> None:
    step = _h1(tmp_path_factory, f"h1_{method}", charge_discharge_method=method)
    flows = _flows(step)
    assert flows[("S|charge", "elec", "S|state")][:2] == pytest.approx([20.0, 0.0], abs=1e-6)
    assert flows[("S|discharge", "S|state", "elec")][:2] == pytest.approx([0.0, 15.0], abs=1e-6)
    assert flows[("cheap", "cheap", "elec")][:2] == pytest.approx([25.0, 0.0], abs=1e-6)
    assert flows[("peak", "peak", "elec")][:2] == pytest.approx([0.0, 65.0], abs=1e-6)
    assert _obj(step) == pytest.approx(_k(tmp_path_factory) * H1_COST, rel=1e-9)


# ── H2: charging and discharging at once ─────────────────────────────────────────────────────────────────────────
#
# 1 step; elec inflow +20 and no unit, so elec spills 20 + d - c / 0.8 at penalty_down 10 000 unless the storage burns
# energy.  S is full (start 1.0), so it cannot store more: c <= d / 0.75.  It burns c / 0.8 - d.
#   simultaneous_allowed: c 20, d 15 (both sizes bind): burns 10, spill 10.
#   combined_limit: c / 20 + d / 15 <= 1 with c = d / 0.75: 2 d / 15 <= 1, d 7.5, c 10: burns 5, spill 15.
#   exclusive_mip, charge_only, discharge_only: no burning, spill 20.
#   exclusive_mip under reduce_unit_detail_method integers: the binary is left out, as simultaneous_allowed.

H2_SPILL = {"simultaneous_allowed": 10.0, "combined_limit": 15.0, "exclusive_mip": 20.0, "charge_only": 20.0,
            "discharge_only": 20.0}
INTEGERS = [["solve", "y2020_2day_dispatch", "reduce_unit_detail_method", b64("integers", "str")]]


def _h2(tmp_path_factory, method: str, extra: list | None = None, tag: str = ""):
    # A one-way storage has only the size of its direction.
    sizes = {k: v for k, v in SIZES.items() if not (method == "charge_only" and k == "unit_size_discharge"
                                                    or method == "discharge_only" and k == "unit_size_charge")}
    return _run(tmp_path_factory, _base(1, [20.0], peak=False),
                _separate(**sizes, storage_state_start=1.0, charge_discharge_method=method), f"h2_{method}{tag}", extra)


@pytest.mark.solver
@pytest.mark.parametrize("method", list(H2_SPILL))
def test_h2_simultaneous_charge_and_discharge(tmp_path_factory, method) -> None:
    step = _h2(tmp_path_factory, method)
    assert _value(step, "vq_state_down", n="elec")[0] == pytest.approx(H2_SPILL[method], abs=1e-6)


@pytest.mark.solver
def test_h2_combined_limit_with_existing_units_only(tmp_path_factory) -> None:
    """D54: the charging unit has its own invest cost beside invest_cost_energy, but the storage may not invest or
    retire, so both units keep the existing count (one): the row stays, and H2's combined_limit spill 15 holds."""
    step = _run(tmp_path_factory, _base(1, [20.0], peak=False),
                _separate(**SIZES, storage_state_start=1.0, charge_discharge_method="combined_limit",
                          invest_cost_energy=1.0, invest_cost_charge=1.0, invest_method="not_allowed"),
                "h2_combined_existing")
    assert set(utf8(step.flex_data.storage_combined_limit)["p"].to_list()) == {"S|charge", "S|discharge"}
    assert _value(step, "vq_state_down", n="elec")[0] == pytest.approx(15.0, abs=1e-6)


@pytest.mark.solver
def test_h2_combined_limit_flows(tmp_path_factory) -> None:
    flows = _flows(_h2(tmp_path_factory, "combined_limit"))
    assert flows[("S|charge", "elec", "S|state")][0] == pytest.approx(10.0, abs=1e-6)
    assert flows[("S|discharge", "S|state", "elec")][0] == pytest.approx(7.5, abs=1e-6)


@pytest.mark.solver
def test_h2_exclusive_mip_has_one_binary_for_both_units(tmp_path_factory) -> None:
    step = _h2(tmp_path_factory, "exclusive_mip")
    assert set(utf8(step.solution.value("v_exact_forward"))["p"].to_list()) == {"S|charge"}


@pytest.mark.solver
def test_h2_exclusive_mip_relaxed_by_reduce_detail(tmp_path_factory) -> None:
    step = _h2(tmp_path_factory, "exclusive_mip", INTEGERS, "_integers")
    assert _value(step, "vq_state_down", n="elec")[0] == pytest.approx(10.0, abs=1e-6)


# ── H3: investment ties (D48 per part) ───────────────────────────────────────────────────────────────────────────
#
# R3's load: 8 steps; cheap in t1-t4 only; elec -10 in t5-t8 and nothing else supplies it; no existing storage;
# invest_no_limit; invest costs 1.  The plant needs E 40 / 0.75 = 53.33 MWh, a charge of 53.33 / 4 = 13.33 MW into the
# storage and a discharge of 10 MW.
#   sizes 100 / 100 / 100, all three invest costs: each part on its own: E 53.33, C 13.33, D 10.
#   only invest_cost_energy: both units follow the energy, count 0.5333: 53.33 each.
#   invest_cost_energy and invest_cost_charge: C 13.33 on its own; D follows the energy: E 53.33, D 53.33.
#   sizes 100 / 20 / 15, charge and discharge costs, no energy cost: one plant, count max(0.5333, 0.6667, 0.6667):
#   E 66.67, C 13.33, D 10.
# Under combined_limit (D54) the charge (t1-t4) and the discharge (t5-t8) never share a step, so the row does not bind
# and the capacities are the same: the tied cases keep the row (one count for both units), and with a unit invested on
# its own the row is left out (W-0316).

H3_CASES = {
    "separate": (dict(unit_size_charge=100.0, unit_size_discharge=100.0, invest_cost_energy=1.0,
                      invest_cost_charge=1.0, invest_cost_discharge=1.0), 160.0 / 3.0, 40.0 / 3.0, 10.0),
    "tied_energy_cost": (dict(unit_size_charge=100.0, unit_size_discharge=100.0, invest_cost_energy=1.0),
                         160.0 / 3.0, 160.0 / 3.0, 160.0 / 3.0),
    "charge_on_its_own": (dict(unit_size_charge=100.0, unit_size_discharge=100.0, invest_cost_energy=1.0,
                               invest_cost_charge=1.0), 160.0 / 3.0, 40.0 / 3.0, 160.0 / 3.0),
    "one_plant": (dict(unit_size_charge=20.0, unit_size_discharge=15.0, invest_cost_charge=1.0,
                       invest_cost_discharge=1.0), 200.0 / 3.0, 40.0 / 3.0, 10.0),
}


def _h3(tmp_path_factory, case: str, method: str = "simultaneous_allowed"):
    params = H3_CASES[case][0]
    # lifetime_method reinvest_automatic: the default before data version 86, which these cases were written for.
    return _run(tmp_path_factory, _base(**R3_BASE),
                _separate(unit_size_energy=100.0, invest_method="invest_no_limit", lifetime_technical=20.0,
                          lifetime_method="reinvest_automatic",
                          charge_discharge_method=method, **params), f"h3_{case}_{method}")


@pytest.mark.solver
@pytest.mark.parametrize("method", ["simultaneous_allowed", "combined_limit"])
@pytest.mark.parametrize("case", list(H3_CASES))
def test_h3_investment_ties(tmp_path_factory, case, method) -> None:
    params, energy, charge, discharge = H3_CASES[case]
    step = _h3(tmp_path_factory, case, method)
    combined = step.flex_data.storage_combined_limit
    rows = set() if combined is None else set(utf8(combined)["p"].to_list())
    tied = case in ("tied_energy_cost", "one_plant")
    assert rows == ({"S|charge", "S|discharge"} if method == "combined_limit" and tied else set())
    assert _capacity(step, "v_invest_n", "n", "S|state", 100.0) == pytest.approx(energy, rel=1e-6)
    assert _capacity(step, "v_invest_p", "p", "S|charge", params["unit_size_charge"]) == pytest.approx(charge, rel=1e-6)
    assert _capacity(step, "v_invest_p", "p", "S|discharge", params["unit_size_discharge"]) == pytest.approx(
        discharge, rel=1e-6)


# ── H4: retirement ───────────────────────────────────────────────────────────────────────────────────────────────
#
# R3's load; one existing unit E 100, C 100, D 100; retire_no_limit; fixed costs on all parts.  It keeps E 53.33,
# C 13.33 and D 10:
#   all invest costs: each part retires on its own: E 46.67, C 86.67, D 90;
#   only invest_cost_energy: one retirement for the tied plant, 0.4667 of each: 46.67 each.

H4_CASES = {"separate": (dict(invest_cost_energy=1.0, invest_cost_charge=1.0, invest_cost_discharge=1.0),
                         140.0 / 3.0, 260.0 / 3.0, 90.0),
            "tied": (dict(invest_cost_energy=1.0), 140.0 / 3.0, 140.0 / 3.0, 140.0 / 3.0)}
H4_FIXED = dict(fixed_cost_energy=1.0, fixed_cost_charge=1.0, fixed_cost_discharge=1.0)


@pytest.mark.solver
@pytest.mark.parametrize("case", list(H4_CASES))
def test_h4_retirement(tmp_path_factory, case) -> None:
    params, energy, charge, discharge = H4_CASES[case]
    step = _run(tmp_path_factory, _base(**R3_BASE),
                _separate(unit_size_energy=100.0, unit_size_charge=100.0, unit_size_discharge=100.0,
                          number_of_existing_storages=1.0, invest_method="retire_no_limit", lifetime_technical=20.0,
                          lifetime_method="reinvest_automatic",
                          charge_discharge_method="simultaneous_allowed", **H4_FIXED, **params), f"h4_{case}")
    assert _capacity(step, "v_divest_n", "n", "S|state", 100.0) == pytest.approx(energy, rel=1e-6)
    assert _capacity(step, "v_divest_p", "p", "S|charge", 100.0) == pytest.approx(charge, rel=1e-6)
    assert _capacity(step, "v_divest_p", "p", "S|discharge", 100.0) == pytest.approx(discharge, rel=1e-6)


# ── H5: inflow and the one-sided slack ───────────────────────────────────────────────────────────────────────────
#
# discharge_only, E 100, D 5, eta_d 0.8, full at the start, inflow +10 per step, penalty_down 1; elec -20 met by peak.
# The storage discharges 5 at elec (6.25 from the storage) and spills 10 - 6.25 = 3.75 per step.

H5 = dict(unit_size_energy=100.0, unit_size_discharge=5.0, number_of_existing_storages=1.0, storage_state_start=1.0,
          discharge_efficiency=0.8, charge_discharge_method="discharge_only", penalty_down=1.0)


@pytest.mark.solver
def test_h5_inflow_spills_on_the_down_slack_only(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, _base(2, [-20.0, -20.0]), _separate(**H5, inflow=_tmap([10.0, 10.0])), "h5")
    assert _value(step, "vq_state_down", n="S|state")[:2] == pytest.approx([3.75, 3.75], abs=1e-6)
    assert _value(step, "vq_state_up", n="S|state") == []
    assert _flows(step)[("S|discharge", "S|state", "elec")][:2] == pytest.approx([5.0, 5.0], abs=1e-6)
    assert ("S|charge", "elec", "S|state") not in _flows(step)


# ── H6: which flows pay other_operational_cost ───────────────────────────────────────────────────────────────────
#
# H1 with other_operational_cost 2: the discharge 15 at elec pays 30, the charge 20 into the storage 40, both 70,
# none 0.  The flows stay those of H1 (a stored MWh is still worth far more than it costs).

H6_EXTRA = {"discharge_only": 30.0, "charge_only": 40.0, "both_directions": 70.0, "none": 0.0}


@pytest.mark.solver
@pytest.mark.parametrize("method", list(H6_EXTRA))
def test_h6_cost_direction(tmp_path_factory, method) -> None:
    step = _h1(tmp_path_factory, f"h6_{method}", other_operational_cost=2.0, other_operational_cost_method=method)
    assert _obj(step) == pytest.approx(_k(tmp_path_factory) * (H1_COST + H6_EXTRA[method]), rel=1e-9)


# ── H7: a time-varying discharge efficiency ──────────────────────────────────────────────────────────────────────
#
# 3 steps; cheap in t1-t2; elec [0, 0, -80]; C 15, D 15; eta_d [0.75, 0.75, 0.5].  t3: the discharge is d <= 15 at
# elec (the size does not follow eta_d; a scaled size would be 15 * 0.5 / 0.75 = 10), drawing 30 from the storage, so
# the storage charges 15 in t1 and in t2 (C binds), drawing 18.75 each.  Peak 65.  Cost 37.5 * 10 + 6500 = 6875.

H7 = dict(unit_size_energy=100.0, unit_size_charge=15.0, unit_size_discharge=15.0, number_of_existing_storages=1.0)


def _h7(tmp_path_factory):
    return _run(tmp_path_factory, _base(3, [0.0, 0.0, -80.0], cheap_avail=[1.0, 1.0, 0.0]),
                _separate(**H7, discharge_efficiency=_short_map([0.75, 0.75, 0.5])), "h7")


@pytest.mark.solver
def test_h7_time_varying_efficiency_changes_only_the_draw(tmp_path_factory) -> None:
    step = _h7(tmp_path_factory)
    flows = _flows(step)
    assert flows[("S|discharge", "S|state", "elec")][:3] == pytest.approx([0.0, 0.0, 15.0], abs=1e-6)
    assert flows[("S|charge", "elec", "S|state")][:3] == pytest.approx([15.0, 15.0, 0.0], abs=1e-6)
    assert flows[("peak", "peak", "elec")][:3] == pytest.approx([0.0, 0.0, 65.0], abs=1e-6)
    # The 3-step timeset stands for the year as the 2-step one does: each hour weighs 2/3 of an H1 hour.
    assert _obj(step) == pytest.approx(_k(tmp_path_factory) * 2.0 / 3.0 * 6875.0, rel=1e-9)


# ── twins: separate == node_is_the_storage + two units ──────────────────────────────────────────────────────────
#
# The same LP up to entity names; each case has a unique optimum, so the objectives agree to 1e-9 relative and the
# flows to 1e-7 (HiGHS's primal feasibility tolerance).

H3_ALL = dict(invest_cost_energy=1.0, invest_method="invest_no_limit", lifetime_technical=20.0,
              lifetime_method="reinvest_automatic")
H4_ALL = dict(invest_cost_energy=1.0, fixed_cost_energy=1.0, invest_method="retire_no_limit", lifetime_technical=20.0,
              lifetime_method="reinvest_automatic")
TWINS = {
    "h1_simultaneous": (_base(**H1_BASE), dict(**SIZES, charge_discharge_method="simultaneous_allowed"),
                        dict(storage_state_start=0.0)),
    "h2_simultaneous": (_base(1, [20.0], peak=False),
                        dict(**SIZES, storage_state_start=1.0, charge_discharge_method="simultaneous_allowed"),
                        dict(storage_state_start=1.0)),
    "h2_charge_only": (_base(1, [20.0], peak=False),
                       dict(unit_size_energy=100.0, unit_size_charge=20.0, number_of_existing_storages=1.0,
                            storage_state_start=1.0, charge_discharge_method="charge_only"),
                       dict(discharge=None, storage_state_start=1.0)),
    "h2_discharge_only": (_base(1, [20.0], peak=False),
                          dict(unit_size_energy=100.0, unit_size_discharge=15.0, number_of_existing_storages=1.0,
                               storage_state_start=1.0, charge_discharge_method="discharge_only"),
                          dict(charge=None, storage_state_start=1.0)),
    "h3_separate": (_base(**R3_BASE),
                    dict(unit_size_energy=100.0, unit_size_charge=100.0, unit_size_discharge=100.0,
                         invest_cost_charge=1.0, invest_cost_discharge=1.0,
                         charge_discharge_method="simultaneous_allowed", **H3_ALL),
                    dict(charge=100.0, discharge=100.0, count=None, storage_state_start=0.0, **H3_ALL,
                         unit=dict(invest_cost=1.0, invest_method="invest_no_limit", lifetime_technical=20.0,
                                   lifetime_method="reinvest_automatic"))),
    "h4_separate": (_base(**R3_BASE),
                    dict(unit_size_energy=100.0, unit_size_charge=100.0, unit_size_discharge=100.0,
                         number_of_existing_storages=1.0, invest_cost_charge=1.0, invest_cost_discharge=1.0,
                         fixed_cost_charge=1.0, fixed_cost_discharge=1.0,
                         charge_discharge_method="simultaneous_allowed", **H4_ALL),
                    dict(charge=100.0, discharge=100.0, storage_state_start=0.0, **H4_ALL,
                         unit=dict(invest_cost=1.0, fixed_cost=1.0, invest_method="retire_no_limit",
                                   lifetime_technical=20.0, lifetime_method="reinvest_automatic"))),
    "h5": (_base(2, [-20.0, -20.0]), dict(**H5, inflow=_tmap([10.0, 10.0])),
           # A user's node has no down_only penalty_method: regular, whose up slack (10 000) is never used.
           dict(charge=None, discharge=5.0, eta_d=0.8, storage_state_start=1.0,
                node=dict(inflow=_tmap([10.0, 10.0]), penalty_down=1.0, penalty_method="regular"))),
    "h6_both": (_base(**H1_BASE), dict(**SIZES, charge_discharge_method="simultaneous_allowed",
                                       other_operational_cost=2.0, other_operational_cost_method="both_directions"),
                dict(storage_state_start=0.0, arc=dict(other_operational_cost=2.0))),
    "h7": (_base(3, [0.0, 0.0, -80.0], cheap_avail=[1.0, 1.0, 0.0]),
           dict(**H7, discharge_efficiency=_short_map([0.75, 0.75, 0.5]), charge_discharge_method="simultaneous_allowed"),
           dict(charge=15.0, discharge=15.0, eta_d=_short_map([0.75, 0.75, 0.5]), storage_state_start=0.0)),
}


@pytest.mark.solver
@pytest.mark.parametrize("case", list(TWINS))
def test_twin_of_node_is_the_storage_and_two_units(tmp_path_factory, case) -> None:
    base, built_in, twin = TWINS[case]
    a = _run(tmp_path_factory, base, _separate(**built_in), f"tw_{case}_a")
    b = _run(tmp_path_factory, base, _twin(**twin), f"tw_{case}_b")
    assert _obj(a) == pytest.approx(_obj(b), rel=1e-9)
    fa, fb = _flows(a), _flows(b)
    mapped = {tuple(NAMES.get(x, x) for x in key): v for key, v in fa.items()}
    for key, values in fb.items():
        assert mapped.get(key, [0.0] * len(values)) == pytest.approx(values, abs=1e-7), key
    for key, values in mapped.items():
        assert fb.get(key, [0.0] * len(values)) == pytest.approx(values, abs=1e-7), key


# ── groups: the state node follows its node into a coarse step; the units are in no group ───────────────────────
#
# H1 over 4 h with elec in g_co (new_stepduration 2 h): elec inflow [0, 0, -80, -80], cheap only in t1 (mean
# availability 0.5 over t1-2, 500 MW, not binding).  S|state follows elec into the coarse block, so both units are
# coarse: the charge is 20 MW over t1-2 (40 MWh stored, 50 drawn), the discharge 15 MW over t3-4 (30 MWh at elec,
# drawing the 40 stored).  Peak 160 - 30 = 130.  The twin has bat in g_co.

CO_GROUP = ([["group", "g_co", None], ["group__node", ["g_co", "elec"], None]],
            [["group", "g_co", "new_stepduration", b64(2.0, "float")]])


@pytest.mark.solver
def test_coarse_step_twin(tmp_path_factory) -> None:
    from flextool.engine.preprocess.flex_data import structural_group_node

    base = _base(steps=4, inflow=[0.0, 0.0, -80.0, -80.0], cheap_avail=[1.0, 0.0, 0.0, 0.0])
    base = (base[0] + CO_GROUP[0], base[1] + CO_GROUP[1])
    a = _run(tmp_path_factory, base, _separate(**SIZES, charge_discharge_method="simultaneous_allowed"), "co_a")
    twin = _twin(storage_state_start=0.0)
    b = _run(tmp_path_factory, base, (twin[0] + [["group__node", ["g_co", "bat"], None]], twin[1]), "co_b")
    flows = _flows(a)
    assert flows[("S|charge", "elec", "S|state")] == pytest.approx([20.0, 0.0], abs=1e-7)
    assert flows[("S|discharge", "S|state", "elec")] == pytest.approx([0.0, 15.0], abs=1e-7)
    assert _obj(a) == pytest.approx(_obj(b), rel=1e-9)
    union = set(utf8(structural_group_node(a.flex_data)).select("g", "n").iter_rows())
    assert ("g_co", "S|state") in union
    assert "S|state" not in set(utf8(a.flex_data.group_node)["n"].to_list())
    # The internal units are in no group set (group_entity, group_process_node, ...).
    for field in (f for f in dataclasses.fields(a.flex_data) if f.name.startswith("group")):
        frame = getattr(a.flex_data, field.name)
        if isinstance(frame, pl.DataFrame) and frame.height:
            labels = {x for column in utf8(frame).select(pl.col(pl.Utf8)).iter_columns() for x in column}
            assert not labels & {"S|charge", "S|discharge"}, field.name


# ── the view: guards, ties, the internal parts (a pure function) ────────────────────────────────────────────────


def _spine_time_map(values: list[float]):
    from spinedb_api import Map

    return Map([STEPS[i] for i in range(len(values))], list(values), index_name="time")


def _view(warn: bool = False, method: str = "separate", entity_names=(), label_paths=None, **params):
    from flextool.engine.input._storage_view import build_storage_view

    params = {"unit_size_energy": 100.0, **params}
    values = {name: {"S": v} for name, v in params.items() if v is not None}
    return build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": method},
                              node_types={"elec": "balance"}, unit_sizes=values.get("unit_size_energy", {}),
                              values=values, defaults={}, entity_names=set(entity_names), warn=warn,
                              label_paths=label_paths)


@pytest.mark.parametrize(("params", "match"), [
    (dict(unit_size_discharge=15.0), "no unit_size_charge above 0"),
    (dict(unit_size_charge=20.0), "no unit_size_discharge above 0"),
    (dict(unit_size_energy=None, unit_size_charge=20.0, unit_size_discharge=15.0), "no unit_size_energy above 0"),
    (dict(unit_size_charge=20.0, unit_size_discharge=15.0, charge_discharge_method="charge_only"),
     "charge_only.*unit_size_discharge"),
    (dict(unit_size_charge=20.0, unit_size_discharge=15.0, charge_discharge_method="discharge_only"),
     "discharge_only.*unit_size_charge"),
    (dict(unit_size_charge=20.0, unit_size_discharge=15.0, charge_efficiency=1.2), r"charge_efficiency .* \(0, 1\]"),
    (dict(unit_size_charge=20.0, unit_size_discharge=15.0, discharge_efficiency=0.0),
     r"discharge_efficiency .* \(0, 1\]"),
    (dict(unit_size_charge=20.0, unit_size_discharge=15.0, charge_efficiency=0.9, round_trip_efficiency=0.81),
     "round_trip_efficiency.*charge_efficiency"),
    (dict(unit_size_charge=20.0, unit_size_discharge=15.0, unit_size_flow=10.0), "separate.*unit_size_flow"),
    (dict(unit_size_charge=20.0, unit_size_discharge=15.0, invest_cost_flow=1.0), "separate.*invest_cost_flow"),
])
def test_guards(params, match) -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=match):
        _view(**params)


@pytest.mark.parametrize("name", ["charge_efficiency", "discharge_efficiency"])
def test_a_stochastic_time_efficiency_is_an_error(name) -> None:
    """The efficiencies take a constant, period, time or period+time value (as ``round_trip_efficiency``): the
    internal units are in no ``include_stochastics`` group, so a stochastic-time map is refused by its shape."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=f"storage 'S', parameter {name!r}"):
        _view(unit_size_charge=20.0, unit_size_discharge=15.0,
              label_paths={name: {"S": ("branch", "analysis_time", "time")}})


def test_a_separate_parameter_on_round_trip_is_an_error() -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match="round_trip.*unit_size_charge"):
        _view(method="round_trip", unit_size_flow=10.0, unit_size_charge=20.0)


def test_a_separate_parameter_on_node_is_the_storage_is_an_error() -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match="node_is_the_storage.*charge_efficiency"):
        _view(method="node_is_the_storage", charge_efficiency=0.9)


def test_an_internal_name_taken_by_a_user_entity_is_an_error() -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=r"S\|discharge"):
        _view(entity_names={"S|discharge"}, unit_size_charge=20.0, unit_size_discharge=15.0)


def test_the_internal_units() -> None:
    """The two units: elec -> S|state and S|state -> elec, each with its own efficiency (eta_d a time map, as given),
    unit size, cost and availability_flow; the variable cost on the paying output arc; is_non_synchronous on the
    discharge's output arc; rte 0.81 alone gives 0.9 each way."""
    part = _view(unit_size_charge=20.0, unit_size_discharge=15.0, charge_efficiency=0.8,
                 discharge_efficiency=_spine_time_map([0.75, 0.5]), availability_flow=0.5, fixed_cost_charge=2.0,
                 other_operational_cost=3.0, is_non_synchronous="yes",
                 charge_discharge_method="simultaneous_allowed").built_in["S"]
    values = {(cls, byname, name): v for cls, byname, name, v in part.values}
    assert part.processes == ("S|charge", "S|discharge")
    assert ("unit__inputNode", ("S|charge", "elec")) in part.entities
    assert ("unit__outputNode", ("S|charge", "S|state")) in part.entities
    assert ("unit__inputNode", ("S|discharge", "S|state")) in part.entities
    assert ("unit__outputNode", ("S|discharge", "elec")) in part.entities
    assert values[("unit", ("S|charge",), "efficiency")] == 0.8
    assert list(values[("unit", ("S|discharge",), "efficiency")].values) == pytest.approx([0.75, 0.5])
    assert values[("unit", ("S|charge",), "virtual_unitsize")] == 20.0
    assert values[("unit", ("S|discharge",), "virtual_unitsize")] == 15.0
    assert values[("unit", ("S|charge",), "availability")] == 0.5
    assert values[("unit", ("S|charge",), "fixed_cost")] == 2.0
    assert ("unit", ("S|discharge",), "fixed_cost") not in values
    assert values[("unit__outputNode", ("S|discharge", "elec"), "other_operational_cost")] == 3.0
    assert ("unit__outputNode", ("S|charge", "S|state"), "other_operational_cost") not in values
    assert values[("unit__outputNode", ("S|discharge", "elec"), "is_non_synchronous")] == "yes"
    rte = _view(unit_size_charge=20.0, unit_size_discharge=15.0, round_trip_efficiency=0.81).built_in["S"]
    rte_values = {(cls, byname, name): v for cls, byname, name, v in rte.values}
    assert rte_values[("unit", ("S|charge",), "efficiency")] == pytest.approx(0.9)
    assert rte_values[("unit", ("S|discharge",), "efficiency")] == pytest.approx(0.9)


def test_charge_only_builds_only_the_charging_unit() -> None:
    part = _view(unit_size_charge=20.0, charge_discharge_method="charge_only").built_in["S"]
    assert part.processes == ("S|charge",) and part.combined_pair is None


@pytest.mark.parametrize(("params", "how"), [
    (dict(invest_cost_energy=1.0, invest_cost_charge=1.0, charge_discharge_method="simultaneous_allowed"),
     "charge invested separately (invest_cost_energy and invest_cost_charge: each part on its own); discharge "
     "invested together (no invest_cost_discharge: the discharge follows the energy)"),
    (dict(invest_cost_charge=1.0),
     "charge invested together (no invest_cost_energy: one plant, priced by invest_cost_charge); discharge invested "
     "together (no invest_cost_energy: one plant)"),
])
def test_w0314_names_each_part(params, how) -> None:
    from tests._support.coded_warnings import capture_coded

    with capture_coded() as got:
        _view(warn=True, unit_size_charge=20.0, unit_size_discharge=15.0, invest_method="invest_no_limit", **params)
    assert got.names("W-0314", how=how) == ["S"]


@pytest.mark.parametrize(("params", "kept"), [
    (dict(invest_cost_energy=1.0, invest_cost_charge=1.0, invest_method="invest_no_limit"), False),
    (dict(invest_cost_energy=1.0, invest_cost_discharge=1.0, invest_method="retire_no_limit"), False),
    (dict(invest_cost_energy=1.0, invest_method="invest_no_limit"), True),
    (dict(invest_cost_charge=1.0, invest_cost_discharge=1.0, invest_method="invest_no_limit"), True),
    (dict(invest_cost_energy=1.0, invest_cost_charge=1.0, invest_method="not_allowed"), True),
])
def test_combined_limit_is_left_out_when_a_unit_invests_on_its_own(params, kept) -> None:
    """D54: the combined row needs the two unit counts fixed relative to each other; otherwise it is left out with
    note W-0316 (not an error)."""
    from tests._support.coded_warnings import capture_coded

    with capture_coded() as got:
        part = _view(warn=True, unit_size_charge=20.0, unit_size_discharge=15.0, **params).built_in["S"]
    assert part.combined == (("S|charge", "S|discharge") if kept else ())
    assert got.names("W-0316") == ([] if kept else ["S"])


@pytest.mark.parametrize(("method", "cost_method", "warned"), [
    ("charge_only", "discharge_only", True), ("discharge_only", "charge_only", True),
    ("charge_only", "both_directions", False), ("simultaneous_allowed", "charge_only", False),
])
def test_w0315_a_cost_on_a_missing_direction(method, cost_method, warned) -> None:
    from tests._support.coded_warnings import capture_coded

    sizes = {"charge_only": dict(unit_size_charge=20.0), "discharge_only": dict(unit_size_discharge=15.0)}.get(
        method, dict(unit_size_charge=20.0, unit_size_discharge=15.0))
    with capture_coded() as got:
        _view(warn=True, charge_discharge_method=method, other_operational_cost=2.0,
              other_operational_cost_method=cost_method, **sizes)
    assert got.names("W-0315") == (["S"] if warned else [])


# ── B1: a decomposition region ───────────────────────────────────────────────────────────────────────────────────
#
# The two-region Benders toy (tests/engine/_benders_two_region.py) with S on rB (in region_B): S|state is a node of
# region_B and both units (both ends there) are processes of region_B without a half-flow; only region_B's data holds
# S's tie and combined-limit rows.


@pytest.mark.solver
def test_b1_a_separate_storage_is_solved_in_its_nodes_region(tmp_path_factory) -> None:
    from flextool.engine.solve._region_filter import split
    from flextool.engine.solve._region_filter._regions import load_region_membership
    from tests.engine import _benders_two_region as two_region
    from tests.engine._unit_db import run

    ents, vals = _separate(**SIZES)
    ents = [["storage", "S", None], ["storage__node", ["S", "rB"], None]]
    url, scen = two_region.build(tmp_path_factory, transfer_method="regular", master_hosted_rB=False, alt="st4_b1",
                                 extra_entities=ents, extra_values=vals)
    fd = list(run(tmp_path_factory, url, scen).values())[-1].flex_data
    regions = ["region_A", "region_B"]
    membership = load_region_membership(fd, regions)
    assert membership["region_B"]["nodes"] == {"rB", "S|state"}
    splits = {sp.region: sp for sp in split(fd, regions=regions, region_membership=membership,
                                            benders_uncap_cross_region=True, master_hosted_nodes=frozenset())}
    assert not [h for sp in splits.values() for h in sp.half_flows if h.original_p in ("S|charge", "S|discharge")]
    region_b = set(utf8(splits["region_B"].data.process_source_sink)["p"].to_list())
    assert {"S|charge", "S|discharge"} <= region_b
    combined = splits["region_B"].data.storage_combined_limit
    assert set(utf8(combined)["p"].to_list()) == {"S|charge", "S|discharge"}
    other = splits["region_A"].data.storage_combined_limit
    assert other is None or other.height == 0
