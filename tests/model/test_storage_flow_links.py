"""Profiles on a built-in storage's charge or discharge (``storage__profile`` ``profile_target``), its charge and
discharge in user constraints (``constraint_charge_coeff`` / ``constraint_discharge_coeff``) and how it counts in the
capacity margin (data version 85, ST-5a): the hand-derived cases of ``specs/release_4.8.0/st5/spec.md`` and their
twins.

The base is ST-3a's (``tests/model/test_round_trip_storage.py``): balance node ``elec``, unit ``cheap`` (10 CUR/MWh),
unit ``peak`` (100 CUR/MWh, 200 MW), 1-h steps, k the operating-cost factor read from a known cost.  The storage:
E 100, F 22.5, efficiency 0.81 (0.9 each way).  The R1 load: 2 steps, elec [0, -80], cheap available only in t1, empty
at the start.

A charge profile or coefficient acts on the charge measured into the storage, a discharge one on the discharge
measured at the node (D46), as the sizes.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import RunCache, b64, utf8
from tests.model.test_round_trip_storage import R1_BASE, R1_SIZES, _base, _flows, _obj, _round_trip, _short_map

_RUNS = RunCache()
R1_COST = 6225.0


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _run(tmp_path_factory, base, part, name: str, extra: tuple[list, list] = ([], [])):
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=name, values=base[1] + part[1] + extra[1],
                                  base_chain=["init"], entities=base[0] + part[0] + extra[0])
    return list(steps.values())[-1]


def _k_round_trip(tmp_path_factory) -> float:
    step = _run(tmp_path_factory, _base(**R1_BASE), _round_trip(number_of_existing_storages=1.0, **R1_SIZES), "fl_r1")
    return _obj(step) / R1_COST


def _profile(link_class: str, byname: list, values: list[float], method: str, target: str | None = None,
             name: str = "f") -> tuple[list, list]:
    """A profile *name* over the first steps and the link *link_class* (*byname*) with *method* (and *target*)."""
    entities = [["profile", name, None], [link_class, byname, None]]
    vals = [["profile", name, "profile", _short_map(values)],
            [link_class, byname, "profile_method", b64(method, "str")]]
    if target is not None:
        vals.append([link_class, byname, "profile_target", b64(target, "str")])
    return entities, vals


def _constraint(constant: float, sense: str = "less_than", name: str = "cap") -> tuple[list, list]:
    return ([["constraint", name, None]],
            [["constraint", name, "sense", b64(sense, "str")], ["constraint", name, "constant", b64(constant, "float")]])


def _coeff(coefficient: float, name: str = "cap"):
    return b64({"index_type": "str", "index_name": "constraint", "data": [[name, coefficient]]}, "map")


def _join(*parts: tuple[list, list]) -> tuple[list, list]:
    return [e for p in parts for e in p[0]], [v for p in parts for v in p[1]]


# ── P3: profiles on a built-in storage's one connection ─────────────────────────────────────────────────────────
#
# No twin: a connection profile acts on both its arcs.
#   discharge upper_limit [0.1, 0.4]: the discharge in t2 is at most 0.4 * 22.5 = 9 at elec, drawing 10 from the
#   storage: charge 10 in t1 (drawing 11.11).  Peak 71.  Cost 111.11 + 7100 = 7211.11.  A profile that also bound the
#   charge would allow only 2.25 in t1.
#   charge upper_limit [1, 0.1]: R1 unchanged (charge 22.5, discharge 20.25, 6225).  A profile that also bound the
#   discharge would allow only 2.25 in t2.
#   the same discharge profile with cheap limited by a unit profile [1, 0] in place of its availability: the same.
#   signed (rte 1, simultaneous_allowed, no cost): the profile needs the two arcs, so the storage keeps two flows;
#   charge 9 (drawing 9), discharge 9, peak 71, cost 90 + 7100 = 7190.

ROUND_TRIP_PROFILES = {
    "discharge": ("discharge", [0.1, 0.4], [10.0, 0.0], [0.0, 9.0], 1000.0 / 9.0 + 7100.0, {}),
    "charge": ("charge", [1.0, 0.1], [22.5, 0.0], [0.0, 20.25], 6225.0, {}),
    "signed": ("discharge", [0.1, 0.4], [9.0, 0.0], [0.0, 9.0], 7190.0,
               dict(efficiency=1.0, storage_method="round_trip_simultaneous_allowed")),
}


@pytest.mark.solver
@pytest.mark.parametrize("case", list(ROUND_TRIP_PROFILES))
def test_round_trip_profiles(tmp_path_factory, case) -> None:
    target, values, charge, discharge, cost, storage = ROUND_TRIP_PROFILES[case]
    step = _run(tmp_path_factory, _base(**R1_BASE), _round_trip(number_of_existing_storages=1.0, **R1_SIZES, **storage),
                f"fl_rt_{case}", _profile("storage__profile", ["S", "f"], values, "upper_limit", target))
    flows = _flows(step)
    c, d = flows[("S|flow", "elec", "S|state")][:2], flows[("S|flow", "S|state", "elec")][:2]
    if case == "signed":
        # A tie: any (c1, d1) = (9 + x, x) with x <= 2.25 costs the same (the net charge in t1 is what counts).
        assert c[0] - d[0] == pytest.approx(charge[0] - discharge[0], abs=1e-6)
        assert (c[1], d[1]) == pytest.approx((charge[1], discharge[1]), abs=1e-6)
    else:
        assert c == pytest.approx(charge, abs=1e-6)
        assert d == pytest.approx(discharge, abs=1e-6)
    assert _obj(step) == pytest.approx(_k_round_trip(tmp_path_factory) * cost, rel=1e-9)
    if case == "signed":
        two_way_one_var = step.flex_data.process_source_sink_2way_1var
        assert two_way_one_var is None or "S|flow" not in set(utf8(two_way_one_var)["p"].to_list())


@pytest.mark.solver
def test_round_trip_profile_beside_a_unit_profile(tmp_path_factory) -> None:
    """The discharge profile of P3 with cheap limited by its own upper_limit profile [1, 0] (not by availability): the
    unit profile and the storage's connection profile both hold."""
    base = _base(2, [0.0, -80.0], cheap_avail=[1.0, 1.0])
    unit_profile = _profile("unit__node__profile", ["cheap", "elec", "g"], [1.0, 0.0], "upper_limit", name="g")
    step = _run(tmp_path_factory, base, _round_trip(number_of_existing_storages=1.0, **R1_SIZES), "fl_rt_two_profiles",
                _join(unit_profile, _profile("storage__profile", ["S", "f"], [0.1, 0.4], "upper_limit", "discharge")))
    flows = _flows(step)
    assert flows[("cheap", "cheap", "elec")][:2] == pytest.approx([1000.0 / 90.0, 0.0], abs=1e-6)
    assert flows[("S|flow", "S|state", "elec")][:2] == pytest.approx([0.0, 9.0], abs=1e-6)


# ── C3, C4: the charge in user constraints ──────────────────────────────────────────────────────────────────────


@pytest.mark.solver
def test_round_trip_charge_coefficient(tmp_path_factory) -> None:
    """C3: R1 starting with 10 MWh; charge 1 <= 10.  c1 10 (drawing 11.11); t2 the storage holds 20 MWh and gives
    0.9 * 20 = 18 at elec.  Peak 62.  Cost 111.11 + 6200 = 6311.11.  A coefficient that also counted the discharge
    would allow only 10 in t2."""
    step = _run(tmp_path_factory, _base(**R1_BASE),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.1,
                            constraint_charge_coeff=_coeff(1.0)), "fl_c3", _constraint(10.0))
    flows = _flows(step)
    assert flows[("S|flow", "elec", "S|state")][:2] == pytest.approx([10.0, 0.0], abs=1e-6)
    assert flows[("S|flow", "S|state", "elec")][:2] == pytest.approx([0.0, 18.0], abs=1e-6)
    assert _obj(step) == pytest.approx(_k_round_trip(tmp_path_factory) * (1000.0 / 9.0 + 6200.0), rel=1e-9)
    rows = utf8(step.flex_data.flow_constraint_idx).filter(pl.col("p") == "S|flow")
    assert set(rows.select("source", "sink").iter_rows()) == {("elec", "S|state")}


@pytest.mark.solver
def test_round_trip_charge_coefficient_in_the_storage_unit(tmp_path_factory) -> None:
    """C4 (ST-4c's U2: a hydrogen tank, E 10 kg, F 1 kg/h, c 1/30 MWh/kg): charge 1 <= 0.5 per kg/h.  t1 charges 0.5 kg
    = 1/60 MWh into the tank (the state node is in MWh), drawing (1/60) / 0.9; t2 discharges 0.9 / 60 = 0.015 MWh.  A
    coefficient per MWh would not bind (0.5 MWh > 1/30)."""
    c = 1.0 / 30.0
    step = _run(tmp_path_factory, _base(2, [0.0, -1.0], cheap_avail=[1.0, 0.0]),
                _round_trip(unit_size_energy=10.0, unit_size_flow=1.0, number_of_existing_storages=1.0,
                            unit_of_measure="kg", unit_conversion=c, constraint_charge_coeff=_coeff(1.0)),
                "fl_c4", _constraint(0.5))
    flows = _flows(step)
    assert flows[("S|flow", "elec", "S|state")][:2] == pytest.approx([0.5 * c, 0.0], abs=1e-9)
    assert flows[("S|flow", "S|state", "elec")][:2] == pytest.approx([0.0, 0.015], abs=1e-9)


# ── CM: the capacity margin counts a built-in storage by its flows (D23) ────────────────────────────────────────
#
# One step in an investment solve; elec -50; cheap 60 MW (firm, counted at its capacity); group cm {elec} with an
# absolute margin of 20 MW.  The row: 60 - cheap + (discharge - charging draw at elec) >= 20 with cheap = 50 + draw -
# discharge, i.e. discharge - draw >= 10.
#   CM1: S full, discharge costs 20 CUR/MWh (more than cheap): it discharges exactly 10 (without the margin: 0).
#   CM2: S half full, simultaneous_allowed, the charge fixed by a profile at 0.5 (11.25 into the storage, drawing
#   12.5); the margin is 10 and elec -40: 60 - (40 + 12.5 - d) >= 10, so d = 2.5 (the charging draw counts as demand).
# Twin: node_is_the_storage + a connection.


def _cm_base(inflow: float, margin: float) -> tuple[list, list]:
    entities, values = _base(1, [inflow], cheap_avail=[1.0], peak=False, invest=True)
    values = [v for v in values if v[:3] != ["unit", "cheap", "existing"]]
    values.append(["unit", "cheap", "existing", b64(60.0, "float")])
    entities += [["group", "cm", None], ["group__node", ["cm", "elec"], None]]
    values += [["group", "cm", "capacity_margin_method", b64("absolute", "str")],
               ["group", "cm", "capacity_margin_absolute", b64(margin, "float")]]
    return entities, values


CM_STORAGE = dict(storage_state_start=1.0, other_operational_cost=20.0)


def _cm1(tmp_path_factory):
    return _run(tmp_path_factory, _cm_base(-50.0, 20.0),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES, **CM_STORAGE), "fl_cm1_round_trip")


@pytest.mark.solver
def test_cm1_discharge_counts_by_flow(tmp_path_factory) -> None:
    step = _cm1(tmp_path_factory)
    assert _flows(step)[("S|flow", "S|state", "elec")][0] == pytest.approx(10.0, abs=1e-6)
    assert step.solution.value("vq_capacity_margin")["value"].sum() == pytest.approx(0.0, abs=1e-9)


@pytest.mark.solver
def test_cm1_cost(tmp_path_factory) -> None:
    """CM1's cost: cheap 40 * 10 + the discharge 10 * 20 = 600, against the base's 50 * 10 = 500 without storage and
    margin (the same op factor)."""
    k = _obj(_run(tmp_path_factory, _cm_base(-50.0, 0.0), ([], []), "fl_cm_k")) / 500.0
    assert _obj(_cm1(tmp_path_factory)) == pytest.approx(600.0 * k, rel=1e-9)


@pytest.mark.solver
def test_cm2_round_trip_charging_counts_as_demand(tmp_path_factory) -> None:
    """CM2 for round_trip: the charge fixed at 0.5 * 22.5 = 11.25 into the storage draws 12.5, so d = 2.5 again."""
    step = _run(tmp_path_factory, _cm_base(-40.0, 10.0),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                            other_operational_cost=20.0, storage_method="round_trip_simultaneous_allowed"),
                "fl_cm2_round_trip", _profile("storage__profile", ["S", "f"], [0.5], "fixed", "charge"))
    flows = _flows(step)
    assert flows[("S|flow", "elec", "S|state")][0] == pytest.approx(11.25, abs=1e-6)
    assert flows[("S|flow", "S|state", "elec")][0] == pytest.approx(2.5, abs=1e-6)


@pytest.mark.solver
def test_capacity_margin_twin(tmp_path_factory) -> None:
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    b = _run(tmp_path_factory, _cm_base(-50.0, 20.0),
             _connection_twin(energy=100.0, flow=22.5, storage_state_start=1.0,
                              connection=dict(other_operational_cost=20.0)), "fl_cm1_round_trip_twin")
    # The twin's connection pays its cost on both arcs; the storage discharges only (no charge here).
    assert _obj(_cm1(tmp_path_factory)) == pytest.approx(_obj(b), rel=1e-9)


# ── guards (the view, a pure function) ──────────────────────────────────────────────────────────────────────────


def _view(method: str = "round_trip_combined_limit", profiles=None, **params):
    from flextool.engine.input._storage_view import build_storage_view

    sizes = dict(unit_size_flow=22.5) if method != "node_is_the_storage" else {}
    params = {"unit_size_energy": 100.0, **sizes, **params}
    values = {name: {"S": v} for name, v in params.items() if v is not None}
    return build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": method},
                              node_types={"elec": "balance"}, unit_sizes=values.get("unit_size_energy", {}),
                              values=values, defaults={}, profile_links=profiles or {}, warn=False)


@pytest.mark.parametrize(("method", "params", "target", "match"), [
    ("node_is_the_storage", {}, "charge", r"storage__profile \(S, f\).*charge.*node_is_the_storage"),
    ("node_is_the_storage", {}, "discharge", r"storage__profile \(S, f\).*discharge.*node_is_the_storage"),
    ("discharge_only", {}, "charge", r"storage__profile \(S, f\).*charge.*discharge_only"),
    ("charge_only", {}, "discharge", r"storage__profile \(S, f\).*discharge.*charge_only"),
])
def test_a_profile_on_a_flow_the_storage_lacks_is_an_error(method, params, target, match) -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=match):
        _view(method, profiles={("S", "f"): (target, "upper_limit")}, **params)


@pytest.mark.parametrize(("method", "params", "match"), [
    ("node_is_the_storage", dict(constraint_charge_coeff={"cap": 1.0}), "node_is_the_storage.*constraint_charge_coeff"),
    ("discharge_only", dict(constraint_charge_coeff={"cap": 1.0}), "discharge_only.*constraint_charge_coeff"),
    ("charge_only", dict(constraint_discharge_coeff={"cap": 1.0}), "charge_only.*constraint_discharge_coeff"),
])
def test_a_coefficient_on_a_flow_the_storage_lacks_is_an_error(method, params, match) -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=match):
        _view(method, **params)


def test_the_profile_links() -> None:
    """Where each target lands: state on the state node; charge and discharge on the built-in storage's connection,
    kept to the arc into that node (charge measured into the storage, at S|state; discharge at elec)."""
    rt = _view(profiles={("S", "a"): ("state", "upper_limit"), ("S", "b"): ("charge", "fixed"),
                         ("S", "c"): ("discharge", "upper_limit")})
    assert rt.profile_links[("S", "a")] == ("node__profile", ("S|state", "a"), "upper_limit", None)
    assert rt.profile_links[("S", "b")] == ("connection__profile", ("S|flow", "b"), "fixed", "S|state")
    assert rt.profile_links[("S", "c")] == ("connection__profile", ("S|flow", "c"), "upper_limit", "elec")
    nis = _view("node_is_the_storage", profiles={("S", "a"): ("state", "upper_limit")})
    assert nis.profile_links[("S", "a")] == ("node__profile", ("elec", "a"), "upper_limit", None)


@pytest.mark.solver
def test_a_connection_profile_beside_a_unit_profile(tmp_path_factory) -> None:
    """A user's connection profile holds when the model also has a unit profile (the unit profiles once replaced
    every connection profile).  R1's load with a node_is_the_storage battery ``bat`` behind connection ``link``
    (efficiency 0.9, 22.5 MW) whose connection__profile upper_limit [0.1, 0.4] bounds both its arcs; cheap limited by
    its own profile [1, 0].  t1: the charge is at most 2.25 into bat (drawing 2.5); t2: bat gives 0.9 * 2.25 = 2.025
    at elec (at most 9)."""
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    base = _base(2, [0.0, -80.0], cheap_avail=[1.0, 1.0])
    profiles = _join(_profile("unit__node__profile", ["cheap", "elec", "g"], [1.0, 0.0], "upper_limit", name="g"),
                     _profile("connection__profile", ["link", "f"], [0.1, 0.4], "upper_limit"))
    step = _run(tmp_path_factory, base, _connection_twin(energy=100.0, flow=22.5, storage_state_start=0.0),
                "fl_connection_profile", profiles)
    flows = _flows(step)
    assert flows[("link", "elec", "bat")][:2] == pytest.approx([2.25, 0.0], abs=1e-6)
    assert flows[("link", "bat", "elec")][:2] == pytest.approx([0.0, 2.025], abs=1e-6)
