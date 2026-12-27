"""Reserves from a built-in storage (``reserve__upDown__storage``, data version 85, ST-5b): the hand-derived
cases of ``specs/release_4.8.0/st5/spec.md`` and their twins.

The base is ST-3a's (``tests/model/test_round_trip_storage.py``): balance node ``elec``, unit ``cheap`` (10 CUR/MWh,
1000 MW), 1-h steps.  The storage: E 100, F 22.5, efficiency 0.81 (0.9 each way; a one-way storage here takes 0.9 on
its one way).  A reserve ``rs`` of group ``g`` {elec} with penalty 5000 CUR/MW; only the storage provides it unless a
case says otherwise.

A built-in storage provides through its connection (``reserve__upDown__connection__node``: the net position, so its
upward reserve is the free capacity into elec plus the draw it can stop), up to ``max_share`` of its capacity at elec.
The storage's link names no node: the reserve is at the storage's ``storage__node`` node.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import RunCache, b64, inactive, utf8
from tests.model.test_round_trip_storage import ETA, R1_SIZES, _base, _flows, _obj, _round_trip

_RUNS = RunCache()


def _run(tmp_path_factory, base, part, name: str, extra: tuple[list, list] = ([], [])):
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=name, values=base[1] + part[1] + extra[1],
                                  base_chain=["init"], entities=base[0] + part[0] + extra[0])
    return list(steps.values())[-1]


def _group(method: str = "timeseries_only", reservation: float | None = None, duration: float | None = None,
           ud: str = "up") -> tuple[list, list]:
    entities = [["reserve", "rs", None], ["group", "g", None], ["group__node", ["g", "elec"], None],
                ["reserve__upDown__group", ["rs", ud, "g"], None]]
    values = [["reserve__upDown__group", ["rs", ud, "g"], "reserve_method", b64(method, "str")],
              ["reserve__upDown__group", ["rs", ud, "g"], "penalty_reserve", b64(5000.0, "float")]]
    if reservation is not None:
        values.append(["reserve__upDown__group", ["rs", ud, "g"], "reservation", b64(reservation, "float")])
    if duration is not None:
        values.append(["reserve__upDown__group", ["rs", ud, "g"], "reserve_duration", b64(duration, "float")])
    return entities, values


def _provider(cls: str, element: str, ud: str = "up", **params) -> tuple[list, list]:
    byname = _byname(cls, element, ud)
    return ([[cls, byname, None]], [[cls, byname, k, b64(float(v), "float")] for k, v in params.items()])


def _byname(cls: str, element: str, ud: str) -> list[str]:
    """A storage's link names no node (its node is the storage's); a unit's or connection's link names node elec."""
    return ["rs", ud, element] if cls == STORAGE else ["rs", ud, element, "elec"]


def _join(*parts: tuple[list, list]) -> tuple[list, list]:
    return [e for p in parts for e in p[0]], [v for p in parts for v in p[1]]


def _reserve(step, process: str) -> float:
    """The reserve process *process* holds in the first step, MW."""
    sizes = {str(p): float(v) for p, v in utf8(step.flex_data.p_unitsize.frame).select("p", "value").iter_rows()}
    frame = utf8(step.solution.value("v_reserve")).filter(pl.col("p") == process).sort("d", "t")
    return float(frame["value"][0]) * sizes[process] if frame.height else 0.0


def _shortfall(step) -> float:
    """The reserve shortfall of the first step, MW (vq_reserve times its scale)."""
    from flextool.engine.model._reserve import reserve_shortfall_scale

    vq = utf8(step.solution.value("vq_reserve")).sort("d", "t")
    scale = reserve_shortfall_scale(step.flex_data)
    frame = None if scale is None else utf8(scale.frame)
    if frame is not None and "d" in frame.columns:
        frame = frame.sort("d", "t")
    factor = 1.0 if frame is None else float(frame["value"][0])
    return float(vq["value"][0]) * factor


STORAGE = "reserve__upDown__storage"
NAMES = {"S|state": "bat", "S|flow": "link"}


def _assert_twins(a, b) -> None:
    assert _obj(a) == pytest.approx(_obj(b), rel=1e-9)
    fa, fb = _flows(a), _flows(b)
    mapped = {tuple(NAMES.get(x, x) for x in key): v for key, v in fa.items()}
    for key, values in fb.items():
        assert mapped.get(key, [0.0] * len(values)) == pytest.approx(values, abs=1e-7), key


# ── R1: upward reserve from free discharge capacity plus the charging it can stop ──────────────────────────────
#
# 1 step; elec -50 met by cheap; S half full (50 MWh); the discharge costs 1 CUR/MWh (so it is not used for nothing);
# max_share 1.  max_share caps the connection at F = 22.5, so the reservation is 20 here: 22.5 - d >= 20, d 2.5
# (saves 9 per MWh), no charge.  Twin: node_is_the_storage + the connection.

R1_BASE = dict(steps=1, inflow=[-50.0], cheap_avail=[1.0], peak=False)


def _r1_round_trip(tmp_path_factory):
    return _run(tmp_path_factory, _base(**R1_BASE),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                            other_operational_cost=1.0, storage_method="round_trip_simultaneous_allowed"),
                "rs_r1_rt", _join(_group(reservation=20.0), _provider(STORAGE, "S", max_share=1.0)))


@pytest.mark.solver
def test_r1_round_trip(tmp_path_factory) -> None:
    step = _r1_round_trip(tmp_path_factory)
    flows = _flows(step)
    assert flows[("S|flow", "S|state", "elec")][0] == pytest.approx(2.5, abs=1e-6)
    assert flows.get(("S|flow", "elec", "S|state"), [0.0])[0] == pytest.approx(0.0, abs=1e-6)
    assert _reserve(step, "S|flow") == pytest.approx(20.0, abs=1e-6)
    # The link (rs, up, S) names no node: the reserve is held at S's storage__node node, elec.
    held = utf8(step.solution.value("v_reserve")).filter(pl.col("p") == "S|flow")
    assert set(held["n"]) == {"elec"}


@pytest.mark.solver
def test_r1_round_trip_twin(tmp_path_factory) -> None:
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    # The built-in connection pays the cost on the discharge only; the twin's on both arcs (no charge here).
    b = _run(tmp_path_factory, _base(**R1_BASE),
             _connection_twin(energy=100.0, flow=22.5, storage_state_start=0.5,
                              connection=dict(other_operational_cost=1.0)), "rs_r1_rt_twin",
             _join(_group(reservation=20.0), _provider("reserve__upDown__connection__node", "link", max_share=1.0)))
    _assert_twins(_r1_round_trip(tmp_path_factory), b)


# ── R1 with the reserve link inactive: an entity alternative switches a link off ───────────────────────────────
#
# R1 with its one provider's link inactive in the run's alternative (the classes are active by default): the link
# is not in the model, so the provider holds no reserve and the whole reservation of 20 is short.  The storage link
# also drops the connection link the storage view projects from it.  Same for a unit link (cheap, max_share 1: it
# would hold the 20 if active) and for the twin's connection link.


def _inactive_provider(cls: str, element: str, **params) -> tuple[list, list]:
    entities, values = _provider(cls, element, **params)
    return entities, values + [inactive(cls, _byname(cls, element, "up"))]


@pytest.mark.solver
@pytest.mark.parametrize(("cls", "element", "process"), [(STORAGE, "S", "S|flow"),
                                                         ("reserve__upDown__unit__node", "cheap", "cheap")])
def test_r1_inactive_link_provides_no_reserve(tmp_path_factory, cls, element, process) -> None:
    part = _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                       other_operational_cost=1.0, storage_method="round_trip_simultaneous_allowed")
    step = _run(tmp_path_factory, _base(**R1_BASE), part, f"rs_r1_off_{element}",
                _join(_group(reservation=20.0), _inactive_provider(cls, element, max_share=1.0)))
    assert _reserve(step, process) == 0.0
    assert _shortfall(step) == pytest.approx(20.0, abs=1e-6)


@pytest.mark.solver
def test_r1_inactive_connection_link_provides_no_reserve(tmp_path_factory) -> None:
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    step = _run(tmp_path_factory, _base(**R1_BASE),
                _connection_twin(energy=100.0, flow=22.5, storage_state_start=0.5,
                                 connection=dict(other_operational_cost=1.0)), "rs_r1_off_link",
                _join(_group(reservation=20.0),
                      _inactive_provider("reserve__upDown__connection__node", "link", max_share=1.0)))
    assert _reserve(step, "link") == 0.0
    assert _shortfall(step) == pytest.approx(20.0, abs=1e-6)


# ── R2: exclusive_mip counts only the direction the storage is set to ──────────────────────────────────────────
#
# 1 step; elec +16 with no other outlet (spill 10 000), S empty: the storage must charge, drawing 16 (14.4 into the
# storage).  Reservation 30.  While charging, the upward reserve is the charging it can stop: 16, shortfall 14 (the
# connection's exact rule).


def _r2(tmp_path_factory):
    part = _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_method="round_trip_exclusive_mip")
    return _run(tmp_path_factory, _base(1, [16.0], peak=False), part, "rs_r2_round_trip_exclusive_mip",
                _join(_group(reservation=30.0), _provider(STORAGE, "S", max_share=1.0)))


@pytest.mark.solver
def test_r2_exclusive_counts_the_set_direction(tmp_path_factory) -> None:
    step = _r2(tmp_path_factory)
    assert _flows(step)[("S|flow", "elec", "S|state")][0] == pytest.approx(14.4, abs=1e-6)
    assert _shortfall(step) == pytest.approx(14.0, abs=1e-6)


# ── R4: reserve_duration through the internal state node ───────────────────────────────────────────────────────
#
# discharge_only, efficiency 0.9 (one way), 6 MWh stored, reservation 15 for 2 h: the storage holds r with
# 6 >= r * 2 / 0.9 (the energy it would take): r 2.7.  Discharging would cost 2500 per MW of lost reserve and save 10,
# so d 0.  Twin: node_is_the_storage + the one-way connection.


def _r4(tmp_path_factory):
    part = _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.06,
                       storage_method="discharge_only", efficiency=ETA)
    return _run(tmp_path_factory, _base(**R1_BASE), part, "rs_r4_discharge_only",
                _join(_group(reservation=15.0, duration=2.0), _provider(STORAGE, "S", max_share=1.0)))


@pytest.mark.solver
def test_r4_reserve_duration(tmp_path_factory) -> None:
    step = _r4(tmp_path_factory)
    assert _reserve(step, "S|flow") == pytest.approx(2.7, abs=1e-6)
    assert _shortfall(step) == pytest.approx(15.0 - 2.7, abs=1e-6)


@pytest.mark.solver
def test_r4_twin(tmp_path_factory) -> None:
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    b = _run(tmp_path_factory, _base(**R1_BASE),
             _connection_twin(energy=100.0, flow=22.5, transfer="unidirectional", swap=True, storage_state_start=0.06),
             "rs_r4_rt_twin", _join(_group(reservation=15.0, duration=2.0),
                                    _provider("reserve__upDown__connection__node", "link", max_share=1.0)))
    _assert_twins(_r4(tmp_path_factory), b)


# ── R5: large_failure: the storage's discharge is the failure ──────────────────────────────────────────────────
#
# 1 step, elec -50; S full, discharging is free; large_failure_only with the storage's large_failure_ratio 1 (no
# max_share: it offers no reserve); cheap holds at most 0.01 * 1000 = 10 MW.  Discharging d needs d of reserve, so the
# storage discharges 10 (not 15 or 22.5): a shortfall would cost 5000 per MW, the energy saves only 10.


def _r5(tmp_path_factory):
    part = _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=1.0)
    return _run(tmp_path_factory, _base(**R1_BASE), part, "rs_r5_round_trip",
                _join(_group(method="large_failure_only"), _provider(STORAGE, "S", large_failure_ratio=1.0),
                      _provider("reserve__upDown__unit__node", "cheap", max_share=0.01)))


@pytest.mark.solver
def test_r5_large_failure(tmp_path_factory) -> None:
    step = _r5(tmp_path_factory)
    assert _flows(step)[("S|flow", "S|state", "elec")][0] == pytest.approx(10.0, abs=1e-6)
    assert _shortfall(step) == pytest.approx(0.0, abs=1e-6)


# ── the view: where the links go, and the guards ───────────────────────────────────────────────────────────────


def _view(method: str = "round_trip_combined_limit", links=(), **params):
    from flextool.engine.input._storage_view import build_storage_view

    sizes = dict(unit_size_flow=22.5) if method != "node_is_the_storage" else {}
    params = {"unit_size_energy": 100.0, **sizes, **params}
    values = {name: {"S": v} for name, v in params.items() if v is not None}
    return build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": method},
                              node_types={"elec": "balance"}, unit_sizes=values.get("unit_size_energy", {}),
                              values=values, defaults={}, reserve_links=list(links), warn=False)


def test_the_reserve_links() -> None:
    """A built-in storage's link is its connection's at its node, with every parameter (of each method)."""
    for method in ("round_trip_combined_limit", "discharge_only"):
        view = _view(method, links=[("rs", "up", "S"), ("rs", "down", "S")])
        assert view.reserve_links == {("rs", "up", "S"): ("rs", "up", "S|flow", "elec"),
                                      ("rs", "down", "S"): ("rs", "down", "S|flow", "elec")}


def test_reserve_guard_node_is_the_storage() -> None:
    """A node_is_the_storage storage has no flows of its own: its units and connections provide its reserves."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=r"reserve__upDown__storage \(rs, up, S\).*node_is_the_storage"):
        _view("node_is_the_storage", links=[("rs", "up", "S")])


@pytest.mark.solver
def test_r2_round_trip_twin(tmp_path_factory) -> None:
    """R2 round_trip exclusive_mip against node_is_the_storage + an exclusive_mip connection with the reserve."""
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    b = _run(tmp_path_factory, _base(1, [16.0], peak=False),
             _connection_twin(energy=100.0, flow=22.5, transfer="exclusive_mip", storage_state_start=0.0),
             "rs_r2_rt_twin", _join(_group(reservation=30.0),
                                    _provider("reserve__upDown__connection__node", "link", max_share=1.0)))
    _assert_twins(_r2(tmp_path_factory), b)


@pytest.mark.solver
def test_r5_round_trip_twin(tmp_path_factory) -> None:
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    b = _run(tmp_path_factory, _base(**R1_BASE), _connection_twin(energy=100.0, flow=22.5, storage_state_start=1.0),
             "rs_r5_rt_twin", _join(_group(method="large_failure_only"),
                                    _provider("reserve__upDown__connection__node", "link", large_failure_ratio=1.0),
                                    _provider("reserve__upDown__unit__node", "cheap", max_share=0.01)))
    _assert_twins(_r5(tmp_path_factory), b)


@pytest.mark.solver
def test_r1_round_trip_combined_limit(tmp_path_factory) -> None:
    """R1 round_trip under combined_limit: the same values as simultaneous_allowed (d 2.5, reserve 20)."""
    step = _run(tmp_path_factory, _base(**R1_BASE),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                            other_operational_cost=1.0, storage_method="round_trip_combined_limit"),
                "rs_r1_rt_combined", _join(_group(reservation=20.0), _provider(STORAGE, "S", max_share=1.0)))
    assert _flows(step)[("S|flow", "S|state", "elec")][0] == pytest.approx(2.5, abs=1e-6)
    assert _reserve(step, "S|flow") == pytest.approx(20.0, abs=1e-6)
    assert _shortfall(step) == pytest.approx(0.0, abs=1e-6)


# ── R6: increase_reserve_ratio of a storage counts its discharge and its charging draw ─────────────────────────
#
# 1 step; elec -50 met by cheap; dynamic_only reserve; S (max_share 0: it offers no reserve) with
# increase_reserve_ratio 0.1 and its charge fixed by a profile at 0.5 (11.25 into the storage, drawing 12.5); the
# discharge costs 20 (more than cheap), so d = 0.  Nobody provides: the shortfall is the requirement
# 0.1 * (0 + 12.5) = 1.25.


@pytest.mark.solver
def test_r6_increase_reserve_ratio_counts_the_charging_draw(tmp_path_factory) -> None:
    from tests.model.test_storage_flow_links import _profile

    part = _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                       other_operational_cost=20.0, storage_method="round_trip_simultaneous_allowed")
    step = _run(tmp_path_factory, _base(**R1_BASE), part, "rs_r6_round_trip",
                _join(_group(method="dynamic_only"), _provider(STORAGE, "S", max_share=0.0, increase_reserve_ratio=0.1),
                      _profile("storage__profile", ["S", "f"], [0.5], "fixed", "charge")))
    assert _shortfall(step) == pytest.approx(1.25, abs=1e-6)


# ── R7: a round_trip storage's charge or discharge profile and its net reserve (the reserves page) ─────────────
#
# 1 step; elec -50 met by cheap; S (round_trip, simultaneous_allowed) half full; max_share 1.  The upward reserve is
# the free discharge capacity plus the charging it can stop, the downward reserve the discharge it can stop plus the
# free charging capacity, each within the profile.
#   up:   discharge upper_limit 0, reservation 20: only stopping a charge counts, so S charges with a draw of 20 (18 into
#         the storage): reserve 20, no shortfall (cost 700).
#   down: charge upper_limit 0, reservation 20, the discharge costs 50: only stopping a discharge counts, so S
#         discharges 20: reserve 20, no shortfall.
#   down, discharge lower_limit 0.4 (d >= 9), the discharge costs 50: d = 9 and the reserve 20 comes from the free
#         charging capacity (25 of draw), no shortfall.
#   up, charge lower_limit 0.4 (c >= 9 into the storage), the discharge costs 50: c = 9, d = 0 and the reserve 20
#         comes from the free discharge capacity (22.5), no shortfall.

R7 = {
    "up_discharge_upper": ("up", "discharge", "upper_limit", 0.0, 1.0, (18.0, 0.0)),
    "down_charge_upper": ("down", "charge", "upper_limit", 0.0, 50.0, (0.0, 20.0)),
    "down_discharge_lower": ("down", "discharge", "lower_limit", 0.4, 50.0, (0.0, 9.0)),
    "up_charge_lower": ("up", "charge", "lower_limit", 0.4, 50.0, (9.0, 0.0)),
}


@pytest.mark.solver
@pytest.mark.parametrize("case", list(R7))
def test_r7_round_trip_profile_and_net_reserve(tmp_path_factory, case) -> None:
    from tests.model.test_storage_flow_links import _profile

    ud, target, method, value, cost, (charge, discharge) = R7[case]
    step = _run(tmp_path_factory, _base(**R1_BASE),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                            other_operational_cost=cost, storage_method="round_trip_simultaneous_allowed"),
                f"rs_r7_{case}", _join(_group(reservation=20.0, ud=ud), _provider(STORAGE, "S", ud=ud, max_share=1.0),
                                       _profile("storage__profile", ["S", "f"], [value], method, target)))
    flows = _flows(step)
    assert flows.get(("S|flow", "elec", "S|state"), [0.0])[0] == pytest.approx(charge, abs=1e-6)
    assert flows.get(("S|flow", "S|state", "elec"), [0.0])[0] == pytest.approx(discharge, abs=1e-6)
    assert _reserve(step, "S|flow") >= 20.0 - 1e-6     # it may hold more at no cost
    assert _shortfall(step) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.solver
@pytest.mark.parametrize("method, ud, target, held", [("charge_only", "up", "charge", 15.0),
                                                      ("discharge_only", "down", "discharge", 13.5)])
def test_a_one_way_storage_keeps_its_lower_limit(tmp_path_factory, method, ud, target, held) -> None:
    """R7's *lower_limit* 0.4 (9 MW of flow) and reservation of 20 on a storage with one direction only: no other flow takes
    the reserve over.  It runs at its flow size and can stop all but the 9: charging (22.5 − 9) / 0.9 = 15 MW at elec,
    discharging 13.5.  Before, the row counted a flow that the storage does not have, so it held 20."""
    from tests.model.test_storage_flow_links import _profile

    step = _run(tmp_path_factory, _base(**R1_BASE),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5, storage_method=method),
                f"rs_r7_{method}", _join(_group(reservation=20.0, ud=ud), _provider(STORAGE, "S", ud=ud, max_share=1.0),
                                         _profile("storage__profile", ["S", "f"], [0.4], "lower_limit", target)))
    assert _reserve(step, "S|flow") == pytest.approx(held, abs=1e-6)
    assert _shortfall(step) == pytest.approx(20.0 - held, abs=1e-6)
