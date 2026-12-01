"""Reserves from a built-in storage (``reserve__upDown__storage__node``, data version 85, ST-5b): the hand-derived
cases of ``specs/release_4.8.0/st5/spec.md`` and their twins.

The bases are ST-3a's and ST-4's (``tests/model/test_round_trip_storage.py``, ``test_separate_storage.py``): balance node
``elec``, unit ``cheap`` (10 CUR/MWh, 1000 MW), 1-h steps.  The separate storage: E 100, C 20, D 15, eta_c 0.8,
eta_d 0.75.  The round_trip storage: E 100, F 22.5, rte 0.81 (eta 0.9).  A reserve ``rs`` of group ``g`` {elec} with
penalty 5000 CUR/MW; only the storage provides it unless a case says otherwise.

A round_trip storage provides through its connection (``reserve__upDown__connection__node``: the net position, so its
upward reserve is the free capacity into elec plus the draw it can stop); a separate storage through both units
(``reserve__upDown__unit__node``: the discharging unit's free capacity, the charging unit's draw cut), each up to
``max_share`` of its own capacity at elec (D59), with one net rule after activation (D22).
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import RunCache, b64, build, utf8
from tests.model.test_round_trip_storage import R1_SIZES, _base, _flows, _obj, _round_trip
from tests.model.test_separate_storage import SIZES, _separate, _twin

_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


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


def _provider(cls: str, element: str, ud: str = "up", node: str = "elec", **params) -> tuple[list, list]:
    byname = ["rs", ud, element, node]
    return ([[cls, byname, None]], [[cls, byname, k, b64(float(v), "float")] for k, v in params.items()])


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


STORAGE = "reserve__upDown__storage__node"
NAMES = {"S|charge": "chg", "S|discharge": "dis", "S|state": "bat", "S|flow": "link"}


def _assert_twins(a, b) -> None:
    assert _obj(a) == pytest.approx(_obj(b), rel=1e-9)
    fa, fb = _flows(a), _flows(b)
    mapped = {tuple(NAMES.get(x, x) for x in key): v for key, v in fa.items()}
    for key, values in fb.items():
        assert mapped.get(key, [0.0] * len(values)) == pytest.approx(values, abs=1e-7), key


# ── R1: upward reserve from free discharge capacity plus the charging it can stop ──────────────────────────────
#
# 1 step; elec -50 met by cheap; S half full (50 MWh); the discharge costs 1 CUR/MWh (so it is not used for nothing);
# reservation 30, max_share 1.
#   separate: (15 - d) + c / 0.8 >= 30; the cost is cheap (50 - d + c / 0.8) * 10 + d = 650 + d at the bound, so d 0
#   and c 12 (drawing 15): the discharging unit holds 15, the charging unit 15 (its whole draw).  Cost 650.
#   Under combined_limit the same (stopping the charge frees the shared capacity, D22).
#   round_trip: max_share caps the connection at F = 22.5, so the reservation is 20 here: 22.5 - d >= 20, d 2.5
#   (saves 9 per MWh), no charge.
# Twins: node_is_the_storage + the units (each with its reserve at elec) / the connection.

R1_BASE = dict(steps=1, inflow=[-50.0], cheap_avail=[1.0], peak=False)


def _r1_separate(tmp_path_factory, method: str = "simultaneous_allowed"):
    return _run(tmp_path_factory, _base(**R1_BASE),
                _separate(**SIZES, charge_discharge_method=method, storage_state_start=0.5, other_operational_cost=1.0),
                f"rs_r1_{method}", _join(_group(reservation=30.0), _provider(STORAGE, "S", max_share=1.0)))


@pytest.mark.solver
@pytest.mark.parametrize("method", ["simultaneous_allowed", "combined_limit"])
def test_r1_separate(tmp_path_factory, method) -> None:
    step = _r1_separate(tmp_path_factory, method)
    flows = _flows(step)
    assert flows[("S|charge", "elec", "S|state")][0] == pytest.approx(12.0, abs=1e-6)
    assert flows[("S|discharge", "S|state", "elec")][0] == pytest.approx(0.0, abs=1e-6)
    assert _reserve(step, "S|discharge") == pytest.approx(15.0, abs=1e-6)
    assert _reserve(step, "S|charge") == pytest.approx(15.0, abs=1e-6)
    assert _shortfall(step) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.solver
def test_r1_separate_twin(tmp_path_factory) -> None:
    b = _run(tmp_path_factory, _base(**R1_BASE), _twin(storage_state_start=0.5), "rs_r1_twin",
             _join(_group(reservation=30.0), _provider("reserve__upDown__unit__node", "dis", max_share=1.0),
                   _provider("reserve__upDown__unit__node", "chg", max_share=1.0),
                   ([], [["unit__outputNode", ["dis", "elec"], "other_operational_cost", b64(1.0, "float")]])))
    _assert_twins(_r1_separate(tmp_path_factory), b)


def _r1_round_trip(tmp_path_factory):
    return _run(tmp_path_factory, _base(**R1_BASE),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                            other_operational_cost=1.0, charge_discharge_method="simultaneous_allowed"),
                "rs_r1_rt", _join(_group(reservation=20.0), _provider(STORAGE, "S", max_share=1.0)))


@pytest.mark.solver
def test_r1_round_trip(tmp_path_factory) -> None:
    step = _r1_round_trip(tmp_path_factory)
    flows = _flows(step)
    assert flows[("S|flow", "S|state", "elec")][0] == pytest.approx(2.5, abs=1e-6)
    assert flows.get(("S|flow", "elec", "S|state"), [0.0])[0] == pytest.approx(0.0, abs=1e-6)
    assert _reserve(step, "S|flow") == pytest.approx(20.0, abs=1e-6)


@pytest.mark.solver
def test_r1_round_trip_twin(tmp_path_factory) -> None:
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    # The built-in connection pays the cost on the discharge only; the twin's on both arcs (no charge here).
    b = _run(tmp_path_factory, _base(**R1_BASE),
             _connection_twin(energy=100.0, flow=22.5, storage_state_start=0.5,
                              connection=dict(other_operational_cost=1.0)), "rs_r1_rt_twin",
             _join(_group(reservation=20.0), _provider("reserve__upDown__connection__node", "link", max_share=1.0)))
    _assert_twins(_r1_round_trip(tmp_path_factory), b)


# ── R2: exclusive_mip counts only the direction the storage is set to ──────────────────────────────────────────
#
# 1 step; elec +16 with no other outlet (spill 10 000), S empty: the storage must charge, drawing 16 (12.8 into the
# separate storage, 14.4 into the round_trip one).  Reservation 30.  While charging, the upward reserve is the charging
# it can stop: 16, shortfall 14 (round_trip: the connection's exact rule; separate: the discharging unit's free
# capacity is 0 in a charging step).  simultaneous_allowed: 16 + 15 = 31, no shortfall (its split between charge and
# discharge is a tie: test_r2_simultaneous_reserve_total).


def _r2(tmp_path_factory, kind: str, method: str):
    part = (_separate(**SIZES, charge_discharge_method=method) if kind == "separate"
            else _round_trip(number_of_existing_storages=1.0, **R1_SIZES, charge_discharge_method=method))
    return _run(tmp_path_factory, _base(1, [16.0], peak=False), part, f"rs_r2_{kind}_{method}",
                _join(_group(reservation=30.0), _provider(STORAGE, "S", max_share=1.0)))


@pytest.mark.solver
@pytest.mark.parametrize(("kind", "method", "shortfall"), [
    ("separate", "exclusive_mip", 14.0), ("round_trip", "exclusive_mip", 14.0)])
def test_r2_exclusive_counts_the_set_direction(tmp_path_factory, kind, method, shortfall) -> None:
    step = _r2(tmp_path_factory, kind, method)
    charge = ("S|charge", "elec", "S|state") if kind == "separate" else ("S|flow", "elec", "S|state")
    assert _flows(step)[charge][0] == pytest.approx(12.8 if kind == "separate" else 14.4, abs=1e-6)
    assert _shortfall(step) == pytest.approx(shortfall, abs=1e-6)


# ── R3: the net row of a separate combined_limit storage (D22) ─────────────────────────────────────────────────
#
# R1 under combined_limit: storage_reserve_net_up on S's charge arc reads
#   v_flow[S|charge] 1, v_reserve[S|charge] -0.8 (its draw cut, converted into the storage), v_flow[S|discharge] 1,
#   v_reserve[S|discharge] 1, at most 1 (one unit, availability 1),
# and the solution holds after activation: (c - 0.8 r_chg) / 20 + (d + r_dis) / 15 <= 1.


@pytest.mark.solver
def test_r3_net_row(tmp_path_factory) -> None:
    from tests.engine._lp_rows import coef, row_bounds, row_terms

    step = _r1_separate(tmp_path_factory, "combined_limit")
    pb = build(step.flex_data)
    (terms,) = row_terms(pb, "storage_reserve_net_up").values()
    assert coef(terms, "v_flow[S|charge") == pytest.approx(1.0)
    assert coef(terms, "v_flow[S|discharge") == pytest.approx(1.0)
    assert coef(terms, "v_reserve[S|charge") == pytest.approx(-0.8)
    assert coef(terms, "v_reserve[S|discharge") == pytest.approx(1.0)
    (bounds,) = row_bounds(pb, "storage_reserve_net_up").values()
    assert bounds[1] == pytest.approx(1.0)
    flows = _flows(step)
    c, d = flows[("S|charge", "elec", "S|state")][0], flows[("S|discharge", "S|state", "elec")][0]
    assert (c - 0.8 * _reserve(step, "S|charge")) / 20.0 + (d + _reserve(step, "S|discharge")) / 15.0 <= 1.0 + 1e-7


# ── R4: reserve_duration through the internal state node ───────────────────────────────────────────────────────
#
# discharge_only, 6 MWh stored, reservation 15 for 2 h: the storage holds r with 6 >= r * 2 / eta (the energy it
# would take): separate eta_d 0.75: r 2.25; round_trip eta 0.9: r 2.7.  Discharging would cost 2500 per MW of lost
# reserve and save 10, so d 0.  Twins: node_is_the_storage + the discharging unit / the one-way connection.


def _r4(tmp_path_factory, kind: str):
    part = (_separate(unit_size_energy=100.0, unit_size_discharge=15.0, number_of_existing_storages=1.0,
                      storage_state_start=0.06, charge_discharge_method="discharge_only") if kind == "separate"
            else _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.06,
                             charge_discharge_method="discharge_only"))
    return _run(tmp_path_factory, _base(**R1_BASE), part, f"rs_r4_{kind}",
                _join(_group(reservation=15.0, duration=2.0), _provider(STORAGE, "S", max_share=1.0)))


@pytest.mark.solver
@pytest.mark.parametrize(("kind", "reserve"), [("separate", 2.25), ("round_trip", 2.7)])
def test_r4_reserve_duration(tmp_path_factory, kind, reserve) -> None:
    step = _r4(tmp_path_factory, kind)
    process = "S|discharge" if kind == "separate" else "S|flow"
    assert _reserve(step, process) == pytest.approx(reserve, abs=1e-6)
    assert _shortfall(step) == pytest.approx(15.0 - reserve, abs=1e-6)


@pytest.mark.solver
@pytest.mark.parametrize("kind", ["separate", "round_trip"])
def test_r4_twins(tmp_path_factory, kind) -> None:
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    group = _group(reservation=15.0, duration=2.0)
    if kind == "separate":
        b = _run(tmp_path_factory, _base(**R1_BASE), _twin(charge=None, storage_state_start=0.06), "rs_r4_sep_twin",
                 _join(group, _provider("reserve__upDown__unit__node", "dis", max_share=1.0)))
    else:
        b = _run(tmp_path_factory, _base(**R1_BASE),
                 _connection_twin(energy=100.0, flow=22.5, transfer="unidirectional", swap=True,
                                  storage_state_start=0.06), "rs_r4_rt_twin",
                 _join(group, _provider("reserve__upDown__connection__node", "link", max_share=1.0)))
    _assert_twins(_r4(tmp_path_factory, kind), b)


# ── R5: large_failure: the storage's discharge is the failure ──────────────────────────────────────────────────
#
# 1 step, elec -50; S full, discharging is free; large_failure_only with the storage's large_failure_ratio 1 (no
# max_share: it offers no reserve); cheap holds at most 0.01 * 1000 = 10 MW.  Discharging d needs d of reserve, so the
# storage discharges 10 (not 15 or 22.5): a shortfall would cost 5000 per MW, the energy saves only 10.


def _r5(tmp_path_factory, kind: str):
    part = (_separate(**SIZES, storage_state_start=1.0, charge_discharge_method="simultaneous_allowed")
            if kind == "separate" else _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=1.0))
    return _run(tmp_path_factory, _base(**R1_BASE), part, f"rs_r5_{kind}",
                _join(_group(method="large_failure_only"), _provider(STORAGE, "S", large_failure_ratio=1.0),
                      _provider("reserve__upDown__unit__node", "cheap", max_share=0.01)))


@pytest.mark.solver
@pytest.mark.parametrize("kind", ["separate", "round_trip"])
def test_r5_large_failure(tmp_path_factory, kind) -> None:
    step = _r5(tmp_path_factory, kind)
    discharge = ("S|discharge", "S|state", "elec") if kind == "separate" else ("S|flow", "S|state", "elec")
    assert _flows(step)[discharge][0] == pytest.approx(10.0, abs=1e-6)
    assert _shortfall(step) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.solver
def test_r5_twin(tmp_path_factory) -> None:
    b = _run(tmp_path_factory, _base(**R1_BASE), _twin(storage_state_start=1.0), "rs_r5_twin",
             _join(_group(method="large_failure_only"),
                   _provider("reserve__upDown__unit__node", "dis", large_failure_ratio=1.0),
                   _provider("reserve__upDown__unit__node", "cheap", max_share=0.01)))
    _assert_twins(_r5(tmp_path_factory, "separate"), b)


# ── the view: where the links go, and the guards ───────────────────────────────────────────────────────────────


def _view(method: str = "separate", links=(), **params):
    from flextool.engine.input._storage_view import build_storage_view

    sizes = (dict(unit_size_flow=22.5) if method == "round_trip" else
             dict(unit_size_charge=20.0, unit_size_discharge=15.0) if method == "separate" else {})
    params = {"unit_size_energy": 100.0, **sizes, **params}
    values = {name: {"S": v} for name, v in params.items() if v is not None}
    return build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": method},
                              node_types={"elec": "balance"}, unit_sizes=values.get("unit_size_energy", {}),
                              values=values, defaults={}, reserve_links=list(links), warn=False)


def test_the_reserve_links() -> None:
    """round_trip: its connection takes every parameter.  separate: both units at elec; large_failure_ratio on the
    discharging unit for upward reserve (the loss of the discharge) and on the charging unit for downward reserve (the
    loss of the charging draw)."""
    rt = _view("round_trip", links=[("rs", "up", "S", "elec")])
    assert rt.reserve_links[("rs", "up", "S", "elec")] == (
        ("reserve__upDown__connection__node", ("rs", "up", "S|flow", "elec"), frozenset()),)
    sep = _view("separate", links=[("rs", "up", "S", "elec"), ("rs", "down", "S", "elec")])
    assert sep.reserve_links[("rs", "up", "S", "elec")] == (
        ("reserve__upDown__unit__node", ("rs", "up", "S|charge", "elec"), frozenset({"large_failure_ratio"})),
        ("reserve__upDown__unit__node", ("rs", "up", "S|discharge", "elec"), frozenset()))
    assert sep.reserve_links[("rs", "down", "S", "elec")] == (
        ("reserve__upDown__unit__node", ("rs", "down", "S|charge", "elec"), frozenset()),
        ("reserve__upDown__unit__node", ("rs", "down", "S|discharge", "elec"), frozenset({"large_failure_ratio"})))
    one_way = _view("separate", links=[("rs", "up", "S", "elec")], unit_size_charge=None,
                    charge_discharge_method="discharge_only")
    assert one_way.reserve_links[("rs", "up", "S", "elec")] == (
        ("reserve__upDown__unit__node", ("rs", "up", "S|discharge", "elec"), frozenset()),)


@pytest.mark.parametrize(("method", "link", "match"), [
    ("node_is_the_storage", ("rs", "up", "S", "elec"),
     r"reserve__upDown__storage__node \(rs, up, S, elec\).*node_is_the_storage"),
    ("separate", ("rs", "up", "S", "heat"), r"reserve__upDown__storage__node \(rs, up, S, heat\).*node elec"),
])
def test_reserve_guards(method, link, match) -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=match):
        _view(method, links=[link])


@pytest.mark.solver
def test_r3_net_row_down(tmp_path_factory) -> None:
    """R1's storage under combined_limit with a downward reserve rs (reservation 5): storage_reserve_net_down reads
    v_reserve[S|charge] +0.8 (charging more) and v_reserve[S|discharge] -1 (discharging less)."""
    from tests.engine._lp_rows import coef, row_terms

    step = _run(tmp_path_factory, _base(**R1_BASE),
                _separate(**SIZES, charge_discharge_method="combined_limit", storage_state_start=0.5),
                "rs_r3_down", _join(_group(reservation=5.0, ud="down"),
                                    _provider(STORAGE, "S", ud="down", max_share=1.0)))
    (terms,) = row_terms(build(step.flex_data), "storage_reserve_net_down").values()
    assert coef(terms, "v_reserve[S|charge") == pytest.approx(0.8)
    assert coef(terms, "v_reserve[S|discharge") == pytest.approx(-1.0)
    assert _shortfall(step) == pytest.approx(0.0, abs=1e-6)


# ── R2 down: exclusive_mip with downward reserve ───────────────────────────────────────────────────────────────
#
# 1 step; elec -15 with no other source; S full (separate, exclusive_mip): it discharges 15 (D binds).  Downward
# reservation 30, max_share 1.  While discharging, the downward reserve is the discharge it can stop: 15, shortfall
# 15.  Without the reserve term on the forward exclusive row the charging unit would also offer its 25 of draw.


@pytest.mark.solver
def test_r2_down_exclusive_counts_the_set_direction(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, _base(1, [-15.0], peak=False),
                _separate(**SIZES, charge_discharge_method="exclusive_mip", storage_state_start=1.0),
                "rs_r2_down", _join(_group(reservation=30.0, ud="down"),
                                    _provider(STORAGE, "S", ud="down", max_share=1.0)))
    assert _flows(step)[("S|discharge", "S|state", "elec")][0] == pytest.approx(15.0, abs=1e-6)
    assert _shortfall(step) == pytest.approx(15.0, abs=1e-6)


@pytest.mark.solver
def test_r2_simultaneous_reserve_total(tmp_path_factory) -> None:
    """R2 separate simultaneous_allowed: the split of the draw between charge and discharge is a tie (no cost
    anywhere), and every optimum can hold 31 (the discharging unit's free 15 - d and the draw 16 + d), so it holds
    the reservation 30 without a shortfall."""
    step = _r2(tmp_path_factory, "separate", "simultaneous_allowed")
    assert _reserve(step, "S|charge") + _reserve(step, "S|discharge") >= 30.0 - 1e-6
    assert _shortfall(step) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.solver
def test_r2_round_trip_twin(tmp_path_factory) -> None:
    """R2 round_trip exclusive_mip against node_is_the_storage + an exclusive_mip connection with the reserve."""
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    b = _run(tmp_path_factory, _base(1, [16.0], peak=False),
             _connection_twin(energy=100.0, flow=22.5, transfer="exclusive_mip", storage_state_start=0.0),
             "rs_r2_rt_twin", _join(_group(reservation=30.0),
                                    _provider("reserve__upDown__connection__node", "link", max_share=1.0)))
    _assert_twins(_r2(tmp_path_factory, "round_trip", "exclusive_mip"), b)


@pytest.mark.solver
def test_r5_round_trip_twin(tmp_path_factory) -> None:
    from tests.model.test_round_trip_storage import _twin as _connection_twin

    b = _run(tmp_path_factory, _base(**R1_BASE), _connection_twin(energy=100.0, flow=22.5, storage_state_start=1.0),
             "rs_r5_rt_twin", _join(_group(method="large_failure_only"),
                                    _provider("reserve__upDown__connection__node", "link", large_failure_ratio=1.0),
                                    _provider("reserve__upDown__unit__node", "cheap", max_share=0.01)))
    _assert_twins(_r5(tmp_path_factory, "round_trip"), b)


@pytest.mark.solver
def test_r1_round_trip_combined_limit(tmp_path_factory) -> None:
    """R1 round_trip under combined_limit: the same values as simultaneous_allowed (d 2.5, reserve 20)."""
    step = _run(tmp_path_factory, _base(**R1_BASE),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                            other_operational_cost=1.0, charge_discharge_method="combined_limit"),
                "rs_r1_rt_combined", _join(_group(reservation=20.0), _provider(STORAGE, "S", max_share=1.0)))
    assert _flows(step)[("S|flow", "S|state", "elec")][0] == pytest.approx(2.5, abs=1e-6)
    assert _reserve(step, "S|flow") == pytest.approx(20.0, abs=1e-6)
    assert _shortfall(step) == pytest.approx(0.0, abs=1e-6)


# ── R6: increase_reserve_ratio of a storage counts its discharge and its charging draw ─────────────────────────
#
# 1 step; elec -50 met by cheap; dynamic_only reserve; S (max_share 0: it offers no reserve) with
# increase_reserve_ratio 0.1 and its charge fixed by a profile at 0.5 (separate: 10 into the storage, drawing 12.5;
# round_trip: 11.25 into the storage, drawing 12.5); the discharge costs 20 (more than cheap), so d = 0.  Nobody
# provides: the shortfall is the requirement 0.1 * (0 + 12.5) = 1.25.


@pytest.mark.solver
@pytest.mark.parametrize("kind", ["separate", "round_trip"])
def test_r6_increase_reserve_ratio_counts_the_charging_draw(tmp_path_factory, kind) -> None:
    from tests.model.test_storage_flow_links import _profile

    part = (_separate(**SIZES, charge_discharge_method="simultaneous_allowed", storage_state_start=0.5,
                      other_operational_cost=20.0) if kind == "separate"
            else _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                             other_operational_cost=20.0, charge_discharge_method="simultaneous_allowed"))
    step = _run(tmp_path_factory, _base(**R1_BASE), part, f"rs_r6_{kind}",
                _join(_group(method="dynamic_only"), _provider(STORAGE, "S", increase_reserve_ratio=0.1, max_share=0.0),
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
                            other_operational_cost=cost, charge_discharge_method="simultaneous_allowed"),
                f"rs_r7_{case}", _join(_group(reservation=20.0, ud=ud), _provider(STORAGE, "S", ud=ud, max_share=1.0),
                                       _profile("storage__profile", ["S", "f"], [value], method, target)))
    flows = _flows(step)
    assert flows.get(("S|flow", "elec", "S|state"), [0.0])[0] == pytest.approx(charge, abs=1e-6)
    assert flows.get(("S|flow", "S|state", "elec"), [0.0])[0] == pytest.approx(discharge, abs=1e-6)
    assert _reserve(step, "S|flow") >= 20.0 - 1e-6     # it may hold more at no cost
    assert _shortfall(step) == pytest.approx(0.0, abs=1e-6)
