"""Max holding time (``storage_max_advance_time``, ``storage_max_delay_time``): the hand-derived cases.

Every model is ``tests/fixtures/tests.json`` alternative ``init`` (period p2020, solve ``y2020_2day_dispatch``,
hourly steps ``t0001``…) plus an override alternative built from JSON.  Node ``elec`` is a balance node with a demand
of 100 MW in every step (inflow −100) unless a case says otherwise; unit ``gen`` (200 MW) has a variable cost given
per step (the "price").  A load-shifting storage ``S`` on ``elec``: ``round_trip`` with ``efficiency`` 1,
bind_forward_only, fix_nothing; E (``unit_size_energy``), F (``unit_size_flow``) and the baseline share b
(``storage_state_reference_value``) per case.  The storage starts at b·E and ends at it.

The objective counts each operating cost times one factor k (the share of the year the solve stands for); a case
compares objectives of the same solve: obj_a / obj_b = cost_a / cost_b.  Costs are derived by hand below each case:
"base" is the cost with no shift, Σ_t price_t · 100.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import RunCache, b64, build, cstr_over, utf8
from tests.model.test_round_trip_storage import _obj, _round_trip, _tmap, _value

pytestmark = pytest.mark.solver

_RUNS = RunCache()
#: A variable cost per MWh charged and per MWh discharged: a shift must gain more than 22 per MWh.
COST = dict(other_operational_cost=11.0, other_operational_cost_method="both_directions")


def _model(steps: int, units: dict, *, demand: "float | list[float]" = 100.0, extra: tuple = ((), ())):
    """``(entities, values)``: ``elec`` with the demand, the units ``{name: (MW, CUR/MWh or a price per step)}``."""
    load = [demand] * steps if not isinstance(demand, list) else demand
    entities = [["node", "elec", None]]
    values = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", float(steps)]]},
                                                          "map")],
              ["node", "elec", "node_type", b64("balance", "str")],
              ["node", "elec", "inflow", _tmap([-x for x in load])]]
    for name, (mw, cost) in units.items():
        entities += [["unit", name, None], ["unit__outputNode", [name, "elec"], None]]
        values += [["unit", name, "existing", b64(float(mw), "float")],
                   ["unit__outputNode", [name, "elec"], "other_operational_cost",
                    _tmap(cost) if isinstance(cost, list) else b64(float(cost), "float")]]
    return entities + list(extra[0]), values + list(extra[1])


def _storage(name: str = "S", **parameters) -> tuple:
    """A lossless round_trip storage ``name`` on elec, starting free (the holding time puts it at its baseline)."""
    raw = {"efficiency": 1.0, "number_of_existing_storages": 1.0,
           "storage_binding_method": "bind_forward_only", "storage_start_end_method": "fix_nothing",
           "storage_state_start": None, **parameters}
    ents, vals = _round_trip(**raw)
    if name == "S":
        return ents, vals
    return ([["storage", name, None], ["storage__node", [name, "elec"], None]],
            [[c, name, p, v] for c, _n, p, v in vals])


def _solve(tmp_path_factory, alt: str, *parts, extra_values: list = ()) -> dict:
    entities = [e for p in parts for e in p[0]]
    values = [v for p in parts for v in p[1]] + list(extra_values)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=["init"], entities=entities)
    return steps


def _last(tmp_path_factory, alt: str, *parts, extra_values: list = ()):
    return list(_solve(tmp_path_factory, alt, *parts, extra_values=extra_values).values())[-1]


def _state(step, energy: float, node: str = "S|state") -> list[float]:
    return [v * energy for v in _value(step, "v_state", n=node)]


# ── H1: N = 1, a single 1-h peak ─────────────────────────────────────────────────────────────────────────────────
#
# 24 steps; price 10 at t0001-t0004, 50 at t0012, 30 elsewhere.  S: E 100, F 30, b 0.5 (50 MWh), exclusive_mip (no
# charge and discharge in one step: H2 shows what that does).
# base = 100·(4·10 + 50 + 19·30) = 66 000.
# N_a = N_d = 1: a shifted MWh returns in the next hour.  Profitable adjacent shifts: t0004 (10) → t0005 (30), charge
# 30 then give it back, 20·30 = 600; and the peak t0012 with t0011 or t0013 (30): 20·30 = 600 (advance or delay, the
# same cost).  Cost 66 000 − 1 200 = 64 800.  State: 80 at t0004, 50 at t0005; at t0012 either 50 (advance from
# t0011) or 20 (delay to t0013); 50 at t0010 and from t0014.
# N_a = N_d = 24 (no binding window): the 50 MWh above b (E 100) charged in t0001-t0004 serve t0012 (F 30: 40·30)
# and a 30-h (20·20): 1 600.  Discharging at t0012 below b gains nothing more (no cheaper hour after it, and the
# flow at t0012 is already F).  Cost 64 400.

H1_PRICE = [10.0] * 4 + [30.0] * 7 + [50.0] + [30.0] * 12


def _h1(tmp_path_factory, n: float):
    return _last(tmp_path_factory, f"twb_h1_{n:g}", _model(24, {"gen": (200, H1_PRICE)}),
                 _storage(unit_size_energy=100.0, unit_size_flow=30.0, storage_state_reference_value=0.5,
                          storage_max_advance_time=n, storage_max_delay_time=n,
                          storage_method="round_trip_exclusive_mip"))


def test_h1_one_hour_shift_sits_next_to_the_peak(tmp_path_factory) -> None:
    one, day = _h1(tmp_path_factory, 1.0), _h1(tmp_path_factory, 24.0)
    assert _obj(one) / _obj(day) == pytest.approx(64800.0 / 64400.0, rel=1e-9)
    s = _state(one, 100.0)
    assert s[3] == pytest.approx(80.0, abs=1e-6) and s[4] == pytest.approx(50.0, abs=1e-6)
    assert s[9] == pytest.approx(50.0, abs=1e-6) and s[13:] == pytest.approx([50.0] * 11, abs=1e-6)
    assert min(abs(s[11] - 50.0), abs(s[11] - 20.0)) < 1e-6
    rows = cstr_over(build(one.flex_data), "storage_holding_baseline")
    assert rows["t"].to_list() == ["t0024"]             # the end of the solve (it starts at b by fix_start)


# ── H2: a peak and a trough 12 h later, N = 3 (Zerrahn & Schill) ─────────────────────────────────────────────────
#
# 30 steps; demand 100, 120 at t0006-t0011, 80 at t0023-t0026; cheap 100 MW at 10, peak 20 MW at 50.  S: E 200,
# F 10, b 0.5 (100 MWh), N_a = N_d = 3.  The only gain: load cut in the peak (50) and made up in the trough (10),
# 12 h later: 40 per MWh.  base = 20·100·10 + 6·(100·10 + 20·50) + 4·80·10 = 35 200.
# exclusive_mip (charge or discharge in a step): a deficit older than 3 h cannot be held, so no shift: 35 200.
# combined_limit (charge + discharge ≤ F): charging and discharging 5 MW each hour keeps renewing the window, so a
# deficit D ≤ 3·5 = 15 MWh is held from the peak to the trough: 35 200 − 15·40 = 34 600.
# simultaneous_allowed (each up to F): 10 MW both ways, D ≤ 3·10 = 30: 35 200 − 30·40 = 34 000 (and W-0667).

H2_DEMAND = [100.0] * 5 + [120.0] * 6 + [100.0] * 11 + [80.0] * 4 + [100.0] * 4


def _h2(tmp_path_factory, method: str):
    return _last(tmp_path_factory, f"twb_h2_{method}", _model(30, {"cheap": (100, 10.0), "peak": (20, 50.0)},
                                                                demand=H2_DEMAND),
                 _storage(unit_size_energy=200.0, unit_size_flow=10.0, storage_state_reference_value=0.5,
                          storage_max_advance_time=3.0, storage_max_delay_time=3.0, storage_method=f"round_trip_{method}"))


def test_h2_trough_twelve_hours_later(tmp_path_factory, caplog) -> None:
    exact = _h2(tmp_path_factory, "exclusive_mip")
    combined = _h2(tmp_path_factory, "combined_limit")
    assert not [r for r in caplog.records if "W-0667" in r.getMessage()]
    simultaneous = _h2(tmp_path_factory, "simultaneous_allowed")
    assert [r for r in caplog.records if r.name == "flextool.warnings" and "W-0667" in r.getMessage()]
    assert _obj(combined) / _obj(exact) == pytest.approx(34600.0 / 35200.0, rel=1e-9)
    assert _obj(simultaneous) / _obj(exact) == pytest.approx(34000.0 / 35200.0, rel=1e-9)
    # A lossless simultaneous_allowed storage without cost keeps its two flows (no signed flow) under a holding time.
    assert simultaneous.flex_data.process_source_sink_2way_1var is None or \
        simultaneous.flex_data.process_source_sink_2way_1var.height == 0
    # In the quiet hours t0012-t0022 (t0017 here): no deficit with exclusive_mip, 15 MWh with combined_limit.
    assert _state(exact, 200.0)[16] == pytest.approx(100.0, abs=1e-6)
    assert _state(combined, 200.0)[16] == pytest.approx(85.0, abs=1e-6)


# ── H3: a mixed-sign excursion ───────────────────────────────────────────────────────────────────────────────────
#
# 24 steps; price 50 at t0002 and t0006, 10 at t0003-t0004, 30 elsewhere.  S: E 200, F 30, b 0.5, exclusive_mip,
# other_operational_cost 11 per MWh each way (a 1-h shift between 30 and 10 or 50 does not pay its 22; between 50
# and 10 it gains 18 per MWh).  base = 100·(2·50 + 2·10 + 20·30) = 72 000.
# N_a = N_d = 2: discharge 30 at t0002 (deficit 30, the window t0001-t0002 holds the t0002 discharge), charge 30 at
# t0003 (back at b), charge 30 at t0004 (surplus 30; the window t0003-t0004 holds 60 of charge), hold at t0005
# (window t0004-t0005: 30), give it at t0006.  Gains 2·30·18 = 1 080; cost 70 920.  State 100, 70, 100, 130, 130,
# 100, 100 … (the same states if the t0003 charge is read as the surplus and the t0004 one as the repayment).
# N = 1: the surplus of t0004 cannot wait to t0006: only t0002 → t0003 (540): cost 71 460.

H3_PRICE = [30.0, 50.0, 10.0, 10.0, 30.0, 50.0] + [30.0] * 18


def _h3(tmp_path_factory, n: float, rolling: bool = False, horizon: float = 8.0):
    roll = ([["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
             ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(4.0, "float")],
             ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(horizon, "float")]] if rolling else [])
    return _solve(tmp_path_factory, f"twb_h3_{n:g}_{rolling}_{horizon:g}", _model(24, {"gen": (200, H3_PRICE)}),
                  _storage(unit_size_energy=200.0, unit_size_flow=30.0, storage_state_reference_value=0.5,
                           storage_max_advance_time=n, storage_max_delay_time=n,
                           storage_method="round_trip_exclusive_mip", **COST), extra_values=roll)


def test_h3_deficit_repaid_then_surplus(tmp_path_factory) -> None:
    two = list(_h3(tmp_path_factory, 2.0).values())[-1]
    one = list(_h3(tmp_path_factory, 1.0).values())[-1]
    assert _obj(two) / _obj(one) == pytest.approx(70920.0 / 71460.0, rel=1e-9)
    assert _state(two, 200.0)[:7] == pytest.approx([100.0, 70.0, 100.0, 130.0, 130.0, 100.0, 100.0], abs=1e-6)


# ── H4: a roll boundary inside a shift ───────────────────────────────────────────────────────────────────────────
#
# H3 with N = 2, rolling: jump 4 h, horizon 8 h (rolls t0001-t0008, t0005-t0012, …).  Roll 1 realizes t0001-t0004
# and ends at 130 (the surplus 30 charged at t0004).  Its history: the steps that end after 4 − 2 = 2 h: t0003 (hours
# 2-3) and t0004 (3-4), each 30 MWh in, nothing out.  Roll 2 adds the t0004 charge to the window of t0005 (H_in 30)
# and gives the surplus at t0006: the realized states are the single solve's.

def test_h4_rolling_carries_the_history(tmp_path_factory) -> None:
    single = list(_h3(tmp_path_factory, 2.0).values())[-1]
    rolls = list(_h3(tmp_path_factory, 2.0, rolling=True).values())
    realized = [v for roll in rolls for v in _state(roll, 200.0)[:4]][:24]
    assert realized == pytest.approx(_state(single, 200.0), abs=1e-6)
    hist = rolls[1].flex_data.holding_history                     # what roll 0 handed over
    assert hist.select("node", "period").rows() == [("S|state", "p2020")] * 2
    assert hist.select("start", "duration", "q_in", "q_out").to_numpy().ravel().tolist() == pytest.approx(
        [2.0, 1.0, 30.0, 0.0, 3.0, 1.0, 30.0, 0.0], abs=1e-6)


# H4 with a horizon of 5 h: roll 1 realizes t0001-t0004 (to 4 h) and sees only to 5 h, less than N = 2 h after its last
# realised step, and the storage has no baseline step in between (its state ends at b only at 24 h): it could charge
# at t0004 a surplus that roll 2 cannot give back by 6 h.  Error naming the storage, N and the roll.

def test_h4_horizon_shorter_than_jump_plus_n_is_an_error(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match=r"storage 'S': roll '[^']*' of a rolling solve realises its time "
                                                  r"steps up to 4 h .* horizon ends at 5 h, less than the max holding "
                                                  r"time of 2 h later"):
        _h3(tmp_path_factory, 2.0, rolling=True, horizon=5.0)


# ── H5: 3-h steps, N = 4 (α = 1/3) ───────────────────────────────────────────────────────────────────────────────
#
# The solve's new_stepduration 3 h: 8 steps of 3 h; price per step 10, 30, 50, then 30.  S: E 1000, F 30 (90 MWh per
# step), b 0 (only a surplus), exclusive_mip, N_a = 4.  The window of the end of step 2 holds step 2 and the last
# hour of step 1 (α = 1/3): surplus_2 ≤ q_in(1)/3 + q_in(2).  With x charged in step 1, y given in step 2 and z in
# step 3 (back at b = 0): y ≥ 2x/3, z = x − y; cost change 10x − 30y − 50z is least at x 90, y 60, z 30: −2 400.
# (Charging in step 2 instead: −20·90 = −1 800.)  base = 300·(10 + 30 + 50 + 5·30) = 72 000: cost 69 600.
# N_a = 6 (the window of step 2 holds step 1 whole): x 90, z 90: −3 600, cost 68 400.

H5_PRICE = [10.0] * 3 + [30.0] * 3 + [50.0] * 3 + [30.0] * 15


def _h5(tmp_path_factory, n: float):
    coarse = [["solve", "y2020_2day_dispatch", "new_stepduration", b64(3.0, "float")]]
    return _last(tmp_path_factory, f"twb_h5_{n:g}", _model(24, {"gen": (200, H5_PRICE)}),
                 _storage(unit_size_energy=1000.0, unit_size_flow=30.0, storage_state_reference_value=0.0,
                          storage_max_advance_time=n, storage_method="round_trip_exclusive_mip"),
                 extra_values=coarse)


def test_h5_a_step_partly_in_the_window_counts_its_share(tmp_path_factory) -> None:
    four, six = _h5(tmp_path_factory, 4.0), _h5(tmp_path_factory, 6.0)
    assert _obj(four) / _obj(six) == pytest.approx(69600.0 / 68400.0, rel=1e-9)
    assert _state(four, 1000.0)[:4] == pytest.approx([90.0, 30.0, 0.0, 0.0], abs=1e-6)


def test_h5_holding_time_shorter_than_a_step_is_an_error(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match=r"storage_max_advance_time 2 h is shorter than its time step of 3 h"):
        _h5(tmp_path_factory, 2.0)


# ── H6: self-discharge with b > 0 ────────────────────────────────────────────────────────────────────────────────
#
# 24 steps, price 30 throughout; S: E 100, F 30, b 0.5, N_a = N_d = 2, self_discharge_loss 0.01 per hour
# (h = ln 1.01 per step), other_operational_cost 11 per MWh each way.  The storage only leaks; a deficit no
# discharge explains breaks the delay row, so the storage charges the leak of its baseline in every step:
# S_t = e^{−h}·S_{t−1} + q·(1 − e^{−h})/h stays at 50 with q = h·50 MWh per step, at 30 + 11 per MWh.  (Sitting
# below b for up to 2 h after a discharge would leak less, about 30·h·30 per hour, but a discharge and its
# repayment cost 22 per MWh.)  Cost 72 000 + 24·50·h·41; the same storage without a loss costs the base 72 000.

def _h6(tmp_path_factory, loss: float):
    return _last(tmp_path_factory, f"twb_h6_{loss:g}", _model(24, {"gen": (200, 30.0)}),
                 _storage(unit_size_energy=100.0, unit_size_flow=30.0, storage_state_reference_value=0.5,
                          storage_max_advance_time=2.0, storage_max_delay_time=2.0, self_discharge_loss=loss,
                          **COST))


def test_h6_baseline_leak_is_made_up(tmp_path_factory) -> None:
    import math
    lossy, clean = _h6(tmp_path_factory, 0.01), _h6(tmp_path_factory, 0.0)
    h = math.log(1.01)
    assert _obj(lossy) / _obj(clean) == pytest.approx((72000.0 + 24 * 50 * h * 41) / 72000.0, rel=1e-9)
    assert _state(lossy, 100.0) == pytest.approx([50.0] * 24, abs=1e-6)


# ── H7: asymmetric, N_a = 1, N_d = 4 ─────────────────────────────────────────────────────────────────────────────
#
# 12 steps; price 10 at t0003 and t0009, 50 at t0006, 30 elsewhere; S: E 100, F 30, b 0.5, other_operational_cost
# 11 per MWh each way (both_directions): a shift by an hour (20) does not pay its 22, the peak against a trough (40)
# gains 18 per MWh.  base = 100·(2·10 + 50 + 9·30) = 34 000.
# N_a = 1, N_d = 4: the earlier trough (3 h before the peak) would be an advance, the later one (3 h after) a delay:
# only the delay: discharge 30 at t0006, charge 30 at t0009: 30·18 = 540, cost 33 460.  State 20 at t0006-t0008.
# N_a = N_d = 1: no shift, 34 000.
#
# Only N_d = 1 given, with the trough at t0003 and the peak at t0008 (5 h later; base 100·(10 + 50 + 10·30) =
# 36 000): the advance is limited only by the capacity: charge 30 at t0003, give it at t0008: 540, cost 35 460;
# with N_a = 1 too: none, 36 000.

H7_PRICE = [30.0, 30.0, 10.0, 30.0, 30.0, 50.0, 30.0, 30.0, 10.0, 30.0, 30.0, 30.0]
H8_PRICE = [30.0, 30.0, 10.0, 30.0, 30.0, 30.0, 30.0, 50.0, 30.0, 30.0, 30.0, 30.0]


def _h7(tmp_path_factory, price: list, name: str, **holding):
    return _last(tmp_path_factory, f"twb_h7_{name}", _model(12, {"gen": (200, price)}),
                 _storage(unit_size_energy=100.0, unit_size_flow=30.0, storage_state_reference_value=0.5,
                          **COST, **holding))


def test_h7_advance_and_delay_apart(tmp_path_factory) -> None:
    asym = _h7(tmp_path_factory, H7_PRICE, "asym", storage_max_advance_time=1.0, storage_max_delay_time=4.0)
    tight = _h7(tmp_path_factory, H7_PRICE, "tight", storage_max_advance_time=1.0, storage_max_delay_time=1.0)
    assert _obj(asym) / _obj(tight) == pytest.approx(33460.0 / 34000.0, rel=1e-9)
    assert _state(asym, 100.0) == pytest.approx([50.0] * 5 + [20.0] * 3 + [50.0] * 4, abs=1e-6)


def test_h8_only_the_delay_time_given(tmp_path_factory) -> None:
    delay_only = _h7(tmp_path_factory, H8_PRICE, "delay_only", storage_max_delay_time=1.0)
    both = _h7(tmp_path_factory, H8_PRICE, "both", storage_max_advance_time=1.0, storage_max_delay_time=1.0)
    assert _obj(delay_only) / _obj(both) == pytest.approx(35460.0 / 36000.0, rel=1e-9)
    assert _state(delay_only, 100.0) == pytest.approx([50.0] * 2 + [80.0] * 5 + [50.0] * 5, abs=1e-6)
    assert cstr_over(build(delay_only.flex_data), "storage_holding_advance") is None


# ── H9: a storage group ──────────────────────────────────────────────────────────────────────────────────────────
#
# H7's prices; two storages S1, S2 (E 50, F 15, b 0.5 each, the cost of H7), group g (group__storage S1, S2) with
# storage_max_advance_time 1 and storage_max_delay_time 4 (no holding time of their own).  The pool's deficit (the
# sum below the summed baselines) is limited by what left either storage in the last 4 h: together they give 30 at
# t0006 and take it back at t0009: 540, as H7.  With storage_max_delay_time 1: no shift.

def _h9(tmp_path_factory, n: float):
    parts = [_model(12, {"gen": (200, H7_PRICE)})]
    for name in ("S1", "S2"):
        parts.append(_storage(name, unit_size_energy=50.0, unit_size_flow=15.0, storage_state_reference_value=0.5,
                              **COST))
    group = ([["group", "g", None], ["group__storage", ["g", "S1"], None], ["group__storage", ["g", "S2"], None]],
             [["group", "g", "storage_max_advance_time", b64(1.0, "float")],
              ["group", "g", "storage_max_delay_time", b64(n, "float")]])
    return _last(tmp_path_factory, f"twb_h9_{n:g}", *parts, group)


def test_h9_group_pool(tmp_path_factory) -> None:
    four, one = _h9(tmp_path_factory, 4.0), _h9(tmp_path_factory, 1.0)
    assert _obj(four) / _obj(one) == pytest.approx(33460.0 / 34000.0, rel=1e-9)
    total = [a + b for a, b in zip(_state(four, 50.0, "S1|state"), _state(four, 50.0, "S2|state"))]
    assert total == pytest.approx([50.0] * 5 + [20.0] * 3 + [50.0] * 4, abs=1e-6)
    pb = build(four.flex_data)
    assert cstr_over(pb, "storage_holding_delay_group") is not None
    assert cstr_over(pb, "storage_holding_delay") is None


# ── Rejections ───────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("extra", "match"), [
    (dict(storage_state_reference_value=None), "need storage_state_reference_value"),
    (dict(storage_start_end_method="fix_start", storage_state_start=0.5), "fixes the start"),
    (dict(storage_binding_method="bind_intraperiod_blocks"), "bind_intraperiod_blocks"),
])
def test_rejections(tmp_path_factory, extra, match) -> None:
    params = dict(unit_size_energy=100.0, unit_size_flow=30.0, storage_state_reference_value=0.5,
                  storage_max_delay_time=2.0)
    params.update(extra)
    with pytest.raises(FlexToolConfigError, match=match):
        _solve(tmp_path_factory, f"twb_bad_{match[:12]}", _model(12, {"gen": (200, 30.0)}), _storage(**params))


# ── H10: stochastic forecasts (realization rolls) ────────────────────────────────────────────────────────────────
#
# tests/fixtures/stochastics.json scenario 1_week_rolling_wind: rolls of a 24-h jump and a 96-h horizon over a week;
# each roll dispatches its jump under period1 and looks ahead with the forecasts period1_{upper, lower, mid}.
# hydro_reservoir (node_is_the_storage, 5000 MWh) gets storage_state_reference_value 0.5 and
# storage_max_advance_time = storage_max_delay_time = 48, its start free (fix_nothing): it starts at 2500 MWh.
# Each forecast holds its own rows along its path (the steps after the jump in the forecast period).  A roll's
# horizon end inside the week is no baseline step (the next roll continues); the last roll ends the week (t0168)
# at 2500.  Every roll after the first continues the history the roll before handed over.

def test_h10_forecasts_hold_their_own_windows(tmp_path_factory) -> None:
    from tests.model._weekly_rolling import ROLL_CHAIN, STOCHASTICS_JSON

    steps, _wf, _scen = _RUNS.get(
        tmp_path_factory, alt="twb_h10", fixture_json=STOCHASTICS_JSON,
        base_chain=ROLL_CHAIN,
        values=[["storage", "hydro_reservoir", "storage_start_end_method", b64("fix_nothing", "str")],
                ["storage", "hydro_reservoir", "storage_state_reference_value", b64(0.5, "float")],
                ["storage", "hydro_reservoir", "storage_max_advance_time", b64(48.0, "float")],
                ["storage", "hydro_reservoir", "storage_max_delay_time", b64(48.0, "float")]])
    rolls = [s for s in steps.values() if s.solution is not None]
    first = build(rolls[0].flex_data)
    assert {"period1_upper", "period1_lower", "period1_mid"} <= set(cstr_over(first, "storage_holding_advance")["d"])
    assert cstr_over(first, "storage_holding_baseline") is None
    last = rolls[-1]
    rows = cstr_over(build(last.flex_data), "storage_holding_baseline")
    assert rows.select("d", "t").rows() == [("period1", "t0168")]
    end = utf8(last.solution.value("v_state")).filter((pl.col("n") == "hydro_reservoir") & (pl.col("t") == "t0168"))
    assert float(end["value"][0]) * 5000.0 == pytest.approx(2500.0, abs=1e-5)
    assert all(r.flex_data.holding_history is not None for r in rolls[1:])


# ── H11: two periods, the seam ───────────────────────────────────────────────────────────────────────────────────
#
# The solve holds p2020 and p2025 (both the 12 steps of H7, years_represented 5 each); S as in H7 (E 100, F 30, the
# cost 11 each way) with N_a = 1, N_d = 4, bind_forward_only.  The state runs from the end of p2020 into p2025.  Each
# period gains H7's 540 (the delay t0006 → t0009).  With storage_state_reference_value {p2020: 0.4, p2025: 0.6} the
# baseline is 40 MWh in p2020 and 60 in p2025: p2020 ends at 40 and p2025 starts from 40 + (60 − 40) = 60 (the seam
# moves the level with the baseline, at no cost: nothing is bought for it).  States: p2020 40 / 10 at t0006-t0008,
# p2025 60 / 30 at t0006-t0008; the objective equals the case with 0.5 in both periods (50 / 20).

TWO_PERIODS = [["solve", "y2020_2day_dispatch", "period_timeset",
                b64({"index_type": "str", "index_name": "period", "data": [["p2020", "2day"], ["p2025", "2day"]]},
                    "map")],
               ["solve", "y2020_2day_dispatch", "realized_periods",
                b64({"value_type": "str", "index_name": "period", "data": ["p2020", "p2025"]}, "array")],
               ["solve", "y2020_2day_dispatch", "years_represented",
                b64({"index_type": "str", "index_name": "period", "data": [["p2020", 5.0], ["p2025", 5.0]]}, "map")]]
PER_PERIOD = b64({"index_type": "str", "index_name": "period", "data": [["p2020", 0.4], ["p2025", 0.6]]}, "map")
SHIFT = [0.0] * 5 + [-30.0] * 3 + [0.0] * 4          # the delay of H7 around the baseline


def _two(step, energy: float = 100.0, nodes=("S|state",)) -> dict:
    """{period: the summed state of ``nodes`` (MWh) per step}."""
    state = utf8(step.solution.value("v_state")).filter(pl.col("n").is_in(list(nodes)))
    return {p: [v * energy for v in state.filter(pl.col("d") == p).group_by("t").agg(pl.col("value").sum())
                .sort("t")["value"].to_list()] for p in ("p2020", "p2025")}


def _h11(tmp_path_factory, name: str, ref, extra: list = (), **storage):
    return _solve(tmp_path_factory, f"twb_h11_{name}", _model(12, {"gen": (200, H7_PRICE)}),
                  _storage(**{"unit_size_energy": 100.0, "unit_size_flow": 30.0, "storage_state_reference_value": ref,
                              "storage_max_advance_time": 1.0, "storage_max_delay_time": 4.0, **COST, **storage}),
                  extra_values=TWO_PERIODS + list(extra))


def test_h11_the_level_moves_with_the_baseline_at_the_seam(tmp_path_factory) -> None:
    same = list(_h11(tmp_path_factory, "same", 0.5).values())[-1]
    seam = list(_h11(tmp_path_factory, "seam", PER_PERIOD).values())[-1]
    assert _obj(seam) == pytest.approx(_obj(same), rel=1e-12)
    states = _two(seam)
    assert states["p2020"] == pytest.approx([40.0 + x for x in SHIFT], abs=1e-6)
    assert states["p2025"] == pytest.approx([60.0 + x for x in SHIFT], abs=1e-6)
    assert sorted(cstr_over(build(seam.flex_data), "storage_holding_baseline").select("d", "t").rows()) == [
        ("p2020", "t0012"), ("p2025", "t0012")]
    # What the outputs add to the state p2025 starts from (the self-discharge writer): 60 − 40.
    from flextool.engine.model.core._storage_holding import seam_energy
    moved = seam_energy(seam.flex_data, lambda var, dims: None)
    assert moved.select("n", "d", "t").rows() == [("S|state", "p2025", "t0001")]
    assert moved["value"].to_list() == pytest.approx([20.0])


# H12: capacity the solve invests in.  H11's storage with 0.5 in both periods, investment allowed in p2025
# (invest_periods p2025, invest_method invest_no_limit, invest_cost_energy 0.01: next to nothing, lifetime 20; its flow tied by
# unit size: 30 MW per 100 MWh).  Each MW of flow at the peak t0006 of p2025 gains 18 per MWh (the delay to t0009),
# up to the 100 MW of load there (more discharge has no load to replace): x = 7/3 more units, 333.3 MWh and 100 MW.
# The baseline is 50 MWh in p2020 and 0.5 · 333.3 = 166.7 in p2025, a variable term (invested × unit size × 0.5):
# p2025 starts from 50 + 116.7.  States: p2020 50 / 20 at t0006-t0008; p2025 166.7 / 66.7.

def test_h12_the_seam_with_invested_capacity(tmp_path_factory) -> None:
    invest = [["solve", "y2020_2day_dispatch", "invest_periods",
               b64({"value_type": "str", "index_name": "period", "data": ["p2025"]}, "array")]]
    step = list(_h11(tmp_path_factory, "invest", 0.5, invest, invest_method="invest_no_limit",
                     invest_cost_energy=0.01, lifetime_technical=20.0,
                     tie_energy_power_ratio_method="tie_by_unit_size").values())[-1]
    states = _two(step)
    assert states["p2020"] == pytest.approx([50.0 + x for x in SHIFT], abs=1e-6)
    b = 0.5 * 100.0 * (1.0 + 7.0 / 3.0)
    assert states["p2025"] == pytest.approx([b + x * 100.0 / 30.0 for x in SHIFT], abs=1e-6)


# H13: a group.  H9's storages S1, S2 (E 50, F 15 each, the cost of H7) with storage_state_reference_value
# {p2020: 0.4, p2025: 0.6} each, group g with N_a 1 / N_d 4, two periods: the summed baseline is 40 in p2020 and
# 60 in p2025; each storage moves with its own baseline at the seam (+10 each).  Summed states as H11; the objective
# equals the group with 0.5 in both periods.

def _h13(tmp_path_factory, name: str, ref):
    parts = [_model(12, {"gen": (200, H7_PRICE)})]
    for storage in ("S1", "S2"):
        parts.append(_storage(storage, unit_size_energy=50.0, unit_size_flow=15.0, storage_state_reference_value=ref,
                              **COST))
    group = ([["group", "g", None], ["group__storage", ["g", "S1"], None], ["group__storage", ["g", "S2"], None]],
             [["group", "g", "storage_max_advance_time", b64(1.0, "float")],
              ["group", "g", "storage_max_delay_time", b64(4.0, "float")]])
    return list(_solve(tmp_path_factory, f"twb_h13_{name}", *parts, group, extra_values=TWO_PERIODS).values())[-1]


def test_h13_a_group_moves_with_its_summed_baseline(tmp_path_factory) -> None:
    seam, same = _h13(tmp_path_factory, "seam", PER_PERIOD), _h13(tmp_path_factory, "same", 0.5)
    assert _obj(seam) == pytest.approx(_obj(same), rel=1e-12)
    states = _two(seam, 50.0, ("S1|state", "S2|state"))
    assert states["p2020"] == pytest.approx([40.0 + x for x in SHIFT], abs=1e-6)
    assert states["p2025"] == pytest.approx([60.0 + x for x in SHIFT], abs=1e-6)


# H14: rolling.  H11's seam case rolled over the two periods: (a) jump 6 h, horizon 12 h: the roll t0007 (p2020) -
# t0006 (p2025) holds the seam inside it; (b) jump 12 h, horizon 16 h: a roll ends its realised part at the end of
# p2020 and the next starts at p2025's first step from the carried state, moved by the carried baseline (40 → 60).
# Both realise the single solve's states.

def test_h14_the_seam_in_rolling_solves(tmp_path_factory) -> None:
    from flextool.engine.model import _windows

    single = _two(list(_h11(tmp_path_factory, "seam", PER_PERIOD).values())[-1])
    for jump, horizon in ((6.0, 12.0), (12.0, 16.0)):
        roll = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
                ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(jump, "float")],
                ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(horizon, "float")]]
        realized: dict = {"p2020": {}, "p2025": {}}
        for r in _h11(tmp_path_factory, f"roll_{jump:g}", PER_PERIOD, roll).values():
            done = {tuple(x) for x in utf8(_windows.realized_steps(r.flex_data)).select("d", "t").rows()}
            state = utf8(r.solution.value("v_state")).filter(pl.col("n") == "S|state")
            for p, t, v in state.select("d", "t", "value").rows():
                if (p, t) in done:
                    realized[p][t] = v * 100.0
        got = {p: [by[t] for t in sorted(by)] for p, by in realized.items()}
        assert got["p2020"] == pytest.approx(single["p2020"], abs=1e-6), (jump, horizon)
        assert got["p2025"] == pytest.approx(single["p2025"], abs=1e-6), (jump, horizon)


# H15: the seam and the other readers of the state before a period's first step.
# (a) H11's seam case with storage_balance_window 12 (one window per period): p2025's window starts from the moved
#     level 60 and ends there; the shifts of H11 stay inside the windows: H11's states and objective.
# (b) H11's seam case with bind_within_solve: p2020's first step wraps to p2025's last (60) and moves by 40 − 60:
#     the start level the outputs and the handoff report (_self_discharge.start_levels) is 40.

def test_h15_window_and_start_level_see_the_seam(tmp_path_factory) -> None:
    from flextool.engine.model import _self_discharge
    from flextool.engine.model.core._storage_windows_handoff import chosen

    plain = list(_h11(tmp_path_factory, "seam", PER_PERIOD).values())[-1]
    window = list(_h11(tmp_path_factory, "seam_window", PER_PERIOD, storage_balance_window=12.0).values())[-1]
    assert _obj(window) == pytest.approx(_obj(plain), rel=1e-12)
    assert _two(window) == {p: pytest.approx(v, abs=1e-6) for p, v in _two(plain).items()}
    cyclic = list(_h11(tmp_path_factory, "seam_cyclic", PER_PERIOD,
                       storage_binding_method="bind_within_solve").values())[-1]
    assert _two(cyclic) == {p: pytest.approx(v, abs=1e-6) for p, v in _two(plain).items()}
    state = utf8(cyclic.solution.value("v_state"))
    start = _self_discharge.start_levels(cyclic.flex_data, state, chosen(cyclic.solution))
    assert start.filter(pl.col("node") == "S|state")["value"].to_list() == pytest.approx([40.0])


# H16: the reported self-discharge at a seam that a decision moves.  H11's storage with 0.5 in both periods, holding
# times of 1 h, the price 30 throughout and a loss of 0.05 per hour (h = ln 1.05); in p2025 it builds 200 MWh beside 100,
# or retires 200 of 300.  It charges the leak of its baseline in every hour (H6), so p2025's first hour starts and ends at
# the new baseline b = 0.5 · 300 = 150, or 0.5 · 100 = 50, and loses h · b = 7.318525, or 2.439508 MWh.  Without the
# decision the hour would start from the old baseline (50, or 150): 4.898853, or 4.859180.

@pytest.mark.parametrize("existing, decision, baseline, loss", [
    (1.0, dict(invest_method="invest_total", invest_min_total=200.0, invest_max_total=200.0, invest_cost_energy=0.01,
               lifetime_technical=20.0), 150.0, 7.318525),
    (3.0, dict(invest_method="retire_total", retire_min_total=200.0, retire_max_total=200.0), 50.0, 2.439508)],
    ids=["built", "retired"])
def test_h16_the_reported_loss_counts_the_decided_capacity(tmp_path_factory, existing, decision, baseline, loss) -> None:
    from tests._support.result_frames import read_lean_parquet

    entities, values = _storage(
        unit_size_energy=100.0, unit_size_flow=30.0, storage_state_reference_value=0.5, storage_max_advance_time=1.0,
        storage_max_delay_time=1.0, self_discharge_loss=0.05, number_of_existing_storages=existing,
        tie_energy_power_ratio_method="tie_by_unit_size", **COST, **decision)
    model = _model(12, {"gen": (200, 30.0)})
    steps, wf, _scenario = _RUNS.get(
        tmp_path_factory, alt="twb_h16", entities=model[0] + entities, base_chain=["init"], results=True,
        values=model[1] + values + TWO_PERIODS + [["solve", "y2020_2day_dispatch", "invest_periods",
                                                   b64({"value_type": "str", "index_name": "period",
                                                        "data": ["p2025"]}, "array")]])
    step = list(steps.values())[-1]
    assert _two(step) == {"p2020": pytest.approx([50.0 * existing] * 12, abs=1e-6),
                          "p2025": pytest.approx([baseline] * 12, abs=1e-6)}
    reported = read_lean_parquet(wf / "output_raw" / f"v_self_discharge__{step.solve_name}.parquet")["S|state"]
    assert reported[(step.solve_name, "p2025", "t0001")] == pytest.approx(loss, abs=1e-6)


def test_time_varying_baseline_is_an_error(tmp_path_factory) -> None:
    params = dict(unit_size_energy=100.0, unit_size_flow=30.0, storage_max_delay_time=2.0,
                  storage_state_reference_value=_tmap([0.5] * 6 + [0.6] * 6))
    with pytest.raises(FlexToolConfigError, match="constant or per period"):
        _solve(tmp_path_factory, "twb_bad_varying", _model(12, {"gen": (200, 30.0)}), _storage(**params))
