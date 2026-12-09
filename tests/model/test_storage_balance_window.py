"""``storage_balance_window`` (time windows, spec i1031 §3.0 / §3.1): the hand-derived cases.

Every model is ``tests/fixtures/tests.json`` alternative ``init`` (period p2020, solve ``y2020_2day_dispatch``,
hourly steps ``t0001``…) plus an override alternative built from JSON (the builders of
``tests/model/test_round_trip_storage.py``).  Node ``elec`` is a balance node (penalties 10 000 CUR/MWh); unit
``cheap`` (10 CUR/MWh, 1000 MW) runs only where its availability is 1; unit ``peak`` (100 CUR/MWh, 200 MW) always.
A storage ``S`` on ``elec``: ``round_trip`` with ``round_trip_efficiency`` 0.81 (0.9 each way), E 100 MWh, F 22.5 MW,
``storage_binding_method`` bind_forward_only, ``fix_start`` at 0.

The objective counts each operating cost times one factor k (the share of the year the solve stands for); the
tests compare objectives between cases of the same solve.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import RunCache, b64, build, cstr_over, utf8
from tests.model.test_round_trip_storage import _base, _obj, _round_trip, _value

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SIZES = dict(unit_size_energy=100.0, unit_size_flow=22.5, number_of_existing_storages=1.0,
             storage_binding_method="bind_forward_only")
ETA = 0.9


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _steps(tmp_path_factory, alt: str, entities: list, values: list) -> dict:
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=["init"], entities=entities)
    return steps


def _last(tmp_path_factory, alt: str, entities: list, values: list):
    return list(_steps(tmp_path_factory, alt, entities, values).values())[-1]


def _state_mwh(step, node: str = "S|state", energy: float = 100.0) -> list[float]:
    return [v * energy for v in _value(step, "v_state", n=node)]


# ── A1: one storage, 48 h, W = 24 ────────────────────────────────────────────────────────────────────────────────
#
# cheap only in t0001-t0002; elec inflow -20 at t0018 (day 1) and t0036 (day 2).
# Without a window: S charges 2 x 22.222 = 44.444 MWh into the state in t0001-t0002 (drawing 49.383 from elec) and
# gives 20 at elec at t0018 and at t0036 (22.222 from the state each); peak 0.  Cost 49.383 * 10 = 493.83 (x k).
# The state at t0024 (24:00) is 22.222, not its start 0.
# W = 24: the windows are t0001-t0024 and t0025-t0048.  The state at 24:00 equals the start (0) and at 48:00 the
# state at 24:00, so day 1 stores only for t0018 (22.222 MWh, 246.91 CUR) and day 2 buys 20 MWh from peak (2000).
# Cost 246.91 + 2000 = 2246.91 (x k).

A1_BASE = dict(steps=48, inflow=[0.0] * 17 + [-20.0] + [0.0] * 17 + [-20.0] + [0.0] * 12,
               cheap_avail=[1.0, 1.0] + [0.0] * 46)
A1_COST_FREE = 44.444444444444444 / ETA * 10.0
A1_COST_W24 = 22.222222222222222 / ETA * 10.0 + 2000.0


def _a1(tmp_path_factory, window: "float | list | None", name: str = ""):
    base = _base(**A1_BASE)
    part = _round_trip(**SIZES, storage_balance_window=window)
    return _last(tmp_path_factory, f"twa_a1_{name or window}", base[0] + part[0], base[1] + part[1])


def test_a1_window_returns_the_state_each_day(tmp_path_factory) -> None:
    free = _a1(tmp_path_factory, None)
    daily = _a1(tmp_path_factory, 24.0)
    k = _obj(free) / A1_COST_FREE
    assert _obj(daily) == pytest.approx(k * A1_COST_W24, rel=1e-9)
    s_free, s_daily = _state_mwh(free), _state_mwh(daily)
    assert s_free[23] == pytest.approx(22.222222222, abs=1e-6)       # carried from day 1 into day 2
    assert s_daily[23] == pytest.approx(0.0, abs=1e-6)               # 24:00 = the start (0)
    assert s_daily[47] == pytest.approx(s_daily[23], abs=1e-6)       # 48:00 = 24:00
    rows = cstr_over(build(daily.flex_data), "storage_balance_window")
    assert sorted(rows["t"].to_list()) == ["t0024", "t0048"]


# ── A2: a storage group ──────────────────────────────────────────────────────────────────────────────────────────
#
# 24 h; elec inflow -20 at t0012; cheap only in t0020.  Two lossless storages on elec (round_trip_efficiency 1,
# E 100, F 22.5): S1 discharge_only, starting full (100 MWh); S2 starting empty.  Group g (group__storage S1, S2)
# with storage_balance_window 24: one window t0001-t0024, the summed state at 24:00 equals the sum at the start (100).
# S1 gives the 20 MWh at t0012 (free) and S2 refills the sum with 20 MWh from cheap at t0020: S1 ends at 80, S2 at
# 20, sum 100; cost 20 * 10 = 200 (x k).  The same window on S1 alone: S1 cannot charge, so it must end full and
# peak serves t0012: cost 20 * 100 = 2000 (x k).

A2_BASE = dict(steps=24, inflow=[0.0] * 11 + [-20.0] + [0.0] * 12, cheap_avail=[0.0] * 19 + [1.0] + [0.0] * 4)


def _named(name: str, part: tuple) -> tuple:
    """:func:`_round_trip`'s storage ``S`` renamed ``name``."""
    return ([["storage", name, None], ["storage__node", [name, "elec"], None]],
            [[c, name, p, v] for c, _n, p, v in part[1]])


def _a2(tmp_path_factory, where: str):
    base = _base(**A2_BASE)
    s1 = _named("S1", _round_trip(**SIZES, round_trip_efficiency=1.0, charge_discharge_method="discharge_only",
                                  storage_state_start=1.0,
                                  storage_balance_window=24.0 if where == "storage" else None))
    s2 = _named("S2", _round_trip(**SIZES, round_trip_efficiency=1.0))
    entities = base[0] + s1[0] + s2[0]
    values = base[1] + s1[1] + s2[1]
    if where == "group":
        entities += [["group", "g", None], ["group__storage", ["g", "S1"], None], ["group__storage", ["g", "S2"], None]]
        values += [["group", "g", "storage_balance_window", b64(24.0, "float")]]
    return _last(tmp_path_factory, f"twa_a2_{where}", entities, values)


def test_a2_group_sum_returns(tmp_path_factory) -> None:
    grouped = _a2(tmp_path_factory, "group")
    alone = _a2(tmp_path_factory, "storage")
    assert _obj(grouped) / _obj(alone) == pytest.approx(200.0 / 2000.0, rel=1e-9)
    s1, s2 = _state_mwh(grouped, "S1|state"), _state_mwh(grouped, "S2|state")
    assert s1[23] == pytest.approx(80.0, abs=1e-6)
    assert s2[23] == pytest.approx(20.0, abs=1e-6)
    assert _state_mwh(alone, "S1|state")[23] == pytest.approx(100.0, abs=1e-6)


# ── A3: a window boundary inside a time step ─────────────────────────────────────────────────────────────────────
#
# The solve's new_stepduration 3 h makes 3-h steps; W = 4 puts the boundary at 4 h inside the step 3-6 h: error.
# W = 6 (two whole steps) is accepted.


def test_a3_boundary_inside_a_step_is_an_error(tmp_path_factory) -> None:
    base = _base(**A1_BASE)
    coarse = [["solve", "y2020_2day_dispatch", "new_stepduration", b64(3.0, "float")]]
    part = _round_trip(**SIZES, storage_balance_window=4.0)
    with pytest.raises(FlexToolConfigError, match=r"storage 'S': storage_balance_window 4 h puts a window boundary "
                                                  r"inside the time step 't0004'"):
        _steps(tmp_path_factory, "twa_a3_4h", base[0] + part[0], base[1] + part[1] + coarse)
    ok = _round_trip(**SIZES, storage_balance_window=6.0)
    assert _obj(_last(tmp_path_factory, "twa_a3_6h", base[0] + ok[0], base[1] + ok[1] + coarse)) > 0.0


# ── A4: a date-time timeline from 06:00 ──────────────────────────────────────────────────────────────────────────
#
# Timeline dtl: 30 hourly steps 2030-01-01T06:00:00 ... 2030-01-02T11:00:00; the solve uses timeset dts (all 30).
# cheap only at 06:00 on day 1; elec inflow -20 at 2030-01-02T02:00.  W = 24 starts at midnight: the first window is
# 06:00-24:00 (18 h, its row at the step 23:00) and the second 00:00-12:00 (the period end, row at 11:00).  The
# storage cannot carry the 06:00 energy past midnight, so peak serves 02:00: cost 2000 (x k).  W = 30 is no multiple
# of 24: it starts at the period start and holds the whole period, so the storage carries 22.222 MWh from 06:00:
# cost 22.222 / 0.9 * 10 = 246.91 (x k).

DT_STEPS = [f"2030-01-01T{h:02d}:00:00" for h in range(6, 24)] + [f"2030-01-02T{h:02d}:00:00" for h in range(12)]


def _dt_map(values: dict[str, float]) -> list:
    return b64({"index_type": "str", "index_name": "time", "data": [[t, values.get(t, 0.0)] for t in DT_STEPS]},
               "map")


def _a4(tmp_path_factory, window: float):
    entities = [["timeline", "dtl", None], ["timeset", "dts", None], ["node", "elec", None],
                ["unit", "cheap", None], ["unit__outputNode", ["cheap", "elec"], None],
                ["unit", "peak", None], ["unit__outputNode", ["peak", "elec"], None]]
    values = [["timeline", "dtl", "timestep_duration",
               b64({"index_type": "str", "data": [[t, 1.0] for t in DT_STEPS]}, "map")],
              ["timeset", "dts", "timeline", b64("dtl", "str")],
              ["timeset", "dts", "timeset_duration", b64({"index_type": "str", "data": [[DT_STEPS[0], 30.0]]}, "map")],
              ["solve", "y2020_2day_dispatch", "period_timeset",
               b64({"index_type": "str", "index_name": "period", "data": [["p2020", "dts"]]}, "map")],
              ["node", "elec", "node_type", b64("balance", "str")],
              ["node", "elec", "inflow", _dt_map({"2030-01-02T02:00:00": -20.0})],
              ["unit", "cheap", "existing", b64(1000.0, "float")],
              ["unit", "cheap", "availability", _dt_map({DT_STEPS[0]: 1.0})],
              ["unit__outputNode", ["cheap", "elec"], "other_operational_cost", b64(10.0, "float")],
              ["unit", "peak", "existing", b64(200.0, "float")],
              ["unit__outputNode", ["peak", "elec"], "other_operational_cost", b64(100.0, "float")]]
    part = _round_trip(**SIZES, storage_balance_window=window)
    return _last(tmp_path_factory, f"twa_a4_{window}", entities + part[0], values + part[1])


def test_a4_date_time_windows_start_at_midnight(tmp_path_factory) -> None:
    daily = _a4(tmp_path_factory, 24.0)
    whole = _a4(tmp_path_factory, 30.0)
    assert _obj(daily) / _obj(whole) == pytest.approx(2000.0 / (22.222222222222222 / ETA * 10.0), rel=1e-9)
    rows = cstr_over(build(daily.flex_data), "storage_balance_window")
    assert sorted(rows["t"].to_list()) == ["2030-01-01T23:00:00", "2030-01-02T11:00:00"]
    rows = cstr_over(build(whole.flex_data), "storage_balance_window")
    assert rows["t"].to_list() == ["2030-01-02T11:00:00"]


# ── A4b: date-time names that jump ───────────────────────────────────────────────────────────────────────────────
#
# 24 hourly steps whose names jump after the twelfth: 2030-01-01T12:00 ... 23:00, then 2030-01-03T00:00 ... 11:00 (a
# jump by a whole day): with W = 24 the windows run from midnight as the names say: 12:00-24:00 (the steps of day 1,
# row at 23:00) and 2030-01-03 00:00-12:00 (row at 11:00).  Names 2030-01-01T06:00 ... 17:00, then 2030-01-02T00:00
# ... 11:00 jump by 6 h + 1 h, not a whole day: placed by the step durations, the step named 2030-01-02T00:00 would
# lie 12 h after 06:00, i.e. at 18:00, so midnight would not be where its name says: error naming the step.

def _dt_jump(tmp_path_factory, names: list[str], tag: str):
    entities = [["timeline", "jtl", None], ["timeset", "jts", None], ["node", "elec", None],
                ["unit", "peak", None], ["unit__outputNode", ["peak", "elec"], None]]
    values = [["timeline", "jtl", "timestep_duration", b64({"index_type": "str", "data": [[t, 1.0] for t in names]},
                                                            "map")],
              ["timeset", "jts", "timeline", b64("jtl", "str")],
              ["timeset", "jts", "timeset_duration", b64({"index_type": "str", "data": [[names[0], 24.0]]}, "map")],
              ["solve", "y2020_2day_dispatch", "period_timeset",
               b64({"index_type": "str", "index_name": "period", "data": [["p2020", "jts"]]}, "map")],
              ["node", "elec", "node_type", b64("balance", "str")],
              ["node", "elec", "inflow", b64({"index_type": "str", "index_name": "time",
                                              "data": [[t, -10.0] for t in names]}, "map")],
              ["unit", "peak", "existing", b64(200.0, "float")],
              ["unit__outputNode", ["peak", "elec"], "other_operational_cost", b64(100.0, "float")]]
    part = _round_trip(**SIZES, storage_balance_window=24.0)
    return _last(tmp_path_factory, f"twa_a4b_{tag}", entities + part[0], values + part[1])


def test_a4b_date_time_names_that_jump(tmp_path_factory) -> None:
    whole_day = ([f"2030-01-01T{h:02d}:00:00" for h in range(12, 24)]
                 + [f"2030-01-03T{h:02d}:00:00" for h in range(12)])
    step = _dt_jump(tmp_path_factory, whole_day, "day")
    assert sorted(cstr_over(build(step.flex_data), "storage_balance_window")["t"].to_list()) == [
        "2030-01-01T23:00:00", "2030-01-03T11:00:00"]
    hours = [f"2030-01-01T{h:02d}:00:00" for h in range(6, 18)] + [f"2030-01-02T{h:02d}:00:00" for h in range(12)]
    with pytest.raises(FlexToolConfigError, match=r"storage 'S': storage_balance_window 24 h starts its windows at "
                                                  r"midnight, but the date-time name of time step "
                                                  r"'2030-01-02T00:00:00' of period 'p2020' is not a whole number of "
                                                  r"days"):
        _dt_jump(tmp_path_factory, hours, "hours")


# ── A5: a window cut by a roll boundary ──────────────────────────────────────────────────────────────────────────
#
# A1's data; the solve rolls with a 12-h jump and a 24-h horizon (4 rolls).  Roll 1 (t0001-t0024, realizes
# t0001-t0012) sees the day-1 window whole: it charges 22.222 MWh in t0001-t0002.  Roll 2 (t0013-t0036) continues the
# window from the state at its start handed over by roll 1 (0) and gives 20 MWh at t0018; the window ends at 24:00 at
# 0.  Day 2: peak serves t0036.  The realized states are the single solve's; a roll 2 that started the window at its
# own first step (the state 22.222 at 12:00) would keep the energy and buy t0018 from peak.

ROLLING = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
           ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(12.0, "float")],
           ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(24.0, "float")]]


def _a5(tmp_path_factory, rolling: bool, window: float = 24.0) -> dict:
    base = _base(**A1_BASE)
    part = _round_trip(**SIZES, storage_balance_window=window)
    return _steps(tmp_path_factory, f"twa_a5_{rolling}_{window}", base[0] + part[0],
                  base[1] + part[1] + (ROLLING if rolling else []))


def test_a5_rolling_continues_the_window(tmp_path_factory) -> None:
    single = list(_a5(tmp_path_factory, False).values())[-1]
    rolls = list(_a5(tmp_path_factory, True).values())
    assert len(rolls) == 4
    s_single = _state_mwh(single)
    assert s_single[16] == pytest.approx(22.222222222, abs=1e-6) and s_single[17] == pytest.approx(0.0, abs=1e-6)
    realized = [v for roll in rolls for v in _state_mwh(roll)[:12]]
    assert realized == pytest.approx(s_single, abs=1e-6)
    carry = rolls[0].handoff.window_start_state
    assert carry.select("kind", "entity", "period", "start", "value").rows() == [("node", "S|state", "p2020", 0.0,
                                                                                 0.0)]
    assert cstr_over(build(rolls[1].flex_data), "storage_balance_window")["t"].to_list() == ["t0024"]


# W = 36 with the 12/24 rolls: roll 1 realizes t0001-t0012, a part of the window 0-36 h, but sees only to 24 h: it
# could leave the state where roll 2 cannot bring it back by 36 h.  Error naming the storage, the window and the roll.

def test_a5_roll_that_does_not_see_its_window_end_is_an_error(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match=r"storage 'S': roll '[^']*' of a rolling solve realises a part of "
                                                  r"its storage_balance_window window from 0 to 36 h .*\(36 h here\)"):
        _a5(tmp_path_factory, True, 36.0)


# ── A9: windows cut by the periods in a rolling solve ────────────────────────────────────────────────────────────
#
# Three periods of 24 h on timeline y2020: p2020 = t0001-t0024, p2025 = t0025-t0048, p2030 = t0049-t0072 (timesets
# d1, d2, d3); cheap only at t0001 and t0025, elec inflow -20 at t0018 and t0042.  storage_balance_window
# 168 is cut by each period to that period (24 h).  Rolling with a 24-h jump and a 36-h horizon: roll 1 (t0001-t0036)
# realises p2020 and sees its end, roll 2 (t0025-t0060) realises p2025 and sees its end at t0048 (and does not hold
# the solve's last step, so the check applies to it); roll 3 holds the end.  Accepted although W (168) is longer
# than the horizon: the length that counts is the window as cut.  The realised states are the single solve's: each
# of the first two periods charges 22.222 MWh, gives it at its inflow and ends at its start (0); rows at t0024, t0048, t0072.

def test_a9_rolling_measures_the_windows_as_cut_by_the_periods(tmp_path_factory) -> None:
    def run(rolling: bool) -> list:
        inflow = [0.0] * 72
        inflow[17] = inflow[41] = -20.0
        cheap = [0.0] * 72
        cheap[0] = cheap[24] = 1.0
        base = _base(steps=72, inflow=inflow, cheap_avail=cheap)
        part = _round_trip(**SIZES, storage_balance_window=168.0)
        entities = [["timeset", f"d{k}", None] for k in (1, 2, 3)]
        periods = [("p2020", "d1", "t0001"), ("p2025", "d2", "t0025"), ("p2030", "d3", "t0049")]
        values = [v for _p, ts, first in periods for v in (
            ["timeset", ts, "timeline", b64("y2020", "str")],
            ["timeset", ts, "timeset_duration", b64({"index_type": "str", "data": [[first, 24.0]]}, "map")])]
        values += [["solve", "y2020_2day_dispatch", "period_timeset",
                    b64({"index_type": "str", "index_name": "period", "data": [[p, ts] for p, ts, _f in periods]},
                        "map")],
                   ["solve", "y2020_2day_dispatch", "realized_periods",
                    b64({"value_type": "str", "data": [p for p, _ts, _f in periods]}, "array")]]
        if rolling:
            values += [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
                       ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(24.0, "float")],
                       ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(36.0, "float")]]
        return list(_steps(tmp_path_factory, f"twa_a9_{rolling}", base[0] + part[0] + entities,
                           base[1] + part[1] + values).values())

    single = _state_mwh(run(False)[-1])
    assert len(single) == 72
    assert [single[k] for k in (0, 23, 24, 47, 71)] == pytest.approx([22.222222222, 0.0, 22.222222222, 0.0, 0.0],
                                                                     abs=1e-6)
    rolls = run(True)
    assert len(rolls) == 3
    assert [v for roll in rolls for v in _state_mwh(roll)[:24]] == pytest.approx(single, abs=1e-6)
    rows = set()
    for roll in rolls:
        over = cstr_over(build(roll.flex_data), "storage_balance_window")
        rows |= set() if over is None else set(over["t"].cast(pl.Utf8).to_list())
    assert rows == {"t0024", "t0048", "t0072"}


# ── A6: stochastic forecasts (realization rolls) ─────────────────────────────────────────────────────────────────
#
# tests/fixtures/stochastics.json scenario 1_week_rolling_wind: rolls of a 24-h jump and a 96-h horizon; each roll
# dispatches its jump under period1 and looks ahead with the forecasts period1_{upper, lower, mid} after the jump.
# hydro_reservoir (node_is_the_storage, 5000 MWh, fix_start 0.5) gets storage_balance_window 48.
# Roll 0 (t0001-t0096): the window t0001-t0048 runs through the jump (period1) into each forecast: each forecast's
# state at t0048 is the start, 0.5 x 5000 = 2500 MWh; the window t0049-t0096 ends inside each forecast too (rows at
# t0048 and t0096 of each forecast, none in period1).  Roll 1 (t0025-t0120) holds the end of that window in its jump
# (period1 t0025-t0048) and ends it at the state handed over by roll 0 (2500); the next window, t0049-t0096, ends in
# each forecast at the state of period1 t0048.


def test_a6_windows_follow_the_forecast_paths(tmp_path_factory) -> None:
    from tests.model.test_balance_penalty_shapes import STOCHASTICS_JSON, _chain

    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="twa_a6", fixture_json=STOCHASTICS_JSON,
                                  base_chain=_chain(STOCHASTICS_JSON, "1_week_rolling_wind"),
                                  values=[["storage", "hydro_reservoir", "storage_balance_window", b64(48.0, "float")]])
    rolls = list(steps.values())

    def state(roll, d: str, t: str) -> float:
        frame = utf8(roll.solution.value("v_state")).filter((pl.col("n") == "hydro_reservoir") & (pl.col("d") == d)
                                                             & (pl.col("t") == t))
        return float(frame["value"][0]) * 5000.0

    forecasts = ("period1_upper", "period1_lower", "period1_mid")
    for f in forecasts:
        assert state(rolls[0], f, "t0048") == pytest.approx(2500.0, abs=1e-5)
    assert state(rolls[1], "period1", "t0048") == pytest.approx(2500.0, abs=1e-5)
    for f in forecasts:
        assert state(rolls[1], f, "t0096") == pytest.approx(state(rolls[1], "period1", "t0048"), abs=1e-5)
    rows = cstr_over(build(rolls[0].flex_data), "storage_balance_window")
    assert sorted(zip(rows["d"].to_list(), rows["t"].to_list())) == sorted((f, t) for f in forecasts
                                                                          for t in ("t0048", "t0096"))


def test_a1_period_map_is_the_constant(tmp_path_factory) -> None:
    """A period map {p2020: 24} gives the LP of the constant 24 (the same rows, the same objective)."""
    constant = _a1(tmp_path_factory, 24.0)
    mapped = _a1(tmp_path_factory, b64({"index_type": "str", "index_name": "period", "data": [["p2020", 24.0]]}, "map"),
                 "period_map")
    assert _obj(mapped) == pytest.approx(_obj(constant), rel=1e-12)
    assert (cstr_over(build(mapped.flex_data), "storage_balance_window").sort("t").rows()
            == cstr_over(build(constant.flex_data), "storage_balance_window").sort("t").rows())


# ── A10: a period whose last window is one time step ─────────────────────────────────────────────────────────────
#
# 25 hourly steps, W = 24: windows t0001-t0024 and t0025 (one step, the period's end).  cheap only at t0025; A7's
# storage_solve_horizon_method use_reference_price (50 CUR/MWh at the end of the solve).  The one-step window has no
# row, so S may change its state at t0025: it charges its flow limit, 22.5 MWh (25 MWh of cheap at 10, worth
# 22.5 x 50): the state at t0025 is 22.5.  A row there would hold it at the state at t0024 (0).  One row, at t0024.

def test_a10_a_one_step_window_has_no_row(tmp_path_factory) -> None:
    base = _base(steps=25, inflow=[0.0] * 25, cheap_avail=[0.0] * 24 + [1.0])
    part = _round_trip(**SIZES, **REFERENCE_PRICE, storage_balance_window=24.0)
    step = _last(tmp_path_factory, "twa_a10", base[0] + part[0], base[1] + part[1])
    state = _state_mwh(step)
    assert len(state) == 25
    assert state[23] == pytest.approx(0.0, abs=1e-6) and state[24] == pytest.approx(22.5, abs=1e-6)
    assert cstr_over(build(step.flex_data), "storage_balance_window")["t"].to_list() == ["t0024"]


# ── A7: a chain of two solves whose first solve starts inside a window ───────────────────────────────────────────
#
# A1's storage (W = 24) with storage_solve_horizon_method use_reference_price, the stored energy valued at 50
# CUR/MWh at the end of each solve.  cheap only at t0007; elec inflow -20.25 at t0018.  Solve s1 holds p2020
# t0007-t0012 (it starts 6 h after the timeline's first step), s2 t0013-t0048.  The first window is t0007-t0024 (the
# 0-24 h window, shortened by the period's first step): s1 sees no end of it.  s1 charges 22.222 MWh into the state
# at t0007 (its flow limit; 25 MWh from cheap at 10, worth 22.5 x 50 at its end).  s2 continues that window from the state at
# its start that s1 hands over (0): the state at t0024 returns to 0, so the 22.5 MWh give the 20.25 MWh of t0018.  A window that s2
# started at its own first step (state 22.5) would end at 22.5 and peak would serve t0018.

REFERENCE_PRICE = dict(storage_solve_horizon_method="use_reference_price", storage_state_reference_price=50.0)


def _chain_solves(timeline: str, first: tuple[str, float], second: tuple[str, float]) -> tuple:
    """``(entities, values)`` of the chain s1, s2 (single solves realising p2020) on timesets ts_a / ts_b of
    ``timeline``, each ``(first step, hours)``."""
    entities = [["solve", "s1", None], ["solve", "s2", None], ["timeset", "ts_a", None], ["timeset", "ts_b", None]]
    values = [["model", "flexTool", "solves", b64({"value_type": "str", "data": ["s1", "s2"]}, "array")]]
    for solve, timeset, (start, hours) in (("s1", "ts_a", first), ("s2", "ts_b", second)):
        values += [["timeset", timeset, "timeline", b64(timeline, "str")],
                   ["timeset", timeset, "timeset_duration", b64({"index_type": "str", "data": [[start, hours]]}, "map")],
                   ["solve", solve, "solve_mode", b64("single_solve", "str")],
                   ["solve", solve, "period_timeset",
                    b64({"index_type": "str", "index_name": "period", "data": [["p2020", timeset]]}, "map")],
                   ["solve", solve, "realized_periods", b64({"value_type": "str", "data": ["p2020"]}, "array")]]
    return entities, values


def test_a7_chain_continues_a_shortened_first_window(tmp_path_factory) -> None:
    base = _base(steps=48, inflow=[0.0] * 17 + [-20.25] + [0.0] * 30, cheap_avail=[0.0] * 6 + [1.0] + [0.0] * 41)
    part = _round_trip(**SIZES, **REFERENCE_PRICE, storage_balance_window=24.0)
    chain = _chain_solves("y2020", ("t0007", 6.0), ("t0013", 36.0))
    steps = _steps(tmp_path_factory, "twa_a7", base[0] + part[0] + chain[0], base[1] + part[1] + chain[1])
    s1, s2 = steps["s1"], steps["s2"]
    assert _state_mwh(s1)[0] == pytest.approx(22.5, abs=1e-6)          # t0007
    carry = s1.handoff.window_start_state.select("kind", "entity", "period", "value").rows()
    assert carry == [("node", "S|state", "p2020", pytest.approx(0.0, abs=1e-9))]
    s2_state = _state_mwh(s2)                                                    # t0013 ... t0048
    assert s2_state[24 - 13] == pytest.approx(0.0, abs=1e-6)                     # t0024: the window's start, 0
    assert cstr_over(build(s2.flex_data), "storage_balance_window")["t"].to_list() == ["t0024", "t0048"]


# ── A8: the same on a date-time timeline from 06:00 ──────────────────────────────────────────────────────────────
#
# A4's timeline (30 hourly steps from 2030-01-01T06:00) and A7's storage; cheap only at 06:00, elec inflow -20.25 at
# 18:00 on day 1.  s1 holds 06:00-08:00, s2 09:00 - 2030-01-02T11:00.  The first window is 06:00-24:00 (the day's
# window from midnight, shortened by the timeline's first step).  s1 charges 22.5 MWh at 06:00; s2 continues the
# window from s1's handed-over start (0): the state at 23:00 (the end of 23:00-24:00) is 0 and the energy serves 18:00.

def test_a8_date_time_chain_continues_the_first_window(tmp_path_factory) -> None:
    entities = [["timeline", "dtl", None], ["node", "elec", None],
                ["unit", "cheap", None], ["unit__outputNode", ["cheap", "elec"], None],
                ["unit", "peak", None], ["unit__outputNode", ["peak", "elec"], None]]
    values = [["timeline", "dtl", "timestep_duration",
               b64({"index_type": "str", "data": [[t, 1.0] for t in DT_STEPS]}, "map")],
              ["node", "elec", "node_type", b64("balance", "str")],
              ["node", "elec", "inflow", _dt_map({"2030-01-01T18:00:00": -20.25})],
              ["unit", "cheap", "existing", b64(1000.0, "float")],
              ["unit", "cheap", "availability", _dt_map({DT_STEPS[0]: 1.0})],
              ["unit__outputNode", ["cheap", "elec"], "other_operational_cost", b64(10.0, "float")],
              ["unit", "peak", "existing", b64(200.0, "float")],
              ["unit__outputNode", ["peak", "elec"], "other_operational_cost", b64(100.0, "float")]]
    chain = _chain_solves("dtl", (DT_STEPS[0], 3.0), (DT_STEPS[3], 27.0))
    part = _round_trip(**SIZES, **REFERENCE_PRICE, storage_balance_window=24.0)
    steps = _steps(tmp_path_factory, "twa_a8", entities + part[0] + chain[0], values + part[1] + chain[1])
    s1, s2 = steps["s1"], steps["s2"]
    assert _state_mwh(s1)[0] == pytest.approx(22.5, abs=1e-6)          # 06:00
    assert _state_mwh(s2)[23 - 9] == pytest.approx(0.0, abs=1e-6)                # 23:00
    assert cstr_over(build(s2.flex_data), "storage_balance_window")["t"].to_list() == ["2030-01-01T23:00:00",
                                                                                      "2030-01-02T11:00:00"]

