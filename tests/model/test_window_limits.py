"""Window flow limits (``flowGroup.max_window_flow`` / ``min_window_flow`` with ``flow_window``) and user constraints
per window (``constraint_period_method`` window_total with ``constraint_window``): the hand-derived cases.

Model (``_spec``): hourly steps ``t0001``… on one timeline, one period ``p1``, ``years_represented`` 1 (the objective
is the operating cost times 8760 / the period's hours).  Node ``elec`` has the demand each case gives (penalties
10 000 EUR/MWh); the units feed ``elec`` with the capacity [MW] and the operating cost [EUR/MWh] each case gives.  The
flow group ``fg`` = the flow of one unit into ``elec``; the user constraint ``c`` (less_than) counts one unit's flow.
Every expected value is derived by hand in the case's comment.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine import _solve_copy_models as scm

pack, pmap, array = scm.pack, scm.pmap, scm.array
pytestmark = pytest.mark.solver
PENALTY = 10000.0


def _steps(n: int) -> list[str]:
    return [f"t{i:04d}" for i in range(1, n + 1)]


def _value(v) -> list:
    """A packed constant, or a time map of a list."""
    if isinstance(v, list):
        return pack(pmap(list(zip(_steps(len(v)), v)), index_name="time"), "map")
    if isinstance(v, str):
        return pack(v, "str")
    return pack(float(v), "float")


def _spec(*, hours: int, demand: float, units: dict, group: "tuple[str, dict] | None" = None,
          constraint: "tuple[dict, dict] | None" = None, rolling: "tuple[float, float] | None" = None,
          chain: "int | None" = None, first: int = 0) -> dict:
    """The model above.  *units*: ``{name: (capacity, cost)}`` (a cost list is a time series).  *group*: ``(member
    unit, {parameter: value})`` of ``fg``.  *constraint*: ``({parameter: value} of c, {unit: (flow coefficient,
    capacity coefficient or None)})``.  *rolling*: ``(jump, horizon)`` of a rolling solve ``s``.  *chain*: two single
    solves ``s1`` (the first *chain* hours, from hour *first*) and ``s2`` (the rest) instead of the one solve ``s``."""
    from flextool.update_flextool.fixture_schema import schema_sections

    spec = schema_sections("packed")
    spec["alternatives"] = [["init", ""]]
    spec["scenarios"] = [["base", False, ""]]
    spec["scenario_alternatives"] = [["base", "init", None]]
    steps = _steps(hours)
    solves = ["s1", "s2"] if chain else ["s"]
    ents = [["model", "flextool", None], ["timeline", "tl", None], ["timeset", "ts", None], ["node", "elec", None],
            *(["solve", s, None] for s in solves)]
    active = [("node", "elec")]
    values = [
        ["timeline", "tl", "timestep_duration", pack(pmap([(t, 1.0) for t in steps], index_name="time"), "map")],
        ["timeset", "ts", "timeline", pack("tl", "str")],
        ["timeset", "ts", "timeset_duration", pack(pmap([(steps[0], float(hours))], index_name="time"), "map")],
        ["node", "elec", "node_type", pack("balance", "str")],
        ["node", "elec", "inflow", _value(-demand)],
        ["node", "elec", "penalty_up", pack(PENALTY, "float")],
        ["node", "elec", "penalty_down", pack(PENALTY, "float")],
        ["model", "flextool", "solves", array(solves)],
    ]
    for name, (capacity, cost) in units.items():
        ents += [["unit", name, None], ["unit__outputNode", [name, "elec"], None]]
        active.append(("unit", name))
        values += [["unit", name, "existing", pack(float(capacity), "float")],
                   ["unit__outputNode", [name, "elec"], "other_operational_cost", _value(cost)]]
    if group is not None:
        member, params = group
        ents += [["flowGroup", "fg", None], ["flowGroup__unit__node", ["fg", member, "elec"], None]]
        values += [["flowGroup", "fg", k, v if isinstance(v, list) and len(v) == 2 and isinstance(v[1], str)
                    and v[1] in ("map", "float", "str") else _value(v)] for k, v in params.items()]
    if constraint is not None:
        params, coefs = constraint
        ents.append(["constraint", "c", None])
        values += [["constraint", "c", k, v if isinstance(v, list) and len(v) == 2 and isinstance(v[1], str)
                    and v[1] in ("map", "float", "str") else _value(v)] for k, v in params.items()]
        for unit, (flow_coef, cap_coef) in coefs.items():
            values.append(["unit__outputNode", [unit, "elec"], "constraint_flow_coeff",
                           pack(pmap([("c", flow_coef)]), "map")])
            if cap_coef is not None:
                values.append(["unit", unit, "constraint_capacity_coeff", pack(pmap([("c", cap_coef)]), "map")])
    timesets = {"s": ("ts",)}
    if chain:
        ents += [["timeset", "ts_a", None], ["timeset", "ts_b", None]]
        for name, start, n in (("ts_a", steps[first], chain - first), ("ts_b", steps[chain], hours - chain)):
            values += [["timeset", name, "timeline", pack("tl", "str")],
                       ["timeset", name, "timeset_duration", pack(pmap([(start, float(n))], index_name="time"),
                                                                    "map")]]
        timesets = {"s1": ("ts_a",), "s2": ("ts_b",)}
    for solve, (timeset,) in timesets.items():
        values += [["solve", solve, "solve_mode", pack("rolling_window" if rolling else "single_solve", "str")],
                   ["solve", solve, "period_timeset", pack(pmap([("p1", timeset)], index_name="period"), "map")],
                   ["solve", solve, "realized_periods", array(["p1"])],
                   ["solve", solve, "years_represented", pack(pmap([("p1", 1.0)], index_name="period"), "map")]]
        if rolling:
            values += [["solve", solve, "rolling_solve_jump", pack(float(rolling[0]), "float")],
                       ["solve", solve, "rolling_solve_horizon", pack(float(rolling[1]), "float")]]
    spec["entities"] = ents
    spec["entity_alternatives"] = [[c, [n], "init", True] for c, n in active]
    spec["parameter_values"] = [[*row, "init"] for row in values]
    return spec


def _run(spec: dict, folder) -> list:
    _built, steps = scm.run_spec(spec, folder)
    return list(steps.values())


def _flows(step, unit: str) -> list[float]:
    """MW of ``unit`` into elec at each step of ``step`` (v_flow x unit size), in step order."""
    frame = step.solution.value("v_flow").with_columns(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink", "t"))
    size = step.flex_data.p_unitsize.frame.with_columns(pl.col("p").cast(pl.Utf8))
    size = float(size.filter(pl.col("p") == unit)["value"][0])
    rows = frame.filter((pl.col("p") == unit) & (pl.col("sink") == "elec")).sort("t")
    return [v * size for v in rows["value"].to_list()]


def _cost(step, hours: int) -> float:
    """The operating cost of ``step`` (EUR): its objective times the period's hours / 8760."""
    return float(step.solution.objective_in_user_units) * hours / 8760.0


def _rows(step, family: str) -> list[str]:
    """The steps of the rows of ``family`` in the LP of ``step``."""
    from tests.engine._unit_db import build, cstr_over

    over = cstr_over(build(step.flex_data), family)
    return [] if over is None else sorted(over["t"].cast(pl.Utf8).to_list())


# ── C1: a weekly minimum release under a period budget ───────────────────────────────────────────────────────────
#
# 336 h (two "weeks" of 168 h), demand 5 MW.  hydro (5 MW, free) is the flow group, gas (10 MW) costs 50 in week 1
# and 20 in week 2.  max_cumulative_flow 2 MW: hydro may give 2 x 336 = 672 MWh in the period.
# Without a window: all 672 MWh go to week 1 (gas dearer there): gas 840 - 672 = 168 MWh x 50 + 840 x 20 = 25 200.
# With min_window_flow 1.5 MW over flow_window 168: week 2 gets at least 1.5 x 168 = 252 MWh, week 1 the remaining
# 420: gas (840 - 420) x 50 + (840 - 252) x 20 = 21 000 + 11 760 = 32 760.  Both limits bind; the window rows sit at
# t0168 and t0336.

C1 = dict(hours=336, demand=5.0)


def _c1(window: bool) -> dict:
    limits = {"max_cumulative_flow": 2.0}
    if window:
        limits.update(min_window_flow=1.5, flow_window=168.0)
    return _spec(**C1, units={"hydro": (5.0, 0.0), "gas": (10.0, [50.0] * 168 + [20.0] * 168)},
                 group=("hydro", limits))


def test_c1_weekly_minimum_under_a_period_budget(tmp_path) -> None:
    free = _run(_c1(False), tmp_path / "free")[-1]
    weekly = _run(_c1(True), tmp_path / "weekly")[-1]
    assert _cost(free, 336) == pytest.approx(25200.0, rel=1e-9)
    assert _cost(weekly, 336) == pytest.approx(32760.0, rel=1e-9)
    hydro = _flows(weekly, "hydro")
    assert sum(hydro[:168]) == pytest.approx(420.0, abs=1e-6)
    assert sum(hydro[168:]) == pytest.approx(252.0, abs=1e-6)
    assert _rows(weekly, "minWindow_flow") == ["t0168", "t0336"]
    assert _rows(free, "minWindow_flow") == []


# ── C2: a weekday-only daily cap ─────────────────────────────────────────────────────────────────────────────────
#
# 168 h (seven days), demand 5 MW; cheap (10 MW, 10 EUR/MWh) is the flow group, peak (10 MW, 100).  max_window_flow
# 2 MW over flow_window 24: cheap gives at most 48 MWh a day.  As a time series with inf at the first hour of days 6
# and 7 (2 at every other hour): those days have no row, as the first step decides.
# Weekday: cheap 48 x 10 + peak 72 x 100 = 7 680; weekend day: cheap 120 x 10 = 1 200.  5 x 7 680 + 2 x 1 200 =
# 40 800.  The constant 2 caps every day: 7 x 7 680 = 53 760, and a time series of 2 everywhere gives its LP.

C2 = dict(hours=168, demand=5.0, units={"cheap": (10.0, 10.0), "peak": (10.0, 100.0)})


def _c2(limit) -> dict:
    return _spec(**C2, group=("cheap", {"max_window_flow": limit, "flow_window": 24.0}))


def test_c2_weekday_only_daily_cap(tmp_path) -> None:
    series = [2.0] * 168
    series[120] = series[144] = float("inf")
    weekdays = _run(_c2(series), tmp_path / "weekdays")[-1]
    every_day = _run(_c2(2.0), tmp_path / "every_day")[-1]
    assert _cost(weekdays, 168) == pytest.approx(40800.0, rel=1e-9)
    assert _cost(every_day, 168) == pytest.approx(53760.0, rel=1e-9)
    assert _rows(weekdays, "maxWindow_flow") == [f"t{24 * k:04d}" for k in range(1, 6)]
    cheap = _flows(weekdays, "cheap")
    assert [sum(cheap[24 * k:24 * k + 24]) for k in range(7)] == pytest.approx([48.0] * 5 + [120.0] * 2, abs=1e-6)


# C2's weekday-only cap on 3-h solve steps (new_stepduration 3): each window's value is its first solve step's, the
# mean of its three hours.  The first solve step of day 6 (hours 120-123) holds inf, 2, 2: its mean is inf, so day 6
# has no limit (as day 7).  The days and the costs are C2's: 40 800.

def test_c2_inf_inside_the_first_solve_step(tmp_path) -> None:
    series = [2.0] * 168
    series[120] = series[144] = float("inf")
    spec = _c2(series)
    spec["parameter_values"].append(["solve", "s", "new_stepduration", pack(3.0, "float"), "init"])
    coarse = _run(spec, tmp_path / "coarse")[-1]
    assert _cost(coarse, 168) == pytest.approx(40800.0, rel=1e-9)
    assert len(_rows(coarse, "maxWindow_flow")) == 5


def test_c2_constant_and_equal_time_series_give_one_lp(tmp_path) -> None:
    built_c, _ = scm.run_spec(_c2(2.0), tmp_path / "constant")
    built_s, _ = scm.run_spec(_c2([2.0] * 168), tmp_path / "series")
    assert scm.lp_differences(built_c, built_s) == {}


# ── C3: at most 16 full-load hours a day (window_total) ──────────────────────────────────────────────────────────
#
# 48 h, demand 10 MW; cheap (10 MW, 10 EUR/MWh) and peak (10 MW, 100).  User constraint c (less_than,
# constraint_window 24, window_total): cheap's flow over each day ≤ 160 MWh (constant 160, flow coefficient 1).
# Per day cheap 160 x 10 + peak 80 x 100 = 9 600; two days 19 200 (without the constraint: 480 x 10 = 4 800).
# The same with flow coefficient 1.5, capacity coefficient -1 and constant 0: 1.5 x flow - 10 MW x 24 h ≤ 0.
# A time-series constant with inf at day 2's first hour: no row on day 2: 9 600 + 2 400 = 12 000.

C3 = dict(hours=48, demand=10.0, units={"cheap": (10.0, 10.0), "peak": (10.0, 100.0)})


def _c3(constant, capacity_coef=None, flow_coef=1.0, **extra) -> dict:
    params = {"sense": "less_than", "constraint_period_method": "window_total", "constraint_window": 24.0,
              "constant": constant}
    return _spec(**C3, constraint=(params, {"cheap": (flow_coef, capacity_coef)}), **extra)


def test_c3_sixteen_full_load_hours_a_day(tmp_path) -> None:
    by_constant = _run(_c3(160.0), tmp_path / "constant")[-1]
    by_capacity = _run(_c3(0.0, -1.0, 1.5), tmp_path / "capacity")[-1]
    for step in (by_constant, by_capacity):
        assert _cost(step, 48) == pytest.approx(19200.0, rel=1e-9)
        cheap = _flows(step, "cheap")
        assert [sum(cheap[:24]), sum(cheap[24:])] == pytest.approx([160.0, 160.0], abs=1e-6)
        assert _rows(step, "process_constraint_less_than_window_total") == ["t0024", "t0048"]
    series = [160.0] * 48
    series[24] = float("inf")
    day_one = _run(_c3(series), tmp_path / "series")[-1]
    assert _cost(day_one, 48) == pytest.approx(12000.0, rel=1e-9)
    assert _rows(day_one, "process_constraint_less_than_window_total") == ["t0024"]


def test_c3_time_series_constant_needs_window_total(tmp_path) -> None:
    params = {"sense": "less_than", "constant": [160.0] * 48}
    with pytest.raises(FlexToolConfigError, match="only a constraint with constraint_period_method window_total"):
        _run(_spec(**C3, constraint=(params, {"cheap": (1.0, None)})), tmp_path)


def test_window_without_limit_is_an_error(tmp_path) -> None:
    with pytest.raises(FlexToolConfigError, match="flowGroup 'fg': flow_window without max_window_flow"):
        _run(_spec(**C3, group=("cheap", {"flow_window": 24.0})), tmp_path / "fg")
    with pytest.raises(FlexToolConfigError, match="flowGroup 'fg': max_window_flow / min_window_flow without "
                                                  "flow_window"):
        _run(_spec(**C3, group=("cheap", {"max_window_flow": 5.0})), tmp_path / "limit")


# ── C4: a window cut by a roll boundary ──────────────────────────────────────────────────────────────────────────
#
# C3's constraint (constant 160), peak's cost falling over each day: 200 - h at the h-th hour of the day, so cheap
# runs full in the first 16 hours of each day (t0001-t0016, t0025-t0040) in the single solve.  Rolling with jump 12
# and horizon 24 (rolls at t0001, t0013, t0025, t0037): roll 1 sees day 1 whole and realises t0001-t0012 (cheap 120
# MWh); it hands over (window_total, c, p1, start 0, 120 MWh, 12 h, constant 160).  Roll 2 ends day 1 with at most
# 160 - 120 = 40 MWh in t0013-t0024: t0013-t0016.  Without the carry it could run all 12 hours.  Rolls 3 and 4 repeat
# this on day 2.  The realised flows are the single solve's.

PEAK_FALLING = [200.0 - h for _day in range(2) for h in range(1, 25)]


def _c4(rolling) -> dict:
    params = {"sense": "less_than", "constraint_period_method": "window_total", "constraint_window": 24.0,
              "constant": 160.0}
    return _spec(hours=48, demand=10.0, units={"cheap": (10.0, 10.0), "peak": (10.0, PEAK_FALLING)},
                 constraint=(params, {"cheap": (1.0, None)}), rolling=rolling)


def test_c4_rolling_carries_the_realised_part(tmp_path) -> None:
    single = _flows(_run(_c4(None), tmp_path / "single")[-1], "cheap")
    assert single == pytest.approx(([10.0] * 16 + [0.0] * 8) * 2, abs=1e-6)
    rolls = _run(_c4((12.0, 24.0)), tmp_path / "rolling")
    assert len(rolls) == 4
    realized = [v for roll in rolls for v in _flows(roll, "cheap")[:12]]
    assert realized == pytest.approx(single, abs=1e-6)
    carry = rolls[1].flex_data.window_realized                    # what roll 0 handed over
    assert carry.rows() == [("window_total", "c", "p1", 0.0, pytest.approx(120.0), pytest.approx(12.0), 160.0)]
    assert _rows(rolls[1], "process_constraint_less_than_window_total") == ["t0024"]


# ── C5: a window cut by the boundary of two solves of a chain ────────────────────────────────────────────────────
#
# C4's data with max_window_flow 160 / 24 MW over flow_window 24 on cheap (fg) instead of the constraint; solve s1
# holds t0001-t0012, s2 t0013-t0048.  s1 sees no end of day 1 (no row, W-0664) and runs cheap in all its 12 hours
# (120 MWh); s2 ends day 1 at 160 / 24 x 24 - 120 = 40 MWh more (t0013-t0016) and runs day 2 like the single solve.

def _c5(chain) -> dict:
    return _spec(hours=48, demand=10.0, units={"cheap": (10.0, 10.0), "peak": (10.0, PEAK_FALLING)},
                 group=("cheap", {"max_window_flow": 160.0 / 24.0, "flow_window": 24.0}), chain=chain)


def test_c5_chain_carries_the_realised_part(tmp_path) -> None:
    single = _flows(_run(_c5(None), tmp_path / "single")[-1], "cheap")
    assert single == pytest.approx(([10.0] * 16 + [0.0] * 8) * 2, abs=1e-6)
    s1, s2 = _run(_c5(12), tmp_path / "chain")
    assert _flows(s1, "cheap") + _flows(s2, "cheap") == pytest.approx(single, abs=1e-6)
    assert s2.flex_data.window_realized.rows() == [
        ("max_window_flow", "fg", "p1", 0.0, pytest.approx(120.0), pytest.approx(12.0), pytest.approx(160.0 / 24.0))]
    assert _rows(s1, "maxWindow_flow") == []
    assert _rows(s2, "maxWindow_flow") == ["t0024", "t0048"]


# C5 with s1 holding only t0007-t0012: the period's first window is t0007-t0024 (18 h of the 0-24 h window), limited
# to 160 / 24 x 18 = 120 MWh.  s1 runs cheap in its 6 hours (60 MWh) and hands the window over; s2 continues the same
# window (not one that starts at its own first step): day 1 ends at 160 / 24 x (12 + 6) - 60 = 60 MWh more
# (t0013-t0018, where peak is dearest), so cheap gives 120 MWh on day 1.  Day 2 as in the single solve.

def test_c5_chain_continues_a_shortened_first_window(tmp_path) -> None:
    spec = _spec(hours=48, demand=10.0, units={"cheap": (10.0, 10.0), "peak": (10.0, PEAK_FALLING)},
                 group=("cheap", {"max_window_flow": 160.0 / 24.0, "flow_window": 24.0}), chain=12, first=6)
    s1, s2 = _run(spec, tmp_path / "chain")
    assert _flows(s1, "cheap") == pytest.approx([10.0] * 6, abs=1e-6)
    assert _flows(s2, "cheap") == pytest.approx([10.0] * 6 + [0.0] * 6 + [10.0] * 16 + [0.0] * 8, abs=1e-6)
    assert s2.flex_data.window_realized.select("kind", "entity", "period", "value", "hours").rows() == [
        ("max_window_flow", "fg", "p1", pytest.approx(60.0), pytest.approx(6.0))]


# ── C6: stochastic forecasts (realization rolls) ─────────────────────────────────────────────────────────────────
#
# tests/fixtures/stochastics.json scenario 1_week_rolling_wind: rolls of a 24-h jump and a 96-h horizon; each roll
# dispatches its jump under period1 and looks ahead with the forecasts period1_{upper, lower, mid} after the jump.
# Flow group fgw = gas_plant -> demand_node with max_window_flow 20 MW over flow_window 48.  Roll 0 (t0001-t0096): the
# window t0001-t0048 runs through the jump (period1) into each forecast, so its rows sit at t0048 of each forecast
# (none in period1), as do those of t0049-t0096 at t0096; along each forecast's path the flow of a window is at most
# 20 x 48 = 960 MWh.  Roll 0 hands over the window t0001-t0048 realised in t0001-t0024 (24 h); roll 1 (t0025-t0120)
# ends it in its jump at period1 t0048.

def test_c6_windows_follow_the_forecast_paths(tmp_path_factory) -> None:
    from tests.engine._unit_db import RunCache, b64, build, cstr_over
    from tests.model.test_balance_penalty_shapes import STOCHASTICS_JSON, _chain

    runs = RunCache()
    try:
        steps, _wf, _scen = runs.get(
            tmp_path_factory, alt="twc_c6", fixture_json=STOCHASTICS_JSON,
            base_chain=_chain(STOCHASTICS_JSON, "1_week_rolling_wind"),
            entities=[["flowGroup", "fgw", None], ["flowGroup__unit__node", ["fgw", "gas_plant", "demand_node"], None]],
            values=[["flowGroup", "fgw", "max_window_flow", b64(20.0, "float")],
                    ["flowGroup", "fgw", "flow_window", b64(48.0, "float")]])
        rolls = list(steps.values())
        forecasts = ("period1_upper", "period1_lower", "period1_mid")
        rows = cstr_over(build(rolls[0].flex_data), "maxWindow_flow")
        assert sorted(zip(rows["d"].cast(pl.Utf8).to_list(), rows["t"].cast(pl.Utf8).to_list())) == sorted(
            (f, t) for f in forecasts for t in ("t0048", "t0096"))
        flow = rolls[0].solution.value("v_flow").with_columns(pl.col(c).cast(pl.Utf8)
                                                              for c in ("p", "sink", "d", "t"))
        size = rolls[0].flex_data.p_unitsize.frame.with_columns(pl.col("p").cast(pl.Utf8))
        size = float(size.filter(pl.col("p") == "gas_plant")["value"][0])
        coal = flow.filter((pl.col("p") == "gas_plant") & (pl.col("sink") == "demand_node"))
        jump = float(coal.filter((pl.col("d") == "period1") & (pl.col("t") <= "t0024"))["value"].sum()) * size
        for f in forecasts:
            tail = coal.filter((pl.col("d") == f) & (pl.col("t") > "t0024") & (pl.col("t") <= "t0048"))
            assert jump + float(tail["value"].sum()) * size <= 960.0 + 1e-6
        carry = rolls[1].flex_data.window_realized                # what roll 0 handed over
        assert carry.select("kind", "entity", "period", "start", "hours").rows() == [
            ("max_window_flow", "fgw", "period1", 0.0, pytest.approx(24.0))]
        assert carry["value"][0] == pytest.approx(jump, abs=1e-6)
        rows1 = cstr_over(build(rolls[1].flex_data), "maxWindow_flow")
        assert ("period1", "t0048") in set(zip(rows1["d"].cast(pl.Utf8).to_list(), rows1["t"].cast(pl.Utf8).to_list()))
    finally:
        runs.clear()


# ── C7: a rolling window whose later rolls hold only inf ─────────────────────────────────────────────────────────
#
# C5's model and limit, as a time series: 160 / 24 MW at the first hour of each day (t0001, t0025) and inf at every
# other hour, rolling 12/24.  The first step decides: each day is limited to 160 MWh, also in roll 2 (t0013-t0036),
# whose own steps hold only inf for day 1, and roll 4.  The realised flows are the single solve's (16 full hours a
# day); without the carried value roll 2 would leave day 1 unlimited (240 MWh).

def test_c7_rolling_window_value_from_the_first_step(tmp_path) -> None:
    series = [float("inf")] * 48
    series[0] = series[24] = 160.0 / 24.0

    def spec(rolling):
        return _spec(hours=48, demand=10.0, units={"cheap": (10.0, 10.0), "peak": (10.0, PEAK_FALLING)},
                     group=("cheap", {"max_window_flow": series, "flow_window": 24.0}), rolling=rolling)

    single = _flows(_run(spec(None), tmp_path / "single")[-1], "cheap")
    assert single == pytest.approx(([10.0] * 16 + [0.0] * 8) * 2, abs=1e-6)
    rolls = _run(spec((12.0, 24.0)), tmp_path / "rolling")
    assert [v for roll in rolls for v in _flows(roll, "cheap")[:12]] == pytest.approx(single, abs=1e-6)
    assert _rows(rolls[1], "maxWindow_flow") == ["t0024"]


# ── C9: a window boundary inside the coarse step of a unit's online term ──────────────────────────────────────────
#
# The hand-built coarse unit commitment of tests/engine/test_coarse_online_reserves.py: gen_d between coal_market and
# node hd of the group daily (new_stepduration 24 h) is online once per day.  A window_total constraint c on gen_d's
# units online (constraint_online_coeff 1, no flow term) with constraint_window 12 would cut each day in two: error
# naming the constraint, the process and the coarse step.

def test_c9_window_inside_a_coarse_online_step_is_an_error(tmp_path_factory) -> None:
    from tests.engine._unit_db import b64, make_db, run
    from tests.engine.test_coarse_online_reserves import _HAND_CHAIN, _HAND_ENTITIES, _hand_uc_values

    values = _hand_uc_values(24.0) + [
        ["constraint", "c", "sense", b64("less_than", "str")],
        ["constraint", "c", "constraint_period_method", b64("window_total", "str")],
        ["constraint", "c", "constraint_window", b64(12.0, "float")],
        ["constraint", "c", "constant", b64(10.0, "float")],
        ["unit", "gen_d", "constraint_online_coeff", b64({"index_type": "str", "data": [["c", 1.0]]}, "map")]]
    url, scen = make_db(tmp_path_factory, alt="twc_c9", values=values, base_chain=_HAND_CHAIN,
                        entities=_HAND_ENTITIES + [["constraint", "c", None]])
    with pytest.raises(FlexToolConfigError, match=r"constraint 'c': constraint_window puts a window boundary inside "
                                                  r"the coarse step starting at 't0001' of period 'p2020' of process "
                                                  r"'gen_d'"):
        run(tmp_path_factory, url, scen)


# ── C10: units online in a window_total constraint under reduce_unit_detail_method ───────────────────────────────
#
# C3's model; cheap has startup_method linear and c counts its units online: Σ online·Δt ≤ 16 unit-hours per day
# (constraint_online_coeff 1, constant 16, no flow term).  Unit size 10 MW: cheap runs at most 16 h a day: per day
# 160 x 10 + 80 x 100 = 9 600, two days 19 200.  With reduce_unit_detail_method online the solve has no units online,
# so c is left out of the solve (as a per-step or period_total constraint with online terms is): cheap runs every
# hour, 480 x 10 = 4 800, and no window_total row is written.  Rolling 12/24 under online: no roll hands on a
# realised part of c (it is not limited in these solves).  Under integers the units online stay (c uses them).

def _c10(level: "str | None", rolling=None) -> dict:
    spec = _c3(16.0, flow_coef=0.0, rolling=rolling)
    rows = [["unit", "cheap", "startup_method", pack("linear", "str")],
            ["unit", "cheap", "virtual_unitsize", pack(10.0, "float")],
            ["unit", "cheap", "existing", pack(1.0, "float")],
            ["unit", "cheap", "constraint_online_coeff", pack(pmap([("c", 1.0)]), "map")]]
    if level is not None:
        rows.append(["solve", "s", "reduce_unit_detail_method", pack(level, "str")])
    spec["parameter_values"] = [v for v in spec["parameter_values"] if not (v[0] == "unit" and v[1] == "cheap"
                                                                             and v[2] == "existing")]
    spec["parameter_values"] += [[*row, "init"] for row in rows]
    return spec


def test_c10_window_total_online_terms_follow_the_unit_detail(tmp_path) -> None:
    full = _run(_c10(None), tmp_path / "full")[-1]
    assert _cost(full, 48) == pytest.approx(19200.0, rel=1e-9)
    relaxed = _run(_c10("integers"), tmp_path / "integers")[-1]
    assert _cost(relaxed, 48) == pytest.approx(19200.0, rel=1e-9)
    assert _rows(relaxed, "process_constraint_less_than_window_total") == ["t0024", "t0048"]
    reduced = _run(_c10("online"), tmp_path / "online")[-1]
    assert _cost(reduced, 48) == pytest.approx(4800.0, rel=1e-9)
    assert _rows(reduced, "process_constraint_less_than_window_total") == []
    rolls = _run(_c10("online", rolling=(12.0, 24.0)), tmp_path / "rolling")
    assert all(roll.flex_data.window_realized is None
               or roll.flex_data.window_realized.filter(pl.col("kind") == "window_total").height == 0 for roll in rolls)


# ── C8: a roll that does not see the end of a window it realises a part of ───────────────────────────────────────
#
# 72 h, max_window_flow 100 / 24 MW over flow_window 24 on cheap, rolling jump 18 / horizon 24 (rolls at 0, 18, 36,
# 54 h).  Roll 1 (0-24 h) sees day 1 whole.  Roll 2 (18-42 h) realises 18-36 h, a part of day 2 (24-48 h), but sees
# only to 42 h: it would run cheap through 24-36 h with no row for day 2 and leave roll 3 a day already over its
# limit.  Error naming the group, the window and the roll.  With horizon 36 every roll sees the end of the days it
# realises (roll 2: 18-54 h holds 48 h): accepted, and the realised flows are the single solve's.

def test_c8_roll_must_see_the_end_of_its_windows(tmp_path) -> None:
    def spec(rolling):
        return _spec(hours=72, demand=10.0, units={"cheap": (10.0, 10.0), "peak": (10.0, 100.0)},
                     group=("cheap", {"max_window_flow": 100.0 / 24.0, "flow_window": 24.0}), rolling=rolling)

    with pytest.raises(FlexToolConfigError, match=r"flowGroup 'fg': roll '[^']*' of a rolling solve realises a part "
                                                  r"of its flow_window window from 24 to 48 h"):
        _run(spec((18.0, 24.0)), tmp_path / "short")
    single = _flows(_run(spec(None), tmp_path / "single")[-1], "cheap")
    assert sum(single[:24]) == pytest.approx(100.0, abs=1e-6)
    rolls = _run(spec((18.0, 36.0)), tmp_path / "long")
    realized = [v for roll in rolls for v in _flows(roll, "cheap")[:18]][:72]
    assert [sum(realized[24 * k:24 * (k + 1)]) for k in range(3)] == pytest.approx([100.0] * 3, abs=1e-6)


@pytest.mark.parametrize("rolling", [None, (12.0, 24.0)], ids=["single", "rolling"])
def test_window_total_constant_and_equal_time_series_give_one_lp(tmp_path, rolling) -> None:
    """A window_total constant 160 and a time series of 160 at every step: the same LP in every solve."""
    params = {"sense": "less_than", "constraint_period_method": "window_total", "constraint_window": 24.0}
    built = []
    for name, constant in (("constant", 160.0), ("series", [160.0] * 48)):
        spec = _spec(hours=48, demand=10.0, units={"cheap": (10.0, 10.0), "peak": (10.0, PEAK_FALLING)},
                     constraint=({**params, "constant": constant}, {"cheap": (1.0, None)}), rolling=rolling)
        built.append(scm.run_spec(spec, tmp_path / name)[0])
    assert scm.lp_differences(*built) == {}
