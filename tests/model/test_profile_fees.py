"""Compliance fees on profiles (priced limits): ``fee_above`` / ``fee_below`` on ``unit__node__profile``,
``connection__profile`` and ``storage__profile`` (state, charge, discharge).

Vehicle: ``tests.json`` chain init / west / coal / wind / must_run_system, one 48 h dispatch solve of one-hour steps.
From the fixture JSON:

* west's demand is 300 MW in every hour (``must_run_system``: inflow −300), penalty_down 800 CUR/MWh;
* wind_plant: 1000 MW, profile ``wind_profile`` upper_limit (``wind``), other_operational_cost 1 CUR/MWh; its
  profile over the 48 steps (:data:`WIND`) is at least 0.33, so A_t = 1000·p_t ≥ 330 MW is available in every
  hour and Σ_t A_t = 29 830 MWh;
* coal_plant: 500 MW, efficiency 0.4, coal 20 CUR/MWh → 50 CUR/MWh of electricity.

Without a fee wind serves the 300 MW and nothing else costs: the objective is 300·W with W = Σ_t w_op[t] (the
steps' operating weight, the same in every step), so W is read from that run and the expected objective changes
below are derived by hand from these numbers:

1. Curtailment (upper_limit + fee_below F = 5): wind stays at 300 MW (dumping costs 800), the fee is charged on
   the curtailment A_t − 300: ΔOBJ = 5·(W/48)·Σ_t (A_t − 300) = 5·(W/48)·15 430.  No variable and no row: the LP
   differs from the run without the fee only in its objective coefficients.
2. A ladder tier1 (price 0, 100 MW), tier2 (5, unlimited): tier1 = min(100, A_t − 300), tier2 = max(0, A_t − 400),
   ΔOBJ = 5·(W/48)·Σ_t max(0, A_t − 400).
3. Curtailment with investment (no existing wind, profile alternating 0.2 / 0.6, invest cost 460 CUR/kW): an MW of
   wind saves 49 CUR/MWh of coal in 0.8 of the hours' pairs below 500 MW and in 0.2 between 500 and 1500 MW, where
   it also curtails 0.6 in every high hour.  The annualised invest cost lies between the two savings, so without a
   fee wind is built up to 1500 MW; with fee_below 10 the band 500..1500 costs 0.3·10 per MW and hour more than it
   saves less the invest cost, so wind stops at 500 MW (no curtailment).
4. Curtailment with an upward reserve (``reserve``): the reserve wind holds in its headroom is charged as
   curtailment (forgone production): ΔOBJ equals case 1 and the reported deviation is A_t − flow.
5. ``fixed`` with asymmetric fees (``must_run_profile``: baseload_plant 500 MW, profile 0.4 → 200 MW, 50 CUR/MWh):
   fee_above 60, fee_below 10 → baseload 0 MW (below costs 10 < 49), ΔOBJ = 10·200·W over the run without
   baseload; with wind at 100 CUR/MWh and no coal_plant → 200 MW (above costs 60 > 50 saved); fee_above 40 →
   300 MW.
6. ``none`` rule curve on a storage state: battery (node_is_the_storage, 50 MWh), no inverter, inflow 1 MWh/h from
   an empty start → state k MWh after step k.  Rule curve 0.5 (25 MWh), fee_below 2, fee_above 1 CUR/MWh per hour:
   Σ_k max(0, 25 − k) = 300, Σ_k max(0, k − 25) = 276, ΔOBJ = (W/48)·(2·300 + 1·276).
7. A charge target (round_trip battery_built_in, flow 100 MW): charge lower_limit 0.2 (20 MW) with fee_below 0.05:
   cycling to charge costs about 2 CUR per 20 MW-step of wind, the fee 1 CUR, so no charging: deviation 20 MW in
   every step, ΔOBJ = 0.05·20·W.

A fee given as a period map, a time map or a one-tier ladder builds the same LP as the constant, in a single, a
rolling and a stochastic solve.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import TIMESTEPS, RunCache, b64, build, flow, reserve, time_map, unitsize, utf8

pytestmark = pytest.mark.solver

_RUNS = RunCache()
T48 = [f"t{i:04d}" for i in range(1, 49)]
BASE = ["init", "west", "coal", "wind", "must_run_system"]
WIND_LINK = ["wind_plant", "west", "wind_profile"]
#: wind_profile over the solve's 48 steps (tests.json, alternative ``wind``).
WIND = [0.38, 0.4, 0.43, 0.46, 0.45, 0.49, 0.49, 0.58, 0.68, 0.68, 0.66, 0.63, 0.66, 0.71, 0.74, 0.73, 0.71, 0.7,
        0.61, 0.53, 0.43, 0.34, 0.33, 0.35, 0.38, 0.48, 0.54, 0.53, 0.59, 0.61, 0.63, 0.71, 0.75, 0.73, 0.75, 0.79,
        0.8, 0.8, 0.82, 0.83, 0.84, 0.82, 0.8, 0.77, 0.73, 0.69, 0.66, 0.61]


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch) -> None:
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def scalar(v: float) -> list:
    return b64(float(v), "float")


def ladder(tiers: list[tuple[str, float, float | None]], period: str | None = None) -> list:
    """A fee ladder ``tier -> {price, quantity}`` (quantity None: left out, unlimited), optionally under a period."""
    data = []
    for name, price, qty in tiers:
        leaf = [["price", price]] + ([["quantity", qty]] if qty is not None else [])
        data.append([name, {"type": "map", "index_type": "str", "data": leaf}])
    value = {"index_type": "str", "index_name": "tier", "data": data}
    if period is not None:
        value = {"index_type": "str", "index_name": "period", "data": [[period, {"type": "map", **value}]]}
    return b64(value, "map")


def _run(tmp_path_factory, alt: str, values: list, chain: list[str] = BASE, **kw) -> dict:
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=chain, **kw)
    for step in steps.values():
        assert step.solution is not None
    return steps


def _last(steps: dict):
    return list(steps.values())[-1]


def _obj(steps: dict) -> float:
    return sum(float(s.solution.obj) for s in steps.values())


def _mw(series) -> list[float]:
    return [round(v, 6) for v in series.to_list()]


def _wind(step) -> list[float]:
    return _mw(flow(step, "wind_plant", "wind_plant", "west"))


def _fee(cls: str, entity, side: str, value: list) -> list:
    return [cls, entity, f"fee_{side}", value]


def _lp(fd) -> dict:
    m = build(fd).canonicalise()
    rows: dict = {nm: [float(m.row_lb[i]), float(m.row_ub[i]), {}] for i, nm in enumerate(m.row_names)}
    cols: dict = {}
    for c in range(m.n_cols):
        name = m.col_names[c]
        cols[name] = (float(m.col_obj[c]), float(m.col_lb[c]), float(m.col_ub[c]))
        for k in range(m.col_ptr[c], m.col_ptr[c + 1]):
            rows[m.row_names[m.row_idx[k]]][2][name] = float(m.val[k])
    return {"rows": rows, "cols": cols}


def _families(fd) -> set[str]:
    return {nm.split("[", 1)[0] for nm in build(fd).canonicalise().row_names}


@pytest.fixture(scope="module")
def weight(tmp_path_factory) -> float:
    """W = Σ_t w_op[t]: the run without a fee costs 300 MW of wind at 1 CUR/MWh in every step."""
    steps = _run(tmp_path_factory, "pf_free", [])
    assert _wind(_last(steps)) == [300.0] * 48
    return _obj(steps) / 300.0


# ---------------------------------------------------------------------------
# Curtailment


def test_curtailment_fee_is_charged_without_a_variable(tmp_path_factory, weight) -> None:
    free = _run(tmp_path_factory, "pf_free", [])
    steps = _run(tmp_path_factory, "pf_curt5", [_fee("unit__node__profile", WIND_LINK, "below", scalar(5.0))])
    step = _last(steps)
    assert _wind(step) == [300.0] * 48
    assert sum(1000.0 * p - 300.0 for p in WIND) == pytest.approx(15430.0)
    assert _obj(steps) - _obj(free) == pytest.approx(5.0 * weight / 48.0 * 15430.0, rel=1e-7)
    # No variable, no row: the LP differs only in the objective coefficients.
    lp, ref = _lp(step.flex_data), _lp(_last(free).flex_data)
    assert lp["rows"] == ref["rows"]
    assert {k: v[1:] for k, v in lp["cols"].items()} == {k: v[1:] for k, v in ref["cols"].items()}
    assert {k: v[0] for k, v in lp["cols"].items()} != {k: v[0] for k, v in ref["cols"].items()}


def test_curtailment_ladder_with_a_dead_band(tmp_path_factory, weight) -> None:
    free = _run(tmp_path_factory, "pf_free", [])
    steps = _run(tmp_path_factory, "pf_ladder",
                 [_fee("unit__node__profile", WIND_LINK, "below",
                       ladder([("free", 0.0, 100.0), ("paid", 5.0, None)]))])
    step = _last(steps)
    assert _wind(step) == [300.0] * 48
    us = unitsize(step, "wind_plant")
    dev = utf8(step.solution.value("vq_profile_flow_below")).sort("tier", "d", "t")
    by_tier = {t: [v * us for v in g.sort("t")["value"].to_list()] for (t,), g in dev.group_by("tier")}
    curtailed = [1000.0 * p - 300.0 for p in WIND]
    assert by_tier["free"] == pytest.approx([min(100.0, c) for c in curtailed], abs=1e-6)
    assert by_tier["paid"] == pytest.approx([max(0.0, c - 100.0) for c in curtailed], abs=1e-6)
    expected = 5.0 * weight / 48.0 * sum(max(0.0, 1000.0 * p - 400.0) for p in WIND)
    assert _obj(steps) - _obj(free) == pytest.approx(expected, rel=1e-7)
    assert "profile_flow_fee_below" in _families(step.flex_data)


def _invest_values(fee: "list | None") -> list:
    alternating = time_map({t: (0.2 if i % 2 == 0 else 0.6) for i, t in enumerate(TIMESTEPS)}, 0.2)
    periods = {"value_type": "str", "data": ["p2020"], "index_name": "period"}
    values = [["unit", "wind_plant", "existing", scalar(0.0)],
              ["unit", "wind_plant", "invest_cost", scalar(460.0)],
              ["profile", "wind_profile", "profile", alternating],
              ["solve", "y2020_2day_dispatch", "invest_periods", b64(periods, "array")],
              ["solve", "y2020_2day_dispatch", "realized_invest_periods", b64(periods, "array")]]
    return values + ([_fee("unit__node__profile", WIND_LINK, "below", fee)] if fee is not None else [])


def _invested_mw(step) -> float:
    rows = utf8(step.solution.value("v_invest_p")).filter(pl.col("p") == "wind_plant")
    return round(float(rows["value"].sum()) * unitsize(step, "wind_plant"), 4)


def test_curtailment_fee_scales_with_the_invested_capacity(tmp_path_factory) -> None:
    chain = BASE + ["wind_invest"]
    plain = _last(_run(tmp_path_factory, "pf_inv_free", _invest_values(None), chain=chain))
    assert _invested_mw(plain) == pytest.approx(1500.0, abs=1e-3)
    fee = _last(_run(tmp_path_factory, "pf_inv_fee", _invest_values(scalar(10.0)), chain=chain))
    assert _invested_mw(fee) == pytest.approx(500.0, abs=1e-3)


def test_reserve_headroom_counts_as_curtailment(tmp_path_factory, weight) -> None:
    from flextool.engine.output._priced_limits_report import priced_limits_report

    chain = BASE + ["reserve"]
    plain = _run(tmp_path_factory, "pf_res_free", [], chain=chain)
    steps = _run(tmp_path_factory, "pf_res_fee", [_fee("unit__node__profile", WIND_LINK, "below", scalar(5.0))],
                 chain=chain)
    step = _last(steps)
    assert _wind(step) == [300.0] * 48
    assert min(reserve(step, "wind_plant", "primary", "west").to_list()) > 1.0, "wind holds reserve in its headroom"
    assert _obj(steps) - _obj(plain) == pytest.approx(5.0 * weight / 48.0 * 15430.0, rel=1e-7)
    report = priced_limits_report(step.solution, step.flex_data).sort("time")
    assert report["deviation"].to_list() == pytest.approx([1000.0 * p - 300.0 for p in WIND], abs=1e-6)
    assert report["cost"].sum() == pytest.approx(5.0 * 15430.0, rel=1e-9)


def test_one_tier_ladder_curtailment_is_reported_under_its_tier(tmp_path_factory) -> None:
    """A one-tier ladder ("base", price 5) is the curtailment cost of case 1: the report shows its tier, its fee and
    the cost 5·(A_t − 300) in every step."""
    from flextool.engine.output._priced_limits_report import priced_limits_report

    step = _last(_run(tmp_path_factory, "pf_base_tier",
                      [_fee("unit__node__profile", WIND_LINK, "below", ladder([("base", 5.0, None)]))]))
    report = priced_limits_report(step.solution, step.flex_data).sort("time")
    assert report["tier"].unique().to_list() == ["base"]
    assert report["fee"].to_list() == [5.0] * 48
    assert report["cost"].to_list() == pytest.approx([5.0 * (1000.0 * p - 300.0) for p in WIND], rel=1e-9)


def test_round_trip_fee_in_the_storage_unit() -> None:
    """A round_trip storage in kg with unit_conversion c = 0.0333 MWh/kg: a fee per kg is 1/c per MWh of the state
    node; a ladder tier of 1000 kg holds 33.3 MWh, its price per kg is 1/c per MWh."""
    from spinedb_api import Map

    from flextool.engine.input._storage_view import fee_to_state_unit

    c = 0.0333
    assert fee_to_state_unit(2.0, c) == pytest.approx(2.0 / c)
    tier = Map(["price", "quantity"], [2.0, 1000.0])
    ladder_value = Map(["p2020"], [Map(["t1"], [tier], index_name="tier")], index_name="period")
    out = fee_to_state_unit(ladder_value, c)
    leaf = out.values[0].values[0]
    assert dict(zip(leaf.indexes, leaf.values)) == pytest.approx({"price": 2.0 / c, "quantity": 1000.0 * c})
    assert fee_to_state_unit(5.0, 1.0) == 5.0


# ---------------------------------------------------------------------------
# A soft fixed profile, a soft target on a storage state, a charge target

_BASELOAD = ["baseload_plant", "west", "must_run_share"]


def _baseload(step) -> list[float]:
    return _mw(flow(step, "baseload_plant", "coal_market", "west"))


@pytest.mark.parametrize("above, wind_cost, expected", [(60.0, 1.0, 0.0), (60.0, 100.0, 200.0),
                                                        (40.0, 100.0, 300.0)])
def test_fixed_profile_with_asymmetric_fees(tmp_path_factory, above, wind_cost, expected) -> None:
    values = [["unit__node__profile", _BASELOAD, "profile_method", b64("fixed", "str")],
              _fee("unit__node__profile", _BASELOAD, "above", scalar(above)),
              _fee("unit__node__profile", _BASELOAD, "below", scalar(10.0)),
              ["unit__outputNode", ["wind_plant", "west"], "other_operational_cost", scalar(wind_cost)]]
    if wind_cost > 50.0:
        # Without coal_plant (50 CUR/MWh) the expensive wind is the only other supply.
        values.append(["unit", "coal_plant", "existing", scalar(0.0)])
    step = _last(_run(tmp_path_factory, f"pf_fixed_{int(above)}_{int(wind_cost)}", values,
                      chain=BASE + ["must_run_profile"]))
    assert _baseload(step) == [expected] * 48
    assert {"profile_flow_fixed"} <= _families(step.flex_data)


def test_fixed_profile_shortfall_pays_the_fee(tmp_path_factory, weight) -> None:
    free = _run(tmp_path_factory, "pf_free", [])
    values = [["unit__node__profile", _BASELOAD, "profile_method", b64("fixed", "str")],
              _fee("unit__node__profile", _BASELOAD, "above", scalar(60.0)),
              _fee("unit__node__profile", _BASELOAD, "below", scalar(10.0))]
    steps = _run(tmp_path_factory, "pf_fixed_60_1", values + [
        ["unit__outputNode", ["wind_plant", "west"], "other_operational_cost", scalar(1.0)]],
                 chain=BASE + ["must_run_profile"])
    assert _obj(steps) - _obj(free) == pytest.approx(10.0 * 200.0 * weight, rel=1e-7)


_COARSE_WEST = [["group", "west_2h", None], ["group__node", ["west_2h", "west"], None]]


def test_coarse_process_shortfall_is_one_column_per_coarse_step(tmp_path_factory, weight) -> None:
    """The fixed baseload of case 5 (fee_above 60, fee_below 10, profile 0.4 · 500 MW = 200 MW) with west in a
    group of 2-h steps: baseload_plant's flow is decided once per 2-h step, and so is its deviation — 48 hourly steps
    / 2 = 24 columns of vq_profile_flow_below, each 200 MW (the plant stays off: the fee 10 is below the 49 CUR/MWh it
    would save over wind).  Each 2-h step weighs its two hours, so the fee is 10·200·W, as in the hourly model."""
    free = _run(tmp_path_factory, "pf_free", [])
    values = [["group", "west_2h", "new_stepduration", scalar(2.0)],
              ["unit__node__profile", _BASELOAD, "profile_method", b64("fixed", "str")],
              _fee("unit__node__profile", _BASELOAD, "above", scalar(60.0)),
              _fee("unit__node__profile", _BASELOAD, "below", scalar(10.0)),
              ["unit__outputNode", ["wind_plant", "west"], "other_operational_cost", scalar(1.0)]]
    steps = _run(tmp_path_factory, "pf_fixed_coarse", values, chain=BASE + ["must_run_profile"],
                 entities=_COARSE_WEST)
    step = _last(steps)
    dev = utf8(step.solution.value("vq_profile_flow_below")).filter(pl.col("p") == "baseload_plant")
    us = unitsize(step, "baseload_plant")
    assert dev.sort("t")["t"].to_list() == T48[::2]
    assert [round(v * us, 6) for v in dev.sort("t")["value"].to_list()] == [200.0] * 24
    assert _obj(steps) - _obj(free) == pytest.approx(10.0 * 200.0 * weight, rel=1e-7)


_RULE = [["profile", "rule_curve", None], ["storage__profile", ["battery", "rule_curve"], None]]


def test_rule_curve_on_a_storage_state(tmp_path_factory, weight) -> None:
    common = [["storage", "battery", "storage_binding_method", b64("bind_forward_only", "str")],
              ["storage", "battery", "storage_solve_horizon_method", b64("free", "str")],
              ["storage", "battery", "storage_start_end_method", b64("fix_start", "str")],
              ["storage", "battery", "storage_state_start", scalar(0.0)],
              ["storage", "battery", "self_discharge_loss", scalar(0.0)],
              ["connection", "battery_inverter", "existing", scalar(0.0)],
              ["node", "battery", "inflow", scalar(1.0)],
              ["profile", "rule_curve", "profile", scalar(0.5)],
              ["storage__profile", ["battery", "rule_curve"], "profile_method", b64("none", "str")]]
    chain = BASE + ["battery"]
    plain = _run(tmp_path_factory, "pf_rule_free", common, chain=chain, entities=_RULE)
    steps = _run(tmp_path_factory, "pf_rule", common + [
        _fee("storage__profile", ["battery", "rule_curve"], "below", scalar(2.0)),
        _fee("storage__profile", ["battery", "rule_curve"], "above", scalar(1.0))], chain=chain, entities=_RULE)
    step = _last(steps)
    state = utf8(step.solution.value("v_state")).filter(pl.col("n") == "battery").sort("t")
    us = float(utf8(step.flex_data.p_state_unitsize.frame).filter(pl.col("n") == "battery")["value"][0])
    assert [round(v * us, 6) for v in state["value"].to_list()] == [float(k) for k in range(1, 49)]
    assert _obj(steps) - _obj(plain) == pytest.approx(weight / 48.0 * (2.0 * 300.0 + 1.0 * 276.0), rel=1e-7)
    assert {"profile_state_fee_below_soft", "profile_state_fee_above_soft"} <= _families(step.flex_data)


_CHARGE = [["profile", "charge_floor", None], ["storage__profile", ["battery_built_in", "charge_floor"], None]]


def test_charge_target_fee(tmp_path_factory, weight) -> None:
    chain = BASE + ["battery_round_trip"]
    plain = _run(tmp_path_factory, "pf_charge_free", [], chain=chain)
    link = ["battery_built_in", "charge_floor"]
    steps = _run(tmp_path_factory, "pf_charge", [
        ["profile", "charge_floor", "profile", scalar(0.2)],
        ["storage__profile", link, "profile_target", b64("charge", "str")],
        ["storage__profile", link, "profile_method", b64("lower_limit", "str")],
        _fee("storage__profile", link, "below", scalar(0.05))], chain=chain, entities=_CHARGE)
    step = _last(steps)
    assert _obj(steps) - _obj(plain) == pytest.approx(0.05 * 20.0 * weight, rel=1e-7)
    dev = utf8(step.solution.value("vq_profile_flow_below"))
    us = unitsize(step, dev["p"][0])
    assert [round(v * us, 6) for v in dev.sort("t")["value"].to_list()] == [20.0] * 48


# ---------------------------------------------------------------------------
# Several shapes, one LP

_ROLLING = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
            ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", scalar(24.0)],
            ["solve", "y2020_2day_dispatch", "rolling_solve_jump", scalar(12.0)]]
_SHAPES = {
    "period": b64({"index_type": "str", "index_name": "period", "data": [["p2020", 5.0]]}, "map"),
    "time": b64({"index_type": "str", "index_name": "time", "data": [[t, 5.0] for t in T48]}, "map"),
    "one_tier_ladder": ladder([("1", 5.0, None)]),
}


@pytest.mark.parametrize("side", ["below", "above"], ids=["curtailment", "soft_cap"])
@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
@pytest.mark.parametrize("shape", list(_SHAPES))
def test_map_and_ladder_equal_the_constant(tmp_path_factory, shape, rolling, side) -> None:
    extra = _ROLLING if rolling else []
    ref = _run(tmp_path_factory, f"pf_c_{side}_{rolling}",
               extra + [_fee("unit__node__profile", WIND_LINK, side, scalar(5.0))])
    steps = _run(tmp_path_factory, f"pf_{shape}_{side}_{rolling}",
                 extra + [_fee("unit__node__profile", WIND_LINK, side, _SHAPES[shape])])
    assert list(steps) == list(ref)
    if rolling:
        assert len([k for k in ref if "_roll_" in k]) >= 3
    for name in ref:
        assert _lp(steps[name].flex_data) == _lp(ref[name].flex_data), f"{shape} {name}: the LP differs"


_STOCH_JSON = Path(__file__).resolve().parents[1] / "fixtures" / "stochastics.json"


def _chain(fixture_json: Path, scenario: str) -> list[str]:
    rows = [r for r in json.loads(fixture_json.read_text(encoding="utf-8"))["scenario_alternatives"]
            if r[0] == scenario]
    nxt = {a: b for _, a, b in rows}
    alt = next(a for a in nxt if a not in set(nxt.values()))
    chain = []
    while alt is not None:
        chain.append(alt)
        alt = nxt.get(alt)
    return chain


@pytest.mark.parametrize("shape", ["period", "time", "one_tier_ladder", "period_ladder"])
def test_stochastic_map_and_ladder_equal_the_constant(tmp_path_factory, shape) -> None:
    """The branch periods take the anchor period's fee (a period map, a ladder under a period)."""
    chain = _chain(_STOCH_JSON, "2_day_stochastic_dispatch")
    link = ["wind_plant", "demand_node", "wind"]
    shapes = {"period": b64({"index_type": "str", "index_name": "period", "data": [["period1", 5.0]]}, "map"),
              "time": _SHAPES["time"], "one_tier_ladder": _SHAPES["one_tier_ladder"],
              "period_ladder": ladder([("1", 5.0, None)], period="period1")}
    ref = _run(tmp_path_factory, "pf_stoch_c", [_fee("unit__node__profile", link, "below", scalar(5.0))],
               chain=chain, fixture_json=_STOCH_JSON)
    steps = _run(tmp_path_factory, f"pf_stoch_{shape}", [_fee("unit__node__profile", link, "below", shapes[shape])],
                 chain=chain, fixture_json=_STOCH_JSON)
    assert list(steps) == list(ref)
    fd = [s for k, s in ref.items() if "__realized_dispatch" not in k][-1].flex_data
    assert utf8(fd.dt)["d"].n_unique() > 1, "expected the branch periods in the stochastic solve"
    fee_periods = utf8(fd.p_process_profile_fee_below.frame)["d"].unique().to_list()
    assert sorted(fee_periods) == sorted(utf8(fd.dt)["d"].unique().to_list()), "every branch period has the fee"
    for name in ref:
        assert _lp(steps[name].flex_data) == _lp(ref[name].flex_data), f"{shape} {name}: the LP differs"


# ---------------------------------------------------------------------------
# Checks and results


def test_negative_fee_is_an_error(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match="must be 0 or more"):
        _RUNS.get(tmp_path_factory, alt="pf_bad", values=[_fee("unit__node__profile", WIND_LINK, "below",
                                                              scalar(-1.0))], base_chain=BASE)


def test_fee_results_and_cost_line(tmp_path_factory) -> None:
    """Case 1 in the results: the curtailment A_t − 300 MW below the profile in each one-hour step (weight 1) and
    its cost 5·(A_t − 300) CUR, the cost line ``profile fee`` equal to the table's cost.  The run without a fee has no
    fee table and no fee line."""
    from tests.engine._unit_db import write_run_outputs

    steps, wf, scen = _RUNS.get(tmp_path_factory, alt="pf_curt5",
                                values=[_fee("unit__node__profile", WIND_LINK, "below", scalar(5.0))],
                                base_chain=BASE)
    pq = write_run_outputs(steps, wf, scen, tmp_path_factory.mktemp("pf_curt5_out"))
    dt = pl.read_parquet(pq / "profile_fee_dt_eefstp.parquet")
    dev = [c for c in dt.columns if "'deviation'" in c]
    cost = [c for c in dt.columns if "'cost'" in c]
    assert len(dev) == 1 and len(cost) == 1, dt.columns
    curtailed = [1000.0 * p - 300.0 for p in WIND]
    assert dt[dev[0]].to_list() == pytest.approx(curtailed, abs=1e-6)
    assert dt[cost[0]].to_list() == pytest.approx([5.0 * c for c in curtailed], rel=1e-7)
    costs = pl.read_parquet(pq / "costs_dt_p.parquet")
    (line,) = [c for c in costs.columns if "'profile fee'" in c]
    assert costs[line].to_list() == pytest.approx([5.0 * c for c in curtailed], rel=1e-7)
    assert (pq / "profile_fee_d_eefstp.parquet").exists()

    plain_steps, plain_wf, plain_scen = _RUNS.get(tmp_path_factory, alt="pf_free", values=[], base_chain=BASE)
    plain = write_run_outputs(plain_steps, plain_wf, plain_scen, tmp_path_factory.mktemp("pf_free_out"))
    assert not (plain / "profile_fee_dt_eefstp.parquet").exists()
    assert not [c for c in pl.read_parquet(plain / "costs_dt_p.parquet").columns if "profile fee" in c]
