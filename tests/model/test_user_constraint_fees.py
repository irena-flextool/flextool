"""Compliance fees on user constraints (priced limits): ``constraint.fee_above`` / ``fee_below``.

Vehicle: ``tests.json`` scenario ``must_run_constraint_one`` (init / west / coal / wind / must_run_system /
must_run_constraint_one), one 48 h dispatch solve.  From the fixture JSON:

* west's demand is 300 MW in every hour (``must_run_system``: inflow −300);
* wind_plant: 1000 MW, profile upper_limit with a profile of at least 0.38 → at least 380 MW available in every
  hour, other_operational_cost 1 CUR/MWh;
* coal_plant: 500 MW, efficiency 0.4, coal 20 CUR/MWh → 50 CUR/MWh of electricity;
* ``coal_plant_floor``: greater_than, per time step, coefficient 1 on coal_plant's output, constant 150 MW.

Without the floor coal_plant does not run (wind covers 300 MW at 1 CUR/MWh).  The hard floor runs coal_plant at
150 MW, each MWh replacing a wind MWh: 49 CUR/MWh more.  With W = Σ_t w_op[t] (the operating weight of the solve's
steps), the objective rises by Δ_hard = 49·150·W over the run without the floor.  The cases (expected values by
hand from these numbers; the objective deltas are taken relative to Δ_hard so W cancels):

1. fee_below 20 < 49: coal_plant 0 MW, the deviation 150 MW in every step; Δ = 20·150·W = (20/49)·Δ_hard.
2. fee_below 60 > 49: coal_plant 150 MW (complies), deviation 0, Δ = Δ_hard.
3. ladder tier1 (price 10, quantity 100), tier2 (60, inf): tier1 is cheaper than compliance, tier2 is not → coal
   50 MW, tier1 100, tier2 0; Δ = (49·50 + 10·100)·W = (3450/7350)·Δ_hard.  The ladder with tier1 only (beyond 100
   MW the floor stays hard) gives the same.
4. The free side (less_than 150 with fee_below 5): coal_plant 0 MW, deviation below 150, Δ = 5·150·W =
   (5/49)·Δ_hard; with fee_below 60 the row is in effect an equality: coal 150 MW, Δ = Δ_hard.
5. The floor as period_total (150·8760 MWh per year, greater_than) with fee_below 20: the annualised shortfall
   150·8760 MWh at 20 CUR/MWh costs 20·150·8760·inflation_op, which is 20·150·W: Δ equals case 1.

A fee given as a period map, a time map or a one-tier ladder builds the same LP as the constant, in a single and
a rolling solve of this scenario and in a stochastic solve (``stochastics.json`` ``2_day_stochastic_dispatch``
with a floor on coal_plant: the branch periods take the anchor period's fee).  A negative fee, a decreasing ladder
and a tier quantity ≤ 0 stop the run.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import RunCache, b64, build, flow, utf8

pytestmark = pytest.mark.solver

_RUNS = RunCache()
T48 = [f"t{i:04d}" for i in range(1, 49)]
BASE = ["init", "west", "coal", "wind", "must_run_system"]
FLOOR = BASE + ["must_run_constraint_one"]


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


def _run(tmp_path_factory, alt: str, values: list, chain: list[str] = FLOOR, **kw) -> dict:
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=chain, **kw)
    for step in steps.values():
        assert step.solution is not None
    return steps


def _last(steps: dict):
    return list(steps.values())[-1]


def _obj(steps: dict) -> float:
    return sum(float(s.solution.obj) for s in steps.values())


def _coal(step) -> list[float]:
    return [round(v, 6) for v in flow(step, "coal_plant", "coal_market", "west").to_list()]


def _dev(step, name: str) -> pl.DataFrame:
    return utf8(step.solution.value(name)).sort("tier", "d", "t")


@pytest.fixture(scope="module")
def free_and_hard(tmp_path_factory):
    """The objectives without the floor and with the hard floor, and Δ_hard."""
    free = _obj(_run(tmp_path_factory, "fee_no_floor", [], chain=BASE))
    hard_steps = _run(tmp_path_factory, "fee_hard_floor", [])
    assert _coal(_last(hard_steps)) == [150.0] * 48
    hard = _obj(hard_steps)
    assert hard > free
    return free, hard, hard - free


def test_fee_below_cheaper_than_compliance_pays_the_fee(tmp_path_factory, free_and_hard) -> None:
    free, _hard, delta = free_and_hard
    steps = _run(tmp_path_factory, "fee_20", [["constraint", "coal_plant_floor", "fee_below", scalar(20.0)]])
    step = _last(steps)
    assert _coal(step) == [0.0] * 48
    dev = _dev(step, "vq_constraint_below")
    assert dev.height == 48 and dev["tier"].unique().to_list() == ["1"]
    assert dev["value"].to_list() == pytest.approx([150.0] * 48, abs=1e-6)
    assert _obj(steps) - free == pytest.approx(delta * 20.0 / 49.0, rel=1e-7)


def test_fee_below_dearer_than_compliance_complies(tmp_path_factory, free_and_hard) -> None:
    _free, hard, _delta = free_and_hard
    steps = _run(tmp_path_factory, "fee_60", [["constraint", "coal_plant_floor", "fee_below", scalar(60.0)]])
    step = _last(steps)
    assert _coal(step) == [150.0] * 48
    assert _dev(step, "vq_constraint_below")["value"].to_list() == pytest.approx([0.0] * 48, abs=1e-6)
    assert _obj(steps) == pytest.approx(hard, rel=1e-9)


@pytest.mark.parametrize("tiers", [[("tier1", 10.0, 100.0), ("tier2", 60.0, None)], [("tier1", 10.0, 100.0)]],
                         ids=["two_tiers", "finite_last_tier"])
def test_two_tier_ladder(tmp_path_factory, free_and_hard, tiers) -> None:
    free, _hard, delta = free_and_hard
    steps = _run(tmp_path_factory, f"fee_ladder_{len(tiers)}",
                 [["constraint", "coal_plant_floor", "fee_below", ladder(tiers)]])
    step = _last(steps)
    assert _coal(step) == [50.0] * 48
    dev = _dev(step, "vq_constraint_below")
    by_tier = {t: g["value"].to_list() for (t,), g in dev.group_by("tier")}
    assert by_tier["tier1"] == pytest.approx([100.0] * 48, abs=1e-6)
    if len(tiers) == 2:
        assert by_tier["tier2"] == pytest.approx([0.0] * 48, abs=1e-6)
    assert _obj(steps) - free == pytest.approx(delta * 3450.0 / 7350.0, rel=1e-7)


@pytest.mark.parametrize("fee, coal, ratio", [(5.0, 0.0, 5.0 / 49.0), (60.0, 150.0, 1.0)])
def test_fee_on_the_free_side(tmp_path_factory, free_and_hard, fee, coal, ratio) -> None:
    """less_than 150 with fee_below: being below the constant (the side the sense leaves free) costs the fee; the row is an equality."""
    free, _hard, delta = free_and_hard
    steps = _run(tmp_path_factory, f"fee_free_side_{int(fee)}",
                 [["constraint", "coal_plant_floor", "sense", b64("less_than", "str")],
                  ["constraint", "coal_plant_floor", "fee_below", scalar(fee)]])
    step = _last(steps)
    assert _coal(step) == [coal] * 48
    lp = build(step.flex_data).canonicalise()
    families = {nm.split("[", 1)[0] for nm in lp.row_names}
    assert "process_constraint_less_than_with_fee_below" in families
    assert "process_constraint_less_than" not in families
    assert _obj(steps) - free == pytest.approx(delta * ratio, rel=1e-7)


def test_period_total_fee_equals_the_per_step_fee(tmp_path_factory, free_and_hard) -> None:
    free, _hard, delta = free_and_hard
    steps = _run(tmp_path_factory, "fee_period_total",
                 [["constraint", "coal_plant_floor", "constraint_period_method", b64("period_total", "str")],
                  ["constraint", "coal_plant_floor", "constant", scalar(150.0 * 8760.0)],
                  ["constraint", "coal_plant_floor", "fee_below", scalar(20.0)]])
    step = _last(steps)
    assert _coal(step) == [0.0] * 48
    dev = utf8(step.solution.value("vq_constraint_below_period_total"))
    assert dev["value"].to_list() == pytest.approx([150.0 * 8760.0], rel=1e-9)
    assert _obj(steps) - free == pytest.approx(delta * 20.0 / 49.0, rel=1e-7)


# ---------------------------------------------------------------------------
# Several shapes, one LP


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


_ROLLING = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
            ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", scalar(24.0)],
            ["solve", "y2020_2day_dispatch", "rolling_solve_jump", scalar(12.0)]]
_SHAPES = {
    "period": b64({"index_type": "str", "index_name": "period", "data": [["p2020", 20.0]]}, "map"),
    "time": b64({"index_type": "str", "index_name": "time", "data": [[t, 20.0] for t in T48]}, "map"),
    "one_tier_ladder": ladder([("1", 20.0, None)]),
}


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
@pytest.mark.parametrize("shape", list(_SHAPES))
def test_map_and_ladder_equal_the_constant(tmp_path_factory, shape, rolling) -> None:
    extra = _ROLLING if rolling else []
    ref = _run(tmp_path_factory, f"fee_c_{rolling}",
               extra + [["constraint", "coal_plant_floor", "fee_below", scalar(20.0)]])
    steps = _run(tmp_path_factory, f"fee_{shape}_{rolling}",
                 extra + [["constraint", "coal_plant_floor", "fee_below", _SHAPES[shape]]])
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


def _stoch_values(fee: list) -> list:
    """A per-step floor of 10 MW on coal_plant's output in ``2_day_stochastic_dispatch`` with ``fee_below``."""
    coef = b64({"index_type": "str", "index_name": "constraint", "data": [["floor", 1.0]]}, "map")
    return [["constraint", "floor", "sense", b64("greater_than", "str")],
            ["constraint", "floor", "constant", scalar(10.0)],
            ["unit__outputNode", ["coal_plant", "demand_node"], "constraint_flow_coeff", coef],
            ["constraint", "floor", "fee_below", fee]]


@pytest.mark.parametrize("shape", ["period", "time", "one_tier_ladder", "period_ladder"])
def test_stochastic_map_and_ladder_equal_the_constant(tmp_path_factory, shape) -> None:
    """The branch periods take the anchor period's fee (a period map, a ladder under a period)."""
    chain = _chain(_STOCH_JSON, "2_day_stochastic_dispatch")
    shapes = {"period": b64({"index_type": "str", "index_name": "period", "data": [["period1", 20.0]]}, "map"),
              "time": _SHAPES["time"], "one_tier_ladder": _SHAPES["one_tier_ladder"],
              "period_ladder": ladder([("1", 20.0, None)], period="period1")}
    entities = [["constraint", "floor", None]]
    ref = _run(tmp_path_factory, "fee_stoch_c", _stoch_values(scalar(20.0)), chain=chain, entities=entities,
               fixture_json=_STOCH_JSON)
    steps = _run(tmp_path_factory, f"fee_stoch_{shape}", _stoch_values(shapes[shape]), chain=chain,
                 entities=entities, fixture_json=_STOCH_JSON)
    assert list(steps) == list(ref)
    fd = [s for k, s in ref.items() if "__realized_dispatch" not in k][-1].flex_data
    assert utf8(fd.dt)["d"].n_unique() > 1, "expected the branch periods in the stochastic solve"
    fee_periods = utf8(fd.p_constraint_fee_below.frame)["d"].unique().to_list()
    assert sorted(fee_periods) == sorted(utf8(fd.dt)["d"].unique().to_list()), "every branch period has the fee"
    assert any(c.startswith("vq_constraint_below[") for c in _lp(fd)["cols"]), "the fee's deviation variable"
    for name in ref:
        assert _lp(steps[name].flex_data) == _lp(ref[name].flex_data), f"{shape} {name}: the LP differs"


# ---------------------------------------------------------------------------
# Checks


@pytest.mark.parametrize("value, words", [
    (scalar(-1.0), "must be 0 or more"),
    (ladder([("a", 30.0, 10.0), ("b", 20.0, None)]), "must not decrease"),
    (ladder([("a", 30.0, -5.0)]), "quantity must be above 0"),
    (b64({"index_type": "str", "index_name": "time", "data": [[t, float("inf") if t == "t0002" else 20.0]
                                                             for t in T48]}, "map"), "inf in some time steps"),
])
def test_bad_fee_is_an_error(tmp_path_factory, value, words) -> None:
    with pytest.raises(FlexToolConfigError, match=words):
        _RUNS.get(tmp_path_factory, alt=f"fee_bad_{abs(hash(json.dumps(value))) % 10**6}",
                  values=[["constraint", "coal_plant_floor", "fee_below", value]], base_chain=FLOOR)


# ---------------------------------------------------------------------------
# Results


def _outputs(tmp_path_factory, alt: str, values: list, chain: list[str] = FLOOR, **kw) -> Path:
    from tests.engine._unit_db import write_run_outputs

    steps, wf, scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=chain, **kw)
    return write_run_outputs(steps, wf, scen, tmp_path_factory.mktemp(f"{alt}_out"))


def test_fee_results_and_cost_lines(tmp_path_factory) -> None:
    """Case 1 in the results: deviation 150 MW below in each of the 48 one-hour steps (weight 1), its cost
    20·150 = 3000 CUR per step, the cost line ``user constraint fee`` equal to the table's cost.  The run without a
    fee has no fee table and no fee line."""
    pq = _outputs(tmp_path_factory, "fee_20", [["constraint", "coal_plant_floor", "fee_below", scalar(20.0)]])
    dt = pl.read_parquet(pq / "constraint_fee_dt_cstp.parquet")
    dev = [c for c in dt.columns if "'deviation'" in c]
    cost = [c for c in dt.columns if "'cost'" in c]
    assert len(dev) == 1 and len(cost) == 1, dt.columns
    assert dt[dev[0]].to_list() == pytest.approx([150.0] * 48, abs=1e-6)
    assert dt[cost[0]].to_list() == pytest.approx([3000.0] * 48, rel=1e-7)
    costs = pl.read_parquet(pq / "costs_dt_p.parquet")
    (line,) = [c for c in costs.columns if "'user constraint fee'" in c]
    assert costs[line].to_list() == pytest.approx([3000.0] * 48, rel=1e-7)
    assert (pq / "constraint_fee_d_cstp.parquet").exists()

    plain = _outputs(tmp_path_factory, "fee_hard_floor", [])
    assert not (plain / "constraint_fee_dt_cstp.parquet").exists()
    assert not [c for c in pl.read_parquet(plain / "costs_dt_p.parquet").columns if "user constraint fee" in c]


def test_period_fee_results(tmp_path_factory) -> None:
    """Case 5 in the results: the annual shortfall 150·8760 MWh at 20 CUR/MWh is a year's fee of 26.28 M CUR in
    ``constraint_fee_d_cstp`` and the period line ``user constraint period fee`` of the annualised costs."""
    pq = _outputs(tmp_path_factory, "fee_period_total",
                  [["constraint", "coal_plant_floor", "constraint_period_method", b64("period_total", "str")],
                   ["constraint", "coal_plant_floor", "constant", scalar(150.0 * 8760.0)],
                   ["constraint", "coal_plant_floor", "fee_below", scalar(20.0)]])
    assert not (pq / "constraint_fee_dt_cstp.parquet").exists()
    d = pl.read_parquet(pq / "constraint_fee_d_cstp.parquet")
    (dev,) = [c for c in d.columns if "'deviation'" in c]
    (cost,) = [c for c in d.columns if "'cost'" in c]
    assert d[dev].to_list() == pytest.approx([150.0 * 8760.0], rel=1e-9)
    assert d[cost].to_list() == pytest.approx([20.0 * 150.0 * 8760.0], rel=1e-9)
    annual = pl.read_parquet(pq / "annualized_costs_d_p.parquet")
    (line,) = [c for c in annual.columns if "'user constraint period fee'" in c]
    assert annual[line].to_list() == pytest.approx([20.0 * 150.0 * 8760.0 / 1e6], rel=1e-9)


# ---------------------------------------------------------------------------
# A row of constants only, and a mix of row kinds

_CAP_FLOOR = [["constraint", "cap_floor", None]]


def _cap_floor(fee: "list | None") -> list:
    """``cap_floor``: coal_plant's capacity (500 MW existing, no investment: a constant in this solve) >= 600 MW,
    a row per period (capacity terms only)."""
    coef = b64({"index_type": "str", "index_name": "constraint", "data": [["cap_floor", 1.0]]}, "map")
    values = [["constraint", "cap_floor", "sense", b64("greater_than", "str")],
              ["constraint", "cap_floor", "constant", scalar(600.0)],
              ["unit", "coal_plant", "constraint_capacity_coeff", coef]]
    return values + ([["constraint", "cap_floor", "fee_below", fee]] if fee is not None else [])


def _fee_d(pq: Path) -> tuple[list[float], list[float]]:
    d = pl.read_parquet(pq / "constraint_fee_d_cstp.parquet")
    (dev,) = [c for c in d.columns if "'deviation'" in c]
    (cost,) = [c for c in d.columns if "'cost'" in c]
    return d[dev].to_list(), d[cost].to_list()


def test_row_of_constants_with_a_fee_pays_the_shortfall(tmp_path_factory, free_and_hard) -> None:
    """500 >= 600 cannot hold: without a fee the run stops; with fee_below 20 the row is built and the shortfall is
    600 - 500 = 100 MW, a year's fee of 20·100 = 2000 CUR.  The objective rises by 2000·inflation_op over the run
    without the constraint; case 1 rose by 20·150 MW in each step, 20·150·8760·inflation_op (the 48 h are scaled to a
    year), so the ratio of the two rises is 100 / (150·8760).  The report and the cost line hold the 2000 CUR."""
    free, _hard, delta = free_and_hard
    with pytest.raises(FlexToolConfigError, match="cannot hold"):
        _RUNS.get(tmp_path_factory, alt="fee_capfloor_hard", values=_cap_floor(None), base_chain=BASE,
                  entities=_CAP_FLOOR)
    steps = _run(tmp_path_factory, "fee_capfloor", _cap_floor(scalar(20.0)), chain=BASE, entities=_CAP_FLOOR)
    dev = utf8(_last(steps).solution.value("vq_constraint_below_period"))
    assert dev["value"].to_list() == pytest.approx([100.0], abs=1e-6)
    no_floor = _obj(_run(tmp_path_factory, "fee_no_floor", [], chain=BASE))
    delta_case1 = delta * 20.0 / 49.0
    assert (_obj(steps) - no_floor) / delta_case1 == pytest.approx(100.0 / (150.0 * 8760.0), rel=1e-7)
    pq = _outputs(tmp_path_factory, "fee_capfloor", _cap_floor(scalar(20.0)), chain=BASE, entities=_CAP_FLOOR)
    assert _fee_d(pq) == (pytest.approx([100.0], abs=1e-6), pytest.approx([2000.0], rel=1e-7))
    annual = pl.read_parquet(pq / "annualized_costs_d_p.parquet")
    (line,) = [c for c in annual.columns if "'user constraint period fee'" in c]
    assert annual[line].to_list() == pytest.approx([2000.0 / 1e6], rel=1e-7)


def test_row_of_constants_in_rolls_pays_one_year(tmp_path_factory) -> None:
    """The same row in the rolling solve (24 h horizon, 12 h jump, 48 h): each roll realizes 12 h, a quarter of
    the period, and reports a quarter of the year's fee; the four add up to one year, 100 MW and 2000 CUR (before,
    each roll charged the whole year).  Each roll's objective charges its window's share: 24 h of 48 (12 h for the
    last, which ends at 48 h), so the rolls' fee terms are (3·0.5 + 0.25)·2000·inflation_op, with the look-ahead."""
    pq = _outputs(tmp_path_factory, "fee_capfloor_roll", _ROLLING + _cap_floor(scalar(20.0)), chain=BASE,
                  entities=_CAP_FLOOR)
    assert _fee_d(pq) == (pytest.approx([100.0], abs=1e-6), pytest.approx([2000.0], rel=1e-7))


def test_constants_breaking_the_hard_side_with_a_fee_on_the_free_side_cannot_hold(tmp_path_factory) -> None:
    """cap_floor as less_than 400: the constant 500 breaks the hard side (above); a fee_below prices only the free
    side, so the row still cannot hold: the readable error, not an infeasible solve."""
    values = [v for v in _cap_floor(scalar(20.0)) if v[2] not in ("sense", "constant")]
    values += [["constraint", "cap_floor", "sense", b64("less_than", "str")],
               ["constraint", "cap_floor", "constant", scalar(400.0)]]
    with pytest.raises(FlexToolConfigError, match="cannot hold"):
        _RUNS.get(tmp_path_factory, alt="fee_capfloor_free_side", values=values, base_chain=BASE,
                  entities=_CAP_FLOOR)


def test_free_side_ladder_closed_from_the_first_tier(tmp_path_factory, free_and_hard) -> None:
    """less_than 150 with a fee_below ladder whose first tier has price inf: no deviation below is allowed, so the
    row is an equality (coal_plant 150 MW, the objective of the hard floor), as a finite ladder bounds the free side.
    A constant inf is no fee: the side stays free (coal_plant 0 MW)."""
    _free, hard, _delta = free_and_hard
    less = [["constraint", "coal_plant_floor", "sense", b64("less_than", "str")]]
    closed = _run(tmp_path_factory, "fee_closed_ladder",
                  less + [["constraint", "coal_plant_floor", "fee_below", ladder([("t1", float("inf"), None)])]])
    assert _coal(_last(closed)) == [150.0] * 48
    assert _obj(closed) == pytest.approx(hard, rel=1e-9)
    open_ = _run(tmp_path_factory, "fee_inf_constant",
                 less + [["constraint", "coal_plant_floor", "fee_below", scalar(float("inf"))]])
    assert _coal(_last(open_)) == [0.0] * 48


def test_time_fee_on_one_constraint_and_period_rows_on_another(tmp_path_factory) -> None:
    """A fee that varies in time on the per-step floor does not stop a constant fee on another constraint's period
    row."""
    varying = b64({"index_type": "str", "index_name": "time",
                   "data": [[t, 20.0 if i % 2 else 25.0] for i, t in enumerate(T48)]}, "map")
    steps = _run(tmp_path_factory, "fee_mixed_kinds",
                 _cap_floor(scalar(20.0)) + [["constraint", "coal_plant_floor", "fee_below", varying]],
                 entities=_CAP_FLOOR)
    step = _last(steps)
    assert utf8(step.solution.value("vq_constraint_below_period"))["value"].to_list() == pytest.approx([100.0])
    assert _coal(step) == [0.0] * 48
