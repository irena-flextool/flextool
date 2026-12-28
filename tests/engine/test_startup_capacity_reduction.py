"""Startup / shutdown capacity reduction of units with online variables and ramp limits (#49).

A unit starting in step t reaches at most ``SU = min(1, min_load + ½ · ramp_speed_up · 60 · Δt)`` of its capacity on
average over the step (synchronised at min load, then ramping; owner question Q-c14a-A), a unit shutting down after
step t at most ``SD`` (down speed) in t.  The online capacity rows lose ``(1 − SU) · v_startup[t]`` and
``(1 − SD) · v_shutdown[t⁺]`` as a pair of rows (``maxFlow_online_*`` + ``maxFlow_online_shutdown_*``;
``maxInputFlow_online_*`` + ``…_shutdown_*`` on an indirect unit's input arc), so capacity online for one step gets
the smaller limit.  Only where the arc has a ramp limit (``ramp_method`` set).  A unit online has its full
capacity: availability derates the built capacity (``maxFlow``), so it is in none of these rows.

Fixtures: ``tests.json`` (coal_plant 500 MW at west, coal_chp indirect coal_market → west + heat) plus override
alternatives, built from JSON.  Coefficients are computed in the tests from the inputs.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.db_utils import b64_map
from tests.engine._lp_rows import assert_same_part, coef, lp_by_name, part_of_lp, row_bounds, row_terms, step_of
from tests.engine._unit_db import (
    CHP, COAL, FLEXTOOL_ROOT, PLANT, b64, beside_coal_plant, build, inactive, make_db, run, unitsize, utf8,
)

pytestmark = pytest.mark.solver

ARC = f"{PLANT},coal_market,west,"
TOL = 1e-6
ML, SPEED = 0.3, 0.005          # min_load; ramp 0.005/min = 0.3 of capacity per 1-h step
SU = min(1.0, ML + 0.5 * SPEED * 60.0 * 1.0)


def _ramp(speed: float = SPEED, cls: str = "unit__outputNode", rel=None, method: str | None = "ramp_limit") -> list:
    rel = rel or [PLANT, "west"]
    out = [[cls, rel, f"ramp_speed_{d}", b64(speed, "float")] for d in ("up", "down")]
    if method is not None:
        out.append([cls, rel, "ramp_method", b64(method, "str")])
    return out


def _uc(unit: str = PLANT, ml: float = ML, method: str = "linear") -> list:
    return [["unit", unit, "startup_method", b64(method, "str")], ["unit", unit, "min_load", b64(ml, "float")]]


def _demand(mw: dict[int, float], default: float = 0.0) -> list:
    return [["node", "west", "inflow", b64_map({f"t{i:04d}": -mw.get(i, default) for i in range(1, 49)}, "time")]]


def _solve(tmp_path_factory, alt, values, chain=("init", "west", "coal"), entities=None, fixture_json=None):
    kw = {} if fixture_json is None else {"fixture_json": fixture_json}
    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=list(chain), entities=entities, **kw)
    return run(tmp_path_factory, url, scen)


def _last(steps):
    return list(steps.values())[-1]


def _vals(step, var: str, unit: str, extra=None) -> dict[tuple[str, str], float]:
    v = utf8(step.solution.value(var)).filter(pl.col("p") == unit)
    if extra:
        for k, x in extra.items():
            v = v.filter(pl.col(k) == x)
    return {(d, t): x for d, t, x in v.select("d", "t", "value").iter_rows()}


@pytest.fixture(scope="module")
def start_case(tmp_path_factory):
    """No demand in t0001–t0010, 400 MW afterwards: coal_plant must start."""
    return _last(_solve(tmp_path_factory, "su_start", _uc() + _ramp()
                        + _demand({i: 0.0 for i in range(1, 11)}, 400.0)))


def test_startup_step_limited_to_su(start_case) -> None:
    """maxFlow_online_linear has −(1 − SU) on v_startup at every step, and the solution keeps the started units
    at SU at most: flow ≤ online − (1 − SU)·startup.  Before: no term (a started unit could run at full output)."""
    step = start_case
    rows = row_terms(build(step.flex_data), "maxFlow_online_linear", ARC)
    assert rows
    for row, terms in rows.items():
        d, t = step_of(row)
        assert coef(terms, f"v_startup_linear[{PLANT},{d},{t}]") == pytest.approx(1.0 - SU), row
    f = _vals(step, "v_flow", PLANT, {"sink": "west"})
    on = _vals(step, "v_online_linear", PLANT)
    su = _vals(step, "v_startup_linear", PLANT)
    assert max(su.values()) > 0.1
    for k in f:
        assert f[k] <= on[k] - (1.0 - SU) * su[k] + TOL, k


def test_startup_step_integer(tmp_path_factory) -> None:
    """The same with binary online variables: the _integer rows carry the reduction."""
    step = _last(_solve(tmp_path_factory, "su_int", _uc(method="integer") + _ramp()
                        + _demand({i: 0.0 for i in range(1, 11)}, 400.0)))
    rows = row_terms(build(step.flex_data), "maxFlow_online_integer", ARC)
    assert rows
    for row, terms in rows.items():
        d, t = step_of(row)
        assert coef(terms, f"v_startup_integer[{PLANT},{d},{t}]") == pytest.approx(1.0 - SU), row
    assert row_terms(build(step.flex_data), "maxFlow_online_shutdown_integer", ARC)


def test_shutdown_step_limited_to_sd(start_case) -> None:
    """maxFlow_online_shutdown_linear: −(1 − SD) on v_shutdown of the next step (same period), none at the last
    step; flow ≤ online − (1 − SD)·shutdown[t⁺] in the solution."""
    step = start_case
    rows = row_terms(build(step.flex_data), "maxFlow_online_shutdown_linear", ARC)
    assert len(rows) == step.flex_data.dt.height - 1
    for row, terms in rows.items():
        d, t = step_of(row)
        nxt = f"t{int(t[1:]) + 1:04d}"
        assert coef(terms, f"v_shutdown_linear[{PLANT},{d},{nxt}]") == pytest.approx(1.0 - SU), row
        assert not [c for c in terms if c.startswith("v_startup")]   # SU == SD: no residual startup term
    f = _vals(step, "v_flow", PLANT, {"sink": "west"})
    on = _vals(step, "v_online_linear", PLANT)
    sd = _vals(step, "v_shutdown_linear", PLANT)
    for (d, t), x in f.items():
        nxt = (d, f"t{int(t[1:]) + 1:04d}")
        if nxt in sd:
            assert x <= on[(d, t)] - (1.0 - SU) * sd[nxt] + TOL


def test_one_step_run_feasible(tmp_path_factory) -> None:
    """Demand only in t0010 (120 MW = 0.24 units): units started at t0010 and stopped at t0011 run at
    min_load ≤ flow / started ≤ SU, so the demand is met without slack.  GMPL's single row with both
    reductions would allow only (1 − 2·(1 − SU)) < min_load of the started capacity."""
    step = _last(_solve(tmp_path_factory, "su_one", _uc() + _ramp() + _demand({10: 120.0}, 0.0)
                        + [["node", "west", "penalty_down", b64(5000.0, "float")]]))
    up = utf8(step.solution.value("vq_state_up")).filter(pl.col("n") == "west")["value"]
    assert float(up.abs().max()) < 1e-6
    f = _vals(step, "v_flow", PLANT, {"sink": "west"})
    on = _vals(step, "v_online_linear", PLANT)
    assert f[("p2020", "t0010")] == pytest.approx(0.24, abs=1e-6)
    assert ML * on[("p2020", "t0010")] - TOL <= f[("p2020", "t0010")] <= SU * on[("p2020", "t0010")] + TOL


def test_reduction_does_not_depend_on_availability(tmp_path_factory) -> None:
    """availability 0.4 (< SU = 0.45) and 0.9: the startup coefficient is 1 − SU = 0.55 in both, and v_online has
    coefficient −1 (a unit online has its full capacity); availability is in maxFlow's bound instead (v_flow ≤
    availability · existing_count, existing_count = 1: each is one unit), and maxOnline keeps v_online ≤ 1.
    Before: availability · v_online, and a startup coefficient availability − SU (none at 0.4)."""
    available = {PLANT: 0.4, "coal_more": 0.9}
    entities, values = beside_coal_plant(available)
    values.append(["unit", "coal_more", "existing", b64(500.0, "float")])
    for unit, avail in available.items():
        values += _uc(unit) + _ramp(rel=[unit, "west"]) + [["unit", unit, "availability", b64(avail, "float")]]
    pb = build(_last(_solve(tmp_path_factory, "su_avail", values, entities=entities)).flex_data)
    for unit, avail in available.items():
        arc = f"{unit},coal_market,west,"
        rows = row_terms(pb, "maxFlow_online_linear", arc)
        assert rows
        for row, terms in rows.items():
            d, t = step_of(row)
            assert coef(terms, f"v_online_linear[{unit},{d},{t}]") == pytest.approx(-1.0), row
            assert coef(terms, "v_startup_linear") == pytest.approx(1.0 - SU), row
        on_bounds = row_bounds(pb, "maxOnline_linear", f"{unit},")
        assert on_bounds and all(ub == pytest.approx(1.0) for _lb, ub in on_bounds.values())
        flow_bounds = row_bounds(pb, "maxFlow", arc)
        assert flow_bounds and all(ub == pytest.approx(avail * 1.0) for _lb, ub in flow_bounds.values())


def test_no_reduction_without_ramp_limit(tmp_path_factory) -> None:
    """ramp_speed authored without ramp_method: no ramp row and no reduction (how_to: "if the unit also has ramp
    limits")."""
    step = _last(_solve(tmp_path_factory, "su_noramp", _uc() + _ramp(method=None)))
    pb = build(step.flex_data)
    for terms in row_terms(pb, "maxFlow_online_linear", ARC).values():
        assert not [c for c in terms if c.startswith("v_startup")]
    assert not row_terms(pb, "maxFlow_online_shutdown_linear")


def test_input_side_reduction_lets_a_unit_start_at_min_load(tmp_path_factory) -> None:
    """coal_chp (indirect, min_load_efficiency: efficiency 0.9 at full, 0.6 at min load 0.3) with a ramp on its
    fuel input: maxInputFlow_online_linear rows on the fuel arc (no reserve needed) with startup coefficient
    input_cap · (1 − SU_in), SU_in = x + ½·0.12, x = the fuel drawn at min load per unit of input limit (> min_load
    because of the min-load section).  A forced start (west 300 MW from t0011, coal_chp the only unit) is
    feasible and the unit can run at min load in its startup step."""
    vals = (_uc(CHP, 0.3) + _ramp(0.002, cls="unit__inputNode", rel=[CHP, COAL])
            + [["unit", CHP, "conversion_method", b64("min_load_efficiency", "str")],
               ["unit", CHP, "efficiency_at_min_load", b64(0.6, "float")],
               inactive("constraint", "coal_chp_fix"),
               ["node", "heat", "inflow", b64(0.0, "float")]]
            + _demand({i: 0.0 for i in range(1, 11)}, 300.0))
    step = _last(_solve(tmp_path_factory, "su_chp", vals, chain=("init", "west", "coal_chp", "heat")))
    fd = step.flex_data
    slope = float(utf8(fd.p_slope.frame).filter(pl.col("p") == CHP)["value"][0])
    section = float(utf8(fd.p_section.frame).filter(pl.col("p") == CHP)["value"][0])
    assert section > 0
    x = (slope * 0.3 + section) / (slope * 1.0 + section)
    su_in = min(1.0, x + 0.5 * 0.002 * 60.0)
    cap = float(utf8(fd.p_indirect_input_cap.frame).filter((pl.col("p") == CHP) & (pl.col("source") == COAL))
                ["value"][0])
    rows = row_terms(build(fd), "maxInputFlow_online_linear", f"{CHP},{COAL},{CHP},")
    assert rows
    for row, terms in rows.items():
        d, t = step_of(row)
        assert coef(terms, f"v_startup_linear[{CHP},{d},{t}]") == pytest.approx(cap * (1.0 - su_in)), row
    assert row_terms(build(fd), "maxInputFlow_online_shutdown_linear", f"{CHP},{COAL},{CHP},")
    up = utf8(step.solution.value("vq_state_up")).filter(pl.col("n") == "west")["value"]
    assert float(up.abs().max()) < 1e-6
    assert max(_vals(step, "v_startup_linear", CHP).values()) > 0.1
    # min load in a startup step: the fuel for 0.3 units of output fits under the reduced input cap
    assert x * cap < su_in * cap + 1e-12 and x > 0.3


def test_reduction_not_across_representative_blocks(tmp_path_factory) -> None:
    """With representative blocks t0001–24 and t0025–48 (adjacent on the timeline) the step before a block start
    has no successor: no shutdown row at t0024 (or t0048)."""
    rpw = {"type": "map", "index_type": "str", "index_name": "base_period", "rank": 1,
           "data": [["t0001", {"type": "map", "index_type": "str", "index_name": "representative_period",
                               "rank": 1, "data": [["t0001", 0.5], ["t0025", 0.5]]}]]}
    pm = {"index_type": "str", "index_name": "time", "data": [["t0001", 24.0], ["t0025", 24.0]]}
    step = _last(_solve(tmp_path_factory, "su_rp", _uc() + _ramp() + [
        ["timeset", "rp2", "timeline", b64("y2020", "str")],
        ["timeset", "rp2", "timeset_duration", b64(pm, "map")],
        ["timeset", "rp2", "representative_period_weights", b64(rpw, "map")],
        ["solve", "y2020_2day_dispatch", "period_timeset",
         b64({"index_type": "str", "index_name": "period", "data": [["p2020", "rp2"]]}, "map")]],
        entities=[["timeset", "rp2", None]]))
    have = {step_of(r) for r in row_terms(build(step.flex_data), "maxFlow_online_shutdown_linear", ARC)}
    assert ("p2020", "t0024") not in have and ("p2020", "t0048") not in have
    assert ("p2020", "t0023") in have and ("p2020", "t0025") in have


# ---------------------------------------------------------------------------
# min_load / availability shapes: constant vs equivalent maps give the same rows (CLAUDE.md shape rule), the online
# capacity rows, the ramp rows and online_change_linear


#: The shapes ``(min_load, availability)`` of the units su_const, su_time, su_period and su_avail of one model.
SHAPES = {"_const": ("constant", "constant"), "_time": ("time", "constant"), "_period": ("period", "constant"),
          "_avail": ("constant", "time")}
#: Per solve kind the shapes of su_const in a model of its own: no other unit has either parameter there.
ALONE = {"single": ("period", "time"), "rolling": ("time", "period"), "stochastic": ("time", "period")}
#: 36 h every 24 h: two rolls, the first with a look-ahead.
TWO_ROLLS = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
             ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(36.0, "float")],
             ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(24.0, "float")]]


def _shaped(kind: str, period: str, value: float) -> list:
    if kind == "constant":
        return b64(value, "float")
    if kind == "time":
        return b64_map({f"t{i:04d}": value for i in range(1, 49)}, "time")
    return b64_map({period: value})


def _shape_units(tmp_path_factory, solve_kind: str, shapes: dict[str, tuple[str, str]]) -> list:
    """The solves of a model with a unit like coal_plant for each of *shapes*: linear online variables, a ramp limit,
    min_load 0.3 and availability 0.9 in those shapes."""
    stochastic = solve_kind == "stochastic"
    chain = ("base", "init", "system", "2day") if stochastic else ("init", "west", "coal")
    period, node = ("period1", "demand_node") if stochastic else ("p2020", "west")
    # In rolls no demand: no unit runs, so what a roll takes from the one before is the same for all of them.
    entities, values = [], [*TWO_ROLLS, *_demand({})] if solve_kind == "rolling" else []
    for x, (min_load, availability) in shapes.items():
        unit = f"su{x}"
        entities += [["unit", unit, None], ["unit__inputNode", [unit, "coal_market"], None],
                     ["unit__outputNode", [unit, node], None]]
        values = [*values, ["unit", unit, "efficiency", b64(0.4, "float")], ["unit", unit, "existing", b64(500.0, "float")],
                  ["unit", unit, "startup_method", b64("linear", "str")],
                  ["unit", unit, "min_load", _shaped(min_load, period, ML)],
                  ["unit", unit, "availability", _shaped(availability, period, 0.9)], *_ramp(rel=[unit, node])]
    steps = _solve(tmp_path_factory, f"shp_{solve_kind}_{len(shapes)}", values, chain=chain, entities=entities,
                   fixture_json=FLEXTOOL_ROOT / "tests" / "fixtures" / "stochastics.json" if stochastic else None)
    return list(steps.values())


@pytest.mark.parametrize("solve_kind", ["single", "rolling", "stochastic"])
def test_min_load_and_availability_shapes_same_lp(tmp_path_factory, solve_kind) -> None:
    """Every row, column, cost and bound of the units is the same whatever the shapes; for su_const also in a model where a
    map is the only shape of each parameter."""
    steps = _shape_units(tmp_path_factory, solve_kind, SHAPES)
    alone = _shape_units(tmp_path_factory, solve_kind, {"_const": ALONE[solve_kind]})
    assert len(steps) == len(alone) == (2 if solve_kind == "rolling" else 1)
    for step, own in zip(steps, alone):
        model = lp_by_name(step)
        for x in SHAPES:
            if x != "_const":
                assert_same_part(model, "_const", x)
        columns, _, rows = part = part_of_lp(model, "_const")
        assert part == part_of_lp(own, "_const")
        families = {row.partition("[")[0] for row in rows}
        assert {"maxFlow_online_linear", "maxFlow_online_shutdown_linear", "ramp_sink_up_constraint",
                "ramp_sink_down_constraint", "online_change_linear"} <= families, families
        online = [row for row in rows if row.startswith("maxFlow_online_linear[")]
        # The start-ups are in the online rows; availability 0.9 is in the maxFlow bounds (0.9 · existing_count).
        assert any(c.startswith("v_startup_linear") and any(r.startswith("maxFlow_online_linear") for r in terms)
                   for c, terms in columns.items())
        assert [upper for row, (_, upper) in rows.items() if row.startswith("maxFlow[")] == pytest.approx([0.9] * len(online))


# ---------------------------------------------------------------------------
# input-arc online limit at the output of the units available


def _chp_mle(avail: float, *, ramp: bool, extra=None) -> list:
    vals = (_uc(CHP, 0.3)
            + [["unit", CHP, "conversion_method", b64("min_load_efficiency", "str")],
               ["unit", CHP, "efficiency_at_min_load", b64(0.6, "float")],
               ["unit", CHP, "availability", b64(avail, "float")],
               inactive("constraint", "coal_chp_fix"),
               ["node", "heat", "inflow", b64(0.0, "float")],
               ["node", "west", "inflow", b64_map({f"t{i:04d}": -3000.0 for i in range(1, 49)}, "time")]])
    if ramp:
        vals += _ramp(0.005, cls="unit__inputNode", rel=[CHP, COAL])
    return vals + (extra or [])


def _x(fd, y: float) -> float:
    """Fuel at output level y per unit of full-load fuel, x(y) = (slope·y + section)/(slope + section)."""
    slope = float(utf8(fd.p_slope.frame).filter(pl.col("p") == CHP)["value"][0])
    section = float(utf8(fd.p_section.frame).filter(pl.col("p") == CHP)["value"][0])
    return (slope * y + section) / (slope + section)


@pytest.fixture(scope="module")
def chp_without_ramp(tmp_path_factory):
    """coal_chp of :func:`_chp_mle` with availability 0.8, no ramp limit and no reserve."""
    return _last(_solve(tmp_path_factory, "av_noramp", _chp_mle(0.8, ramp=False),
                        chain=("init", "west", "coal_chp", "heat")))


def test_input_limit_keeps_derated_full_output(tmp_path_factory, chp_without_ramp) -> None:
    """coal_chp (min_load_efficiency, availability 0.8, demand far above capacity, online all the time): the
    output reaches the derated capacity, 0.8 × capacity, with or without the ramp limit (#102).  The fuel arc's
    online coefficient (maxInputFlow_online, ramp-limited case) is input_cap (a unit online draws up to its
    full-load fuel, no availability factor), its startup coefficient input_cap · (1 − SU_in); the built-capacity
    bound on the fuel (maxFlow's M, a v_flow bound without investment) keeps input_cap · x(0.8), the fuel of the
    derated output with the section of every unit online.  Before: input_cap · x(0.8) · v_online in the online row
    too."""
    no_ramp = chp_without_ramp
    with_ramp = _last(_solve(tmp_path_factory, "av_ramp", _chp_mle(0.8, ramp=True),
                             chain=("init", "west", "coal_chp", "heat")))
    f0 = _vals(no_ramp, "v_flow", CHP, {"sink": "west"})
    f1 = _vals(with_ramp, "v_flow", CHP, {"sink": "west"})
    cap_units = 1000.0 / unitsize(no_ramp, CHP)  # coal_chp existing 1000 MW (module docstring)
    for k in f0:
        assert f0[k] == pytest.approx(0.8 * cap_units, rel=1e-6), k
        assert f1[k] == pytest.approx(f0[k], abs=1e-6), k
    fd = with_ramp.flex_data
    cap = float(utf8(fd.p_indirect_input_cap.frame).filter((pl.col("p") == CHP) & (pl.col("source") == COAL))
                ["value"][0])
    rows = row_terms(build(fd), "maxInputFlow_online_linear", f"{CHP},{COAL},{CHP},")
    assert rows
    su_in = min(1.0, _x(fd, 0.3) + 0.5 * 0.005 * 60.0)
    assert su_in < 1.0
    for row, terms in rows.items():
        d, t = step_of(row)
        assert coef(terms, f"v_online_linear[{CHP},{d},{t}]") == pytest.approx(-cap), row
        assert coef(terms, "v_startup_linear") == pytest.approx(cap * (1.0 - su_in)), row
    on = _vals(with_ramp, "v_online_linear", CHP)
    assert min(on.values()) >= 0.8 * cap_units - 1e-6


def test_consume_more_row_at_derated_full_output(tmp_path_factory, chp_without_ramp) -> None:
    """c13's "consume more" row (maxInputFlow_online on a fuel arc with downward reserve at coal_market) uses the
    same limit: fuel + reserve ≤ input_cap · online, the full-load fuel of the units online, so holding the reserve
    row does not lower the output below the unit's output without the reserve."""
    grp = ["rf", "down", "fuel"]
    ents = [["reserve", "rf", None], ["reserve__upDown__group", grp, None],
            ["reserve__upDown__unit__node", ["rf", "down", CHP, COAL], None]]
    res = [["reserve__upDown__group", grp, "reserve_method", b64("timeseries_only", "str")],
           ["reserve__upDown__group", grp, "reservation", b64(1.0, "float")],
           ["reserve__upDown__group", grp, "penalty_reserve", b64(1.0, "float")],
           ["reserve__upDown__unit__node", ["rf", "down", CHP, COAL], "max_share", b64(1.0, "float")],
           ["reserve__upDown__unit__node", ["rf", "down", CHP, COAL], "reliability", b64(1.0, "float")]]
    step = _last(_solve(tmp_path_factory, "av_res", _chp_mle(0.8, ramp=False, extra=res),
                        chain=("init", "west", "coal_chp", "heat"), entities=ents))
    fd = step.flex_data
    cap = float(utf8(fd.p_indirect_input_cap.frame).filter((pl.col("p") == CHP) & (pl.col("source") == COAL))
                ["value"][0])
    rows = row_terms(build(fd), "maxInputFlow_online_linear", f"{CHP},{COAL},{CHP},")
    assert rows
    for row, terms in rows.items():
        d, t = step_of(row)
        assert coef(terms, f"v_online_linear[{CHP},{d},{t}]") == pytest.approx(-cap), row
    f = _vals(step, "v_flow", CHP, {"sink": "west"})
    f0 = _vals(chp_without_ramp, "v_flow", CHP, {"sink": "west"})
    for k in f0:
        assert f[k] == pytest.approx(f0[k], abs=1e-6), k
