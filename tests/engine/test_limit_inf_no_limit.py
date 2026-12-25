"""``inf`` in a limit is "no limit" for that period: the row is not built.

A period-map (or constant) limit whose value is ``inf`` (``-inf`` for a lower limit) in a period has no row for that
(entity, period); before, ``co2_max_period = inf`` was a free row (−inf, inf), a margin of ``-inf`` a free row, and
a huge finite stand-in such as 1e18 reached the LP as a right-hand side.  The criterion, in single, rolling and
stochastic solves:

    LP(limits = inf at X)  =  LP(limits = V at X)  −  the rows of their families at X  (− their slack columns)

with V finite values that do not bind, so both runs have the same solution and the later rolls of a rolling solve
are built from the same history.  A pair of runs holds every limit that can stand in one model; each family must have
its rows at X in the run with V (else the comparison says nothing about it).  For a lower limit whose 0 already sets no
floor (``inertia_limit``, ``invest_min_period``, ``cumulative_min_capacity``), ``-inf`` is the same as 0: no row differs.

The other side: the opposite infinity (``-inf`` on an upper limit, ``inf`` on a lower one) is refused, and a finite
value of at least 1e15 is kept but warned about once per parameter and entity.

Expected outcomes are written by hand (the rows that must be gone, the bounds of an unlimited investment), never
taken from the new code's output.  Fixtures: ``tests.json`` and ``stochastics.json`` plus an override alternative,
built from JSON.
"""
from __future__ import annotations

import math

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._lp_rows import lp_by_name
from tests.engine._unit_db import FLEXTOOL_ROOT, PLANT, TIMESTEPS, RunCache, b64, unitsize

pytestmark = pytest.mark.solver

INF = float("inf")
STOCH_JSON = FLEXTOOL_ROOT / "tests" / "fixtures" / "stochastics.json"

SOLVE = "y2020_2day_dispatch"
PLANT_CHAIN = ["init", "west", "coal"]
CO2_CHAIN = PLANT_CHAIN + ["co2_limit"]
# Four 5-year periods p2020..p2035 in one solve, all investment periods (y2020_2035_5week).
MULTI_YEAR_CHAIN = ["init", "west", "coal", "coal_invest", "wind", "wind_invest", "5weeks",
                    "invest_solveSequence_5weeks", "invest_allYears_5weeks", "co2_limit"]
INVEST_SOLVE = "y2020_2035_5week"
YEARS = ["p2020", "p2025", "p2030", "p2035"]
FLOW_GROUP = "coal_fuel"
FLOW_ENTITIES = [["flowGroup", FLOW_GROUP, None],
                 ["flowGroup__unit__node", [FLOW_GROUP, PLANT, "coal_market"], None]]
STOCH_CHAIN = ["base", "init", "system", "2day"]


def pmap(values: dict, index_name: str = "period") -> list:
    return b64({"type": "map", "index_type": "str", "index_name": index_name,
                "data": [[k, v] for k, v in values.items()]}, "map")


def num(v: float) -> list:
    return b64(float(v), "float")


def text(v: str) -> list:
    return b64(v, "str")


TWO_PERIODS = [
    ["solve", SOLVE, "period_timeset", pmap({"p2020": "2day", "p2025": "2day"})],
    ["solve", SOLVE, "realized_periods",
     b64({"value_type": "str", "index_name": "period", "data": ["p2020", "p2025"]}, "array")],
]
ROLLING = TWO_PERIODS + [["solve", SOLVE, "solve_mode", text("rolling_window")],
                         ["solve", SOLVE, "rolling_solve_horizon", num(24.0)],
                         ["solve", SOLVE, "rolling_solve_jump", num(12.0)]]


_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _steps(tmp_path_factory, alt: str, values: list, chain: list[str], *, entities=None, fixture_json=None):
    kwargs = {} if fixture_json is None else {"fixture_json": fixture_json}
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=chain, entities=entities,
                                  **kwargs)
    assert steps and all(st.solution is not None for st in steps.values())
    return steps


def _assert_lp_minus(a_steps: dict, b_steps: dict, rows_gone: tuple[str, ...], cols_gone: tuple[str, ...] = (),
                     *, apart: tuple[str, ...] = ()) -> None:
    """Every step of ``a_steps`` has the LP of the same step of ``b_steps`` without the rows whose name starts with
    one of ``rows_gone`` and the columns whose name starts with one of ``cols_gone``; each of these names has such a
    row (column) in ``b``.  The rows ``apart`` are in both and left to the caller."""
    assert list(a_steps) == list(b_steps)
    seen: set[str] = set()
    for key in a_steps:
        rows_a, cols_a = lp_by_name(a_steps[key].flex_data)
        rows_b, cols_b = lp_by_name(b_steps[key].flex_data)
        seen |= {g for g in rows_gone if any(r.startswith(g) for r in rows_b)}
        seen |= {g for g in cols_gone if any(c.startswith(g) for c in cols_b)}
        for name in apart:
            del rows_a[name], rows_b[name]
        want_cols = {c: v for c, v in cols_b.items() if not c.startswith(cols_gone)}
        want_rows = {r: [lb, ub, {c: v for c, v in coefs.items() if c in want_cols}]
                     for r, (lb, ub, coefs) in rows_b.items() if not r.startswith(rows_gone)}
        assert set(rows_a) == set(want_rows), (key, sorted(set(rows_a) ^ set(want_rows))[:10])
        assert set(cols_a) == set(want_cols), (key, sorted(set(cols_a) ^ set(want_cols))[:10])
        for r, v in want_rows.items():
            assert rows_a[r] == v, (key, r, rows_a[r], v)
        for c, v in want_cols.items():
            assert cols_a[c] == v, (key, c, cols_a[c], v)
    missing = {*rows_gone, *cols_gone} - seen
    assert not missing, f"not in the reference LP, so the test says nothing about them: {sorted(missing)}"


def _instant_time_map(step_value: float, other: float) -> list:
    return b64({"index_type": "str", "index_name": "time",
                "data": [[t, step_value if t == "t0005" else other] for t in TIMESTEPS]}, "map")


# ---------------------------------------------------------------------------
# Dispatch: CO2 cap, flowGroup limits, user constraint, non-synchronous share, inertia

FLOOR = "coal_plant_floor"          # greater_than, Σ flow(coal_plant → west) ≥ 150, in must_run_constraint_one
FLOOR_CHAIN = PLANT_CHAIN + ["must_run_constraint_one"]
DISPATCH_CHAIN = ["init", "west", "coal", "wind", "co2_limit", "inertia", "must_run_constraint_one"]
NON_SYNC = [["group", "electricity", "has_non_synchronous", text("yes")],
            ["unit__outputNode", ["wind_plant", "west"], "is_non_synchronous", text("yes")]]


@pytest.mark.parametrize("rolling", [False, True])
def test_dispatch_limits_without_a_limit_in_one_period(tmp_path_factory, rolling) -> None:
    """Two periods, single and rolling (24 h windows, 12 h jumps): every limit has none in p2020 and keeps its value in
    p2025, max_instant_flow (a time map) has none at t0005.  Gone in the solve and in every roll that has them: the rows
    of p2020 (of t0005 in both periods) and the p2020 slack of the non-synchronous limit.  inertia_limit is -inf against
    0 in p2020: no requirement either way."""
    def values(no_limit: bool) -> list:
        def limit(infinite: float, finite: float) -> list:
            return pmap({"p2020": infinite if no_limit else finite, "p2025": finite})

        return (ROLLING if rolling else TWO_PERIODS) + NON_SYNC + [
            ["group", "co2_limit", "co2_max_period", limit(INF, 1.0e9)],
            ["flowGroup", FLOW_GROUP, "max_cumulative_flow", limit(INF, 1.0e6)],
            ["flowGroup", FLOW_GROUP, "min_cumulative_flow", limit(-INF, -1.0e6)],
            ["flowGroup", FLOW_GROUP, "max_instant_flow", _instant_time_map(INF if no_limit else 1.0e5, 1.0e5)],
            ["constraint", FLOOR, "constant", limit(-INF, -1.0e6)],
            ["group", "electricity", "non_synchronous_limit", limit(INF, 1.0)],
            ["group", "electricity", "inertia_limit", pmap({"p2020": -INF if no_limit else 0.0, "p2025": 200.0})]]

    a, b = (_steps(tmp_path_factory, f"inf_dispatch_{rolling}_{no_limit}", values(no_limit), DISPATCH_CHAIN,
                   entities=FLOW_ENTITIES) for no_limit in (True, False))
    assert len(a) > 2 if rolling else len(a) == 1
    _assert_lp_minus(a, b, (
        "co2_max_period[co2_limit,p2020]", f"maxCumulative_flow_period[{FLOW_GROUP},p2020]",
        f"minCumulative_flow_period[{FLOW_GROUP},p2020]", f"maxInstant_flow[{FLOW_GROUP},p2020,t0005]",
        f"maxInstant_flow[{FLOW_GROUP},p2025,t0005]", f"process_constraint_greater_than[{FLOOR},p2020,",
        "non_sync_constraint[electricity,p2020,"), ("vq_non_synchronous[electricity,p2020,",))


def test_a_constant_without_a_limit_has_no_row(tmp_path_factory) -> None:
    """A constant inf sets no limit in any period: no co2_max_period row (before: a free row), neither the row of the
    solve total nor of the period for max_cumulative_flow, no row of a less_than constraint."""
    a, b = (_steps(tmp_path_factory, f"inf_constant_{no_limit}", [
        ["group", "co2_limit", "co2_max_period", num(INF if no_limit else 1.0e9)],
        ["flowGroup", FLOW_GROUP, "max_cumulative_flow", num(INF if no_limit else 1.0e6)],
        ["constraint", FLOOR, "sense", text("less_than")],
        ["constraint", FLOOR, "constant", num(INF if no_limit else 1.0e6)]], DISPATCH_CHAIN,
        entities=FLOW_ENTITIES) for no_limit in (True, False))
    _assert_lp_minus(a, b, ("co2_max_period[", "maxCumulative_flow_solve[", "maxCumulative_flow_period[",
                            f"process_constraint_less_than[{FLOOR},"))


def test_forecasts_inherit_no_limit(tmp_path_factory) -> None:
    """The stochastic 2-day dispatch: the branch periods inherit the inf of co2_max_period and the -inf of
    min_instant_flow in period1, so no forecast has a cap row or a minimum flow row."""
    entities = [["group", "co2_limit", None], ["group__node", ["co2_limit", "gas_market"], None],
                ["flowGroup", "fg", None], ["flowGroup__unit__node", ["fg", "gas_plant", "demand_node"], None]]
    a, b = (_steps(tmp_path_factory, f"inf_stochastic_{no_limit}", [
        ["commodity", "gas", "co2_content", num(0.2)], ["group", "co2_limit", "co2_method", text("period")],
        ["group", "co2_limit", "co2_max_period", pmap({"period1": INF if no_limit else 1.0e9})],
        ["flowGroup", "fg", "min_instant_flow", pmap({"period1": -INF if no_limit else -1.0e5})]], STOCH_CHAIN,
        entities=entities, fixture_json=STOCH_JSON) for no_limit in (True, False))
    _assert_lp_minus(a, b, ("co2_max_period[", "minInstant_flow["))


@pytest.mark.parametrize(("sense", "value"), [("equal", INF), ("greater_than", INF), ("less_than", -INF)])
def test_constraint_infinite_constant_that_cannot_hold_is_an_error(tmp_path_factory, sense, value) -> None:
    with pytest.raises(FlexToolConfigError, match=rf"constraint '{FLOOR}', parameter 'constant'"):
        _steps(tmp_path_factory, f"inf_cnbad_{sense}_{value > 0}",
               [["constraint", FLOOR, "sense", text(sense)], ["constraint", FLOOR, "constant", num(value)]],
               FLOOR_CHAIN)


# ---------------------------------------------------------------------------
# Investment limits


def _bound_mw(steps: dict, row: str) -> float:
    """The upper bound of coal_plant's row ``row`` in the last solve [MW] (the row is in units)."""
    step = list(steps.values())[-1]
    return lp_by_name(step.flex_data)[0][row][1] * unitsize(step, PLANT)


def test_investment_limits_without_a_limit_in_one_period(tmp_path_factory) -> None:
    """The four-year-period solve investing in p2020 and p2025.  In p2020 no limit on the investment of coal_plant and of
    the group wind_coal and no capacity margin; no CO2 cap in p2025: their rows (and the margin's slack) are gone.
    invest_min_period is -inf against 0 in p2020: no floor either way.

    The bound of coal_plant's p2020 investment reads no limit: existing 500 MW + 1e6
    (max_flow_for_unconstrained_variables), against 500 + 300 MW with the limit 300."""
    def values(no_limit: bool) -> list:
        def limit(infinite: float, finite: float, later: float) -> list:
            return pmap({"p2020": infinite if no_limit else finite, "p2025": later})

        return [["solve", INVEST_SOLVE, "invest_periods",
                 b64({"value_type": "str", "index_name": "period", "data": ["p2020", "p2025"]}, "array")],
                ["unit", PLANT, "invest_method", text("invest_period")],
                ["unit", PLANT, "invest_max_period", limit(INF, 300.0, 300.0)],
                ["unit", PLANT, "invest_min_period", pmap({"p2020": -INF if no_limit else 0.0, "p2025": 100.0,
                                                           "p2030": 100.0, "p2035": 100.0})],
                ["group", "wind_coal", "invest_method", text("invest_period")],
                ["group", "wind_coal", "invest_max_period", limit(INF, 1.0e5, 1.0e5)],
                ["group", "co2_limit", "co2_max_period",
                 pmap({d: INF if no_limit and d == "p2025" else 1.0e9 for d in YEARS})],
                ["group", "capacity_margin", "capacity_margin_absolute", limit(-INF, -1.0e3, 100.0)]]

    a, b = (_steps(tmp_path_factory, f"inf_invest_{no_limit}", values(no_limit),
                   MULTI_YEAR_CHAIN + ["network", "capacity_margin"]) for no_limit in (True, False))
    bound = f"maxInvest_var_bound[{PLANT},p2020]"
    _assert_lp_minus(a, b, (
        f"maxInvest_entity_period_p[{PLANT},p2020]", "maxInvestGroup_entity_period_p[wind_coal,p2020]",
        "co2_max_period[co2_limit,p2025]", "capacityMargin[capacity_margin,p2020,"),
        ("vq_capacity_margin[capacity_margin,p2020]",), apart=(bound,))
    assert _bound_mw(a, bound) == pytest.approx(500.0 + 1.0e6, rel=1e-9)
    assert _bound_mw(b, bound) == pytest.approx(500.0 + 300.0, rel=1e-9)
    rows = lp_by_name(list(a.values())[-1].flex_data)[0]
    assert rows[f"maxInvest_entity_period_p[{PLANT},p2025]"][1] == 300.0


def test_cumulative_limits_without_a_limit_in_one_period(tmp_path_factory) -> None:
    """Four investment periods, cumulative_limits.  cumulative_max_capacity 1e5 MW of coal_plant and of the group
    wind_coal except inf in p2030: no p2030 rows.  wind_plant has no maximum at all (inf) and a minimum of -inf against 0
    in p2020: no floor either way.

    The bounds of coal_plant's p2030 investment and retirement are what may be in service: existing 500 MW + 1e6
    (max_flow_for_unconstrained_variables) without the cap, the cap itself with it."""
    def values(no_limit: bool) -> list:
        cap = pmap({d: INF if no_limit and d == "p2030" else 1.0e5 for d in YEARS})
        return [["unit", PLANT, "invest_method", text("cumulative_limits")],
                ["unit", PLANT, "cumulative_max_capacity", cap],
                ["group", "wind_coal", "invest_method", text("cumulative_limits")],
                ["group", "wind_coal", "cumulative_max_capacity", cap],
                ["unit", "wind_plant", "invest_method", text("cumulative_limits")],
                ["unit", "wind_plant", "cumulative_max_capacity", num(INF)],
                ["unit", "wind_plant", "cumulative_min_capacity", pmap(
                    {"p2020": -INF if no_limit else 0.0, "p2025": 100.0, "p2030": 100.0, "p2035": 100.0})]]

    a, b = (_steps(tmp_path_factory, f"inf_cumulative_{no_limit}", values(no_limit), MULTI_YEAR_CHAIN)
            for no_limit in (True, False))
    bounds = (f"maxInvest_var_bound[{PLANT},p2030]", f"maxDivest_var_bound[{PLANT},p2030]")
    _assert_lp_minus(a, b, (f"maxCumulative_capacity_p[{PLANT},p2030]",
                            "maxInvestGroup_entity_cumulative[wind_coal,p2030]"), apart=bounds)
    for bound in bounds:
        assert _bound_mw(a, bound) == pytest.approx(500.0 + 1.0e6, rel=1e-9), bound
        assert _bound_mw(b, bound) == pytest.approx(1.0e5, rel=1e-9), bound


# ---------------------------------------------------------------------------
# The wrong infinity is refused; a huge finite value is warned about (kept as given)


@pytest.mark.parametrize(("cls", "ent", "param", "value", "chain"), [
    ("group", "co2_limit", "co2_max_period", -INF, CO2_CHAIN),
    ("group", "electricity", "inertia_limit", INF, ["init", "west", "coal", "wind", "inertia"]),
])
def test_opposite_infinity_is_an_error(tmp_path_factory, cls, ent, param, value, chain) -> None:
    with pytest.raises(FlexToolConfigError, match=rf"{cls} '{ent}', parameter '{param}': p2020 \({value:g}\)"):
        _steps(tmp_path_factory, f"inf_bad_{param}", [[cls, ent, param, pmap({"p2020": value})]], chain)


def test_huge_finite_limit_warns_once_and_is_kept(tmp_path_factory, coded_log) -> None:
    """co2_max_period = 1e15 in p2020 of a rolling solve: one warning (not one per roll) naming the group, the
    parameter, the period and the value, suggesting inf; the p2020 cap rows keep a finite upper bound of that size
    (the value is used as given, not dropped)."""
    steps = _steps(tmp_path_factory, "inf_huge",
                   ROLLING + [["group", "co2_limit", "co2_max_period", pmap({"p2020": 1.0e15, "p2025": 1.0e9})]],
                   CO2_CHAIN)
    out = coded_log()
    msg = "Warning: limit has a very large value (numerically unstable) ('group co2_limit, co2_max_period') [W-0514]"
    assert out.count(msg) == 1, out[-2000:]
    assert "W-0514 group co2_limit, co2_max_period: p2020 (1e+15)" in out
    rows, _ = lp_by_name(list(steps.values())[0].flex_data)
    caps = [ub for r, (_lb, ub, _c) in rows.items() if r.startswith("co2_max_period[co2_limit,p2020]")]
    assert caps and all(math.isfinite(ub) and ub > 1.0e14 for ub in caps)


# ---------------------------------------------------------------------------
# A solve step of new_stepduration that mixes inf and finite time steps: the step is inf, warned about once


COARSE = [["solve", SOLVE, "new_stepduration", num(2.0)]]


def _instant_time_map_pair(first: float, second: float, other: float) -> list:
    """A time map: ``first`` at t0005, ``second`` at t0006 (one solve step of new_stepduration 2: t0005), ``other``
    elsewhere."""
    at = {"t0005": first, "t0006": second}
    return b64({"index_type": "str", "index_name": "time",
                "data": [[t, at.get(t, other)] for t in TIMESTEPS]}, "map")


def test_no_limit_keys_are_means() -> None:
    """The mixed-step warning covers MEAN (and SUM) steps, where one infinite time step makes the step infinite;
    every time-series limit is a MEAN."""
    from flextool.engine.input._solve_step_aggregation import NO_LIMIT_SIDE, TIME_AGGREGATION, Agg

    assert {k: TIME_AGGREGATION[k] for k in NO_LIMIT_SIDE} == {k: Agg.MEAN for k in NO_LIMIT_SIDE}


@pytest.mark.parametrize("rolling", [False, True])
def test_instant_flow_inf_mixed_in_solve_step(tmp_path_factory, coded_log, rolling) -> None:
    """new_stepduration 2: max_instant_flow 1e5 MW with inf at t0005 and 1e5 at t0006, so the solve step t0005
    (t0005 + t0006) has the mean (inf + 1e5) / 2 = inf: no maxInstant_flow row at t0005, one warning per run
    naming the flowGroup, the parameter and p2020/t0005.  The reference has 1e5 at t0005 and 2e5 at t0006: the step
    is (1e5 + 2e5) / 2 = 1.5e5 (finite, no warning); every other step is 1e5 in both."""
    extra = COARSE + (ROLLING if rolling else TWO_PERIODS)
    a = _steps(tmp_path_factory, f"inf_mif_mix_{rolling}_a",
               extra + [["flowGroup", FLOW_GROUP, "max_instant_flow", _instant_time_map_pair(INF, 1.0e5, 1.0e5)]],
               PLANT_CHAIN, entities=FLOW_ENTITIES)
    out = coded_log()
    msg = (f"Warning: limit is inf in only part of a new_stepduration step; dropped "
           f"('flowGroup {FLOW_GROUP}, max_instant_flow') [W-0513]")
    assert out.count(msg) == 1, out[-3000:]
    assert f"W-0513 flowGroup {FLOW_GROUP}, max_instant_flow: solve steps p2020/t0005" in out, out[-3000:]
    b = _steps(tmp_path_factory, f"inf_mif_mix_{rolling}_b",
               extra + [["flowGroup", FLOW_GROUP, "max_instant_flow", _instant_time_map_pair(1.0e5, 2.0e5, 1.0e5)]],
               PLANT_CHAIN, entities=FLOW_ENTITIES)
    assert "W-0513" not in coded_log()
    assert len(a) > (2 if rolling else 0)
    gone = (f"maxInstant_flow[{FLOW_GROUP},p2020,t0005]", f"maxInstant_flow[{FLOW_GROUP},p2025,t0005]")
    _assert_lp_minus(a, b, gone)
    step = next(s for s in b.values() if any(r.startswith(gone) for r in lp_by_name(s.flex_data)[0]))
    rows, _ = lp_by_name(step.flex_data)
    assert [ub for r, (_lb, ub, _c) in rows.items() if r.startswith(gone)][0] == 1.5e5
    assert not any(r.startswith(f"maxInstant_flow[{FLOW_GROUP},p2020,t0006]") for r in rows)


def test_instant_flow_inf_and_minus_inf_in_solve_step_is_an_error(tmp_path_factory) -> None:
    """inf at t0005 and -inf at t0006 (one solve step of new_stepduration 2) have no mean: refused."""
    with pytest.raises(FlexToolConfigError, match=rf"flowGroup '{FLOW_GROUP}', parameter 'max_instant_flow': "
                                                  r"p2020/t0005.*combine time steps of inf and -inf"):
        _steps(tmp_path_factory, "inf_mif_mix_both", COARSE + TWO_PERIODS + [
            ["flowGroup", FLOW_GROUP, "max_instant_flow", _instant_time_map_pair(INF, -INF, 1.0e5)]],
               PLANT_CHAIN, entities=FLOW_ENTITIES)
