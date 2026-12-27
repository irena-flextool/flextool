"""Compliance fees on user constraints (priced limits): ``constraint.fee_above`` / ``fee_below``.

The system: a node with a demand of 300 MW in every hour; ``clean`` 1000 MW at 1 CUR/MWh; ``coal`` 500 MW, efficiency
0.4, coal 20 CUR/MWh → 50 CUR/MWh of electricity; ``floor``: greater_than, per time step, coefficient 1 on coal's
output, constant 150 MW.  Without the floor coal does not run.  The hard floor runs coal at 150 MW, each MWh replacing a
clean MWh: 49 CUR/MWh more, 7350 CUR per hour.  The cases, expected values by hand from these numbers:

1. fee_below 20 < 49: coal 0 MW, the deviation 150 MW in every step: 20·150 = 3000 CUR per hour.
2. fee_below 60 > 49: coal 150 MW (complies), deviation 0: 7350.
3. ladder tier1 (price 10, quantity 100), tier2 (60, inf): tier1 is cheaper than compliance, tier2 is not → coal
   50 MW, tier1 100, tier2 0: 49·50 + 10·100 = 3450.  The ladder with tier1 only (beyond 100 MW the floor stays hard)
   gives the same.
4. The free side (less_than 150 with fee_below 5): coal 0 MW, deviation below 150: 750; with fee_below 60 the row is in
   effect an equality: coal 150 MW, 7350.  A ladder whose first tier has price inf allows no deviation below, so it is an
   equality too, as a finite ladder bounds the free side; a constant inf is no fee: coal 0 MW, 0.
5. The floor as period_total (150·8760 MWh per year, greater_than) with fee_below 20: the annualised shortfall
   150·8760 MWh at 20 CUR/MWh is a year's fee of 26.28 M CUR, 3000 per hour.
6. ``cap_floor``: coal's capacity (500 MW, no investment: a constant in this solve) ≥ 600 MW, a row per period of
   capacity terms only.  It cannot hold; with fee_below 20 the shortfall of 100 MW is a year's fee of 2000 CUR.  Beside a
   per-step floor whose fee is 25 and 20 in turn (coal 0 MW): that a fee varies in time does not stop a constant fee on
   another constraint's period row.

The cases stand side by side in one model (:data:`CASES`, each a system of its own), one 48 h dispatch solve of
``tests.json``.  A negative fee, a decreasing ladder and a tier quantity ≤ 0 stop the run.  The shapes of a fee, in a
single, a rolling and a stochastic solve: ``test_fee_shapes.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import b64_map, named_apart
from tests.engine._lp_rows import lp_by_name
from tests.engine._unit_db import RunCache, b64, flow, utf8, write_run_outputs
from tests.model.test_fee_shapes import SHORT

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SOLVE = "y2020_2day_dispatch"
T48 = [f"t{i:04d}" for i in range(1, 49)]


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


# ---------------------------------------------------------------------------
# The cases

_ENTITIES = [["node", "elec", None], ["unit", "coal", None], ["unit__inputNode", ["coal", "coal_market"], None],
             ["unit__outputNode", ["coal", "elec"], None], ["unit", "clean", None],
             ["unit__outputNode", ["clean", "elec"], None], ["constraint", "floor", None],
             ["constraint", "cap_floor", None]]
_SYSTEM = [["node", "elec", "node_type", b64("balance")], ["node", "elec", "inflow", b64(-300.0)],
           ["unit", "coal", "existing", b64(500.0)], ["unit", "coal", "efficiency", b64(0.4)],
           ["unit", "clean", "existing", b64(1000.0)],
           ["unit__outputNode", ["clean", "elec"], "other_operational_cost", b64(1.0)]]


def _floor(*fee, sense: str = "greater_than", constant: float = 150.0, **more) -> list:
    return [["unit__outputNode", ["coal", "elec"], "constraint_flow_coeff", b64_map({"floor": 1.0}, "constraint")],
            ["constraint", "floor", "sense", b64(sense)], ["constraint", "floor", "constant", b64(constant)],
            *(["constraint", "floor", name, b64(value)] for name, value in more.items()),
            *(["constraint", "floor", "fee_below", value] for value in fee)]


def _cap_floor(*fee, sense: str = "greater_than", constant: float = 600.0) -> list:
    return [["unit", "coal", "constraint_capacity_coeff", b64_map({"cap_floor": 1.0}, "constraint")],
            ["constraint", "cap_floor", "sense", b64(sense)], ["constraint", "cap_floor", "constant", b64(constant)],
            *(["constraint", "cap_floor", "fee_below", value] for value in fee)]


_VARYING = b64_map({t: 20.0 if i % 2 else 25.0 for i, t in enumerate(T48)}, "time")
#: A year's fee of 2000 CUR per hour of it.
_CAP_FEE = 2000.0 / 8760.0
#: case -> (values, coal's MW, {tier: MW below the floor}, CUR per hour above the 300 of the clean unit)
CASES: dict[str, tuple[list, float, dict[str, float], float]] = {
    "free": ([], 0.0, {}, 0.0), "hard": (_floor(), 150.0, {}, 7350.0),
    "fee_20": (_floor(b64(20.0)), 0.0, {"1": 150.0}, 3000.0),
    "fee_60": (_floor(b64(60.0)), 150.0, {"1": 0.0}, 7350.0),
    "two_tiers": (_floor(ladder([("tier1", 10.0, 100.0), ("tier2", 60.0, None)])), 50.0, {"tier1": 100.0, "tier2": 0.0},
                  3450.0),
    "finite_last_tier": (_floor(ladder([("tier1", 10.0, 100.0)])), 50.0, {"tier1": 100.0}, 3450.0),
    "free_side_5": (_floor(b64(5.0), sense="less_than"), 0.0, {"1": 150.0}, 750.0),
    "free_side_60": (_floor(b64(60.0), sense="less_than"), 150.0, {"1": 0.0}, 7350.0),
    "free_side_closed": (_floor(ladder([("t1", float("inf"), None)]), sense="less_than"), 150.0, {"t1": 0.0}, 7350.0),
    "free_side_inf": (_floor(b64(float("inf")), sense="less_than"), 0.0, {}, 0.0),
    "period_total": (_floor(b64(20.0), constant=150.0 * 8760.0, constraint_period_method="period_total"), 0.0, {}, 3000.0),
    "cap_and_varying": (_cap_floor(b64(20.0)) + _floor(_VARYING), 0.0, {"1": 150.0}, 22.5 * 150.0 + _CAP_FEE),
}


def _run(tmp_path_factory, name: str, cases: dict[str, list], extra: tuple = ()) -> tuple[dict, Path]:
    """``(steps, parquet results)`` of the systems *cases* ``{name: values}`` side by side."""
    entities, values = [], list(extra)
    for case, own in cases.items():
        rows = named_apart(f"_{case}", _ENTITIES, _SYSTEM + own)
        entities += rows[0]
        values += rows[1]
    steps, folder, scenario = _RUNS.get(tmp_path_factory, alt=f"uc_{name}", values=values, entities=entities,
                                        base_chain=["init", "coal"], results=True)
    return steps, write_run_outputs(steps, folder, scenario, tmp_path_factory.mktemp(f"uc_{name}_out"))


@pytest.fixture(scope="module")
def fees(tmp_path_factory) -> tuple:
    """``(the solved step, its parquet results)`` of :data:`CASES`."""
    steps, folder = _run(tmp_path_factory, "cases", {case: spec[0] for case, spec in CASES.items()})
    (step,) = steps.values()
    return step, folder


def _deviations(step, var: str, constraint: str) -> dict[str, list[float]]:
    """``{tier: MW per step, or MWh / MW per period}`` of *var*."""
    frame = utf8(step.solution.value(var)).filter(pl.col("cn") == constraint)
    return {tier: rows.sort(*(c for c in ("d", "t") if c in rows.columns))["value"].to_list()
            for (tier,), rows in frame.group_by("tier")}


@pytest.mark.parametrize("case", list(CASES))
def test_the_cheaper_of_the_fee_and_compliance(fees, case) -> None:
    step, _results = fees
    _values, coal, below, _cost = CASES[case]
    assert flow(step, f"coal_{case}", "coal_market", f"elec_{case}").to_list() == pytest.approx([coal] * 48, abs=1e-6)
    assert _deviations(step, "vq_constraint_below", f"floor_{case}") == {
        tier: pytest.approx([mw] * 48, abs=1e-6) for tier, mw in below.items()}


def test_the_objective_is_the_sum_of_the_cases(fees) -> None:
    """The 48 h stand for a year; the clean unit's cost, 1 CUR/MWh for 1000 MW in units of flow, gives the weight of a
    step."""
    step, _results = fees
    cost = lp_by_name(step.flex_data)[1]["v_flow[clean_free,clean_free,elec_free,p2020,t0001]"][2]
    assert step.solution.obj / (48.0 * cost / 1000.0) == pytest.approx(sum(300.0 + spec[3] for spec in CASES.values()),
                                                                       rel=1e-9)


def test_rows_of_a_fee_over_a_period(fees) -> None:
    step, _results = fees
    assert _deviations(step, "vq_constraint_below_period_total", "floor_period_total") == {
        "1": pytest.approx([150.0 * 8760.0], rel=1e-9)}
    assert _deviations(step, "vq_constraint_below_period", "cap_floor_cap_and_varying") == {
        "1": pytest.approx([100.0], abs=1e-6)}


def test_a_fee_on_the_free_side_makes_an_equality(fees) -> None:
    rows = lp_by_name(fees[0].flex_data)[0]
    for case, families in (("free_side_5", {"process_constraint_less_than_with_fee_below"}),
                           ("free_side_inf", {"process_constraint_less_than"})):
        assert {row.split("[", 1)[0] for row in rows if f"[floor_{case}," in row} == families, case


# ---------------------------------------------------------------------------
# Checks


@pytest.mark.parametrize("value, words", [
    (b64(-1.0), "must be 0 or more"),
    (ladder([("a", 30.0, 10.0), ("b", 20.0, None)]), "must not decrease"),
    (ladder([("a", 30.0, -5.0)]), "quantity must be above 0"),
    (b64({"index_type": "str", "index_name": "time", "data": [[t, float("inf") if t == "t0002" else 20.0]
                                                             for t in T48]}, "map"), "must not contain inf"),
])
def test_bad_fee_is_an_error(tmp_path_factory, value, words) -> None:
    with pytest.raises(FlexToolConfigError, match=words):
        _RUNS.get(tmp_path_factory, alt=f"fee_bad_{abs(hash(json.dumps(value))) % 10**6}",
                  values=[["constraint", "coal_plant_floor", "fee_below", value]],
                  base_chain=["init", "west", "coal", "wind", "must_run_system", "must_run_constraint_one"])


@pytest.mark.parametrize("rolls, finite_until", [(True, "t0012"), (False, "t0000")], ids=["whole_rolls", "whole_solve"])
def test_a_time_series_of_fees_has_no_inf_in_any_solve(tmp_path_factory, rolls, finite_until) -> None:
    """``docs/compliance_fees.md``: a time map must not contain inf.  The data that a single solve refuses are refused in rolls
    too: 20 in t0001-t0012 and inf after, in rolls of 12 h, each of which has the one or the other; and a series of inf
    alone is not the constant inf, which is no fee."""
    series = b64_map({t: 20.0 if t <= finite_until else float("inf") for t in T48}, "time")
    rolling = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_horizon", b64(12.0)],
               ["solve", SOLVE, "rolling_solve_jump", b64(12.0)]]
    with pytest.raises(FlexToolConfigError, match=r"must not contain inf \(floor\)"):
        _RUNS.get(tmp_path_factory, alt=f"uc_series_inf_{rolls}", entities=_ENTITIES, base_chain=["init", "coal"],
                  values=_SYSTEM + _floor(series) + (rolling if rolls else []))


def test_a_fee_of_inf_for_a_period_is_no_fee_beside_a_time_series(tmp_path_factory) -> None:
    """Two periods of 12 h.  ``late`` has the fee inf in p2020 and 20 in p2025: in p2020 its floor is hard, so coal runs at
    150 MW, in p2025 the fee is cheaper than the 49 CUR/MWh of coal.  ``varying`` pays its fee (25 and 20 in turn) in both."""
    steps, _results = _run(tmp_path_factory, "late_fee", {
        "late": _floor(b64_map({"p2020": float("inf"), "p2025": 20.0})), "varying": _floor(_VARYING)}, tuple(SHORT))
    (step,) = steps.values()
    for case, coal, below in (("late", [150.0] * 12 + [0.0] * 12, {"p2025"}), ("varying", [0.0] * 24, {"p2020", "p2025"})):
        assert flow(step, f"coal_{case}", "coal_market", f"elec_{case}").to_list() == pytest.approx(coal, abs=1e-6), case
        rows = utf8(step.solution.value("vq_constraint_below")).filter(pl.col("cn") == f"floor_{case}")
        assert {(d, t): mw for d, t, mw in rows.select("d", "t", "value").iter_rows()} == {
            (d, t): pytest.approx(150.0, abs=1e-6) for d in below for t in T48[:12]}, case


@pytest.mark.parametrize("values", [_cap_floor(), _cap_floor(b64(20.0), sense="less_than", constant=400.0)],
                         ids=["no_fee", "fee_on_the_free_side"])
def test_constants_that_break_the_hard_side_cannot_hold(tmp_path_factory, values) -> None:
    """500 ≥ 600 without a fee; and 500 ≤ 400, whose hard side is above: a fee_below prices only the free side, so the row
    still cannot hold.  The readable error, not an infeasible solve."""
    with pytest.raises(FlexToolConfigError, match="cannot hold"):
        _RUNS.get(tmp_path_factory, alt="uc_cannot_hold", values=_SYSTEM + values, entities=_ENTITIES,
                  base_chain=["init", "coal"])


# ---------------------------------------------------------------------------
# Results


def _columns(frame: pl.DataFrame, constraint: str) -> dict[str, list[float]]:
    """``{measure: values}`` of the fee table's columns of *constraint* (their names hold constraint, side, tier and
    measure)."""
    return {measure: frame[col].to_list() for col in frame.columns for measure in ("deviation", "cost")
            if f"'{constraint}'" in col and f"'{measure}'" in col}


def _line(frame: pl.DataFrame, name: str) -> list[float]:
    (column,) = [c for c in frame.columns if f"'{name}'" in c]
    return frame[column].to_list()


def test_fee_results_and_cost_lines(fees) -> None:
    """Case 1 in the results: deviation 150 MW below in each of the 48 one-hour steps (weight 1), its cost
    20·150 = 3000 CUR per step.  The cost line ``user constraint fee`` is the sum of the per-step fees: 3000 (fee_20),
    1000 from each ladder's tier1, 750 (free_side_5), and 3750 or 3000 of the varying fee."""
    _step, pq = fees
    dt = pl.read_parquet(pq / "constraint_fee_dt_cstp.parquet")
    assert _columns(dt, "floor_fee_20") == {"deviation": pytest.approx([150.0] * 48, abs=1e-6),
                                            "cost": pytest.approx([3000.0] * 48, rel=1e-7)}
    per_step = [3000.0 + 2.0 * 1000.0 + 750.0 + 150.0 * (20.0 if i % 2 else 25.0) for i in range(48)]
    assert _line(pl.read_parquet(pq / "costs_dt_p.parquet"), "user constraint fee") == pytest.approx(per_step, rel=1e-7)


def test_period_fee_results(fees) -> None:
    """Cases 5 and 6 in the results: a year's fee of 26.28 M CUR for the annual shortfall of 150·8760 MWh, and 2000 CUR for
    100 MW, in ``constraint_fee_d_cstp``; together the period line ``user constraint period fee`` of the annualised
    costs.  The table has the fees per step for a year too: case 1 is the same shortfall of 150·8760 MWh."""
    _step, pq = fees
    d = pl.read_parquet(pq / "constraint_fee_d_cstp.parquet")
    year = 150.0 * 8760.0
    for case in ("period_total", "fee_20"):
        assert _columns(d, f"floor_{case}") == {"deviation": pytest.approx([year], rel=1e-9),
                                                "cost": pytest.approx([20.0 * year], rel=1e-9)}, case
    assert _columns(d, "cap_floor_cap_and_varying") == {"deviation": pytest.approx([100.0], abs=1e-6),
                                                        "cost": pytest.approx([2000.0], rel=1e-7)}
    annual = pl.read_parquet(pq / "annualized_costs_d_p.parquet")
    assert _line(annual, "user constraint period fee") == pytest.approx([(20.0 * year + 2000.0) / 1e6], rel=1e-9)


def test_a_run_without_a_fee_has_no_fee_table_and_no_line(tmp_path_factory) -> None:
    _steps, pq = _run(tmp_path_factory, "hard", {"hard": CASES["hard"][0]})
    assert not list(pq.glob("constraint_fee_*"))
    assert not [c for c in pl.read_parquet(pq / "costs_dt_p.parquet").columns if "user constraint fee" in c]


def test_row_of_constants_in_rolls_pays_one_year(tmp_path_factory) -> None:
    """Case 6 in a rolling solve (24 h horizon, 12 h jump, 48 h): each roll realizes 12 h, a quarter of the period, and
    reports a quarter of the year's fee; the four add up to one year, 100 MW and 2000 CUR (before, each roll charged the
    whole year).  In its objective a roll pays for its window, 24 h of the 48 and the last one 12: 20 CUR per MW and year
    are 10 and 5.  No fee varies in time here, unlike in the model of :data:`CASES`: such a fee has no time steps."""
    steps, pq = _run(tmp_path_factory, "rolls", {"cap": _cap_floor(b64(20.0))}, (
        ["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_horizon", b64(24.0)],
        ["solve", SOLVE, "rolling_solve_jump", b64(12.0)]))
    assert [lp_by_name(step.flex_data)[1]["vq_constraint_below_period[cap_floor_cap,1,p2020]"][2] for step in steps.values()] == (
        pytest.approx([10.0, 10.0, 10.0, 5.0], rel=1e-9))
    assert _columns(pl.read_parquet(pq / "constraint_fee_d_cstp.parquet"), "cap_floor_cap") == {
        "deviation": pytest.approx([100.0], abs=1e-6), "cost": pytest.approx([2000.0], rel=1e-7)}
