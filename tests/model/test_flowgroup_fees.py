"""Compliance fees on flow-group limits (priced limits): ``flowGroup.fee_above_max_cumulative_flow``,
``fee_below_min_cumulative_flow``, ``fee_above_max_instant_flow``, ``fee_below_min_instant_flow``.

Model (``test_flowgroup_cumulative_carry._spec``): 1 h steps t01-t04, ``years_represented`` 1, no discounting.
Node ``elec`` has demand 1 MW; ``coal_u`` and ``gas`` are 10 MW each with the costs a case gives (CUR/MWh); flow
group ``fg`` = (coal_u, elec), so its net flow is coal_u's output.  A solve over the 4 h period weighs each MWh of
operating cost by 8760 / 4 = 2190 (the objective / 2190 is the cost of the hours in CUR), also a solve of a chain
that realizes 2 h of the period (the period is the 4 h the run realizes).  A fee is charged on the violation in MWh like an operating cost.  The
single solves stand side by side in one model (:data:`CASES`, each a system of its own); the rolling solve, the chain and the
solve of two periods have one each.  The shapes of a fee: ``test_fee_shapes.py``.  Expected values by hand:

1. Take-or-pay, single solve: ``min_cumulative_flow`` 0.5 MW (2 MWh over 4 h), gas 10, coal 40 (30 dearer).
   fee 20 < 30: coal 0, shortfall 2 MWh (0.5 MW on average), cost 4·10 + 2·20 = 80; settled 2 MWh / 40 CUR, a
   year's 40 · 2190 = 87 600.  fee 50 > 30: coal 2 MWh, cost 2·10 + 2·40 = 100 (the hard limit's).
2. Soft import cap (instant), single solve: ``max_instant_flow`` 0.25 MW, coal 10, gas 40 (coal 30 cheaper).
   fee 20 < 30: coal 1 MW, excess 0.75 MW per step, cost per step 10 + 0.75·20 = 25 (4·25 = 100); fee 35 > 30: coal
   0.25 MW, cost per step 2.5 + 0.75·40 = 32.5 (130).  Time fee {20, 35, 20, 35}: t01 / t03 exceed, t02 / t04 do not:
   2·25 + 2·32.5 = 115; the cost line ``instant flow fee`` 0.75·20 = 15 at t01 and t03.
3. Rolling (jump 1, horizon 2: R0 {t01,t02}, R1 {t02,t03}, R2 {t03,t04}, R3 {t04}), min 0.5 MW, gas 10, coal
   {40, 35, 100, 100}, fee 50.  R0: 1 MWh due (0.5·2); coal at t02 (25 dearer than gas < 50): 10 + 35 = 45.
   R1: due 0.5·(1 + 2) − 0 = 1.5; coal t02 1 (t03's 90 > 50), shortfall 0.5 MWh: 35 + 10 + 25 = 70.  R2: due
   0.5·4 − 1 = 1; coal 90 dearer at t03 / t04: shortfall 1 MWh, 10 + 10 + 50 = 70.  R3: due 2 − 1 = 1, shortfall
   1: 10 + 50 = 60.  Realized coal 1 MWh: the settled shortfall is 2 − 1 = 1 MWh, 50 CUR (the roll slacks sum to
   0.5 + 1 + 1 = 2.5 MWh, 125 CUR).
4. Chain ``s1`` (t01-t02, coal 100) then ``s2`` (t03-t04, coal 20), min 0.5 MW, gas 10, fee 50.  s1: due 1 MWh,
   coal 90 dearer: shortfall 1 MWh, s1 settles pro rata (0.5 MW over its 2 h) 1 MWh / 50 CUR.  s2: due 0.5·4 − 0
   = 2, coal 10 dearer: coal 2 MWh; the period's realized flow 2 MWh meets 0.5·4: the settlement kept is 0.
5. Ladders.  Case 1 with (0, 0.25 MW) + (50, inf): the dead band covers 0.25 MW of average flow (1 MWh), the rest is
   dearer than coal: coal 1 MWh, cost 3·10 + 40 = 70; tier 2 at 20 < 30: coal 0, cost 40 + 0 + 20·1 = 60, settled
   tier 1 1 MWh / 0 and tier 2 1 MWh / 20; the dead band alone (beyond it hard): 70.  Case 2 with (10, 0.5 MW) +
   (40, inf): 0.5 MW above the cap pays 10 < 30, more pays 40 > 30: coal 0.75 MW, per step 7.5 + 0.25·40 + 0.5·10 =
   22.5 (90).
6. A fee on a constant limit prices the period row; the whole-solve row of that side is left out.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.process_outputs.roll_store import StoredRolls
from tests.engine import _solve_copy_models as scm
from tests.engine._lp_rows import lp_by_name, lp_snapshot
from tests.engine._unit_db import b64, write_run_outputs
from tests.engine.test_flowgroup_cumulative_carry import _spec

pmap = scm.pmap
pytestmark = pytest.mark.solver
FACTOR = 2190.0


def ladder(tiers: list[tuple[str, float, "float | None"]]) -> list:
    data = []
    for name, price, qty in tiers:
        leaf = [["price", price]] + ([["quantity", qty]] if qty is not None else [])
        data.append([name, {"type": "map", "index_type": "str", "data": leaf}])
    return b64({"index_type": "str", "index_name": "tier", "data": data}, "map")


def single(spec: dict) -> dict:
    """*spec* (a rolling solve ``st``) as one solve over the whole period."""
    rows = []
    for row in spec["parameter_values"]:
        if row[0] == "solve" and row[2] in ("rolling_solve_jump", "rolling_solve_horizon"):
            continue
        if row[0] == "solve" and row[2] == "solve_mode":
            row = [*row[:3], b64("single_solve", "str"), *row[4:]]
        rows.append(row)
    spec["parameter_values"] = rows
    return spec


def _run(spec: dict, folder) -> list:
    _built, steps = scm.run_spec(spec, folder)
    return list(steps.values())


def _costs(steps, factor: float = FACTOR) -> list[float]:
    return [s.solution.obj / factor for s in steps]


def _flow(step, unit: str = "coal_u", node: str = "elec") -> list[float]:
    """*unit*'s output (10 MW) to *node*, MW per step."""
    frame = step.solution.value("v_flow").with_columns(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink", "t"))
    rows = frame.filter((pl.col("p") == unit) & (pl.col("sink") == node)).sort("t")
    return [round(v * 10.0, 9) for v in rows["value"].to_list()]


def _report(folder, solve: str | None = None) -> pl.DataFrame:
    """The priced-limits report of the run (the union over the solves), or of one solve's parquet."""
    from flextool.engine.output._priced_limits_report import read_priced_limits_parts

    raw = folder / "w" / "output_raw"
    if solve is not None:
        return pl.read_parquet(raw / f"priced_limits__{solve}.parquet")
    return read_priced_limits_parts(StoredRolls(raw))


# ---------------------------------------------------------------------------
# 1, 2, 5, 6. Single solves

TIME_FEE = b64(pmap([("t01", 20.0), ("t02", 35.0), ("t03", 20.0), ("t04", 35.0)], index_name="time"), "map")


def _take_or_pay(fee: list, *more) -> dict:
    return dict(gas=10.0, coal=40.0, limits=[("min_cumulative_flow", b64(0.5)), ("fee_below_min_cumulative_flow", fee), *more])


def _import_cap(fee: list) -> dict:
    return dict(gas=40.0, coal=10.0, limits=[("max_instant_flow", b64(0.25)), ("fee_above_max_instant_flow", fee)])


#: case -> (the system, coal's MWh over the 4 h or its MW in each step, {tier: (MWh of deviation, CUR)} of the period, or
#: the MW above the cap in each step, CUR of the 4 h)
CASES = {
    "pay": (_take_or_pay(b64(20.0)), 0.0, {"1": (2.0, 40.0)}, 80.0),
    "take": (_take_or_pay(b64(50.0)), 2.0, {"1": (0.0, 0.0)}, 100.0),
    "dearer_tier": (_take_or_pay(ladder([("dead", 0.0, 0.25), ("over", 50.0, None)])), 1.0,
                    {"dead": (1.0, 0.0), "over": (0.0, 0.0)}, 70.0),
    "cheaper_tier": (_take_or_pay(ladder([("dead", 0.0, 0.25), ("over", 20.0, None)])), 0.0,
                     {"dead": (1.0, 0.0), "over": (1.0, 20.0)}, 60.0),
    "dead_band_only": (_take_or_pay(ladder([("dead", 0.0, 0.25)])), 1.0, {"dead": (1.0, 0.0)}, 70.0),
    "with_a_maximum": (_take_or_pay(b64(20.0), ("max_cumulative_flow", b64(0.9))), 0.0, {"1": (2.0, 40.0)}, 80.0),
    "import_20": (_import_cap(b64(20.0)), [1.0] * 4, [0.75] * 4, 100.0),
    "import_35": (_import_cap(b64(35.0)), [0.25] * 4, [0.0] * 4, 130.0),
    "import_time_fee": (_import_cap(TIME_FEE), [1.0, 0.25, 1.0, 0.25], [0.75, 0.0, 0.75, 0.0], 115.0),
    "import_ladder": (_import_cap(ladder([("cheap", 10.0, 0.5), ("dear", 40.0, None)])), [0.75] * 4, [0.5] * 4, 90.0),
}
CUMULATIVE = [case for case, spec in CASES.items() if isinstance(spec[2], dict)]
INSTANT = [case for case in CASES if case not in CUMULATIVE]


@pytest.fixture(scope="module")
def fees(tmp_path_factory) -> tuple:
    """``(the solved step, the settled and step rows of the report, the parquet results)`` of :data:`CASES`."""
    folder = tmp_path_factory.mktemp("fg_fees")
    _built, steps = scm.run_spec(single(scm.side_by_side(
        {case: _spec(**spec[0]) for case, spec in CASES.items()}, ("elec", "gas", "coal_u", "fg"))), folder)
    (step,) = steps.values()
    out = folder / "out"
    out.mkdir()
    return step, _report(folder), write_run_outputs(steps, folder / "w", "base", out)


@pytest.mark.parametrize("case", list(CASES))
def test_the_cheaper_of_the_fee_and_compliance(fees, case) -> None:
    """The flows and the report's deviations, and with them the cost of the 4 h: gas, coal and the fees."""
    step, report, _results = fees
    system, coal, deviations, cost = CASES[case]
    flows = {unit: _flow(step, f"{unit}_{case}", f"elec_{case}") for unit in ("coal_u", "gas")}
    assert (flows["coal_u"] if case in INSTANT else sum(flows["coal_u"])) == pytest.approx(coal, abs=1e-9)
    rows = report.filter(pl.col("entity") == f"fg_{case}")
    if case in INSTANT:
        assert set(rows["family"]) == {"instant flow"} and set(rows["side"]) == {"above"}
        assert rows.group_by("time").agg(pl.col("deviation").sum()).sort("time")["deviation"].to_list() == pytest.approx(
            deviations, abs=1e-9)
    else:
        rows = rows.filter(pl.col("level") == "settled")
        assert rows.select("family", "side", "period").unique().rows() == [("cumulative flow", "below", "p1")]
        assert {t: (mwh, cur) for t, mwh, cur in rows.select("tier", "deviation", "cost").iter_rows()} == {
            t: pytest.approx(v, abs=1e-7) for t, v in deviations.items()}
    assert (sum(flows["gas"]) * system["gas"] + sum(flows["coal_u"]) * system["coal"] + rows["cost"].sum()
            ) == pytest.approx(cost, rel=1e-9)


def test_the_objective_is_the_sum_of_the_cases(fees) -> None:
    assert fees[0].solution.obj / FACTOR == pytest.approx(sum(spec[3] for spec in CASES.values()), rel=1e-9)


def _columns(frame: pl.DataFrame, group: str) -> dict[str, list[float]]:
    return {measure: frame[col].to_list() for col in frame.columns for measure in ("deviation", "cost")
            if f"'{group}'" in col and f"'{measure}'" in col}


def _line(frame: pl.DataFrame, name: str) -> list[float]:
    (column,) = [c for c in frame.columns if f"'{name}'" in c]
    return frame[column].to_list()


def test_take_or_pay_results_and_cost_line(fees) -> None:
    """Case 1 (fee 20) in the results: the cumulative flow fee of the period, a year's 40 · 2190 = 87 600 CUR, in
    ``flowGroup_fee_d_glstp`` (2 MWh · 2190 = 4380 MWh/a) and not in the table of the steps; the annualised cost line
    ``cumulative flow fee`` sums the settled fees, 40 + 40 + 20 CUR."""
    pq = fees[2]
    assert _columns(pl.read_parquet(pq / "flowGroup_fee_dt_glstp.parquet"), "fg_pay") == {}
    assert _columns(pl.read_parquet(pq / "flowGroup_fee_d_glstp.parquet"), "fg_pay") == {
        "deviation": pytest.approx([2.0 * FACTOR], rel=1e-9), "cost": pytest.approx([40.0 * FACTOR], rel=1e-9)}
    annual = pl.read_parquet(pq / "annualized_costs_d_p.parquet")
    assert _line(annual, "cumulative flow fee") == pytest.approx([100.0 * FACTOR / 1e6], rel=1e-9)


def test_soft_import_cap_cost_line(fees) -> None:
    """Case 2 with the time fee: 0.75 MW above the cap at t01 and t03, 15 CUR each.  The cost line ``instant flow fee`` has
    those, 0.75·20 of the constant fee and 0.5·10 of the ladder in every step."""
    pq = fees[2]
    dt = _columns(pl.read_parquet(pq / "flowGroup_fee_dt_glstp.parquet"), "fg_import_time_fee")
    assert dt["deviation"] == pytest.approx([0.75, 0.0, 0.75, 0.0], abs=1e-9)
    assert dt["cost"] == pytest.approx([15.0, 0.0, 15.0, 0.0], abs=1e-7)
    assert _line(pl.read_parquet(pq / "costs_dt_p.parquet"), "instant flow fee") == pytest.approx(
        [35.0, 20.0, 35.0, 20.0], abs=1e-7)


def test_priced_side_has_no_solve_row(fees) -> None:
    """A constant min makes a solve row and a period row; with fee_below_min_cumulative_flow the period row carries
    the deviation and the solve row of the min side is left out, the max side keeps its solve row."""
    rows, cols = lp_by_name(fees[0].flex_data)
    families = {row.split("[", 1)[0] for row in rows if "fg_with_a_maximum" in row}
    assert "minCumulative_flow_period" in families and "maxCumulative_flow_solve" in families
    assert "minCumulative_flow_solve" not in families
    assert "vq_cumulative_flow_below[fg_with_a_maximum,1,p1]" in cols


# ---------------------------------------------------------------------------
# 3. Rolling: a realized shortfall is paid once


def test_rolling_shortfall_is_settled_once(tmp_path):
    coal = {"t01": 40.0, "t02": 35.0, "t03": 100.0, "t04": 100.0}
    steps = _run(_spec(gas=10.0, coal=coal, limits=[("min_cumulative_flow", b64(0.5)),
                                                    ("fee_below_min_cumulative_flow", b64(50.0))]), tmp_path)
    assert len(steps) == 4
    assert _costs(steps) == pytest.approx([45.0, 70.0, 70.0, 60.0], rel=1e-9)
    slacks = [float(s.solution.value("vq_cumulative_flow_below")["value"].sum()) for s in steps]
    hours = [2.0, 3.0, 4.0, 4.0]          # H_row: the row's own hours plus the realized ones
    assert [v * h for v, h in zip(slacks, hours)] == pytest.approx([0.0, 0.5, 1.0, 1.0], abs=1e-9)
    settled = _report(tmp_path).filter(pl.col("level") == "settled")
    assert settled["deviation"].to_list() == pytest.approx([1.0], abs=1e-9)
    assert settled["cost"].to_list() == pytest.approx([50.0], abs=1e-7)


# ---------------------------------------------------------------------------
# 4. A chain: pro rata at the end of the first solve, settled by the last


def test_chain_settles_pro_rata_then_at_the_last_solve(tmp_path):
    coal = {"t01": 100.0, "t02": 100.0, "t03": 20.0, "t04": 20.0}
    steps = _run(_spec(gas=10.0, coal=coal, chain=True,
                       limits=[("min_cumulative_flow", b64(0.5)),
                               ("fee_below_min_cumulative_flow", b64(50.0))]), tmp_path)
    assert [s.solve_name for s in steps] == ["s1", "s2"]
    assert _costs(steps, 2190.0) == pytest.approx([20.0 + 50.0, 40.0], rel=1e-9)
    first = _report(tmp_path, "s1").filter(pl.col("level") == "settled")
    assert first["deviation"].to_list() == pytest.approx([1.0], abs=1e-9)
    assert first["cost"].to_list() == pytest.approx([50.0], abs=1e-7)
    final = _report(tmp_path).filter(pl.col("level") == "settled")
    assert final["solve"].to_list() == ["s2"]
    assert final["deviation"].to_list() == pytest.approx([0.0], abs=1e-9)


# ---------------------------------------------------------------------------
# 6. The whole-solve row of a side that is priced in some periods


def test_fee_in_some_periods_leaves_out_the_solve_row_in_every_roll(tmp_path):
    """Two periods p1 (t01-t02) and p2 (t03-t04), rolling as case 3; constant min 0.5 MW, fee_below_min_cumulative
    _flow {p1: 50, p2: inf} (p2 keeps a hard minimum), gas 10, coal 100.  p1: coal 90 dearer than gas > 50, so p1
    pays its shortfall, 0.5·2 = 1 MWh (50 CUR).  p2 is hard: 0.5·2 = 1 MWh of coal over t03-t04, no more.  A
    whole-solve row in the rolls that hold only p2 would make p2 also make up p1's paid shortfall (2 MWh)."""
    fee = b64(pmap([("p1", 50.0), ("p2", float("inf"))], index_name="period"), "map")
    built, steps = scm.run_spec(_spec(gas=10.0, coal=100.0, two_periods=True,
                                      limits=[("min_cumulative_flow", b64(0.5)),
                                              ("fee_below_min_cumulative_flow", fee)]), tmp_path)
    steps = list(steps.values())
    assert len(steps) == 4
    for _solve, mps, _offset in built:
        rows = {r.split("[", 1)[0] for r in lp_snapshot().parse_mps(mps).rows}
        assert "minCumulative_flow_solve" not in rows
    realized = [_flow(s)[0] for s in steps]   # each roll's first step is its realized one
    assert realized[0] + realized[1] == pytest.approx(0.0, abs=1e-9)
    assert realized[2] + realized[3] == pytest.approx(1.0, abs=1e-9)
    settled = _report(tmp_path).filter(pl.col("level") == "settled").sort("period")
    assert settled.select("period", "deviation", "cost").rows() == [("p1", pytest.approx(1.0), pytest.approx(50.0))]


def test_negative_fee_is_an_error(tmp_path):
    with pytest.raises(FlexToolConfigError, match="must be 0 or more"):
        scm.run_spec(single(_spec(gas=40.0, coal=10.0, limits=[("max_instant_flow", b64(0.25)),
                                                               ("fee_above_max_instant_flow", b64(-1.0))])),
                     tmp_path)


def test_time_series_on_a_cumulative_fee_is_an_error(tmp_path):
    with pytest.raises(FlexToolConfigError, match="fee_below_min_cumulative_flow cannot vary over time"):
        scm.run_spec(single(_spec(gas=10.0, coal=40.0, limits=[("min_cumulative_flow", b64(0.5)),
                                                               ("fee_below_min_cumulative_flow", TIME_FEE)])),
                     tmp_path)
