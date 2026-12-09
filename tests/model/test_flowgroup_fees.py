"""Compliance fees on flow-group limits (priced limits): ``flowGroup.fee_above_max_cumulative_flow``,
``fee_below_min_cumulative_flow``, ``fee_above_max_instant_flow``, ``fee_below_min_instant_flow``.

Model (``test_flowgroup_cumulative_carry._spec``): 1 h steps t01-t04, ``years_represented`` 1, no discounting.
Node ``elec`` has demand 1 MW; ``coal_u`` and ``gas`` are 10 MW each with the costs a case gives (CUR/MWh); flow
group ``fg`` = (coal_u, elec), so its net flow is coal_u's output.  A solve over the 4 h period weighs each MWh of
operating cost by 8760 / 4 = 2190 (the objective / 2190 is the cost of the hours in CUR), also a solve of a chain
that realizes 2 h of the period (the period is the 4 h the run realizes).  A fee is charged on the violation in MWh like an operating cost.  Expected values by hand:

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

from tests.engine import _solve_copy_models as scm
from tests.engine._unit_db import RunCache, b64, build, utf8
from tests.engine.test_flowgroup_cumulative_carry import _spec
from tests.model.test_user_constraint_fees import _ROLLING, _STOCH_JSON, _chain, _lp

pack, pmap = scm.pack, scm.pmap
pytestmark = pytest.mark.solver
STEPS = ("t01", "t02", "t03", "t04")
FACTOR = 2190.0


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch) -> None:
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def scalar(v: float) -> list:
    return pack(float(v), "float")


def ladder(tiers: list[tuple[str, float, "float | None"]]) -> list:
    data = []
    for name, price, qty in tiers:
        leaf = [["price", price]] + ([["quantity", qty]] if qty is not None else [])
        data.append([name, {"type": "map", "index_type": "str", "data": leaf}])
    return pack({"index_type": "str", "index_name": "tier", "data": data}, "map")


def single(spec: dict) -> dict:
    """*spec* (a rolling solve ``st``) as one solve over the whole period."""
    rows = []
    for row in spec["parameter_values"]:
        if row[0] == "solve" and row[2] in ("rolling_solve_jump", "rolling_solve_horizon"):
            continue
        if row[0] == "solve" and row[2] == "solve_mode":
            row = [*row[:3], pack("single_solve", "str"), *row[4:]]
        rows.append(row)
    spec["parameter_values"] = rows
    return spec


def _run(spec: dict, folder) -> list:
    _built, steps = scm.run_spec(spec, folder)
    return list(steps.values())


def _costs(steps, factor: float = FACTOR) -> list[float]:
    return [s.solution.obj / factor for s in steps]


def _coal(step) -> list[float]:
    frame = step.solution.value("v_flow").with_columns(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink", "t"))
    rows = frame.filter((pl.col("p") == "coal_u") & (pl.col("sink") == "elec")).sort("t")
    return [round(v * 10.0, 9) for v in rows["value"].to_list()]


def _report(folder, solve: str | None = None) -> pl.DataFrame:
    """The priced-limits report of the run (the union over the solves), or of one solve's parquet."""
    from flextool.engine.output._priced_limits_report import read_priced_limits_parts

    raw = folder / "w" / "output_raw"
    if solve is not None:
        return pl.read_parquet(raw / f"priced_limits__{solve}.parquet")
    return read_priced_limits_parts(raw)


# ---------------------------------------------------------------------------
# 1. Take-or-pay


@pytest.mark.parametrize("fee, coal, cost", [(20.0, 0.0, 80.0), (50.0, 2.0, 100.0)])
def test_take_or_pay(tmp_path, fee, coal, cost):
    steps = _run(single(_spec(gas=10.0, coal=40.0, limits=[("min_cumulative_flow", scalar(0.5)),
                                                           ("fee_below_min_cumulative_flow", scalar(fee))])),
                 tmp_path)
    assert len(steps) == 1
    assert sum(_coal(steps[0])) == pytest.approx(coal, abs=1e-9)
    assert _costs(steps) == pytest.approx([cost], rel=1e-9)
    settled = _report(tmp_path).filter(pl.col("level") == "settled")
    assert settled.select("family", "entity", "side", "tier", "period").rows() == [
        ("cumulative flow", "fg", "below", "1", "p1")]
    shortfall = 2.0 - coal
    assert settled["deviation"].to_list() == pytest.approx([shortfall], abs=1e-9)
    assert settled["cost"].to_list() == pytest.approx([shortfall * fee], abs=1e-7)


def test_take_or_pay_results_and_cost_line(tmp_path):
    """Case 1 (fee 20) in the results: the cumulative flow fee of the period, a year's 40 · 2190 = 87 600 CUR, in
    ``flowGroup_fee_d_glstp`` (2 MWh · 2190 = 4380 MWh/a) and the annualised cost line ``cumulative flow fee``."""
    from tests.engine._unit_db import write_run_outputs

    steps = scm.run_spec(single(_spec(gas=10.0, coal=40.0, limits=[
        ("min_cumulative_flow", scalar(0.5)), ("fee_below_min_cumulative_flow", scalar(20.0))])), tmp_path)[1]
    out = tmp_path / "out"
    out.mkdir()
    pq = write_run_outputs(steps, tmp_path / "w", "base", out)
    assert not (pq / "flowGroup_fee_dt_glstp.parquet").exists()
    d = pl.read_parquet(pq / "flowGroup_fee_d_glstp.parquet")
    (dev,) = [c for c in d.columns if "'deviation'" in c]
    (cost,) = [c for c in d.columns if "'cost'" in c]
    assert d[dev].to_list() == pytest.approx([2.0 * FACTOR], rel=1e-9)
    assert d[cost].to_list() == pytest.approx([40.0 * FACTOR], rel=1e-9)
    annual = pl.read_parquet(pq / "annualized_costs_d_p.parquet")
    (line,) = [c for c in annual.columns if "'cumulative flow fee'" in c]
    assert annual[line].to_list() == pytest.approx([40.0 * FACTOR / 1e6], rel=1e-9)


# ---------------------------------------------------------------------------
# 2. Soft import cap


TIME_FEE = pack(pmap([("t01", 20.0), ("t02", 35.0), ("t03", 20.0), ("t04", 35.0)], index_name="time"), "map")


@pytest.mark.parametrize("fee, coal, cost", [(scalar(20.0), [1.0] * 4, 100.0), (scalar(35.0), [0.25] * 4, 130.0),
                                             (TIME_FEE, [1.0, 0.25, 1.0, 0.25], 115.0)],
                         ids=["fee_20", "fee_35", "time_fee"])
def test_soft_import_cap(tmp_path, fee, coal, cost):
    steps = _run(single(_spec(gas=40.0, coal=10.0, limits=[("max_instant_flow", scalar(0.25)),
                                                           ("fee_above_max_instant_flow", fee)])), tmp_path)
    assert _coal(steps[0]) == pytest.approx(coal, abs=1e-9)
    assert _costs(steps) == pytest.approx([cost], rel=1e-9)
    rows = _report(tmp_path).filter(pl.col("family") == "instant flow").sort("time")
    assert rows["deviation"].to_list() == pytest.approx([c - 0.25 for c in coal], abs=1e-9)


def test_soft_import_cap_cost_line(tmp_path):
    from tests.engine._unit_db import write_run_outputs

    steps = scm.run_spec(single(_spec(gas=40.0, coal=10.0, limits=[
        ("max_instant_flow", scalar(0.25)), ("fee_above_max_instant_flow", TIME_FEE)])), tmp_path)[1]
    out = tmp_path / "out"
    out.mkdir()
    pq = write_run_outputs(steps, tmp_path / "w", "base", out)
    costs = pl.read_parquet(pq / "costs_dt_p.parquet")
    (line,) = [c for c in costs.columns if "'instant flow fee'" in c]
    assert costs[line].to_list() == pytest.approx([15.0, 0.0, 15.0, 0.0], abs=1e-7)
    dt = pl.read_parquet(pq / "flowGroup_fee_dt_glstp.parquet")
    (dev,) = [c for c in dt.columns if "'deviation'" in c]
    assert dt[dev].to_list() == pytest.approx([0.75, 0.0, 0.75, 0.0], abs=1e-9)


# ---------------------------------------------------------------------------
# 3. Rolling: a realized shortfall is paid once


def test_rolling_shortfall_is_settled_once(tmp_path):
    coal = {"t01": 40.0, "t02": 35.0, "t03": 100.0, "t04": 100.0}
    steps = _run(_spec(gas=10.0, coal=coal, limits=[("min_cumulative_flow", scalar(0.5)),
                                                    ("fee_below_min_cumulative_flow", scalar(50.0))]), tmp_path)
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
                       limits=[("min_cumulative_flow", scalar(0.5)),
                               ("fee_below_min_cumulative_flow", scalar(50.0))]), tmp_path)
    assert [s.solve_name for s in steps] == ["s1", "s2"]
    assert _costs(steps, 2190.0) == pytest.approx([20.0 + 50.0, 40.0], rel=1e-9)
    first = _report(tmp_path, "s1").filter(pl.col("level") == "settled")
    assert first["deviation"].to_list() == pytest.approx([1.0], abs=1e-9)
    assert first["cost"].to_list() == pytest.approx([50.0], abs=1e-7)
    final = _report(tmp_path).filter(pl.col("level") == "settled")
    assert final["solve"].to_list() == ["s2"]
    assert final["deviation"].to_list() == pytest.approx([0.0], abs=1e-9)


# ---------------------------------------------------------------------------
# 5. Ladders


@pytest.mark.parametrize("tiers, coal, cost, settled", [
    ([("dead", 0.0, 0.25), ("over", 50.0, None)], 1.0, 70.0, {"dead": (1.0, 0.0), "over": (0.0, 0.0)}),
    ([("dead", 0.0, 0.25), ("over", 20.0, None)], 0.0, 60.0, {"dead": (1.0, 0.0), "over": (1.0, 20.0)}),
    ([("dead", 0.0, 0.25)], 1.0, 70.0, {"dead": (1.0, 0.0)}),
], ids=["dearer_tier", "cheaper_tier", "dead_band_only"])
def test_cumulative_ladder(tmp_path, tiers, coal, cost, settled):
    steps = _run(single(_spec(gas=10.0, coal=40.0, limits=[("min_cumulative_flow", scalar(0.5)),
                                                           ("fee_below_min_cumulative_flow", ladder(tiers))])),
                 tmp_path)
    assert sum(_coal(steps[0])) == pytest.approx(coal, abs=1e-9)
    assert _costs(steps) == pytest.approx([cost], rel=1e-9)
    rows = _report(tmp_path).filter(pl.col("level") == "settled")
    got = {t: (dv, c) for t, dv, c in rows.select("tier", "deviation", "cost").rows()}
    assert got == {t: pytest.approx(v, abs=1e-7) for t, v in settled.items()}


def test_instant_ladder(tmp_path):
    steps = _run(single(_spec(gas=40.0, coal=10.0, limits=[
        ("max_instant_flow", scalar(0.25)),
        ("fee_above_max_instant_flow", ladder([("cheap", 10.0, 0.5), ("dear", 40.0, None)]))])), tmp_path)
    assert _coal(steps[0]) == pytest.approx([0.75] * 4, abs=1e-9)
    assert _costs(steps) == pytest.approx([90.0], rel=1e-9)


# ---------------------------------------------------------------------------
# 6. The whole-solve row of a priced side


def test_priced_side_has_no_solve_row(tmp_path):
    """A constant min makes a solve row and a period row; with fee_below_min_cumulative_flow the period row carries
    the deviation and the solve row of the min side is left out, the max side keeps its solve row."""
    built, _steps = scm.run_spec(single(_spec(gas=10.0, coal=40.0, limits=[
        ("min_cumulative_flow", scalar(0.5)), ("max_cumulative_flow", scalar(0.9)),
        ("fee_below_min_cumulative_flow", scalar(20.0))])), tmp_path)
    lp = scm.lp_snapshot().parse_mps(built[0][1])
    rows = {r.split("[", 1)[0] for r in lp.rows}
    assert "minCumulative_flow_period" in rows and "maxCumulative_flow_solve" in rows
    assert "minCumulative_flow_solve" not in rows
    assert any(c.startswith("vq_cumulative_flow_below[") for c in lp.obj)


def test_fee_in_some_periods_leaves_out_the_solve_row_in_every_roll(tmp_path):
    """Two periods p1 (t01-t02) and p2 (t03-t04), rolling as case 3; constant min 0.5 MW, fee_below_min_cumulative
    _flow {p1: 50, p2: inf} (p2 keeps a hard minimum), gas 10, coal 100.  p1: coal 90 dearer than gas > 50, so p1
    pays its shortfall, 0.5·2 = 1 MWh (50 CUR).  p2 is hard: 0.5·2 = 1 MWh of coal over t03-t04, no more.  A
    whole-solve row in the rolls that hold only p2 would make p2 also make up p1's paid shortfall (2 MWh)."""
    fee = pack(pmap([("p1", 50.0), ("p2", float("inf"))], index_name="period"), "map")
    built, steps = scm.run_spec(_spec(gas=10.0, coal=100.0, two_periods=True,
                                      limits=[("min_cumulative_flow", scalar(0.5)),
                                              ("fee_below_min_cumulative_flow", fee)]), tmp_path)
    steps = list(steps.values())
    assert len(steps) == 4
    for _solve, mps, _offset in built:
        rows = {r.split("[", 1)[0] for r in scm.lp_snapshot().parse_mps(mps).rows}
        assert "minCumulative_flow_solve" not in rows
    realized = [_coal(s)[0] for s in steps]   # each roll's first step is its realized one
    assert realized[0] + realized[1] == pytest.approx(0.0, abs=1e-9)
    assert realized[2] + realized[3] == pytest.approx(1.0, abs=1e-9)
    settled = _report(tmp_path).filter(pl.col("level") == "settled").sort("period")
    assert settled.select("period", "deviation", "cost").rows() == [("p1", pytest.approx(1.0), pytest.approx(50.0))]


def test_negative_fee_is_an_error(tmp_path):
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match="must be 0 or more"):
        scm.run_spec(single(_spec(gas=40.0, coal=10.0, limits=[("max_instant_flow", scalar(0.25)),
                                                               ("fee_above_max_instant_flow", scalar(-1.0))])),
                     tmp_path)


def test_time_series_on_a_cumulative_fee_is_an_error(tmp_path):
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match="fee_below_min_cumulative_flow cannot vary over time"):
        scm.run_spec(single(_spec(gas=10.0, coal=40.0, limits=[("min_cumulative_flow", scalar(0.5)),
                                                               ("fee_below_min_cumulative_flow", TIME_FEE)])),
                     tmp_path)


# ---------------------------------------------------------------------------
# Several shapes, one LP: single, rolling and stochastic solves


_RUNS = RunCache()
T48 = [f"t{i:04d}" for i in range(1, 49)]
#: ``tests.json``: west's demand 300 MW, wind cheaper than coal_plant; the flow group ``fg_coal`` holds coal_plant's
#: output, with a floor that coal_plant (not running) misses, so the fee'd rows have a deviation.
BASE = ["init", "west", "coal", "wind", "must_run_system"]
_GROUP = [["flowGroup", "fg_coal", None], ["flowGroup__unit__node", ["fg_coal", "coal_plant", "west"], None]]


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _shape_values(limit: str, fee_name: str, fee: list) -> list:
    return [["flowGroup", "fg_coal", limit, b64(150.0, "float")], ["flowGroup", "fg_coal", fee_name, fee]]


_PERIOD_FEE = b64({"index_type": "str", "index_name": "period", "data": [["p2020", 20.0]]}, "map")
_TIME_FEE48 = b64({"index_type": "str", "index_name": "time", "data": [[t, 20.0] for t in T48]}, "map")
_LADDER_FEE = ladder([("1", 20.0, None)])
_SHAPES = {
    ("min_instant_flow", "fee_below_min_instant_flow"): {"period": _PERIOD_FEE, "time": _TIME_FEE48,
                                                         "one_tier_ladder": _LADDER_FEE},
    ("min_cumulative_flow", "fee_below_min_cumulative_flow"): {"period": _PERIOD_FEE,
                                                               "one_tier_ladder": _LADDER_FEE},
}
_CASES = [(limit, fee, shape) for (limit, fee), shapes in _SHAPES.items() for shape in shapes]


def _period_of(col: str) -> str:
    """The period of a deviation column ``vq_…[g,tier,d(,t)]``."""
    return col.split("[", 1)[1].rstrip("]").split(",")[2]


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
@pytest.mark.parametrize("limit, fee_name, shape", _CASES, ids=[f"{f}-{s}" for _l, f, s in _CASES])
def test_map_and_ladder_equal_the_constant(tmp_path_factory, limit, fee_name, shape, rolling) -> None:
    extra = _ROLLING if rolling else []
    ref = _RUNS.get(tmp_path_factory, alt=f"fg_c_{fee_name}_{rolling}", values=extra + _shape_values(
        limit, fee_name, b64(20.0, "float")), base_chain=BASE, entities=_GROUP)[0]
    steps = _RUNS.get(tmp_path_factory, alt=f"fg_{shape}_{fee_name}_{rolling}", values=extra + _shape_values(
        limit, fee_name, _SHAPES[(limit, fee_name)][shape]), base_chain=BASE, entities=_GROUP)[0]
    assert list(steps) == list(ref)
    if rolling:
        assert len([k for k in ref if "_roll_" in k]) >= 3
    kind = "instant" if "instant" in fee_name else "cumulative"
    assert any(c.startswith(f"vq_{kind}_flow_below[") for c in _lp(list(ref.values())[0].flex_data)["cols"])
    for name in ref:
        assert _lp(steps[name].flex_data) == _lp(ref[name].flex_data), f"{shape} {name}: the LP differs"


def _stoch_values(limit: str, fee_name: str, fee: list) -> list:
    """A floor of 10 MW on coal_plant's output in ``2_day_stochastic_dispatch`` with a fee."""
    return [["flowGroup", "fgs", limit, b64(10.0, "float")], ["flowGroup", "fgs", fee_name, fee]]


_STOCH_GROUP = [["flowGroup", "fgs", None], ["flowGroup__unit__node", ["fgs", "coal_plant", "demand_node"], None]]
_STOCH_CASES = [("min_instant_flow", "fee_below_min_instant_flow", s) for s in ("period", "time", "one_tier_ladder")]
_STOCH_CASES += [("min_cumulative_flow", "fee_below_min_cumulative_flow", s) for s in ("period", "one_tier_ladder")]
_STOCH_SHAPES = {"period": b64({"index_type": "str", "index_name": "period", "data": [["period1", 20.0]]}, "map"),
                 "time": _TIME_FEE48, "one_tier_ladder": _LADDER_FEE}


def _stoch_run(tmp_path_factory, limit: str, fee_name: str, shape: "str | None") -> dict:
    fee = b64(20.0, "float") if shape is None else _STOCH_SHAPES[shape]
    return _RUNS.get(tmp_path_factory, alt=f"fgs_{shape}_{fee_name}", values=_stoch_values(limit, fee_name, fee),
                     base_chain=_chain(_STOCH_JSON, "2_day_stochastic_dispatch"), entities=_STOCH_GROUP,
                     fixture_json=_STOCH_JSON)[0]


def _fan(steps: dict):
    return [s for k, s in steps.items() if "__realized_dispatch" not in k][-1].flex_data


@pytest.mark.parametrize("limit, fee_name, shape", _STOCH_CASES, ids=[f"{f}-{s}" for _l, f, s in _STOCH_CASES])
def test_stochastic_map_and_ladder_equal_the_constant(tmp_path_factory, limit, fee_name, shape) -> None:
    """Every branch period's row carries its own deviation; the branch periods take the anchor period's fee."""
    ref = _stoch_run(tmp_path_factory, limit, fee_name, None)
    steps = _stoch_run(tmp_path_factory, limit, fee_name, shape)
    assert list(steps) == list(ref)
    fd = _fan(ref)
    periods = sorted(utf8(fd.dt)["d"].unique().to_list())
    assert len(periods) > 1, "expected the branch periods in the stochastic solve"
    kind = "instant" if "instant" in fee_name else "cumulative"
    cols = [c for c in _lp(fd)["cols"] if c.startswith(f"vq_{kind}_flow_below[")]
    assert sorted({_period_of(c) for c in cols}) == periods
    for name in ref:
        assert _lp(steps[name].flex_data) == _lp(ref[name].flex_data), f"{shape} {name}: the LP differs"


def test_stochastic_branch_rows_are_weighted_by_their_probability(tmp_path_factory) -> None:
    """The cumulative fee's objective coefficient of each branch period is fee 20 · H_row · inflation_op /
    period_share · branch weight (OBJ flow_group_fee), the fixture's four forecasts weighing 0.25 each."""
    fd = _fan(_stoch_run(tmp_path_factory, "min_cumulative_flow", "fee_below_min_cumulative_flow", None))
    m = build(fd).canonicalise()
    coef = {_period_of(m.col_names[c]): float(m.col_obj[c]) for c in range(m.n_cols)
            if m.col_names[c].startswith("vq_cumulative_flow_below[")}
    sd = utf8(fd.p_step_duration.frame).rename({"value": "sd"})
    tw = utf8(fd.p_timestep_weight.frame).rename({"value": "tw"})
    hours = dict(sd.join(tw, on=["d", "t"]).group_by("d").agg((pl.col("sd") * pl.col("tw")).sum()).rows())
    bw = dict(utf8(fd.pd_branch_weight.frame).select("d", "value").rows())
    infl = dict(utf8(fd.p_inflation_op.frame).select("d", "value").rows())
    share = dict(utf8(fd.p_period_share.frame).select("d", "value").rows())
    assert len(coef) > 1 and {bw[d] for d in coef} == {0.25}
    assert coef == pytest.approx({d: 20.0 * hours[d] * infl[d] / share[d] * bw[d] for d in coef}, rel=1e-9)
