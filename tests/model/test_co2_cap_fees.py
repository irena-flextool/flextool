"""Compliance fees on the CO2 caps (priced limits): ``group.fee_above_co2_max_annual`` / ``fee_above_co2_max_cumulative``.

Model (:func:`_spec`): 1 h steps t01-t04, one period p1 of 4 h, ``years_represented`` 1, no discounting.  Node
``elec`` has demand 1 MW.  ``coal_u`` (10 MW, efficiency 1) burns coal from the commodity node ``coal_n`` (price 10
CUR/MWh unless a case says otherwise, ``co2_content`` 1 t/MWh): 1 t of CO2 per MWh of electricity.  ``clean`` (10
MW) costs 40 CUR/MWh and emits nothing, so cutting a tonne costs 30 CUR.  Group ``co2g`` holds ``coal_n``.  A solve
over the 4 h period weighs a step's cost by 8760 / 4 = 2190 (the objective / 2190 is the cost of the 4 h in CUR); a
cap of r t/a allows r · 4 / 8760 t in the period (4380 t/a: 2 t, an average of 0.5 MW of coal).  Expected values by
hand:

1. ETS toy, ``co2_max_annual`` 4380 t/a.  Fee 20 < 30: coal 1 MW throughout, 4 t, 2 t above the cap: cost 4·10 +
   2·20 = 80; settled 2 t / 40 CUR (a year's 87 600); the cap's dual is the fee: CO2 price 20.  Fee 50 > 30: coal
   2 MWh, clean 2 MWh, cost 2·10 + 2·40 = 100 (the hard cap's), CO2 price 30 (the abatement cost).
2. Rolling (jump 1, horizon 2: R0 {t01,t02}, R1 {t02,t03}, R2 {t03,t04}, R3 {t04}), cap 2190 t/a (1 t in the
   period), coal price {10, 10, 100, 100} (coal dearer than clean in t03 / t04), fee 20.  The roll may emit
   1 t · f_d_k − the realized tonnes, f_d_k = (realized + roll hours) / 4.  R0: f 0.5, 0.5 t allowed; coal in both
   steps (10 + 20 < 40): 2 t, 1.5 t over: 20 + 30 = 50.  R1: f 0.75, 0.75 − 1 = −0.25 t allowed; coal at t02 (1 t,
   1.25 t over), clean at t03: 10 + 40 + 25 = 75.  R2: f 1, 1 − 2 = −1 t; clean twice, the realized 1 t over is
   sunk: 80 + 20 = 100.  R3: −1 t, clean: 40 + 20 = 60.  Realized 2 t against 1 t: the settled excess is 1 t,
   20 CUR (the roll deviations sum to 4.75 t).
3. ``co2_max_cumulative`` 4380 t (represented: the period's annual tonnes times its 1 year): the same as case 1 (the
   total's excess spread over its one period, inflation_op / years_represented = 1): fee 20 → 80, settled 4380
   represented tonnes / 87 600 CUR; fee 50 → 100.  Ladder 5 up to 2190 t (1 t), then 50: a third tonne
   pays 5 < 30, a fourth would pay 50: coal 3 MWh, clean 1: 30 + 40 + 5 = 75; settled 2190 t / 10 950 CUR, tier2 0.
4. Ladder on case 1: tier1 (0, 2190 t/a) + tier2 (50, inf).  The dead band allows 2190 t/a more (1 t): coal 3 MWh,
   clean 1 MWh: 30 + 40 = 70; settled tier1 1 t / 0, tier2 0 t.  Only tier1 (beyond it hard): 70.
5. Nested ``cap_from_upper_level``: ``up`` (single solve over the period, the fee 20, cap 4380 t/a) plans coal
   1 MW throughout (4 t, paying for 2 t).  ``disp`` (rolling as in case 2, coal price 10) gets the plan as each
   roll's cap (no unused allowance: the plan is above the cap) and follows it without paying in its objective: each
   roll 10 per step; realized 4 t, settled 2 t / 40 CUR against the group's own cap.  Without the fee in the lower
   rolls' rows the same plan holds; the lower solve is feasible however the upper used the fee.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.preprocess import _provider_keys as K
from tests._support.provider import record_totals
from tests.db_utils import b64, new_db
from tests.engine import _solve_copy_models as scm
from tests.engine._lp_rows import lp_by_name
from tests.engine._unit_db import utf8

pmap = scm.pmap
pytestmark = pytest.mark.solver
STEPS = ("t01", "t02", "t03", "t04")
FACTOR = 2190.0


def ladder(tiers: list[tuple[str, float, "float | None"]]) -> list:
    data = []
    for name, price, qty in tiers:
        leaf = [["price", price]] + ([["quantity", qty]] if qty is not None else [])
        data.append([name, {"type": "map", "index_type": "str", "data": leaf}])
    return b64({"index_type": "str", "index_name": "tier", "data": data}, "map")


def _spec(*, caps: list, coal_price=10.0, rolling: bool = False, nested: bool = False) -> dict:
    """The model above.  *caps*: ``(parameter, packed value)`` on ``co2g`` (its ``co2_method`` follows from the caps
    given).  *rolling*: the solve ``st`` rolls (jump 1, horizon 2).  *nested*: ``up`` (single) contains ``st``
    (rolling) and hands it its CO2 plan, ``co2_max_nested_method`` *cap_from_upper_level*."""
    from flextool.update_flextool.fixture_schema import schema_sections

    spec = schema_sections("packed")
    spec["alternatives"] = [["init", ""]]
    spec["scenarios"] = [["base", False, ""]]
    spec["scenario_alternatives"] = [["base", "init", None]]
    names = {p for p, _v in caps}
    method = "_".join(k for k, p in (("annual", "co2_max_annual"), ("cumulative", "co2_max_cumulative")) if p in names)
    solves = ["up", "st"] if nested else ["st"]
    ents = [["model", "flextool", None], ["timeline", "tl", None], ["timeset", "ts", None],
            ["node", "elec", None], ["node", "coal_n", None], ["commodity", "coal", None],
            ["commodity__node", ["coal", "coal_n"], None], ["unit", "clean", None], ["unit", "coal_u", None],
            ["unit__inputNode", ["coal_u", "coal_n"], None],
            ["unit__outputNode", ["clean", "elec"], None], ["unit__outputNode", ["coal_u", "elec"], None],
            ["group", "co2g", None], ["group__node", ["co2g", "coal_n"], None],
            *(["solve", s, None] for s in solves)]
    active = [("node", "elec"), ("node", "coal_n"), ("unit", "clean"), ("unit", "coal_u")]
    price = (b64(coal_price) if isinstance(coal_price, float)
             else b64(pmap(list(zip(STEPS, coal_price)), index_name="time"), "map"))
    values = [
        ["timeline", "tl", "timestep_duration", b64(pmap([(t, 1.0) for t in STEPS], index_name="time"), "map"),
         "init"],
        ["timeset", "ts", "timeline", b64("tl", "str"), "init"],
        ["timeset", "ts", "timeset_duration", b64(pmap([("t01", 4.0)], index_name="time"), "map"), "init"],
        ["node", "elec", "node_type", b64("balance", "str"), "init"],
        ["node", "elec", "inflow", b64(-1.0), "init"],
        ["node", "elec", "penalty_up", b64(10000.0), "init"],
        ["node", "elec", "penalty_down", b64(10000.0), "init"],
        ["node", "coal_n", "node_type", b64("commodity", "str"), "init"],
        ["commodity", "coal", "price", price, "init"],
        ["commodity", "coal", "co2_content", b64(1.0), "init"],
        *(["unit", u, par, b64(v), "init"] for u in ("clean", "coal_u")
          for par, v in (("existing", 10.0), ("efficiency", 1.0))),
        ["unit__outputNode", ["clean", "elec"], "other_operational_cost", b64(40.0), "init"],
        ["group", "co2g", "co2_method", b64(method, "str"), "init"],
        *(["group", "co2g", par, val, "init"] for par, val in caps),
        ["model", "flextool", "solves", b64(solves[:1]), "init"],
    ]
    for solve in solves:
        roll = solve == "st" and (rolling or nested)
        values += [["solve", solve, par, val, "init"] for par, val in (
            ("solve_mode", b64("rolling_window" if roll else "single_solve", "str")),
            ("period_timeset", b64(pmap([("p1", "ts")], index_name="period"), "map")),
            ("years_represented", b64(pmap([("p1", 1.0)], index_name="period"), "map")),
            *((("realized_periods", b64(["p1"])),) if solve == "st" else ()),
            *((("rolling_solve_jump", b64(1.0)), ("rolling_solve_horizon", b64(2.0))) if roll else ()))]
    if nested:
        values += [["solve", "up", "contains_solves", b64(["st"]), "init"],
                   ["solve", "up", "plans_to_lower_solve_periods", b64(["p1"]), "init"],
                   ["group", "co2g", "co2_max_nested_method", b64("cap_from_upper_level", "str"), "init"]]
    spec["entities"] = ents
    spec["entity_alternatives"] = [[c, [n], "init", True] for c, n in active]
    spec["parameter_values"] = values
    return spec


def _run(spec: dict, folder) -> list:
    _built, steps = scm.run_spec(spec, folder)
    return list(steps.values())


def _costs(steps) -> list[float]:
    return [s.solution.obj / FACTOR for s in steps]


def _coal(step) -> list[float]:
    frame = step.solution.value("v_flow").with_columns(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink", "t"))
    rows = frame.filter((pl.col("p") == "coal_u") & (pl.col("sink") == "elec")).sort("t")
    return [round(v * 10.0, 9) for v in rows["value"].to_list()]


def _report(folder) -> pl.DataFrame:
    from flextool.engine.output._priced_limits_report import read_priced_limits_parts

    return read_priced_limits_parts(folder / "w" / "output_raw")


PERIOD_CAP = ("co2_max_annual", b64(4380.0))


# ---------------------------------------------------------------------------
# 1. ETS toy


@pytest.mark.parametrize("fee, coal, cost", [(20.0, [1.0] * 4, 80.0), (50.0, None, 100.0)])
def test_ets_toy(tmp_path, fee, coal, cost):
    steps = _run(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", b64(fee))]), tmp_path)
    assert len(steps) == 1
    assert _costs(steps) == pytest.approx([cost], rel=1e-9)
    if coal is not None:
        assert _coal(steps[0]) == pytest.approx(coal, abs=1e-9)
    else:
        assert sum(_coal(steps[0])) == pytest.approx(2.0, abs=1e-9)
    settled = _report(tmp_path).filter(pl.col("family") == "annual CO2 cap")
    assert settled.select("entity", "side", "tier", "level", "period").rows() == [
        ("co2g", "above", "1", "settled", "p1")]
    excess = 2.0 if fee == 20.0 else 0.0
    assert settled["deviation"].to_list() == pytest.approx([excess], abs=1e-9)
    assert settled["cost"].to_list() == pytest.approx([excess * fee], abs=1e-7)


@pytest.mark.parametrize("fee, price", [(20.0, 20.0), (50.0, 30.0)])
def test_ets_toy_results(tmp_path, fee, price):
    """Case 1 in the results: the CO2 price is the fee when the cap is broken (else the abatement cost), the fee
    table ``group_fee_d_glstp`` has 2 t · 2190 = 4380 t/a and 40 · 2190 = 87 600 CUR/a, the cost line ``CO2 fee``
    87 600 CUR (0.0876 M) in the year."""
    from tests.engine._unit_db import write_run_outputs

    steps = scm.run_spec(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", b64(fee))]), tmp_path)[1]
    out = tmp_path / "out"
    out.mkdir()
    pq = write_run_outputs(steps, tmp_path / "w", "base", out)
    co2 = pl.read_parquet(pq / "co2_price_annual_d_g.parquet")
    (col,) = [c for c in co2.columns if "co2g" in c]
    assert co2[col].to_list() == pytest.approx([price], rel=1e-6)
    d = pl.read_parquet(pq / "group_fee_d_glstp.parquet")
    (dev,) = [c for c in d.columns if "'deviation'" in c]
    (cost,) = [c for c in d.columns if "'cost'" in c]
    excess = 2.0 if fee == 20.0 else 0.0
    assert d[dev].to_list() == pytest.approx([excess * FACTOR], abs=1e-6)
    assert d[cost].to_list() == pytest.approx([excess * fee * FACTOR], abs=1e-6)
    annual = pl.read_parquet(pq / "annualized_costs_d_p.parquet")
    (line,) = [c for c in annual.columns if "'CO2 fee'" in c]
    assert annual[line].to_list() == pytest.approx([excess * fee * FACTOR / 1e6], abs=1e-12)


def test_summary_solve_lists_the_fees(tmp_path):
    """Case 1 (fee 20) in ``summary_solve.csv``: the operating cost 4 MWh · 10 CUR · 2190 = 0.0876 M CUR, the
    compliance fees 2 t · 20 CUR · 2190 = 0.0876 M CUR, the calculated total 0.1752 M CUR = their sum (no investment,
    no fixed costs, no slack)."""
    import os

    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.process_outputs.write_outputs import write_outputs
    from tests.engine._unit_db import FLEXTOOL_ROOT

    steps = scm.run_spec(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", b64(20.0))]), tmp_path)[1]
    last = list(steps.values())[-1]
    out = tmp_path / "out"
    out.mkdir()
    cwd = os.getcwd()
    try:
        os.chdir(out)
        text = write_outputs(
            scenario_name="base", output_location=str(out), subdir="base",
            output_config_path=str(FLEXTOOL_ROOT / "flextool" / "schemas" / "default_plots.yaml"),
            write_methods=["parquet"], fallback_output_location=str(out),
            raw_output_dir=str(tmp_path / "w" / "output_raw"), solution=last.solution, solve_name=last.solve_name,
            flex_data_provider=last.flex_data_provider or FlexDataProvider(),
            flex_data=last.flex_data)
    finally:
        os.chdir(cwd)
    rows = {line.split(",")[0].strip('"'): float(line.split(",")[1]) for line in text.splitlines()
            if line.startswith('"') and "(M CUR)" in line.split(",")[0]}
    assert rows["Compliance fees for realized periods (M CUR)"] == pytest.approx(0.0876, rel=1e-9)
    assert rows["Operational costs for realized periods (M CUR)"] == pytest.approx(0.0876, rel=1e-9)
    assert rows["Total cost (calculated) full horizon (M CUR)"] == pytest.approx(0.1752, rel=1e-9)


# ---------------------------------------------------------------------------
# 2. Rolling: a realized overshoot is paid once


def test_rolling_overshoot_is_settled_once(tmp_path):
    steps = _run(_spec(caps=[("co2_max_annual", b64(2190.0)), ("fee_above_co2_max_annual", b64(20.0))],
                       coal_price=[10.0, 10.0, 100.0, 100.0], rolling=True), tmp_path)
    assert len(steps) == 4
    assert _costs(steps) == pytest.approx([50.0, 75.0, 100.0, 60.0], rel=1e-9)
    settled = _report(tmp_path).filter(pl.col("family") == "annual CO2 cap")
    assert settled["deviation"].to_list() == pytest.approx([1.0], abs=1e-9)
    assert settled["cost"].to_list() == pytest.approx([20.0], abs=1e-7)


# ---------------------------------------------------------------------------
# 3. Cumulative cap


@pytest.mark.parametrize("fee, cost", [(20.0, 80.0), (50.0, 100.0)])
def test_cumulative_cap_with_a_fee(tmp_path, fee, cost):
    steps = _run(_spec(caps=[("co2_max_cumulative", b64(4380.0)), ("fee_above_co2_max_cumulative", b64(fee))]),
                 tmp_path)
    assert _costs(steps) == pytest.approx([cost], rel=1e-9)
    settled = _report(tmp_path).filter(pl.col("family") == "cumulative CO2 cap")
    excess = 4380.0 if fee == 20.0 else 0.0
    assert settled.select("entity", "tier", "level", "period").rows() == [("co2g", "1", "settled", "p1")]
    assert settled["deviation"].to_list() == pytest.approx([excess], abs=1e-6)
    assert settled["cost"].to_list() == pytest.approx([excess * fee], abs=1e-5)


def test_cumulative_cap_with_a_fee_ladder(tmp_path):
    steps = _run(_spec(caps=[("co2_max_cumulative", b64(4380.0)),
                             ("fee_above_co2_max_cumulative", ladder([("tier1", 5.0, 2190.0), ("tier2", 50.0, None)]))]), tmp_path)
    assert _costs(steps) == pytest.approx([75.0], rel=1e-9)
    settled = _report(tmp_path).filter(pl.col("family") == "cumulative CO2 cap").sort("tier")
    assert settled["deviation"].to_list() == pytest.approx([2190.0, 0.0], abs=1e-6)
    assert settled["cost"].to_list() == pytest.approx([10950.0, 0.0], abs=1e-5)


def test_cumulative_cap_results(tmp_path):
    """Case 3 (fee 20) in the results: the total's settled 4380 represented tonnes over 1 year, 87 600 CUR/a."""
    from tests.engine._unit_db import write_run_outputs

    steps = scm.run_spec(_spec(caps=[("co2_max_cumulative", b64(4380.0)),
                                     ("fee_above_co2_max_cumulative", b64(20.0))]), tmp_path)[1]
    out = tmp_path / "out"
    out.mkdir()
    pq = write_run_outputs(steps, tmp_path / "w", "base", out)
    d = pl.read_parquet(pq / "group_fee_d_glstp.parquet")
    (dev,) = [c for c in d.columns if "'deviation'" in c and "'cumulative'" in c]
    assert d[dev].to_list() == pytest.approx([4380.0], rel=1e-9)
    annual = pl.read_parquet(pq / "annualized_costs_d_p.parquet")
    (line,) = [c for c in annual.columns if "'CO2 fee'" in c]
    assert annual[line].to_list() == pytest.approx([87600.0 / 1e6], rel=1e-9)


# ---------------------------------------------------------------------------
# 4. Ladder


@pytest.mark.parametrize("tiers", [[("tier1", 0.0, 2190.0), ("tier2", 50.0, None)], [("tier1", 0.0, 2190.0)]],
                         ids=["dead_band_then_fee", "dead_band_alone"])
def test_period_ladder(tmp_path, tiers):
    steps = _run(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", ladder(tiers))]), tmp_path)
    assert _costs(steps) == pytest.approx([70.0], rel=1e-9)
    assert sum(_coal(steps[0])) == pytest.approx(3.0, abs=1e-9)
    settled = _report(tmp_path).filter(pl.col("family") == "annual CO2 cap").sort("tier")
    assert dict(zip(settled["tier"], settled["deviation"])) == pytest.approx(
        {"tier1": 1.0, **({"tier2": 0.0} if len(tiers) == 2 else {})}, abs=1e-9)


# ---------------------------------------------------------------------------
# 5. Nested cap_from_upper_level


def test_nested_lower_solve_follows_a_plan_that_paid_the_fee(tmp_path):
    from flextool.engine.output._priced_limits_report import read_priced_limits_parts

    built, steps = scm.run_spec(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", b64(20.0))], nested=True),
                                tmp_path)
    names = list(steps)
    assert names[0] == "up" and len(names) == 5, names
    up = steps["up"]
    assert up.solution.obj / FACTOR == pytest.approx(80.0, rel=1e-9)   # the upper plan pays for 2 t
    lower = [steps[n] for n in names[1:]]
    for step in lower:
        assert step.solution.optimal
    assert [s.solution.obj / FACTOR for s in lower] == pytest.approx([20.0, 20.0, 20.0, 10.0], rel=1e-9)
    settled = read_priced_limits_parts(tmp_path / "w" / "output_raw").filter(pl.col("family") == "annual CO2 cap")
    assert settled["deviation"].to_list() == pytest.approx([2.0], abs=1e-9)
    assert settled["cost"].to_list() == pytest.approx([40.0], abs=1e-7)


# ---------------------------------------------------------------------------
# 6. Shapes and checks


@pytest.mark.parametrize("shape", ["period", "one_tier_ladder"])
def test_period_map_and_one_tier_ladder_equal_the_constant(tmp_path, shape):
    other = {"period": b64(pmap([("p1", 20.0)], index_name="period"), "map"),
             "one_tier_ladder": ladder([("1", 20.0, None)])}[shape]
    for rolling in (False, True):
        ref = _run(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", b64(20.0))], rolling=rolling),
                   tmp_path / f"c{rolling}")
        twin = _run(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", other)], rolling=rolling),
                    tmp_path / f"m{rolling}")
        assert len(ref) == len(twin) == (4 if rolling else 1)
        for a, b in zip(ref, twin):
            lp = lp_by_name(a.flex_data)
            assert any(c.startswith("vq_co2_max_annual[") for c in lp[1])
            assert lp == lp_by_name(b.flex_data)


def test_time_series_fee_is_an_error(tmp_path):
    from flextool.engine.input._solve_state import FlexToolConfigError

    fee = b64(pmap([(t, 20.0) for t in STEPS], index_name="time"), "map")
    with pytest.raises(FlexToolConfigError, match="cannot vary over time"):
        _run(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", fee)]), tmp_path)


def test_negative_fee_is_an_error(tmp_path):
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match="a fee must be 0 or more"):
        _run(_spec(caps=[("co2_max_cumulative", b64(4380.0)), ("fee_above_co2_max_cumulative", b64(-1.0))]), tmp_path)


def test_fee_zero_warns(tmp_path, coded_log):
    """Fee 0 frees the cap (coal throughout: 40) and warns W-0656 naming the group."""
    steps = _run(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", b64(0.0))]), tmp_path)
    assert _costs(steps) == pytest.approx([40.0], rel=1e-9)
    assert utf8(steps[0].flex_data.p_co2_fee_above_max_annual.frame)["value"].to_list() == [0.0]
    log = coded_log()
    assert log.count("[W-0656]") == 1 and "co2g" in log


def _per_period(shape: str, period: str) -> list:
    """Fee 20 under one period key: a period map, or a one-tier ladder period -> tier -> price."""
    if shape == "period":
        return b64(pmap([(period, 20.0)], index_name="period"), "map")
    tier = {"type": "map", "index_type": "str", "data": [["price", 20.0]]}
    return b64({"index_type": "str", "index_name": "period", "data": [
        [period, {"type": "map", "index_type": "str", "index_name": "tier", "data": [["1", tier]]}]]}, "map")


@pytest.mark.parametrize("shape", ["period", "ladder"])
def test_per_period_fee_without_the_solve_period_has_no_fee_there(tmp_path, shape):
    """A per-period fee (map or ladder) keyed only by p0 (a period of ``model.periods_available``, not of the solve)
    gives p1 no value: no fee there, the cap stays hard (compliance_fees.md, "Not set ... no fee").  The LP is the
    one without a fee, no ``vq_co2_max_annual`` column, and the cost the hard cap's 100 (case 1)."""

    def spec(caps):
        s = _spec(caps=caps)
        s["parameter_values"].append(["model", "flextool", "periods_available", b64(["p0", "p1"]), "init"])
        return s

    hard = _run(spec([PERIOD_CAP]), tmp_path / "hard")
    gap = _run(spec([PERIOD_CAP, ("fee_above_co2_max_annual", _per_period(shape, "p0"))]), tmp_path / "gap")
    assert _costs(gap) == pytest.approx([100.0], rel=1e-9)
    lp = lp_by_name(gap[0].flex_data)
    assert not any(c.startswith("vq_co2_max_annual[") for c in lp[1])
    assert lp == lp_by_name(hard[0].flex_data)


@pytest.mark.parametrize("shape", ["period", "ladder"])
def test_per_period_fee_with_a_mistyped_period_is_an_error(tmp_path, shape):
    from flextool.engine.input._solve_state import FlexToolConfigError

    fee = _per_period(shape, "q1")
    with pytest.raises(FlexToolConfigError, match="map key 'q1' is not a period. Did you mean 'p1'"):
        _run(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", fee)]), tmp_path)


# ---------------------------------------------------------------------------
# 7. A zero cumulative cap


@pytest.mark.parametrize("kind", ["single", "rolling", "nested"])
def test_zero_cumulative_cap_is_a_cap(tmp_path, kind):
    """``co2_max_cumulative`` 0 (groups.md: only inf means no limit) allows no tonne: coal (10 CUR/MWh, 1 t/MWh) never
    runs, clean (40) carries the 1 MW demand, and every solve has its ``co2_max_cumulative`` row at 0 — the single
    solve, each roll of a rolling one (0 · f_d_k − 0 realized), and the upper solve of a nested pair whose rolling
    lower solve takes the plan (``cap_from_upper_level``).  Before, 0 read as "no cap": no row, coal 1 MW."""

    steps = _run(_spec(caps=[("co2_max_cumulative", b64(0.0))], rolling=kind == "rolling", nested=kind == "nested"),
                 tmp_path)
    assert len(steps) == {"single": 1, "rolling": 4, "nested": 5}[kind]
    for step in steps:
        assert step.solution.optimal
        assert all(v == pytest.approx(0.0, abs=1e-9) for v in _coal(step)), _coal(step)
    for step in steps if kind != "nested" else steps[:1]:
        rows = {nm: (lo, hi) for nm, (lo, hi, _t) in lp_by_name(step.flex_data)[0].items()
                if nm.startswith("co2_max_cumulative[")}
        assert rows == {"co2_max_cumulative[co2g,p1]": (-float("inf"), pytest.approx(0.0, abs=1e-12))}, rows
    if kind == "single":
        assert _costs(steps) == pytest.approx([160.0], rel=1e-9)

def _chain_two_periods(spec: dict) -> dict:
    """*spec* as a chain: periods p1 (t01-t02) and p2 (t03-t04), 1 year each; ``s1`` and ``s2`` both hold p1 and p2,
    ``s1`` realizes p1, ``s2`` p2 (whole periods per solve)."""
    spec["entities"] = [e for e in spec["entities"] if e[0] != "solve"] + [
        ["solve", "s1", None], ["solve", "s2", None], ["timeset", "ts_a", None], ["timeset", "ts_b", None]]
    values = [v for v in spec["parameter_values"] if v[0] != "solve" and not (v[0] == "model" and v[2] == "solves")]
    for name, start in (("ts_a", "t01"), ("ts_b", "t03")):
        values += [["timeset", name, "timeline", b64("tl", "str"), "init"],
                   ["timeset", name, "timeset_duration", b64(pmap([(start, 2.0)], index_name="time"), "map"), "init"]]
    for solve, period in (("s1", "p1"), ("s2", "p2")):
        values += [["solve", solve, par, val, "init"] for par, val in (
            ("solve_mode", b64("single_solve", "str")),
            ("period_timeset", b64(pmap([("p1", "ts_a"), ("p2", "ts_b")], index_name="period"), "map")),
            ("realized_periods", b64([period])),
            ("years_represented", b64(pmap([("p1", 1.0), ("p2", 1.0)], index_name="period"), "map")))]
    values.append(["model", "flextool", "solves", b64(["s1", "s2"]), "init"])
    spec["parameter_values"] = values
    return spec


def test_cumulative_cap_chain_is_settled_against_the_reached_horizon(tmp_path):
    """Chain of two solves (:func:`_chain_two_periods`), ``co2_max_cumulative`` 2190 t, fee 20, coal 10 in p1 and 100 in
    p2 (clean 40 is cheaper than coal there with or without the fee).  p1 burns coal: 2 t over its 2 h, represented
    2 · 8760 / 2 = 8760 t (years 1 / share 2/8760); p2 emits nothing.  After s2 the whole horizon is reached (F = 1,
    as s2's own row has it): excess 8760 − 2190 = 6570 t, 131 400 CUR, spread by years 3285 t / 65 700 CUR on each
    period; the cost line ``CO2 fee`` 0.0657 M CUR per period (years_represented 1)."""
    from tests.engine._unit_db import write_run_outputs

    spec = _chain_two_periods(_spec(caps=[("co2_max_cumulative", b64(2190.0)),
                                          ("fee_above_co2_max_cumulative", b64(20.0))],
                                    coal_price=[10.0, 10.0, 100.0, 100.0]))
    steps = scm.run_spec(spec, tmp_path)[1]
    assert list(steps) == ["s1", "s2"]
    assert steps["s2"].flex_data.run_periods["reached"].to_list() == pytest.approx([1.0, 1.0])
    settled = _report(tmp_path).filter(pl.col("family") == "cumulative CO2 cap").sort("period")
    assert settled["solve"].to_list() == ["s2", "s2"]
    assert dict(zip(settled["period"], settled["deviation"])) == pytest.approx({"p1": 3285.0, "p2": 3285.0})
    assert dict(zip(settled["period"], settled["cost"])) == pytest.approx({"p1": 65700.0, "p2": 65700.0})
    out = tmp_path / "out"
    out.mkdir()
    pq = write_run_outputs(steps, tmp_path / "w", "base", out)
    annual = pl.read_parquet(pq / "annualized_costs_d_p.parquet")
    (line,) = [c for c in annual.columns if "'CO2 fee'" in c]
    assert annual[line].to_list() == pytest.approx([0.0657, 0.0657], rel=1e-9)


def test_total_weight_counts_a_split_period_once():
    """A split realization roll's leaf holds the base period p1 (the jump) and its branch period p1_f (the tail) as
    one calendar period, plus p2_f: p1 years 5 / inflation_op 4.5, p2 years 5 / inflation_op 3.0 (the branch periods
    inherit their period's values), branch weights 1, 0.5, 0.5.  The objective weight of the leaf's total row is
    P · Σ inflation_op / Σ years over the calendar periods: 0.5 · (4.5 + 3.0) / (5 + 5) = 0.375 (counting p1 twice:
    0.5 · 12 / 15 = 0.4)."""
    from types import SimpleNamespace

    from polar_high import Param

    from flextool.engine.model.core._co2 import TotalLimits, _co2_cumulative_fee_weight

    def per_d(values: dict) -> Param:
        return Param(("d",), pl.DataFrame({"d": list(values), "value": list(values.values())}))

    periods = ["p1", "p1_f", "p2_f"]
    d = SimpleNamespace(
        dt=pl.DataFrame({"d": periods, "t": ["t1", "t2", "t3"]}),
        p_step_duration=Param(("d", "t"), pl.DataFrame({"d": periods, "t": ["t1", "t2", "t3"], "value": [1.0] * 3})),
        p_inflation_op=per_d({"p1": 4.5, "p1_f": 4.5, "p2_f": 3.0}),
        pd_branch_weight=per_d({"p1": 1.0, "p1_f": 0.5, "p2_f": 0.5}),
        p_years_represented_d=per_d({"p1": 5.0, "p1_f": 5.0, "p2_f": 5.0}),
        d_leaf=pl.DataFrame({"d": periods, "leaf": ["L"] * 3}),
        period_branch_full=pl.DataFrame({"d": ["p1", "p1", "p2", "p2"], "b": ["p1", "p1_f", "p2", "p2_f"]}))
    whole = TotalLimits(right={}, realized={}, spans={"co2g": ("p1", "p2")}, reached={"co2g": 1.0}, counted={}, order={"co2g": ["p1", "p2"]})
    weight = _co2_cumulative_fee_weight(SimpleNamespace(d=d), pl.DataFrame({"g": ["co2g"], "leaf": ["L"], "value": [1.0]}), whole)
    assert weight.frame["value"].to_list() == pytest.approx([0.375], rel=1e-12)


# ---------------------------------------------------------------------------
# 7. Stochastic: one total row per scenario path, each priced with its probability


@pytest.fixture(scope="module")
def stoch_runs(tmp_path_factory) -> dict:
    """``tests/test_stochastic_co2_cumulative_price``'s model (two identical forecasts, weights 0.25 / 0.75, and its
    deterministic control) with ``fee_above_co2_max_cumulative`` 40 < the 60 CUR/t abatement cost: base runs fully."""
    import json

    from flextool.engine import run_chain_from_db
    from tests.test_stochastic_co2_cumulative_price import _fixture

    tmp = tmp_path_factory.mktemp("pld_co2_stoch")
    path = _fixture(tmp)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["parameter_values"].append(["group", "co2g", "fee_above_co2_max_cumulative", b64(40.0, "float"), "co2"])
    url = new_db(tmp / "stoch_co2_fee.sqlite", data)
    return {scen: run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp(f"pld_{scen}"),
                                    keep_solutions=True)
            for scen in ("co2_det", "co2_stoch")}


def test_stochastic_total_rows_are_priced_by_path_probability(stoch_runs):
    """The deterministic row's deviation costs fee · Σ_d inflation_op / Σ_d years_represented in the objective (OBJ
    co2_fee, F = 1, the LP built unscaled); each path's (``co2_max_cumulative_path``) the same times its probability,
    0.25 for ``high`` and 0.75 for ``low``.  Identical forecasts: the stochastic objective is the deterministic one."""

    det = list(stoch_runs["co2_det"].values())[-1]
    stoch = [s for s in stoch_runs["co2_stoch"].values() if "__realized_dispatch" not in s.solve_name][-1]
    assert stoch.solution.obj == pytest.approx(det.solution.obj, rel=1e-7)
    fd = det.flex_data
    per_year = 40.0 * utf8(fd.p_inflation_op.frame)["value"].sum() / utf8(fd.p_years_represented_d.frame)["value"].sum()
    det_cols = {c: cost for c, (_lower, _upper, cost) in lp_by_name(fd)[1].items() if c.startswith("vq_co2_max_cumulative")}
    assert det_cols == pytest.approx({"vq_co2_max_cumulative[co2g,1]": per_year}, rel=1e-9)
    path_cols = {c: cost for c, (_lower, _upper, cost) in lp_by_name(stoch.flex_data)[1].items()
                 if c.startswith("vq_co2_max_cumulative")}
    assert path_cols == pytest.approx({"vq_co2_max_cumulative_path[co2g,high,1]": 0.25 * per_year,
                                       "vq_co2_max_cumulative_path[co2g,low,1]": 0.75 * per_year}, rel=1e-9)


# ---------------------------------------------------------------------------
# 8. A chain whose solves split one period (item 1071)


def _chain_split_period(spec: dict) -> dict:
    """*spec* as a chain whose solves each realize a part of p1: ``s1`` on t01-t02 and ``s2`` on t03-t04, 1 year.
    The run realizes the 4 h of p1, so every hour of p1 weighs 8760 / 4 = 2190 in both solves (FACTOR), and the
    results annualise p1 over its 4 h."""
    spec["entities"] = [e for e in spec["entities"] if e[0] != "solve"] + [
        ["solve", "s1", None], ["solve", "s2", None], ["timeset", "ts_a", None], ["timeset", "ts_b", None]]
    values = [v for v in spec["parameter_values"] if v[0] != "solve" and not (v[0] == "model" and v[2] == "solves")]
    for name, start in (("ts_a", "t01"), ("ts_b", "t03")):
        values += [["timeset", name, "timeline", b64("tl", "str"), "init"],
                   ["timeset", name, "timeset_duration", b64(pmap([(start, 2.0)], index_name="time"), "map"), "init"]]
    for solve, timeset in (("s1", "ts_a"), ("s2", "ts_b")):
        values += [["solve", solve, par, val, "init"] for par, val in (
            ("solve_mode", b64("single_solve", "str")),
            ("period_timeset", b64(pmap([("p1", timeset)], index_name="period"), "map")),
            ("realized_periods", b64(["p1"])),
            ("years_represented", b64(pmap([("p1", 1.0)], index_name="period"), "map")))]
    values.append(["model", "flextool", "solves", b64(["s1", "s2"]), "init"])
    spec["parameter_values"] = values
    return spec


def _annual_line(pq, name: str) -> list[float]:
    annual = pl.read_parquet(pq / "annualized_costs_d_p.parquet")
    (line,) = [c for c in annual.columns if f"'{name}'" in c]
    return annual[line].to_list()


def test_split_period_chain_period_cap(tmp_path):
    """``co2_max_annual`` 2190 t/a (1 t over the 4 h of p1), fee 20, coal {10, 10, 100, 100}.  s1 (t01-t02): share
    reached 2/4, 0.5 t allowed; coal in both hours (10 + 20 < 40): 2 t, 1.5 t over: 20 + 30 = 50.  s2 (t03-t04):
    allowed 1 − 2 = −1 t, coal 100 > clean 40: clean 80, the realized 1 t over is sunk: 80 + 20 = 100.  Settled 1 t,
    20 CUR.  Results over the 4 h: other operational 80 · 2190 = 0.1752 M, commodity 20 · 2190 = 0.0438 M, CO2 fee
    20 · 2190 = 0.0438 M; the fee table 1 t · 2190 = 2190 t/a and 43 800 CUR/a.  (Before: each solve weighed its
    2 h as the period, 4380: objectives 219 000 / 438 000, other operational 0.3504, the fee table 4380 t/a.)"""
    from tests.engine._unit_db import write_run_outputs

    spec = _chain_split_period(_spec(caps=[("co2_max_annual", b64(2190.0)),
                                           ("fee_above_co2_max_annual", b64(20.0))],
                                     coal_price=[10.0, 10.0, 100.0, 100.0]))
    steps = scm.run_spec(spec, tmp_path)[1]
    assert list(steps) == ["s1", "s2"]
    assert _costs(steps.values()) == pytest.approx([50.0, 100.0], rel=1e-9)
    assert [c for s in steps.values() for c in _coal(s)] == pytest.approx([1.0, 1.0, 0.0, 0.0], abs=1e-9)
    settled = _report(tmp_path).filter(pl.col("family") == "annual CO2 cap")
    assert settled["solve"].to_list() == ["s2"]
    assert settled["deviation"].to_list() == pytest.approx([1.0], abs=1e-9)
    assert settled["cost"].to_list() == pytest.approx([20.0], abs=1e-7)
    out = tmp_path / "out"
    out.mkdir()
    pq = write_run_outputs(steps, tmp_path / "w", "base", out)
    assert _annual_line(pq, "other operational") == pytest.approx([0.1752], rel=1e-9)
    assert _annual_line(pq, "commodity_cost") == pytest.approx([0.0438], rel=1e-9)
    assert _annual_line(pq, "CO2 fee") == pytest.approx([0.0438], rel=1e-9)
    d = pl.read_parquet(pq / "group_fee_d_glstp.parquet")
    (dev,) = [c for c in d.columns if "'deviation'" in c]
    (cost,) = [c for c in d.columns if "'cost'" in c]
    assert d[dev].to_list() == pytest.approx([2190.0], rel=1e-9)
    assert d[cost].to_list() == pytest.approx([43800.0], rel=1e-9)


def test_split_period_chain_cumulative_cap(tmp_path, monkeypatch):
    """``co2_max_cumulative`` 2190 t (represented: 1 t over the 4 h of p1, years 1), fee 20, coal {10, 10, 100, 100}.
    s1: horizon reached 2/4, budget 1095; coal in both hours, 2 t represented 2 · 2190 = 4380: 50 as in the period
    case.  s2: budget 2190 − 4380 = −2190, clean: 80 + 20 = 100.  Settled excess 4380 − 2190 = 2190 represented t,
    43 800 CUR, on p1; the cost line ``CO2 fee`` 0.0438 M.  (Before: s1's 2 t weighed 4380 each, the excess 6570.)"""
    from tests.engine._unit_db import write_run_outputs

    spec = _chain_split_period(_spec(caps=[("co2_max_cumulative", b64(2190.0)),
                                           ("fee_above_co2_max_cumulative", b64(20.0))],
                                     coal_price=[10.0, 10.0, 100.0, 100.0]))
    totals = record_totals(monkeypatch)
    steps = scm.run_spec(spec, tmp_path)[1]
    assert _costs(steps.values()) == pytest.approx([50.0, 100.0], rel=1e-9)
    carried = totals["s1"][K.HANDOFF_CUMULATIVE_CO2].select("period", "value", "represented").rows()
    assert carried == [("p1", pytest.approx(2.0, abs=1e-9), pytest.approx(4380.0, rel=1e-9))]
    settled = _report(tmp_path).filter(pl.col("family") == "cumulative CO2 cap")
    assert settled.select("solve", "period").rows() == [("s2", "p1")]
    assert settled["deviation"].to_list() == pytest.approx([2190.0], rel=1e-9)
    assert settled["cost"].to_list() == pytest.approx([43800.0], rel=1e-9)
    out = tmp_path / "out"
    out.mkdir()
    pq = write_run_outputs(steps, tmp_path / "w", "base", out)
    assert _annual_line(pq, "CO2 fee") == pytest.approx([0.0438], rel=1e-9)


def test_split_period_chain_writes_pro_rata_period_total_rows(tmp_path):
    """A ``period_total`` user constraint (coal output <= 1e6 MWh a year) on the split chain: s1 and s2 each hold 2 of
    the 4 h of p1 (period share 4 / 8760, w = 2190), so each writes the row for the part reached, less what s1
    realized (as co2_max_annual): s1 f = 2 / 4 → 2190·Σ coal ≤ 5e5; s2 f = (2 realized + 2) / 4 = 1 →
    2190·Σ coal ≤ 1e6 − 2190·R, R the coal s1 realized (MWh)."""
    from tests.engine._lp_rows import row_bounds
    from tests.engine._unit_db import build

    spec = _chain_split_period(_spec(caps=[PERIOD_CAP]))
    spec["entities"].append(["constraint", "coal_cap", None])
    coef = b64({"index_type": "str", "index_name": "constraint", "data": [["coal_cap", 1.0]]}, "map")
    spec["parameter_values"] += [
        ["constraint", "coal_cap", "sense", b64("less_than", "str"), "init"],
        ["constraint", "coal_cap", "constant", b64(1e6), "init"],
        ["constraint", "coal_cap", "constraint_period_method", b64("period_total", "str"), "init"],
        ["unit__outputNode", ["coal_u", "elec"], "constraint_flow_coeff", coef, "init"]]
    s1, s2 = _run(spec, tmp_path)
    family = "process_constraint_less_than_period_total"
    row = f"{family}[coal_cap,p1]"
    assert row_bounds(build(s1.flex_data), family, "coal_cap,")[row][1] == pytest.approx(5e5, rel=1e-12)
    realized = sum(_coal(s1))
    assert row_bounds(build(s2.flex_data), family, "coal_cap,")[row][1] == pytest.approx(1e6 - 2190.0 * realized,
                                                                                         rel=1e-9)
