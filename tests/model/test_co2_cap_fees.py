"""Compliance fees on the CO2 caps (priced limits): ``group.fee_above_co2_max_annual`` / ``fee_above_co2_max_cumulative``.

Model (:func:`_spec`): 1 h steps t01-t04, one period p1 of 4 h, ``years_represented`` 1, no discounting.  Node
``elec`` has demand 1 MW.  ``coal_u`` (10 MW, efficiency 1) burns coal from the commodity node ``coal_n`` (price 10
CUR/MWh unless a case says otherwise, ``co2_content`` 1 t/MWh): 1 t of CO2 per MWh of electricity.  ``clean`` (10
MW) costs 40 CUR/MWh and emits nothing, so cutting a tonne costs 30 CUR.  Group ``co2g`` holds ``coal_n``.  A solve
over the 4 h period weighs a step's cost by 8760 / 4 = 2190 (the objective / 2190 is the cost of the 4 h in CUR); a
cap of r t/a allows r · 4 / 8760 t in the period (4380 t/a: 2 t, an average of 0.5 MW of coal).  The single solves
stand side by side in one model (:data:`CASES`, each a system of its own).  The shapes of a fee: ``test_fee_shapes.py``.
Expected values by hand:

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

import ast
from types import SimpleNamespace

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.process_outputs.roll_store import StoredRolls
from flextool.engine.preprocess import _provider_keys as K
from tests._support.coded_warnings import capture_coded
from tests._support.provider import record_totals
from tests.db_utils import b64, new_db
from tests.engine import _solve_copy_models as scm
from tests.engine._lp_rows import assert_same_part, lp_by_name
from tests.engine._unit_db import utf8, write_run_outputs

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

    return read_priced_limits_parts(StoredRolls(folder / "w" / "output_raw"))


PERIOD_CAP = ("co2_max_annual", b64(4380.0))


# ---------------------------------------------------------------------------
# 1, 3, 4. Single solves


def _per_period(shape: str, period: str) -> list:
    """Fee 20 under one period key: a period map, or a one-tier ladder period -> tier -> price."""
    if shape == "period":
        return b64(pmap([(period, 20.0)], index_name="period"), "map")
    tier = {"type": "map", "index_type": "str", "data": [["price", 20.0]]}
    return b64({"index_type": "str", "index_name": "period", "data": [
        [period, {"type": "map", "index_type": "str", "index_name": "tier", "data": [["1", tier]]}]]}, "map")


def _annual(*fee) -> list:
    return [PERIOD_CAP, *(("fee_above_co2_max_annual", value) for value in fee)]


def _cumulative(fee) -> list:
    return [("co2_max_cumulative", b64(4380.0)), ("fee_above_co2_max_cumulative", fee)]


#: case -> (the caps and fees, coal's MWh over the 4 h, {tier: (tonnes above the cap, CUR)}: of the period, or for the
#: cumulative cap those that the year stands for, CUR of the 4 h).  ``zero_cap``: no tonne, clean 4 MWh.  ``fee_0`` frees
#: the cap.  ``gap_map`` / ``gap_ladder``: a fee per period keyed by p0 only (a period of ``model.periods_available``, not
#: of the solve) gives p1 no fee, so its cap stays hard (compliance_fees.md, "Not set ... no fee") like ``hard``'s.
CASES = {
    "ets_20": (_annual(b64(20.0)), 4.0, {"1": (2.0, 40.0)}, 80.0),
    "ets_50": (_annual(b64(50.0)), 2.0, {"1": (0.0, 0.0)}, 100.0),
    "dead_band_then_fee": (_annual(ladder([("tier1", 0.0, 2190.0), ("tier2", 50.0, None)])), 3.0,
                           {"tier1": (1.0, 0.0), "tier2": (0.0, 0.0)}, 70.0),
    "dead_band_alone": (_annual(ladder([("tier1", 0.0, 2190.0)])), 3.0, {"tier1": (1.0, 0.0)}, 70.0),
    "fee_0": (_annual(b64(0.0)), 4.0, {"1": (2.0, 0.0)}, 40.0),
    "hard": (_annual(), 2.0, {}, 100.0),
    "gap_map": (_annual(_per_period("period", "p0")), 2.0, {}, 100.0),
    "gap_ladder": (_annual(_per_period("ladder", "p0")), 2.0, {}, 100.0),
    "total_20": (_cumulative(b64(20.0)), 4.0, {"1": (4380.0, 87_600.0)}, 80.0),
    "total_50": (_cumulative(b64(50.0)), 2.0, {"1": (0.0, 0.0)}, 100.0),
    "total_ladder": (_cumulative(ladder([("tier1", 5.0, 2190.0), ("tier2", 50.0, None)])), 3.0,
                     {"tier1": (2190.0, 10_950.0), "tier2": (0.0, 0.0)}, 75.0),
    "zero_cap": ([("co2_max_cumulative", b64(0.0))], 0.0, {}, 160.0),
}
#: The fees of the 4 h, CUR: ets_20 40, total_20 40, total_ladder 5.
ALL_FEES = 85.0


@pytest.fixture(scope="module")
def fees(tmp_path_factory) -> SimpleNamespace:
    """:data:`CASES` solved: the step, the report, the parquet results, the lines of the summary and the warnings."""
    folder = tmp_path_factory.mktemp("co2_fees")
    spec = scm.side_by_side({case: _spec(caps=caps) for case, (caps, *_) in CASES.items()},
                            ("elec", "coal_n", "clean", "coal_u", "co2g"))
    spec["parameter_values"].append(["model", "flextool", "periods_available", b64(["p0", "p1"]), "init"])
    with capture_coded() as warnings:
        _built, steps = scm.run_spec(spec, folder)
    (step,) = steps.values()
    out = folder / "out"
    out.mkdir()
    results = write_run_outputs(steps, folder / "w", "base", out, write_methods=("parquet", "csv"))
    (summary,) = out.rglob("summary_solve.csv")
    return SimpleNamespace(step=step, report=_report(folder), results=results, warnings=warnings,
                           summary=summary.read_text(encoding="utf-8"))


def _of_case(step, unit: str, case: str) -> list[float]:
    frame = utf8(step.solution.value("v_flow")).filter((pl.col("p") == f"{unit}_{case}") & (pl.col("sink") == f"elec_{case}"))
    return [v * 10.0 for v in frame.sort("t")["value"].to_list()]


@pytest.mark.parametrize("case", list(CASES))
def test_the_cheaper_of_the_fee_and_abatement(fees, case) -> None:
    """The flows and the report's settled excess, and with them the cost of the 4 h: coal 10, clean 40 and the fees (a
    year's fee of the cumulative cap over 8760 / 4)."""
    caps, coal, excess, cost = CASES[case]
    burnt, clean = (sum(_of_case(fees.step, unit, case)) for unit in ("coal_u", "clean"))
    assert (burnt, clean) == pytest.approx((coal, 4.0 - coal), abs=1e-9)
    annual = caps[0][0] == "co2_max_annual"
    rows = fees.report.filter(pl.col("entity") == f"co2g_{case}")
    assert set(rows.select("family", "side", "level", "period").iter_rows()) == (
        {(f"{'annual' if annual else 'cumulative'} CO2 cap", "above", "settled", "p1")} if excess else set())
    assert {t: (tonnes, cur) for t, tonnes, cur in rows.select("tier", "deviation", "cost").iter_rows()} == {
        t: pytest.approx(v, abs=1e-5) for t, v in excess.items()}
    paid = rows["cost"].sum() / (1.0 if annual else FACTOR)
    assert 10.0 * burnt + 40.0 * clean + paid == pytest.approx(cost, rel=1e-9)


def test_the_objective_is_the_sum_of_the_cases(fees) -> None:
    assert fees.step.solution.obj / FACTOR == pytest.approx(sum(spec[3] for spec in CASES.values()), rel=1e-9)


def test_a_fee_of_zero_warns(fees) -> None:
    assert fees.warnings.names("W-0656") == ["co2g_fee_0"]


def test_without_a_fee_in_the_solves_period_the_model_is_the_one_without_a_fee(fees) -> None:
    lp = lp_by_name(fees.step.flex_data)
    assert not [col for col in lp[1] if col.startswith("vq_co2_max_annual[") and "co2g_gap" in col]
    for case in ("gap_map", "gap_ladder"):
        assert_same_part(lp, f"_{case}", "_hard")


def test_a_cumulative_cap_of_zero_has_its_row(fees) -> None:
    rows = {name: (lower, upper) for name, (lower, upper, _terms) in lp_by_name(fees.step.flex_data)[0].items()
            if "co2g_zero_cap" in name}
    assert rows == {"co2_max_cumulative[co2g_zero_cap,p1]": (-float("inf"), pytest.approx(0.0, abs=1e-12))}


def test_the_results_of_the_fees(fees) -> None:
    """The CO2 price is the fee when the cap is broken (else the abatement cost); the fee table ``group_fee_d_glstp`` has a
    year's tonnes and CUR: 2 t · 2190 = 4380 t/a and 40 · 2190 = 87 600 CUR/a of the annual cap, the total's settled 4380
    represented tonnes over 1 year; the cost line ``CO2 fee`` all of them."""
    price = pl.read_parquet(fees.results / "co2_price_annual_d_g.parquet")
    for case, value in (("ets_20", 20.0), ("ets_50", 30.0)):
        (col,) = [c for c in price.columns if f"co2g_{case}" in c]
        assert price[col].to_list() == pytest.approx([value], rel=1e-6), case
    table = pl.read_parquet(fees.results / "group_fee_d_glstp.parquet")
    for case, limit, tonnes, cur in (("ets_20", "annual", 4380.0, 87_600.0), ("ets_50", "annual", 0.0, 0.0),
                                     ("total_20", "cumulative", 4380.0, 87_600.0)):
        assert {ast.literal_eval(c): table[c].to_list() for c in table.columns if f"'co2g_{case}'" in c} == {
            ("base", f"co2g_{case}", limit, "above", "1", "deviation"): pytest.approx([tonnes], abs=1e-6),
            ("base", f"co2g_{case}", limit, "above", "1", "cost"): pytest.approx([cur], abs=1e-5)}, case
    assert _annual_line(fees.results, "CO2 fee") == pytest.approx([ALL_FEES * FACTOR / 1e6], rel=1e-9)


def test_summary_solve_lists_the_fees(fees) -> None:
    """``summary_solve.csv`` in M CUR: the compliance fees, the operating costs without them, and their sum as the
    calculated total (no investment, no fixed costs, no slack)."""
    rows = {line.split(",")[0].strip('"'): float(line.split(",")[1]) for line in fees.summary.splitlines()
            if line.startswith('"') and "(M CUR)" in line.split(",")[0]}
    total = sum(spec[3] for spec in CASES.values())
    for name, cur in (("Compliance fees for realized periods", ALL_FEES), ("Operational costs for realized periods", total - ALL_FEES),
                      ("Total cost (calculated) full horizon", total)):
        assert rows[f"{name} (M CUR)"] == pytest.approx(cur * FACTOR / 1e6, rel=1e-9), name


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
    settled = read_priced_limits_parts(StoredRolls(tmp_path / "w" / "output_raw")).filter(pl.col("family") == "annual CO2 cap")
    assert settled["deviation"].to_list() == pytest.approx([2.0], abs=1e-9)
    assert settled["cost"].to_list() == pytest.approx([40.0], abs=1e-7)


# ---------------------------------------------------------------------------
# 6. Checks


def test_time_series_fee_is_an_error(tmp_path):
    fee = b64(pmap([(t, 20.0) for t in STEPS], index_name="time"), "map")
    with pytest.raises(FlexToolConfigError, match="cannot vary over time"):
        _run(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", fee)]), tmp_path)


def test_negative_fee_is_an_error(tmp_path):
    with pytest.raises(FlexToolConfigError, match="a fee must be 0 or more"):
        _run(_spec(caps=[("co2_max_cumulative", b64(4380.0)), ("fee_above_co2_max_cumulative", b64(-1.0))]), tmp_path)


@pytest.mark.parametrize("shape", ["period", "ladder"])
def test_per_period_fee_with_a_mistyped_period_is_an_error(tmp_path, shape):
    fee = _per_period(shape, "q1")
    with pytest.raises(FlexToolConfigError, match="map key 'q1' is not a period. Did you mean 'p1'"):
        _run(_spec(caps=[PERIOD_CAP, ("fee_above_co2_max_annual", fee)]), tmp_path)


# ---------------------------------------------------------------------------
# 7. A zero cumulative cap


@pytest.mark.parametrize("kind", ["rolling", "nested"])
def test_zero_cumulative_cap_is_a_cap(tmp_path, kind):
    """``co2_max_cumulative`` 0 (groups.md: only inf means no limit) allows no tonne: coal (10 CUR/MWh, 1 t/MWh) never
    runs, clean (40) carries the 1 MW demand, and every solve has its ``co2_max_cumulative`` row at 0 — the single
    solve (``zero_cap`` of :data:`CASES`), each roll of a rolling one (0 · f_d_k − 0 realized), and the upper solve of a nested pair whose rolling
    lower solve takes the plan (``cap_from_upper_level``).  Before, 0 read as "no cap": no row, coal 1 MW."""

    steps = _run(_spec(caps=[("co2_max_cumulative", b64(0.0))], rolling=kind == "rolling", nested=kind == "nested"),
                 tmp_path)
    assert len(steps) == {"rolling": 4, "nested": 5}[kind]
    for step in steps:
        assert step.solution.optimal
        assert all(v == pytest.approx(0.0, abs=1e-9) for v in _coal(step)), _coal(step)
    for step in steps if kind != "nested" else steps[:1]:
        rows = {nm: (lo, hi) for nm, (lo, hi, _t) in lp_by_name(step.flex_data)[0].items()
                if nm.startswith("co2_max_cumulative[")}
        assert rows == {"co2_max_cumulative[co2g,p1]": (-float("inf"), pytest.approx(0.0, abs=1e-12))}, rows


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
