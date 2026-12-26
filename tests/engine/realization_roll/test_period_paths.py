"""Period-level rows of a split realization roll sum the path: the base period's jump and one tail (design rev 7.1
§2.3, §8.1 T-pc / T-cw weighted; MR-b3).

The realization roll is wired, as in ``test_split_roll_lp``.  The model (``_base``): one period ``p1`` on
t01-t04 (1 h steps, ``years_represented`` 1, factor 8760 / 4 = 2190), a rolling ``within_solve`` solve with jump 2,
horizon 4: R_0 = ``p1`` t01-t02 (the jump, on the realized branch ``R``) + ``p1_A`` / ``p1_B`` t03-t04 (forecasts made
at t03, weight 0.5 each); R_1 = ``p1`` t03-t04 (the last roll, deterministic on ``R``).  Node ``elec`` (in the
stochastic group) has demand 1 MW per step on ``R``, 1 on ``A`` and 0 on ``B``; ``coal_u`` 10 EUR/MWh and ``gas`` 30.

Every period-level row on a path (``co2_max_period``, ``maxCumulative_flow_period``, ``nodeBalancePeriod_eq``,
``process_constraint_less_than_period_total``) is on a tail only and sums the jump cells too.  Every expected
value is derived by hand in the test's docstring.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.db_utils import b64
from tests.engine import _solve_copy_models as scm
from tests.engine._lp_rows import lp_snapshot
from tests.engine.realization_roll import test_split_roll_lp as sr

pmap = scm.pmap
STEPS = ("t01", "t02", "t03", "t04")


def _base(*, entities=(), active=(), values=(), demand_b: float = 0.0, gas_cost=30.0, coal: bool = True,
          coal_cost: float = 10.0) -> dict:
    demand = sr._series({"R": {"t01": {t: -1.0 for t in STEPS}},
                         "A": {"t03": {"t03": -1.0, "t04": -1.0}},
                         "B": {"t03": {"t03": -demand_b, "t04": -demand_b}}})
    fan = sr._fan([("A", {"t03": 0.5}, "no"), ("B", {"t03": 0.5}, "no"), ("R", {"t01": 0.0}, "yes")])
    ents = [["node", "elec", None], ["unit", "gas", None], ["unit__outputNode", ["gas", "elec"], None],
            ["group__node", ["sg", "elec"], None], *entities]
    act = [("node", "elec"), ("unit", "gas"), *active]
    vals = [*sr._node("elec", "balance", demand), *sr._unit("gas", "elec", 10.0, gas_cost), *values]
    if coal:
        ents += [["unit", "coal_u", None], ["unit__outputNode", ["coal_u", "elec"], None]]
        act.append(("unit", "coal_u"))
        vals += sr._unit("coal_u", "elec", 10.0, coal_cost)
    return sr._model(STEPS, jump=2, horizon=4, fan=fan, entities=ents, active=act, values=vals)


def _co2() -> dict:
    """``coal_u`` burns commodity ``coal`` (1 t/MWh, price 0) from node ``coal_n`` in group ``co2g``:
    ``co2_max_period`` 4380 t/a (4380 x 4 / 8760 = 2 t over the period)."""
    entities = [["node", "coal_n", None], ["commodity", "coal", None], ["commodity__node", ["coal", "coal_n"], None],
                ["unit__inputNode", ["coal_u", "coal_n"], None], ["group", "co2g", None],
                ["group__node", ["co2g", "coal_n"], None]]
    values = [["node", "coal_n", "node_type", b64("commodity", "str"), "init"],
              ["commodity", "coal", "co2_content", b64(1.0, "float"), "init"],
              ["commodity", "coal", "price", b64(0.0, "float"), "init"],
              ["group", "co2g", "co2_method", b64("period", "str"), "init"],
              ["group", "co2g", "co2_max_period", b64(pmap([("p1", 4380.0)], index_name="period"), "map"), "init"]]
    return _base(entities=entities, active=[("node", "coal_n")], values=values)


def _sum(frame, **keys) -> float:
    import polars as pl

    rows = frame.filter(*(pl.col(k).cast(pl.Utf8) == v for k, v in keys.items()))
    return float(rows["value"].sum())


def _rows_named(mps, family: str) -> dict:
    """``{row: {column: coefficient}}`` of the rows of ``family`` in the MPS file ``mps``."""
    lp = lp_snapshot().parse_mps(mps)
    out: dict = {r: {} for r in lp.rows if r.startswith(family + "[")}
    for (row, col), coef in lp.coefs.items():
        if row in out:
            out[row][col] = coef
    return out


def test_co2_cap_on_the_path(tmp_path, monkeypatch):
    """T-pc.  f_d_k[p1_A] = (0 realized + 2 jump h + 2 tail h) / 4 = 1, so each tail row caps the path at
    4380 x 1 t/a, i.e. (jump coal x + the tail's coal) x 8760 / 4 <= 4380: x + coal_A <= 2 (coal_B too).  Cost of R_0
    (before the factor): jump 10x + 30(2 - x) = 60 - 20x; tail A (weight 0.5, 2 MWh) coal 2 - x, gas x:
    0.5 x (20 - 10x + 30x) = 10 + 10x; B 0.  Total 70 - 10x -> x = 2: 50 -> 2190 x 50 = 109 500.  The realized jump
    burns 2 t, the carry; R_1 (f_d_k (2 + 2) / 4 = 1): 4380 - 2 x 8760 / 4 = 0 t/a left, gas only: 2 x 30 x 2190 =
    131 400.  (Path rows with f_d_k[p1_A] = 0.5, the tail's hours only: x + coal_A <= 1 -> x = 1, 2190 x 70 = 153 300;
    rows per name: x <= 1, coal_A <= 1 -> 2190 x 60 = 131 400.)"""
    built, steps, datas = sr._run(_co2(), tmp_path, monkeypatch)
    assert len(built) == 2
    first = list(steps.values())[0]
    assert sr.ts._values(datas[0], "p_co2_f_d_k", "d") == {("p1",): 0.5, ("p1_A",): 1.0, ("p1_B",): 1.0}
    rows = _rows_named(built[0][1], "co2_max_period")
    assert sorted(rows) == ["co2_max_period[co2g,p1_A]", "co2_max_period[co2g,p1_B]"]
    for row, f in (("co2_max_period[co2g,p1_A]", "p1_A"), ("co2_max_period[co2g,p1_B]", "p1_B")):
        assert sorted(c for c in rows[row] if c.startswith("v_flow")) == [
            f"v_flow[coal_u,coal_n,elec,{d},{t}]" for d, t in (("p1", "t01"), ("p1", "t02"), (f, "t03"), (f, "t04"))]
    # v_flow is per unit size (the existing 10 MW): 0.2 x 10 = 2 MWh of coal in the jump.
    assert _sum(first.solution.value("v_flow"), p="coal_u", d="p1") == pytest.approx(0.2, abs=1e-9)
    assert sr.ts._values(datas[1], "p_co2_cum_realized_tonnes", "g", "d") == pytest.approx({("co2g", "p1"): 2.0})
    assert sr._objectives(steps) == pytest.approx([109_500.0, 131_400.0], rel=1e-9)


def test_unconverted_co2_rows_are_refused(tmp_path, monkeypatch):
    """With the path helper bypassed, co2_max_period builds one row per name; G1 refuses the label's row."""
    from flextool.engine.model import core

    # every core module that reads the path helper
    for module in (core._co2, core._node_balance, core._user_constraints):
        monkeypatch.setattr(module, "d_period_path", lambda b, *families: None)
    with pytest.raises(RuntimeError, match=r"Internal error: co2_max_period on period 'p1' of roll 'st' is not "
                                           r"path-aware"):
        sr._run(_co2(), tmp_path, monkeypatch)


def test_ladder_tier_on_the_path(tmp_path, monkeypatch):
    """``coal_u`` (no operating cost) burns commodity ``coal`` on the annual ladder: tier 1 at 10 EUR/MWh up to 4380
    MWh/a (x 4 / 8760 x f_d_k[p1_A] = 1: 2 MWh on the path), tier 2 at 30.  The tail row caps tier-1 purchases of
    the path, jump + tail <= 2 MWh: the costs of T-pc, R_0 = 109 500; R_1 has 4380 x 4 / 8760 - 2 realized = 0 MWh
    left in tier 1: 2 x 30 -> 131 400.  (Rows per name: jump <= 1, tail <= 1 -> 131 400.)"""
    tier = {"type": "map", "index_type": "str", "rank": 1}
    tiers = {"index_type": "str", "rank": 2, "index_name": "tier",
             "data": [["1", {**tier, "data": [["price", 10.0], ["quantity", 4380.0]]}],
                      ["2", {**tier, "data": [["price", 30.0], ["quantity", float("inf")]]}]]}
    spec = _base(entities=[["node", "coal_n", None], ["commodity", "coal", None],
                           ["commodity__node", ["coal", "coal_n"], None],
                           ["unit__inputNode", ["coal_u", "coal_n"], None]],
                 active=[("node", "coal_n")],
                 values=[["node", "coal_n", "node_type", b64("commodity", "str"), "init"],
                         ["commodity", "coal", "price_method", b64("price_ladder_annual", "str"), "init"],
                         ["commodity", "coal", "price_ladder_annual", b64(tiers, "map"), "init"]],
                 coal_cost=0.0)
    built, steps, _datas = sr._run(spec, tmp_path, monkeypatch)
    assert sorted(_rows_named(built[0][1], "ladder_tier_cap_annual_roll")) == [
        "ladder_tier_cap_annual_roll[coal,1,p1_A]", "ladder_tier_cap_annual_roll[coal,1,p1_B]"]
    assert sr._objectives(steps) == pytest.approx([109_500.0, 131_400.0], rel=1e-9)


def test_cumulative_flow_on_the_path(tmp_path, monkeypatch):
    """Flow group ``fg`` = coal_u's output, ``max_cumulative_flow`` 0.5 MW in p1: the tail row caps the path's coal
    at 0.5 x 4 h = 2 MWh (x + coal_A <= 2): R_0 as T-pc, 109 500, its jump realizes x = 2.  R_1's row (p1 t03-t04)
    carries it: coal <= 0.5 x (2 realized h + 2) - 2 = 0, gas only: 2 x 30 -> 131 400 (as T-pc's CO2 cap)."""
    spec = _base(entities=[["flowGroup", "fg", None], ["flowGroup__unit__node", ["fg", "coal_u", "elec"], None]],
                 values=[["flowGroup", "fg", "max_cumulative_flow",
                          b64(pmap([("p1", 0.5)], index_name="period"), "map"), "init"]])
    built, steps, _datas = sr._run(spec, tmp_path, monkeypatch)
    assert sorted(_rows_named(built[0][1], "maxCumulative_flow_period")) == [
        "maxCumulative_flow_period[fg,p1_A]", "maxCumulative_flow_period[fg,p1_B]"]
    assert sr._objectives(steps) == pytest.approx([109_500.0, 131_400.0], rel=1e-9)


def test_period_balance_on_the_path(tmp_path, monkeypatch):
    """Node ``water`` (balance_within_period, inflow 0.5 MW) feeds ``hyd`` (1 MW, no cost) into elec; no coal, gas
    10 EUR/MWh in t01-t02 and 30 in t03-t04, demand 1 on every branch.  The tail row balances the path: water used
    in the jump + in the tail = 0.5 x 4 = 2 MWh, all in the tail (it saves 30 there, 10 in the jump): R_0 = jump gas
    2 x 10 = 20 -> 2190 x 20 = 43 800.  R_1 balances its own window: 1 MWh of water, 1 of gas at 30 -> 65 700.
    (Rows per name: 1 MWh in the jump and 1 in each tail -> 10 + 30 = 40 -> 87 600.)"""
    spec = _base(coal=False, demand_b=1.0, gas_cost={"t01": 10.0, "t02": 10.0, "t03": 30.0, "t04": 30.0},
                 entities=[["node", "water", None], ["unit", "hyd", None],
                           ["unit__inputNode", ["hyd", "water"], None], ["unit__outputNode", ["hyd", "elec"], None]],
                 active=[("node", "water"), ("unit", "hyd")],
                 values=[*sr._node("water", "balance_within_period", b64(0.5, "float")),
                         *sr._unit("hyd", "elec", 1.0, 0.0)])
    built, steps, _datas = sr._run(spec, tmp_path, monkeypatch)
    assert sorted(_rows_named(built[0][1], "nodeBalancePeriod_eq")) == [
        "nodeBalancePeriod_eq[water,p1_A]", "nodeBalancePeriod_eq[water,p1_B]"]
    assert sr._objectives(steps) == pytest.approx([43_800.0, 65_700.0], rel=1e-9)


def _period_total() -> dict:
    """User constraint ``c`` (period_total): coal_u's output <= 4380 per year (w = 8760 / 4 per MWh, so <= 2 MWh
    over the period)."""
    return _base(entities=[["constraint", "c", None]],
                 values=[["constraint", "c", "sense", b64("less_than", "str"), "init"],
                         ["constraint", "c", "constant", b64(4380.0, "float"), "init"],
                         ["constraint", "c", "constraint_period_method", b64("period_total", "str"), "init"],
                         ["unit__outputNode", ["coal_u", "elec"], "constraint_flow_coeff",
                          b64(pmap([("c", 1.0)], index_name="constraint"), "map"), "init"]])


def test_period_total_constraint_on_the_path(tmp_path, monkeypatch):
    """The path form of the period_total rows.  R_0 (jump p1 t01-t02, tails p1_A / p1_B t03-t04): one row per tail
    period over its path, f = (2 jump h + 2 tail h) / 4 = 1 (f_d_k counts the jump), nothing realized: RHS 4380, as
    T-pc, 109 500.  R_1 (p1 t03-t04, the realization of the second jump): f = (2 realized h + 2 own) / 4 = 1, so its
    row is 2190 · Σ coal ≤ 4380 − 2190 · R with R the coal R_0 realized (MWh at t01, t02): the period's 2 MWh less
    what the jump used, not the whole limit again."""
    import polars as pl

    from tests.engine._lp_rows import row_bounds
    from tests.engine._unit_db import build

    built, steps, datas = sr._run(_period_total(), tmp_path, monkeypatch)
    family = "process_constraint_less_than_period_total"
    assert sorted(_rows_named(built[0][1], family)) == [f"{family}[c,p1_A]", f"{family}[c,p1_B]"]
    assert sr._objectives(steps)[0] == pytest.approx(109_500.0, rel=1e-9)
    r0 = list(steps.values())[0]
    us = float(datas[0].p_unitsize.frame.filter(pl.col("p").cast(pl.Utf8) == "coal_u")["value"][0])
    coal = sum(sr._value(r0.solution.value("v_flow"), p="coal_u", sink="elec", d="p1", t=t) for t in ("t01", "t02"))
    _lb, ub = row_bounds(build(datas[1]), family, "c,")[f"{family}[c,p1]"]
    assert ub == pytest.approx(4380.0 - 2190.0 * coal * us, rel=1e-9, abs=1e-6)


def test_f_d_k_twin_counts_the_jump():
    """``p_f_d_k_from_source`` (the twin of the emitted f_d_k) on a split roll's sets: label p1 with the jump t01-t02,
    forecasts p1_A / p1_B with t03-t04 (1 h steps), period share 4 / 8760, no realized hours.  f_d_k[p1] =
    2 / 4 = 0.5; f_d_k[p1_A] = (0 + 2 jump h + 2 tail h) / 4 = 1 (without the jump: 0.5)."""
    import polars as pl

    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.engine.preprocess.params._derived import p_f_d_k_from_source

    provider = FlexDataProvider()
    frames = {
        "commodity_with_ladder.csv": {"commodity": ["coal"]},
        "steps_in_use.csv": {"period": ["p1", "p1", "p1_A", "p1_A", "p1_B", "p1_B"],
                             "step": ["t01", "t02", "t03", "t04", "t03", "t04"], "step_duration": ["1"] * 6},
        "complete_period_share_of_year_calc.csv": {"period": ["p1", "p1_A", "p1_B"],
                                                   "value": [str(4 / 8760)] * 3},
        "period_in_use_set.csv": {"period": ["p1", "p1_A", "p1_B"]},
        "period__branch.csv": {"period": ["p1", "p1", "p1"], "branch": ["p1", "p1_A", "p1_B"]},
    }
    for name, cols in frames.items():
        provider.put(f"solve_data/{name}", pl.DataFrame(cols))
    fdk = p_f_d_k_from_source(None, "st", Path("."), provider=provider)
    got = {str(d): v for d, v in fdk.frame.select("d", "value").iter_rows()}
    assert got == pytest.approx({"p1": 0.5, "p1_A": 1.0, "p1_B": 1.0}, rel=1e-12)


def _nested_fix_usage(*, designated: bool) -> dict:
    """``st`` nested in a single solve ``up`` that fixes the usage of storage ``res`` (10 MWh, start 0.5) for it
    (``storage_nested_method`` fix_usage); ``hyd`` (1 MW, no cost) discharges it into elec.  Forecasts A, B
    (and R) are made at each roll start t01, t03, demand 1 on every branch; ``up`` (deterministic) reads the
    realized branch R.  *designated*: R is realized: yes in ``st``'s fan (else a forecast like A and B)."""
    made = {"t01": 0.5, "t03": 0.5}
    fan = sr._fan([("A", made, "no"), ("B", made, "no"), ("R", made, "yes" if designated else "no")])
    demand = sr._series({b: {"t01": {t: -1.0 for t in STEPS}, "t03": {"t03": -1.0, "t04": -1.0}}
                         for b in ("R", "A", "B")})
    s_entities, s_active, s_values = sr._storage("res", 10.0)
    spec = _base(entities=[["solve", "up", None], ["node", "res", None], *s_entities, ["unit", "hyd", None],
                           ["unit__inputNode", ["hyd", "res"], None], ["unit__outputNode", ["hyd", "elec"], None]],
                 active=[("node", "res"), *s_active, ("unit", "hyd")],
                 values=[*sr._node("res", "balance", b64(0.0, "float")), *s_values,
                         ["storage", "res", "storage_state_start", b64(0.5, "float"), "init"],
                         ["storage", "res", "storage_nested_method", b64("fix_usage", "str"), "init"],
                         *sr._unit("hyd", "elec", 1.0, 0.0)])
    pv = [r for r in spec["parameter_values"] if r[:3] not in (["model", "flextool", "solves"],
                                                               ["solve", "st", "stochastic_branches"],
                                                               ["node", "elec", "inflow"])]
    up = [("solve_mode", b64("single_solve", "str")),
          ("period_timeset", b64(pmap([("p1", "ts")], index_name="period"), "map")),
          ("plans_to_lower_solve_periods", b64(["p1"])),
          ("years_represented", b64(pmap([("p1", 1.0)], index_name="period"), "map")),
          ("contains_solves", b64("st", "str")),
          ("stochastic_branches", sr._fan([("A", made, "no"), ("B", made, "no"), ("R", made, "yes")]))]
    spec["parameter_values"] = [*pv, ["model", "flextool", "solves", b64(["up"]), "init"],
                                ["node", "elec", "inflow", demand, "init"],
                                ["solve", "st", "stochastic_branches", fan, "init"],
                                *(["solve", "up", name, value, "init"] for name, value in up)]
    return spec


@pytest.mark.parametrize("designated", [True, False])
def test_nested_fix_usage_gets_no_plan(tmp_path, monkeypatch, designated):
    """A solve nested in a storage-usage fix gets no realization-roll plan, even with the plan live, and keeps
    today's behaviour.  Today a nested solve can realize nothing in its fan: a realized: yes designation there is
    refused before any solve; without one, the first roll of ``st`` commits t01-t02 inside the forecasts-only fan
    (forecasts at t01 cover the jump) and a later roll continues from its storage state, which is refused too."""
    from flextool.engine.input._solve_state import FlexToolConfigError
    from flextool.engine.solve._run_model import _native_run_model

    sr.ts._live_plan(monkeypatch)
    live = _native_run_model._roll_tail_plans
    plans: list = []

    def recording(solve_cfg, rolls, timelines):
        plans.append(live(solve_cfg, rolls, timelines))
        return plans[-1]

    monkeypatch.setattr(_native_run_model, "_roll_tail_plans", recording)
    if designated:
        match = (r"Solve 'st' is a rolling stochastic solve nested inside another solve's contains_solves\. "
                 r"FlexTool 4\.7\.0 cannot yet realize the jumps of a nested rolling stochastic solve")
    else:
        match = r"Solve 'st_p1_roll_0' commits 2 step\(s\) inside a forecasts-only stochastic fan .*storage state"
    with pytest.raises(FlexToolConfigError, match=match):
        scm.run_spec(_nested_fix_usage(designated=designated), tmp_path)
    assert all(plan == {} for plan in plans)
    if not designated:
        assert plans == [{}]


def test_step_weights_one_scale_over_the_path(tmp_path, monkeypatch):
    """T-cw weighted: ``test_split_roll_lp._tcw`` with timeset weights 2, 1, 1.  One scale over the path p1 t01 +
    p1_f t02-t03 (= the roll without forecasts): 3 / 4 -> 1.5, 0.75, 0.75.  R_0 = 2920 x (1.5 x 10 + 0.25 x 0.75 x
    (10 + 10) + 0.75 x 0.75 x (20 + 20)) = 2920 x 41.25 = 120 450 (per name: 1 on the label, 1, 1 on a tail ->
    131 400).  R_1 = p1 t02 + tails t03 (weights 1, 1 -> scale 1): 2920 x (10 + 0.5 x 10 + 0.5 x 10) = 58 400; R_2 =
    p1 t03 (weight 1 -> 1): 29 200."""
    spec = sr._tcw()
    spec["parameter_values"].append(["timeset", "ts", "timeset_weights",
                                     b64(pmap([("t01", 2.0), ("t02", 1.0), ("t03", 1.0)], index_name="time"),
                                          "map"), "init"])
    built, steps, datas = sr._run(spec, tmp_path, monkeypatch)
    assert sr.ts._values(datas[0], "p_timestep_weight", "d", "t") == {
        ("p1", "t01"): 1.5, ("p1_A", "t02"): 0.75, ("p1_A", "t03"): 0.75,
        ("p1_B", "t02"): 0.75, ("p1_B", "t03"): 0.75}
    assert sr._objectives(steps) == pytest.approx([120_450.0, 58_400.0, 29_200.0], rel=1e-9)


def test_period_total_fee_of_a_split_roll_is_reported_on_the_label(tmp_path, monkeypatch):
    """``c`` with constant 0 and a ``fee_above`` of 0.001 (cheaper than keeping coal off, so the row is exceeded):
    R_0's rows sit on the tail periods p1_A / p1_B (one per forecast path, branch weights 0.5 / 0.5, f = 1).  The
    report puts them on the label p1, the period the roll realizes, as the objective pays them: deviation
    Σ_f 0.5 · (that of p1_f), cost = fee × deviation."""
    import polars as pl

    from flextool.engine.output._priced_limits_report import priced_limits_report

    spec = _period_total()
    spec["parameter_values"] = [v for v in spec["parameter_values"] if v[:3] != ["constraint", "c", "constant"]]
    spec["parameter_values"] += [["constraint", "c", "constant", b64(0.0, "float"), "init"],
                                 ["constraint", "c", "fee_above", b64(0.001, "float"), "init"]]
    _built, steps, datas = sr._run(spec, tmp_path, monkeypatch)
    r0 = list(steps.values())[0]
    vq = (r0.solution.value("vq_constraint_above_period_total")
          .select(pl.col("d").cast(pl.Utf8), pl.col("value")))
    assert sorted(vq["d"].to_list()) == ["p1_A", "p1_B"] and float(vq["value"].sum()) > 0.0
    report = priced_limits_report(r0.solution, datas[0])
    rows = report.filter((pl.col("family") == "user constraint") & (pl.col("__kind") == "period_total"))
    assert rows["period"].to_list() == ["p1"]
    assert rows["deviation"][0] == pytest.approx(0.5 * float(vq["value"].sum()), rel=1e-9, abs=1e-9)
    assert rows["cost"][0] == pytest.approx(0.001 * rows["deviation"][0], rel=1e-9, abs=1e-9)
