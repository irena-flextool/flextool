"""The results of the stages of a market design: schedules, stage prices, imbalance and the cost of the fixes' slack
(``specs/market_simulation/m6/spec.md``, hand derivations below).

Tiny models built from the schema JSON (never a checked-in ``.sqlite``), with the helpers of ``test_market_fixes``.
Timeline t01..t08, 1 h, one period p1 standing for a year (8 760 / 8); node ``elec`` penalty 10 000 CUR/MWh.

**Three stages** (:func:`_three_stage_case`).  ``coal`` 100 MW at 10 (one integer unit, min load 0.5, start-up 1
CUR/MW), ``gas`` 100 MW at 30, ``hydro`` res → elec 100 MW at no cost, ``res`` 50 MWh full at the start.  Demand 30,
20, 120, 260, 20, 20, 120, 120.

* ``da`` (jump 8, horizon 8; one roll at 0 over [0, 8)) fixes ``online`` of ``thermal`` = {coal}.  Coal runs only
  where demand ≥ its min load 50: online 0, 0, 1, 1, 0, 0, 1, 1 (staying on at t05/t06 would dump 30 MW at the
  penalty).  Its prices are those with the coal unit on or off as decided: gas (30) sets them, with hydro's 50 MWh at t04, where 10 MW are short as in id: 30, 30, 30, 10 000, 30, 30, 30, 30.
* ``id`` (jump 4, horizon 6, lead 1, fixing 4, ``reduce_unit_detail_method`` *integers*) fixes ``flow`` of ``hydro``.
  id0 (decision 0, delivery t02..t05) starts with res full: all 50 MWh at t04, where the rest is short (260 − 100 −
  100 = 60 > 50; anywhere else hydro saves only gas at 30): hydro 0, 0, 50, 0.  id1 (decision 4, delivery t06..t08)
  starts from the realized res, 0: hydro 0, 0, 0.  Prices: gas (30) sets them where it runs below its 100 MW (t02,
  t03 120 − coal 100, t05..t08), the penalty at t04 (10 MW short): 30, 30, 10 000, 30 | 30, 30, 30.
* ``rt`` (jump 1, horizon 1, *integers*) realizes.  rt0 (t01, no hydro fix yet) serves 30 by free hydro: price 0, res
  20 left.  rt3 holds hydro 50 at t04 lowered to the 20 MWh left (W-0599): 40 MW short, price 10 000.  Elsewhere gas
  sets the price: 0, 30, 30, 10 000, 30, 30, 30, 30.
* Imbalance (rt − last schedule): coal online 0 at every step; hydro 0 except t04, 20 − 50 = −30 MW (no fix at t01).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from flextool.engine.output._market_report import read_market_parts
from flextool.process_outputs.roll_store import RollStore, StoredRolls
from tests.engine.test_market_fixes import STEPS, design, fixes, flow_case, run, series, stage

pytestmark = pytest.mark.solver

DEMAND = [30.0, 20.0, 120.0, 260.0, 20.0, 20.0, 120.0, 120.0]


def _three_stage_case():
    entities, values, active = flow_case()
    entities += [("unit", "coal"), ("unit__outputNode", ("coal", "elec")), ("group", "thermal"),
                 ("group__unit", ("thermal", "coal"))]
    values = [v for v in values if not (v[0] == "node" and v[2] == "inflow")]
    values += [("node", "elec", "inflow", series([-d for d in DEMAND])),
               ("unit", "coal", "existing", 100.0), ("unit", "coal", "efficiency", 1.0),
               ("unit", "coal", "startup_method", "integer"), ("unit", "coal", "startup_cost", 1.0),
               ("unit", "coal", "min_load", 0.5), ("unit__outputNode", ("coal", "elec"), "other_operational_cost", 10.0)]
    return entities, values, [*active, ("unit", "coal")]


def _solves() -> dict:
    return {"market": design("da", "id", "rt"),
            "da": stage(8.0, 8.0, fixes=fixes("online", "thermal")),
            "id": stage(4.0, 6.0, lead_time=1.0, fixing_duration=4.0, fixes=fixes("flow", "hydro"),
                        reduce_unit_detail_method="integers"),
            "rt": stage(1.0, 1.0, reduce_unit_detail_method="integers")}


@pytest.fixture(scope="module")
def three_stages(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("three_stages")
    steps = run(tmp, _three_stage_case, _solves(), ["market"])
    return steps, read_market_parts(StoredRolls(tmp / "work" / "output_raw")), tmp / "work"


def _series(frame: pl.DataFrame, **match) -> dict[str, float]:
    for column, value in match.items():
        frame = frame.filter(pl.col(column) == value)
    return {t: round(v, 6) for t, v in zip(frame["time"].to_list(), frame["value"].to_list())}


def test_each_stage_writes_its_schedule_on_the_clock(three_stages):
    _steps, parts, _work = three_stages
    schedule = parts["schedule"]
    assert sorted(set(schedule["stage"].to_list())) == ["da", "id"]
    assert _series(schedule, stage="da", kind="online", process="coal") == dict(
        zip(STEPS, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]))
    assert _series(schedule, stage="id", kind="flow", process="hydro") == dict(
        zip(STEPS[1:], [0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0]))
    hydro = schedule.filter(pl.col("process") == "hydro")
    assert set(zip(hydro["source"].to_list(), hydro["sink"].to_list())) == {("res", "elec")}


def test_each_stage_writes_its_prices_over_its_delivery_windows(three_stages):
    _steps, parts, _work = three_stages
    prices = parts["prices"].filter(pl.col("node") == "elec")
    assert sorted(set(prices["stage"].to_list())) == ["da", "id", "rt"]
    assert _series(prices, stage="da") == dict(zip(STEPS, [30.0, 30.0, 30.0, 10000.0, 30.0, 30.0, 30.0, 30.0]))
    assert _series(prices, stage="id") == dict(zip(STEPS[1:], [30.0, 30.0, 10000.0, 30.0, 30.0, 30.0, 30.0]))
    assert _series(prices, stage="rt") == dict(zip(STEPS, [0.0, 30.0, 30.0, 10000.0, 30.0, 30.0, 30.0, 30.0]))


def test_imbalance_is_the_realization_minus_the_last_schedule(three_stages):
    _steps, parts, _work = three_stages
    imbalance = parts["imbalance"]
    assert set(imbalance["stage"].to_list()) == {"rt"}
    assert _series(imbalance, kind="online", process="coal") == dict.fromkeys(STEPS, 0.0)
    assert _series(imbalance, kind="flow", process="hydro") == dict(
        zip(STEPS[1:], [0.0, 0.0, -30.0, 0.0, 0.0, 0.0, 0.0]))
    t04 = imbalance.filter((pl.col("process") == "hydro") & (pl.col("time") == "t04"))
    assert (t04["realized"][0], t04["scheduled"][0]) == pytest.approx((20.0, 50.0))


# ---------------------------------------------------------------------------
# The result tables and the cost tables (full output pipeline)
# ---------------------------------------------------------------------------

OUTPUT_CONFIG = str(Path(__file__).resolve().parents[2] / "flextool" / "schemas" / "default_plots.yaml")


def _write_outputs(work: Path, steps: dict) -> Path:
    """The CSV result tables of the run in *work* (``write_outputs``, as the run does); returns their folder."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.process_outputs.write_outputs import write_outputs

    last = next(reversed(steps.values()))
    write_outputs(scenario_name="market_s", output_location=str(work), subdir="market_s",
                  output_config_path=OUTPUT_CONFIG, write_methods=["csv"], fallback_output_location=str(work),
                  raw_output_dir=str(work / "output_raw"), solution=last.solution, solve_name=last.solve_name,
                  flex_data=last.flex_data,
                  flex_data_provider=FlexDataProvider())
    return work / "output_csv" / "market_s"


def _csv(folder: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(folder / f"{name}.csv")


def test_the_result_tables_of_the_stages(three_stages):
    steps, _parts, work = three_stages
    folder = _write_outputs(work, steps)
    online = _csv(folder, "market_online__dt")
    assert online.columns[:3].tolist() == ["solve", "period", "time"]
    assert online["coal"].tolist() == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    prices = _csv(folder, "market_prices__dt")
    assert prices[prices["solve"] == "rt"]["elec"].tolist() == [0.0, 30.0, 30.0, 10000.0, 30.0, 30.0, 30.0, 30.0]
    flows = pd.read_csv(folder / "market_imbalance_flow__dt.csv", header=[0, 1, 2], index_col=[0, 1, 2])
    assert flows[("hydro", "res", "elec")].tolist() == [0.0, 0.0, -30.0, 0.0, 0.0, 0.0, 0.0]
    assert [t for _s, _p, t in flows.index] == STEPS[1:]
    # No fix was broken by a slack: the cost tables keep the columns of a run without a market design.
    assert "flow fix slack penalty" not in _csv(folder, "costs__dt").columns


def _linked_run(tmp_path):
    from tests.engine.test_market_storage import _linked

    solves = {"market": design("da", "rt"), "rt": stage(1.0, 1.0),
              "da": stage(4.0, 4.0, "full2", new_stepduration=2.0, fixes=fixes("flow", "grp"))}
    return run(tmp_path, _linked, solves, ["market"], timesets=("full", "full2"))


@pytest.fixture(scope="module")
def linked_outputs(tmp_path_factory):
    """``(steps, CSV folder)`` of the M2b user-constraint case with its result tables written."""
    tmp_path = tmp_path_factory.mktemp("linked")
    steps = _linked_run(tmp_path)
    return steps, _write_outputs(tmp_path / "work", steps)


def test_the_cost_tables_include_the_flow_fix_slack_and_add_up_to_the_objective(linked_outputs):
    """The M2b user-constraint case (``test_market_storage``): demand 150, wind 80 / 20 (odd / even steps), da fixes
    gen 50 at every step, gen + wind ≤ 100.  Odd steps: gen 20, gas 50, slack 30 at 10 000 → 200 + 1 500 + 300 000
    = 301 700; even steps: gen 50, gas 80 → 500 + 2 400 = 2 900.  The cost tables: flow fix slack penalty 300 000 at
    t01, t03, t05, t07; the steps sum to 4 · 304 600 = 1 218 400 CUR, × 8 760 / 8 discounted = the sum of the
    realization rolls' objectives (a one-hour horizon: each objective is its realized step)."""
    steps, folder = linked_outputs
    costs = _csv(folder, "costs__dt")
    assert costs["flow fix slack penalty"].tolist() == pytest.approx([300000.0, 0.0] * 4)
    lines = [c for c in costs.columns if c not in ("solve", "period", "time")]
    assert costs[lines].to_numpy().sum() == pytest.approx(1_218_400.0)
    objective = sum(s.solution.obj for name, s in steps.items() if name.startswith("rt_roll_"))
    assert objective == pytest.approx(1_218_400.0 * 8760.0 / 8.0, rel=1e-9)
    discounted = pd.read_csv(folder / "costs_discounted.csv", index_col=0).iloc[:, 0]
    assert discounted["flow fix slack penalty"] * 1e6 == pytest.approx(4 * 300_000.0 * 8760.0 / 8.0, rel=1e-9)
    assert discounted.sum() * 1e6 == pytest.approx(objective, rel=1e-9)


ENTITY_CLASSES = ("unit", "connection", "node", "storage", "group")


def _entity_costs(folder: Path, flavour: str) -> dict[str, pd.DataFrame]:
    """``{class: cost_<class>_<flavour>__d}`` indexed by (period, entity), for the classes the run wrote."""
    out = {}
    for cls in ENTITY_CLASSES:
        path = folder / f"cost_{cls}_{flavour}__d.csv"
        if path.exists():
            out[cls] = pd.read_csv(path).drop(columns="solve").set_index(["period", cls])
    return out


def _assert_entities_add_up(folder: Path) -> None:
    """Every category of the per-entity cost tables, summed over all entities of all classes, equals the system
    line in each period, annualized and discounted."""
    for flavour, system in (("annualized", "annualized_costs__d"), ("discounted", "costs_discounted__d")):
        totals = pd.read_csv(folder / f"{system}.csv").drop(columns="solve").set_index("period")
        tables = _entity_costs(folder, flavour)
        summed = pd.concat([t.groupby(level=0).sum() for t in tables.values()], axis=1)
        summed = summed.T.groupby(level=0).sum().T
        for category in totals.columns:
            got = summed[category] if category in summed.columns else pd.Series(0.0, index=totals.index)
            assert got.reindex(totals.index).fillna(0.0).tolist() == pytest.approx(
                totals[category].tolist(), rel=1e-9, abs=1e-12), (flavour, category)


def test_the_flow_fix_slack_penalty_is_on_the_unit_whose_fix_it_breaks(linked_outputs):
    """gen's fix takes the slack: 4 · 300 000 CUR over the 8 h that stand for a year (period share 8 / 8 760, no
    discounting) = 1 200 000 · 1 095 / 1e6 = 1 314.0 M CUR(/a) on gen in both tables, nothing on wind or gas; every
    category of the per-entity tables adds up to the system line."""
    _steps, folder = linked_outputs
    for flavour in ("annualized", "discounted"):
        unit = _entity_costs(folder, flavour)["unit"]
        penalty = unit["flow fix slack penalty"].xs("p1", level=0)
        assert penalty.to_dict() == pytest.approx({"gas": 0.0, "gen": 1314.0, "wind": 0.0}, rel=1e-9)
    _assert_entities_add_up(folder)


def test_the_reserve_schedule_and_the_reserve_fix_slack_cost_line(tmp_path):
    """The award case of ``test_market_reserve`` (``test_an_award_the_fixed_flow_leaves_no_room_for_takes_the_slack``):
    da (2 h steps) fixes coal's flow and its award of ``primary`` up at ``elec``, 20 MW in every step.  At t02 and t06
    (availability 0.1) rt holds flow 10 and no award: the award's slack takes 10 MW at the reserve penalty 50, and the
    requirement of ``area`` (20 MW) is short by 20 MW at ``penalty_reserve`` 50.

    * ``market_reserve__dt``: 20 MW at every clock step t01..t08;
    * ``market_imbalance_reserve__dt``: realized − scheduled = 0 − 20 = −20 at t02, t06, 0 elsewhere;
    * ``costs__dt`` ``reserve fix slack penalty``: 10 MW · 50 CUR/MWh · 1 h = 500 at t02, t06, 0 elsewhere;
    * per entity (× 1 095 / 1e6, annualized = discounted): coal's ``reserve fix slack penalty`` 2 · 500 → 1.095,
      group ``area``'s ``upward reserve slack penalty`` 2 · 20 · 50 = 2 000 → 2.19; every category of the
      per-entity tables adds up to the system line."""
    from tests.engine.test_market_reserve import OUTAGE, _run

    steps = _run(tmp_path, OUTAGE, stage(1.0, 1.0), decisions={"reserve": "thermal", "flow": "thermal"})
    folder = _write_outputs(tmp_path / "work", steps)
    key = ("coal", "primary", "up", "elec")
    schedule = pd.read_csv(folder / "market_reserve__dt.csv", header=[0, 1, 2, 3], index_col=[0, 1, 2])
    assert [s for s, _p, _t in schedule.index] == ["da"] * 8
    assert schedule[key].tolist() == [20.0] * 8
    imbalance = pd.read_csv(folder / "market_imbalance_reserve__dt.csv", header=[0, 1, 2, 3], index_col=[0, 1, 2])
    assert dict(zip([t for _s, _p, t in imbalance.index], imbalance[key].tolist())) == pytest.approx(
        {t: (-20.0 if t in ("t02", "t06") else 0.0) for t in STEPS})
    costs = _csv(folder, "costs__dt")
    assert costs["reserve fix slack penalty"].tolist() == pytest.approx([0.0, 500.0, 0.0, 0.0] * 2)
    assert "flow fix slack penalty" not in costs.columns
    for flavour in ("annualized", "discounted"):
        tables = _entity_costs(folder, flavour)
        unit = tables["unit"]["reserve fix slack penalty"].xs("p1", level=0)
        assert unit.to_dict() == pytest.approx({"coal": 1.095, "gas": 0.0}, rel=1e-9)
        group = tables["group"]["upward reserve slack penalty"].xs("p1", level=0)
        assert group.to_dict() == pytest.approx({"area": 2.19, "thermal": 0.0}, rel=1e-9)
    _assert_entities_add_up(folder)


# ---------------------------------------------------------------------------
# Overlapping fixing windows and stochastic prices (pure)
# ---------------------------------------------------------------------------


def test_overlapping_windows_take_the_latest_roll(tmp_path):
    """A stage with jump 2 and fixing_duration 4: roll 0 holds t01..t04 at 10 MW, roll 1 (decided at 2) t03..t06 at
    20 MW.  The schedule and the price of t03, t04 are roll 1's; the last fixed schedule a realization step compares
    with is roll 1's too."""
    from flextool.engine.output._market_report import MarketReport
    from flextool.engine.solve._run_model._market_clock import StageRoll
    from tests.engine.test_market_fixes import _flow, _ledger_time, _store, _write

    timeline, clock = _store(STEPS)
    store = RollStore(tmp_path)
    report = MarketReport({"m": clock}, timeline, store)
    hourly = [(t, 1.0) for t in STEPS]
    for k, value in enumerate((10.0, 20.0)):
        roll = StageRoll(design="m", stage="id", rank=0, decision=2.0 * k, delivery_start=2.0 * k,
                         delivery_end=2.0 * k + 4.0, realization=False, jump_end=2.0 * k + 2.0)
        steps = _ledger_time(hourly[2 * k:2 * k + 4])
        written = _write(timeline, clock, roll, _flow(dict.fromkeys(STEPS[2 * k:2 * k + 4], value)), steps)
        block = store.begin(f"id_roll_{k}")
        report.planning_roll(block, k, roll, written)
        prices = pl.DataFrame({"node": "n", "period": "p1", "step": STEPS[2 * k:2 * k + 4], "value": value})
        report.prices(block, k, roll, prices, steps)
        store.finish(block)
    parts = read_market_parts(StoredRolls(tmp_path))
    expected = dict(zip(STEPS[:6], [10.0, 10.0, 20.0, 20.0, 20.0, 20.0]))
    assert _series(parts["schedule"], stage="id") == expected
    assert _series(parts["prices"], stage="id") == expected
    rt = StageRoll(design="m", stage="rt", rank=1, decision=3.0, delivery_start=3.0, delivery_end=4.0,
                   realization=True, jump_end=4.0)
    block = store.begin("rt_roll_3")
    report.realization_roll(block, 9, rt, _flow({"t04": 15.0}), _ledger_time([("t04", 1.0)]))
    store.finish(block)
    assert _series(read_market_parts(StoredRolls(tmp_path))["imbalance"], stage="rt") == {"t04": -5.0}


def test_a_roll_without_prices_leaves_its_steps_without_a_price(tmp_path):
    """Overlapping windows (jump 2, fixing_duration 4): roll 0 has the price 10 over t01..t04, roll 1 (decided at 2,
    window t03..t06) has integer variables, so no duals.  t03, t04 are roll 1's steps (the latest roll): they have no
    price, not roll 0's 10; t01, t02 keep 10."""
    from flextool.engine.output._market_report import MarketReport
    from flextool.engine.solve._run_model._market_clock import StageRoll
    from tests.engine.test_market_fixes import _ledger_time, _store

    timeline, clock = _store(STEPS)
    store = RollStore(tmp_path)
    report = MarketReport({"m": clock}, timeline, store)
    hourly = [(t, 1.0) for t in STEPS]
    for k, prices in enumerate((pl.DataFrame({"node": "n", "period": "p1", "step": STEPS[:4], "value": 10.0}), None)):
        roll = StageRoll(design="m", stage="id", rank=0, decision=2.0 * k, delivery_start=2.0 * k,
                         delivery_end=2.0 * k + 4.0, realization=False, jump_end=2.0 * k + 2.0)
        block = store.begin(f"id_roll_{k}")
        report.prices(block, k, roll, prices, _ledger_time(hourly[2 * k:2 * k + 4]))
        store.finish(block)
    assert _series(read_market_parts(StoredRolls(tmp_path))["prices"], stage="id") == {"t01": 10.0, "t02": 10.0}


def test_a_stochastic_stage_price_is_the_probability_weighted_mean_over_its_forecasts():
    """Forecasts f1 (weight 0.25, price 40) and f2 (0.75, 20) of the fan p1 at t02: 0.25·40 + 0.75·20 = 25; t01 is
    in p1 itself (the realized jump): its own price, 30, also where a forecast has the step."""
    from flextool.engine.output._market_report import prices_on_timeline

    prices = pl.DataFrame({"node": "n", "period": ["p1", "f1", "f2", "f1"], "step": ["t01", "t02", "t02", "t01"],
                           "value": [30.0, 40.0, 20.0, 99.0], "weight": [1.0, 0.25, 0.75, 0.25]})
    out = prices_on_timeline(prices, {"f1": "p1", "f2": "p1"}).sort("step")
    assert out["value"].to_list() == pytest.approx([30.0, 25.0])


def test_a_roll_without_fixed_decisions_has_no_fix_slack_report():
    """A roll of an ordinary solve has no fix slack variables: no rows and no file, also when its FlexData has no
    ``p_unitsize`` (a model whose processes give no unitsize) — the report must not stop the roll's other outputs."""
    from types import SimpleNamespace

    from flextool.engine.output._market_report import fix_slack_rows

    sol = SimpleNamespace(_vars={"v_flow": object()})
    flex_data = SimpleNamespace(p_unitsize=None, p_fix_flow=None, p_fix_reserve=None)
    assert fix_slack_rows(sol, flex_data) is None
