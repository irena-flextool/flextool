"""The price of a ``balance_within_period`` node: one per solve and period (``node_prices_d_e``, results DB
``node`` ``price_period``).

A period node has one balance row per period, ``nodeBalancePeriod_eq[n,d]``, whose right-hand side is in timestep
weighted MWh (``Σ_t tw·(−inflow)``).  The objective weighs every operational MWh by ``s·tw·inflation_op/share·bw``,
so one more weighted MWh served at any step costs ``s·c·inflation_op/share·bw`` and::

    price[n,d] = dual / s / (inflation_op[d] / period_share[d] · pd_branch_weight[d])

(``flextool/engine/output/_prices.py``): the cost of one more MWh of the period's demand, in the price base of the
cost inputs, like ``price_t``.  Expected values are derived by hand from ``tests/fixtures/tests.json``: ``west``
(penalty_up 900, demand over the 48 steps of ``2day`` = 29 103 MWh), ``coal_plant`` (coal 20 CUR/MWh fuel,
efficiency 0.4 → 50 CUR/MWh, existing 500 MW), and ``stochastics.json``; ``west`` / ``demand_node`` are made
``balance_within_period`` by an override alternative, all built from JSON under the pytest tmp dir.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from tests.engine._unit_db import FLEXTOOL_ROOT, b64, make_db, utf8

pytestmark = pytest.mark.solver

FIX = FLEXTOOL_ROOT / "tests" / "fixtures"
STOCH = FIX / "stochastics.json"
OUTPUT_CONFIG = FLEXTOOL_ROOT / "flextool" / "schemas" / "default_plots.yaml"
COAL = ["init", "west", "coal"]
WEST_PERIOD = [["node", "west", "node_type", b64("balance_within_period", "str")]]
COAL_700 = [["unit", "coal_plant", "existing", b64(700.0, "float")]]
RAW = "v_dual_node_balance_period"


def _chain(fixture: Path, scenario: str) -> list[str]:
    data = json.loads(fixture.read_text(encoding="utf-8"))
    rows = [r for r in data["scenario_alternatives"] if r[0] == scenario]
    nxt = {a: b for _, a, b in rows}
    alt = next(a for a in nxt if a not in set(nxt.values()))
    out = []
    while alt is not None:
        out.append(alt)
        alt = nxt.get(alt)
    return out


def _run(tmp_path_factory, alt, chain, values=(), fixture_json=None):
    from flextool.engine import run_chain_from_db

    kw = {} if fixture_json is None else {"fixture_json": fixture_json}
    url, scen = make_db(tmp_path_factory, alt=alt, values=list(values), base_chain=list(chain), **kw)
    wf = tmp_path_factory.mktemp(f"{alt}_w")
    steps = run_chain_from_db(url, scen, work_folder=wf, keep_solutions=True)
    assert steps and all(s.solution is not None for s in steps.values())
    return steps, wf, scen


def _period_prices(wf: Path) -> dict[tuple[str, str], dict[str, float | None]]:
    """``{(solve, period): {node: price}}`` from the written ``v_dual_node_balance_period`` parquets."""
    files = sorted((wf / "output_raw").glob(f"{RAW}__*.parquet"))
    assert files, f"no {RAW} parquet written"
    out: dict = {}
    for f in files:
        df = pl.read_parquet(f)
        nodes = [c for c in df.columns if c not in ("solve", "period")]
        for row in df.iter_rows(named=True):
            out[(str(row["solve"]), str(row["period"]))] = {n: row[n] for n in nodes}
    return out


def _write_all(steps, wf: Path, scen: str) -> tuple[Path, str]:
    """``write_outputs`` with parquet, csv, excel and the results DB; returns the output folder and the DB url."""
    from flextool.process_outputs.write_outputs import write_outputs

    last = next(reversed(list(steps.values())))
    out = wf / "out"
    db_url = "sqlite:///" + str(out / "results.sqlite")
    write_outputs(
        scen, output_location=str(out), subdir=scen, output_config_path=str(OUTPUT_CONFIG),
        write_methods=["parquet", "csv", "excel", "spinedb"], raw_output_dir=str(wf / "output_raw"),
        flex_data=last.flex_data, solution=last.solution, solve_name=last.solve_name,
        solve_steps=[(s.solve_name, s.flex_data, s.effective_solution) for s in steps.values()],
        flex_data_provider=last.flex_data_provider, results_db_url=db_url,
    )
    return out, db_url


def _db_values(db_url: str, param: str) -> list:
    from spinedb_api import from_database

    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(db_url) as db:
        return [(tuple(v["entity_byname"]), from_database(v["value"], v["type"]))
                for v in db.get_parameter_value_items() if v["parameter_definition_name"] == param]


def _map_leaves(value) -> list[float]:
    from spinedb_api import Map

    if isinstance(value, Map):
        return [x for v in value.values for x in _map_leaves(v)]
    return [float(value)]


def _sheets(out: Path) -> list[str]:
    import openpyxl

    books = list((out / "output_excel").glob("*.xlsx"))
    assert len(books) == 1, books
    wb = openpyxl.load_workbook(books[0], read_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def test_period_price_cheap_unit_marginal_through_every_writer(tmp_path_factory) -> None:
    """coal with existing 700: 700·48 = 33 600 MWh ≥ the 29 103 MWh west draws over the period, so coal serves it
    all and is marginal: 50 CUR/MWh (the period share 48/8760 removed).  The price reaches the parquet table, the
    CSV, the Excel sheet and the results DB (``price_period`` Map solve → period)."""
    steps, wf, scen = _run(tmp_path_factory, "pp_coal700", COAL, WEST_PERIOD + COAL_700)
    assert _period_prices(wf) == {("y2020_2day_dispatch", "p2020"): {"west": pytest.approx(50.0, rel=1e-9)}}
    out, db_url = _write_all(steps, wf, scen)
    from flextool.lean_parquet import read_lean_parquet

    table = read_lean_parquet(out / "output_parquet" / scen / "node_prices_d_e.parquet")
    assert list(table.index) == [("y2020_2day_dispatch", "p2020")]
    assert table.loc[("y2020_2day_dispatch", "p2020"), (scen, "west")] == pytest.approx(50.0, rel=1e-9)
    csv = pl.read_csv(out / "output_csv" / scen / "node_prices__d.csv")
    assert csv["west"].to_list() == [pytest.approx(50.0, rel=1e-6)]
    assert "node_prices__d" in _sheets(out)
    vals = _db_values(db_url, "price_period")
    assert [(e, _map_leaves(v)) for e, v in vals] == [(("west",), [pytest.approx(50.0, rel=1e-9)])]


def test_period_price_slack_marginal(tmp_path_factory) -> None:
    """coal at its 500 MW: 24 000 < 29 103 MWh, so the up-slack serves the rest and is marginal: penalty_up 900."""
    _steps, wf, _scen = _run(tmp_path_factory, "pp_coal500", COAL, WEST_PERIOD)
    assert _period_prices(wf) == {("y2020_2day_dispatch", "p2020"): {"west": pytest.approx(900.0, rel=1e-9)}}


def test_period_price_timestep_weights(tmp_path_factory) -> None:
    """weighted_2day without generation (timeset_weights vary per step): only the slack serves west, so the price is
    penalty_up 900 — the row is already timestep weighted, so no division by tw."""
    steps, wf, _scen = _run(tmp_path_factory, "pp_tw", ["init", "west", "weighted_2day"], WEST_PERIOD)
    tw = set(utf8(next(iter(steps.values())).flex_data.p_timestep_weight.frame)["value"].to_list())
    assert len(tw) > 1, "the fixture must have several timestep weights"
    prices = _period_prices(wf)
    assert prices and all(row["west"] == pytest.approx(900.0, rel=1e-9) for row in prices.values())


def test_period_price_per_roll_discounted(tmp_path_factory) -> None:
    """dispatch_fullYear_roll without generation, social_discount_rate 0.05 on four 5-year periods: each roll
    balances west over its own window, so every (roll, period) it realizes has a price, penalty_up 900, with the
    period's inflation_op and period share removed.  The rows are exactly the (solve, period) pairs of the realized
    steps (``v_dual_node_balance``)."""
    steps, wf, _scen = _run(tmp_path_factory, "pp_roll", ["init", "west", "fullYear", "dispatch_fullYear_roll"],
                            WEST_PERIOD + [["model", "flexTool", "social_discount_rate", b64(0.05, "float")]])
    infl = {}
    for st in steps.values():
        infl.update(dict(utf8(st.flex_data.p_inflation_op.frame).select("d", "value").iter_rows()))
    assert len({round(v, 9) for v in infl.values()}) > 1, "the periods must be discounted differently"
    prices = _period_prices(wf)
    realized = set()
    for f in (wf / "output_raw").glob("v_dual_node_balance__*.parquet"):
        realized |= set(pl.read_parquet(f).select(pl.col("solve").cast(pl.Utf8), pl.col("period").cast(pl.Utf8))
                        .unique().iter_rows())
    assert set(prices) == realized and len(prices) > 4
    assert all(row["west"] == pytest.approx(900.0, rel=1e-9) for row in prices.values())


def test_period_price_stochastic_branch_not_probability_weighted(tmp_path_factory) -> None:
    """2_day_stochastic_dispatch_no_storage with demand_node a period node and its penalty_up 1 CUR/MWh (below the
    cheapest fuel, gas 6 / 0.9): in each of the four forecast branch periods (branch weight 0.25) the slack is marginal unless
    free supply covers the branch's demand, so the price is 1 (not 0.25) or 0.  The fan realizes no step, so the
    writer is called with every period of its LP as realized."""
    import dataclasses

    from flextool.engine.output._writer import highs_with_names
    from flextool.process_outputs.period_node_prices import write_v_dual_node_balance_period

    steps, wf, _scen = _run(tmp_path_factory, "pp_stoch", _chain(STOCH, "2_day_stochastic_dispatch_no_storage"),
                            [["node", "demand_node", "node_type", b64("balance_within_period", "str")],
                             ["node", "demand_node", "penalty_up", b64(1.0, "float")]], fixture_json=STOCH)
    step = steps["2day_dispatch"]
    # The four forecast branch periods weigh 0.25 each; the fan's period label (no dispatch) weighs 0.
    bw = utf8(step.flex_data.pd_branch_weight.frame)
    assert set(bw["value"].to_list()) == {0.0, 0.25}
    rows = (utf8(step.solution.value("v_flow")).select(pl.col("d").alias("period"), pl.col("t").alias("step"))
            .unique(maintain_order=True))
    fd = dataclasses.replace(step.flex_data, realized_dispatch=rows)
    scale = float(pl.read_csv(Path(wf) / "solve_data" / "scale_the_objective.csv")["value"][0])
    out = Path(wf) / "all_lp_periods"
    write_v_dual_node_balance_period(highs_with_names(step.solution), solve_name=step.solve_name,
                                     output_dir=out / "output_raw", flex_data=fd, scale_the_objective=scale)
    prices = _period_prices(out)
    assert len(prices) == 4, prices
    values = [row["demand_node"] for row in prices.values()]
    # Where the slack is marginal the price is the penalty 1 plus the loss-of-load sharing tie-break (OBJ.
    # loss_of_load_share): one more MWh short at demand_node (demand 3000) raises L by 1/3000, priced at
    # ε·P·Dsum = 1e-6 · 1 · (3000 + 100), downriver's demand 100 included.
    marginal = 1.0 + 1e-6 * (3000.0 + 100.0) / 3000.0
    assert all(v == pytest.approx(marginal, rel=1e-9) or v == pytest.approx(0.0, abs=1e-9) for v in values), values
    assert any(v == pytest.approx(marginal, rel=1e-9) for v in values)


def test_no_period_node_writes_nothing(tmp_path_factory) -> None:
    """Plain coal (west a per-step balance node): no raw parquet, no table, no CSV, no Excel sheet and no results
    DB value for the period price."""
    steps, wf, scen = _run(tmp_path_factory, "pp_none", COAL)
    assert not list((wf / "output_raw").glob(f"{RAW}__*.parquet"))
    out, db_url = _write_all(steps, wf, scen)
    assert not (out / "output_parquet" / scen / "node_prices_d_e.parquet").exists()
    assert not (out / "output_csv" / scen / "node_prices__d.csv").exists()
    assert "node_prices__d" not in _sheets(out)
    assert _db_values(db_url, "price_period") == []
