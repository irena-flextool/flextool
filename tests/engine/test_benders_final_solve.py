"""Item 287 P2/P3: a Benders solve ends with its final solve, and the run writes the result tables of a monolithic
run; without the final solve result a chained Benders solve writes its investment-only results (P3).

After the Benders loop, the whole model of the solve is solved once with every investment decision fixed to the
Benders incumbent (``_run_one`` in ``_orchestration._cascade``), on the normal monolithic path.  Oracles are relational: each
Benders run is compared with its **monolithic twin**, the same database with ``solve.decomposition = none`` on
the Benders solve (the values come from the twin, never from the new code).

* **T3** ``lh2_three_region_trade_invest`` (one Benders solve, the last): every csv the twin writes is written;
  ``costs_discounted``, ``summary_solve`` and the capacity tables (``invested`` included) equal the twin's within
  ``max(gap, 1e-6) * |objective|``; the investment marginal values are written and finite; the final objective is
  between the Benders bounds; exit 0, parquet ``written``, the run record has ``benders.final_solve.accepted``.
* **T4** the same with ``--benders-final-solve off``: the investment-only results (no solve of the run has a
  dispatch): the capacity tables and the investment cost lines equal the twin's within the gap, the other cost lines
  are 0, ``summary_solve``'s objective is the Benders upper bound, no table per time step, no dispatch or
  investment marginal table; W-0570 and W-0571, parquet ``written``, exit 0.
* **T7** ``lh2_three_region_invest`` (Benders invest solve, then a dispatch solve) against the monolithic chain:
  cost, capacity and summary tables within the gap, the investment marginal tables written, the same warning
  codes; flows only as totals per period.
* **T8** ``benders_max_iter = 1``: the Benders solve does not converge; the final solve still runs and the tables
  are written, the non-convergence banner fires, the run record keeps ``not_converged``, exit 0.
* **T9** (the last-solve half) the final solve not accepted (acceptance patched): W-0572, the Benders step and its
  handoff stay, ``benders.final_solve.accepted`` false, the investment-only results of T4, exit 0.
* **T1** (P3) the chained Benders solve with ``--benders-final-solve off``: its investments, their costs and its
  ``summary_solve`` row equal the monolithic chain's within the gap; ``existing + invested - divested = total``;
  no investment marginal table, W-0571 once.
* **T2** (P3) the same with built capacity retired (build 100 MW, retire 40): the retirement and salvage lines.
* **T9** (P3, the chained half) the final solve of the chained Benders solve not accepted: W-0572 and the same
  investment-only results as T1.

* **M1** (review) the final solve's solver path raises: a solve outcome (``SolveOutcomeError`` /
  ``FlexToolSolveOutcomeError``) or a ``MemoryError`` (writing the MPS, building the model) is W-0572 and exit 0;
  a licence, configuration or internal error fails the run (non-zero exit, no W-0572).

The runs are CLI subprocesses (``cmd_run_flextool``), started together; T9 runs the CLI in this process.
"""
from __future__ import annotations

import csv
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from flextool import run_record
from tests.engine._unit_db import b64, make_db
from tests.engine.test_benders_final_pin import RETIRE_BUILT

pytestmark = pytest.mark.solver

REPO = Path(__file__).resolve().parents[2]
LH2_JSON = REPO / "tests" / "fixtures" / "lh2_three_region.json"
TRADE_JSON = REPO / "tests" / "fixtures" / "lh2_three_region_trade_invest.json"
TRADE_CHAIN = ["lh2_three_region", "lh2_three_region_trade_invest"]
INVEST_CHAIN = ["lh2_three_region", "lh2_three_region_invest"]
TRADE_SOLVE = "lh2_trade_invest"
INVEST_SOLVE = "lh2_invest"

#: Tables compared value by value (numeric columns, rows keyed by their text columns).
COST_TABLES = ("costs_discounted.csv", "summary_solve.csv", "annualized_costs__d.csv", "costs_discounted__d.csv")
CAPACITY_TABLES = ("unit_capacity__d.csv", "connection_capacity__d.csv", "storage_capacity__d.csv")
INVEST_MARGINAL = ("connection_invest_marginal__d.csv", "unit_invest_marginal__d.csv",
                   "storage_invest_marginal__d.csv")


def _none(solve: str) -> list:
    return [["solve", solve, "decomposition", b64("none", "str")]]


def _array(items: list[str], index_name: str) -> list:
    return b64({"type": "array", "value_type": "str", "data": items, "index_name": index_name}, "array")


#: The invest chain reordered: the dispatch solve (y2030) first, then the Benders solve of y2035 (its investments
#: and its own dispatch period y2035, which no other solve realizes).
LAST_AFTER_DISPATCH = [
    ["model", "flexTool", "solves", _array(["lh2_dispatch", INVEST_SOLVE], "sequence_index")],
    ["solve", INVEST_SOLVE, "invest_periods", _array(["y2035"], "period")],
    ["solve", INVEST_SOLVE, "realized_invest_periods", _array(["y2035"], "period")],
    ["solve", INVEST_SOLVE, "realized_periods", _array(["y2035"], "period")],
    ["solve", INVEST_SOLVE, "period_timeset",
     b64({"type": "map", "index_type": "str", "index_name": "period", "rank": 1, "data": [["y2035", "week168"]]},
         "map")],
]


ONE_ITERATION = [["solve", TRADE_SOLVE, "benders_max_iter", b64(1.0, "float")]]

#: name -> (fixture, base chain, override values, extra CLI flags)
RUNS = {
    "ti_benders": (TRADE_JSON, TRADE_CHAIN, [], []),
    "ti_mono": (TRADE_JSON, TRADE_CHAIN, _none(TRADE_SOLVE), []),
    "ti_off": (TRADE_JSON, TRADE_CHAIN, [], ["--benders-final-solve", "off"]),
    "ti_one_iter": (TRADE_JSON, TRADE_CHAIN, ONE_ITERATION, []),
    "inv_benders": (LH2_JSON, INVEST_CHAIN, [], []),
    "inv_mono": (LH2_JSON, INVEST_CHAIN, _none(INVEST_SOLVE), []),
    # P3: the chained Benders solve with its final solve off writes its investment-only results.
    "inv_off": (LH2_JSON, INVEST_CHAIN, [], ["--benders-final-solve", "off"]),
    "ret_off": (LH2_JSON, INVEST_CHAIN, RETIRE_BUILT, ["--benders-final-solve", "off"]),
    "ret_mono": (LH2_JSON, INVEST_CHAIN, RETIRE_BUILT + _none(INVEST_SOLVE), []),
    # The Benders solve last, after a dispatch solve of another period: its period y2035 has no dispatch.
    "last_off": (LH2_JSON, INVEST_CHAIN, LAST_AFTER_DISPATCH, ["--benders-final-solve", "off"]),
    "last_mono": (LH2_JSON, INVEST_CHAIN, LAST_AFTER_DISPATCH + _none(INVEST_SOLVE), []),
}


class Run:
    def __init__(self, name: str, scenario: str, root: Path, result: subprocess.CompletedProcess):
        self.name, self.scenario, self.root, self.result = name, scenario, root, result
        self.csv = root / "out" / "output_csv" / scenario
        self.parquet = root / "out" / "output_parquet" / scenario

    @property
    def out(self) -> str:
        return self.result.stdout + self.result.stderr

    def status(self) -> dict:
        status = run_record.read_status_file(self.parquet)
        assert status is not None, self.out
        return status

    def table(self, name: str) -> list[dict]:
        with open(self.csv / name, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def codes(self) -> set[str]:
        return set(re.findall(r"\[(W-\d{4})\]", self.out))

    def bounds(self) -> tuple[float, float]:
        lb = re.search(r"lower bound \(valid\) = (\S+)", self.out)
        ub = re.search(r"upper bound \(best\)  = (\S+)", self.out)
        assert lb and ub, self.out
        return float(lb.group(1)), float(ub.group(1))

    def gap(self) -> float:
        return float(re.findall(r"optimality gap\s+= (\S+)", self.out)[-1])


def _cli(name: str, url: str, scenario: str, root: Path, flags: list[str]) -> Run:
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, FLEXTOOL_THREADS="1", PYTHONIOENCODING="utf-8")
    env.pop("FLEXTOOL_BENDERS_FINAL_SOLVE", None)
    result = subprocess.run(
        [sys.executable, "-m", "flextool.cli.cmd_run_flextool", url, "--scenario-name", scenario,
         "--work-folder", str(root / "work"), "--output-location", str(root / "out"),
         "--write-methods", "csv", "parquet", *flags],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(REPO), env=env, timeout=900,
    )
    return Run(name, scenario, root, result)


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[str, Run]:
    jobs = []
    for name, (fixture, chain, values, flags) in RUNS.items():
        url, scenario = make_db(tmp_path_factory, alt=f"p287p2_{name}", values=values, base_chain=chain,
                                fixture_json=fixture)
        jobs.append((name, url, scenario, tmp_path_factory.mktemp(f"p287p2_{name}_run"), flags))
    with ThreadPoolExecutor(max_workers=min(len(jobs), 9)) as pool:
        done = list(pool.map(lambda job: _cli(*job), jobs))
    return {run.name: run for run in done}


def _ok(run: Run) -> None:
    assert run.result.returncode == 0, run.out


def _numeric(value: str) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _cells(run: Run, name: str) -> list[list[str]]:
    with open(run.csv / name, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def _assert_table_close(a: Run, b: Run, name: str, atol: float) -> None:
    """Row by row (the twins write the same rows in the same order): equal text cells, numbers within *atol*
    (an empty cell is 0)."""
    ra, rb = _cells(a, name), _cells(b, name)
    assert len(ra) == len(rb), f"{name}: {len(ra)} rows, the twin {len(rb)}"
    for row_a, row_b in zip(ra, rb):
        if row_a and "Output at" in row_a[0]:
            continue  # the time the table was written
        assert len(row_a) == len(row_b), (name, row_a, row_b)
        for x, y in zip(row_a, row_b):
            nx, ny = _numeric(x), _numeric(y)
            if (nx is None and x != "") or (ny is None and y != ""):
                assert x == y, (name, row_a, row_b)
            else:
                assert (nx or 0.0) == pytest.approx(ny or 0.0, abs=atol), (name, row_a, row_b)


def _objective(run: Run) -> float:
    """The objective (CUR) of the run's first solve, from its run record."""
    status = run.status()
    objs = [s["objective"] for s in status["solves"] if s["objective"] is not None]
    assert objs, status
    return objs[0]


def _tolerance(benders: Run, mono_obj: float) -> float:
    # Costs are in M CUR, the objective of the run record in CUR.
    return max(benders.gap(), 1e-6) * abs(mono_obj) / 1e6


# ---------------------------------------------------------------------------------------------------------------
# T3: Benders last, final solve on
# ---------------------------------------------------------------------------------------------------------------


def test_benders_last_writes_the_tables_of_the_monolith(runs):
    bend, mono = runs["ti_benders"], runs["ti_mono"]
    _ok(bend)
    _ok(mono)
    mono_files = {p.name for p in mono.csv.glob("*.csv")} - {"timings.csv"}
    bend_files = {p.name for p in bend.csv.glob("*.csv")}
    assert mono_files <= bend_files, sorted(mono_files - bend_files)
    atol = _tolerance(bend, _objective(mono))
    for name in COST_TABLES:
        _assert_table_close(bend, mono, name, atol)
    for name in CAPACITY_TABLES:
        _assert_table_close(bend, mono, name, max(atol, 1e-6))
    invested = [r for r in bend.table("connection_capacity__d.csv") if _numeric(r.get("invested", "")) or 0.0]
    assert invested, "the trade pipes' investment is not in connection_capacity__d"
    marginal = bend.table("connection_invest_marginal__d.csv")
    assert marginal and all(math.isfinite(v) for r in marginal for v in map(_numeric, r.values()) if v is not None)
    assert (bend.parquet / "dual_invest_effective_connection_d_e.parquet").is_file()


def test_benders_last_final_objective_is_inside_the_bounds_and_recorded(runs):
    bend = runs["ti_benders"]
    _ok(bend)
    lb, ub = bend.bounds()
    status = bend.status()
    assert status["state"] == "succeeded" and status["exit_code"] == 0
    assert status["outputs"]["parquet_state"] == "written"
    [solve] = status["solves"]
    assert (solve["kind"], solve["state"], solve["acceptance"]) == ("benders", "accepted", "converged")
    final = solve["benders"]["final_solve"]
    assert final["accepted"] is True and final["model_status"] == "kOptimal"
    slack = 1e-5 * abs(ub)  # the log prints the bounds to 6 digits
    assert lb - slack <= final["objective"] <= ub + slack
    assert "W-0572" not in bend.codes()
    assert "--benders-final-solve off" in bend.out


# ---------------------------------------------------------------------------------------------------------------
# T4: Benders last, final solve off
# ---------------------------------------------------------------------------------------------------------------


#: The cost categories of investments, retirements and fixed costs (costs_discounted.csv): what a Benders solve
#: without a dispatch reports; every other category is an operation or penalty cost.
INVESTMENT_COST_LINES = ("investment", "replacement", "extension", "retirement", "salvage", "fixed cost pre-existing",
                         "fixed cost invested", "fixed cost reduction of divestments")
#: Tables of the dispatch (a sample over flows, nodes, prices, storage and emissions).
DISPATCH_TABLES = ("unit__outputNode__d.csv", "connection__d.csv", "node__d.csv", "node_prices__dt.csv",
                   "storage_state__dt.csv", "co2.csv")


def _assert_lone_investment_results(run: Run, mono: Run, upper_bound: float) -> None:
    """*run*: a run whose only solve is a Benders solve without a final solve result.  Its tables are the
    investment-only ones: the capacity tables and the investment cost categories as the monolithic twin *mono*
    within the gap, no operation or penalty category (not written as 0); ``summary_solve``'s objective = the
    Benders upper bound (CUR, the log's 6 digits) and no total, operation, penalty or emission line; no table per
    time step, no dispatch table, no dispatch plot group, no investment marginal table, parquet ``written``."""
    _ok(run)
    _ok(mono)
    atol = _tolerance(run, _objective(mono))
    for name in CAPACITY_TABLES:
        _assert_table_close(run, mono, name, max(atol, 1e-6))
    invested = [r for r in run.table("connection_capacity__d.csv") if _numeric(r.get("invested", "")) or 0.0]
    assert invested, "the trade pipes' investment is not in connection_capacity__d"
    lines = {r[0]: _numeric(r[1]) or 0.0 for r in _cells(run, "costs_discounted.csv")[1:] if len(r) > 1}
    lines_mono = {r[0]: _numeric(r[1]) or 0.0 for r in _cells(mono, "costs_discounted.csv")[1:] if len(r) > 1}
    assert lines.keys() == {line for line in lines_mono if line in INVESTMENT_COST_LINES}, lines.keys()
    assert lines["investment"] > 0
    for line, value in lines.items():
        assert value == pytest.approx(lines_mono[line], abs=atol), (line, value, lines_mono[line])
    summary = _cells(run, "summary_solve.csv")
    [objective_row] = [r for r in summary if r and r[0] == TRADE_SOLVE]
    assert float(objective_row[1]) == pytest.approx(upper_bound / 1e6, rel=1e-5), objective_row
    labels = {r[0] for r in summary if r}
    assert not [x for x in labels if x.startswith(("Total cost", "Operational costs", "Penalty", "CO2"))], \
        sorted(labels)
    assert "Investment (M CUR)" in labels
    written = {p.name for p in run.csv.glob("*.csv")}
    assert not [n for n in written if "__dt" in n or n.startswith("nodeGroupDispatch")], sorted(written)
    assert not written & set(DISPATCH_TABLES) and not written & set(INVEST_MARGINAL), sorted(written)
    assert run.status()["outputs"]["parquet_state"] == "written"


def test_benders_last_after_a_dispatch_solve_has_no_dispatch_rows_for_its_period(runs):
    """The dispatch solve (y2030) then the Benders solve (y2035) with its final solve off: the dispatch solve's
    results are the monolithic chain's (its y2030 rows of the dispatch and cost tables); the Benders period y2035
    has its capacities (= the monolithic chain's within the gap) and its investment cost, but no row in a dispatch
    table and empty operation and penalty cost cells; the y2035 rows are labelled with the Benders solve."""
    off, mono = runs["last_off"], runs["last_mono"]
    _ok(off)
    _ok(mono)
    assert "W-0570" in off.codes(), off.out
    atol = _tolerance(off, sum(s["objective"] for s in mono.status()["solves"]))
    for name in CAPACITY_TABLES:
        _assert_table_close(off, mono, name, max(atol, 1e-6))
    for name in DISPATCH_TABLES[:3] + ("unit__inputNode__d.csv", "slack__upward__node_state__d.csv"):
        periods = {r["period"] for r in off.table(name) if r.get("period")}
        assert periods == {"y2030"}, (name, periods)
        mono_rows = [r for r in mono.table(name) if r.get("period") == "y2030"]
        off_rows = [r for r in off.table(name) if r.get("period") == "y2030"]
        assert off_rows == mono_rows, name
    costs = {r["period"]: r for r in off.table("costs_discounted__d.csv")}
    mono_costs = {r["period"]: r for r in mono.table("costs_discounted__d.csv")}
    assert costs["y2035"]["solve"] == INVEST_SOLVE
    assert (_numeric(costs["y2035"]["investment"]) or 0.0) > 0
    assert _numeric(costs["y2035"]["investment"]) == pytest.approx(_numeric(mono_costs["y2035"]["investment"]),
                                                                   abs=atol)
    operational = [k for k in costs["y2035"] if k not in ("solve", "period", *INVESTMENT_COST_LINES)]
    assert operational and all(costs["y2035"][k] == "" for k in operational), costs["y2035"]
    for k in operational:
        assert _numeric(costs["y2030"][k]) == pytest.approx(_numeric(mono_costs["y2030"][k]) or 0.0, abs=atol), k


def test_the_results_database_made_from_these_results_names_the_last_solve(runs, tmp_path):
    """The discounted costs of the run are one value of the results database, under the last solve of the run: the Benders solve,
    also when the database is written again from the result files, whose last time step is one of the dispatch solve."""
    from spinedb_api import from_database

    from flextool.process_outputs.write_outputs import write_outputs
    from flextool.update_flextool.db_handle import open_database_mapping

    off, url = runs["last_off"], f"sqlite:///{tmp_path / 'results.sqlite'}"
    _ok(off)
    out = str(off.root / "out")
    write_outputs(scenario_name=off.scenario, output_location=out, fallback_output_location=out, subdir=off.scenario,
                  read_parquet_dir=True, write_methods=["spinedb"], results_db_url=url)
    with open_database_mapping(url) as db:
        [costs] = db.find_parameter_values(entity_class_name="model", parameter_definition_name="cost_discounted_solve")
        solves = {str(solve) for category in from_database(costs["value"], costs["type"]).values for solve in category.indexes}
    assert solves == {INVEST_SOLVE}


def test_benders_last_with_the_final_solve_off_writes_its_investment_results(runs):
    off, mono = runs["ti_off"], runs["ti_mono"]
    _assert_lone_investment_results(off, mono, off.bounds()[1])
    assert {"W-0570", "W-0571"} <= off.codes(), off.out
    status = off.status()
    [solve] = status["solves"]
    assert solve["acceptance"] == "converged" and "final_solve" not in (solve["benders"] or {})
    assert "final solve: the whole model" not in off.out


# ---------------------------------------------------------------------------------------------------------------
# T7: Benders invest solve, then a dispatch solve
# ---------------------------------------------------------------------------------------------------------------


def test_benders_chain_writes_the_tables_of_the_monolithic_chain(runs):
    bend, mono = runs["inv_benders"], runs["inv_mono"]
    _ok(bend)
    _ok(mono)
    atol = _tolerance(bend, sum(s["objective"] for s in mono.status()["solves"]))
    for name in COST_TABLES:
        _assert_table_close(bend, mono, name, atol)
    for name in CAPACITY_TABLES:
        _assert_table_close(bend, mono, name, max(atol, 1e-6))
    present = [n for n in INVEST_MARGINAL if (mono.csv / n).is_file()]
    assert present and all((bend.csv / n).is_file() for n in present), present
    assert bend.codes() == mono.codes(), (bend.codes(), mono.codes())
    # Flows: totals per period only (two optimal dispatches may differ).
    for name in ("unit__outputNode__d.csv", "connection__d.csv"):
        def totals(run: Run) -> dict[str, float]:
            out: dict[str, float] = {}
            for row in run.table(name):
                period = row.get("period", "")
                out[period] = out.get(period, 0.0) + sum(abs(_numeric(v) or 0.0) for k, v in row.items()
                                                         if k not in ("solve", "period"))
            return out
        tb, tm = totals(bend), totals(mono)
        assert tb.keys() == tm.keys()
        for period in tm:
            assert tb[period] == pytest.approx(tm[period], rel=1e-3), (name, period)


def test_benders_chain_records_the_final_solve(runs):
    bend = runs["inv_benders"]
    _ok(bend)
    status = bend.status()
    assert status["outputs"]["parquet_state"] == "written"
    entry = next(s for s in status["solves"] if s["name"] == INVEST_SOLVE)
    assert entry["acceptance"] == "converged" and entry["benders"]["final_solve"]["accepted"] is True


# ---------------------------------------------------------------------------------------------------------------
# T8: the Benders solve does not converge
# ---------------------------------------------------------------------------------------------------------------


def test_not_converged_benders_runs_the_final_solve_and_stays_not_converged(runs):
    one = runs["ti_one_iter"]
    _ok(one)
    assert "DID NOT CONVERGE" in one.out
    assert "did NOT meet its convergence tolerance" in one.out, "the non-convergence banner did not fire"
    status = one.status()
    [solve] = status["solves"]
    assert (solve["state"], solve["acceptance"]) == ("accepted", "not_converged")
    assert status["verdict"] == "not_converged"
    assert solve["benders"]["final_solve"]["accepted"] is True
    assert status["outputs"]["parquet_state"] == "written"
    assert (one.csv / "summary_solve.csv").is_file()
    lb, ub = one.bounds()
    assert solve["benders"]["final_solve"]["objective"] <= ub + 1e-5 * abs(ub)


# ---------------------------------------------------------------------------------------------------------------
# T9 (last-solve half): the final solve is not accepted
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture
def restore_env():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_final_solve_not_accepted_keeps_the_benders_result(runs, restore_env, monkeypatch, tmp_path_factory, capsys,
                                                          caplog):
    import dataclasses

    from flextool.cli import cmd_run_flextool
    from flextool.engine.solve import _orchestration

    real = _orchestration._lp_solver.classify_acceptance
    seen = []

    def reject(sol, **kwargs):
        acc = real(sol, **kwargs)
        seen.append(kwargs.get("solve_name"))
        return dataclasses.replace(acc, accepted=False, near_optimal=False, model_status="kInfeasible",
                                   message="patched: not accepted")

    monkeypatch.setattr(_orchestration._lp_solver, "classify_acceptance", reject)
    from flextool.engine.solve import _benders
    results = []
    real_solve_benders = _benders.solve_benders

    def capture(*args, **kwargs):
        results.append(real_solve_benders(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(_benders, "solve_benders", capture)
    url, scenario = make_db(tmp_path_factory, alt="p287p2_reject", values=[], base_chain=TRADE_CHAIN,
                            fixture_json=TRADE_JSON)
    root = tmp_path_factory.mktemp("p287p2_reject_run")
    os.environ.pop("FLEXTOOL_BENDERS_FINAL_SOLVE", None)
    monkeypatch.setattr(sys, "argv", [
        "cmd_run_flextool", url, "--scenario-name", scenario, "--work-folder", str(root / "work"),
        "--output-location", str(root / "out"), "--write-methods", "csv", "parquet",
    ])
    code = 0
    try:
        cmd_run_flextool.main()
    except SystemExit as exc:
        code = exc.code or 0
    out = capsys.readouterr()
    folder = root / "out" / "output_parquet" / scenario
    text = out.out + out.err + "\n".join(r.getMessage() for r in caplog.records)
    assert code == 0, text
    assert seen == [TRADE_SOLVE], seen
    assert "failed (kInfeasible) [W-0572]" in text, text
    assert "[W-0570]" not in text and "[W-0571]" not in text
    rejected = Run("reject", scenario, root, subprocess.CompletedProcess([], 0, stdout=text, stderr=""))
    _assert_lone_investment_results(rejected, runs["ti_mono"], rejected.bounds()[1])
    # The invested capacity of the pipes (MW) is the Benders result's, which is per unit size: the trade pipes have
    # no virtual_unitsize and existing 0 in the fixture, so one unit is 1000 MW (docs/reference/connections.md).
    [bres] = results
    invested = {r["connection"]: _numeric(r["invested"]) or 0.0 for r in rejected.table("connection_capacity__d.csv")
                if r["connection"] in bres.invest}
    assert invested.keys() == bres.invest.keys() and any(bres.invest.values()), (invested, bres.invest)
    for conn, value in bres.invest.items():
        assert invested[conn] == pytest.approx(value * 1000.0, rel=1e-6, abs=1e-6), conn
    status = run_record.read_status_file(folder)
    assert status["state"] == "succeeded"
    [solve] = status["solves"]
    assert (solve["state"], solve["acceptance"]) == ("accepted", "converged")
    assert solve["benders"]["final_solve"] == {"accepted": False, "model_status": "kInfeasible",
                                               "objective": solve["benders"]["final_solve"]["objective"]}


def test_final_solve_not_accepted_keeps_the_benders_step_and_handoff(monkeypatch, tmp_path_factory):
    import dataclasses

    from flextool.engine import run_chain_from_db
    from flextool.engine.solve import _orchestration

    real = _orchestration._lp_solver.classify_acceptance
    monkeypatch.setattr(_orchestration._lp_solver, "classify_acceptance", lambda sol, **kw: dataclasses.replace(
        real(sol, **kw), accepted=False, near_optimal=False, model_status="kInfeasible", message="patched"))
    monkeypatch.delenv("FLEXTOOL_BENDERS_FINAL_SOLVE", raising=False)
    url, scenario = make_db(tmp_path_factory, alt="p287p2_reject_steps", values=[], base_chain=TRADE_CHAIN,
                            fixture_json=TRADE_JSON)
    steps = run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp("p287p2_reject_steps_w"),
                              keep_solutions=True)
    [step] = steps.values()
    assert step.is_benders and step.benders_results == "invest_slice" and step.optimal is True
    assert isinstance(step.solution, _orchestration.SnapshotSolution)
    assert step.handoff is not None and not step.handoff.is_empty()


# ---------------------------------------------------------------------------------------------------------------
# P3, T1 / T2: a chained Benders solve with its final solve off writes its investment-only results
# ---------------------------------------------------------------------------------------------------------------


def _assert_investment_only_results(run: Run, mono: Run, *, capacities: bool = True) -> None:
    """*run* (a chained Benders solve without a final solve result) against the monolithic chain *mono*: the cost
    and summary tables within the gap, the capacity tables (*capacities*: the fixture's optimum is unique, invariant
    4 of the design), the capacity rows add up, no investment marginal table."""
    _ok(run)
    _ok(mono)
    atol = _tolerance(run, sum(s["objective"] for s in mono.status()["solves"]))
    for name in COST_TABLES:
        _assert_table_close(run, mono, name, atol)
    if capacities:
        for name in CAPACITY_TABLES:
            _assert_table_close(run, mono, name, max(atol, 1e-6))
    assert any(row and row[0] == INVEST_SOLVE for row in _cells(run, "summary_solve.csv")), "no summary_solve row"
    rows = run.table("unit_capacity__d.csv")
    assert any((_numeric(r["invested"]) or 0.0) > 0 for r in rows), "no investment in unit_capacity__d"
    assert {r["solve"] for r in rows} == {INVEST_SOLVE}
    for name in CAPACITY_TABLES:
        for r in run.table(name):
            if _numeric(r.get("in_construction", "")):
                continue
            got = (_numeric(r["existing"]) or 0.0) + (_numeric(r["invested"]) or 0.0) - (
                _numeric(r["divested"]) or 0.0)
            assert got == pytest.approx(_numeric(r["total"]) or 0.0, abs=1e-6), (name, r)
    present = [n for n in INVEST_MARGINAL if (mono.csv / n).is_file()]
    assert present, "the monolithic chain writes investment marginal values"
    assert not [n for n in INVEST_MARGINAL if (run.csv / n).is_file()]
    assert not (run.parquet / "dual_invest_effective_unit_d_e.parquet").exists()
    assert run.status()["outputs"]["parquet_state"] == "written"


def test_chained_benders_with_the_final_solve_off_writes_its_investments_and_costs(runs):
    off, mono = runs["inv_off"], runs["inv_mono"]
    _assert_investment_only_results(off, mono)
    assert off.out.count("[W-0571]") == 1, off.out
    assert "W-0570" not in off.codes() and "W-0572" not in off.codes()
    assert off.codes() - {"W-0571"} == mono.codes(), (off.codes(), mono.codes())
    assert "final solve: the whole model" not in off.out


def test_chained_benders_with_the_final_solve_off_writes_its_retirements(runs):
    off, mono = runs["ret_off"], runs["ret_mono"]
    # The salvage makes the objective large and the Benders gap loose for wind_B (an investment of a few M CUR
    # within the gap): the capacities are compared on the retiring unit only.
    _assert_investment_only_results(off, mono, capacities=False)
    [wind_off] = [r for r in off.table("unit_capacity__d.csv") if r["unit"] == "wind_A"]
    [wind_mono] = [r for r in mono.table("unit_capacity__d.csv") if r["unit"] == "wind_A"]
    assert (_numeric(wind_mono["invested"]), _numeric(wind_mono["divested"])) == (100.0, 40.0), wind_mono
    for col in ("existing", "invested", "divested", "total"):
        assert _numeric(wind_off[col]) == pytest.approx(_numeric(wind_mono[col]), rel=1e-6), (col, wind_off)
    lines_off = {r[0]: _numeric(r[1]) for r in _cells(off, "costs_discounted.csv")[1:] if len(r) > 1}
    lines_mono = {r[0]: _numeric(r[1]) for r in _cells(mono, "costs_discounted.csv")[1:] if len(r) > 1}
    for line in ("retirement", "salvage"):
        assert lines_mono[line], (line, lines_mono)
        assert lines_off[line] == pytest.approx(lines_mono[line], rel=1e-6), line


# ---------------------------------------------------------------------------------------------------------------
# P3, T9 (the chained half): the final solve of a chained Benders solve is not accepted
# ---------------------------------------------------------------------------------------------------------------


def test_chained_final_solve_not_accepted_writes_the_investment_only_results(runs, restore_env, monkeypatch,
                                                                             tmp_path_factory, capsys, caplog):
    import dataclasses

    from flextool.cli import cmd_run_flextool
    from flextool.engine.solve import _orchestration

    real = _orchestration._lp_solver.classify_acceptance

    def reject(sol, **kwargs):
        acc = real(sol, **kwargs)
        if kwargs.get("solve_name") != INVEST_SOLVE:
            return acc
        return dataclasses.replace(acc, accepted=False, near_optimal=False, model_status="kInfeasible",
                                   message="patched: not accepted")

    monkeypatch.setattr(_orchestration._lp_solver, "classify_acceptance", reject)
    url, scenario = make_db(tmp_path_factory, alt="p287p3_reject", values=[], base_chain=INVEST_CHAIN,
                            fixture_json=LH2_JSON)
    root = tmp_path_factory.mktemp("p287p3_reject_run")
    os.environ.pop("FLEXTOOL_BENDERS_FINAL_SOLVE", None)
    monkeypatch.setattr(sys, "argv", [
        "cmd_run_flextool", url, "--scenario-name", scenario, "--work-folder", str(root / "work"),
        "--output-location", str(root / "out"), "--write-methods", "csv", "parquet",
    ])
    code = 0
    try:
        cmd_run_flextool.main()
    except SystemExit as exc:
        code = exc.code or 0
    out = capsys.readouterr()
    text = out.out + out.err + "\n".join(r.getMessage() for r in caplog.records)
    assert code == 0, text
    assert "failed (kInfeasible) [W-0572]" in text, text
    assert "[W-0571]" not in text
    rejected = Run("reject", scenario, root, subprocess.CompletedProcess([], 0, stdout=text, stderr=""))
    _assert_investment_only_results(rejected, runs["inv_mono"])
    entry = next(s for s in rejected.status()["solves"] if s["name"] == INVEST_SOLVE)
    assert entry["acceptance"] == "converged" and entry["benders"]["final_solve"]["accepted"] is False



# ---------------------------------------------------------------------------------------------------------------
# Review M1: only a genuine solve outcome (or running out of memory) is a failed final solve; a configuration,
# licence or internal error fails the run
# ---------------------------------------------------------------------------------------------------------------


def _cli_in_process(alt: str, monkeypatch, tmp_path_factory, capsys, caplog) -> tuple[int, str]:
    """``cmd_run_flextool`` on the trade-invest chain (one Benders solve, the last), in this process: the exit
    code and the console + log text.  One Benders iteration: the final solve runs after a solve that has not converged,
    too (T8), and only the final solve matters here."""
    from flextool.cli import cmd_run_flextool

    url, scenario = make_db(tmp_path_factory, alt=alt, values=ONE_ITERATION, base_chain=TRADE_CHAIN, fixture_json=TRADE_JSON)
    root = tmp_path_factory.mktemp(f"{alt}_run")
    monkeypatch.delenv("FLEXTOOL_BENDERS_FINAL_SOLVE", raising=False)
    monkeypatch.setattr(sys, "argv", [
        "cmd_run_flextool", url, "--scenario-name", scenario, "--work-folder", str(root / "work"),
        "--output-location", str(root / "out"), "--write-methods", "csv",
    ])
    code = 0
    try:
        cmd_run_flextool.main()
    except SystemExit as exc:
        code = exc.code or 0
    out = capsys.readouterr()
    return code, out.out + out.err + "\n".join(r.getMessage() for r in caplog.records)


def _final_solve_raises(monkeypatch, exc: BaseException) -> list[str]:
    """The final solve's ``run_one_solve`` raises *exc* (the Benders loop does not go through it)."""
    from flextool.engine.solve import _solver_dispatch

    calls: list[str] = []

    def failing(pb, cfg, **kwargs):
        calls.append(kwargs.get("solve_name"))
        raise exc

    monkeypatch.setattr(_solver_dispatch, "run_one_solve", failing)
    return calls


@pytest.mark.parametrize("make_exc", [
    lambda: __import__("flextool.engine.solve._subprocess_solve", fromlist=["x"]).SolveOutcomeError(
        "'gurobi' reports that solve 'lh2_trade_invest' is infeasible; there is no solution to use."),
    lambda: __import__("flextool.engine.solve._solver_dispatch", fromlist=["x"]).FlexToolSolveOutcomeError(
        "Solver 'gurobi' failed for solve 'lh2_trade_invest': did not stop at its own time limit"),
], ids=["outcome", "outcome_via_dispatch"])
def test_final_solve_without_a_solution_is_w0572_and_exit_0(make_exc, restore_env, monkeypatch, tmp_path_factory,
                                                             capsys, caplog):
    calls = _final_solve_raises(monkeypatch, make_exc())
    code, text = _cli_in_process("m1_outcome", monkeypatch, tmp_path_factory, capsys, caplog)
    assert calls == [TRADE_SOLVE], calls
    assert code == 0, text
    assert "failed (the solver gave no solution) [W-0572]" in text, text


@pytest.mark.parametrize("make_exc", [
    lambda: __import__("flextool.engine.solve._solver_dispatch", fromlist=["x"]).FlexToolUserError(
        "Solver 'gurobi' subprocess failed a license check.  Details: no licence."),
    lambda: RuntimeError("'gurobi' CLI binary ('gurobi_cl') was not found on $PATH"),
    lambda: ValueError("an internal error"),
], ids=["licence", "configuration", "internal"])
def test_final_solve_configuration_or_internal_error_fails_the_run(make_exc, restore_env, monkeypatch,
                                                                    tmp_path_factory, capsys, caplog):
    calls = _final_solve_raises(monkeypatch, make_exc())
    code, text = _cli_in_process("m1_config", monkeypatch, tmp_path_factory, capsys, caplog)
    assert calls == [TRADE_SOLVE], calls
    assert code != 0, text
    assert "[W-0572]" not in text, text


def test_final_solve_out_of_memory_writing_the_mps_is_w0572(restore_env, monkeypatch, tmp_path_factory, capsys,
                                                              caplog):
    _final_solve_raises(monkeypatch, MemoryError())
    code, text = _cli_in_process("m1_mem_write", monkeypatch, tmp_path_factory, capsys, caplog)
    assert code == 0, text
    assert "failed (out of memory; see --benders-final-solve off) [W-0572]" in text, text


def test_final_solve_out_of_memory_building_the_model_is_w0572(restore_env, monkeypatch, tmp_path_factory, capsys,
                                                                 caplog):
    from flextool.engine.model import core

    real = core.build_flextool
    calls: list[str] = []

    def failing(pb, data, **kwargs):
        if kwargs.get("solve_name") == TRADE_SOLVE:  # the final solve (the Benders loop names no solve)
            calls.append(TRADE_SOLVE)
            raise MemoryError("Unable to allocate 40.0 GiB")
        return real(pb, data, **kwargs)

    monkeypatch.setattr(core, "build_flextool", failing)
    code, text = _cli_in_process("m1_mem_build", monkeypatch, tmp_path_factory, capsys, caplog)
    assert calls == [TRADE_SOLVE], calls
    assert code == 0, text
    assert "failed (out of memory; see --benders-final-solve off) [W-0572]" in text, text


# ---------------------------------------------------------------------------------------------------------------
# The investment-only results snap their derived capacities within the floors of the Benders solves
# ---------------------------------------------------------------------------------------------------------------


#: ``{unit: (its unit size in MW, the noise in multiples of the thresholds)}``: two units that invest nothing.
NOISE = {"wind_C": (800.0, 0.5), "coal_A": (20.0, 50.0)}


def test_final_solve_off_snaps_cohort_capacity_within_the_benders_floors(restore_env, monkeypatch, tmp_path_factory, capsys):
    """The Benders solve of y2035, last after a dispatch solve of y2030 (``LAST_AFTER_DISPATCH``), with
    ``--benders-final-solve off``: its investment-only results are the only ones of y2035.  wind_C and coal_A (which may
    invest here, at a cost far above the wind's) invest nothing.  After each region's solution is snapped, their investment
    columns get *factor* × the sum of the thresholds of the four decisions that build a capacity (``v_invest_p`` alone
    here: tolerance 1e-7 → 1e-7 units), a value the snap did not see.  A unit's size is its existing capacity (no
    ``virtual_unitsize``), so its investment cohort is factor × 1e-7 × size and its floor
    (``_cohort_capacity._decision_floor``) 1e-7 × size.  wind_C, 800 MW, factor 0.5: 4e-5 MW, noise, reported as 0; coal_A,
    20 MW, factor 50: 1e-4 MW, a real small investment, kept.  Before, the investment-only results had no floors (floor
    0) and reported the 4e-5 MW of noise."""
    from flextool.cli import cmd_run_flextool
    from flextool.engine.output import _solution_noise

    real = _solution_noise.snapped_values
    families = ("v_invest_p", "v_divest_p", "v_divest_built_p", "v_extend_p")
    added: dict[str, float] = {}

    def noisy(sol, problem):
        got = real(sol, problem)
        var = getattr(sol, "_vars", {}).get("v_invest_p")
        if got is None or var is None or var.frame.height == 0:
            return got
        x, floors = got
        x = x.copy()
        for name, cid in zip(var.frame["p"].cast(str).to_list(), var.frame["col_id"].to_list()):
            if name in NOISE:
                assert x[cid] == 0.0, name
                x[cid] = added[name] = NOISE[name][1] * sum(floors.threshold(f) for f in families)
        return x, floors

    monkeypatch.setattr(_solution_noise, "snapped_values", noisy)
    may_invest = [["unit", "coal_A", param, b64(value)] for param, value in (
        ("invest_method", "invest_no_limit"), ("invest_cost", 90_000.0), ("discount_rate", 0.05), ("lifetime_technical", 25.0))]
    url, scenario = make_db(tmp_path_factory, alt="noise_floor_off", values=LAST_AFTER_DISPATCH + may_invest,
                            base_chain=INVEST_CHAIN, fixture_json=LH2_JSON)
    root = tmp_path_factory.mktemp("noise_floor_off_run")
    os.environ.pop("FLEXTOOL_BENDERS_FINAL_SOLVE", None)
    monkeypatch.setattr(sys, "argv", [
        "cmd_run_flextool", url, "--scenario-name", scenario, "--work-folder", str(root / "work"),
        "--output-location", str(root / "out"), "--write-methods", "csv", "--benders-final-solve", "off",
    ])
    code = 0
    try:
        cmd_run_flextool.main()
    except SystemExit as exc:
        code = exc.code or 0
    out = capsys.readouterr()
    assert code == 0, out.out + out.err
    assert added == pytest.approx({unit: factor * 1e-7 for unit, (_, factor) in NOISE.items()})
    run = Run("noise_off", scenario, root, subprocess.CompletedProcess([], 0, stdout="", stderr=""))
    for unit, (size, factor) in NOISE.items():
        [cohort] = [r for r in run.table("unit_cohort_capacity__d.csv") if r["unit"] == unit and r["kind"] == "invested"]
        assert cohort["period"] == "y2035" and cohort["solve"] == INVEST_SOLVE, cohort
        expected = 0.0 if factor < 1.0 else factor * 1e-7 * size
        assert (_numeric(cohort["capacity"]) or 0.0) == pytest.approx(expected, abs=1e-12), cohort
