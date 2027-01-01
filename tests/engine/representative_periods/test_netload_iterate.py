"""Tests for the net-load solve-iteration driver.

The loop-logic tests drive :func:`run_netload_iteration` with every I/O
boundary MONKEYPATCHED — the selection, the solve subprocess, the fail-closed
assessor, and the cap / cost readers — so no real solve is launched (mirroring
``tests/calibrate/test_loop.py``).  ``_select`` is stubbed as a DETERMINISTIC
function of the fed-back caps (exactly as the real net-load selection is a
deterministic function of its inputs), so the keep-best re-materialisation and
the convergence check exercise the real control flow.

The orphan-timeset test and the fail-closed guard test build a real temp DB
from the live schema (invariant #3 — never a checked-in ``.sqlite``) and stub
only the solve, so the real selection + DB-write path runs.

The reader unit tests write hand-built parquet with the repo's lean-parquet
writer and read it back.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import spinedb_api as api
from spinedb_api import Array, Map

import flextool.representative_periods.netload_iterate as ni
from flextool.calibrate import _ending
from flextool.calibrate._readers import (
    read_total_system_cost,
    read_unit_capacity_total,
)
from tests._support.result_frames import write_lean_parquet
from flextool.representative_periods.netload_iterate import (
    NetloadIterConfig,
    NetloadIterError,
    run_netload_iteration,
)
from flextool.calibrate._db_alt import write_calib_alt
from flextool.input_data import ArrayValue, MapValue, load_input
from flextool.input_writer import (
    AddAlternative,
    AddEntity,
    AddToScenario,
    SetActivity,
    SetScenario,
    SetValue,
    write_input,
)
from flextool.run_record import RUN_STOP_FILE_ENV
from flextool.representative_periods import preprocess
from flextool.scenario_solves import read_scenario_solves
from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import database_rows, new_db


# --------------------------------------------------------------------------
# Loop-logic harness (fully monkeypatched)
# --------------------------------------------------------------------------
def _caps_key(caps):
    """Hashable identity of a solved-caps dict (or None)."""
    return None if caps is None else tuple(sorted(caps.items()))


class _SelectSpy:
    """Deterministic ``_select`` stub: rep-set is a function of the fed caps.

    Records every ``solved_caps`` it is called with (so tests assert the
    fed-back caps) and returns ``mapping[key(solved_caps)]`` — deterministic,
    so the keep-best re-materialisation reproduces the winning set exactly.
    """

    def __init__(self, mapping):
        self.mapping = mapping
        self.calls: list = []

    def __call__(self, url, config, solved_caps, *_):
        self.calls.append(None if solved_caps is None else dict(solved_caps))
        return self.mapping[_caps_key(solved_caps)]


class _SeqSpy:
    """Return successive scripted values from a list; records the call count."""

    def __init__(self, seq):
        self.seq = list(seq)
        self.i = -1

    def __call__(self, *args, **kwargs):
        self.i += 1
        return self.seq[self.i]

    @property
    def n_calls(self):
        return self.i + 1


def _install(
    monkeypatch,
    *,
    select_map,
    invest_caps,
    dispatch_costs,
    full_chain=("invest", "dispatch"),
):
    """Patch the driver's I/O boundaries and return the installed spies."""
    select = _SelectSpy(select_map)
    caps_reader = _SeqSpy(invest_caps)
    cost_reader = _SeqSpy(dispatch_costs)
    solves_override = _SeqSpy([None] * 64)  # no-op, count writes

    def fake_run_solve(url, scenario, *, work_dir, out_root, cache_dir, out_subdir=None, threads=None,
                       launcher="calibrator", solver_config_dir=None):
        assert launcher == "netload"  # recorded as the run's launcher
        return SimpleNamespace(
            assess_dir=Path(out_root) / "assess",
            returncode=0,
            started_at=0.0,
        )

    def fake_assess_solve(assess_dir, *, exit_code, required_outputs):
        return SimpleNamespace(succeeded=True, reason="")

    monkeypatch.setattr(ni, "_guard_no_timed_energy_margin", lambda url, scen: None)
    monkeypatch.setattr(ni, "_remove_left_overrides", lambda url, config: None)
    monkeypatch.setattr(ni, "_full_chain_solves", lambda url, scen: list(full_chain))
    monkeypatch.setattr(ni, "_select", select)
    monkeypatch.setattr(ni, "_write_solves_override_alt", solves_override)
    monkeypatch.setattr(ni, "_remove_solves_override_alt", lambda url, alt, wait: None)
    monkeypatch.setattr(ni, "run_solve", fake_run_solve)
    monkeypatch.setattr(ni, "assess_solve", fake_assess_solve)
    monkeypatch.setattr(ni, "read_unit_capacity_total", caps_reader)
    monkeypatch.setattr(ni, "read_total_system_cost", cost_reader)
    return SimpleNamespace(
        select=select, caps=caps_reader, cost=cost_reader,
    )


def _config(tmp_path, *, iterations, keep_best=False):
    return NetloadIterConfig(
        n_rp=2,
        period_length=2,
        iterations=iterations,
        scenario="scenA",
        invest_solves=["invest"],
        dispatch_solves=None,
        work_dir=tmp_path / "work",
        out_root=tmp_path / "out",
        alternative_name="netload_2rp_2h",
        keep_best=keep_best,
    )


def test_bootstrap_only_no_bootstrap_dispatch(tmp_path, monkeypatch):
    """n=0 → one select, one invest-only solve, NO bootstrap dispatch, one
    final dispatch for output."""
    spies = _install(
        monkeypatch,
        select_map={None: ("A",)},
        invest_caps=[{"wind": 10.0}],
        dispatch_costs=[42.0],  # only the final dispatch reads a cost
    )
    result = run_netload_iteration("db.sqlite", _config(tmp_path, iterations=0))

    # Exactly one selection (the bootstrap), fed the demand-match default caps.
    assert spies.select.calls == [None]
    # One invest-only solve.
    assert result.iterations_run == 1
    # NO bootstrap dispatch: the single cost read is the FINAL dispatch.
    assert spies.cost.n_calls == 1
    assert result.stop_reason == "bootstrap_only"
    assert result.final_rep_starts == ("A",)
    assert result.final_cost == 42.0


def test_reselects_with_fed_back_caps(tmp_path, monkeypatch):
    """n=2 → re-selects between invest-only solves using fed-back caps; the
    bootstrap dispatch is skipped (keep_best off ⇒ only the final dispatch)."""
    spies = _install(
        monkeypatch,
        select_map={
            None: ("A",),
            _caps_key({"wind": 10.0}): ("B",),
            _caps_key({"wind": 11.0}): ("C",),
        },
        invest_caps=[{"wind": 10.0}, {"wind": 11.0}, {"wind": 12.0}],
        dispatch_costs=[7.0],  # final dispatch only
    )
    result = run_netload_iteration("db.sqlite", _config(tmp_path, iterations=2))

    # Selection fed None (bootstrap), then caps_0, then caps_1 — the fed-back
    # invested fleet of the PRIOR iteration each time.
    assert spies.select.calls == [None, {"wind": 10.0}, {"wind": 11.0}]
    assert result.iterations_run == 3
    # Only the final dispatch ran (no per-iteration dispatch without keep_best).
    assert spies.cost.n_calls == 1
    assert result.final_rep_starts == ("C",)
    assert result.stop_reason == "budget_exhausted"


def test_early_stop_on_unchanged_set(tmp_path, monkeypatch):
    """A re-selection reproducing the previous set stops the loop before n."""
    spies = _install(
        monkeypatch,
        select_map={
            None: ("A",),
            _caps_key({"wind": 10.0}): ("A",),  # unchanged → converge
        },
        invest_caps=[{"wind": 10.0}],  # only the bootstrap invest-solves
        dispatch_costs=[5.0],  # final dispatch only
    )
    result = run_netload_iteration("db.sqlite", _config(tmp_path, iterations=5))

    # Two selects (bootstrap + the matching re-selection), but only ONE invest
    # solve — the loop broke before solving the matched iteration.
    assert spies.select.calls == [None, {"wind": 10.0}]
    assert result.iterations_run == 1
    assert result.converged is True
    assert result.stop_reason == "converged"
    assert result.final_rep_starts == ("A",)


def test_keep_best_picks_cheaper_earlier_iter(tmp_path, monkeypatch):
    """keep_best dispatches mature iters and keeps the lowest-cost set, then
    re-materialises that earlier winner for the final dispatch."""
    spies = _install(
        monkeypatch,
        select_map={
            None: ("A",),
            _caps_key({"wind": 10.0}): ("B",),  # k=1 winner (cheaper)
            _caps_key({"wind": 11.0}): ("C",),  # k=2 (pricier)
        },
        invest_caps=[{"wind": 10.0}, {"wind": 11.0}, {"wind": 12.0}],
        # k=1 dispatch, k=2 dispatch, final dispatch (re-materialise does not
        # dispatch): the earlier iter (k=1) is cheaper.
        dispatch_costs=[100.0, 200.0, 150.0],
    )
    result = run_netload_iteration(
        "db.sqlite", _config(tmp_path, iterations=2, keep_best=True)
    )

    # Mature iters dispatched (k=1, k=2) + final = 3 cost reads; the BOOTSTRAP
    # (k=0) was NOT dispatched (would have made it 4).
    assert spies.cost.n_calls == 3
    assert result.best_cost == 100.0
    # The winner is the earlier, cheaper iteration's set.
    assert result.final_rep_starts == ("B",)
    # Re-materialised by re-selecting with the winner's INPUT caps (caps_0),
    # so the last select call fed those caps and reproduced ("B",).
    assert spies.select.calls[-1] == {"wind": 10.0}


# --------------------------------------------------------------------------
# Real-DB fixture (schema-built) for the orphan + guard tests
# --------------------------------------------------------------------------
_KEYS = [f"t{i:02d}" for i in range(1, 9)]


def _build_iter_db(
    db_path: Path,
    *,
    scenario_name: str = "base",
    energy_margin_adder=None,
    energy_margin_method: str | None = None,
) -> str:
    """A one-node invest+dispatch model with a solve, model.solves, timeline.

    Enough structure for the driver's real DB path: a co-located investable
    wind unit (net-load signal), a ``solve`` carrying ``period_timeset`` +
    ``invest_periods``, and a ``model`` whose ``solves`` names that solve.
    Optionally sets an ``energy_margin_adder`` / method on the node (for the
    fail-closed guard test).
    """

    demand = Map(_KEYS, [-10.0, -40.0, -80.0, -20.0, -15.0, -90.0, -30.0, -25.0])
    wind_pf = Map(_KEYS, [0.9, 0.2, 0.1, 0.8, 0.7, 0.05, 0.6, 0.5])
    timeline = Map(_KEYS, [1.0] * len(_KEYS))
    period_timeset = Map(["p2025"], ["baseline_timeset"])
    invest_periods = Array(["p2025"])

    param_values = [
        ["node", "n1", "inflow", demand, scenario_name],
        ["profile", "wind_profile", "profile", wind_pf, scenario_name],
        ["timeline", "main", "timestep_duration", timeline, scenario_name],
        ["unit", "wind", "existing", 1.0, scenario_name],
        ["unit", "wind", "invest_method", "invest_no_limit", scenario_name],
        ["solve", "invest_solve", "period_timeset", period_timeset, scenario_name],
        ["solve", "invest_solve", "invest_periods", invest_periods, scenario_name],
        ["model", "m1", "solves", Array(["invest_solve"]), scenario_name],
    ]
    if energy_margin_method is not None:
        param_values.append(
            ["node", "n1", "energy_margin_method", energy_margin_method,
             scenario_name]
        )
    if energy_margin_adder is not None:
        param_values.append(
            ["node", "n1", "energy_margin_adder", energy_margin_adder,
             scenario_name]
        )

    return new_db(db_path, alternatives=[[scenario_name, ""]], scenarios=[[scenario_name, True, ""]],
                  scenario_alternatives=[[scenario_name, scenario_name]],
                  entities=[
                      ["node", ["n1"], None],
                      ["profile", ["wind_profile"], None],
                      ["unit", ["wind"], None],
                      ["timeline", ["main"], None],
                      ["solve", ["invest_solve"], None],
                      ["model", ["m1"], None],
                      ["unit__outputNode", ["wind", "n1"], None],
                      ["unit__node__profile", ["wind", "n1", "wind_profile"], None],
                  ],
                  entity_alternatives=[
                      ["node", ["n1"], scenario_name, True],
                      ["profile", ["wind_profile"], scenario_name, True],
                      ["unit", ["wind"], scenario_name, True],
                      ["timeline", ["main"], scenario_name, True],
                      ["solve", ["invest_solve"], scenario_name, True],
                      ["model", ["m1"], scenario_name, True],
                      ["unit__outputNode", ["wind", "n1"], scenario_name, True],
                      ["unit__node__profile", ["wind", "n1", "wind_profile"],
                       scenario_name, True],
                  ], parameter_values=param_values)


def _count_timeset_alternatives(url: str) -> tuple[int, int]:
    """Return (n_timeset_entities, n_alts_carrying_timeset_duration)."""
    with open_database_mapping(url) as db:
        db.fetch_all("parameter_value")
        timesets = {e["name"] for e in db.get_entity_items(entity_class_name="timeset")}
        alts = {
            pv["alternative_name"]
            for pv in db.find_parameter_values(
                entity_class_name="timeset",
                parameter_definition_name="timeset_duration",
            )
        }
    return len(timesets), len(alts)


def test_stable_alt_name_leaves_one_timeset(tmp_path, monkeypatch):
    """N iterations with the pinned stable alt leave exactly ONE net-load
    timeset alternative (the purge+rewrite replaces, never accumulates)."""
    url = _build_iter_db(tmp_path / "orphan.sqlite")

    # Real selection + DB write; only the solve and cap read are stubbed.
    def fake_run_solve(u, scenario, *, work_dir, out_root, cache_dir, out_subdir=None, threads=None,
                       launcher="calibrator", solver_config_dir=None):
        return SimpleNamespace(
            assess_dir=Path(out_root) / "assess", returncode=0, started_at=0.0
        )

    def fake_assess_solve(assess_dir, *, exit_code, required_outputs):
        return SimpleNamespace(succeeded=True, reason="")

    monkeypatch.setattr(ni, "run_solve", fake_run_solve)
    monkeypatch.setattr(ni, "assess_solve", fake_assess_solve)
    monkeypatch.setattr(ni, "read_unit_capacity_total", lambda a: {"wind": 5.0})
    monkeypatch.setattr(ni, "read_total_system_cost", lambda a: 1.0)

    config = NetloadIterConfig(
        n_rp=2,
        period_length=2,
        iterations=2,
        scenario="base",
        invest_solves=["invest_solve"],
        dispatch_solves=None,
        work_dir=tmp_path / "work",
        out_root=tmp_path / "out",
        alternative_name="netload_2rp_2h",
    )
    run_netload_iteration(url, config)

    n_timesets, n_alts = _count_timeset_alternatives(url)
    assert n_timesets == 1, f"expected 1 timeset entity, got {n_timesets}"
    assert n_alts == 1, f"expected 1 timeset-bearing alternative, got {n_alts}"

    # And the single timeset carries exactly n_rp representative periods.
    with open_database_mapping(url) as db:
        db.fetch_all("parameter_value")
        pvs = [
            api.from_database(pv["value"], pv["type"])
            for pv in db.find_parameter_values(
                entity_class_name="timeset",
                parameter_definition_name="timeset_duration",
            )
            if pv["alternative_name"] == "netload_2rp_2h"
        ]
    assert len(pvs) == 1
    assert len(list(pvs[0].indexes)) == 2


def _stack(url: str, scenario: str) -> list[str]:
    with open_database_mapping(url) as db:
        return [sa["alternative_name"] for sa in
                sorted(db.get_scenario_alternative_items(scenario_name=scenario), key=lambda sa: sa["rank"])]


@pytest.mark.parametrize("fails", [False, True])
def test_the_solves_override_is_gone_after_the_run(tmp_path, monkeypatch, fails):
    """The run steers its solves through ``netload_2rp_2h_solves`` (``model.solves`` = the dispatch solves here);
    after it — finished, or failed at its first solve — the scenario's stack is its own alternative plus the
    representative-period alternative (written before the first solve), and the override alternative is gone, so
    the scenario runs its own ``model.solves`` again."""
    url = _build_iter_db(tmp_path / "override.sqlite")
    seen: list[list[str]] = []

    def fake_run_solve(u, scenario, *, work_dir, out_root, cache_dir, out_subdir=None, threads=None,
                       launcher="calibrator", solver_config_dir=None):
        seen.append(_stack(u, scenario))
        return SimpleNamespace(assess_dir=Path(out_root) / "assess", returncode=1 if fails else 0, started_at=0.0)

    monkeypatch.setattr(ni, "run_solve", fake_run_solve)
    monkeypatch.setattr(ni, "assess_solve", lambda a, *, exit_code, required_outputs:
                        SimpleNamespace(succeeded=exit_code == 0, reason="exit code 1"))
    monkeypatch.setattr(ni, "read_unit_capacity_total", lambda a: {"wind": 5.0})
    monkeypatch.setattr(ni, "read_total_system_cost", lambda a: 1.0)
    config = NetloadIterConfig(
        n_rp=2, period_length=2, iterations=0, scenario="base", invest_solves=["invest_solve"],
        dispatch_solves=["invest_solve"], work_dir=tmp_path / "work", out_root=tmp_path / "out",
        alternative_name="netload_2rp_2h",
    )
    if fails:
        with pytest.raises(NetloadIterError):
            run_netload_iteration(url, config)
    else:
        run_netload_iteration(url, config)
    assert seen[0] == ["base", "netload_2rp_2h", "netload_2rp_2h_solves"]
    assert _stack(url, "base") == ["base", "netload_2rp_2h"]
    with open_database_mapping(url) as db:
        assert not db.get_alternative_item(name="netload_2rp_2h_solves")


def test_keep_best_runs_only_the_investment_solve_in_every_iteration(tmp_path, monkeypatch):
    """The scenario's chain is inv, disp1, disp2.  With ``keep_best`` the iterations 1 and 2 each run the investment
    solve and then the chain, and the chosen set is dispatched last: the ``model.solves`` the scenario has at each
    solve is what that solve is for, also after the longer list of the chain."""
    chain = ["inv", "disp1", "disp2"]
    url = new_db(tmp_path / "chain.sqlite", alternatives=["base"], scenarios=[("scenA", True)],
                 scenario_alternatives=[("scenA", "base")],
                 entities=[("model", "m1"), *(("solve", name) for name in chain)],
                 parameter_values=[("model", "m1", "solves", Array(chain), "base")])
    write_override = ni._write_solves_override_alt
    _install(monkeypatch,
             select_map={None: ("A",), _caps_key({"wind": 10.0}): ("B",), _caps_key({"wind": 11.0}): ("C",)},
             invest_caps=[{"wind": 10.0}, {"wind": 11.0}, {"wind": 12.0}], dispatch_costs=[100.0, 200.0, 100.0],
             full_chain=chain)
    monkeypatch.setattr(ni, "_write_solves_override_alt", write_override)
    scripted_solve = ni.run_solve
    seen = []

    def solve(u, scenario, **kwargs):
        with open_database_mapping(u) as db:
            stack = _stack(u, scenario)
            by_alternative = {v["alternative_name"]: api.from_database(v["value"], v["type"])
                              for v in db.find_parameter_values(entity_class_name="model",
                                                                parameter_definition_name="solves")}
        seen.append(list(by_alternative[stack[-1]].values))
        return scripted_solve(u, scenario, **kwargs)

    monkeypatch.setattr(ni, "run_solve", solve)
    config = _config(tmp_path, iterations=2, keep_best=True)
    config.invest_solves = ["inv"]
    run_netload_iteration(url, config)
    assert seen == [["inv"], ["inv"], chain, ["inv"], chain, chain]


def test_fail_closed_on_timed_energy_margin(tmp_path):
    """An active per-cell (period→time) energy_margin_adder raises clearly."""
    adder = Map(
        ["p2025"],
        [Map(["t01", "t02"], [3.0, 4.0], index_name="time")],
        index_name="period",
    )
    url = _build_iter_db(
        tmp_path / "timed.sqlite",
        energy_margin_adder=adder,
        energy_margin_method="inflow_adder",
    )
    config = NetloadIterConfig(
        n_rp=2, period_length=2, iterations=1, scenario="base",
        invest_solves=["invest_solve"], dispatch_solves=None,
        work_dir=tmp_path / "work", out_root=tmp_path / "out",
        alternative_name="netload_2rp_2h",
    )
    with pytest.raises(NetloadIterError, match="timed per-cell energy_margin_adder"):
        run_netload_iteration(url, config)


def test_scalar_energy_margin_is_allowed(tmp_path):
    """A scalar (uniform) energy_margin_adder is grid-independent → no raise."""
    url = _build_iter_db(
        tmp_path / "scalar.sqlite",
        energy_margin_adder=12.5,
        energy_margin_method="inflow_adder",
    )
    # The guard alone must not raise on a scalar adder.
    ni._guard_no_timed_energy_margin(url, "base")


# --------------------------------------------------------------------------
# Reader unit tests (hand-built parquet)
# --------------------------------------------------------------------------
def test_read_unit_capacity_total_takes_mature_total(tmp_path):
    """read_unit_capacity_total returns the max ``total`` over periods per unit."""
    idx = pd.MultiIndex.from_tuples(
        [("wind", "p2025"), ("wind", "p2030"),
         ("solar", "p2025"), ("solar", "p2030")],
        names=["unit", "period"],
    )
    cols = pd.MultiIndex.from_tuples(
        [("scenA", "existing"), ("scenA", "invested"),
         ("scenA", "divested"), ("scenA", "total")],
        names=["scenario", "parameter"],
    )
    data = [
        [10.0, 90.0, 0.0, 100.0],   # wind p2025 total 100
        [10.0, 140.0, 0.0, 150.0],  # wind p2030 total 150 (mature)
        [5.0, 45.0, 0.0, 50.0],     # solar p2025 total 50
        [5.0, 45.0, 0.0, 50.0],     # solar p2030 total 50
    ]
    df = pd.DataFrame(data, index=idx, columns=cols)
    write_lean_parquet(df, tmp_path / "unit_capacity_ed_p.parquet")

    caps = read_unit_capacity_total(tmp_path)
    assert caps == {"solar": 50.0, "wind": 150.0}


def test_read_total_system_cost_sums_all_categories(tmp_path):
    """read_total_system_cost sums every signed category (penalty + revenue)."""
    series = pd.Series(
        {
            "investment": 10.0,
            "upward slack penalty": 5.0,     # unserved-energy penalty INCLUDED
            "commodity_sales": -3.0,         # revenue enters negative
        }
    )
    series.index.name = "category"
    df = pd.concat({"scenA": series}, axis=1, names=["scenario"])
    write_lean_parquet(df, tmp_path / "costs_discounted_p_.parquet")

    assert read_total_system_cost(tmp_path) == pytest.approx(12.0)


# ---------------------------------------------------------------------------
# A database that another program is using
# ---------------------------------------------------------------------------


@pytest.fixture
def other_program():
    """Another program that begins to write to a database: ``begin(url)``; ``end()`` lets it go."""
    held: list[sqlite3.Connection] = []

    def begin(url: str) -> None:
        held.append(sqlite3.connect(url.removeprefix("sqlite:///"), isolation_level=None))
        held[-1].execute("BEGIN IMMEDIATE")

    def end() -> None:
        while held:
            held.pop().close()

    yield SimpleNamespace(begin=begin, end=end)
    end()


def _iterate_a_busy_db(tmp_path, monkeypatch, other_program, *, busy_from_solve: int, freed: bool):
    """Two rounds on a database that another program takes during solve *busy_from_solve* (from 1), and with *freed* lets go before
    the solves of the scenario are put right.  The iteration waits 0.2 s and not ten minutes.  Returns its error and the url."""
    url, solves = _build_iter_db(tmp_path / "busy.sqlite"), []

    def solve(u, scenario, *, out_root, **_):
        solves.append(scenario)
        if len(solves) == busy_from_solve:
            other_program.begin(url)
        return SimpleNamespace(assess_dir=Path(out_root), returncode=0, started_at=0.0)

    remove = ni._remove_solves_override_alt

    def remove_after(*args):
        if freed:
            other_program.end()
        remove(*args)

    monkeypatch.setattr(ni, "LONG_WAIT", 0.2)
    monkeypatch.setattr(_ending, "LONG_WAIT", 0.2)
    monkeypatch.setattr(ni, "_remove_solves_override_alt", remove_after)
    monkeypatch.setattr(ni, "run_solve", solve)
    monkeypatch.setattr(ni, "assess_solve", lambda *a, **k: SimpleNamespace(succeeded=True, reason=""))
    monkeypatch.setattr(ni, "read_unit_capacity_total", lambda a: {"wind": 5.0})
    monkeypatch.setattr(ni, "read_total_system_cost", lambda a: 1.0)
    config = NetloadIterConfig(
        n_rp=2, period_length=2, iterations=1, scenario="base", invest_solves=["invest_solve"], dispatch_solves=None,
        work_dir=tmp_path / "work", out_root=tmp_path / "out", alternative_name="nl")
    with pytest.raises(NetloadIterError) as error:
        run_netload_iteration(url, config)
    other_program.end()
    return str(error.value).splitlines(), url


def test_iterations_that_cannot_go_on_are_saved(tmp_path, monkeypatch, other_program):
    """The selection of iteration 1 cannot be written: the set and the capacity of iteration 0 are in the file, the set also in
    the database, and the scenario has its own solves again."""
    lines, url = _iterate_a_busy_db(tmp_path, monkeypatch, other_program, busy_from_solve=1, freed=True)
    saved = tmp_path / "out" / "netload_reports" / "base" / "iterations_not_finished.csv"
    assert lines == ["busy.sqlite is in use by another program (waited 0.2 s): close it, or let it finish, and run the step again.  "
                     "It was not changed.",
                     f"What the 1 iteration(s) so far gave (representative periods, capacities) is in {saved}.",
                     "The representative periods of iteration 0 were the last ones written to the alternative 'nl'."]
    starts = ni._read_rep_starts(url, "nl", "nl")
    assert len(starts) == 2
    assert saved.read_text(encoding="utf-8").splitlines() == [
        "iteration,item,name,value", *(f"0,representative_period,{start}," for start in starts), "0,capacity,wind,5.0"]
    assert _stack(url, "base") == ["base", "nl"]


def test_the_error_names_the_solves_that_could_not_be_taken_back(tmp_path, monkeypatch, other_program):
    """The database stays in use after a failed write (solve 1), or is taken during the last solve (2, the final dispatch)."""
    lines, url = _iterate_a_busy_db(tmp_path, monkeypatch, other_program, busy_from_solve=1, freed=False)
    assert "iterations_not_finished.csv" in lines[1]
    assert lines[2].startswith("The alternative 'nl_solves', which chooses the solves of the iteration, could not be removed: busy.sqlite is in use")
    assert _stack(url, "base") == ["base", "nl", "nl_solves"]
    (tmp_path / "last").mkdir()
    lines, url = _iterate_a_busy_db(tmp_path / "last", monkeypatch, other_program, busy_from_solve=2, freed=False)
    assert lines[0] == "The net-load iteration finished, and its representative periods are in the alternative 'nl'."
    assert "'nl_solves'" in lines[1] and _stack(url, "base") == ["base", "nl", "nl_solves"]


def test_a_database_in_use_from_the_start_is_not_changed(tmp_path, other_program, monkeypatch, capsys):
    """The first write fails: the command says so once, and does not wait again to take back what it never wrote."""
    url = _build_iter_db(tmp_path / "start.sqlite")
    before = database_rows(tmp_path / "start.sqlite")
    monkeypatch.setattr(ni, "LONG_WAIT", 0.2)
    monkeypatch.setattr(_ending, "LONG_WAIT", 0.2)
    other_program.begin(url)
    code = ni.main([url, "base", "--n-rp", "2", "--period-length", "2", "--iterations", "1", "--output-location", str(tmp_path / "out")])
    other_program.end()
    assert (code, capsys.readouterr().err) == (1, (
        "net-load iteration failed: start.sqlite is in use by another program (waited 0.2 s): close it, or let it finish, and run the "
        "step again.  It was not changed.\n"))
    assert database_rows(tmp_path / "start.sqlite") == before and not (tmp_path / "out").exists()


# The place of the selection in the scenario, and what a stopped iteration left
# ---------------------------------------------------------------------------


def _write(url: str, *changes) -> None:
    write_input(url, changes, "test")


def _count_solves(monkeypatch) -> list[tuple[list[str], list[str]]]:
    """Solves that succeed; each is recorded as the scenario's alternatives and the solves it would run."""
    seen: list[tuple[list[str], list[str]]] = []

    def solve(u, scenario, *, out_root, **_):
        seen.append((_stack(u, scenario), [info.name for info in read_scenario_solves(u, scenario)]))
        return SimpleNamespace(assess_dir=Path(out_root), returncode=0, started_at=0.0)

    monkeypatch.setattr(ni, "run_solve", solve)
    monkeypatch.setattr(ni, "assess_solve", lambda *a, **k: SimpleNamespace(succeeded=True, reason=""))
    monkeypatch.setattr(ni, "read_unit_capacity_total", lambda a: {"wind": 5.0})
    monkeypatch.setattr(ni, "read_total_system_cost", lambda a: 1.0)
    return seen


def _main(url: str, tmp_path, *options: str, n_rp: int = 2) -> int:
    return ni.main([url, "base", "--n-rp", str(n_rp), "--period-length", "2", "--iterations", "0",
                    "--work-dir", str(tmp_path / "work"), "--output-location", str(tmp_path / "out"), *options])


def _with_a_dispatch(url: str) -> None:
    """The scenario runs the investment solve and then a dispatch, which has the timeset of the whole timeline."""
    _write(url, AddEntity("solve", ("dispatch",)), SetActivity("solve", ("dispatch",), "base", True),
           SetValue("solve", ("dispatch",), "period_timeset", "base", MapValue("x", "str", ["p2025"], ["baseline_timeset"])),
           SetValue("model", ("m1",), "solves", "base", ArrayValue("i", "str", ["invest_solve", "dispatch"])))


def test_earlier_settings_that_are_used_again_come_on_top(tmp_path, monkeypatch):
    """Two periods, three, two again: the last selection is above the second one, and only its override is above it.  So is it with
    the alternative of a calibration, whose margins stay in the scenario."""
    url, seen = _build_iter_db(tmp_path / "again.sqlite"), _count_solves(monkeypatch)
    assert [_main(url, tmp_path), _main(url, tmp_path, n_rp=3)] == [0, 0]
    write_calib_alt(url, "base", {"n1": 5.0})
    seen.clear()
    assert _main(url, tmp_path) == 0
    on_top = ["base", "netload_3rp_2h", "base_adeq_calib", "netload_2rp_2h"]
    assert [stack for stack, _ in seen] == [[*on_top, "netload_2rp_2h_solves"]] * 2
    assert _stack(url, "base") == on_top
    data = load_input(url, "base", parameters=[("solve", "period_timeset"), ("node", "energy_margin_adder")], classes=["solve", "node"])
    assert [list(v.value.values) for v in data.values("solve", "period_timeset")] == [["netload_2rp_2h"]]
    assert [v.value for v in data.values("node", "energy_margin_adder")] == [5.0]


@pytest.mark.parametrize("value", [MapValue("x", "str", ["p2025"], ["mine"]), None], ids=["another timeset", "a null"])
def test_the_users_own_periods_above_the_selection_stop_the_start(tmp_path, monkeypatch, capsys, value):
    url, seen = _build_iter_db(tmp_path / "mine.sqlite"), _count_solves(monkeypatch)
    assert _main(url, tmp_path) == 0
    _write(url, AddAlternative("my periods"), AddToScenario("base", "my periods"),
           SetValue("solve", ("invest_solve",), "period_timeset", "my periods", value))
    before = database_rows(tmp_path / "mine.sqlite")
    seen.clear(), capsys.readouterr()
    assert _main(url, tmp_path) == 1
    error = capsys.readouterr().err
    assert "'my periods'" in error and "invest_solve" in error and "--alternative-name" in error
    assert seen == [] and database_rows(tmp_path / "mine.sqlite") == before
    if value is None:       # (the scenario has no periods at all then, which a selection needs)
        return
    # A new alternative goes on top of the user's, as one that is put into the scenario for the first time.
    assert _main(url, tmp_path, "--alternative-name", "new") == 0
    assert _stack(url, "base") == ["base", "netload_2rp_2h", "my periods", "new"]


def test_the_override_of_a_killed_iteration_is_removed_first(tmp_path, monkeypatch, capsys):
    """Killed: nothing is taken back.  Another number of periods next: the left override is gone, and the last solve is the whole chain."""
    url = _build_iter_db(tmp_path / "killed.sqlite")
    _with_a_dispatch(url)
    seen = _count_solves(monkeypatch)
    with monkeypatch.context() as killed:
        killed.setattr(ni, "_remove_solves_override_alt", lambda url, alt, wait: None)
        killed.setattr(ni, "read_unit_capacity_total", lambda a: (_ for _ in ()).throw(KeyboardInterrupt()))
        assert _main(url, tmp_path) == 1
    assert _stack(url, "base") == ["base", "netload_2rp_2h", "netload_2rp_2h_solves"]
    seen.clear(), capsys.readouterr()
    assert _main(url, tmp_path, n_rp=3) == 0
    assert [solves for _, solves in seen] == [["invest_solve"], ["invest_solve", "dispatch"]]
    assert "Removed the alternative 'netload_2rp_2h_solves'" in capsys.readouterr().out
    assert _stack(url, "base") == ["base", "netload_2rp_2h", "netload_3rp_2h"]
    assert "netload_2rp_2h_solves" not in database_rows(tmp_path / "killed.sqlite")["alternatives"]


@pytest.mark.parametrize("name, description, n_rp, stops", [
    ("netload_2rp_2h_solves", None, 3, True),                   # as FlexTool 4.9.0 left it
    ("netload_2rp_2h_solves", None, 2, True),
    ("netload_2rp_2h_solves", "my order of solves", 3, False),
    ("netload_2rp_2h_solves", "my order of solves", 2, True),   # the name that the iteration writes
    ("other_solves", None, 3, False),                           # no selection has the name 'other'
])
def test_an_alternative_that_may_be_the_users_is_not_removed(tmp_path, monkeypatch, capsys, name, description, n_rp, stops):
    url = _build_iter_db(tmp_path / "doubt.sqlite")
    _with_a_dispatch(url)
    seen = _count_solves(monkeypatch)
    assert _main(url, tmp_path) == 0
    _write(url, AddAlternative(name, description), AddToScenario("base", name),
           SetValue("model", ("m1",), "solves", name, ArrayValue("i", "str", ["invest_solve"])))
    before = database_rows(tmp_path / "doubt.sqlite")
    seen.clear(), capsys.readouterr()
    assert _main(url, tmp_path, n_rp=n_rp) == int(stops)
    after = database_rows(tmp_path / "doubt.sqlite")
    assert after["alternatives"][name] == description
    if stops:
        assert f"'{name}'" in capsys.readouterr().err
        assert seen == [] and after == before


def test_the_other_scenarios_of_the_alternative_are_named_once(tmp_path, monkeypatch, caplog):
    url = _build_iter_db(tmp_path / "shared.sqlite")
    _count_solves(monkeypatch)
    assert _main(url, tmp_path) == 0
    assert not [r for r in caplog.records if "other scenario" in r.getMessage()]
    _write(url, SetScenario("clone", ("base", "netload_2rp_2h")), SetScenario("apart", ("base",)))
    assert _main(url, tmp_path, "--iterations", "2") == 0
    [warning] = [r.getMessage() for r in caplog.records if "other scenario" in r.getMessage()]
    assert "clone" in warning and "apart" not in warning and "--alternative-name" in warning


def test_a_rescue_file_that_cannot_be_deleted_does_not_fail_the_iteration(tmp_path, monkeypatch, capsys):
    """Windows does not delete a file that Excel has open."""
    url = _build_iter_db(tmp_path / "open.sqlite")
    _count_solves(monkeypatch)
    left = tmp_path / "out" / "netload_reports" / "base" / "iterations_not_finished.csv"
    left.parent.mkdir(parents=True)
    left.write_text("old", encoding="utf-8")
    unlink = Path.unlink

    def refuse(self, missing_ok=False):
        if self.name == left.name:
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse)
    assert _main(url, tmp_path) == 0
    out = capsys.readouterr().out
    assert "Final full-year cost" in out and str(left) in out


@pytest.mark.parametrize("ending", ["ctrl-c", "failed", "window"])
def test_every_ending_after_a_solve_saves_the_iterations(tmp_path, monkeypatch, capsys, ending):
    """The second solve is the final one, over the full year."""
    url, solves = _build_iter_db(tmp_path / "ends.sqlite"), []
    stop_file = tmp_path / "stop"
    monkeypatch.setenv(RUN_STOP_FILE_ENV, str(stop_file))

    def solve(u, scenario, *, out_root, **_):
        solves.append(scenario)
        if len(solves) == 2 and ending == "ctrl-c":
            raise KeyboardInterrupt
        if len(solves) == 2 and ending == "window":
            stop_file.write_text("stopped by the test", encoding="utf-8")
        return SimpleNamespace(assess_dir=Path(out_root), returncode=0, started_at=0.0)

    monkeypatch.setattr(ni, "run_solve", solve)
    monkeypatch.setattr(ni, "assess_solve", lambda *a, **k: SimpleNamespace(succeeded=len(solves) < 2, reason="no result"))
    monkeypatch.setattr(ni, "read_unit_capacity_total", lambda a: {"wind": 5.0})
    code = ni.main([url, "base", "--n-rp", "2", "--period-length", "2", "--iterations", "0", "--alternative-name", "nl",
                    "--output-location", str(tmp_path / "out"), "--work-dir", str(tmp_path / "work")])
    lines, saved = capsys.readouterr().err.splitlines(), tmp_path / "out" / "netload_reports" / "base" / "iterations_not_finished.csv"
    assert code == 1 and {"ctrl-c": "stopped with Ctrl+C", "failed": "not trusted: no result",
                          "window": "(stopped by the test)"}[ending] in lines[0]
    assert lines[1] == f"What the 1 iteration(s) so far gave (representative periods, capacities) is in {saved}."
    assert "0,capacity,wind,5.0" in saved.read_text(encoding="utf-8") and _stack(url, "base") == ["base", "nl"]


_FAILED = {"iteration": "net-load iteration failed: ", "selection": "Error: "}


def _command(command: str, url: str, tmp_path: Path, monkeypatch, n_rp: int, length: int) -> int:
    """The exit code of the net-load iteration, or of the selection alone, of *n_rp* periods of *length* steps."""
    if command == "iteration":
        return _main(url, tmp_path, "--period-length", str(length), n_rp=n_rp)
    monkeypatch.setattr(sys, "argv", ["preprocess", url, "base", "--", str(n_rp), str(length)])
    try:
        preprocess.main()
    except SystemExit as ended:
        return ended.code
    return 0


@pytest.mark.parametrize("command", ["iteration", "selection"])
@pytest.mark.parametrize("n_rp, length, says", [
    (1, 0, "The length of a representative period in time steps must be at least 1, not 0."),
    (1, -2, "The length of a representative period in time steps must be at least 1, not -2."),
    (0, 2, "The number of representative periods must be at least 1, not 0.")])
def test_no_periods_and_periods_without_a_length_give_a_message(tmp_path, monkeypatch, capsys, command, n_rp, length, says):
    url = _build_iter_db(tmp_path / "none.sqlite")
    before = database_rows(tmp_path / "none.sqlite")
    assert _command(command, url, tmp_path, monkeypatch, n_rp, length) == 1
    assert capsys.readouterr().err == f"{_FAILED[command]}{says}  No periods were selected.\n"
    assert database_rows(tmp_path / "none.sqlite") == before


@pytest.mark.parametrize("command", ["iteration", "selection"])
@pytest.mark.parametrize("steps", [None, MapValue("time", "str", [], [])], ids=["cleared", "empty"])
def test_a_scenario_without_a_timeline_gives_a_message(tmp_path, monkeypatch, capsys, command, steps):
    """A higher alternative clears the time steps of the only timeline, or gives it a map without steps."""
    url = _build_iter_db(tmp_path / "bare.sqlite")
    _write(url, AddAlternative("bare"), AddToScenario("base", "bare"),
           SetValue("timeline", ("main",), "timestep_duration", "bare", steps))
    before = database_rows(tmp_path / "bare.sqlite")
    assert _command(command, url, tmp_path, monkeypatch, 1, 2) == 1
    assert capsys.readouterr().err == (
        f"{_FAILED[command]}The scenario 'base' has no timeline with time steps (timestep_duration of a timeline).  "
        "No periods were selected.\n")
    assert database_rows(tmp_path / "bare.sqlite") == before


@pytest.mark.parametrize("command", ["iteration", "selection"])
def test_a_period_longer_than_the_timeline_gives_a_message(tmp_path, monkeypatch, capsys, command):
    """The timeline has 8 time steps; a period of all 8 is accepted."""
    url = _build_iter_db(tmp_path / "long.sqlite")
    before = database_rows(tmp_path / "long.sqlite")
    _count_solves(monkeypatch)

    def select(length: int) -> int:
        return _command(command, url, tmp_path, monkeypatch, 1, length)

    assert select(9) == 1
    assert capsys.readouterr().err == _FAILED[command] + (
        "A representative period of 9 time steps is longer than the timeline 'main', which has 8.  Give a period length of at most 8 "
        "time steps, or a scenario with a longer timeline.  No periods were selected.\n")
    assert database_rows(tmp_path / "long.sqlite") == before
    assert select(8) == 0


def test_periods_that_a_null_hides_give_a_message(tmp_path, monkeypatch, capsys):
    """A higher alternative of the user's clears the period_timeset of the only solve with one."""
    url = _build_iter_db(tmp_path / "null.sqlite")
    _write(url, AddAlternative("cleared"), AddToScenario("base", "cleared"),
           SetValue("solve", ("invest_solve",), "period_timeset", "cleared", None))
    before = database_rows(tmp_path / "null.sqlite")
    assert _main(url, tmp_path, "--alternative-name", "new") == 1
    error = capsys.readouterr().err
    assert "invest_solve, which have no period_timeset in the scenario 'base'" in error and "hides it with a null" in error
    assert database_rows(tmp_path / "null.sqlite") == before
