"""Non-solver tests for the calibration loop's stop logic (early-stop + status).

These drive :func:`flextool.calibrate.run_calibration` end to end but with
every I/O boundary MONKEYPATCHED — the DB weight read, the solve subprocess,
the fail-closed assessor, and the three signal readers — so no real solve is
launched.  The REAL :func:`compute_step` (sizing + over-build guard) runs, so
the tests exercise the actual stall decision: when the guard flags every
remaining shedding node, ``compute_step`` yields ``{}`` and the loop must
STOP early rather than burn the rest of the ``--iterations`` budget on an
identical model.

The trajectories pinned, by ``stop_reason``:

* ``"stalled"``          — the guard flags the last shedding node, so the
  next round would bump nothing → early stop BELOW the budget, converged with
  the energy that no margin removes;
* ``"no_step_to_size"``  — nothing is bumped because ``timed`` sizing has no
  time step for the shortage → early stop, not converged;
* ``"converged"``        — total unserved falls under the threshold;
* ``"budget_exhausted"`` — keeps making progress (no flag, no convergence)
  until the iteration budget is spent.
"""

from __future__ import annotations

import signal
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

import flextool.calibrate._loop as loop_mod
from flextool._errors import FlexToolConfigError
from flextool.calibrate import _cli, _db_alt, _ending
from flextool.calibrate._loop import CalibConfig, run_calibration
from flextool.calibrate._report import write_report
from flextool.calibrate._rescue_files import save_margins
from flextool.calibrate._sizing import size_timed
from flextool.input_writer import InputWriteError, KeptValues, Wait
from flextool.run_record import RUN_STOP_FILE_ENV
from flextool.sqlite_url import sqlite_file_path
from flextool.update_flextool.db_handle import open_database_mapping
from tests.db_utils import new_db


def _config(tmp_path: Path, *, iterations: int) -> CalibConfig:
    return CalibConfig(
        iterations=iterations,
        slack_threshold_mwh=1.0,
        damping_first=1.0,
        damping_remaining=1.0,
        warm_start_cache_dir=tmp_path / "cache",
        work_dir=tmp_path / "work",
        out_root=tmp_path / "out",
        debug=False,
        sizing="uniform",  # the scripted solves give totals, no per-cell profile
    )


def _install_scripted_solve(monkeypatch, signals):
    """Patch the loop's I/O so each iteration reads the next scripted signal.

    *signals* is a list of ``{"residual": {...}, "curtailment": {...}}`` dicts,
    one per iteration.  ``run_solve`` advances an internal cursor (it is called
    once at the top of each iteration, before the reads), and the readers
    return that iteration's scripted dicts.  ``W`` and the solve verification
    are stubbed constant/success; the slack penalty is an unused zero.
    """
    state = {"i": -1, "earlier": KeptValues("node", "scenA_adeq_calib", {}), "restored": [], "own": {}}

    def fake_invest_weight_W(url, scenario):
        return 1000.0

    def fake_write_calib_alt(url, scenario, adders, *, clear=False):
        return None

    def fake_run_solve(url, scenario, *, work_dir, out_root, cache_dir, out_subdir=None, threads=None,
                       solver_config_dir=None, workspace_solver_config_dir=None):
        state["i"] += 1
        return SimpleNamespace(
            assess_dir=Path(out_root) / f"iter_{state['i']}",
            returncode=0,
            started_at=0.0,
        )

    def fake_assess_solve(assess_dir, *, exit_code):
        return SimpleNamespace(succeeded=True, reason="")

    def fake_read_residual(assess_dir):
        return dict(signals[state["i"]]["residual"])

    def fake_read_curtailment(assess_dir):
        return dict(signals[state["i"]]["curtailment"])

    def fake_read_penalty(assess_dir):
        return 0.0, {}

    monkeypatch.setattr(loop_mod, "own_energy_margins", lambda url, scenario: dict(state["own"]))
    monkeypatch.setattr(loop_mod, "invest_weight_W", fake_invest_weight_W)
    monkeypatch.setattr(loop_mod, "write_calib_alt", fake_write_calib_alt)
    monkeypatch.setattr(loop_mod, "keep_calib_alt", lambda url, scenario: state["earlier"])
    monkeypatch.setattr(loop_mod, "restore_calib_alt", lambda url, scenario, kept, wait: state["restored"].append(kept))
    monkeypatch.setattr(loop_mod, "run_solve", fake_run_solve)
    monkeypatch.setattr(loop_mod, "assess_solve", fake_assess_solve)
    monkeypatch.setattr(loop_mod, "read_residual_unserved", fake_read_residual)
    monkeypatch.setattr(loop_mod, "read_curtailment_by_sink", fake_read_curtailment)
    monkeypatch.setattr(loop_mod, "read_slack_penalty", fake_read_penalty)
    return state


def test_run_calibration_stalls_and_stops_early(tmp_path, monkeypatch):
    """Guard flags the last shedding node -> loop STOPS below the budget."""
    # k=0 baseline sheds (bumped, no guard yet); k=1 makes real progress
    # (ΔSlack = 40, 40% of the prior gap → not stalled, keeps bumping); k=2 the
    # residual has stalled (ΔSlack = 1, only ~1.7% of the prior 60 → below the
    # 5% stall fraction) despite the bump, so the guard freezes 'west' -> next
    # round would bump nothing -> stall.  Curtailment is irrelevant to the
    # freeze now (kept in the signals only because the loop reads it for the
    # report).
    signals = [
        {"residual": {"west": 100.0}, "curtailment": {"west": 0.0}},   # k=0
        {"residual": {"west": 60.0}, "curtailment": {"west": 10.0}},   # k=1
        {"residual": {"west": 59.0}, "curtailment": {"west": 80.0}},   # k=2
    ]
    _install_scripted_solve(monkeypatch, signals)

    # Budget is 5 adjustments (6 solves); the stall must cut it short at 3.
    config = _config(tmp_path, iterations=5)
    result = run_calibration("db.sqlite", "scenA", config)

    assert result.stop_reason == "stalled"
    # The calibration did what it can; 59 MWh stay unserved.
    assert result.converged is True
    assert result.remaining_unserved == 59.0
    # Early stop: only the baseline + two corrections ran, NOT the full budget.
    assert result.iterations_run == 3
    assert result.iterations_run < config.iterations + 1
    # The guard-flagged node is surfaced.
    assert result.guard_flagged_nodes == ["west"]
    # 'west' is resource-capped, so it was never bumped a third time; the final
    # adder reflects exactly the two pre-flag corrections.
    assert "west" in result.final_adders


def test_a_shortage_that_no_margin_can_remove_ends_the_command_converged(tmp_path, monkeypatch, capsys):
    """The command from its arguments to its last line, the solves scripted from a model solved by hand.

    *west* needs 100 MW in all 8760 hours.  60 MW exist and at most 30 MW can be built, which the first solve builds,
    as unserved energy is dearer: 10 MW short, 10 · 8760 = 87,600 MWh.  A margin adds demand to the investment solve,
    which has nothing more to build, so the second solve gives 87,600 MWh again.  The drop of 0 is below 5 % of the
    shortage (4,380 MWh): the node is capped, and the calibration stops after 2 of its 6 solves.
    *east* needs 55 MW and has 50 MW, with an energy margin the user set: 5 · 8760 = 43,800 MWh, left as it is.
    Together 131,400 MWh stay unserved.
    """
    shortage = {"residual": {"west": 87_600.0, "east": 43_800.0}, "curtailment": {}}
    state = _install_scripted_solve(monkeypatch, [shortage, shortage])
    state["own"] = {"east": "inflow_adder 1"}

    rc = _cli.main(["db.sqlite", "scenA", "--iterations", "5", "--sizing", "uniform", "--skip-final-outputs",
                    "--output-location", str(tmp_path / "out")])

    assert rc == 0
    assert state["i"] == 1          # solves 0 and 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1].startswith("calibration converged, but 131,400.0 MWh is still unserved")
    assert "87,600.0 MWh on 1 resource-capped node(s)" in lines[-1]
    assert "43,800.0 MWh on 1 node(s) with an energy margin of their own" in lines[-1]
    # The loop's own last banner, which the window shows as it comes, says it too.
    banner = next(ln for ln in lines if "finished: stalled" in ln)
    assert "131,400.0 MWh still unserved" in banner


def test_a_shortage_that_timed_sizing_cannot_place_is_not_converged(tmp_path, monkeypatch):
    """The investment solve has the steps t1 and t2; *west* is short only at t9, which the dispatch has.  Timed sizing
    finds no step for a margin, so nothing is bumped although the node is neither capped nor has a margin of its own:
    uniform sizing could still help, so this is no stall."""
    _install_scripted_solve(monkeypatch, [{"residual": {"west": 100.0}, "curtailment": {}}])
    monkeypatch.setattr(loop_mod, "read_residual_unserved_dt", lambda assess_dir: {"west": {("d1", "t9"): 100.0}})
    monkeypatch.setattr(loop_mod, "timed_increments", lambda residual, dt_slack, url, scenario, *, lam, overshoot: size_timed(
        dt_slack, residual, [("d1", t, t, 1.0) for t in ("t1", "t2")], {("d1", "t1"): 1.0, ("d1", "t2"): 1.0},
        {"d1": 1.0}, lam=lam, overshoot=overshoot))
    config = _config(tmp_path, iterations=5)
    config.sizing = "timed"

    result = run_calibration("db.sqlite", "scenA", config)

    assert result.stop_reason == "no_step_to_size"
    assert result.converged is False
    assert result.iterations_run == 1


def test_run_calibration_converged(tmp_path, monkeypatch):
    """Total unserved falling under the threshold sets stop_reason=converged."""
    signals = [
        {"residual": {"west": 100.0}, "curtailment": {"west": 0.0}},  # k=0
        {"residual": {"west": 0.0}, "curtailment": {"west": 0.0}},    # k=1 -> <=thr
    ]
    _install_scripted_solve(monkeypatch, signals)

    config = _config(tmp_path, iterations=5)
    result = run_calibration("db.sqlite", "scenA", config)

    assert result.stop_reason == "converged"
    assert result.converged is True
    assert result.iterations_run == 2
    assert result.guard_flagged_nodes == []


def test_run_calibration_budget_exhausted(tmp_path, monkeypatch):
    """Progress without convergence or a flag runs the full budget."""
    # Residual keeps DROPPING by 10% of the prior gap each round (100→90→80→70),
    # comfortably above the 5% stall fraction, so the guard never freezes; but
    # it stays well above the threshold so it never converges -> the loop must
    # run every iteration.  (A FLAT residual would now correctly read as a
    # stall, so budget-exhausted requires genuine ongoing progress.)
    signals = [
        {"residual": {"west": r}, "curtailment": {"west": 0.0}}
        for r in (100.0, 90.0, 80.0, 70.0)  # iterations=3 -> 4 solves
    ]
    _install_scripted_solve(monkeypatch, signals)

    config = _config(tmp_path, iterations=3)
    result = run_calibration("db.sqlite", "scenA", config)

    assert result.stop_reason == "budget_exhausted"
    assert result.converged is False
    assert result.iterations_run == 4  # full budget consumed
    assert result.guard_flagged_nodes == []


def test_budget_exhausted_final_adders_match_last_solved_state(
    tmp_path, monkeypatch,
):
    """No phantom final increment: final_adders == adders SOLVED at the last
    iteration.

    iterations=3 → 4 solves at k=0..3.  The residual drops each round
    (100→90→80→70, always above the 5% stall fraction so nothing freezes).
    The sizing step is applied only at k=0,1,2 (injecting residual/W of
    100/1000, 90/1000, 80/1000 = 0.1, 0.09, 0.08); on the FINAL iteration k=3
    no further solve validates a step, so it is skipped.  Thus the adders
    written and solved at k=3 (three corrections = 0.27) are exactly what
    ``final_adders`` returns — and the trajectory's last residual pairs against
    those solved adders, not a phantom fourth increment that the old loop
    applied but never validated.
    """
    signals = [
        {"residual": {"west": r}, "curtailment": {"west": 0.0}}
        for r in (100.0, 90.0, 80.0, 70.0)
    ]
    _install_scripted_solve(monkeypatch, signals)

    config = _config(tmp_path, iterations=3)
    result = run_calibration("db.sqlite", "scenA", config)

    assert result.stop_reason == "budget_exhausted"
    assert result.iterations_run == 4
    # Three validated corrections of residual/W (0.1 + 0.09 + 0.08 = 0.27); the
    # phantom fourth increment is gone.
    assert result.final_adders == {"west": pytest.approx(0.27)}
    # final_adders equals the adders that were WRITTEN and SOLVED at the last
    # iteration (captured in the trajectory before any step is applied).
    assert result.trajectory[-1].adders == pytest.approx(result.final_adders)
    # …and pairs with the last solve's residual (the report's per-node pairing).
    assert result.trajectory[-1].residual == {"west": 70.0}


def test_run_calibration_streams_progress_banners(tmp_path, monkeypatch, capsys):
    """The loop prints greppable per-iteration progress banners to stdout.

    Reuses the scripted-solve harness (no real solve) and asserts the three
    banner shapes reach the streamed console: the baseline pre-solve banner,
    an adjustment-iteration pre-solve banner (recalling prior unserved and the
    bump count), the per-iteration ``done:`` summary, and the final status
    line. Assertions key off STABLE substrings, not exact whitespace.
    """
    # Progress each round (100→90→80→70) so the loop runs the full budget:
    # baseline k=0 plus adjustment iterations k=1..3, then a final status line.
    signals = [
        {"residual": {"west": r}, "curtailment": {"west": 0.0}}
        for r in (100.0, 90.0, 80.0, 70.0)  # iterations=3 -> 4 solves
    ]
    _install_scripted_solve(monkeypatch, signals)

    config = _config(tmp_path, iterations=3)
    run_calibration("db.sqlite", "scenA", config)

    out = capsys.readouterr().out

    # Scenario name is threaded into the banners.
    assert "scenA" in out
    # Baseline pre-solve banner (k=0).
    assert "iteration 0/3" in out
    assert "baseline" in out
    # At least one adjustment-iteration pre-solve banner recalling the prior
    # unserved energy and the number of nodes bumped into this solve.
    assert "iteration 1/3" in out
    assert "prior unserved" in out
    assert "bumping" in out
    # Per-iteration post-solve summary line.
    assert "done:" in out
    assert "MWh unserved" in out
    # Final status line reflecting the stop reason.
    assert "finished: budget_exhausted" in out


@pytest.mark.parametrize("debug", [False, True])
def test_calibration_clears_only_its_own_result_folder(tmp_path, monkeypatch, debug):
    """The window passes the project folder as the output root: other scenarios' results there must survive."""
    project = tmp_path / "project"
    parquet = project / "output_parquet"
    (parquet / "high_1").mkdir(parents=True)
    (parquet / "high_1" / "x.parquet").write_bytes(b"other scenario")
    (parquet / "_axis_bounds.json").write_text("{}", encoding="utf-8")
    (parquet / "base").mkdir()
    (parquet / "base" / "stale.parquet").write_bytes(b"before the calibration")

    state = _install_scripted_solve(monkeypatch, [
        {"residual": {"west": 100.0}, "curtailment": {"west": 0.0}},
        {"residual": {"west": 0.0}, "curtailment": {"west": 0.0}},
    ])

    def solve_writing_results(url, scenario, *, work_dir, out_root, cache_dir, out_subdir=None, threads=None,
                              solver_config_dir=None, workspace_solver_config_dir=None):
        state["i"] += 1
        folder = Path(out_root) / "output_parquet" / (out_subdir or scenario)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"iter_{state['i']}.parquet").write_bytes(b"result")
        return SimpleNamespace(assess_dir=folder, returncode=0, started_at=0.0)

    monkeypatch.setattr(loop_mod, "run_solve", solve_writing_results)
    config = _config(tmp_path, iterations=1)
    config.out_root = project
    config.debug = debug
    run_calibration("db.sqlite", "base", config)

    assert (parquet / "high_1" / "x.parquet").read_bytes() == b"other scenario"
    assert (parquet / "_axis_bounds.json").is_file()
    assert sorted(p.name for p in (parquet / "base").iterdir()) == ["iter_1.parquet"]
    if debug:
        assert sorted(p.name for p in (project / "out_iter_0" / "base").iterdir()) == ["iter_0.parquet"]


def test_a_calibration_of_one_source_leaves_the_same_named_scenario_of_others(tmp_path, monkeypatch):
    """R05 B5: the window calibrates ``base`` of source 2 into ``output_parquet/base_2/`` (``out_subdir``).  The
    legacy bare ``base/`` (source 1's, ``bare_output_owners``) and ``base_1/`` keep their files; before, the
    calibration wrote and cleared ``base/``.  The solve is told the folder."""
    project = tmp_path / "project"
    parquet = project / "output_parquet"
    for folder in ("base", "base_1", "base_2"):
        (parquet / folder).mkdir(parents=True)
        (parquet / folder / "before.parquet").write_bytes(folder.encode())
    state = _install_scripted_solve(monkeypatch, [
        {"residual": {"west": 100.0}, "curtailment": {"west": 0.0}},
        {"residual": {"west": 0.0}, "curtailment": {"west": 0.0}},
    ])
    told: list[str | None] = []

    def solve_writing_results(url, scenario, *, work_dir, out_root, cache_dir, out_subdir=None, threads=None,
                              solver_config_dir=None, workspace_solver_config_dir=None):
        state["i"] += 1
        told.append(out_subdir)
        folder = Path(out_root) / "output_parquet" / (out_subdir or scenario)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"iter_{state['i']}.parquet").write_bytes(b"result")
        return SimpleNamespace(assess_dir=folder, returncode=0, started_at=0.0)

    monkeypatch.setattr(loop_mod, "run_solve", solve_writing_results)
    config = _config(tmp_path, iterations=1)
    config.out_root = project
    config.out_subdir = "base_2"
    run_calibration("db.sqlite", "base", config)

    assert told == ["base_2", "base_2"]
    assert [p.name for p in (parquet / "base").iterdir()] == ["before.parquet"]
    assert [p.name for p in (parquet / "base_1").iterdir()] == ["before.parquet"]
    assert sorted(p.name for p in (parquet / "base_2").iterdir()) == ["iter_1.parquet"]


def test_only_the_first_write_of_a_calibration_clears_the_alternative(tmp_path, monkeypatch):
    """The baseline write (k = 0) clears the calibration alternative (an earlier calibration's margins go); the
    later iterations add to it."""
    signals = [
        {"residual": {"west": 100.0}, "curtailment": {"west": 0.0}},
        {"residual": {"west": 50.0}, "curtailment": {"west": 0.0}},
        {"residual": {"west": 0.0}, "curtailment": {"west": 0.0}},
    ]
    _install_scripted_solve(monkeypatch, signals)
    clears: list[bool] = []

    def recording_write_calib_alt(url, scenario, adders, *, clear=False):
        clears.append(clear)

    monkeypatch.setattr(loop_mod, "write_calib_alt", recording_write_calib_alt)
    run_calibration("db.sqlite", "scenA", _config(tmp_path, iterations=5))
    assert clears == [True, False, False]


def test_a_failed_calibration_puts_the_earlier_calibration_back(tmp_path, monkeypatch):
    """The baseline write clears the alternative, but a calibration that fails (here its second solve is not
    trusted) puts the earlier calibration's node values back; one that finishes does not."""
    signals = [
        {"residual": {"west": 100.0}, "curtailment": {"west": 0.0}},
        {"residual": {"west": 0.0}, "curtailment": {"west": 0.0}},
    ]
    state = _install_scripted_solve(monkeypatch, signals)

    def fail_second(assess_dir, *, exit_code):
        return SimpleNamespace(succeeded=state["i"] == 0, reason="not trusted")

    monkeypatch.setattr(loop_mod, "assess_solve", fail_second)
    with pytest.raises(loop_mod.CalibError):
        run_calibration("db.sqlite", "scenA", _config(tmp_path, iterations=5))
    assert state["restored"] == [state["earlier"]]

    state = _install_scripted_solve(monkeypatch, signals)
    run_calibration("db.sqlite", "scenA", _config(tmp_path, iterations=5))
    assert state["restored"] == []


def test_a_node_with_its_own_margin_gets_no_calibrated_margin(tmp_path, monkeypatch, capsys):
    """``west`` has energy_margin_method inflow_multiplier 1.1 of its own and sheds 100 MWh, ``east`` sheds
    50 MWh.  The first step (W = 1000, damping 1) gives east 50 / 1000 = 0.05 MWh/step and west nothing: the user's
    multiplier stays in force, the run says so and lists west."""
    signals = [
        {"residual": {"west": 100.0, "east": 50.0}, "curtailment": {}},
        {"residual": {"west": 100.0, "east": 0.0}, "curtailment": {}},
    ]
    state = _install_scripted_solve(monkeypatch, signals)
    state["own"] = {"west": "inflow_multiplier 1.1"}
    written: list[dict] = []
    monkeypatch.setattr(loop_mod, "write_calib_alt",
                        lambda url, scenario, adders, *, clear=False: written.append(dict(adders)))
    result = run_calibration("db.sqlite", "scenA", _config(tmp_path, iterations=1))
    assert written == [{}, {"east": pytest.approx(0.05)}]
    assert result.own_margin_nodes == {"west": "inflow_multiplier 1.1"}
    assert "left as set and get no calibrated margin: west (inflow_multiplier 1.1)" in capsys.readouterr().out


def _stop_file(tmp_path, monkeypatch):
    stop_file = tmp_path / "stop" / "stop"
    stop_file.parent.mkdir()
    monkeypatch.setenv(RUN_STOP_FILE_ENV, str(stop_file))
    return stop_file


def test_a_stop_during_a_solve_ends_through_the_restore(tmp_path, monkeypatch):
    """The window writes the stop file while iteration 1 solves; the supervisor stops its engine, the solve fails,
    and the calibration ends as stopped with the earlier calibration put back."""
    signals = [
        {"residual": {"west": 100.0}, "curtailment": {}},
        {"residual": {"west": 50.0}, "curtailment": {}},
    ]
    state = _install_scripted_solve(monkeypatch, signals)
    stop_file = _stop_file(tmp_path, monkeypatch)

    def stopped_second(assess_dir, *, exit_code):
        if state["i"] == 1:
            stop_file.write_text("stopped from the FlexTool window", encoding="utf-8")
            return SimpleNamespace(succeeded=False, reason="the run was killed")
        return SimpleNamespace(succeeded=True, reason="")

    monkeypatch.setattr(loop_mod, "assess_solve", stopped_second)
    with pytest.raises(loop_mod.CalibStopped, match="stopped at iteration 1 \\(stopped from the FlexTool window\\)"):
        run_calibration("db.sqlite", "scenA", _config(tmp_path, iterations=5))
    assert state["restored"] == [state["earlier"]]


def test_a_stop_before_a_solve_starts_none(tmp_path, monkeypatch):
    """A stop file already there: no solve starts, and there is nothing to restore."""
    state = _install_scripted_solve(monkeypatch, [{"residual": {"west": 1.0}, "curtailment": {}}])
    _stop_file(tmp_path, monkeypatch).write_text("project switched", encoding="utf-8")
    with pytest.raises(loop_mod.CalibStopped, match="the database was not changed"):
        run_calibration("db.sqlite", "scenA", _config(tmp_path, iterations=5))
    assert state["i"] == -1
    assert state["restored"] == []


# --- the margins in a real database -----------------------------------------


def _stored_margins(url: str) -> dict[tuple[str, str], tuple[bytes, str]]:
    """``{(node, parameter): (value, type)}`` as stored in the calibration alternative of ``scenA``."""
    with open_database_mapping(url) as db:
        return {(v["entity_byname"][0], v["parameter_definition_name"]): (v["value"], v["type"])
                for v in db.get_parameter_value_items(alternative_name="scenA_adeq_calib")}


def _signals(shortages) -> list[dict]:
    return [{"residual": {n: sum(cells.values()) for n, cells in short.items()}, "curtailment": {}} for short in shortages]


def _patch_real_db(monkeypatch, state, shortages) -> None:
    """The scripted solves of *state* with the calibrator's own reads and writes of the database, and *shortages* per time step."""
    for name in ("own_energy_margins", "write_calib_alt", "keep_calib_alt", "restore_calib_alt"):
        monkeypatch.setattr(loop_mod, name, getattr(_db_alt, name))
    cells = [(d, t) for d in ("d1", "d2") for t in ("t1", "t2")]
    monkeypatch.setattr(loop_mod, "read_residual_unserved_dt", lambda assess_dir: shortages[state["i"]])
    monkeypatch.setattr(loop_mod, "timed_increments", lambda residual, dt_slack, url, scenario, *, lam, overshoot: size_timed(
        dt_slack, residual, [(d, t, t, 1.0) for d, t in cells], dict.fromkeys(cells, 1.0), {"d1": 1.0, "d2": 1.0},
        lam=lam, overshoot=overshoot))


def _calibrate_real_db(tmp_path, monkeypatch, url, sizing, shortages, ending=None):
    """Calibrate ``scenA`` of the database *url* with scripted solves: solve ``k`` is short by ``shortages[k]``
    (``{node: {(period, time): MWh}}``).  With *ending* (an exception) the solve after them ends so.  The investment
    solve has the periods d1 and d2 with the steps t1 and t2, each of weight 1; W is 1000.  Returns the margins that
    were stored during each solve."""
    state = _install_scripted_solve(monkeypatch, _signals(shortages))
    _patch_real_db(monkeypatch, state, shortages)
    scripted_solve = loop_mod.run_solve
    seen = []

    def solve(*args, **kwargs):
        seen.append(_stored_margins(url))
        if ending is not None and len(seen) > len(shortages):
            raise ending
        return scripted_solve(*args, **kwargs)

    monkeypatch.setattr(loop_mod, "run_solve", solve)
    config = _config(tmp_path, iterations=5)
    config.sizing = sizing
    if ending is None:
        assert run_calibration(url, "scenA", config).stop_reason == "converged"
    else:
        with pytest.raises(loop_mod.CalibStopped if isinstance(ending, KeyboardInterrupt) else type(ending)):
            run_calibration(url, "scenA", config)
    return seen


def _margin_db(tmp_path) -> str:
    return new_db(tmp_path / "margins.sqlite", alternatives=["base"], scenarios=[("scenA", True)],
                  scenario_alternatives=[("scenA", "base")],
                  entities=[("node", "west"), ("node", "east"), ("node", "north")])


#: What ends a calibration in the middle: a solve that fails, Ctrl-C.
_ENDINGS = [loop_mod.CalibError("the solve failed"), KeyboardInterrupt()]


#: One way to end with the margins of single steps, the other with a margin of the year.
UNFINISHED = pytest.mark.parametrize("sizing, ending", [
    pytest.param("timed", _ENDINGS[0], id="timed-fails"), pytest.param("uniform", _ENDINGS[1], id="uniform-ctrl-c"),
    pytest.param("timed", _ENDINGS[1], id="timed-ctrl-c", marks=pytest.mark.release_only),
    pytest.param("uniform", _ENDINGS[0], id="uniform-fails", marks=pytest.mark.release_only)])


@UNFINISHED
def test_an_unfinished_calibration_leaves_exactly_the_earlier_margins(tmp_path, monkeypatch, sizing, ending):
    """The first calibration gives margins to west (at d1 t2) and east (at d2 t2) and finishes.  The second finds
    west short at other steps (d1 t1 and d2 t1) and north short, writes its margins and does not finish: the stored
    values are those of the first, without a time step or a node of the second."""
    url = _margin_db(tmp_path)
    _calibrate_real_db(tmp_path, monkeypatch, url, sizing,
                       [{"west": {("d1", "t2"): 100.0}, "east": {("d2", "t2"): 50.0}}, {}])
    earlier = _stored_margins(url)
    assert set(earlier) == {(n, p) for n in ("west", "east") for p in ("energy_margin_method", "energy_margin_adder")}

    seen = _calibrate_real_db(tmp_path, monkeypatch, url, sizing,
                              [{"west": {("d1", "t1"): 30.0, ("d2", "t1"): 10.0}, "north": {("d1", "t1"): 20.0}}],
                              ending)
    assert seen[0] == {}
    assert {n for n, _ in seen[1]} == {"west", "north"}
    assert seen[1]["west", "energy_margin_adder"] != earlier["west", "energy_margin_adder"]
    assert _stored_margins(url) == earlier


@pytest.mark.parametrize("sizing, ending", [("timed", _ENDINGS[1])], ids=["timed-ctrl-c"])
def test_an_unfinished_first_calibration_leaves_no_margins(tmp_path, monkeypatch, sizing, ending):
    url = _margin_db(tmp_path)
    seen = _calibrate_real_db(tmp_path, monkeypatch, url, sizing, [{"west": {("d1", "t1"): 30.0}}], ending)
    assert {n for n, _ in seen[1]} == {"west"}
    assert _stored_margins(url) == {}


# --- a database that cannot be written --------------------------------------

_TWO_SHORT_SOLVES = [{"west": {("d2", "t1"): 30.0, ("d1", "t2"): 10.0}, "east": {("d1", "t1"): 20.0}}, {"west": {("d1", "t1"): 5.0}}]
#: What the first of these solves gives with sizing "timed" (weight 1 for each step and period) and "uniform" (W = 1000).
_FIRST_MARGINS = {"timed": "node,period,time,energy_margin_adder\neast,d1,t1,20.0\nwest,d1,t2,10.0\nwest,d2,t1,30.0\n",
                  "uniform": "node,period,time,energy_margin_adder\neast,,,0.02\nwest,,,0.04\n"}


def _locked_from(monkeypatch, url: str, iteration: int, *, freed_for_the_restore: bool) -> list[sqlite3.Connection]:
    """Another program begins to write to the database before the margins of *iteration* are written.  The calibration waits
    0.2 s and not ten minutes.  Returns the program's connection, for the test to close."""
    for module in (_db_alt, _ending):
        monkeypatch.setattr(module, "LONG_WAIT", 0.2)
    write, restore, program, written = loop_mod.write_calib_alt, loop_mod.restore_calib_alt, [], []

    def write_step(*args, **kwargs):
        if len(written) == iteration:
            program.append(sqlite3.connect(sqlite_file_path(url), isolation_level=None))
            program[0].execute("BEGIN IMMEDIATE")
        written.append(args)
        write(*args, **kwargs)

    def restore_after(*args):
        if freed_for_the_restore:
            program[0].execute("ROLLBACK")
        restore(*args)

    monkeypatch.setattr(loop_mod, "write_calib_alt", write_step)
    monkeypatch.setattr(loop_mod, "restore_calib_alt", restore_after)
    return program


def _calibrate_a_locked_db(tmp_path, monkeypatch, sizing: str, iteration: int, *, freed_for_the_restore: bool = True) -> tuple:
    """Calibrate twice: the second time the database is locked from *iteration*.  Returns its error, the solves that it made and
    the margins in the database before and after it."""
    url = _margin_db(tmp_path)
    _calibrate_real_db(tmp_path, monkeypatch, url, sizing, [{"north": {("d1", "t2"): 100.0}}, {}])
    earlier = _stored_margins(url)
    with monkeypatch.context() as patched:
        _patch_real_db(patched, state := _install_scripted_solve(patched, _signals(_TWO_SHORT_SOLVES)), _TWO_SHORT_SOLVES)
        program = _locked_from(patched, url, iteration, freed_for_the_restore=freed_for_the_restore)
        config = _config(tmp_path, iterations=5)
        config.sizing = sizing
        try:
            with pytest.raises((loop_mod.CalibError, InputWriteError)) as error:
                run_calibration(url, "scenA", config)
        finally:
            program[0].close()
    return error.value, state["i"] + 1, earlier, _stored_margins(url)


@pytest.mark.parametrize("sizing", ["timed", "uniform"])
def test_margins_that_cannot_be_written_are_saved_and_the_earlier_ones_put_back(tmp_path, monkeypatch, sizing):
    error, solves, earlier, now = _calibrate_a_locked_db(tmp_path, monkeypatch, sizing, 1)
    saved = tmp_path / "out" / "calibration_reports" / "scenA" / "margins_not_written.csv"
    assert (isinstance(error, loop_mod.CalibError), solves) == (True, 1)
    assert str(error) == (
        "margins.sqlite is in use by another program (waited 0.2 s): close it, or let it finish, and run the step again.  "
        "It was not changed.\n"
        f"The energy margins that 1 solve(s) gave are in {saved}.\n"
        "The database holds the latest calibration that finished.")
    assert saved.read_text(encoding="utf-8") == _FIRST_MARGINS[sizing]
    assert now == earlier and {node for node, _ in now} == {"north"}


def test_a_database_that_is_locked_from_the_start_is_not_changed(tmp_path, monkeypatch):
    """The first write fails: no solve, no file, and no second wait to put back what is still there."""
    error, solves, earlier, now = _calibrate_a_locked_db(tmp_path, monkeypatch, "timed", 0, freed_for_the_restore=False)
    assert isinstance(error, InputWriteError) and str(error).startswith("margins.sqlite is in use")
    assert (solves, now) == (0, earlier)
    assert not (tmp_path / "out" / "calibration_reports").exists()


def _calibrate_a_lost_db(tmp_path, monkeypatch, at: str, lose, *, solves=_TWO_SHORT_SOLVES, fail_solve: int | None = None) -> tuple:
    """Calibrate, and then again, when *lose(path)* is called at the point *at*: "write" (of iteration 1), "read" (of the sizing
    after the solve of iteration 1), or "solve" (of iteration 1).  The solve of *fail_solve* cannot be trusted.  Returns the
    lines of the error, the margins before it, and the folder of the reports."""
    url = _margin_db(tmp_path)
    _calibrate_real_db(tmp_path, monkeypatch, url, "timed", [{"north": {("d1", "t2"): 100.0}}, {}])
    earlier, path = _stored_margins(url), sqlite_file_path(url)
    with monkeypatch.context() as patched:
        _patch_real_db(patched, state := _install_scripted_solve(patched, _signals(solves)), solves)
        for module in (_db_alt, _ending):
            patched.setattr(module, "LONG_WAIT", Wait(0.2, _ending.stop_requested))
        patched.setattr(_ending, "RESTORE_WAIT_S", 0.2)
        name = {"write": "write_calib_alt", "read": "timed_increments", "solve": "run_solve"}[at]
        call, calls = getattr(loop_mod, name), []

        def losing(*args, **kwargs):
            calls.append(args)
            if len(calls) == 2:
                lose(path)
            return call(*args, **kwargs)

        patched.setattr(loop_mod, name, losing)
        if fail_solve is not None:
            patched.setattr(loop_mod, "assess_solve", lambda assess_dir, *, exit_code: SimpleNamespace(
                succeeded=state["i"] != fail_solve, reason="no result"))
        config = _config(tmp_path, iterations=5)
        config.sizing = "timed"
        with pytest.raises(loop_mod.CalibError) as error:
            run_calibration(url, "scenA", config)
    return str(error.value).splitlines(), earlier, tmp_path / "out" / "calibration_reports" / "scenA"


#: The margins of the calibration that finished: 100 MWh for north at d1 t2.
_EARLIER_MARGINS = "node,parameter,period,time,value\nnorth,energy_margin_adder,d1,t2,100.0\nnorth,energy_margin_method,,,inflow_adder\n"
_ALT = "The alternative 'scenA_adeq_calib'"


@pytest.fixture
def program():
    """Another program that uses a database: ``program(statement)(path)``; it ends with the test."""
    held: list[sqlite3.Connection] = []

    def begins(statement: str):
        def begin(path) -> None:
            held.append(sqlite3.connect(path, isolation_level=None))
            held[-1].execute(statement)
        return begin

    yield begins
    for connection in held:
        connection.close()


@pytest.mark.parametrize("statement, holds", [
    ("BEGIN IMMEDIATE", f"{_ALT} holds no energy margins now: the scenario runs without them."),
    ("BEGIN EXCLUSIVE", "What the alternative 'scenA_adeq_calib' holds now is not known, as the database could not be read.  The last "
                        "margins written to it were those of iteration 0 of this calibration (iteration 0 has none).")])
def test_margins_that_cannot_be_put_back_are_in_a_file(tmp_path, monkeypatch, program, statement, holds):
    """The first program lets others read, the second does not."""
    lines, _, reports = _calibrate_a_lost_db(tmp_path, monkeypatch, "write", program(statement))
    assert lines[1:] == [
        f"The energy margins that 1 solve(s) gave are in {reports / 'margins_not_written.csv'}.",
        "The database could not be brought back to the state before this calibration: margins.sqlite is in use by another program "
        "(waited 0.2 s): close it, or let it finish, and run the step again.  It was not changed.",
        f"The margins of the latest calibration that finished are in {reports / 'margins_before.csv'}.", holds]
    assert (reports / "margins_before.csv").read_text(encoding="utf-8") == _EARLIER_MARGINS
    assert (reports / "margins_not_written.csv").read_text(encoding="utf-8") == _FIRST_MARGINS["timed"]


def test_the_message_names_the_iteration_that_the_database_holds(tmp_path, monkeypatch, program):
    """Lost at the sizing after the solve of iteration 1: its margins are in the database."""
    lines, _, _ = _calibrate_a_lost_db(
        tmp_path, monkeypatch, "read", lambda path: (program("BEGIN IMMEDIATE")(path), (_ for _ in ()).throw(FlexToolConfigError("lost"))))
    assert lines[0] == "lost" and lines[-1] == (
        f"{_ALT} holds the margins of iteration 1 of this calibration, which did not finish: calibrate the scenario again before you use them.")


def test_a_read_that_fails_after_a_solve_saves_its_margins(tmp_path, monkeypatch):
    def fail(path) -> None:
        raise FlexToolConfigError("the value is wrong")

    lines, _, reports = _calibrate_a_lost_db(tmp_path, monkeypatch, "read", fail)
    assert lines == ["the value is wrong", f"The energy margins that 2 solve(s) gave are in {reports / 'margins_not_written.csv'}.",
                     "The database holds the latest calibration that finished."]
    assert (reports / "margins_not_written.csv").read_text(encoding="utf-8") == _FIRST_MARGINS["timed"]


def test_a_failed_solve_saves_the_margins_of_the_last_trusted_one(tmp_path, monkeypatch):
    """Solve 1 has the margins of _FIRST_MARGINS and finds west short; solve 2, with a larger margin for west, fails."""
    lines, _, reports = _calibrate_a_lost_db(
        tmp_path, monkeypatch, "solve", lambda path: None, solves=[*_TWO_SHORT_SOLVES, {}], fail_solve=2)
    assert lines == ["iteration 2 solve not trusted: no result",
                     f"The energy margins of iteration 1, the last solve that can be trusted, are in {reports / 'margins_not_written.csv'}.",
                     "The database holds the latest calibration that finished."]
    assert (reports / "margins_not_written.csv").read_text(encoding="utf-8") == _FIRST_MARGINS["timed"]


@pytest.mark.parametrize("stop", ["window", "ctrl-c"])
def test_a_stop_during_a_wait_saves_and_tells(tmp_path, monkeypatch, program, stop):
    """The database is in use when iteration 1 writes, for as long as the test lasts; the stop comes while it is waited for."""
    stop_file = _stop_file(tmp_path, monkeypatch)

    def lose(path) -> None:
        program("BEGIN IMMEDIATE")(path)
        if stop == "window":
            stop_file.write_text("stopped from the FlexTool window", encoding="utf-8")
            wait = Wait(3600.0, _ending.stop_requested)
        else:
            wait = Wait(3600.0, lambda: signal.raise_signal(signal.SIGINT))
        monkeypatch.setattr(_db_alt, "LONG_WAIT", wait)

    lines, _, reports = _calibrate_a_lost_db(tmp_path, monkeypatch, "write", lose)
    assert lines[0] == {"ctrl-c": "stopped with Ctrl+C", "window": f"the wait for {tmp_path / 'margins.sqlite'}, which another program "
                        "is using, was stopped (stopped from the FlexTool window)"}[stop]
    assert (reports / "margins_not_written.csv").read_text(encoding="utf-8") == _FIRST_MARGINS["timed"]
    assert (reports / "margins_before.csv").read_text(encoding="utf-8") == _EARLIER_MARGINS
    assert lines[-1] == f"{_ALT} holds no energy margins now: the scenario runs without them."


def test_a_file_of_an_earlier_run_is_set_aside_and_goes_when_one_finishes(tmp_path, monkeypatch):
    reports = tmp_path / "out" / "calibration_reports" / "scenA"
    reports.mkdir(parents=True)
    for name in ("margins_not_written", "margins_before"):
        (reports / f"{name}.csv").write_text(f"old {name}", encoding="utf-8")
    state = _install_scripted_solve(monkeypatch, [{"residual": {}, "curtailment": {}}])
    monkeypatch.setattr(loop_mod, "assess_solve", lambda *a, **k: SimpleNamespace(succeeded=False, reason="x"))
    with pytest.raises(loop_mod.CalibError) as error:
        run_calibration("sqlite:///x", "scenA", _config(tmp_path, iterations=1))
    assert ".csv" not in str(error.value) and state["i"] == 0
    assert {path.name: path.read_text(encoding="utf-8") for path in reports.iterdir()} == {
        "margins_not_written_previous.csv": "old margins_not_written", "margins_before_previous.csv": "old margins_before"}
    write_report(loop_mod.CalibResult(0, {}, []), out_dir=reports)
    assert not [path.name for path in reports.iterdir() if path.name.startswith("margins")]


def test_margins_are_printed_when_no_file_can_be_written(tmp_path, capsys):
    (tmp_path / "taken").write_text("a file where the folder should be", encoding="utf-8")
    where = save_margins({"west": 2.5}, tmp_path / "taken")
    assert where.startswith("printed above, as ") and "west,,,2.5\n" in capsys.readouterr().out
