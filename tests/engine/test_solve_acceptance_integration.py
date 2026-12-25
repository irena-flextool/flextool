"""Integration: the accept/reject gate wired into the cascade.

Unit coverage of the policy lives in ``test_solve_acceptance.py``.  Here we
drive the full ``run_chain_from_db`` cascade on the smallest fixture and
patch the gate's ``classify_acceptance`` to force each branch, proving the
control-flow contract:

* an ACCEPTED near-optimal solve does NOT abort — the cascade runs to
  completion and writes its solution (the behaviour the crossover-off case
  depends on); and
* a REJECTED solve still aborts cleanly with ``FlexToolSolveError``.
"""

from __future__ import annotations

import re

import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.solve._acceptance import (
    Acceptance,
    classify_acceptance as _real_classify,
)
from flextool.engine.input._solve_state import FlexToolSolveError
from flextool.update_flextool.db_handle import open_database_mapping

pytestmark = [pytest.mark.platform, pytest.mark.solver]


def _first_scenario(sqlite) -> str:
    with open_database_mapping("sqlite:///" + str(sqlite)) as db:
        return sorted(s.name for s in db.query(db.scenario_sq).all())[0]


def test_near_optimal_accept_does_not_abort_cascade(
    scenario_workdir, monkeypatch
) -> None:
    """Forcing the near-optimal accept branch must let the cascade complete
    and keep the solution — it must not raise or discard outputs (the
    behaviour the crossover-off case depends on)."""
    sqlite = scenario_workdir("base") / "tests.sqlite"
    scenario = _first_scenario(sqlite)

    seen: list[bool] = []

    def _fake(sol, *, ranges_post, solve_name, highs_options=None):
        # Run the real classifier for side-effect-free validation, then
        # override to the NEAR-optimal accept branch so the fall-through is
        # exercised even though the genuine solve certifies kOptimal.
        _real_classify(sol, ranges_post=ranges_post, solve_name=solve_name, highs_options=highs_options)
        seen.append(True)
        return Acceptance(
            accepted=True,
            near_optimal=True,
            message=f"Accepted near-optimal solve for {solve_name}: forced",
            scaling_hint=None,
        )

    monkeypatch.setattr(
        "flextool.engine.solve._orchestration._cascade.classify_acceptance", _fake
    )

    steps = run_chain_from_db(sqlite, scenario, keep_solutions=True)

    # Gate reached, and the near-optimal accept did NOT abort: every solve
    # ran to completion with its solution retained.
    assert seen, "acceptance gate was never reached"
    assert len(steps) >= 1
    for name, step in steps.items():
        assert step.solution is not None, f"{name}: solution discarded"
        assert step.obj is not None, f"{name}: obj is None"
        # The near-optimal verdict propagated onto the deposited step so the
        # CLI exit-code scan can recognise the accepted solve (regression for
        # the 18-region roll_5 false failure: strict ``optimal`` is False for
        # a crossover-off Unknown solve, but ``near_optimal`` records the
        # accept).
        assert step.near_optimal is True, f"{name}: near_optimal not recorded"

    # End-to-end: the CLI scan over these accepted-near-optimal steps must
    # SUCCEED (exit 0), not re-reject them off the strict ``optimal`` flag.
    from flextool.cli.cmd_run_flextool import _scan_cascade_optimality

    code, _ = _scan_cascade_optimality(steps)
    assert code == 0


def test_reject_still_raises(scenario_workdir, monkeypatch) -> None:
    """Forcing a reject must abort the cascade with FlexToolSolveError and
    an honest message — no silent success."""
    sqlite = scenario_workdir("base") / "tests.sqlite"
    scenario = _first_scenario(sqlite)

    def _fake(sol, *, ranges_post, solve_name, highs_options=None):
        return Acceptance(
            accepted=False,
            near_optimal=False,
            message=f"forced reject for {solve_name}",
            scaling_hint=None,
        )

    monkeypatch.setattr(
        "flextool.engine.solve._orchestration._cascade.classify_acceptance", _fake
    )

    with pytest.raises(FlexToolSolveError):
        run_chain_from_db(sqlite, scenario, keep_solutions=True)


def test_layer2_unscale_keeps_the_solve_status_for_the_gate() -> None:
    """The Layer-2 unscale pushes the unscaled solution into HiGHS with
    ``setSolution``, which resets the live model status to ``kNotset``.  The
    gate must still judge the solve that ran: classifying after the unscale
    gives the same verdict as classifying before it (an infeasible LP stays
    "is infeasible", not "returned no model status")."""
    import numpy as np
    import polars as pl
    from polar_high.engine import Problem, Sum

    from flextool.engine.autoscale import unscale_solution
    from flextool.engine.autoscale._layer2 import Layer2Plan

    def _infeasible_solve():
        pb = Problem()
        x = pb.add_var("v_x", "i", pl.DataFrame({"i": [0]}), lower=0.0, upper=1.0)
        pb.add_cstr("x_floor", sense=">=", lhs_terms={"x": Sum(x, over=("i",))}, rhs_terms={"floor": 2.0})
        pb.set_objective(Sum(x), sense="min")
        return pb.solve(keep_solver=True)

    before = _infeasible_solve()
    acc_before = _real_classify(before, ranges_post=None, solve_name="s")

    after = _infeasible_solve()
    plan = Layer2Plan(
        col_factors=np.ones(len(after.col_value)),
        row_factors=np.ones(len(after.row_dual)),
        type_exponents={},
        type_buckets_before={},
    )
    unscale_solution(after, plan)
    assert after.highs.getModelStatus().name == "kNotset"  # the reset the gate must see past
    acc_after = _real_classify(after, ranges_post=None, solve_name="s")

    assert "is infeasible" in acc_before.message
    assert (acc_after.accepted, acc_after.message) == (acc_before.accepted, acc_before.message)


def test_gate_reads_the_tolerance_highs_ran_with_after_the_unscale() -> None:
    """The ceiling uses the solve's primal_feasibility_tolerance.  The Layer-2
    unscale's ``setSolution`` resets status and info, not the options: after
    it, the Solution still reports the tolerance the solve was run with."""
    import numpy as np
    import polars as pl
    from polar_high.engine import Problem, Sum

    from flextool.engine.autoscale import unscale_solution
    from flextool.engine.autoscale._layer2 import Layer2Plan

    pb = Problem()
    x = pb.add_var("v_x", "i", pl.DataFrame({"i": [0]}), lower=0.0, upper=1.0)
    pb.add_cstr("x_floor", sense=">=", lhs_terms={"x": Sum(x, over=("i",))}, rhs_terms={"floor": 0.5})
    pb.set_objective(Sum(x), sense="min")
    sol = pb.solve(keep_solver=True, options={"primal_feasibility_tolerance": 1e-3})
    plan = Layer2Plan(
        col_factors=np.ones(len(sol.col_value)),
        row_factors=np.ones(len(sol.row_dual)),
        type_exponents={},
        type_buckets_before={},
    )
    unscale_solution(sol, plan)
    assert sol.primal_feasibility_tolerance == 1e-3


#: The interior point method without crossover or presolve at ``ipm_optimality_tolerance`` 1e-4: HiGHS leaves the
#: LH2 model and the LH2 Benders master Unknown.
_IPM_UNKNOWN_ARGUMENTS = [["solver", "ipm"], ["run_crossover", "off"], ["presolve", "off"],
                          ["ipm_optimality_tolerance", 1e-4]]


def _lh2_ipm_unknown_db(tmp_path, values: list) -> str:
    """The three-region LH2 investment fixture as scenario ``custom`` with :data:`_IPM_UNKNOWN_ARGUMENTS` and the
    overlay *values*; returns the migrated database's URL."""
    import importlib.util
    import json
    import sys
    from pathlib import Path

    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db

    repo = Path(__file__).resolve().parents[2]
    name = "_lp_snapshot_for_tests"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, repo / "tools" / "lp_snapshot.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    data = json.loads((repo / "tests" / "fixtures" / "lh2_three_region_trade_invest.json").read_text(encoding="utf-8"))
    data = sys.modules[name]._overlay(data, name="custom", base="lh2_three_region_trade_invest", values=[
        *values,
        ["solve", "lh2_trade_invest", "solver_arguments",
         {"index_type": "str", "index_name": "x", "data": _IPM_UNKNOWN_ARGUMENTS}]])
    (tmp_path / "f.json").write_text(json.dumps(data), encoding="utf-8")
    url = json_to_db(tmp_path / "f.json", tmp_path / "f.sqlite")
    migrate_database(url)
    return url


def test_interior_point_solve_left_unknown_is_accepted_in_process_and_in_the_child(tmp_path, monkeypatch) -> None:
    """The three-region LH2 investment model as one LP (``decomposition`` none), solved by the interior point
    method without crossover or presolve at ``ipm_optimality_tolerance`` 1e-4: HiGHS leaves it Unknown with a
    feasible primal and a primal-dual objective error of about 3e-5 (below the accepted 1 %).  The run accepts it as
    near-optimal in process and in the ``--save-memory`` HiGHS child, with the same objective.  (Before, the child
    sent no diagnostics and the run stopped: "no solver diagnostics are available".)"""
    url = _lh2_ipm_unknown_db(tmp_path, [["solve", "lh2_trade_invest", "decomposition", "none"]])
    verdicts: list = []

    def recording(sol, **kw):
        acc = _real_classify(sol, **kw)
        verdicts.append((acc.accepted, acc.near_optimal, acc.model_status))
        return acc

    monkeypatch.setattr("flextool.engine.solve._orchestration._cascade.classify_acceptance", recording)
    objectives = []
    for save_memory in (False, True):
        if save_memory:
            monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
        else:
            monkeypatch.delenv("FLEXTOOL_SAVE_MEMORY", raising=False)
        steps = run_chain_from_db(url, "custom", work_folder=tmp_path / f"w{int(save_memory)}", keep_solutions=True)
        (step,) = steps.values()
        objectives.append(step.solution.obj)
    assert verdicts == [(True, True, "kUnknown")] * 2
    assert objectives[1] == pytest.approx(objectives[0], rel=1e-9)


def test_benders_master_left_unknown_is_accepted_near_optimal(tmp_path, monkeypatch, coded_log, capsys) -> None:
    """The LH2 Benders solve with the options above: the master ends Unknown with a feasible primal and a small
    primal-dual error.  The master accepts it by the run's rule (as the final solve does), the loop converges and the
    run completes with one W-0542 for the solve and no W-0572.  (Before, the master raised "did not solve to
    optimality (solver status kUnknown ...)" and the run stopped.)  The run log's summary does not call the lower
    bound valid: it comes from a master solve HiGHS did not certify, and says by how much it can be off.

    Expected objective: the fixture's crossover-on Benders optimum is 1.22178811e10 minus the annuity shift of the
    recovered pipe, 33 786.88 x 0.0157 units, = 1.2217880e10 (that optimum is from before the annuity was paid at the
    start of the year: per 1000 MW unit 1000 x 10 CUR/kW x 0.05 / (1 - 1.05^-25) x 1000 x (1 - 1/1.05) = 33 786.88).
    The near-optimal run stops at the solve's ``benders_tol`` 1e-3; the final solve's and the master's primal-dual
    errors (accepted up to 1 %, here about 3e-5) only move it inside that: within 1e-3 of 1.2217880e10."""
    from flextool.engine.solve._benders import _master

    url = _lh2_ipm_unknown_db(tmp_path, [])
    master_verdicts: list = []

    def recording(sol, **kw):
        acc = _real_classify(sol, **kw)
        master_verdicts.append((acc.accepted, acc.near_optimal, acc.model_status))
        return acc

    monkeypatch.setattr(_master, "classify_acceptance", recording)
    monkeypatch.delenv("FLEXTOOL_SAVE_MEMORY", raising=False)
    steps = run_chain_from_db(url, "custom", work_folder=tmp_path / "w", keep_solutions=True)
    printed = coded_log()

    assert (True, True, "kUnknown") in master_verdicts
    assert all(accepted for accepted, _near, _status in master_verdicts)
    assert printed.count("[W-0542]") == 1
    assert "W-0542 in 'lh2_trade_invest': Accepted near-optimal solve for lh2_trade_invest Benders master" in printed
    assert "W-0572" not in printed
    run_log = capsys.readouterr().out
    assert "lower bound (valid)" not in run_log
    assert re.search(r"lower bound \(from a near-optimal master, can be off by up to [0-9.e-]+ of the master "
                     r"objective\) = ", run_log), run_log[-2000:]
    (step,) = steps.values()
    assert step.obj == pytest.approx(1.2217880e10, rel=1e-3)


def _stub_master(sol):
    """A ``_BendersMaster`` around one solve result *sol*: just the members ``solve``, ``pinned_solve_at`` and the
    autarky solve read (the coupling flow is column 0, no recourse column)."""
    from types import SimpleNamespace

    import numpy as np

    from flextool.engine.solve._benders._master import _BendersMaster

    master = _BendersMaster.__new__(_BendersMaster)
    master._solve_name, master._solver_options, master._solve_count = "s", {}, 0
    master.near_optimal = None
    master.arcs = [SimpleNamespace(f_col_ids=np.array([0]))]
    master._eta_col = {}
    master._wp = SimpleNamespace(
        solve=lambda retry_on_unknown=False: sol, _h=sol.highs,
        get_col_bounds=lambda ids: (np.zeros(len(ids)), np.ones(len(ids))),
        fix_col_ids=lambda ids, vals: None, set_col_bounds=lambda ids, lo, hi: None,
    )
    return master


def _infeasible_solution():
    import polars as pl
    from polar_high.engine import Problem, Sum

    pb = Problem()
    x = pb.add_var("v_x", "i", pl.DataFrame({"i": [0]}), lower=0.0, upper=1.0)
    pb.add_cstr("x_floor", sense=">=", lhs_terms={"x": Sum(x, over=("i",))}, rhs_terms={"floor": 2.0})
    pb.set_objective(Sum(x), sense="min")
    return pb.solve(keep_solver=True)


def test_an_infeasible_benders_master_still_stops_the_run() -> None:
    """x in [0, 1], x >= 2: HiGHS says infeasible, and the shared rule rejects it.  The loop's master solve, the
    in-out pinned solve and the autarky solve all raise, naming the infeasibility."""
    from polar_high.benders import PinnedMasterNotOptimal

    from flextool.engine.solve._benders._master import _master_autarky_cost

    master = _stub_master(_infeasible_solution())
    with pytest.raises(RuntimeError, match="kInfeasible.*is infeasible"):
        master.solve()
    with pytest.raises(PinnedMasterNotOptimal, match="kInfeasible.*is infeasible"):
        master.pinned_solve_at({0: 0.0})
    with pytest.raises(RuntimeError, match="kInfeasible.*is infeasible"):
        _master_autarky_cost(master)
    assert master.near_optimal is None


def test_the_master_keeps_its_near_optimal_verdict_with_the_largest_error(monkeypatch) -> None:
    """Three master solves accepted near-optimal with primal-dual errors 1e-5, 3e-5 and 2e-5: the solve's W-0542
    note and the final solve's bound check take the 3e-5 one; an optimal solve after them changes nothing."""
    from flextool.engine.solve._benders import _master

    verdicts = iter([
        Acceptance(True, True, "a", None, model_status="kUnknown", pd_error=1e-5),
        Acceptance(True, True, "b", None, model_status="kUnknown", pd_error=3e-5),
        Acceptance(True, True, "c", None, model_status="kUnknown", pd_error=2e-5),
        Acceptance(True, False, "", None, model_status="kOptimal"),
    ])
    monkeypatch.setattr(_master, "classify_acceptance", lambda sol, **kw: next(verdicts))
    master = _stub_master(_infeasible_solution())
    for _ in range(4):
        master.solve()
    assert master.near_optimal is not None and master.near_optimal.message == "b"
