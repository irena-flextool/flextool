"""The dispatch of a solve to its solver: the errors of a commercial solver without its program and of an unknown
solver, the options that reach a commercial solver's command line, and HiGHS in a subprocess when ``warm=False``.

No commercial solver is needed: the look-up of its program and its process are patched in
``flextool.engine.solve._subprocess_solve``.  A solve whose database names ``highs`` is a scenario golden
(``years_represented_2_5``).
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from polar_high import Problem, Sum

TESTS_DIR = Path(__file__).resolve().parent.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from db_utils import json_to_db  # noqa: E402

from flextool.engine import run_chain_from_db  # noqa: E402
from flextool.engine.input._solve_config import (  # noqa: E402
    SolverConfig,
)
from flextool.engine.solve._solver_dispatch import (  # noqa: E402
    FlexToolUserError,
    run_one_solve,
)
from flextool.update_flextool.db_migration import migrate_database  # noqa: E402

FIXTURES = TESTS_DIR / "fixtures"
STOCHASTICS_JSON = FIXTURES / "stochastics.json"
SCENARIO = "2_day_stochastic_dispatch"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_migrated_db(tmp_path: Path, name: str = "v52.sqlite") -> str:
    """Import ``stochastics.json`` into a fresh sqlite and migrate to v52."""
    db_path = tmp_path / name
    url = json_to_db(STOCHASTICS_JSON, db_path)
    migrate_database(url)
    return url


def _make_minimal_problem() -> Problem:
    """Build a 1-var trivial LP usable as a stand-in for solve dispatch.

    ``min x  s.t.  x >= 1, x >= 0`` — obj=1.0, optimal.  Used by tests
    that mock out the solver entirely.
    """
    pb = Problem()
    idx = pl.DataFrame({"i": ["a"]})
    x = pb.add_var("x", "i", idx, lower=0.0)
    pb.add_cstr(
        "c", sense=">=",
        lhs_terms={"x": Sum(x, over=("i",))},
        rhs_terms={"c": 1.0},
    )
    pb.set_objective(x)
    return pb


# ---------------------------------------------------------------------------
# The solver's program is not installed → FlexToolUserError.
# ---------------------------------------------------------------------------


def test_solver_not_installed_error() -> None:
    """A missing commercial-solver CLI surfaces as a user-facing
    ``FlexToolUserError`` whose message names the missing solver,
    the missing binary, and the docs path.

    Updated contract: after the in-process commercial-solver path was
    retired, ``run_one_solve`` always goes via the subprocess CLI for
    non-HiGHS solvers.  ``SolverNotAvailableError`` from polar-high's
    Python wrapper is no longer the failure surface; the new failure
    surface is the CLI-binary lookup in
    :func:`flextool.engine.solve._subprocess_solve._find_solver_binary`.
    """
    cfg = SolverConfig(name="gurobi")
    pb = _make_minimal_problem()

    # Force the binary-lookup path to fail even if gurobi_cl happens to
    # be on the test machine.
    with patch(
        "flextool.engine.solve._subprocess_solve._commercial_subprocess._find_solver_binary",
        return_value=None,
    ):
        with pytest.raises(FlexToolUserError) as ei:
            run_one_solve(pb, cfg)

    msg = str(ei.value)
    assert "gurobi" in msg, f"missing solver name in error: {msg!r}"
    assert "gurobi_cl" in msg or "binary" in msg, (
        f"binary-missing hint should appear in error: {msg!r}"
    )
    assert "docs/solvers/gurobi.md" in msg, (
        f"docs hint missing in error: {msg!r}"
    )
    # __cause__ preserves the underlying RuntimeError from the subprocess
    # driver.
    assert isinstance(ei.value.__cause__, RuntimeError)


# ---------------------------------------------------------------------------
# Unknown solver name → clean error, not a stack trace.
# ---------------------------------------------------------------------------


def test_unknown_solver_name_error() -> None:
    """A bogus solver name reaches the dispatch and surfaces as a
    ``FlexToolUserError``.

    Even with no options set, an unknown name must not produce a raw
    stack trace.
    """
    cfg = SolverConfig(name="bogus_solver_name")
    pb = _make_minimal_problem()

    with pytest.raises(FlexToolUserError) as ei:
        run_one_solve(pb, cfg)

    msg = str(ei.value)
    assert "bogus_solver_name" in msg, (
        f"bogus solver name should appear in error: {msg!r}"
    )


# ---------------------------------------------------------------------------
# Raw solver_options reach the commercial-solver subprocess CLI
# via the per-solver baseline + overlay opt-file mechanism.
# ---------------------------------------------------------------------------


def test_solver_options_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end check that the commercial-solver subprocess driver

    1. reads ``solver_config/<solver>.opt`` baseline defaults,
    2. overlays the scenario's raw ``solver_options`` on top,
    3. honours the solve's convenience knobs, translated by
       :func:`resolve_commercial_options` (``solver_arguments`` entries
       still win), and
    4. feeds the merged opt file to the CLI via the per-solver
       mechanism (Gurobi: one ``Name=value`` argv token per parameter,
       before ``ResultFile=`` and the model file; ``gurobi_cl`` has no
       parameter-file argument and ignores ``ReadParams=<file>``).

    The subprocess itself is mocked — we synthesise a minimal Gurobi
    JSON result file as a side effect so the parser + downstream
    ``setSolution`` plumbing still exercises real code.  The assertions
    target the constructed argv and the merged opt-file contents that
    Gurobi would actually have seen.
    """
    # Stand up a temp solver_config dir with a known baseline that
    # differs from the scenario overrides on purpose.  Two keys to test:
    # ``Threads`` (scenario overrides baseline) and ``LogToConsole``
    # (baseline-only, no scenario override → must reach Gurobi).
    config_dir = tmp_path / "solver_config"
    config_dir.mkdir()
    (config_dir / "gurobi.opt").write_text(
        "# test baseline\n"
        "Threads 1\n"
        "MIPGap 0.002\n"
        "LogToConsole 1\n", encoding="utf-8")
    monkeypatch.setenv("FLEXTOOL_SOLVER_CONFIG_DIR", str(config_dir))
    # This test is about the option file and database layers: no thread budget, so the file's thread count
    # stands (the suite's FLEXTOOL_THREADS=1 would replace it, item 232).
    monkeypatch.delenv("FLEXTOOL_THREADS", raising=False)

    # Scenario overrides: bump Threads to 4 and forward a non-baseline
    # knob.  ``resolve_commercial_options`` will merge in ``MIPGap=0.005``
    # (the convenience-knob translation for mip_gap=0.005) which the
    # raw options dict should *not* override (Threads is the only
    # collision here).
    cfg = SolverConfig(
        name="gurobi",
        mip_gap=0.005,
        options={"Threads": 4, "Presolve": 2},
    )
    pb = _make_minimal_problem()

    captured: dict[str, object] = {}

    def _fake_subprocess_run(argv, **kwargs):
        # Persist argv + the opt-file contents for assertions below.
        captured["argv"] = list(argv)
        captured["kwargs"] = kwargs
        # Locate the ResultFile=<name> argv token and write a minimal
        # Gurobi JSON result (FlexTool asks for ``<solve>.json``: it
        # carries the status whatever the console logging) so the parser
        # returns OPTIMAL.  The program runs in ``cwd`` with bare file
        # names, so the name resolves against it.  The single primal value
        # is the generic MPS name of _make_minimal_problem's only column.
        sol_arg = next(
            (a for a in argv if isinstance(a, str)
             and a.startswith("ResultFile=")),
            None,
        )
        if sol_arg is not None:
            sol_path = Path(kwargs["cwd"]) / sol_arg.split("=", 1)[1]
            sol_path.write_text(json.dumps({
                "SolutionInfo": {"Status": 2, "ObjVal": 1.0, "SolCount": 1},
                "Vars": [{"VarName": "C0000001", "X": 1.0}],
            }), encoding="utf-8")

        from flextool.engine.solve._subprocess_solve import _SolverRun

        return _SolverRun(returncode=0, stdout="", stderr="", lines=[], timed_out=False)

    binary = Path("/fake/gurobi_cl")
    with patch(
        "flextool.engine.solve._subprocess_solve._commercial_subprocess._find_solver_binary",
        return_value=binary,
    ), patch(
        # The solver process is started by ``_run_solver_process`` (item 238: a ``Popen`` that streams the log).
        "flextool.engine.solve._subprocess_solve._commercial_subprocess._run_solver_process",
        side_effect=_fake_subprocess_run,
    ):
        sol = run_one_solve(pb, cfg)

    assert sol.optimal, "mock subprocess should yield OPTIMAL solution"

    argv = captured["argv"]
    assert argv[0] == str(binary), f"argv[0] should be the binary path; got {argv!r}"
    assert not any(a.startswith("ReadParams=") for a in argv), (
        f"gurobi_cl ignores ReadParams=; got argv={argv!r}"
    )
    # ``gurobi_cl [Name=value ...] ResultFile=<sol> <model>``: the model
    # file is last, ResultFile= just before it, the parameters between.
    assert argv[-2].startswith("ResultFile="), argv
    assert argv[-1].endswith(".mps"), argv
    param_tokens = argv[1:-2]
    assert all("=" in a for a in param_tokens), argv

    # The parameters Gurobi would have seen.  Both baseline-only and
    # scenario-overridden values must be present with the right values.
    merged = dict(a.split("=", 1) for a in param_tokens)
    assert len(merged) == len(param_tokens), f"duplicate parameter: {argv!r}"

    # Baseline-only key → must survive into the merged file.
    assert merged.get("LogToConsole") == "1", (
        f"baseline LogToConsole=1 should reach Gurobi; merged={merged!r}"
    )
    # Scenario override → must win over the baseline value.
    assert merged.get("Threads") == "4", (
        f"scenario Threads=4 should override baseline Threads=1; "
        f"merged={merged!r}"
    )
    # Convenience-knob translation (mip_gap=0.005 → MIPGap=0.005) must
    # land in the merged file and override the baseline 0.002.
    assert merged.get("MIPGap") == "0.005", (
        f"solver_mip_gap=0.005 should override baseline MIPGap=0.002; "
        f"merged={merged!r}"
    )
    # New scenario-only key reaches Gurobi too.
    assert merged.get("Presolve") == "2", (
        f"scenario Presolve=2 should reach Gurobi; merged={merged!r}"
    )


# ---------------------------------------------------------------------------
# HiGHS soft-promote on warm=False (in-process cold path retired).
# ---------------------------------------------------------------------------


def test_warm_false_highs_soft_promotes_to_subprocess(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """``warm=False`` on a HiGHS solve must route through the subprocess
    cmd_solve_mps path (in-process cold HiGHS retired) and print the
    one-per-run coded note W-0553 (warm=False routes HiGHS through the
    subprocess; 4.6.1 WP-B replaced the uncoded warning, which a
    swallowed logger hid).

    Verifies behaviour at the orchestrator surface: we drive a real
    single-solve cascade with ``warm=False``, so the soft-promote to
    the subprocess path is the active route.  Spy on the subprocess
    call so we don't actually shell out, but assert (a) the subprocess
    path was chosen and (b) the note was emitted exactly once.
    """
    from flextool.engine.solve import _orchestration as _orch
    from flextool.engine.solve import _subprocess_solve as _subp

    db_url = _make_migrated_db(tmp_path)

    spy_calls: list[dict] = []

    def _spy_subprocess(problem, solver_name, options, **kwargs):
        spy_calls.append({
            "solver_name": solver_name,
            "solve_name": kwargs.get("solve_name"),
        })
        # Short-circuit before any actual subprocess work: do the
        # write_mps so the Problem releases (mimicking the real path's
        # side effect on subsequent reuse), then raise to short-circuit.
        # Raising RuntimeError lets run_one_solve translate to
        # FlexToolUserError, which we catch below.
        raise RuntimeError("spy short-circuit")

    from flextool import run_warnings

    caplog.set_level(logging.INFO, logger=run_warnings.LOGGER_NAME)

    with patch.object(_subp, "solve_via_subprocess", side_effect=_spy_subprocess):
        # The spy raises RuntimeError; the HiGHS path lets that
        # propagate (only the commercial path translates RuntimeError
        # → FlexToolUserError).  Either way we just need the dispatch
        # to have run.
        with pytest.raises(RuntimeError, match="spy short-circuit"):
            run_chain_from_db(
                db_url, SCENARIO,
                work_folder=tmp_path / "work", warm=False,
            )

    # (a) Subprocess was the chosen path and the solver was HiGHS.
    assert spy_calls, "subprocess driver was not invoked at all"
    assert spy_calls[0]["solver_name"] == "highs", (
        f"expected HiGHS soft-promote, got {spy_calls[0]['solver_name']!r}"
    )

    # (b) The soft-promote note W-0553 was printed exactly once.
    soft_promote_lines = [
        r.getMessage() for r in caplog.records
        if getattr(r, run_warnings.CODE_ATTR, None) == "W-0553"
    ]
    assert len(soft_promote_lines) == 1, (
        "expected one W-0553 note; caplog records: "
        + "\n".join(r.getMessage() for r in caplog.records)
    )
    assert "warm=False" in soft_promote_lines[0]
    # Silence the unused-import lint on _orch (kept for symmetry / future
    # cascade-path coverage that exercises ``_drive_cascade`` directly).
    del _orch
