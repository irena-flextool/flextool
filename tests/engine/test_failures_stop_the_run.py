"""A failure inside the run stops it: no exception arm turns it into a log line, a default or a 0.

One injected failure per site family: the per-solve output write (a single, a rolling and a nested solve: rolls and
nested sub-solves take their own producer paths), a variable writer, the derived investment bounds, the investment
capture carried to later solves, the Layer 2 unscale, the provider reads of the active-step / step-lag / stochastic
profile structure, the commercial result files, the debug dump; and a library caller of ``run_chain_from_db`` sees
the run's warnings on stderr.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import polars as pl
import pytest

from flextool.engine import run_chain_from_db

REPO = Path(__file__).resolve().parents[2]


class _Injected(RuntimeError):
    """The failure a test injects."""


def _raise(*_a, **_k):
    raise _Injected("injected failure")


# ---------------------------------------------------------------------------
# Output writes: a failure stops the run (single, rolling, nested)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["base", "fullYear_roll", "multi_fullYear_battery_nested_multi_invest"])
def test_a_failed_variable_write_stops_the_run(scenario, test_db_url, tmp_path, monkeypatch):
    """Before: logged as a warning, the run went on and its result tables missed the solve."""
    import flextool.process_outputs.read_highs_solution as rhs

    monkeypatch.setattr(rhs, "write_all_variables", _raise)
    with pytest.raises(_Injected):
        run_chain_from_db(test_db_url, scenario, work_folder=tmp_path / "w")


def test_a_failed_handoff_write_stops_the_run(test_db_url, tmp_path, monkeypatch):
    """The hand-off files and the realized slices are written after the variables: a failure there stops the run
    too (before: a warning, and the cascade's own arm caught the rest at ERROR)."""
    import flextool.process_outputs.handoff_writers as hw

    monkeypatch.setattr(hw, "write_all_handoffs", _raise)
    with pytest.raises(_Injected):
        run_chain_from_db(test_db_url, "base", work_folder=tmp_path / "w")


def test_a_failed_variable_writer_stops_write_all_variables(monkeypatch):
    """One variable's writer failing stops the write; before, its parquet was skipped and the union filled the
    solve's steps with 0."""
    from flextool.process_outputs.read_highs_solution import _write_all

    monkeypatch.setattr(_write_all, "write_variable", _raise)
    with pytest.raises(_Injected):
        _write_all.write_all_variables(mock.MagicMock(), solve_name="s", block=mock.MagicMock(),
                                       specs=[SimpleNamespace(name="v_flow", output_name=None, source="col_value")])


# ---------------------------------------------------------------------------
# Preprocessing and solution arms
# ---------------------------------------------------------------------------


def test_a_failed_max_units_derivation_stops_the_run(test_db_url, tmp_path, monkeypatch):
    """``apply_derived_c`` kept the emit seed of ``p_entity_max_units`` on any error."""
    from flextool.engine.preprocess.params._derived import _invest_apply

    monkeypatch.setattr(_invest_apply, "p_entity_max_units_from_source", _raise)
    with pytest.raises(_Injected):
        run_chain_from_db(test_db_url, "network_coal_wind_battery_invest_cumulative", work_folder=tmp_path / "w")


def test_a_failed_unscale_stops_the_solve(monkeypatch):
    """A failed Layer 2 unscale left the solution in scaled units for every writer (logged, exit 0)."""
    import logging

    from flextool.engine.solve._orchestration import _autoscale_hooks

    monkeypatch.setattr(_autoscale_hooks, "_autoscale_unscale_solution", _raise)
    with pytest.raises(_Injected):
        _autoscale_hooks._autoscale_unscale_post_solve(object(), object(), solve_name="s",
                                                       logger=logging.getLogger("t"))


def test_a_failed_push_to_the_solver_handle_stops_the_unscale():
    """``setSolution`` failing on the HiGHS handle left the scaled values there, without a message."""
    from flextool.engine.autoscale._layer2 import _push_unscaled_to_highs

    h = mock.MagicMock()
    h.getSolution.return_value = SimpleNamespace(col_value=[1.0])
    h.getObjectiveValue.return_value = 1.0
    h.setSolution.side_effect = _Injected("setSolution")
    sol = SimpleNamespace(highs=h, col_value=[2.0], row_dual=None, col_dual=None, obj_offset=0.0)
    with pytest.raises(_Injected):
        _push_unscaled_to_highs(sol, new_col_value=None)


class _FailingProvider:
    """Has every frame; reading one fails."""

    def has(self, _key):
        return True

    def get(self, _key):
        raise _Injected("provider read")


def test_failed_provider_reads_of_the_step_structure_propagate():
    """A failed read fell back to the source-derived step structure (lexicographic ranks), dropped the rp block
    starts, or made a stochastic profile deterministic, without a message."""
    from flextool.engine.preprocess.params._derived._active_steps import _solve_step_positions
    from flextool.engine.preprocess.params._derived._dtttdt import _rp_block_first_utf8
    from flextool.engine.preprocess.params._derived._periods import _expand_branch_periods
    from flextool.engine.preprocess.params._profiles import _read_stoch_profiles

    with pytest.raises(_Injected):
        _solve_step_positions({"p1": "tl"}, Path("w"), _FailingProvider())
    with pytest.raises(_Injected):
        _rp_block_first_utf8(Path("w"), _FailingProvider())
    with pytest.raises(_Injected):
        _read_stoch_profiles(Path("input"), provider=_FailingProvider())
    with pytest.raises(_Injected):
        _expand_branch_periods(["p1"], Path("w"), provider=_FailingProvider())


# ---------------------------------------------------------------------------
# Commercial result files
# ---------------------------------------------------------------------------


def test_cplex_result_with_an_unreadable_value_is_refused(tmp_path):
    from flextool.engine.solve import _subprocess_solve as sps

    path = tmp_path / "x.sol"
    path.write_text(
        '<?xml version="1.0"?>\n<CPLEXSolution version="1.2">\n'
        ' <header objectiveValue="20" solutionStatusString="optimal"/>\n'
        ' <variables><variable name="C0000001" index="0" value="10"/>'
        '<variable name="C0000002" index="1" value="1.#QNAN"/></variables>\n'
        '</CPLEXSolution>\n', encoding="utf-8")
    with pytest.raises(sps.SubprocessSolutionMismatch, match="1.#QNAN"):
        sps._parse_cplex_sol(path)


def test_xpress_slx_lists_non_zero_values_only(tmp_path):
    """Xpress' SLX solution omits zero columns (its reader sets them to 0): a short file is complete; a value line
    that does not parse is refused."""
    from flextool.engine.solve import _subprocess_solve as sps
    from flextool.engine.solve._subprocess_solve._commercial_results import _is_sparse_result

    assert _is_sparse_result("xpress", tmp_path / "absent.slx")
    assert not _is_sparse_result("cplex", tmp_path / "absent.sol")
    base = tmp_path / "x"
    # A problem named like a number (a solve '2030') puts a number at the end of the NAME header: not a column.
    Path(str(base) + ".slx").write_text("NAME 2030\n C C0000001 10\nENDATA\n", encoding="utf-8")
    assert sps._parse_xpress_sol(base).primal == {"C0000001": 10.0}
    Path(str(base) + ".slx").write_text("NAME m\n C C0000001 1O\nENDATA\n", encoding="utf-8")
    with pytest.raises(sps.SubprocessSolutionMismatch, match="1O"):
        sps._parse_xpress_sol(base)


# ---------------------------------------------------------------------------
# The debug dump
# ---------------------------------------------------------------------------


def test_debug_dump_writes_its_file_and_leaves_stdout_alone(tmp_path):
    """The dump redirected ``sys.stdout`` without ``finally``: a failure in it left stdout redirected."""
    import polars as pl

    from flextool.process_outputs.write_outputs import print_namespace_structure
    from flextool.result_table import ResultTable

    out = tmp_path / "namespace_structure.txt"
    costs = ResultTable.total(pl.DataFrame({"period": ["p1"]}), pl.Series([1.0]))
    print_namespace_structure((("r", SimpleNamespace(costs=costs, steps=pl.DataFrame({"period": ["p1"]}))),), out)
    dumped = out.read_text(encoding="utf-8")
    assert "r.costs\nType: result table\nSize: 1 x 1" in dumped and "r.steps\nType: frame" in dumped

    class _Broken:
        @property
        def table(self):
            raise _Injected("attribute")

    stdout = sys.stdout
    with pytest.raises(_Injected):
        print_namespace_structure((("r", _Broken()),), out)
    assert sys.stdout is stdout


# ---------------------------------------------------------------------------
# A library caller sees the warnings
# ---------------------------------------------------------------------------


_LIBRARY_SCRIPT = textwrap.dedent("""
    import logging, sys
    {setup}
    from flextool import run_warnings
    from flextool.engine.solve._orchestration import _entry

    def body(*_a, **_k):
        run_warnings.start_run()          # the uncoded counter on the root logger, as a run attaches it
        logging.getLogger("flextool.x").warning("an uncoded warning")
        return {{}}

    _entry._run_chain_from_db = body
    _entry.run_chain_from_db("unused.sqlite", "s")
    print("root handlers after the run:", [type(h).__name__ for h in logging.getLogger().handlers])
    logging.getLogger("caller").warning("a warning of the caller after the run")
""")


def _run_script(setup: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", _LIBRARY_SCRIPT.format(setup=setup)], cwd=REPO,
                          capture_output=True, text=True, encoding="utf-8", timeout=300, check=True)


def test_a_library_caller_sees_the_runs_warnings_on_stderr():
    """No logging configured: the counter on the root logger silenced Python's last-resort handler."""
    done = _run_script("")
    assert done.stderr.count("an uncoded warning") == 1, done.stderr
    # The run leaves no handler (nor the counter) behind: Python's last-resort handler shows the caller's later
    # warnings again.
    assert "root handlers after the run: []" in done.stdout, done.stdout
    assert "a warning of the caller after the run" in done.stderr, done.stderr


def test_a_caller_with_logging_gets_no_second_copy():
    """The CLI and the GUI configure the root logger: their handler shows the warning, once."""
    done = _run_script("logging.basicConfig(stream=sys.stdout, format='%(message)s')")
    assert "an uncoded warning" not in done.stderr, done.stderr
    assert done.stdout.count("an uncoded warning") == 1, done.stdout
    # A handler of the caller's own on the flextool logger counts as configured logging too.
    done = _run_script("logging.getLogger('flextool').addHandler(logging.StreamHandler(sys.stdout))")
    assert "an uncoded warning" not in done.stderr, done.stderr
    assert done.stdout.count("an uncoded warning") == 1, done.stdout


def test_a_caller_with_only_a_flextool_handler_keeps_its_other_warnings_after_the_run():
    """A library caller that configured only the ``flextool`` logger: no library handler is attached, and the
    run still takes its uncoded counter off the root logger at its end, so a later warning of the caller's own
    logger reaches Python's last-resort handler (stderr) as before the run."""
    done = _run_script("logging.getLogger('flextool').addHandler(logging.StreamHandler(sys.stdout))")
    assert "root handlers after the run: []" in done.stdout, done.stdout
    assert "a warning of the caller after the run" in done.stderr, done.stderr


def test_the_command_line_counts_its_output_stage_after_the_engine_run():
    """The engine's run takes the counter off; :func:`resume_counting` (the CLI after the engine) puts it back
    without forgetting the count: one uncoded warning before and one after give 2."""
    import logging

    from flextool import run_warnings

    run_warnings.start_run()
    try:
        logging.getLogger("flextool.x").warning("before")
        run_warnings.stop_counting()
        logging.getLogger("flextool.x").warning("not counted: the counter is off")
        run_warnings.resume_counting()
        logging.getLogger("flextool.x").warning("after")
        assert run_warnings.uncoded_count() == 2
    finally:
        run_warnings.stop_counting()
        run_warnings.start_run()


def test_a_library_handler_leaves_notes_to_their_own_print(capsys):
    """A note (INFO) still prints to stderr by itself with only the library handler on the root logger."""
    import logging

    from flextool import run_warnings

    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers = []
    handler = run_warnings.attach_library_handler()
    try:
        assert handler is not None
        run_warnings.start_run()
        assert not run_warnings._has_output_handler()
    finally:
        run_warnings.detach_library_handler(handler)
        root.handlers = saved
        run_warnings.start_run()
    assert handler not in logging.getLogger().handlers


def test_lag_frame_is_unaffected_by_an_empty_lead_time_table():
    """Guard for ``_construction_lag_configured`` without its broad arm: no ``construction_lead_time`` rows is "no
    lag", read without an error."""
    from flextool.engine.preprocess.params._existing import _construction_lag_configured

    class _Source:
        def parameter(self, _cls, _name):
            return pl.DataFrame({"name": [], "value": []}, schema={"name": pl.Utf8, "value": pl.Float64})

    assert _construction_lag_configured(_Source()) is False
