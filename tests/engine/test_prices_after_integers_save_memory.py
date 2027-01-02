"""The prices of a solve with integers whose HiGHS runs in a process of its own (``--save-memory``, and every solve of a run without reuse): the process solves the problem once more with the integers
fixed, in the model that it has, and the run has the results of a HiGHS in the process of the run (``test_prices_after_integers.py``, whose hand values hold here).

``cmd_solve_mps --second-solve`` is the child's side, ``_subprocess_solve/_highs_subprocess.py`` the run's."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.output._horizon_dump import _duals_valid
from flextool.engine.solve._subprocess_solve import _highs_subprocess
from flextool.run_record import set_log_only_sink
from tests._support.result_files import result_files
from tests.db_utils import b64_map
from tests.engine._unit_db import make_db, write_run_outputs
from tests.engine.test_invest_marginal_of_whole_lines import AT_A, _two, _value
from tests.engine.test_prices_after_integers import _model
from tests.model._n_1_db import ROLLING, SOLVE, by_index
from tests.model.test_n_1_rounds_integers import _model as _n_1_model
from tests.model.test_whole_units import _model as _whole_units_model

pytestmark = pytest.mark.solver


def _run(tmp_path_factory, model: tuple[list, list], **kwargs) -> tuple[list, Path, Path]:
    """The steps, the folder of the result tables and the work folder."""
    url, scenario = make_db(tmp_path_factory, alt="child", entities=model[0], values=model[1], base_chain=["init"])
    work, out = tmp_path_factory.mktemp("w"), tmp_path_factory.mktemp("out")
    with result_files(True):
        steps = run_chain_from_db(url, scenario, work_folder=work, keep_solutions=True, **kwargs)
        return list(steps.values()), write_run_outputs(steps, work, "s", out), work


@pytest.fixture
def in_child(monkeypatch) -> list[list[str]]:
    """Solve with ``--save-memory``; the command of each child."""
    commands, real = [], _highs_subprocess.subprocess.run

    def run(command, **kwargs):
        if "--mps" in command:      # not the other programs of a run
            commands.append(command)
        return real(command, **kwargs)

    monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
    monkeypatch.setattr(_highs_subprocess.subprocess, "run", run)
    return commands


def _as_in_process(found: Path, expected: Path) -> None:
    """The prices, the values of investments and the costs of two runs are equal."""
    names = [path.name for path in sorted(expected.glob("*.parquet")) if re.search("price|dual|cost", path.name)]
    assert {"node_prices_dt_e.parquet", "costs_discounted_p_.parquet"} <= set(names)
    for name in names:
        one, other = (pl.read_parquet(folder / name) for folder in (found, expected))
        assert one.columns == other.columns, name
        for column in one.columns:
            a, b = one[column], other[column]
            assert a.is_null().to_list() == b.is_null().to_list(), (name, column)
            assert a.to_list() == (pytest.approx(b.to_list(), rel=1e-6, abs=1e-6) if b.dtype.is_float() else b.to_list()), (name, column)


def _left_over(work: Path) -> list[str]:
    return [path.name for path in work.rglob("*.second.*")]


def _prices(folder: Path) -> list:
    """Of B in the result table."""
    table = pl.read_parquet(folder / "node_prices_dt_e.parquet")
    [column] = [name for name in table.columns if "'B'" in name]
    return table[column].to_list()


def _start_up(tmp_path_factory, **kwargs) -> tuple[list, Path, Path]:
    return _run(tmp_path_factory, _model(410.0), **kwargs)


def _whole_line() -> tuple[list, list]:
    """Load 130 in both periods and two units of 50 MW, as many as the limit allows (``test_a_limit_of_a_later_period_does_not_change_the_value``).
    Without presolve the value of the first period is wrong where the child leaves the rows of that limit in the problem."""
    half = 500.0 * 8760.0 / 50.0 / 1000.0
    link = {"invest_method": "cumulative_limits", "cumulative_max_capacity": by_index("period", {"p2020": 100.0, "p2025": 100.0}), "fixed_cost": half, "invest_cost": 40.0 * half}
    return _whole_units_model(link, 0.0, loads={"p2020": 130.0, "p2025": 130.0},
                              extra=[AT_A, ["solve", SOLVE, "solver_arguments", b64_map({"presolve": "off"}, "solver_argument")]])


#: ``model, prices of B or None, values of the link or None, solves with integers at least``.  N-1: A-C and C-B let A give 50 of the 80 MW, and gB gives the rest at 50.
CASES = {
    "start_up": (_model(410.0), [50.0] * 2, None, 1),
    "whole_line": (_whole_line(), None, _two(0.0), 1),
    "rolling": (_model(410.0, *ROLLING), [50.0] * 2, None, 2),
    "n_1_rounds": (_n_1_model(), [50.0] * 2, None, 2),
}


@pytest.mark.parametrize("case", CASES)
def test_the_results_are_those_of_a_solve_in_the_process_of_the_run(tmp_path_factory, monkeypatch, in_child, coded_log, case) -> None:
    model, prices, values, least = CASES[case]
    steps, folder, work = _run(tmp_path_factory, model)
    asked = [command for command in in_child if "--second-solve" in command]
    assert len(asked) >= least
    if case == "n_1_rounds":        # those without the integers have prices of their own
        assert len(asked) < len(in_child)
    assert all(_duals_valid(step.solution) for step in steps) and not _left_over(work) and "W-0670" not in coded_log()
    assert prices is None or _prices(folder) == pytest.approx(prices, rel=1e-6)
    assert values is None or _value(folder) == values
    monkeypatch.delenv("FLEXTOOL_SAVE_MEMORY")
    children = len(in_child)
    _as_in_process(folder, _run(tmp_path_factory, model)[1])
    assert len(in_child) == children


def test_a_run_without_reuse_has_them_too(tmp_path_factory) -> None:
    _steps, folder, work = _start_up(tmp_path_factory, warm=False)
    assert _prices(folder) == pytest.approx([50.0] * 2, rel=1e-6) and not _left_over(work)


def test_without_integers_the_child_solves_once(tmp_path_factory, in_child) -> None:
    _steps, folder, _work = _run(tmp_path_factory, _model(410.0, integer=False))
    assert [("--second-solve" in command) for command in in_child] == [False] and _prices(folder) == pytest.approx([30.0] * 2, rel=1e-6)


def _changed_child(monkeypatch, tmp_path_factory, body: str) -> Path:
    """The child runs *body* in the place of the second solve: ``h`` is the solved HiGHS model, ``real()`` the solve itself, ``NOTE`` a file to write to, which is returned."""
    folder = tmp_path_factory.mktemp("child")
    script, note = folder / "changed_child.py", folder / "note.txt"
    lines = "\n".join(f"    {line}" for line in body.splitlines())
    script.write_text(f"""import os, pathlib, signal, sys
import flextool._highs_fixed_integers as module
from flextool.cli.cmd_solve_mps import main
NOTE = pathlib.Path({str(note)!r})
solve = module.solve_with_integers_fixed
def changed(h, *rest):
    real = lambda: solve(h, *rest)
{lines}
module.solve_with_integers_fixed = changed
sys.exit(main())
""", encoding="utf-8")
    monkeypatch.setattr(_highs_subprocess, "python_module_argv", lambda _module: [sys.executable, str(script)])
    return note


STOPPED = "os.kill(os.getpid(), signal.SIGTERM if os.name == 'nt' else signal.SIGKILL)"
ENDS = {
    "iteration_limit": ("h.setOptionValue('presolve', 'off')\nh.setOptionValue('simplex_iteration_limit', 0)\nreal()", r"\(kIterationLimit\)"),
    "raises": ("raise ValueError('no')", r"\(an error of the solver\)"),
    "killed": (STOPPED, r"\(the HiGHS process failed with exit code 15\)" if sys.platform == "win32" else r"\(the HiGHS process was stopped by SIGKILL \(often the out-of-memory killer\)\)"),
    "dies_after_the_solve": ("real()\nos._exit(3)", r"\(the HiGHS process failed with exit code 3\)"),
}


@pytest.mark.parametrize("how", ENDS)
def test_a_second_solve_that_fails_leaves_the_integer_result(tmp_path_factory, monkeypatch, in_child, coded_log, caplog, how) -> None:
    """gB 400 at 20 and cB 10 at 50 in each hour: 8500."""
    body, why = ENDS[how]
    _changed_child(monkeypatch, tmp_path_factory, body)
    with caplog.at_level("INFO"):
        [step], folder, work = _start_up(tmp_path_factory)
    assert step.solution.obj / 8760.0 == pytest.approx(8500.0, rel=1e-6) and not _duals_valid(step.solution)
    [line] = [line for line in coded_log().splitlines() if line.startswith("Warning:") and "W-0670" in line]
    assert re.search(why, line)
    assert _prices(folder) == [None, None]
    assert "has no prices (integer variables, and the solve with the integers fixed failed)" in caplog.text
    assert len(in_child) == 1 and not _left_over(work)


@pytest.mark.parametrize("killed", [False, True], ids=["to_its_end", "killed"])
def test_the_command_ends_well_and_its_files_have_both_times(tmp_path_factory, monkeypatch, capfd, killed) -> None:
    """``flextool-run --save-memory``: exit code 0 also where the child is killed during the second solve; the log and the timing file show both solves, as they do in process."""
    from flextool.cli import cmd_run_flextool

    if killed:
        _changed_child(monkeypatch, tmp_path_factory, STOPPED)
    model, root = _model(410.0), tmp_path_factory.mktemp("run")
    url, scenario = make_db(tmp_path_factory, alt="child", entities=model[0], values=model[1], base_chain=["init"])
    monkeypatch.setattr(sys, "argv", ["cmd_run_flextool", url, "--scenario-name", scenario, "--work-folder", str(root / "work"), "--output-location", str(root / "out"), "--write-methods", "parquet",
                                      "--save-memory"])
    monkeypatch.setenv("FLEXTOOL_PHASE_TIMING", "1")
    code = 0
    try:
        cmd_run_flextool.main()
    except SystemExit as end:
        code = end.code or 0
    printed = capfd.readouterr()
    assert code == 0 and ("W-0670" in printed.out + printed.err) == killed
    [log] = [path.read_text(encoding="utf-8") for path in root.rglob("_run.log")]
    assert len(re.findall(r"the integer solve took [\d.]+ s and the solve with the integers fixed, for the prices, [\d.]+ s", log)) == 1
    assert {path.read_text(encoding="utf-8").count("solve_for_prices") for path in root.rglob("timings.csv")} == {1}
    assert not _left_over(root)


def test_the_time_limit_holds_once_more(tmp_path_factory, monkeypatch, in_child) -> None:
    """HiGHS counts the time of all runs of one model: 7 s used and a limit of 5 s make 12 s."""
    note = _changed_child(monkeypatch, tmp_path_factory, "h.setOptionValue('time_limit', 5.0)\ntype(h).getRunTime = lambda _h: 7.0\nreal()\nNOTE.write_text(str(h.getOptionValue('time_limit')[1]))")
    _steps, folder, _work = _start_up(tmp_path_factory)
    assert note.read_text(encoding="utf-8") == "12.0" and _prices(folder) == pytest.approx([50.0] * 2, rel=1e-6)


def test_the_log_has_both_times(tmp_path_factory, monkeypatch, in_child, capfd) -> None:
    """A second solve of at least a second counts as such, not as a part of the integer solve."""
    _changed_child(monkeypatch, tmp_path_factory, "import time\ntime.sleep(1.0)\nreal()")
    log: list[str] = []
    set_log_only_sink(log.append)
    try:
        _start_up(tmp_path_factory)
    finally:
        set_log_only_sink(None)
    [(integer, second)] = [found.groups() for line in log if (found := re.search(r"the integer solve took ([\d.]+) s and the solve with the integers fixed, for the prices, ([\d.]+) s", line))]
    assert float(integer) > 0.0 and float(second) >= 1.0
    assert sum(line.endswith(": solving again with the integers fixed, for the prices") for line in capfd.readouterr().out.splitlines()) == 1


def test_an_end_before_the_second_solve_stops_the_run_as_before(tmp_path_factory, monkeypatch, in_child) -> None:
    """A child that dies before the integer solution is complete has no result."""
    from flextool.engine.solve._subprocess_solve import SolveOutcomeError

    real = _highs_subprocess.python_module_argv
    monkeypatch.setattr(_highs_subprocess, "python_module_argv", lambda _module: [*real("flextool.cli.cmd_solve_mps")[:-2], "-c", "import os; os._exit(3)"])
    with pytest.raises(SolveOutcomeError, match="failed with exit code 3"):
        _start_up(tmp_path_factory)


def test_nothing_is_left_in_a_temporary_folder(tmp_path, monkeypatch) -> None:
    """Without a work folder the child's files are in one that goes with the solve."""
    from polar_high import Problem

    from flextool.engine.solve._orchestration._fixed_integers import for_the_child, solve_with_fixed_integers, solved_in_child

    monkeypatch.setattr(_highs_subprocess.tempfile, "mkdtemp", lambda prefix: str(_made(tmp_path / prefix)))
    pb = Problem()
    keys = pl.DataFrame({"k": ["a"]})
    whole, rest = pb.add_var("whole", ("k",), keys, lower=0.0, upper=3.0, integer=True), pb.add_var("rest", ("k",), keys, lower=0.0)
    pb.add_cstr("load", over=keys, sense=">=", lhs_terms={"whole": whole * 10.0, "rest": rest}, rhs_terms={"load": 15.0})
    pb.set_objective(whole * 10.0 + rest * 3.0, sense="min")
    sol = _highs_subprocess._solve_highs_subprocess(pb, {"output_flag": False}, solve_name="tiny", logger=None, work_folder=None,
                                                    second_solve=lambda *given: for_the_child("again", False, *given))
    assert solved_in_child(sol) and list(tmp_path.iterdir()) == []
    # One unit and 5 of the rest, 25, against 20 for two units: two units, and more load costs nothing until 20.
    assert sol.obj == pytest.approx(20.0) and solve_with_fixed_integers(sol, lambda _sol: _Accepted()).solution.obj == pytest.approx(20.0)


class _Accepted:
    accepted, model_status = True, "kOptimal"


def _made(folder: Path) -> Path:
    folder.mkdir()
    return folder
