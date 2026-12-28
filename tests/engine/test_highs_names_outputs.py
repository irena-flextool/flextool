"""The in-process solve keeps LP names out of HiGHS; outputs are unchanged.

The warm and in-process cold HiGHS paths build with polar-high ``highs_names="auto"``: the names reach HiGHS only when a
HiGHS option writes a file that carries them.  The output writers read the ``Solution``, never the names HiGHS holds,
so every output parquet is identical to that of the same solve with ``highs_names="always"``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import pytest
from polar_high import Problem, WarmProblem

from flextool.engine.solve import _warm

TESTS_DIR = Path(__file__).resolve().parents[1]


def _force_highs_names(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Make every in-process FlexTool HiGHS solve use ``highs_names=mode``."""
    real_solve = Problem.solve

    def warm(pb: Problem, **_kw: object) -> WarmProblem:
        return WarmProblem(pb, highs_names=mode)

    def solve(self: Problem, *args: object, **kw: object):
        kw["highs_names"] = mode
        return real_solve(self, *args, **kw)

    monkeypatch.setattr(_warm, "WarmProblem", warm)
    monkeypatch.setattr(Problem, "solve", solve)


def test_build_warm_problem_keeps_names_out_by_default(scenario_run) -> None:
    from tests._support.load import load_scenario

    data = load_scenario(scenario_run("wind_battery_invest"))
    wp = _warm._build_warm_problem(data, solve_name="test")
    sol = wp.solve()
    assert sol.highs_names_passed is False
    assert sol.highs.allVariableNames() == []


def _space_name_db(tmp_path_factory) -> tuple[str, str]:
    sys.path.insert(0, str(TESTS_DIR / "engine"))
    try:
        from test_no_solution_file import SCENARIO, _build_db
    finally:
        sys.path.pop(0)
    return _build_db(tmp_path_factory, "space_names", []), SCENARIO


def _outputs(work: Path) -> dict[str, pl.DataFrame]:
    files = sorted((work / "output_raw").rglob("*.parquet"))
    assert files
    return {str(f.relative_to(work)): pl.read_parquet(f) for f in files}


def _run_twins(url: str, scenario: str, tmp_path: Path, monkeypatch, solver_config_dir) -> None:
    from flextool.engine import run_chain_from_db

    out = {}
    for mode in ("always", "auto"):
        with monkeypatch.context() as m:
            _force_highs_names(m, mode)
            work = tmp_path / mode
            run_chain_from_db(url, scenario, work_folder=work, solver_config_dir=solver_config_dir)
            out[mode] = _outputs(work)
    assert out["auto"].keys() == out["always"].keys()
    for name, ref in out["always"].items():
        # Rows in the same order (``__set_marker__`` is the row position of a set output).
        assert out["auto"][name].equals(ref), name


@pytest.mark.solver
def test_outputs_equal_with_names_kept_out_space_names(
        tmp_path, tmp_path_factory, monkeypatch, test_solver_config_dir) -> None:
    url, scenario = _space_name_db(tmp_path_factory)
    _run_twins(url, scenario, tmp_path, monkeypatch, test_solver_config_dir)


@pytest.mark.solver
@pytest.mark.parametrize("scenario", [
    "wind_battery_invest_lifetime_renew_4solve",
    # The rolling window cut to p2020's first 12 h: three warm rolls of the same solve (the whole 72-roll
    # scenario took ~110 s for the twin).
    "fullYear_roll",
])
def test_outputs_equal_with_names_kept_out_multi_solve(
        scenario, tmp_path, tmp_path_factory, monkeypatch, test_db_url, test_solver_config_dir) -> None:
    url = test_db_url
    if scenario == "fullYear_roll":
        from tests.engine._unit_db import FULLYEAR_ROLL_CHAIN, fullyear_roll_first_hours, make_db

        url, scenario = make_db(tmp_path_factory, alt="names_roll_3", values=fullyear_roll_first_hours(12.0),
                                base_chain=FULLYEAR_ROLL_CHAIN)
    _run_twins(url, scenario, tmp_path, monkeypatch, test_solver_config_dir)
