"""Item 246b: objective-valued solver options are written in unscaled currency.

An objective target / bound / cutoff or an absolute gap (HiGHS ``objective_bound``, ``objective_target``,
``mip_abs_gap``; Gurobi ``BestObjStop``, ``MIPGapAbs``; ...) is written in the currency of the model's cost data.
The solver compares it with the objective it works on: the cost × ``scale_the_objective`` (s, default 1e-6) and,
for HiGHS, × ``2**N``, N the sum of ``user_objective_scale`` and ``user_bound_scale``: limits twice as large make
every cost twice as large.  The objective constant (O; profile fees have one) is part of the
objective and is scaled with it (item 245).  So HiGHS must get ``2**N · (s·V − O)`` for a level V and
``2**N · s·G`` for a gap G.

The tests check what the solver received: the live HiGHS handle (in-process), the ``.opt`` file of the
``--save-memory`` child, the ``Solver args`` line, and the Benders refusal.  Expected values are worked out by hand
from those formulas, never read from the code.  Databases are built from JSON fixtures (never a checked-in
``.sqlite``).  The commercial solvers are checked in ``commercial_shim/``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import polars as pl
from polar_high import Problem, Sum

from flex_toy_one_unit import data as toy_data

from flextool.engine import build_flextool
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.solve import _benders
from flextool.engine.solve._objective_options import before_highs_runs
from flextool.engine.solve._orchestration._highs_options import _format_solver_args_line, _highs_echo_translations

from tests.db_utils import new_db
from tests.engine._lp_rows import lp_snapshot

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
SOLVE = "y2020_2day_dispatch"


# ---------------------------------------------------------------------------
# Item 245 and the objective scale on the Problem (toy: dispatch 1 000 €, and a constant of 5 000 €)
# ---------------------------------------------------------------------------


def _toy(scale: float = 1e-6) -> Problem:
    pb = Problem()
    build_flextool(pb, toy_data(), scale_the_objective=scale)
    pb.add_obj_constant(5000.0 * scale)
    return pb


def test_the_constant_is_in_the_solved_objective() -> None:
    """1 000 € of fuel plus a 5 000 € constant: with s = 1e-6 the solved objective is 6 000 × 1e-6 = 0.006."""
    pb = _toy()
    pb.set_solver_options({"output_flag": False})
    sol = pb.solve()
    assert sol.obj == pytest.approx(0.006, rel=1e-9)


def test_build_declares_the_objective_scale() -> None:
    assert _toy(1e-6).objective_scale == 1e-6
    assert _toy(1.0).objective_scale == 1.0


def test_solver_args_line_shows_the_solver_value_and_the_written_value() -> None:
    """s = 1e-6, O = 0.005 (5 000 € × s), N = 3 (factor 8), from the options applied to the Problem:
    objective_bound 6 500 € → 8 · (6 500e-6 − 0.005) = 0.012; mip_abs_gap 5e5 € → 8 · 0.5 = 4;
    the relative gap is not an objective value and stays."""
    pb = _toy()
    pb.set_solver_options({"user_objective_scale": 3, "output_flag": False})
    echoed = {"objective_bound": 6500.0, "mip_rel_gap": 0.01, "mip_abs_gap": 5e5}
    translated = _highs_echo_translations(pb, echoed)
    assert translated == {
        "objective_bound": "0.012 (6500 in unscaled currency)",
        "mip_abs_gap": "4 (500000 in unscaled currency)",
    }
    assert _format_solver_args_line(echoed, translated=translated) == (
        "Solver args: objective_bound=0.012 (6500 in unscaled currency), mip_rel_gap=0.01, "
        "mip_abs_gap=4 (500000 in unscaled currency)"
    )


# ---------------------------------------------------------------------------
# A whole run: what HiGHS received, in-process and with --save-memory
# ---------------------------------------------------------------------------


def _db(tmp_path_factory, name: str, arguments: list[list]) -> str:
    data = json.loads((FIXTURES / "tests.json").read_text(encoding="utf-8"))
    data = lp_snapshot()._overlay(
        data, name="custom", base=["init", "west", "coal"],
        values=[["solve", SOLVE, "solver_arguments", {"index_type": "str", "index_name": "x", "data": arguments}]])
    work = tmp_path_factory.mktemp(name)
    return new_db(work / "f.sqlite", data)


#: An objective bound far above the optimum (inactive) and an absolute gap, in €.
ARGS = [["objective_bound", 1e15], ["mip_abs_gap", 5e5]]


@pytest.fixture(scope="module")
def options_db(tmp_path_factory) -> str:
    return _db(tmp_path_factory, "objective_options_db", ARGS)


#: ``highs.opt`` of each case: none, the HiGHS objective factor 2**3 set by hand (Layer 3 respects it), or 2**3 · 2**-5.
HIGHS_OPT = {1.0: "", 8.0: "user_objective_scale=3\n", 0.25: "user_objective_scale=3\nuser_bound_scale=-5\n"}


def _run(url: str, work: Path, highs_opt: str = ""):
    from flextool.engine import run_chain_from_db

    cfg = work.parent / f"{work.name}_solver_config"
    cfg.mkdir(parents=True)
    (cfg / "highs.opt").write_text(highs_opt, encoding="utf-8")
    return run_chain_from_db(input_db_url=url, scenario_name="custom", work_folder=work, keep_solutions=True,
                             solver_config_dir=cfg)


def _handle_options(highs, keys) -> dict:
    out = {}
    for k in keys:
        got = highs.getOptionValue(k)
        out[k] = got[1] if isinstance(got, tuple) else got
    return out


def _opt_file(work: Path) -> dict[str, str]:
    files = sorted((work / "solve_data" / "subprocess").glob("*.opt"))
    assert files, f"no subprocess .opt file under {work}"
    return dict(line.split("=", 1) for line in files[-1].read_text(encoding="utf-8").splitlines() if "=" in line)


def _args_line(out: str) -> str:
    lines = [ln for ln in out.splitlines() if ln.startswith("Solver args")]
    assert lines, out[-2000:]
    return lines[-1]


@pytest.mark.parametrize("factor", [1.0, 8.0, 0.25])
def test_in_process_highs_gets_the_scaled_values(options_db, factor, tmp_path, monkeypatch, capsys) -> None:
    """Autoscale off, s = 1e-6, O = 0: objective_bound 1e15 € → 1e9 · factor, mip_abs_gap 5e5 € → 0.5 · factor,
    factor = 2**N with N = 3 or 3 - 5 from highs.opt."""
    monkeypatch.setenv("FLEXTOOL_SCALING", "off")
    monkeypatch.delenv("FLEXTOOL_SAVE_MEMORY", raising=False)
    steps = _run(options_db, tmp_path / "w", HIGHS_OPT[factor])
    assert steps[SOLVE].optimal
    got = _handle_options(steps[SOLVE].solution.highs, ("objective_bound", "mip_abs_gap"))
    assert got["objective_bound"] == pytest.approx(1e9 * factor, rel=1e-12)
    assert got["mip_abs_gap"] == pytest.approx(0.5 * factor, rel=1e-12)
    line = _args_line(capsys.readouterr().out)
    assert f"objective_bound={1e9 * factor:.12g} (1e+15 in unscaled currency)" in line, line
    assert f"mip_abs_gap={0.5 * factor:.12g} (500000 in unscaled currency)" in line, line


def test_in_process_highs_follows_the_autoscale_objective_factor(options_db, tmp_path, monkeypatch) -> None:
    """Autoscale on: whatever N Layer 3 picks, HiGHS gets 1e15 × 1e-6 × 2**N."""
    monkeypatch.setenv("FLEXTOOL_SCALING", "full")
    monkeypatch.delenv("FLEXTOOL_SAVE_MEMORY", raising=False)
    steps = _run(options_db, tmp_path / "w")
    got = _handle_options(steps[SOLVE].solution.highs, ("objective_bound", "mip_abs_gap", "user_objective_scale", "user_bound_scale"))
    factor = 2.0 ** (int(got["user_objective_scale"]) + int(got["user_bound_scale"]))
    assert got["objective_bound"] == pytest.approx(1e9 * factor, rel=1e-12)
    assert got["mip_abs_gap"] == pytest.approx(0.5 * factor, rel=1e-12)


@pytest.mark.parametrize(("factor", "bound", "gap"), [(1.0, "1000000000.0", "0.5"), (8.0, "8000000000.0", "4.0"), (0.25, "250000000.0", "0.125")])
def test_save_memory_child_gets_the_scaled_values(options_db, factor, bound, gap, tmp_path, monkeypatch) -> None:
    """The child's option file holds the values the solver compares (as in-process); the child applies it as is."""
    monkeypatch.setenv("FLEXTOOL_SCALING", "off")
    monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
    steps = _run(options_db, tmp_path / "w", HIGHS_OPT[factor])
    assert steps[SOLVE].optimal
    opts = _opt_file(tmp_path / "w")
    assert (opts["objective_bound"], opts["mip_abs_gap"]) == (bound, gap)


def _with_integers(options: dict) -> Problem:
    """A problem with one integer variable whose objective is the cost × 1e-3."""
    pb = Problem()
    pb.set_objective_scale(1e-3)
    pb.set_objective(Sum(pb.add_var("y", ("i",), pl.DataFrame({"i": ["a"]}), lower=0.0, upper=1.0, integer=True)))
    pb.set_solver_options(options)
    return pb


def test_the_options_follow_a_bound_scale_that_is_decided_last() -> None:
    """The recheck of a roll changes ``user_bound_scale`` right before HiGHS runs.  s = 1e-3, N = 1 + 4: a target of 1050 is 1.05 · 32 = 33.6; the absolute gap of HiGHS, 1e-6 of the objective
    that it gets, is 3.2e-5, or what the user gave: 10 is 0.01 · 32 = 0.32."""
    before = before_highs_runs(_with_integers({"user_objective_scale": 1, "user_bound_scale": -3, "objective_target": 1050.0}), lambda _ranges, _highs: {"user_bound_scale": 4})
    assert before(None, None) == {"user_bound_scale": 4, "objective_target": pytest.approx(33.6), "mip_abs_gap": pytest.approx(3.2e-5)}
    before = before_highs_runs(_with_integers({"user_bound_scale": 5, "mip_abs_gap": 10.0}))
    assert before(None, None) == {"mip_abs_gap": pytest.approx(0.32)}


def test_the_absolute_gap_follows_the_objective_scale_too() -> None:
    """2**-15 · 1e-6; without scales HiGHS has its own, and polar-high does the rest."""
    assert before_highs_runs(_with_integers({"user_objective_scale": -15}))(None, None) == {"mip_abs_gap": pytest.approx(1e-6 / 32768.0)}
    assert before_highs_runs(_with_integers({"objective_target": 1050.0})) is None
    assert before_highs_runs(_with_integers({}), lambda _ranges, _highs: None)(None, None) == {}


# ---------------------------------------------------------------------------
# Benders: a whole-model target or bound is refused; absolute gaps are scaled for each Problem
# ---------------------------------------------------------------------------


def test_benders_refuses_an_objective_bound_naming_option_and_layer(tmp_path) -> None:
    from flextool.engine import run_chain_from_db

    data = json.loads((FIXTURES / "lh2_three_region_trade_invest.json").read_text(encoding="utf-8"))
    data = lp_snapshot()._overlay(
        data, name="custom", base="lh2_three_region_trade_invest",
        values=[["solve", "lh2_trade_invest", "solver_arguments",
                 {"index_type": "str", "index_name": "x",
                  "data": [["objective_bound", 4.5e9], ["mip_abs_gap", 1e5]]}]])
    url = new_db(tmp_path / "f.sqlite", data)
    with pytest.raises(FlexToolConfigError) as err:
        run_chain_from_db(input_db_url=url, scenario_name="custom", work_folder=tmp_path / "w")
    msg = str(err.value)
    assert "Solve 'lh2_trade_invest' uses decomposition=benders: objective_bound=4500000000.0 " in msg, msg
    assert "(solver_arguments of solve lh2_trade_invest)" in msg and "decomposition=none" in msg, msg
    assert "mip_abs_gap=" not in msg, msg


def test_solve_benders_refuses_a_target_before_any_build(monkeypatch) -> None:
    def no_build(*a, **k):
        raise AssertionError("built a Problem before refusing the option")

    monkeypatch.setattr(_benders._loop, "WarmProblem", no_build)
    monkeypatch.setattr(_benders._master, "WarmProblem", no_build)
    with pytest.raises(FlexToolConfigError, match=r"objective_target=-1000000000.0 is a whole-model objective target"):
        _benders.solve_benders(toy_data(), ["a", "b"], solver_options={"objective_target": -1e9})


class _Stop(Exception):
    pass


@pytest.fixture(scope="module")
def ti_data(scenario_run):
    from tests._support.load import load_scenario

    return load_scenario(scenario_run("lh2_three_region_trade_invest", db_fixture="lh2_trade_invest"))


def test_benders_master_and_regions_scale_an_absolute_gap(ti_data, monkeypatch) -> None:
    """Every Benders Problem (three regions, then the master) is in the scaled space s = 1e-3, so
    mip_abs_gap 1e5 € reaches each as 1e5 × 1e-3 = 100 times its own HiGHS factor."""
    seen: list[tuple[float, float, float]] = []

    def record(problem):
        opts = problem._solver_options or {}
        n = int(opts.get("user_objective_scale", 0))
        q = problem.objective_transform("highs", "direct", opts).diff(1e5)
        seen.append((problem.objective_scale, q, 100.0 * 2.0 ** n))
        if len(seen) == 4:
            raise _Stop
        return real(problem)

    real = _benders._loop.WarmProblem
    monkeypatch.setattr(_benders._loop, "WarmProblem", record)
    monkeypatch.setattr(_benders._master, "WarmProblem", record)
    with pytest.raises(_Stop):
        _benders.solve_benders(ti_data, ["region_A", "region_B", "region_C"], workers=1,
                               scale_the_objective=1e-3, solver_options={"mip_abs_gap": 1e5})
    assert len(seen) == 4
    for scale, q, expected in seen:
        assert scale == 1e-3
        assert q == pytest.approx(expected, rel=1e-12)


def test_the_benders_master_follows_a_bound_scale(ti_data, monkeypatch) -> None:
    """1e5 € × 1e-3 × 2**-3 = 12.5."""
    class Master:
        def __init__(self, _problem) -> None:
            pass

        def solve(self, *, pre_run_check):
            got.update(pre_run_check({}, None))
            raise _Stop

    got: dict = {}
    monkeypatch.setattr(_benders._master, "WarmProblem", Master)
    monkeypatch.setattr(_benders._master, "_silence_if_quiet", lambda _wp: None)
    with pytest.raises(_Stop):
        _benders.solve_benders(ti_data, ["region_A", "region_B", "region_C"], workers=1, scale_the_objective=1e-3,
                               solver_options={"mip_abs_gap": 1e5, "user_bound_scale": -3})
    assert got == {"mip_abs_gap": pytest.approx(12.5)}
