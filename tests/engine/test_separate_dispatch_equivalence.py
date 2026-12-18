"""A ``separate_dispatch`` solve upgraded to a two-stage market design (data version 89) solves the same model, roll
by roll: the stochastic stage ``<solve>_uc`` roll k has the objective of the old solve (1) roll k (``<solve>_roll_k``,
a single solve ``<solve>``), the realization stage ``<solve>_dispatch`` roll k that of the old realization roll
(``<solve>__realized_dispatch_roll_k``, a single solve ``<solve>__realized_dispatch``).

The expected objectives are those of the runs of the same fixtures at data version 88 by FlexTool before the upgrade
(the fixtures in this repository were re-run through step 89 in the same change).  The single cases are also derived
by hand (``separate_dispatch_noinvest``: 5 256 000 the stochastic solve, 4 380 000 the realization;
``tests/engine/test_separate_dispatch_noinvest_capacity.py``).  ``rolling_perfect_separate_dispatch`` has one
forecast equal to the realized wind, so each stochastic roll and its realization roll have the same objective.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.solver

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

CASES = {
    "rolling_separate_dispatch": ("rolling_separate_dispatch.json", {
        "1week_rolling_uc_roll_0": 105621580.58240221, "1week_rolling_dispatch_roll_0": 95200792.1304904,
        "1week_rolling_uc_roll_1": 103788736.9631904, "1week_rolling_dispatch_roll_1": 92378465.0894022,
        "1week_rolling_uc_roll_2": 69067701.7479637, "1week_rolling_dispatch_roll_2": 59372411.3652333}),
    "separate_dispatch_noinvest": ("separate_dispatch_noinvest.json", {
        "stoch_rd_uc_roll_0": 5256000.0, "stoch_rd_dispatch_roll_0": 4380000.0}),
    "stoch_t0_commit": ("stoch_t0_commit.json", {
        "stoch_rd_uc_roll_0": 5256000.0, "stoch_rd_dispatch_roll_0": 4380000.0}),
    "invest_then_dispatch": ("stochastics.json", {
        "invest_first": 75000000.0, "dispatch_2030_uc_roll_0": 0.0, "dispatch_2030_dispatch_roll_0": 0.0}),
    "rolling_separate_dispatch@stochastics": ("stochastics.json", {
        "rolling_dispatch_uc_roll_0": 34763542.3193248, "rolling_dispatch_dispatch_roll_0": 25582657.7068713,
        "rolling_dispatch_uc_roll_1": 56837643.751388006, "rolling_dispatch_dispatch_roll_1": 71303399.836613,
        "rolling_dispatch_uc_roll_2": 75589617.49466571, "rolling_dispatch_dispatch_roll_2": 73580535.3576759,
        "rolling_dispatch_uc_roll_3": 52861767.5774087, "rolling_dispatch_dispatch_roll_3": 36249066.961782604,
        "rolling_dispatch_uc_roll_4": 65712376.8824488, "rolling_dispatch_dispatch_roll_4": 62371763.541291006,
        "rolling_dispatch_uc_roll_5": 66479801.986071296, "rolling_dispatch_dispatch_roll_5": 81003829.23536481,
        "rolling_dispatch_uc_roll_6": 40601451.6788519, "rolling_dispatch_dispatch_roll_6": 31397147.9154181,
        "rolling_dispatch_uc_roll_7": 47615613.070175104, "rolling_dispatch_dispatch_roll_7": 34112174.814718604,
        "rolling_dispatch_uc_roll_8": 26427119.163330603, "rolling_dispatch_dispatch_roll_8": 32205393.342554104}),
    "rolling_perfect_separate_dispatch": ("stochastics.json", {
        "rolling_dispatch_uc_roll_0": 30494251.683567103, "rolling_dispatch_dispatch_roll_0": 30494251.6835675,
        "rolling_dispatch_uc_roll_1": 68924962.6347505, "rolling_dispatch_dispatch_roll_1": 68924962.6347505,
        "rolling_dispatch_uc_roll_2": 69215814.8294311, "rolling_dispatch_dispatch_roll_2": 69215814.82943231,
        "rolling_dispatch_uc_roll_3": 36555006.9140259, "rolling_dispatch_dispatch_roll_3": 36555006.9140769,
        "rolling_dispatch_uc_roll_4": 69161055.78754571, "rolling_dispatch_dispatch_roll_4": 69161055.78754571,
        "rolling_dispatch_uc_roll_5": 75198603.3035208, "rolling_dispatch_dispatch_roll_5": 75198603.3035208,
        "rolling_dispatch_uc_roll_6": 28147461.8406566, "rolling_dispatch_dispatch_roll_6": 28147461.8406566,
        "rolling_dispatch_uc_roll_7": 38044272.557979606, "rolling_dispatch_dispatch_roll_7": 38044272.557979606,
        "rolling_dispatch_uc_roll_8": 32211479.293038204, "rolling_dispatch_dispatch_roll_8": 32211479.293038204}),
}


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


@pytest.mark.parametrize("case", list(CASES))
def test_the_stages_have_the_objectives_of_the_separate_dispatch_rolls(tmp_path, case) -> None:
    """Every solve of the scenario is optimal, the solves are exactly the expected ones (in order: each stochastic
    roll before its realization roll) and each objective equals the one before the upgrade (relative 1e-7)."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db

    fixture, expected = CASES[case]
    scenario = case.split("@")[0]
    data = json.loads((FIXTURES / fixture).read_text(encoding="utf-8"))
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    url = json_to_db(path, tmp_path / "db.sqlite")
    migrate_database(url)
    work = tmp_path / "work"
    work.mkdir()
    steps = run_chain_from_db(url, scenario, work_folder=work, warm=False, keep_solutions=True)
    assert list(steps) == list(expected)
    assert all(s.solution.optimal for s in steps.values())
    got = {n: float(s.obj) for n, s in steps.items()}
    assert got == pytest.approx(expected, rel=1e-7)
