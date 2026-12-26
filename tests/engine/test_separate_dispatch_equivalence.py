"""A ``separate_dispatch`` solve upgraded to a two-stage market design (data version 88) solves the same model, roll
by roll: the stochastic stage ``<solve>_uc`` roll k has the objective of the old solve (1) roll k (``<solve>_roll_k``,
a single solve ``<solve>``), the realization stage ``<solve>_dispatch`` roll k that of the old realization roll
(``<solve>__realized_dispatch_roll_k``, a single solve ``<solve>__realized_dispatch``).

The expected objectives are those of the runs of the same fixtures at data version 88 by FlexTool before the upgrade
(the fixtures in this repository were re-run through step 88 in the same change).  The single cases are also derived
by hand (``separate_dispatch_noinvest``: 5 256 000 the stochastic solve, 4 380 000 the realization;
``tests/engine/test_separate_dispatch_noinvest_capacity.py``).  The rolling market designs of ``stochastics.json`` are
in ``tests/engine/realization_roll/test_stochastics_demo_rolling.py``: what each stage reads, ties, holds and carries,
and each objective from its cells.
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
    data = json.loads((FIXTURES / fixture).read_text(encoding="utf-8"))
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    url = json_to_db(path, tmp_path / "db.sqlite")
    migrate_database(url)
    work = tmp_path / "work"
    work.mkdir()
    steps = run_chain_from_db(url, case, work_folder=work, warm=False, keep_solutions=True)
    assert list(steps) == list(expected)
    assert all(s.solution.optimal for s in steps.values())
    got = {n: float(s.obj) for n, s in steps.items()}
    assert got == pytest.approx(expected, rel=1e-7)
