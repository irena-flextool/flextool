"""An infeasible solve ends the run log with its reason, not a Python traceback.

Fixture (``tests/fixtures/tests.json``, scenario chain ``init`` / ``west`` / ``coal`` plus an override): the node
``west`` has ``penalty_method = off`` (no balance slack: its balance is a hard equality) and its only supply,
``coal_plant``, has ``existing = 0``, so west's demand (its negative ``inflow``) cannot be met and the LP is
infeasible.  The run exits 1, as any failed run.  The log says "solve for <solve> is infeasible: ..." with the hint
"Check nodes with penalty_method off and hard constraints without slack." and has no "Traceback" and no bare
"Error: 1"; with ``--debug`` the traceback is shown (for a developer).
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from tests.engine._unit_db import PLANT_CHAIN, b64, make_db

pytestmark = pytest.mark.solver

HINT = "Check nodes with penalty_method off and hard constraints without slack."


@pytest.fixture(scope="module")
def infeasible_db(tmp_path_factory) -> tuple[str, str]:
    return make_db(tmp_path_factory, alt="west_hard", base_chain=PLANT_CHAIN, values=[
        ["node", "west", "penalty_method", b64("off", "str")],
        ["unit", "coal_plant", "existing", b64(0.0, "float")],
    ])


def _run(tmp_path, url: str, scenario: str, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "flextool.cli.cmd_run_flextool", url, "--scenario-name", scenario,
         "--work-folder", str(tmp_path / "work"), "--output-location", str(tmp_path), *extra],
        capture_output=True, text=True, encoding="utf-8", timeout=600,
        env=dict(os.environ, PYTHONIOENCODING="utf-8"), cwd=str(tmp_path))


def test_an_infeasible_run_ends_with_the_reason_and_no_traceback(infeasible_db, tmp_path):
    proc = _run(tmp_path, *infeasible_db)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 1, out
    assert "is infeasible: no assignment of the variables satisfies all constraints" in out, out
    assert HINT in out, out
    assert "Traceback" not in out, out
    assert "Error: 1" not in out, out
    assert out.rstrip().splitlines()[-1].endswith(HINT), out
    # The executed row's tooltip in the window: "latest run failed: <the record's message>".
    from flextool import run_record

    [status_file] = tmp_path.rglob("_run_status.json")
    reason = run_record.unusable_reason(run_record.read_status_file(status_file.parent))
    assert reason.startswith("latest run failed: solve for ") and reason.endswith(HINT), reason


def test_debug_shows_the_traceback_of_an_infeasible_run(infeasible_db, tmp_path):
    proc = _run(tmp_path, *infeasible_db, "--debug")
    out = proc.stdout + proc.stderr
    assert proc.returncode == 1, out
    assert HINT in out and "Traceback" in out, out
