"""The Benders regions are the scenario's: a group is a region when the scenario's value of its
``decomposition_method`` is ``benders_regional``, with the alternatives layered as for any other parameter.

Fixture ``tests/fixtures/lh2_three_region.json``, scenario ``lh2_three_region_invest``: alternatives
``lh2_three_region`` (rank 1; sets ``region_A``, ``region_B``, ``region_C`` to ``benders_regional``) and
``lh2_three_region_invest`` (rank 2; sets ``solve.lh2_invest.decomposition = benders``).  Alternative ``wind`` is
not in the scenario.  Each case adds one value and drives ``run_chain_from_db`` up to the Benders driver, whose
stand-in records the regions it receives and stops the run.

Expected regions, by hand from those alternatives:

* no extra value: ``region_A``, ``region_B``, ``region_C``;
* ``region_A = benders_regional`` also in ``lh2_three_region_invest``: the higher alternative gives the same value,
  so ``region_A`` is one region: ``region_A``, ``region_B``, ``region_C``;
* ``daily_group = benders_regional`` in ``wind`` (not in the scenario): ignored, ``region_A``, ``region_B``,
  ``region_C``;
* ``region_C = none`` in ``lh2_three_region_invest``: the scenario switches C off, ``region_A``, ``region_B``; C's
  ``group__node`` members ``battery_C``, ``elec_C``, ``h2_C``, ``lh2_C`` are in no region group, so the master hosts
  them (docs/dev/decomposition.md § 2.2).
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests" / "fixtures" / "lh2_three_region.json"
SCENARIO = "lh2_three_region_invest"
ABC = ["region_A", "region_B", "region_C"]


class _ReachedBenders(Exception):
    """Raised by the stand-in driver: the regions are recorded, the solve itself is not needed."""


def _packed(value: str) -> list:
    return [base64.b64encode(json.dumps(value).encode()).decode(), "str"]


CASES = {
    "control": ([], ABC, []),
    "value_in_two_alternatives": (
        [["group", "region_A", "decomposition_method", _packed("benders_regional"), SCENARIO]], ABC, []),
    "value_in_unused_alternative": (
        [["group", "daily_group", "decomposition_method", _packed("benders_regional"), "wind"]], ABC, []),
    "scenario_switches_region_off": (
        [["group", "region_C", "decomposition_method", _packed("none"), SCENARIO]],
        ["region_A", "region_B"], ["battery_C", "elec_C", "h2_C", "lh2_C"]),
}


@pytest.mark.solver
@pytest.mark.parametrize("case", list(CASES))
def test_benders_regions_follow_the_scenario(case, tmp_path, capsys, monkeypatch) -> None:
    extra_values, expected_regions, expected_hosted = CASES[case]
    tests_dir = REPO / "tests"
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    from db_utils import json_to_db

    import flextool.engine.solve._benders as benders
    from flextool.engine import run_chain_from_db

    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data["parameter_values"] = data["parameter_values"] + extra_values
    json_path = tmp_path / "lh2.json"
    json_path.write_text(json.dumps(data), encoding="utf-8")
    url = json_to_db(json_path, tmp_path / "lh2.sqlite")

    seen: list[list[str]] = []

    def _record(data, regions, *args, **kwargs):
        seen.append(list(regions))
        raise _ReachedBenders

    monkeypatch.setattr(benders, "solve_benders", _record)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(_ReachedBenders):
        run_chain_from_db(url, SCENARIO, work_folder=work)

    assert seen == [expected_regions]
    out = capsys.readouterr().out
    if expected_hosted:
        assert f"{len(expected_hosted)} master-hosted node(s): {expected_hosted}" in out
    else:
        assert "master-hosted" not in out
