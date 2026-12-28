"""A rolling run as users have it: the solves write only ``rolls.arrows``, and the result tables are made from it.

The other in-process tests write the per-roll files of ``--csv-dump`` too (``tests/conftest.py``)."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from flextool.engine import run_chain_from_db
from flextool.process_outputs import roll_store
from flextool.process_outputs.roll_store import RollStore, RollStoreError
from flextool.process_outputs.write_outputs import write_outputs
from tests.engine._unit_db import FULLYEAR_ROLL_CHAIN, fullyear_roll_first_hours, make_db

pytestmark = pytest.mark.solver

REPO = Path(__file__).resolve().parents[2]
#: The first 12 hours of the ``inflow`` of west in ``tests.json``.
DEMAND = [589, 537, 506, 482, 472, 454, 423, 438, 474, 518, 538, 558]


def test_three_rolls_give_their_tables_from_the_one_file(tmp_path_factory, monkeypatch) -> None:
    """Three rolls of 4 h: each hour of node west is there once, under the roll that realizes it, with its demand from
    the fixture and a balance of 0.  Then another run takes the folder: the output stage stops, with no table written."""
    monkeypatch.setattr(roll_store, "FILES_IN_EVERY_RUN", False)
    url, scenario = make_db(tmp_path_factory, alt="store_run", values=fullyear_roll_first_hours(12.0),
                            base_chain=FULLYEAR_ROLL_CHAIN)
    work = tmp_path_factory.mktemp("store_run_w")
    steps = run_chain_from_db(url, scenario, work_folder=work)
    assert [p.name for p in (work / "output_raw").iterdir()] == ["rolls.arrows"]
    last = list(steps.values())[-1]

    def write(folder: str) -> None:
        write_outputs(scenario, output_location=str(work / folder), subdir=scenario, write_methods=["csv"],
                      output_config_path=str(REPO / "flextool" / "schemas" / "default_plots.yaml"),
                      raw_output_dir=str(work / "output_raw"),
                      flex_data=last.flex_data, solution=last.solution, solve_name=last.solve_name,
                      flex_data_provider=last.flex_data_provider, roll_store=last.roll_store)

    write("out")
    with (work / "out" / "output_csv" / scenario / "node__dt.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))[2:]
    assert [row[2] for row in rows] == [f"t{k:04d}" for k in range(1, 13)]
    assert [row[0] for row in rows] == [f"dispatch_fullYear_roll_roll_{k // 4}" for k in range(12)]
    assert [-float(row[-1]) for row in rows] == DEMAND
    assert [sum(map(float, row[3:])) for row in rows] == pytest.approx([0.0] * 12, abs=1e-4)
    assert not (work / "output_raw" / "manifest.json").exists()

    (work / "output_raw" / "rolls.arrows").unlink()
    other = RollStore(work / "output_raw")
    other.finish(other.begin("dispatch_fullYear_roll_roll_0"))
    with pytest.raises(RollStoreError, match="does not hold the results of this run"):
        write("out_2")
    assert not list((work / "out_2").rglob("*.csv"))
