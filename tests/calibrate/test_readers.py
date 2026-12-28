"""The calibration's readers of a finished run, on tables written by hand.

The tables have the levels of the engine's own (``test_sizing``'s timed representative-period calibration reads the
engine's).  Periods p1 and p2, scenario ``s``:

* ``node_slack_up_d_e``: A 1 and 2 MWh, B 0 and 4 → A 1 + 2 = 3, B 0 + 4 = 4;
* ``unit_curtailment_outputNode_d_ee``: u1 → A 5 and 7, u2 → A 1 and 1 → A 5 + 7 + 1 + 1 = 14;
* ``cost_node_discounted_d_ec``, upward slack penalty: A 0.5 and 0.25, B 0 and 1 → A 0.75, B 1, together 1.75; the
  9 of every row in another category do not count.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from flextool.calibrate._readers import read_curtailment_by_sink, read_residual_unserved, read_slack_penalty
from tests._support.result_frames import write_lean_parquet

PERIODS = pd.Index(["p1", "p2"], name="period")


def _write(folder: Path, name: str, rows: list[list[float]], index: pd.Index, columns: list[tuple[str, ...]],
           levels: list[str]) -> None:
    frame = pd.DataFrame(rows, index=index, columns=pd.MultiIndex.from_tuples(columns, names=levels))
    write_lean_parquet(frame, folder / f"{name}.parquet")


def test_residual_is_the_unserved_energy_of_all_periods_per_node(tmp_path: Path):
    _write(tmp_path, "node_slack_up_d_e", [[1.0, 0.0], [2.0, 4.0]], PERIODS, [("s", "A"), ("s", "B")],
           ["scenario", "node"])
    assert read_residual_unserved(tmp_path) == {"A": 3.0, "B": 4.0}


def test_curtailment_is_summed_over_units_and_periods_per_sink(tmp_path: Path):
    _write(tmp_path, "unit_curtailment_outputNode_d_ee", [[5.0, 1.0], [7.0, 1.0]], PERIODS,
           [("s", "u1", "A"), ("s", "u2", "A")], ["scenario", "unit", "sink"])
    assert read_curtailment_by_sink(tmp_path) == {"A": 14.0}


def test_penalty_is_the_upward_slack_category_in_total_and_per_node(tmp_path: Path):
    rows = pd.MultiIndex.from_tuples([("p1", "A"), ("p1", "B"), ("p2", "A"), ("p2", "B")], names=["period", "node"])
    _write(tmp_path, "cost_node_discounted_d_ec", [[0.5, 9.0], [0.0, 9.0], [0.25, 9.0], [1.0, 9.0]], rows,
           [("s", "upward slack penalty"), ("s", "downward slack penalty")], ["scenario", "category"])
    assert read_slack_penalty(tmp_path) == (1.75, {"A": 0.75, "B": 1.0})


def test_a_missing_penalty_table_is_no_penalty(tmp_path: Path):
    """A run without unserved energy writes no such table."""
    assert read_slack_penalty(tmp_path) == (0.0, {})


def test_a_missing_curtailment_table_is_no_curtailment(tmp_path: Path):
    assert read_curtailment_by_sink(tmp_path) == {}
