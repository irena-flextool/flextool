"""The axis-Enum vocabulary of a scenario reads the storages as the engine models them (the storage view).

``tests.json``, scenario ``wind_battery_round_trip``: the storage ``battery_built_in`` has ``storage_method``
``round_trip_combined_limit``, a built-in storage, which the engine models as the internal state node
``battery_built_in|state`` and the flow connection ``battery_built_in|flow`` (``engine/input/_storage_view.py``).
Both names are in the vocabulary: the node one in the node axis ``n``, the connection one in the process axis ``p``.
Without the view a run in axis-Enum mode stopped on the first of them ("unknown ... name 'battery_built_in|flow'").
"""
from __future__ import annotations

from pathlib import Path

from flextool.input_data import load_input
from flextool.spinedb_backend._axis_enums import build_scenario_axis_enums
from tests.db_utils import new_db

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "tests.json"


def test_built_in_storage_parts_are_in_the_vocabulary(tmp_path: Path) -> None:
    url = new_db(tmp_path / "tests.sqlite", FIXTURE)
    enums, _contract = build_scenario_axis_enums(load_input(url, "wind_battery_round_trip"))
    assert "battery_built_in|state" in enums["n"].categories.to_list()
    assert "battery_built_in|flow" in enums["p"].categories.to_list()
