"""Add the built-in storage example scenarios to ``tests/fixtures/tests.json`` (data version 85).

- ``wind_battery_round_trip`` = ``init → west → wind → battery_round_trip``: storage ``battery_built_in`` on ``west``,
  ``round_trip``, 400 MWh, ``unit_size_flow`` 100 MW (after the losses), ``round_trip_efficiency`` 0.9025.
- ``wind_hydrogen_separate`` = ``init → west → wind → hydrogen_separate``: storage ``hydrogen_tank`` on ``west``,
  ``separate`` in kg (``unit_conversion`` 0.0333 MWh/kg), 300 000 kg, an electrolyser of 3000 kg/h into the tank
  (``charge_efficiency`` 0.7) and a 50 MW fuel cell (``discharge_efficiency`` 0.5).

Both storages bind their state within the timeblock and are active only in their own alternative.  They are the
examples of ``docs/how_to/storage_hydro.md`` and protected by ``tools/lp_snapshot.py`` (plain fixtures of the same
names).  Append-only and idempotent (an existing scenario is left as it is).

After running it, regenerate the examples database JSON::

    python tests/fixtures/_augment_builtin_storage_examples.py
    python -m flextool.update_flextool.generate_canonical templates_examples
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests"))

from db_utils import db_to_json, json_to_db  # noqa: E402

from flextool.update_flextool.db_handle import open_database_mapping  # noqa: E402
from spinedb_api import import_data  # noqa: E402

TESTS_JSON = REPO_ROOT / "tests" / "fixtures" / "tests.json"

#: scenario: (alternative, description, storage, values)
EXAMPLES = {
    "wind_battery_round_trip": (
        "battery_round_trip",
        "A built-in round_trip battery on west: 400 MWh, 100 MW (measured after the losses), "
        "round_trip_efficiency 0.9025.",
        "battery_built_in",
        {"storage_method": "round_trip", "unit_size_energy": 400.0, "unit_size_flow": 100.0,
         "round_trip_efficiency": 0.9025, "number_of_existing_storages": 1.0,
         "storage_binding_method": "bind_within_timeblock"}),
    "wind_hydrogen_separate": (
        "hydrogen_separate",
        "A built-in separate hydrogen storage on west in kg (unit_conversion 0.0333 MWh/kg): an electrolyser of "
        "3000 kg/h (charge_efficiency 0.7), a 300 000 kg tank and a 50 MW fuel cell (discharge_efficiency 0.5).",
        "hydrogen_tank",
        {"storage_method": "separate", "unit_of_measure": "kg", "unit_conversion": 0.0333,
         "unit_size_energy": 300000.0, "unit_size_charge": 3000.0, "unit_size_discharge": 50.0,
         "charge_efficiency": 0.7, "discharge_efficiency": 0.5, "number_of_existing_storages": 1.0,
         "storage_binding_method": "bind_within_timeblock"}),
}
BASE_CHAIN = ["init", "west", "wind"]

# What this script adds to tests.json, for builders that start from tests.json and must not carry it
# (see _augment_added.py).
ADDED_ALTERNATIVES: tuple[str, ...] = tuple(alt for alt, *_ in EXAMPLES.values())
ADDED_ENTITIES: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    e for _, _, st, _ in EXAMPLES.values() for e in (("storage", (st,)), ("storage__node", (st, "west"))))
ADDED_SCENARIOS: tuple[str, ...] = tuple(EXAMPLES)


def _import(db_path: Path) -> None:
    url = f"sqlite:///{db_path.resolve().as_posix()}"
    with open_database_mapping(url) as db:
        known = {s["name"] for s in db.find_scenarios()}
        for scenario, (alt, description, storage, values) in EXAMPLES.items():
            if scenario in known:
                continue
            chain = [*BASE_CHAIN, alt]
            count, errors = import_data(
                db, alternatives=[[alt, description]],
                entities=[["storage", storage, None], ["storage__node", [storage, "west"], None]],
                entity_alternatives=[["storage", [storage], alt, True]],
                parameter_values=[["storage", storage, k, v, alt] for k, v in values.items()],
                scenarios=[[scenario, False, ""]],
                scenario_alternatives=[[scenario, a, chain[i + 1] if i + 1 < len(chain) else None]
                                       for i, a in enumerate(chain)],
                on_conflict="keep")
            if errors:
                raise RuntimeError(f"import errors: {errors}")
            db.commit_session(f"{scenario} scenario")
            print(f"{scenario}: imported {count} items")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_db = Path(tmp) / "tests_augment.sqlite"
        json_to_db(TESTS_JSON, tmp_db)
        _import(tmp_db)
        db_to_json(tmp_db, TESTS_JSON)
    print(f"wrote {TESTS_JSON}")


if __name__ == "__main__":
    main()
