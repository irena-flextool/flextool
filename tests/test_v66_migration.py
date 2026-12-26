"""Tests for the v66 database migration.

v66 makes the energy-margin lever symmetric:

1. Renames ``node.energy_margin`` -> ``node.energy_margin_multiplier``
   (a plain definition rename that preserves any FK'd parameter values).
2. Adds ``node.energy_margin_adder`` (float, default ``0.0``) — an additive
   investment-stage inflow adder [MWh].
3. Populates the previously-reserved ``energy_margin_methods`` value
   ``inflow_adder`` (list becomes {none, inflow_multiplier, inflow_adder}).

The definitions are compared with the shipped ones in
``update_flextool/test_migrate_from_oldest_template.py``; here a stored value.
"""

from __future__ import annotations

from pathlib import Path

from spinedb_api import DatabaseMapping, from_database, import_data

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database


def _build_v65_energy_margin_db(url: str) -> None:
    """Create a minimal v65 DB carrying ``node.energy_margin`` with a value.

    Built from scratch (never a checked-in .sqlite): one node with an
    explicit ``energy_margin`` value in a non-Base alternative.
    ``model.version`` default is pinned to 65 so ``migrate_database`` runs
    only the v66 step.
    """
    with open_database_mapping(url, create=True) as db:
        count, errors = import_data(
            db,
            entity_classes=[
                ["model", ()],
                ["node", ()],
            ],
            parameter_value_lists=[
                ["energy_margin_methods", "none"],
                ["energy_margin_methods", "inflow_multiplier"],
            ],
            parameter_definitions=[
                ["model", "version", 65.0, None, "Database version."],
                [
                    "node",
                    "energy_margin",
                    1.0,
                    None,
                    "Investment-stage inflow multiplier (v65 name).",
                ],
            ],
            alternatives=[["Base", ""], ["scen_a", ""]],
            entities=[
                ["node", "n1"],
            ],
            parameter_values=[
                ["node", "n1", "energy_margin", 1.25, "scen_a"],
            ],
        )
        assert not errors, f"seed import errors: {errors[:5]}"
        db.commit_session("Seed v65 DB with node.energy_margin value")


def test_energy_margin_value_preserved_through_rename(tmp_path: Path) -> None:
    """A pre-existing ``energy_margin`` value survives the rename to
    ``energy_margin_multiplier`` in the same alternative.
    """
    db_path = tmp_path / "v65_energy_margin.sqlite"
    url = f"sqlite:///{db_path.resolve()}"
    _build_v65_energy_margin_db(url)

    migrate_database(url)

    db = DatabaseMapping(url, create=False)
    try:
        db.fetch_all()
        # Old definition gone.
        assert not [
            p
            for p in db.get_parameter_definition_items()
            if p["entity_class_name"] == "node" and p["name"] == "energy_margin"
        ]
        # Value carried onto energy_margin_multiplier, same alternative.
        rows = {
            (pv["entity_byname"], pv["alternative_name"]): from_database(
                pv["value"], pv["type"]
            )
            for pv in db.get_parameter_value_items()
            if pv["entity_class_name"] == "node"
            and pv["parameter_definition_name"] == "energy_margin_multiplier"
        }
        assert rows.get((("n1",), "scen_a")) == 1.25
    finally:
        db.close()
