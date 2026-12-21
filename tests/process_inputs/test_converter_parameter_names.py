"""The converters that write FlexTool parameters into a current-version database write only the names that database
defines: none of the names a schema step renamed (``lifetime`` -> ``lifetime_technical``, ``salvage_value`` ->
``net_salvage_value``, ``inflation_rate`` -> ``social_discount_rate``, the storage moves of data version 85, ...).

The reference is a fresh database initialised from the shipped schema with every extension; the rename list is the
migration's own (``db_migration.common._DEFINITION_RENAMES``), used here only to name the current name in a failure.

Converters and how each is held to the current names:

* ``model_builder.build_model`` and ``process_inputs.read_matpower`` write into a current-version database: every
  (class, parameter) they write must be a definition of the fresh database (tests below), and both stop on a value
  the database refuses.
* The FlexTool 2 importer (``write_old_flextool_to_db``) and the FlexTool 3.x specification importer
  (``import_old_excel_input.json``) write a frozen old version (56 / 25) and migrate; the migration renames their
  names.  ``test_old_flextool_importer_schema_drift.py`` pins the FT2 names to its frozen template, and
  ``test_ft2_import.py::test_lifetime_lands_under_the_current_name`` shows a renamed name arriving under its
  current name.
* The self-describing workbook import writes the workbook's version and migrates (``workbook_import``); the Excel
  export's parameter lists are pinned to the schema in ``test_export_to_tabular.py`` (``TestSplitParamsSchemaSync``).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from flextool._resources import package_data_path
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration.common import _DEFINITION_RENAMES
from flextool.update_flextool.initialize_database import initialize_database

_CASE14 = Path(__file__).resolve().parents[1] / "data" / "pglib_opf_case14_ieee.m"


@pytest.fixture(scope="module")
def current_definitions(schema_db_url: str) -> frozenset[tuple[str, str]]:
    """(class, parameter) of every definition in a fresh current-version database (every extension installed)."""
    with open_database_mapping(schema_db_url) as db:
        return frozenset((d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition"))


def _current_name(cls: str, name: str) -> tuple[str, str] | None:
    """The (class, name) the migration renames *cls*.*name* to by now, following every later rename; ``None`` when
    no rename step names it."""
    key, renamed = (cls, name), False
    for _version, old_cls, old, new_cls, new in _DEFINITION_RENAMES:
        if (old_cls, old) == key:
            key, renamed = (new_cls, new), True
    return key if renamed else None


def unknown_names(written: set[tuple[str, str]], defined: frozenset[tuple[str, str]]) -> list[str]:
    """One line per (class, parameter) in *written* that *defined* lacks, naming its current name when a rename
    step made it."""
    lines = []
    for cls, name in sorted(written - defined):
        current = _current_name(cls, name)
        hint = f" (renamed: write {current[0]}.{current[1]})" if current else ""
        lines.append(f"{cls}.{name}{hint}")
    return lines


def test_the_guard_names_the_current_name(current_definitions: frozenset[tuple[str, str]]) -> None:
    """The renames of data versions 81, 82 and 85 are reported with the name to write instead."""
    written = {("unit", "lifetime"), ("connection", "salvage_value"), ("model", "inflation_rate"),
               ("node", "lifetime"), ("unit", "lifetime_technical")}
    assert unknown_names(written, current_definitions) == [
        "connection.salvage_value (renamed: write connection.net_salvage_value)",
        "model.inflation_rate (renamed: write model.social_discount_rate)",
        "node.lifetime (renamed: write storage.lifetime_technical)",
        "unit.lifetime (renamed: write unit.lifetime_technical)",
    ]


#: A model_builder spec that reaches every parameter the builder writes: grid connections with an investment cost
#: and losses, a scaled demand, a storage with its connection and a fixed storage-to-connection ratio, fuel,
#: profile and grid-to-grid technologies with every optional technology key.
_BUILDER_SPEC = """\
profile_lengths: 4
node_locations:
  island:
    number: 3
    distribution: {name: pert, min: 50, mode: 120, max: 300}
grids:
  elec:
    node_group: island
    demand:
      source: demand_elec
      distribution: {name: pert, min: 500, mode: 1200, max: 2500}
      nodes_with_demand: 3
    connections_per_node:
      distribution: {name: pert_integer, min: 1, mode: 2, max: 3}
    cost-per-kw-per-km: 20
    cost-per-kw: 5
    loss-per-100km: 0.01
  h2:
    node_group: island
fuels:
  natgas: {price: 10}
profiles:
  wind: {constant: 0.4}
  demand_elec: {constant: -0.8}
storages:
  elec:
    battery:
      storage: {invest_cost: 300, unit_size_energy: 50, lifetime: 15, discount_rate: 0.07}
      connection: {invest_cost: 20, efficiency: 0.93, lifetime: 30, discount_rate: 0.06}
      fix_storage_to_connection_ratio: 4
technologies:
  natgas:
    elec:
      open_cycle:
        conversion_method: min_load_efficiency
        efficiency: 0.35
        efficiency_at_min_load: 0.3
        min_load: 0.4
        invest_cost: 700
        invest_method: invest_total
        startup_method: linear
        startup_cost: 50
        lifetime: 25
        discount_rate: 0.08
  wind:
    elec:
      wind_pp: {conversion_method: constant_efficiency, efficiency: 1.0, invest_cost: 800}
  elec:
    h2:
      electrolyser: {conversion_method: constant_efficiency, efficiency: 0.7, invest_cost: 500}
"""


def test_model_builder_writes_only_current_names(
    tmp_path: Path, current_definitions: frozenset[tuple[str, str]],
) -> None:
    """Every parameter of the spec's model is a definition of the current schema, and the lifetimes the spec gives
    (technology 25, storage 15, storage connection 30; the grid connections' fixed 40) arrive in a fresh current
    database as ``lifetime_technical``."""
    from flextool.model_builder.build_model import build_model

    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(_BUILDER_SPEC, encoding="utf-8")
    db_path = tmp_path / "built.sqlite"
    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(db_path))
    result = build_model(yaml_path, db_url=f"sqlite:///{db_path}", seed=3)

    written = {(pv[0], pv[2]) for pv in result["parameter_values"]}
    assert not unknown_names(written, current_definitions)
    with open_database_mapping(f"sqlite:///{db_path}") as db:
        lifetimes = {(pv["entity_class_name"], pv["entity_byname"][0]): pv["parsed_value"]
                     for pv in db.get_items("parameter_value", parameter_definition_name="lifetime_technical")}
    by_kind = {(cls, name.split("_")[0]): value for (cls, name), value in lifetimes.items()}
    assert by_kind == {("unit", "open"): 25, ("unit", "wind"): 20, ("unit", "electrolyser"): 20,
                       ("storage", "battery"): 15, ("connection", "battery"): 30, ("connection", "conn"): 40}


def test_model_builder_stops_on_a_name_the_database_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A value under a pre-v81 name is refused by a current database: the build stops instead of committing a
    model without it."""
    from flextool.model_builder.build_model import ModelBuilder, build_model

    built = ModelBuilder.build

    def with_old_name(self):
        result = built(self)
        unit = next(e[1] for e in result["entities"] if e[0] == "unit")
        result["parameter_values"].append(["unit", unit, "lifetime", 25, self.alternative])
        return result

    monkeypatch.setattr(ModelBuilder, "build", with_old_name)
    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(_BUILDER_SPEC, encoding="utf-8")
    db_path = tmp_path / "built.sqlite"
    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(db_path))
    with pytest.raises(RuntimeError, match="1 errors"):
        build_model(yaml_path, db_url=f"sqlite:///{db_path}", seed=3)
    with open_database_mapping(f"sqlite:///{db_path}") as db:
        assert not db.get_items("parameter_value")


def test_matpower_writes_only_current_names(
    tmp_path: Path, current_definitions: frozenset[tuple[str, str]],
) -> None:
    """case14 converted into a current database: every value is under a current definition, the model's discount
    rate under ``social_discount_rate`` (0, as the converter writes it) and none under a pre-v82 name."""
    from flextool.process_inputs.read_matpower import create_flextool_db_from_matpower, read_matpower

    url = create_flextool_db_from_matpower(read_matpower(str(_CASE14)), str(tmp_path / "case14.sqlite"))
    with open_database_mapping(url) as db:
        values = db.get_items("parameter_value")
        written = {(pv["entity_class_name"], pv["parameter_definition_name"]) for pv in values}
        model = {pv["parameter_definition_name"]: pv["parsed_value"] for pv in values
                 if pv["entity_class_name"] == "model"}
    assert not unknown_names(written, current_definitions)
    assert model["social_discount_rate"] == 0.0
    assert "inflation_rate" not in model

