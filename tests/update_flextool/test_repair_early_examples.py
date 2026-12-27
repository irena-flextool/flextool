"""The example databases of v3.41.0 - v4.1.1 migrate to the schema's lists, list bindings and defaults
(``db_migration/_repair_early_examples.py``).

Seeds (``data/early_examples``): the definitions-only cuts (no entities, values or metadata) of
``flextool/schemas/canonical_databases/templates_examples.json`` at v3.45.0 and v4.0.0 and of ``howto_demand.json``
at v4.1.1, written with ``git show <tag>:<path>`` and the data sections dropped.  Read from the seeds: v3.45.0 has
``transfer_methods_group`` with the one member ``unidirectional`` and ``group.transfer_method`` without a list;
v4.0.0 has the same list gap, no ``none`` in ``profile_methods`` / ``ramp_methods`` and empty method defaults;
v4.1.1 ``howto_demand`` has ``is_non_synchronous`` on unit outputs without a list (v87 removes the input one).
Expected: the entries of the repair's tables as ``spinedb_schema.json`` ships them.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from spinedb_api import from_database, to_database

from flextool._resources import package_data_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration._repair_early_examples import DEFAULTS, LISTS, MEMBERS
from flextool.update_flextool.db_migration.common import scenario_alternatives, winning_value

from tests.update_flextool._rerun import diff, migrate, quiet, restamp_file, snapshot, url_of, version_of

#: The nightly tier: the example files of FlexTool 3.45 to 4.1.1 have no test on a pull request.
pytestmark = pytest.mark.nightly_heavy

SEEDS = Path(__file__).parent / "data" / "early_examples"
SEED_NAMES = ("v3_45_0_templates_examples", "v4_0_0_templates_examples", "v4_1_1_howto_demand")


def _schema():
    with open(package_data_path("schemas/spinedb_schema.json"), encoding="utf-8") as f:
        schema = json.load(f)
    members: dict[str, set] = {}
    for name, value in schema["parameter_value_lists"]:
        members.setdefault(name, set()).add(value)
    definitions = {(row[0], row[1]): (row[3], row[2]) for row in schema["parameter_definitions"]}
    return members, definitions


def _build(tmp_path: Path, name: str) -> Path:
    from flextool.update_flextool.initialize_database import initialize_database

    target = tmp_path / f"{name}.sqlite"
    quiet(initialize_database, str(SEEDS / f"{name}.json"), str(target))
    return target


def _state(path: Path):
    """``(list members, {(class, definition): (list, default)})`` of the repaired entries in *path*."""
    with open_database_mapping(url_of(path)) as db:
        members = {name: {lv["parsed_value"] for lv in db.find_list_values(parameter_value_list_name=name)}
                   for name in {*MEMBERS, *LISTS.values()}}
        definitions = {}
        for cls, name in {*LISTS, *DEFAULTS}:
            pdef = db.get_item("parameter_definition", entity_class_name=cls, name=name)
            definitions[(cls, name)] = ((pdef["parameter_value_list_name"],
                                         from_database(pdef["default_value"], pdef["default_type"]))
                                        if pdef else None)
    return members, definitions


@pytest.mark.parametrize("name", SEED_NAMES)
def test_migrated_early_example_matches_schema_and_rerun_changes_nothing(tmp_path, name):
    seed = _build(tmp_path, name)
    before = _state(seed)
    migrate(seed)
    assert version_of(seed) == FLEXTOOL_DB_VERSION
    members, definitions = _state(seed)
    schema_members, schema_definitions = _schema()
    for list_name in members:
        assert members[list_name] == schema_members[list_name], list_name
    for key, got in definitions.items():
        assert got == schema_definitions[key], key
    # The seed had at least one of the gaps (else the test proves nothing for it).
    assert before != (members, definitions)

    rerun = shutil.copyfile(seed, tmp_path / "rerun.sqlite")
    restamp_file(rerun, FLEXTOOL_DB_VERSION - 1)
    migrate(rerun)
    assert diff(snapshot(seed), snapshot(rerun)) == []


@pytest.mark.parametrize(("value", "bound"), [("unidirectional", "transfer_methods_group"),
                                              (None, "transfer_methods_group"), ("not_a_method", None)])
def test_list_attached_only_when_every_value_is_a_member(tmp_path, value, bound):
    """A stored member value or null is written back unchanged around the rebind; a value outside the list keeps the
    definition without it (the members are added all the same)."""
    seed = _build(tmp_path, "v3_45_0_templates_examples")
    with open_database_mapping(url_of(seed)) as db:
        db.add_entity(entity_class_name="group", name="grid")
        alternative = db.get_items("alternative")[0]["name"]
        val, typ = to_database(value)
        db.add_parameter_value(entity_class_name="group", entity_byname=("grid",),
                               parameter_definition_name="transfer_method", alternative_name=alternative,
                               value=val, type=typ)
        db.commit_session("a group transfer_method value")
    migrate(seed)
    members, definitions = _state(seed)
    assert members["transfer_methods_group"] == _schema()[0]["transfer_methods_group"]
    assert definitions[("group", "transfer_method")] == (bound, "use_connection_transfer_methods")
    with open_database_mapping(url_of(seed)) as db:
        values = [(pv["entity_byname"], pv["alternative_name"], pv["parsed_value"]) for pv in db.find_parameter_values(
            entity_class_name="group", parameter_definition_name="transfer_method")]
    assert values == [(("grid",), alternative, value)]


@pytest.mark.parametrize("name", SEED_NAMES)
def test_a_profile_link_without_a_method_still_limits_nothing(tmp_path, name):
    """The seeds have no default for ``unit__node__profile.profile_method``, and FlexTool 4.0 to 4.7 took that as *none*
    (4.1.1 and 4.7.3 run on the run-of-river example: no profile row, the cost of an explicit *none*).  The upgrade gives
    the default *upper_limit*, so a link that a scenario reads without a method gets *none*: ``p`` has no value, ``q``
    has *upper_limit* in ``hi``, which S1 does not have."""
    seed = _build(tmp_path, name)
    with open_database_mapping(url_of(seed)) as db:
        for alternative in ("x", "hi"):
            db.add_update_item("alternative", name=alternative)
        for scenario, alternatives in (("S1", ["x"]), ("S2", ["x", "hi"])):
            db.add_scenario(name=scenario)
            for rank, alternative in enumerate(alternatives, start=1):
                db.add_scenario_alternative(scenario_name=scenario, alternative_name=alternative, rank=rank)
        for cls, entity in (("unit", "u"), ("node", "n"), ("profile", "p"), ("profile", "q")):
            db.add_entity(entity_class_name=cls, name=entity)
            db.add_entity_alternative(entity_class_name=cls, entity_byname=(entity,), alternative_name="x", active=True)
        for profile in ("p", "q"):
            db.add_entity(entity_class_name="unit__node__profile", entity_byname=("u", "n", profile))
        val, typ = to_database("upper_limit")
        db.add_parameter_value(entity_class_name="unit__node__profile", entity_byname=("u", "n", "q"),
                               parameter_definition_name="profile_method", alternative_name="hi", value=val, type=typ)
        db.commit_session("profile links")
    migrate(seed)
    with open_database_mapping(url_of(seed)) as db:
        held: dict[str, dict] = {"p": {}, "q": {}}
        for pv in db.find_parameter_values(entity_class_name="unit__node__profile",
                                           parameter_definition_name="profile_method"):
            held[pv["entity_byname"][2]][pv["alternative_name"]] = pv["parsed_value"]
        scenarios = scenario_alternatives(db)
    read = {(s, profile): winning_value(alts, held[profile], "the default") for s, alts in scenarios.items()
            if s in ("S1", "S2") for profile in held}
    assert read == {("S1", "p"): "none", ("S2", "p"): "none", ("S1", "q"): "none", ("S2", "q"): "upper_limit"}
