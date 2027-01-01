"""v82 adds ``life_extension_cost`` and ``life_extension_years`` on unit, connection and node.

The definitions are appended to the unreleased v82 (definitions only, no value move): a database migrated from 81
gets them from the step, each definition a constant or a period map, group ``investment``, no default, with the
shipped description; a rerun commits nothing.

The step is checked where it ends (``up_to=82``); the shipped schema is at the current version, where the node
definitions are ``storage`` ones (``tests.db_utils.name_at_v85``, a text as the steps from 85 on write it:
``tests.db_utils.as_written_now``).

Databases: v75b (``_rerun.build_v75b``: the v2 template migrated to 75 plus the v75 seed data), migrated
(never a checked-in ``.sqlite``).
"""
from __future__ import annotations

import json

import pytest
from spinedb_api import to_database
from spinedb_api.exception import NothingToCommit

from flextool._resources import package_data_path
from flextool.update_flextool.db_migration import v82
from flextool.update_flextool.db_migration import migrate_database

from tests.db_utils import as_written_now, name_at_v85

from tests.update_flextool._rerun import v75b_url
from tests.update_flextool._rerun import patch_migration
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.extensions import import_sections

#: The nightly tier: an old step, which a released FlexTool has run.  On a pull request test_scenario_ranked_steps
#: follows its stored values to the current version and test_migrate_from_oldest_template compares the schema.
pytestmark = pytest.mark.nightly_heavy

NAMES = ("life_extension_cost", "life_extension_years")
CLASSES = ("unit", "connection", "node")
#: The six definitions and their capacity unit (the description's first bracket).
SIX = {(cls, name): unit for cls, per in (("unit", "kW"), ("connection", "kW"), ("node", "kWh"))
       for name, unit in ((NAMES[0], f"[CUR/{per}]"), (NAMES[1], "[years]"))}


def _defs(db) -> dict:
    return {(d["entity_class_name"], d["name"]): (d["description"] or "", tuple(d["parameter_type_list"] or ()),
                                                  d["parameter_group_name"], d["parameter_value_list_name"],
                                                  None if d["default_value"] is None else bytes(d["default_value"]),
                                                  d["default_type"])
            for d in db.get_items("parameter_definition")}


def _state(url: str) -> dict:
    with open_database_mapping(url) as db:
        return {"defs": _defs(db),
                "values": {(v["entity_class_name"], tuple(v["entity_byname"]), v["parameter_definition_name"],
                            v["alternative_name"]): (bytes(v["value"]), v["type"])
                           for v in db.get_items("parameter_value")},
                "groups": {g["name"]: (g["color"], g["priority"]) for g in db.get_items("parameter_group")}}


def _shipped() -> dict[tuple[str, str], tuple]:
    with open(package_data_path("schemas/spinedb_schema.json"), encoding="utf-8") as f:
        schema = import_sections(json.load(f))  # each description as a database with every extension has it
    types: dict[tuple[str, str], list] = {}
    for cls, name, typ, rank in schema["parameter_types"]:
        types.setdefault((cls, name), []).append((typ, rank))
    return {(r[0], r[1]): (r[4], tuple(sorted(types.get((r[0], r[1]), ()))), r[5], r[3], r[2])
            for r in schema["parameter_definitions"]}


def _seed(tmp_path_factory, tag: str, up_to: int) -> str:
    url = v75b_url(tmp_path_factory, tmp_path_factory.mktemp(tag) / "seed.sqlite")
    migrate_database(url, up_to=up_to)
    return url


@pytest.fixture(scope="module")
def migrated(tmp_path_factory) -> dict:
    """A database migrated from 81 to 82."""
    url = _seed(tmp_path_factory, "le_from81", 81)
    before = _state(url)
    migrate_database(url, up_to=82)
    return {"url": url, "before": before, "after": _state(url)}


def test_the_step_adds_the_six_definitions(migrated) -> None:
    before, after, shipped = migrated["before"]["defs"], migrated["after"]["defs"], _shipped()
    assert not [k for k in before if k in SIX]
    for key, unit in SIX.items():
        text, types, group, value_list, default, default_type = after[key]
        assert (types, group, value_list, default, default_type) == (("float", "1d_map"), "investment", None, None,
                                                                     None), key
        # The shipped schema is at the current version: a node definition is a storage one, its text as the steps
        # from 85 on write it.
        assert text.startswith(unit) and text == v82._v82_texts()[key], key
        assert shipped[name_at_v85(key)][0] == as_written_now(key, text), key
        assert shipped[name_at_v85(key)][1:] == ((("float", 0), ("map", 1)), "investment", None, None), key


def test_descriptions_say_what_an_extension_does() -> None:
    """The final descriptions: both or neither, a one-off cost at the start, at most what is in service, the
    salvage value given up and received at the extended end of life, financed at discount_rate, retirable, never
    extended again, capacity and not investment in the limits, the period the extension starts in."""
    for cls in CLASSES:
        cost = v82._v82_texts()[(cls, "life_extension_cost")]
        years = v82._v82_texts()[(cls, "life_extension_years")]
        for phrase in ("paid when the extension starts", "at most all of it", "no invest_method is needed",
                       "net_salvage_value the capacity would have received at its end of life (given up",
                       "net_salvage_value received at the extended end of life", "financed at discount_rate",
                       "Not with reinvest_automatic", "never extended again",
                       "can be retired when invest_method allows retirement", "not as investment",
                       "Give both life_extension_cost and life_extension_years, or neither",
                       "the value of the period the extension starts in"):
            assert phrase in cost, (cls, phrase)
        for phrase in ("rounded by end_of_life_method", "Must be above 0", "or neither",
                       "the value of the period the extension starts in"):
            assert phrase in years, (cls, phrase)


def _no_commit(db, step, monkeypatch) -> None:
    commits: list[str] = []

    def commit_must_be_empty(db_, message) -> None:
        with pytest.raises(NothingToCommit):
            db_.commit_session(message)
        commits.append(message)

    patch_migration(monkeypatch, "_commit_step", commit_must_be_empty)
    step(db)
    if step is v82._migrate_v82_schema_batch:
        assert len(commits) == 1, commits
    else:
        assert commits == []
        with pytest.raises(NothingToCommit):
            db.commit_session("rerun")


@pytest.mark.parametrize("part", ["_v82_definitions_part", "_v82_descriptions", "_migrate_v82_schema_batch"])
def test_rerun_commits_nothing(migrated, part, monkeypatch) -> None:
    """The v82 parts rerun on the database from 81 at 82."""
    url = migrated["url"]
    before = _state(url)
    with open_database_mapping(url) as db:
        _no_commit(db, getattr(v82, part), monkeypatch)
    assert _state(url) == before


def test_a_class_the_database_lacks_gets_no_definition() -> None:
    """The part adds a definition only on a class the database has (a database at version 81 without ``node``)."""
    with open_database_mapping("sqlite://", create=True) as db:
        for cls in ("unit", "connection", "model"):
            db.add_entity_class(name=cls)
        version, version_type = to_database(81.0)
        db.add_parameter_definition(entity_class_name="model", name="version", default_value=version,
                                    default_type=version_type)
        v82._v82_definitions_part(db)
        names = {(d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition")}
    assert {k for k in SIX if k[0] != "node"} <= names
    assert not [k for k in names if k[0] == "node"]
