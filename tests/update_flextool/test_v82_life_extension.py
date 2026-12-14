"""v82 adds ``life_extension_cost`` and ``life_extension_years`` on unit, connection and node.

The definitions are appended to the unreleased v82 (definitions only, no value move): a database migrated from 81
gets them from the step; a database without them (made by an earlier build of v82) is completed by a refresh, and
nothing else of it changes.  Both end in the same state, each definition a constant or a period map, group
``investment``, no default, with the shipped description; a rerun commits nothing.

The step is checked where it ends (``up_to=82``).  The refresh that completes such a database is, since 85, the
4.7.0 refresh of a database stamped 84 (``head._refresh_v84_release``, before step 85): that database starts at 84
and is migrated to the current version, where the node definitions are ``storage`` ones
(``tests.db_utils.name_at_v85``, a text as the steps from 85 on write it: ``tests.db_utils.as_written_now``).

Databases: v75b (``_rerun.build_v75b``: the v2 template migrated to 75 plus the v75 seed data), migrated
(never a checked-in ``.sqlite``).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from spinedb_api.exception import NothingToCommit

from flextool._resources import package_data_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_migration import head as dm_head, runner, v82
from flextool.update_flextool.db_migration import migrate_database

from tests.db_utils import as_v85_writes, as_written_now, name_at_v85

from tests.update_flextool._rerun import v75b_url
from tests.update_flextool._rerun import patch_migration
from flextool.update_flextool.db_handle import open_database_mapping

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
        schema = json.load(f)
    types: dict[tuple[str, str], list] = {}
    for cls, name, typ, rank in schema["parameter_types"]:
        types.setdefault((cls, name), []).append((typ, rank))
    return {(r[0], r[1]): (r[4], tuple(sorted(types.get((r[0], r[1]), ()))), r[5], r[3], r[2])
            for r in schema["parameter_definitions"]}


def _seed(tmp_path_factory, tag: str, up_to: int) -> str:
    url = v75b_url(tmp_path_factory, tmp_path_factory.mktemp(tag) / "seed.sqlite")
    migrate_database(url, up_to=up_to)
    return url


def _copy(url: str, name: str) -> str:
    path = Path(url.removeprefix("sqlite:///"))
    shutil.copy2(path, path.with_name(name))
    return f"sqlite:///{path.with_name(name).as_posix()}"


@pytest.fixture(scope="module")
def migrated(tmp_path_factory) -> dict:
    """A database migrated from 81 to 82 (and a copy of it migrated on to the current version), and one stamped 84
    from which the six definitions were removed (the state an earlier build of v82 left), migrated to the current
    version (and a copy of it after the 4.7.0 refresh alone, still at 84); the same database at 84 with the six,
    migrated to the current version, is what the refresh must reach."""
    url = _seed(tmp_path_factory, "le_from81", 81)
    before = _state(url)
    migrate_database(url, up_to=82)
    current = _copy(url, "current.sqlite")
    migrate_database(current)
    head = _seed(tmp_path_factory, "le_at84", 84)
    complete = _copy(head, "complete.sqlite")
    migrate_database(complete)
    with open_database_mapping(head) as db:
        for (cls, name) in SIX:
            db.remove_item("parameter_definition",
                           db.get_item("parameter_definition", entity_class_name=cls, name=name)["id"])
        db.commit_session("an earlier build of v82: no life extension")
    without = _state(head)
    path = Path(head.removeprefix("sqlite:///"))
    # At the current version a missing definition was flagged by head._head_schema_missing_ro (the definitions of the
    # current release's step); at 84 the walk to the current version runs, so runner._current_version_ro, which that
    # probe fed, is None.
    flagged = runner._current_version_ro(path, None) is None
    head84 = _copy(head, "refreshed_at84.sqlite")
    with open_database_mapping(head84) as db:
        dm_head._refresh_v84_release(db)
        db.commit_session("the 4.7.0 refresh")
    migrate_database(head)
    return {"url": url, "before": before, "after": _state(url), "current": current, "head": head,
            "head84": head84, "without": without, "flagged": flagged, "refreshed": _state(head),
            "complete": _state(complete), "path": path}


def _at_current(defs: dict) -> dict:
    """The six definitions of *defs* (a database at 82) under their names at the current version, each description
    as the steps from 85 on write it (moved by v85, laid out by v87)."""
    return {name_at_v85(k): (as_written_now(k, defs[k][0]), *defs[k][1:]) for k in SIX}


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
    # Both ends of the migration agree: from 81, and at 84 completed by the refresh (compared at the current version,
    # where the database from 81 has the six as at 82 and the rest of it is a different database).
    assert _at_current(after) == {k: migrated["refreshed"]["defs"][k] for k in _at_current(after)}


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


def test_a_database_without_them_is_flagged_and_completed(migrated) -> None:
    """The refresh adds exactly the six, with their shipped fields; every other definition, value and group of the
    database stays as it was.  Since the database is migrated on from 84 (v85 rewrites much of it), "as it was" is:
    equal to the same database at 84 with the six, migrated to the current version; and the six are what the
    database without them lacked."""
    assert migrated["flagged"]
    without, refreshed, complete = migrated["without"], migrated["refreshed"], migrated["complete"]
    assert not [k for k in without["defs"] if k in SIX]
    assert refreshed == complete
    assert {k: refreshed["defs"][k] for k in _at_current(migrated["after"]["defs"])} == _at_current(
        migrated["after"]["defs"])
    assert not dm_head._head_schema_missing_ro(migrated["path"])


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


@pytest.mark.parametrize("part", ["_v82_definitions_part", "_v82_descriptions", "_migrate_v82_schema_batch",
                                  "_refresh_head_schema"])
@pytest.mark.parametrize("which", ["url", "head"])
def test_rerun_commits_nothing(migrated, part, which, monkeypatch) -> None:
    """The v82 parts rerun where v82 ran last: the database from 81 at 82, the one from 84 after the 4.7.0 refresh
    (still at 84).  The head refresh, about the current version, reruns on each migrated to it."""
    if part == "_refresh_head_schema":
        url = migrated["current" if which == "url" else "head"]
    else:
        url = migrated["url" if which == "url" else "head84"]
    before = _state(url)
    with open_database_mapping(url) as db:
        _no_commit(db, getattr(dm_head if part == "_refresh_head_schema" else v82, part), monkeypatch)
    assert _state(url) == before


def test_a_class_the_database_lacks_gets_no_definition() -> None:
    """The part adds a definition only on a class the database has (a database without ``node``)."""
    with open_database_mapping("sqlite://", create=True) as db:
        for cls in ("unit", "connection", "model"):
            db.add_item("entity_class", name=cls)
        v82._v82_definitions_part(db)
        names = {(d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition")}
    assert {k for k in SIX if k[0] != "node"} <= names
    assert not [k for k in names if k[0] == "node"]


@pytest.mark.parametrize("edited", [False, True])
def test_head_refresh_replaces_the_superseded_extension_text(tmp_path_factory, edited) -> None:
    """A database made by a development build that offered a life extension also under reinvest_automatic has that
    build's life_extension_cost description, stamped 84: on its way to the current version it gets the current one
    (no extension of reinvest_automatic capacity; node's on ``storage``, as v85 writes it); a description the user
    edited is kept.  At the current version it is not stale."""
    url = _seed(tmp_path_factory, f"le_dev_text_{edited}", 84)
    old = {cls: v82._v82_superseded()[(cls, "life_extension_cost")][1] + (" My note." if edited else "")
           for cls in CLASSES}
    with open_database_mapping(url) as db:
        for cls, text in old.items():
            pdef = db.get_item("parameter_definition", entity_class_name=cls, name="life_extension_cost")
            db.update_parameter_definition(id=pdef["id"], description=text)
        db.commit_session("a development build's life extension text")
    path = Path(url.removeprefix("sqlite:///"))
    # At the current version the superseded text made the database stale (head._head_defaults_stale_ro, the texts of
    # the current release); at 84, edited or not, the walk to the current version runs (the refresh tells an edited
    # text apart, below), so runner._current_version_ro, which the staleness probe fed, is None.
    assert runner._current_version_ro(path, None) is None
    migrate_database(url)
    with open_database_mapping(url) as db:
        for cls in CLASSES:
            key = name_at_v85((cls, "life_extension_cost"))
            got = db.get_item("parameter_definition", entity_class_name=key[0], name=key[1])["description"]
            want = as_v85_writes((cls, "life_extension_cost"), old[cls]) if edited else _shipped()[key][0]
            assert got == want, cls
            # The shipped text excludes reinvest_automatic (in the short description layout for storage and unit).
            rule = ("It does **not work** with `lifetime_method` `reinvest_automatic`." if key[0] in ("storage", "unit")
                    else "Not with reinvest_automatic")
            assert edited or rule in got
    assert not dm_head._head_defaults_stale_ro(path)
    assert runner._current_version_ro(path, None) == FLEXTOOL_DB_VERSION
