"""Data version 90: the defaults of an upgraded database end at FlexTool's, and every scenario reads what it read.

The database is the shipped schema stamped 89, with the five defaults that version 90 changes set back to those of
FlexTool 4.8.1 (``profile_method`` *none*, no ``max_share``).

Scenarios, lowest rank first: S1 = [x], S2 = [x, hi], S3 = [lo, x].  What the links hold, and what the step writes
(*old* = what a run read for a link without a value):

====================  =====================================================================================
``unset``             no value                    -> old in x: every scenario has it
``above``             hi                          -> S1 and S3 read none: old in x; S2 still reads hi
``own``               x                           -> every scenario reads it: nothing
``below``             lo                          -> S1 and S2 read none and share x, but x hides lo in S3: the floor
``cancelled``         x, and a null in hi         -> S2 read none: old in place of the null
====================  =====================================================================================

*old* is the database's own default for ``profile_method`` (*none* without one), and 0 for ``max_share`` whatever the
default: a run never read it.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil

import pytest
from spinedb_api import to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.common import NO_SCENARIO
from flextool.update_flextool.db_migration.v90 import (
    V90_CHANGED_DEFAULTS,
    V90_FLOOR,
    V90_METHOD_DEFAULTS,
    default_home,
)
from flextool.update_flextool.shipped_defaults import default_differences, normal_default, shipped_method_defaults

from tests.db_utils import stored_values
from tests.update_flextool._rerun import at_version, copy_db, diff, migrate, restamp, snapshot, url_of
from tests.update_flextool._value_list_cases import add_commit, clear_defaults, write_items

PROFILE = ("connection__profile", "profile_method")
SHARE = ("reserve__upDown__unit__node", "max_share")
FORMER = {PROFILE: "none", ("storage__profile", "profile_method"): "none", SHARE: None,
          ("reserve__upDown__connection__node", "max_share"): None, ("reserve__upDown__storage", "max_share"): None}
SCENARIOS = {"S1": ["x"], "S2": ["x", "hi"], "S3": ["lo", "x"]}
HELD = {"unset": (), "above": ("hi",), "own": ("x",), "below": ("lo",), "cancelled": ("x", "hi")}


def _set_default(db, cls: str, name: str, value) -> None:
    raw, kind = to_database(value) if value is not None else (None, None)
    db.update_parameter_definition(id=db.get_item("parameter_definition", entity_class_name=cls, name=name)["id"],
                                   default_value=raw, default_type=kind)


@contextlib.contextmanager
def _at_89(schema_db_url, path, defaults=None):
    """The database at *path*, open for more data; stamped and committed at the end.  *defaults* over :data:`FORMER`."""
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), path)
    with open_database_mapping(url_of(path)) as db:
        for (cls, name), value in {**FORMER, **(defaults or {})}.items():
            _set_default(db, cls, name, value)
        yield db
        restamp(db, 89)
        db.commit_session("a database of FlexTool 4.8.1")


def _upgrade(path) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        migrate_database(url_of(path), backup=False)
    return out.getvalue()


def _differences(path) -> list[tuple]:
    with open_database_mapping(url_of(path)) as db:
        return [tuple(d) for d in default_differences(db)]


def _scenarios(db, scenarios: dict) -> None:
    for name in dict.fromkeys(a for alts in scenarios.values() for a in alts):
        db.add_update_item("alternative", name=name)
    for scenario, alternatives in scenarios.items():
        db.add_scenario(name=scenario)
        for rank, name in enumerate(alternatives, start=1):
            db.add_scenario_alternative(scenario_name=scenario, alternative_name=name, rank=rank)


def _links(db, key: tuple[str, str], value) -> None:
    """The links of :data:`HELD` with *value* where they hold one; ``cancelled`` has a null in ``hi``."""
    cls, name = key
    if cls == PROFILE[0]:
        db.add_entity(entity_class_name="connection", name="c")
        others = [("c",), ()]
        varying = "profile"
    else:
        for part, entity in (("reserve", "r"), ("node", "n")):
            db.add_entity(entity_class_name=part, name=entity)
        db.add_update_item("entity", entity_class_name="upDown", name="up")
        others = [("r", "up"), ("n",)]
        varying = "unit"
    for link, alternatives in HELD.items():
        db.add_entity(entity_class_name=varying, name=link)
        byname = (*others[0], link, *others[1])
        db.add_entity(entity_class_name=cls, entity_byname=byname)
        for alternative in alternatives:
            raw, kind = to_database(None if (link, alternative) == ("cancelled", "hi") else value)
            db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                                   alternative_name=alternative, value=raw, type=kind)


def _values(path, key: tuple[str, str]) -> dict[tuple[str, str], object]:
    at = 1 if key == PROFILE else 2
    with open_database_mapping(url_of(path)) as db:
        return {(pv["entity_byname"][at], pv["alternative_name"]): pv["parsed_value"]
                for pv in db.find_parameter_values(entity_class_name=key[0], parameter_definition_name=key[1])}


@pytest.mark.parametrize(("key", "default", "value", "old"), [
    (PROFILE, "none", "fixed", "none"),
    (PROFILE, "lower_limit", "fixed", "lower_limit"),
    (PROFILE, None, "fixed", "none"),
    (SHARE, None, 0.3, 0.0),
    (SHARE, 0.5, 0.3, 0.0),
    (SHARE, 1.0, 0.3, 0.0),
], ids=["none", "users_default", "emptied", "no_share", "users_share", "users_share_1"])
def test_every_scenario_reads_what_it_read(schema_db_url, tmp_path, key, default, value, old) -> None:
    path = tmp_path / "links.sqlite"
    with _at_89(schema_db_url, path, {key: default}) as db:
        _scenarios(db, SCENARIOS)
        _links(db, key, value)
    text = _upgrade(path)
    assert _values(path, key) == {
        ("unset", "x"): old, ("above", "hi"): value, ("above", "x"): old, ("own", "x"): value, ("below", "lo"): value,
        ("below", V90_FLOOR): old, ("cancelled", "x"): value, ("cancelled", "hi"): old}
    with open_database_mapping(url_of(path)) as db:
        ranked = {}
        for row in sorted(db.find_scenario_alternatives(), key=lambda r: r["rank"]):
            ranked.setdefault(row["scenario_name"], []).append(row["alternative_name"])
    assert ranked == {s: [V90_FLOOR, *alts] for s, alts in SCENARIOS.items()}
    assert _differences(path) == []
    assert f"{old} written where a scenario relied on the old one" in text


def test_a_default_that_is_already_the_new_one_writes_nothing(schema_db_url, tmp_path) -> None:
    path = tmp_path / "links.sqlite"
    with _at_89(schema_db_url, path, {PROFILE: "upper_limit"}) as db:
        _scenarios(db, SCENARIOS)
        _links(db, PROFILE, "fixed")
    before = stored_values(url_of(path))
    _upgrade(path)
    assert stored_values(url_of(path)) == before


@pytest.mark.parametrize(("held", "scenarios", "home"), [
    ((), {NO_SCENARIO: ["Base", "b"]}, "Base"),               # a database without scenarios
    (("b",), {NO_SCENARIO: ["Base", "b"]}, None),
    ((), {"S1": ["a"], "S2": ["b"]}, V90_FLOOR),              # no alternative that both have
    (("a",), {"S1": ["a", "b"], "S2": ["b", "a"], "S3": ["b"]}, V90_FLOOR),  # b would hide a in S1
    (("a",), {"S1": ["b", "a"], "S2": ["b"]}, "b"),
    (("other",), {"S1": ["a", "b"]}, "a"),                    # the value is in no scenario
])
def test_default_home(held, scenarios, home) -> None:
    assert default_home(held, scenarios) == home


def test_emptied_method_defaults_are_put_back(schema_db_url, tmp_path) -> None:
    """Every method default emptied, one unit and one unit profile link that rely on them: nothing is written on the
    unit.  The unit profile link gets *none*: without a default a run did not apply its profile."""
    path = tmp_path / "emptied.sqlite"
    with _at_89(schema_db_url, path, dict.fromkeys(shipped_method_defaults())) as db:
        _scenarios(db, {"S1": ["x"]})
        for cls, name in (("unit", "u"), ("node", "n"), ("profile", "p")):
            db.add_entity(entity_class_name=cls, name=name)
        db.add_entity(entity_class_name="unit__node__profile", entity_byname=("u", "n", "p"))
    assert len(_differences(path)) == 58 + 3  # and the three max_share
    text = _upgrade(path)
    assert _differences(path) == []
    with open_database_mapping(url_of(path)) as db:
        assert [(pv["entity_byname"], pv["parameter_definition_name"], pv["alternative_name"], pv["parsed_value"])
                for pv in db.find_parameter_values()] == [(("u", "n", "p"), "profile_method", "x", "none")]
    assert "v90: 55 empty method default(s) put back" in text


def test_another_default_the_user_changed_stays(schema_db_url, tmp_path) -> None:
    changed = {("unit", "efficiency"): 0.9, ("unit__node__profile", "profile_method"): "none",
               ("unit", "startup_method"): "linear"}
    path = tmp_path / "changed.sqlite"
    with _at_89(schema_db_url, path, changed):
        pass
    _upgrade(path)
    assert _differences(path) == [("unit", "efficiency", 0.9, 1.0), ("unit", "startup_method", "linear", "no_startup"),
                                  ("unit__node__profile", "profile_method", "none", "upper_limit")]


@pytest.mark.parametrize("fingerprint", [True, False])
def test_the_storages_whose_start_became_free_are_named(schema_db_url, tmp_path, fingerprint) -> None:
    """``storage_start_end_method`` lost its default, *fix_start*, before the version 77 upgrade.  A got its start before
    that upgrade: named.  B got it later, and C has a method of its own: not named.  Nothing is written."""
    path = tmp_path / "starts.sqlite"
    step = "Added cumulative investments and parameter value types" if fingerprint else "Another commit"
    start, method = "storage_state_start", "storage_start_end_method"

    def put(db, storage: str, *values) -> None:
        db.add_entity(entity_class_name="storage", name=storage)
        db.add_entity_alternative(entity_class_name="storage", entity_byname=(storage,), alternative_name="x",
                                  active=True)
        for name, value in values:
            raw, kind = to_database(value)
            db.add_parameter_value(entity_class_name="storage", entity_byname=(storage,), alternative_name="x",
                                   parameter_definition_name=name, value=raw, type=kind)

    with _at_89(schema_db_url, path, {("storage", method): None}) as db:
        _scenarios(db, {"S1": ["x"]})
        put(db, "A", (start, 0.5))
        put(db, "C", (start, 0.5), (method, "fix_nothing"))
        db.commit_session(step)
        db.add_entity(entity_class_name="node", name="n")
        db.commit_session("v77: the storage start rules")
        put(db, "B", (start, 0.3))
    before = stored_values(url_of(path))
    text = _upgrade(path)
    assert ("  storage A [x] (scenario S1)" in text.splitlines()) == fingerprint
    assert "storage B" not in text and "storage C" not in text
    assert stored_values(url_of(path)) == before and _differences(path) == []


@pytest.mark.nightly_heavy
def test_a_start_moved_from_a_node_is_judged_by_when_the_user_set_it(tmp_path_factory, tmp_path) -> None:
    """A database that went through the upgrades with a lost default: node A has a start value at data version 76, B gets
    one at 84, and the upgrade to 85 copies both to storages in one commit.  Only A was there before the version 77
    upgrade, so only A is named."""
    path = copy_db(at_version(tmp_path_factory, 76), tmp_path / "lineage.sqlite")

    def lost(*values, scenarios=None) -> None:
        clear_defaults(path, ["node.storage_start_end_method"], None)
        write_items(path, values, scenarios)

    add_commit(path, "Added cumulative investments and parameter value types", "2024-08-28")
    lost(("node", "A", "node_type", "base", "storage"), ("node", "A", "storage_state_start", "base", 0.5),
         scenarios={"s1": ["base"]})
    migrate(path, up_to=84)
    lost(("node", "B", "node_type", "base", "storage"), ("node", "B", "storage_state_start", "base", 0.3))
    text = _upgrade(path)
    assert "  storage A [base] (scenario s1)" in text.splitlines() and "storage B" not in text


def test_the_step_run_again_changes_nothing(schema_db_url, tmp_path) -> None:
    from flextool.update_flextool.db_migration.v90 import _migrate_v90_schema_batch

    path = tmp_path / "again.sqlite"
    with _at_89(schema_db_url, path) as db:
        _scenarios(db, SCENARIOS)
        _links(db, SHARE, 0.3)
    _upgrade(path)
    with open_database_mapping(url_of(path)) as db:  # a link of version 90 without a value: its default is 1
        db.add_entity(entity_class_name="unit", name="new")
        db.add_entity(entity_class_name=SHARE[0], entity_byname=("r", "up", "new", "n"))
        db.commit_session("a new link")
    first = snapshot(path)
    with open_database_mapping(url_of(path)) as db:
        _migrate_v90_schema_batch(db)
    assert diff(first, snapshot(path)) == []


def test_the_tables_are_the_shipped_method_defaults() -> None:
    table = {(cls, name): member for cls, methods in V90_METHOD_DEFAULTS.items() for name, member in methods.items()}
    table.update({key: change.new for key, change in V90_CHANGED_DEFAULTS.items() if key[1] == "profile_method"})
    assert table == shipped_method_defaults()


@pytest.mark.parametrize(("a", "b", "same"), [
    ((1,), (1.0,), True),
    ((float("inf"),), (float("inf"),), True),
    ((None,), (None,), True),
    ((None,), (0.0,), False),
    ((1.0,), ("1.0",), False),
    ((False,), ("no",), False),
    ((True,), (1.0,), False),
    (("yes",), ("yes",), True),
    ((object(), b'{"a": 1, "b": 2}', "map"), (object(), b'{"b": 2, "a": 1}', "map"), True),
    ((object(), b'{"data": "1h"}', "duration"), (object(), b'{"data": "1h"}', "map"), False),
])
def test_normal_default(a, b, same) -> None:
    assert (normal_default(*a) == normal_default(*b)) is same


def test_a_new_database_has_no_difference(schema_db_url) -> None:
    with open_database_mapping(schema_db_url) as db:
        assert default_differences(db) == []


def test_the_text_of_a_member_stored_for_its_reference_is_no_default(schema_db_url, tmp_path) -> None:
    """The form a Spine library of 2024 left (``list_default_repair``): the engine reads it as no default."""
    import sqlite3

    path = tmp_path / "text.sqlite"
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), path)
    with contextlib.closing(sqlite3.connect(path)) as con, con:
        con.execute("UPDATE parameter_definition SET default_value = ?, default_type = 'list_value_ref' WHERE name = "
                    "'conversion_method'", (json.dumps("constant_efficiency").encode(),))
    assert _differences(path) == [("unit", "conversion_method", None, "constant_efficiency")]
