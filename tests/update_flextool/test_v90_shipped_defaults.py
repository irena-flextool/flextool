"""Data version 90: the defaults of an upgraded database end at FlexTool's, and every scenario reads what it read.

The database is the shipped schema stamped 89, with the five defaults that version 90 changes set back to those of
FlexTool 4.8.1 (``profile_method`` *none*, no ``max_share``).

Scenarios, lowest rank first: S1 = [x], S2 = [x, hi], S3 = [lo, x].  What the links hold, and what the step writes
(*old* = what a run read for a link without a value):

====================  =====================================================================================
``unset``             no value                    -> old in x: every scenario has it
``above``             hi                          -> S1 and S3 read none: old in x; S2 still reads hi
``own``               x                           -> every scenario reads it: nothing
``below``             lo                          -> S1 and S2 read none; x would hide lo in S3, so S2 gets old in hi and
                                                     S1, which has only x, the floor (a new alternative, in S1 only)
``cancelled``         x, and a null in hi         -> S2 read none: old in place of the null
``switched_off``      hi, the link off in x       -> S1 and S3 do not have it: nothing
``nowhere``           no value, off everywhere    -> no scenario has it; old in x, for whoever switches it on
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
from flextool.update_flextool.db_migration.common import NO_SCENARIO, former_default_homes
from flextool.update_flextool.db_migration.v90 import (
    V90_CHANGED_DEFAULTS,
    V90_METHOD_DEFAULTS,
)
from flextool.update_flextool.shipped_defaults import default_differences, normal_default, shipped_method_defaults

from tests.db_utils import stored_values
from tests.update_flextool._rerun import at_version, copy_db, diff, migrate, restamp, snapshot, url_of
from tests.update_flextool._value_list_cases import add_commit, clear_defaults, write_items

PROFILE = ("connection__profile", "profile_method")
SHARE = ("reserve__upDown__unit__node", "max_share")
NESTED = ("storage", "storage_nested_method")
FORMER = {PROFILE: "none", ("storage__profile", "profile_method"): "none", SHARE: None,
          ("reserve__upDown__connection__node", "max_share"): None, ("reserve__upDown__storage", "max_share"): None}
#: The method parameters that version 91 adds with their default: a database of FlexTool 4.8.1 has none that could be empty.
ADDED_BY_91 = {("group", "n_1_monitored_lines"), ("connection", "circuits_fail_together"), ("connection", "capacity_integrality_method"),
               ("unit", "large_failure_method"), ("storage", "large_failure_method"), ("connection", "large_failure_method"),
               ("solve", "reduce_network_detail_method"), ("solve", "n_1_solve_method")}
SCENARIOS = {"S1": ["x"], "S2": ["x", "hi"], "S3": ["lo", "x"]}
FLOOR = "former_defaults_from_v90_migration"
HELD = {"unset": (), "above": ("hi",), "own": ("x",), "below": ("lo",), "cancelled": ("x", "hi"),
        "switched_off": ("hi",), "nowhere": ()}
#: ``{link: {alternative: active}}``: the links that a scenario does not have.
SWITCHED = {"switched_off": {"x": False, "hi": True}, "nowhere": {"x": False}}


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
    """The links of :data:`HELD` with *value* where they hold one; ``cancelled`` has a null in ``hi``.  The entities they
    join are in every scenario (active in x)."""
    def join(entity_class: str, name: str) -> None:
        db.add_update_item("entity", entity_class_name=entity_class, name=name)
        db.add_entity_alternative(entity_class_name=entity_class, entity_byname=(name,), alternative_name="x",
                                  active=True)

    cls, name = key
    if cls == PROFILE[0]:
        join("connection", "c")
        others = [("c",), ()]
        varying = "profile"
    else:
        for part, entity in (("reserve", "r"), ("upDown", "up"), ("node", "n")):
            join(part, entity)
        others = [("r", "up"), ("n",)]
        varying = "unit"
    for link, alternatives in HELD.items():
        join(varying, link)
        byname = (*others[0], link, *others[1])
        db.add_entity(entity_class_name=cls, entity_byname=byname)
        for alternative, active in SWITCHED.get(link, {}).items():
            db.add_entity_alternative(entity_class_name=cls, entity_byname=byname, alternative_name=alternative,
                                      active=active)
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
        ("below", "hi"): old, ("below", FLOOR): old, ("cancelled", "x"): value, ("cancelled", "hi"): old,
        ("switched_off", "hi"): value, ("nowhere", "x"): old}
    with open_database_mapping(url_of(path)) as db:
        ranked = {}
        for row in sorted(db.find_scenario_alternatives(), key=lambda r: r["rank"]):
            ranked.setdefault(row["scenario_name"], []).append(row["alternative_name"])
    assert ranked == {**SCENARIOS, "S1": [FLOOR, "x"]}
    assert _differences(path) == []
    assert f"{old} written where a scenario relied on the old one" in text


def test_a_scenario_that_an_earlier_default_put_the_new_alternative_in(schema_db_url, tmp_path) -> None:
    """The profile link leaves only S1 without a value (x hides lo in S3), so S1 gets the new alternative.  The reserve
    link then leaves S1 and S4: the new alternative, now one of S1's, serves S1, and S4 (y hides lo in S5) needs it
    too.  The link gets one value there, and S4 gets the alternative."""
    path = tmp_path / "links.sqlite"
    scenarios = {"S1": ["x"], "S3": ["lo", "x"], "S4": ["y"], "S5": ["lo", "y"]}
    with _at_89(schema_db_url, path) as db:
        _scenarios(db, scenarios)
        for cls, name in (("connection", "c"), ("profile", "p"), ("reserve", "r"), ("upDown", "up"), ("unit", "u"),
                          ("node", "n")):
            db.add_update_item("entity", entity_class_name=cls, name=name)
            for alternative in ("x", "lo", "y"):
                db.add_entity_alternative(entity_class_name=cls, entity_byname=(name,), alternative_name=alternative,
                                          active=True)
        for (cls, name), byname, values in ((PROFILE, ("c", "p"), {"lo": "fixed", "y": "fixed"}),
                                            (SHARE, ("r", "up", "u", "n"), {"lo": 0.3})):
            db.add_entity(entity_class_name=cls, entity_byname=byname)
            for alternative, value in values.items():
                raw, kind = to_database(value)
                db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                                       alternative_name=alternative, value=raw, type=kind)
    _upgrade(path)

    ranked: dict[str, list[str]] = {}
    with open_database_mapping(url_of(path)) as db:
        for row in sorted(db.find_scenario_alternatives(), key=lambda r: r["rank"]):
            ranked.setdefault(row["scenario_name"], []).append(row["alternative_name"])
    assert {s: alts[-len(scenarios[s]):] for s, alts in ranked.items()} == scenarios    # the user's stay on top

    def read(key: tuple[str, str], entity: str) -> dict[str, object]:
        """What each scenario reads: the value of its highest alternative that has one."""
        values = _values(path, key)
        return {s: next((values[entity, a] for a in reversed(alts) if (entity, a) in values), "nothing")
                for s, alts in ranked.items()}

    assert read(PROFILE, "p") == {"S1": "none", "S3": "fixed", "S4": "fixed", "S5": "fixed"}
    assert read(SHARE, "u") == {"S1": 0.0, "S3": 0.3, "S4": 0.0, "S5": 0.3}


@pytest.mark.parametrize("own", [False, True], ids=["renames", "a_parameter_of_the_users_own"])
def test_new_names_and_former_defaults_in_one_step(tmp_path_factory, tmp_path, own) -> None:
    """A real database of version 89 with values under old names and links that rely on the old defaults; scenarios S =
    [x], T = [x, hi].  The names change with their values (a null too), and the links get what a run read: *none*, and a
    ``max_share`` of 0 where hi has no 0.3.  *own*: the user has a parameter ``co2_max_cumulative``; the step then
    commits it under another name before the renames, and the links must still get their values."""
    path = copy_db(at_version(tmp_path_factory, 89), tmp_path / "both.sqlite")
    entities = [("group", ("g",)), ("connection", ("c",)), ("profile", ("p",)), ("reserve", ("r",)), ("upDown", ("up",)),
                ("unit", ("u",)), ("node", ("n",)), ("unit__outputNode", ("u", "n")), (PROFILE[0], ("c", "p")),
                (SHARE[0], ("r", "up", "u", "n"))]
    values = [("group", ("g",), "co2_method", "x", "period_total"), ("group", ("g",), "co2_max_total", "x", 500.0),
              ("group", ("g",), "co2_max_total", "hi", None),
              ("unit__outputNode", ("u", "n"), "capacity_min_coeff", "x", 0.5),
              (SHARE[0], ("r", "up", "u", "n"), SHARE[1], "hi", 0.3)]
    with open_database_mapping(url_of(path)) as db:
        _scenarios(db, {"S": ["x"], "T": ["x", "hi"]})
        for cls, byname in entities:
            db.add_update_item("entity", entity_class_name=cls, entity_byname=byname)
            if len(byname) == 1:
                db.add_entity_alternative(entity_class_name=cls, entity_byname=byname, alternative_name="x", active=True)
        if own:
            db.add_parameter_definition(entity_class_name="group", name="co2_max_cumulative")
            values.append(("group", ("g",), "co2_max_cumulative", "x", 7.0))
        for cls, byname, name, alternative, value in values:
            raw, kind = to_database(value)
            db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                                   alternative_name=alternative, value=raw, type=kind)
        db.commit_session("a model")
    _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        got = {(pv["entity_class_name"], pv["parameter_definition_name"], pv["alternative_name"]): pv["parsed_value"]
               for pv in db.find_parameter_values()}
    assert got == {
        ("group", "co2_method", "x"): "annual_cumulative", ("group", "co2_max_cumulative", "x"): 500.0,
        ("group", "co2_max_cumulative", "hi"): None, ("unit__outputNode", "min_share_of_min_load", "x"): 0.5,
        (*PROFILE, "x"): "none", (*SHARE, "x"): 0.0, (*SHARE, "hi"): 0.3,
        **({("group", "co2_max_cumulative_own", "x"): 7.0} if own else {})}
    assert _differences(path) == []


def test_a_default_that_is_already_the_new_one_writes_nothing(schema_db_url, tmp_path) -> None:
    path = tmp_path / "links.sqlite"
    with _at_89(schema_db_url, path, {PROFILE: "upper_limit"}) as db:
        _scenarios(db, SCENARIOS)
        _links(db, PROFILE, "fixed")
    before = stored_values(url_of(path))
    _upgrade(path)
    assert stored_values(url_of(path)) == before


@pytest.mark.parametrize(("held", "scenarios", "absent", "homes", "left"), [
    ((), {NO_SCENARIO: ["Base", "b"]}, (), ("Base",), ()),               # a database without scenarios
    (("b",), {NO_SCENARIO: ["Base", "b"]}, (), (), ()),
    ((), {"S1": ["a"], "S2": ["b"]}, (), ("a", "b"), ()),                # no alternative that both have: one each
    ((), {"S1": ["c", "a"], "S2": ["b", "a"]}, (), ("a",), ()),          # the one that serves both
    (("a",), {"S1": ["a", "b"], "S2": ["b", "a"], "S3": ["b"]}, (), (), ("S3",)),  # b would hide a in S1
    (("a",), {"S1": ["a", "b"], "S3": ["b"]}, ("S1",), ("b",), ()),      # S1 does not have the entity
    (("a",), {"S1": ["b", "a"], "S2": ["b"]}, (), ("b",), ()),
    (("other",), {"S1": ["a", "b"]}, (), ("a",), ()),                    # the value is in no scenario
    ((), {"S1": ["a"]}, ("S1",), (), ()),
])
def test_former_default_homes(held, scenarios, absent, homes, left) -> None:
    assert former_default_homes(held, scenarios, absent) == (homes, left)


def test_emptied_method_defaults_are_put_back(schema_db_url, tmp_path) -> None:
    """Every method default of version 89 emptied, and entities that rely on them.  A run used FlexTool's default for the unit: nothing
    is written.  It read none for the profile link and *node_is_the_storage* for the storage: written.  It did not
    enforce the constraint: named, nothing written."""
    path = tmp_path / "emptied.sqlite"
    with _at_89(schema_db_url, path, dict.fromkeys(shipped_method_defaults().keys() - ADDED_BY_91)) as db:
        _scenarios(db, {"S1": ["x"]})
        for cls, name in (("unit", "u"), ("node", "n"), ("profile", "p"), ("storage", "s"), ("constraint", "c")):
            db.add_entity(entity_class_name=cls, name=name)
        db.add_entity(entity_class_name="unit__node__profile", entity_byname=("u", "n", "p"))
    assert len(_differences(path)) == 58 + 3  # and the three max_share
    text = _upgrade(path)
    assert _differences(path) == []
    with open_database_mapping(url_of(path)) as db:
        assert {(pv["entity_byname"], pv["parameter_definition_name"], pv["alternative_name"], pv["parsed_value"])
                for pv in db.find_parameter_values()} == {(("u", "n", "p"), "profile_method", "x", "none"),
                                                          (("s",), "storage_method", "x", "node_is_the_storage")}
    assert "v90: 53 empty method default(s) put back" in text and "  constraint c (scenario S1)" in text.splitlines()


def test_the_constraints_that_now_apply_are_named(schema_db_url, tmp_path) -> None:
    """Scenarios of :data:`SCENARIOS` with ``constraint.sense`` emptied.  ``own`` (a sense in x) is read with it in all;
    ``above`` (in hi) lacks it in S1 and S3; ``cancelled`` (in x, null in hi) in S2; ``off`` has none and is switched
    off in x, the top of S1 and S3, but on in hi, the top of S2."""
    path = tmp_path / "senses.sqlite"
    with _at_89(schema_db_url, path, {("constraint", "sense"): None}) as db:
        _scenarios(db, SCENARIOS)
        for name, values in {"own": {"x": "equal"}, "above": {"hi": "less_than"},
                             "cancelled": {"x": "equal", "hi": None}, "off": {}}.items():
            db.add_entity(entity_class_name="constraint", name=name)
            for alternative, sense in values.items():
                raw, kind = to_database(sense)
                db.add_parameter_value(entity_class_name="constraint", entity_byname=(name,), value=raw, type=kind,
                                       parameter_definition_name="sense", alternative_name=alternative)
        for alternative, active in (("x", False), ("hi", True)):
            db.add_entity_alternative(entity_class_name="constraint", entity_byname=("off",),
                                      alternative_name=alternative, active=active)
    before = stored_values(url_of(path))
    text = _upgrade(path)
    assert [line for line in text.splitlines() if line.startswith("  constraint ")] == [
        "  constraint above (scenarios S1, S3)", "  constraint cancelled (scenario S2)", "  constraint off (scenario S2)"]
    assert "results can change" in text and "constraint.sense" not in text
    assert stored_values(url_of(path)) == before and _differences(path) == []


def test_a_default_of_fix_usage_is_written_on_the_storages(schema_db_url, tmp_path) -> None:
    """Scenarios S1 = [x], S2 = [x, hi].  A run ignored this default, so results can change, and the output says so.
    ``free`` has no value: *fix_usage* in x.  ``own`` has *fix_nothing* in x: stays.  ``partial`` has *fix_quantity* in hi
    only: S1 reads none, *fix_usage* in x, and S2 still reads *fix_quantity*.  ``nulled`` has a null in x: replaced."""
    path = tmp_path / "nested.sqlite"
    with _at_89(schema_db_url, path, {NESTED: "fix_usage"}) as db:
        _scenarios(db, {"S1": ["x"], "S2": ["x", "hi"]})
        for storage, held in (("free", {}), ("own", {"x": "fix_nothing"}), ("partial", {"hi": "fix_quantity"}),
                              ("nulled", {"x": None})):
            db.add_entity(entity_class_name="storage", name=storage)
            db.add_entity_alternative(entity_class_name="storage", entity_byname=(storage,), alternative_name="x",
                                      active=True)
            for alternative, value in held.items():
                raw, kind = to_database(value)
                db.add_parameter_value(entity_class_name="storage", entity_byname=(storage,), type=kind, value=raw,
                                       parameter_definition_name=NESTED[1], alternative_name=alternative)
    text = _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        got = {(pv["entity_byname"][0], pv["alternative_name"]): pv["parsed_value"]
               for pv in db.find_parameter_values(entity_class_name="storage", parameter_definition_name=NESTED[1])}
    assert got == {("free", "x"): "fix_usage", ("own", "x"): "fix_nothing", ("partial", "x"): "fix_usage",
                   ("partial", "hi"): "fix_quantity", ("nulled", "x"): "fix_usage"}
    assert _differences(path) == []
    [at] = [i for i, line in enumerate(text.splitlines()) if "storage_nested_method" in line and line.startswith("v90")]
    assert text.splitlines()[at:at + 5] == [
        "v90: the default storage_nested_method of storage was fix_usage and is fix_nothing again.  Until now a run "
        "ignored that default; fix_usage is now written on the 3 storages that relied on it: free, nulled, partial.",
        "  Results of nested solves can change: their storages get usage limits that they did not have.",
        "  A run stops with an input error if a solve on representative periods hands its plans to such a storage in a "
        "lower solve.",
        "  To keep the old behaviour, set storage_nested_method of these storages to fix_nothing.",
        "  Written: 3 in alternative x"]
    assert "results unchanged" not in "\n".join(text.splitlines()[at:at + 5])


def test_a_default_of_fix_usage_without_storages(schema_db_url, tmp_path) -> None:
    path = tmp_path / "none.sqlite"
    with _at_89(schema_db_url, path, {NESTED: "fix_usage"}):
        pass
    text = _upgrade(path)
    assert _differences(path) == []
    assert "no storage relied on it" in text and "Results of nested solves" not in text


def test_another_default_the_user_changed_stays(schema_db_url, tmp_path) -> None:
    changed = {("unit", "efficiency"): 0.9, ("unit__node__profile", "profile_method"): "none",
               ("unit", "startup_method"): "linear", NESTED: "fix_quantity"}
    path = tmp_path / "changed.sqlite"
    with _at_89(schema_db_url, path, changed):
        pass
    _upgrade(path)
    # The last of each: an efficiency has no value list, and the lists of the methods are FlexTool's, so that each has
    # FlexTool's default: none is lacking.
    assert _differences(path) == [(*NESTED, "fix_quantity", "fix_nothing", None),
                                  ("unit", "efficiency", 0.9, 1.0, None),
                                  ("unit", "startup_method", "linear", "no_startup", None),
                                  ("unit__node__profile", "profile_method", "none", "upper_limit", None)]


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
    table.update({key: change.new for key, change in V90_CHANGED_DEFAULTS.items() if key[1] != "max_share"})
    assert ADDED_BY_91 <= shipped_method_defaults().keys()
    assert table == {key: member for key, member in shipped_method_defaults().items() if key not in ADDED_BY_91}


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
    # The list itself is untouched and has the member, so FlexTool's default can be set back: no list lacks it.
    assert _differences(path) == [("unit", "conversion_method", None, "constant_efficiency", None)]
