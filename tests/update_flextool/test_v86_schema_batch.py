"""Data version 86 (FlexTool 4.8.0): the lifetime_method default and the existing schedule, the storage plan
renames and co2_max_nested_method.

One database at 85 (alternatives A, B; scenario S = [B, A] lowest rank first, T = [A]) touches all three:

* unit u1 lifetime_technical 20 [A]                                 → reinvest_automatic written in A
* unit u2 lifetime_technical 20 [A], lifetime_method reinvest_choice [B]
  → nothing: in S, A ranks above B, so a value in A would override the user's method (printed, undecided)
* unit u3 lifetime_technical 20 [B], lifetime_method no_reinvestment [A]
  → reinvest_automatic written in B (A still wins over it in S)
* unit u4 existing 100 [A], no lifetime                             → nothing (no lifetime, no end of life)
* unit u5 existing map {p1: 100, p2: 50} + lifetime_technical 30 [A] → written in A; in existing_schedule
* unit u6 existing map only                                         → nothing; not in existing_schedule
* unit u7 existing map + net_salvage_value 0                        → not in existing_schedule (salvage 0)
* unit u8 existing an empty map + age_at_model_start 5              → not in existing_schedule (no period, no schedule)
* connection c1 lifetime_technical 40 [A]                           → written in A
* storage s1 lifetime_technical 10 + storage_nested_fix_method fix_quantity [A]
  → written on the storage class; storage_nested_method fix_quantity
* storage s2 number_of_existing_storages map + age_at_model_start 5 → in existing_schedule (no lifetime: no write)
* solve sa fix_storage_periods array [p1], solve sb a 2-D map       → plans_to_lower_solve_periods, same values
* solve sa contains_solves [sb] (rolling_window), plans for [p1]; storage s1 storage_binding_method
  bind_within_period [A]; storage s3 storage_nested_fix_method fix_price, bind_within_period [A]; storage s4
  fix_quantity and bind_forward_only [A], bind_within_timeblock [B] (the shape of tests.json's battery: in every
  scenario the forward binding wins)
  → nested_storage_start_at_plan_start names s1 only (s3: fix_price restarts nothing; s4: bind_forward_only in S
  and T, so it never restarts)
* storage s5 storage_nested_fix_method fix_quantity and bind_within_period [B], a null storage_nested_fix_method [A]
  → not named: the null hides fix_quantity in S, so s5 follows no plan
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
from pathlib import Path

import pytest
from spinedb_api import Array, Map, to_database

from flextool._resources import package_data_path
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import BEHAVIOUR_CHANGE_MARKER_PREFIX, migrate_database
from flextool.update_flextool.db_migration.v86 import _migrate_v86_schema_batch, plan_lifetime_method
from flextool.update_flextool.extensions import import_sections

from tests.update_flextool._rerun import snapshot

_MAP = Map(["p1", "p2"], [100.0, 50.0], index_name="period")
_TWO_D = Map(["sa"], [Map(["p1"], [1.0], index_name="period")], index_name="solve")
#: ``(class, entity, parameter, alternative, value)`` of the v85 database.
_VALUES = (
    ("unit", "u1", "lifetime_technical", "A", 20.0),
    ("unit", "u2", "lifetime_technical", "A", 20.0),
    ("unit", "u2", "lifetime_method", "B", "reinvest_choice"),
    ("unit", "u3", "lifetime_technical", "B", 20.0),
    ("unit", "u3", "lifetime_method", "A", "no_reinvestment"),
    ("unit", "u4", "existing", "A", 100.0),
    ("unit", "u5", "existing", "A", _MAP),
    ("unit", "u5", "lifetime_technical", "A", 30.0),
    ("unit", "u6", "existing", "A", _MAP),
    ("unit", "u7", "existing", "A", _MAP),
    ("unit", "u7", "net_salvage_value", "A", 0.0),
    ("unit", "u8", "existing", "A", Map([], [], index_type=str, index_name="period")),
    ("unit", "u8", "age_at_model_start", "A", 5.0),
    ("connection", "c1", "lifetime_technical", "A", 40.0),
    ("storage", "s1", "lifetime_technical", "A", 10.0),
    ("storage", "s1", "storage_nested_fix_method", "A", "fix_quantity"),
    ("storage", "s2", "number_of_existing_storages", "A", _MAP),
    ("storage", "s2", "age_at_model_start", "A", 5.0),
    ("solve", "sa", "fix_storage_periods", "A", Array(["p1"])),
    ("solve", "sb", "fix_storage_periods", "A", _TWO_D),
    ("solve", "sa", "contains_solves", "A", Array(["sb"])),
    ("solve", "sb", "solve_mode", "A", "rolling_window"),
    ("storage", "s1", "storage_binding_method", "A", "bind_within_period"),
    ("storage", "s3", "storage_nested_fix_method", "A", "fix_price"),
    ("storage", "s3", "storage_binding_method", "A", "bind_within_period"),
    ("storage", "s4", "storage_nested_fix_method", "A", "fix_quantity"),
    ("storage", "s4", "storage_binding_method", "A", "bind_forward_only"),
    ("storage", "s4", "storage_binding_method", "B", "bind_within_timeblock"),
    ("storage", "s5", "storage_nested_fix_method", "B", "fix_quantity"),
    ("storage", "s5", "storage_binding_method", "B", "bind_within_period"),
    ("storage", "s5", "storage_nested_fix_method", "A", None),
)
_U2_PRINT = ("v86: lifetime_method not written for unit u2 [A]: scenario S takes its lifetime_method from B, which A "
             "would override. Set lifetime_method in A yourself (reinvest_automatic keeps the results).")


def _build(path: Path, v85_schema_db_url: str) -> str:
    shutil.copy(v85_schema_db_url.removeprefix("sqlite:///"), path)
    url = f"sqlite:///{path}"
    with open_database_mapping(url) as db:
        for alt in ("A", "B"):
            db.add_item("alternative", name=alt)
        for scen, alts in (("S", ("B", "A")), ("T", ("A",))):
            db.add_item("scenario", name=scen)
            for rank, alt in enumerate(alts, start=1):
                db.add_item("scenario_alternative", scenario_name=scen, alternative_name=alt, rank=rank)
        for cls, entity in dict.fromkeys((c, e) for c, e, *_ in _VALUES):
            db.add_item("entity", entity_class_name=cls, name=entity)
        for cls, entity, name, alt, value in _VALUES:
            raw, typ = to_database(value)
            db.add_item("parameter_value", entity_class_name=cls, entity_byname=(entity,),
                        parameter_definition_name=name, alternative_name=alt, value=raw, type=typ)
        db.commit_session("v85 test data")
    return url


def _migrate(url: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        migrate_database(url)
    return out.getvalue()


def _values(db, name: str) -> dict:
    return {(pv["entity_class_name"], pv["entity_byname"][0], pv["alternative_name"]): pv["parsed_value"]
            for pv in db.get_items("parameter_value") if pv["parameter_definition_name"] == name}


def _marker(db, change_id: str):
    for md in db.get_items("metadata"):
        if md["name"] == BEHAVIOUR_CHANGE_MARKER_PREFIX + change_id:
            return json.loads(md["value"])
    return None


@pytest.fixture(scope="module")
def migrated(v85_schema_db_url, tmp_path_factory) -> tuple[str, str]:
    """``(url, printed)`` of the test database migrated from 85 to 86."""
    url = _build(tmp_path_factory.mktemp("v86") / "v86.sqlite", v85_schema_db_url)
    return url, _migrate(url)


def test_lifetime_method_written_where_the_old_default_applied(migrated) -> None:
    url, printed = migrated
    with open_database_mapping(url) as db:
        assert _values(db, "lifetime_method") == {
            ("unit", "u1", "A"): "reinvest_automatic",
            ("unit", "u2", "B"): "reinvest_choice",          # the user's, nothing added (u2 undecided)
            ("unit", "u3", "A"): "no_reinvestment",          # the user's
            ("unit", "u3", "B"): "reinvest_automatic",
            ("unit", "u5", "A"): "reinvest_automatic",
            ("connection", "c1", "A"): "reinvest_automatic",
            ("storage", "s1", "A"): "reinvest_automatic",
        }
        assert _marker(db, "lifetime_method_written") == {
            "since": 86,
            "writes": [["unit", "u1", "A"], ["unit", "u3", "B"], ["unit", "u5", "A"], ["connection", "c1", "A"],
                       ["storage", "s1", "A"]],
            "undecided": [["unit", "u2", "A", ["S"]]]}
        for cls in ("unit", "connection", "storage"):
            pdef = db.get_item("parameter_definition", entity_class_name=cls, name="lifetime_method")
            assert pdef["parsed_value"] == "reinvest_choice"
    assert _U2_PRINT in printed
    assert ("v86: lifetime_method written where the old default applied (results unchanged):\n"
            "  unit u1 [A]\n  unit u3 [B]\n  unit u5 [A]\n  connection c1 [A]\n  storage s1 [A]\n") in printed


@pytest.mark.solver
def test_a_null_period_of_existing_is_no_capacity(v85_schema_db_url, tmp_path) -> None:
    """Units and connections from a free fuel node, each to a node of its own that takes 10 MW in both steps of p1 and
    p2; unserved energy costs 1000 CUR/MWh.  Two one-hour steps stand for the year of a period, 4380 h each: a period
    without capacity costs 2 × 10 × 1000 × 4380 = 87.6 M CUR.  FlexTool 4.7.3 gives these costs for each entity in a model
    of its own at 84, and the same with 0 for the null:

    * late {p1: 100, p2: null}: nothing in p2; early {p1: null, p2: 100}: nothing in p1;
    * never {p1: null}: nothing in p1, nor in p2, which the map leaves out: the constant 0, as a map must name every
      period of the run."""
    from flextool.engine import run_chain_from_db
    from tests.engine._unit_db import utf8

    def period(**values) -> Map:
        return Map(list(values), list(values.values()), index_name="period")

    existing = {"late": period(p1=100.0, p2=None), "early": period(p1=None, p2=100.0), "never": period(p1=None)}
    values = [("timeline", "tl", "timestep_duration", Map(["t1", "t2"], [1.0, 1.0])),
              ("timeset", "ts", "timeline", "tl"), ("timeset", "ts", "timeset_duration", Map(["t1"], [2.0])),
              ("model", "m", "solves", Array(["s"])), ("solve", "s", "solve_mode", "single_solve"),
              ("solve", "s", "period_timeset", period(p1="ts", p2="ts")),
              ("solve", "s", "realized_periods", Array(["p1", "p2"])),
              ("solve", "s", "years_represented", period(p1=1.0, p2=1.0)),
              ("node", "fuel", "node_type", "commodity"), ("commodity", "gas", "price", 0.0)]
    links = [("commodity__node", ("gas", "fuel"))]
    for cls in ("unit", "connection"):
        for name, value in existing.items():
            entity, node = f"{cls}_{name}", f"{cls}_{name}_node"
            values += [("node", node, "inflow", -10.0), ("node", node, "penalty_up", 1000.0),
                       (cls, entity, "existing", value), (cls, entity, "efficiency", 1.0)]
            links += ([("unit__inputNode", (entity, "fuel")), ("unit__outputNode", (entity, node))] if cls == "unit"
                      else [("connection__node__node", (entity, "fuel", node))])
    path = tmp_path / "v85.sqlite"
    shutil.copy(v85_schema_db_url.removeprefix("sqlite:///"), path)
    url = f"sqlite:///{path}"
    with open_database_mapping(url) as db:
        db.add_item("alternative", name="A")
        db.add_item("scenario", name="S")
        db.add_item("scenario_alternative", scenario_name="S", alternative_name="A", rank=1)
        for cls, entity in dict.fromkeys(row[:2] for row in values):
            db.add_item("entity", entity_class_name=cls, name=entity)
            if cls in ("node", "unit", "connection"):
                db.add_item("entity_alternative", entity_class_name=cls, entity_byname=(entity,), alternative_name="A",
                            active=True)
        for cls, byname in links:
            db.add_item("entity", entity_class_name=cls, entity_byname=byname)
        for cls, entity, name, value in values:
            raw, typ = to_database(value)
            db.add_item("parameter_value", entity_class_name=cls, entity_byname=(entity,),
                        parameter_definition_name=name, alternative_name="A", value=raw, type=typ)
        db.commit_session("a model at 85")
    _migrate(url)
    with open_database_mapping(url) as db:
        stored = {k[1]: v for k, v in _values(db, "existing").items()}
    for cls in ("unit", "connection"):
        assert list(stored[f"{cls}_late"].values) == [100.0, 0.0]
        assert list(stored[f"{cls}_early"].values) == [0.0, 100.0]
        assert stored[f"{cls}_never"] == 0.0
    (tmp_path / "work").mkdir()
    step, = run_chain_from_db(url, "S", work_folder=tmp_path / "work", keep_solutions=True).values()
    unserved = {(n, d): 0.0 for n, d, *_ in utf8(step.solution.value("vq_state_up")).iter_rows()}
    for n, d, _t, mw in utf8(step.solution.value("vq_state_up")).select("n", "d", "t", "value").iter_rows():
        unserved[(n, d)] += mw * 1000.0 * 4380.0
    without = {("late", "p2"), ("early", "p1"), ("never", "p1"), ("never", "p2")}
    want = {(f"{cls}_{name}_node", d): 87.6e6 if (name, d) in without else 0.0
            for cls in ("unit", "connection") for name in existing for d in ("p1", "p2")}
    assert unserved == pytest.approx(want, abs=1.0)
    assert float(step.solution.obj) == pytest.approx(8 * 87.6e6, rel=1e-9)


def test_existing_schedule_marker(migrated) -> None:
    url, _printed = migrated
    with open_database_mapping(url) as db:
        assert _marker(db, "existing_schedule") == {"since": 86, "entities": ["s2", "u5"]}


def test_plan_start_marker(migrated) -> None:
    url, _printed = migrated
    with open_database_mapping(url) as db:
        assert _marker(db, "nested_storage_start_at_plan_start") == {"since": 86, "storages": ["s1"]}


def test_storage_plan_renames(migrated) -> None:
    url, _printed = migrated
    with open_database_mapping(url) as db:
        assert _values(db, "storage_nested_method") == {("storage", "s1", "A"): "fix_quantity",
                                                        ("storage", "s3", "A"): "fix_price",
                                                        ("storage", "s4", "A"): "fix_quantity",
                                                        ("storage", "s5", "B"): "fix_quantity",
                                                        ("storage", "s5", "A"): None}
        plans = _values(db, "plans_to_lower_solve_periods")
        assert plans[("solve", "sa", "A")] == Array(["p1"])
        assert plans[("solve", "sb", "A")] == _TWO_D
        for cls, old in (("storage", "storage_nested_fix_method"), ("solve", "fix_storage_periods")):
            assert not db.get_item("parameter_definition", entity_class_name=cls, name=old)
        assert not db.get_item("parameter_value_list", name="storage_nested_fix_method")
        members = sorted(db.get_items("list_value", parameter_value_list_name="storage_nested_method"),
                         key=lambda lv: lv["index"])
        assert [lv["parsed_value"] for lv in members] == ["fix_nothing", "fix_quantity", "fix_price", "fix_usage",
                                                          "follow_quantity"]
        pdef = db.get_item("parameter_definition", entity_class_name="storage", name="storage_nested_method")
        assert (pdef["parameter_value_list_name"], pdef["parsed_value"]) == ("storage_nested_method", "fix_nothing")
        assert db.get_item("parameter_definition", entity_class_name="storage",
                           name="storage_nested_shortfall_penalty")


def test_co2_max_nested_method(migrated) -> None:
    url, _printed = migrated
    with open_database_mapping(url) as db:
        members = sorted(db.get_items("list_value", parameter_value_list_name="co2_max_nested_methods"),
                         key=lambda lv: lv["index"])
        assert [lv["parsed_value"] for lv in members] == ["evenly_over_time", "cap_from_upper_level"]
        pdef = db.get_item("parameter_definition", entity_class_name="group", name="co2_max_nested_method")
        assert (pdef["parameter_value_list_name"], pdef["parsed_value"], tuple(pdef["parameter_type_list"])) == (
            "co2_max_nested_methods", "evenly_over_time", ("str",))
        assert _values(db, "co2_max_nested_method") == {}


def test_definitions_match_the_schema(migrated) -> None:
    """Every definition the step adds, renames or edits has the default, list and description of the shipped schema
    (the migrated 4.8.0 texts become the data version 86 ones; a database below 88 has every extension, so each
    description is the shipped text for every extension)."""
    url, _printed = migrated
    schema = import_sections(json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8")))
    keys = [(cls, name) for cls in ("unit", "connection") for name in (
        "existing", "lifetime_method", "lifetime_technical", "age_at_model_start", "build_year", "net_salvage_value")]
    keys += [("storage", name) for name in (
        "number_of_existing_storages", "lifetime_method", "lifetime_technical", "age_at_model_start", "build_year",
        "net_salvage_value", "storage_nested_method", "storage_nested_shortfall_penalty")]
    keys += [("group", "co2_max_nested_method"), ("group", "co2_max_annual"), ("group", "co2_max_cumulative"),
             ("solve", "plans_to_lower_solve_periods")]
    rows = {(r[0], r[1]): r for r in schema["parameter_definitions"]}
    with open_database_mapping(url) as db:
        for cls, name in keys:
            pdef = db.get_item("parameter_definition", entity_class_name=cls, name=name)
            default = pdef["parsed_value"] if pdef["default_value"] is not None else None
            assert (default, pdef["parameter_value_list_name"], pdef["description"]) == tuple(
                rows[(cls, name)][2:5]), (cls, name)


def test_rerun_changes_nothing(migrated, tmp_path) -> None:
    """The step run again on its own result (a rerun after a kill): the same database.  The class defaults are
    reinvest_choice by then, so the lifetime part is skipped and prints nothing (u2 stays in the marker)."""
    url, _printed = migrated
    copy = tmp_path / "rerun.sqlite"
    shutil.copy(url.removeprefix("sqlite:///"), copy)
    before = snapshot(copy)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), open_database_mapping(f"sqlite:///{copy}") as db:
        _migrate_v86_schema_batch(db)
    assert snapshot(copy) == before
    assert "lifetime_method" not in out.getvalue()


def test_plan_without_scenarios_and_null_rows() -> None:
    """Without scenarios the alternatives in their order are one pseudo-scenario; a pair already holding a method
    gets nothing; an alternative ranked above a method's alternative is written."""
    from flextool.update_flextool.db_migration.common import NO_SCENARIO
    scenarios = {NO_SCENARIO: ["base", "high"]}
    plan = plan_lifetime_method({("u", "base"), ("v", "high"), ("w", "high")}, {("u", "high"), ("w", "base"),
                                                                                 ("w", "high")}, scenarios)
    # u: lifetime in base, method in high (above base): written in base.  v: no method anywhere: written.
    # w: method in high itself: nothing.
    assert plan.writes == (("u", "base"), ("v", "high"))
    assert plan.undecided == ()
    plan = plan_lifetime_method({("u", "high")}, {("u", "base")}, scenarios)
    assert plan.writes == () and plan.undecided == (("u", "high", (NO_SCENARIO,), ("base",)),)


def test_repair_tool_knows_the_renamed_list_default() -> None:
    """The list-default repair tool (standard library only) carries the v86 rename of a list-valued definition: the
    renamed default stays bug-reachable, and a repair record written before 86 (node or storage name) still covers
    the same empty set."""
    from flextool.update_flextool import list_default_restore as ldr
    from flextool.update_flextool.db_migration.v86 import V86_RENAMES

    assert ldr.V86_RENAMED == {f"{c}.{new}": f"{c}.{old}" for c, old, new in V86_RENAMES if c == "storage"}
    assert ("storage", "storage_nested_method") in ldr.bug_reachable()
    for recorded in (["node.storage_nested_fix_method"], ["storage.storage_nested_fix_method"],
                     ["storage.storage_nested_method"]):
        record = ldr.PartBRecord("d", 1, 0, 0, ldr.empty_hash(recorded), None, "d")
        assert ldr.record_covers(record, ["storage.storage_nested_method"])


def test_plan_follows_the_winning_method_and_rewrites_null_rows() -> None:
    """Scenario S = [B, A, C] (lowest rank first), T = [A].

    * x: lifetime in A, reinvest_choice in B and in C.  In S, C wins whatever A holds, so a write in A changes nothing
      there; in T it keeps the old default: written.
    * y: lifetime in A, a null method in C.  The null read the default (reinvest_automatic); it is rewritten with it,
      so S keeps it although C ranks above A; A is written for T.
    * z: lifetime in A, reinvest_choice in B, a null in C: C's null wins in S (the default), rewritten; B no longer
      wins anywhere above A's write, so A is written.
    * w: lifetime in A, reinvest_choice in B only: B wins in S below A, undecided (from B).
    * v: no lifetime, a null method in C: left alone."""
    scenarios = {"S": ["B", "A", "C"], "T": ["A"]}
    lifetimes = {("x", "A"), ("y", "A"), ("z", "A"), ("w", "A")}
    methods = {("x", "B"), ("x", "C"), ("z", "B"), ("w", "B")}
    plan = plan_lifetime_method(lifetimes, methods, scenarios, nulls={("y", "C"), ("z", "C"), ("v", "C")})
    assert plan.writes == (("x", "A"), ("y", "A"), ("y", "C"), ("z", "A"), ("z", "C"))
    assert plan.undecided == (("w", "A", ("S",), ("B",)),)


def test_plan_start_needs_a_rolling_lower_solve_that_gets_plans() -> None:
    """The engine restarts a storage only in a rolling lower solve of a solve that hands it plans.  Scenario X =
    [a]: solve up contains low.  st: fix_usage, bind_within_solve.  Named when low is rolling_window and up hands
    plans; not when low is a single solve, not when up hands no plans (also where an empty list in b hides those of
    a, scenario Y = [a, b]), not with the default bind_forward_only."""
    from flextool.update_flextool.db_migration.v86 import plan_start_storages

    nested, binding = {("st", "a"): "fix_usage"}, {("st", "a"): "bind_within_solve"}
    contains, scenarios = {("up", "a"): ["low"]}, {"X": ["a"]}
    rolling, handed = {("low", "a"): "rolling_window"}, {("up", "a"): True}
    assert plan_start_storages(nested, binding, contains, rolling, handed, scenarios) == ["st"]
    assert plan_start_storages(nested, binding, contains, {}, handed, scenarios) == []
    assert plan_start_storages(nested, binding, contains, rolling, {}, scenarios) == []
    assert plan_start_storages(nested, binding, contains, rolling, {**handed, ("up", "b"): False},
                               {"Y": ["a", "b"]}) == []
    assert plan_start_storages(nested, {}, contains, rolling, handed, scenarios) == []
