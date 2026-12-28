"""The per-scenario planner, the floor alternative and the default of a renamed list member of ``db_migration.common``,
and the ``Base`` of step 56 (the steps whose old meaning came from the scenario ranking use them).  Scenarios list their
alternatives lowest rank first; the highest-ranked alternative with a row wins.  Expected values by hand from that
rule."""
from __future__ import annotations

import pytest
from spinedb_api import to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration.v26_v43 import _v36_one_overrides, _v38_node_type_plan
from flextool.update_flextool.db_migration.v50_v55 import _v50_stepduration_plan
from flextool.update_flextool.db_migration.v56_methods import _v56_ensure_base
from flextool.update_flextool.db_migration.v56_renames import _v56_solver_arguments_plan
from flextool.update_flextool.db_migration.v88_separate_dispatch import plan_design_modes
from flextool.update_flextool.db_migration.common import (
    _attach_list_defaults,
    _detach_list_defaults,
    add_floor_alternative,
    plan_scenario_writes,
    scenario_alternatives,
)


def test_agreed_asks_are_written() -> None:
    # S1 reads X from b (above a), S2 reads Y from a.
    plan = plan_scenario_writes({"S1": ["a", "b"], "S2": ["a"]}, {"S1": ("b", "X"), "S2": ("a", "Y")})
    assert plan.writes == {"a": "Y", "b": "X"} and plan.unmet == {}


def test_disagreeing_asks_take_the_fallback_and_name_the_other_scenario() -> None:
    # S1 asks X in b, S2 asks Z in b: b keeps its own value Z, S1 reads Z.
    plan = plan_scenario_writes({"S1": ["a", "b"], "S2": ["b"]}, {"S1": ("b", "X"), "S2": ("b", "Z")},
                                fallback={"b": "Z"})
    assert plan.writes == {"b": "Z"} and plan.unmet == {"S1": ("b", "X")}


def test_a_write_that_would_change_an_unasked_scenario_is_dropped() -> None:
    # S2 reads R from w and must keep it: M in w would change it.
    scenarios = {"S1": ["a", "w"], "S2": ["w"]}
    plan = plan_scenario_writes(scenarios, {"S1": ("w", "M")}, current={"w": "R"})
    assert plan.writes == {} and plan.unmet == {"S1": ("w", "M")}
    # The same when S2 does not matter (it does not read the target): M is written.
    plan = plan_scenario_writes(scenarios, {"S1": ("w", "M")}, current={"w": "R"}, ignored={"S2"})
    assert plan.writes == {"w": "M"} and plan.unmet == {}


def test_a_dropped_write_exposes_the_next_one() -> None:
    # K = [a, b] reads nothing and must keep it: b's write wins K first, then a's once b's is dropped.
    plan = plan_scenario_writes({"K": ["a", "b"], "S1": ["a"], "S2": ["b"]}, {"S1": ("a", "X"), "S2": ("b", "Y")})
    assert plan.writes == {} and plan.unmet == {"S1": ("a", "X"), "S2": ("b", "Y")}


def test_a_value_already_there_is_no_write() -> None:
    plan = plan_scenario_writes({"S1": ["a"]}, {"S1": ("a", 2)}, current={"a": 2.0})
    assert plan.writes == {} and plan.unmet == {}


def test_the_floor_goes_below_every_scenario_once(tmp_path) -> None:
    # S1 ranks a 1, b 2; S2 ranks b 3; S3 has no alternative and gets no floor.
    with open_database_mapping(f"sqlite:///{(tmp_path / 'floor.sqlite').as_posix()}", create=True) as db:
        for alternative in ("a", "b"):
            db.add_alternative(name=alternative)
        for scenario, ranks in {"S1": {"a": 1, "b": 2}, "S2": {"b": 3}, "S3": {}}.items():
            db.add_scenario(name=scenario)
            for alternative, rank in ranks.items():
                db.add_scenario_alternative(scenario_name=scenario, alternative_name=alternative, rank=rank)
        add_floor_alternative(db, "floor", "the lowest")
        add_floor_alternative(db, "floor", "the lowest")
        ranks = {(sa["scenario_name"], sa["alternative_name"]): sa["rank"] for sa in db.get_items("scenario_alternative")}
        assert ranks == {("S1", "a"): 1, ("S1", "b"): 2, ("S1", "floor"): 0, ("S2", "b"): 3, ("S2", "floor"): 2}
        assert scenario_alternatives(db) == {"S1": ["floor", "a", "b"], "S2": ["floor", "b"], "S3": []}
        # With empty_scenarios a second floor also goes to S3, at rank 1.
        add_floor_alternative(db, "floor2", "lower still", empty_scenarios=True)
        assert scenario_alternatives(db) == {"S1": ["floor2", "floor", "a", "b"], "S2": ["floor2", "floor", "b"],
                                             "S3": ["floor2"]}


@pytest.mark.parametrize("base_there", [True, False], ids=["empty Base in no scenario", "no Base"])
def test_step_56_puts_base_below_every_scenario(tmp_path, base_there) -> None:
    # S1 ranks a 1, b 2: Base at 0.  S2 has no alternative: Base alone, at 1.  A new database has an empty Base.
    with open_database_mapping(f"sqlite:///{(tmp_path / 'base.sqlite').as_posix()}", create=True) as db:
        assert db.get_item("alternative", name="Base")
        if not base_there:
            db.remove_items("alternative", db.get_item("alternative", name="Base")["id"])
        for scenario in ("S1", "S2"):
            db.add_scenario(name=scenario)
        for alternative, rank in (("a", 1), ("b", 2)):
            db.add_alternative(name=alternative)
            db.add_scenario_alternative(scenario_name="S1", alternative_name=alternative, rank=rank)
        _v56_ensure_base(db)
        _v56_ensure_base(db)
        assert {(sa["scenario_name"], sa["alternative_name"]): sa["rank"] for sa in
                db.get_items("scenario_alternative")} == {("S1", "Base"): 0, ("S1", "a"): 1, ("S1", "b"): 2,
                                                          ("S2", "Base"): 1}


def test_a_default_follows_its_renamed_list_member(tmp_path) -> None:
    # Two definitions on the list: the default "old" becomes "new", the default "kept" stays; a later update of the
    # first definition goes through (it failed while the default named the old member).
    with open_database_mapping(f"sqlite:///{(tmp_path / 'list.sqlite').as_posix()}", create=True) as db:
        db.add_entity_class(name="node")
        db.add_parameter_value_list(name="methods")
        for index, member in enumerate(("old", "kept")):
            value, typ = to_database(member)
            db.add_list_value(parameter_value_list_name="methods", value=value, type=typ, index=index)
        for name, default in (("p", "old"), ("q", "kept")):
            value, typ = to_database(default)
            db.add_parameter_definition(entity_class_name="node", name=name, parameter_value_list_name="methods",
                                        default_value=value, default_type=typ)
        db.commit_session("a list with two defaults")
        pending = _detach_list_defaults(db, "methods", {"old": "new"})
        value, typ = to_database("new")
        [member] = [m for m in db.get_items("list_value") if m["parsed_value"] == "old"]
        db.update_list_value(id=member["id"], value=value, type=typ)
        _attach_list_defaults(db, pending)
        definition = db.get_item("parameter_definition", entity_class_name="node", name="p")
        db.update_parameter_definition(id=definition["id"], description="updated later")
        db.commit_session("renamed")
    with open_database_mapping(f"sqlite:///{(tmp_path / 'list.sqlite').as_posix()}") as db:
        assert {d["name"]: (d["parsed_value"], d["description"]) for d in db.get_items("parameter_definition")} == {
            "p": ("new", "updated later"), "q": ("kept", None)}


def test_v36_an_explicit_one_counts_where_it_is_above_another_value() -> None:
    # S1 = [a, b, c]: 1.0 in c is above 2.0 in a; 1.0 in b is above 2.0 in a.  S2 = [c]: nothing below c there.
    scenarios = {"S1": ["a", "b", "c"], "S2": ["c"]}
    assert _v36_one_overrides(scenarios, {"a": 2.0, "c": 1.0}, "c")
    assert not _v36_one_overrides({"S2": ["c"], "S3": ["c", "a"]}, {"a": 2.0, "c": 1.0}, "c")
    assert not _v36_one_overrides(scenarios, {"b": 1.0, "c": 1.0}, "c")


def test_v38_flags_of_two_alternatives_combine_per_scenario() -> None:
    """has_storage yes in a, has_balance yes in b; S1 = [F, a, b], S2 = [F, a], S3 = [F, b], S4 = [F] (F: the
    commodity floor).  S1 storage (both flags; written in b), S2 storage alone (in a; named), S3 balance (in b): b is
    asked storage by S1 and balance by S3, so it takes its own flags' value (balance) and S1 is unmet.  S4 has no flag
    and keeps the floor's commodity."""
    scenarios = {"S1": ["F", "a", "b"], "S2": ["F", "a"], "S3": ["F", "b"], "S4": ["F"]}
    plan, storage_alone = _v38_node_type_plan({"b": True}, {"a": True}, {"F": "commodity"}, scenarios)
    assert plan.writes == {"a": "storage", "b": "balance"}
    assert plan.unmet == {"S1": ("b", "storage")} and storage_alone == ["S2"]
    # balance_within_period (node_type) in a wins over the flags of a higher b: the value is written in b.
    plan, storage_alone = _v38_node_type_plan({"b": True}, {}, {"F": "commodity", "a": "balance_within_period"},
                                              {"S1": ["F", "a", "b"]})
    assert plan.writes == {"b": "balance_within_period"} and plan.unmet == {} and storage_alone == []


def test_v50_two_coarse_timesets_of_one_solve_in_one_scenario_are_named() -> None:
    """period_timeset {ts1, ts2} in a; ts1 step 2 and ts2 step 3 in a; S1 = [a] has both steps: it is a conflict
    (FlexTool refused it), nothing is written for it.  period_timeset {ts1} in b, S2 = [a, b]: step 2 in b."""
    plan, conflicts = _v50_stepduration_plan({"a": {"ts1", "ts2"}, "b": {"ts1"}}, {"ts1": {"a": 2.0}, "ts2": {"a": 3.0}},
                                             {"S1": ["a"], "S2": ["a", "b"]})
    assert conflicts == {"S1": [2.0, 3.0]}
    assert plan.writes == {"b": 2.0} and plan.unmet == {}


def test_v56_solver_settings_merge_with_solver_arguments_first() -> None:
    """solver_arguments {presolve: off} in a, highs_presolve on and highs_method ipm in b; S = [a, b]: presolve off
    (solver_arguments wins the key, a collision), solver ipm, in b.  S_b = [b]: b's own {presolve: on, solver: ipm}
    is asked in b too: the asks disagree, b takes its own merge and S is unmet."""
    rows = {"solver_arguments": {"a": {"presolve": "off"}}, "highs_presolve": {"b": {"presolve": "on"}},
            "highs_method": {"b": {"solver": "ipm"}}}
    plan, collisions = _v56_solver_arguments_plan(rows, {"S": ["a", "b"]})
    assert plan.writes == {"b": {"presolve": "off", "solver": "ipm"}} and plan.unmet == {}
    assert collisions == {"solver_arguments presolve='off' wins over highs_presolve 'on'": ["S"]}
    plan, _collisions = _v56_solver_arguments_plan(rows, {"S": ["a", "b"], "S_b": ["b"]})
    assert plan.writes == {"b": {"presolve": "on", "solver": "ipm"}}
    assert plan.unmet == {"S": ("b", {"presolve": "off", "solver": "ipm"})}


def test_v88_stages_keep_their_rolling_where_another_method_runs_the_design() -> None:
    """Solve with solve_mode rolling_window in X, separate_dispatch in A, within_solve in Z; S1 = [A], S3 = [X, A, Z].
    S1 is a design scenario without solve_mode: its stages ask for single_solve in A.  S3 takes its method from Z but
    reads A's market_design, so it runs the stages, which read X's rolling_window: single_solve in A would change
    that, so it is not written and S1 is named."""
    design, stages = plan_design_modes({"A": "separate_dispatch", "Z": "within_solve"}, {"X": "rolling_window"},
                                       ["A"], {"S1": ["A"], "S3": ["X", "A", "Z"]})
    assert design.writes == {} and design.unmet == {}
    assert stages.writes == {} and stages.unmet == {"S1": ("A", "single_solve")}


def test_a_winning_null_hides_the_rows_below_it() -> None:
    """A null value of the highest alternative is what the engine reads (the definition default), not a lower
    alternative's value.  S_over = [lo, hi], S_lo = [lo] (v38 with its floor F first)."""
    # v38: has_balance yes [lo], null [hi]: S_over has no balance → commodity in hi; S_lo balance in lo.
    plan, _alone = _v38_node_type_plan({"lo": True, "hi": False}, {}, {"F": "commodity"},
                                       {"S_over": ["F", "lo", "hi"], "S_lo": ["F", "lo"]})
    assert plan.writes == {"lo": "balance", "hi": "commodity"} and plan.unmet == {}
    # v38: node_type null [hi] (it would read the new default balance) over has_storage yes [lo]: storage in hi.
    plan, _alone = _v38_node_type_plan({}, {"lo": True}, {"F": "commodity", "hi": None},
                                       {"S_over": ["F", "lo", "hi"], "S_lo": ["F", "lo"]})
    assert plan.writes == {"lo": "storage", "hi": "storage"} and plan.unmet == {}
    # v50: period_timeset {ts} [lo]; ts step 3 [lo], null [hi]: S_lo 3 in lo, S_over no step: a null row in hi.
    plan, _conflicts = _v50_stepduration_plan({"lo": {"ts"}}, {"ts": {"lo": 3.0, "hi": None}},
                                              {"S_over": ["lo", "hi"], "S_lo": ["lo"]})
    assert plan.writes == {"lo": 3.0, "hi": None} and plan.unmet == {}
    # v56: solver_arguments null [hi] (no options) over highs_method simplex [lo]: S_over keeps the simplex choice.
    plan, _collisions = _v56_solver_arguments_plan(
        {"solver_arguments": {"hi": {}}, "highs_method": {"lo": {"solver": "simplex"}}},
        {"S_over": ["lo", "hi"], "S_lo": ["lo"]})
    assert plan.writes == {"lo": {"solver": "simplex"}, "hi": {"solver": "simplex"}} and plan.unmet == {}
    # v36: a null coefficient [hi] reads 1.0 above 2.0 [lo].
    assert _v36_one_overrides({"S_over": ["lo", "hi"]}, {"lo": 2.0, "hi": 1.0}, "hi")
