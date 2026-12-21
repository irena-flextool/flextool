"""The per-scenario planner and the floor alternative of ``db_migration.common`` (the steps whose old meaning came
from the scenario ranking use them).  Scenarios list their alternatives lowest rank first; the highest-ranked
alternative with a row wins.  Expected values by hand from that rule."""
from __future__ import annotations

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration.v88_separate_dispatch import plan_design_modes
from flextool.update_flextool.db_migration.common import (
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


def test_v88_stages_keep_their_rolling_where_another_method_runs_the_design() -> None:
    """Solve with solve_mode rolling_window in X, separate_dispatch in A, within_solve in Z; S1 = [A], S3 = [X, A, Z].
    S1 is a design scenario without solve_mode: its stages ask for single_solve in A.  S3 takes its method from Z but
    reads A's market_design, so it runs the stages, which read X's rolling_window: single_solve in A would change
    that, so it is not written and S1 is named."""
    design, stages = plan_design_modes({"A": "separate_dispatch", "Z": "within_solve"}, {"X": "rolling_window"},
                                       ["A"], {"S1": ["A"], "S3": ["X", "A", "Z"]})
    assert design.writes == {} and design.unmet == {}
    assert stages.writes == {} and stages.unmet == {"S1": ("A", "single_solve")}
