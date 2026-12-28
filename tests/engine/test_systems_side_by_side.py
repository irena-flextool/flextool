"""The helpers of tests that put several cases in one model tell a mistake instead of passing: a comparison of two systems of
one LP that leaves out a term or compares a system with itself, and a name to be kept apart that no row has."""
from __future__ import annotations

import pytest

from tests.db_utils import named_apart
from tests.engine._lp_rows import assert_same_part, part_of_lp
from tests.engine._solve_copy_models import model_a, side_by_side

INF = float("inf")


def _lp(shared_in_b: float) -> tuple[dict, dict]:
    """Two systems ``_a`` and ``_b``, by hand: a unit each (limit 5, cost 3), whose flows go to the common node ``hub``, and a
    row ``share`` each of its own flow and the flow of the unit ``common``, which belongs to neither."""
    rows: dict = {"balance[hub]": [4.0, 4.0, {"flow[unit_a]": 1.0, "flow[unit_b]": 1.0, "flow[common]": 1.0}]}
    for system, coefficient in (("a", 0.5), ("b", shared_in_b)):
        rows[f"share[row_{system}]"] = [-INF, 0.0, {f"flow[unit_{system}]": 1.0, "flow[common]": coefficient}]
    return rows, {"flow[unit_a]": (0.0, 5.0, 3.0), "flow[unit_b]": (0.0, 5.0, 3.0), "flow[common]": (0.0, 9.0, 7.0)}


def test_a_part_has_every_term_of_its_rows() -> None:
    assert part_of_lp(_lp(0.5), "_a") == (
        {"flow[unit*]": {"balance[hub]": 1.0, "share[row*]": 1.0}, "flow[common]": {"share[row*]": 0.5}},
        {"flow[unit*]": (0.0, 5.0, 3.0)}, {"share[row*]": (-INF, 0.0)})


def test_a_term_on_a_column_of_neither_system_is_compared() -> None:
    assert_same_part(_lp(0.5), "_a", "_b")
    with pytest.raises(AssertionError, match="flow\\[common\\]"):
        assert_same_part(_lp(0.6), "_a", "_b")


def test_a_system_is_not_compared_with_itself() -> None:
    with pytest.raises(AssertionError, match="'_a' is compared with itself"):
        assert_same_part(_lp(0.5), "_a", "_a")


ENTITIES = [["unit", "gen", None], ["unit__outputNode", ["gen", "elec"], None]]
VALUES = [["unit", "gen", "efficiency", ["MC41", "float"]], ["node", "elec", "inflow", ["LTEuMA==", "float"]]]


def test_a_name_to_be_kept_apart_stands_in_a_row() -> None:
    assert named_apart("_x", ENTITIES, VALUES, names=("gen", "elec")) == (
        [["unit", "gen_x", None], ["unit__outputNode", ["gen_x", "elec_x"], None]],
        [["unit", "gen_x", "efficiency", ["MC41", "float"]], ["node", "elec_x", "inflow", ["LTEuMA==", "float"]]])
    with pytest.raises(ValueError, match="no row has the name\\(s\\) elek"):
        named_apart("_x", ENTITIES, VALUES, names=("gen", "elek"))


def test_a_name_of_the_specs_side_by_side_stands_in_each() -> None:
    specs = {"one": model_a("single"), "two": model_a("single")}
    both = side_by_side(specs, ("elec", "gen"))
    assert [row[1] for row in both["entities"] if row[0] in ("node", "unit")] == ["elec_one", "gen_one", "elec_two", "gen_two"]
    assert [row[:2] for row in both["entity_alternatives"]] == [
        ["node", ["elec_one"]], ["unit", ["gen_one"]], ["node", ["elec_two"]], ["unit", ["gen_two"]]]
    with pytest.raises(ValueError, match="no row has the name\\(s\\) gne"):
        side_by_side(specs, ("elec", "gne"))
