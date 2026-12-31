"""``load_input(classes=[...])``: only the entities and values of these classes, and of the classes they are made of, are
read."""

from __future__ import annotations

from pathlib import Path

import pytest

from flextool.input_data import load_input
from tests.db_utils import new_db


@pytest.fixture(scope="module")
def database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Unit u gives to node a (inactive in ``s``) and to node b; both nodes and the unit have a value."""
    path = tmp_path_factory.mktemp("classes") / "a.sqlite"
    new_db(path, alternatives=[("base", "")], scenarios=[("s", True, "")], scenario_alternatives=[("s", "base")],
           entities=[("node", "a", "north"), ("node", "b", None), ("unit", "u", None), ("commodity", "coal", None),
                     ("unit__outputNode", ("u", "a"), None), ("unit__outputNode", ("u", "b"), None)],
           entity_alternatives=[("node", ("a",), "base", False), ("node", ("b",), "base", True),
                                ("unit", ("u",), "base", True), ("unit__outputNode", ("u", "b"), "base", True)],
           parameter_values=[("node", "a", "penalty_up", 1.0, "base"), ("node", "b", "penalty_up", 2.0, "base"),
                             ("unit", "u", "efficiency", 0.5, "base"), ("commodity", "coal", "price", 3.0, "base")])
    return path


def test_the_classes_and_what_they_are_made_of(database: Path) -> None:
    data = load_input(database, "s", classes=["unit__outputNode"])
    assert list(data.entities("unit__outputNode")) == [("u", "b")]
    assert list(data.entities("node")) == [("b",)]
    assert set(data.whole.entities) == {"unit__outputNode", "unit", "node"}
    assert [v.value for v in data.values("node", "penalty_up")] == [2.0]
    assert [v.value for v in data.values("unit", "efficiency")] == [0.5]
    with pytest.raises(KeyError, match="'commodity' were not read"):
        data.entities("commodity")
    with pytest.raises(KeyError, match="'commodity.price' were not read"):
        data.values("commodity", "price")


@pytest.mark.parametrize("ask", [
    lambda whole: whole.entities.get("storage", ()),
    lambda whole: whole.entities["storage"],
    lambda whole: whole.values.get(("timeline", "timestep_duration")),
    lambda whole: whole.storage_alternatives,
    lambda whole: whole.profile_alternatives,
], ids=["get", "item", "values", "storage", "profile"])
def test_what_was_not_read_of_the_whole_database_is_refused(database: Path, ask) -> None:
    """Each was empty, as if the database had none."""
    with pytest.raises(KeyError, match="of '.*' were not read"):
        ask(load_input(database, "s", classes=["node"], parameters="names").whole)
    with pytest.raises(KeyError, match="of '.*' were not read"):
        ask(load_input(database, alternatives="all", classes=["node"]).whole)


def test_what_the_whole_database_lacks_is_empty(database: Path) -> None:
    whole = load_input(database, "s").whole
    assert whole.entities.get("storage", ()) == () and whole.values.get(("timeline", "timestep_duration")) is None
    assert whole.storage_alternatives == {} and whole.profile_alternatives == {}


def test_with_every_alternative_the_details_are_of_these_classes(database: Path) -> None:
    data = load_input(database, alternatives="all", parameters=[("node", "penalty_up")], classes=["node"])
    assert [v.value for v in data.values("node", "penalty_up")] == [1.0, 2.0]
    details = data.whole.details
    assert details.entity_descriptions == {"node": {("a",): "north"}}
    assert details.activity["node"][("a",)] == {"base": False}
    assert details.entity_names == {}


def test_no_classes_leave_the_scenarios_and_definitions(database: Path) -> None:
    data = load_input(database, alternatives="all", classes=[])
    assert dict(data.whole.scenarios) == {"s": ("base",)}
    assert ("node", "penalty_up") in data.definitions
    assert data.whole.entities == {} and data.tables == {}


def test_a_name_that_is_not_there_or_not_read_is_refused(database: Path) -> None:
    with pytest.raises(ValueError, match="no such class: nodes"):
        load_input(database, "s", classes=["nodes"])
    with pytest.raises(ValueError, match="classes whose entities are not read: commodity"):
        load_input(database, "s", classes=["node"], parameters=[("commodity", "price")])
    with pytest.raises(ValueError, match="classes must be None or a list"):
        load_input(database, "s", classes="node")
