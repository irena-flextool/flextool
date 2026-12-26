"""``make_db``: a fixture with exactly the rows of the override on top.

``make_db`` copies the database of the fixture and imports the override into the copy.  The rows below are written out by
hand; the copy must hold the same as the whole fixture imported with them, and so must a fixture that a test changes
(``mutate``), which is imported whole.
"""
from __future__ import annotations

import json

import pytest

from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import new_db
from tests.engine._unit_db import BASE_FIXTURE_JSON, add_override_alternative, b64, make_db

VALUES = [["node", "west", "inflow", b64(-500.0, "float")],
          ["unit", "u_new", "existing", b64(10.0, "float")]]
ENTITIES = [["node", "n_new", "A new node."], ["unit", "u_new", None], ["connection", "c_new", None],
            ["commodity", "k_new", None], ["unit__outputNode", ["u_new", "n_new"], None]]
CHAIN = ["init", "west", "coal"]

#: The rows appended to tests.json, written out by hand.
APPENDED = {
    "alternatives": [["ov", ""]],
    "entities": ENTITIES,
    "entity_alternatives": [["node", ["n_new"], "ov", True], ["unit", ["u_new"], "ov", True],
                            ["connection", ["c_new"], "ov", True]],
    "parameter_values": [["node", "west", "inflow", b64(-500.0, "float"), "ov"],
                         ["unit", "u_new", "existing", b64(10.0, "float"), "ov"]],
    "scenarios": [["ov_test", False, ""]],
    "scenario_alternatives": [["ov_test", "init", "west"], ["ov_test", "west", "coal"], ["ov_test", "coal", "ov"],
                              ["ov_test", "ov", None]],
}


def _expected() -> dict:
    data = json.loads(BASE_FIXTURE_JSON.read_text())
    for key, rows in APPENDED.items():
        data[key].extend(json.loads(json.dumps(rows)))
    return data


def _content(url: str) -> dict:
    """The alternatives, entities, activities, stored values and scenarios of the database, in no order."""
    with open_database_mapping(url) as db:
        return {
            "alternatives": sorted(a["name"] for a in db.get_items("alternative")),
            "entities": sorted((e["entity_class_name"], e["entity_byname"], e["description"] or "")
                               for e in db.get_items("entity")),
            "active": sorted((e["entity_class_name"], e["entity_byname"], e["alternative_name"], e["active"])
                             for e in db.get_items("entity_alternative")),
            "values": sorted((v["entity_class_name"], v["entity_byname"], v["parameter_definition_name"],
                              v["alternative_name"], v["type"], v["value"]) for v in db.get_items("parameter_value")),
            "scenarios": sorted((s["scenario_name"], s["rank"], s["alternative_name"])
                                for s in db.get_items("scenario_alternative")),
        }


@pytest.mark.parametrize("mutate", [None, lambda data: None], ids=["copied", "imported_whole"])
def test_make_db_is_the_fixture_with_the_override_rows(tmp_path_factory, tmp_path, mutate) -> None:
    url, scenario = make_db(tmp_path_factory, alt="ov", values=VALUES, base_chain=CHAIN, entities=ENTITIES, mutate=mutate)
    assert scenario == "ov_test"
    got = _content(url)
    assert got == _content(new_db(tmp_path / "whole.sqlite", _expected()))
    assert [row for row in got["scenarios"] if row[0] == "ov_test"] == [
        ("ov_test", 1, "init"), ("ov_test", 2, "west"), ("ov_test", 3, "coal"), ("ov_test", 4, "ov")]
    assert ("unit", ("u_new",), "ov", True) in got["active"]


def test_a_second_database_does_not_hold_the_override_of_the_first(tmp_path_factory) -> None:
    make_db(tmp_path_factory, alt="first", values=VALUES[:1], base_chain=CHAIN)
    url, _scenario = make_db(tmp_path_factory, alt="second", values=[], base_chain=CHAIN)
    names = _content(url)["alternatives"]
    assert "second" in names and "first" not in names


def test_add_override_alternative_is_the_same_data() -> None:
    data = json.loads(BASE_FIXTURE_JSON.read_text())
    assert add_override_alternative(data, "ov", VALUES, CHAIN, ENTITIES) == "ov_test"
    assert data == _expected()


def test_without_entities_only_the_alternative_values_and_scenario() -> None:
    data = json.loads(BASE_FIXTURE_JSON.read_text())
    before = json.loads(BASE_FIXTURE_JSON.read_text())
    add_override_alternative(data, "solo", [], ["init"])
    assert data["entities"] == before["entities"]
    assert data["entity_alternatives"] == before["entity_alternatives"]
    assert data["parameter_values"] == before["parameter_values"]
    assert data["alternatives"][-1] == ["solo", ""]
    assert data["scenario_alternatives"][-2:] == [["solo_test", "init", "solo"], ["solo_test", "solo", None]]
