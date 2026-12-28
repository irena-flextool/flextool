"""The shared test helpers: packed values, a fixture with an override, the comparison of values and of LPs.

``make_db``: a fixture with exactly the rows of the override on top.

``make_db`` copies the database of the fixture and imports the override into the copy.  The rows below are written out by
hand; the copy must hold the same as the whole fixture imported with them, and so must a fixture that a test changes
(``mutate``), which is imported whole.
"""
from __future__ import annotations

import base64
import json
import types

import pytest
from spinedb_api import Array, Map

from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import b64_map, new_db, plain
from tests.engine._lp_rows import assert_same_lp, lp_by_name, row_bounds, row_terms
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


@pytest.mark.parametrize("packed, text, kind", [
    (b64(5), "5.0", "float"), (b64(0.4, "float"), "0.4", "float"), (b64("linear"), '"linear"', "str"),
    (b64(True), "true", "bool"), (b64(None), "null", None), (b64(["p1", "p2"]), '{"value_type": "str", "data": ["p1", "p2"]}', "array"),
    (b64({"index_type": "str", "data": [["p1", 2.0]]}), '{"index_type": "str", "data": [["p1", 2.0]]}', "map"),
    (b64_map({"p1": 2.0}), '{"index_type": "str", "index_name": "period", "data": [["p1", 2.0]]}', "map"),
    (b64_map({"t1": 2.0}, None), '{"index_type": "str", "data": [["t1", 2.0]]}', "map"),
], ids=["int", "given_type", "text", "yes_no", "null", "texts", "map", "named_map", "unnamed_map"])
def test_a_value_is_packed_as_the_fixtures_pack_it(packed, text, kind) -> None:
    assert [base64.b64decode(packed[0]).decode(), packed[1]] == [text, kind]


def test_values_that_differ_in_an_index_name_only_are_not_equal() -> None:
    def tiers(index_name: str) -> Map:
        return Map(["1", "2"], [10.0, 20.0], index_name=index_name)

    assert plain(tiers("tier")) == ("tier", (("1", 10.0), ("2", 20.0)))
    assert plain(tiers("tier")) != plain(tiers("period"))
    assert plain(Map(["p1"], [tiers("tier")])) != plain(Map(["p1"], [tiers("period")]))
    assert plain(Array(["a", "b"])) == ("array", ("a", "b"))


#: min x + 2 y, x + 3 y >= 4 (row ``r``), 0 <= x <= 5, y in {0, 1}.
LP = {"row_names": ["r"], "col_names": ["x", "y"], "col_ptr": [0, 1, 2], "row_idx": [0, 0], "val": [1.0, 3.0],
      "row_lb": [4.0], "row_ub": [float("inf")], "sense_char": [">"], "col_obj": [1.0, 2.0], "col_lb": [0.0, 0.0],
      "col_ub": [5.0, 1.0], "col_int": [False, True], "n_cols": 2}


def _problem(**changed):
    return types.SimpleNamespace(canonicalise=lambda: types.SimpleNamespace(**{**LP, **changed}))


def test_the_rows_and_columns_of_an_lp_by_name() -> None:
    """cap[a,p1]: x >= 4;  cap[b,p1]: 0 <= 2 y <= 7;  bal[a]: 3 x + 5 y <= 9;  cap[b,p2]: 0 <= 8."""
    inf = float("inf")
    pb = _problem(row_names=["cap[a,p1]", "cap[b,p1]", "bal[a]", "cap[b,p2]"], col_ptr=[0, 2, 4],
                  row_idx=[0, 2, 1, 2], val=[1.0, 3.0, 2.0, 5.0], row_lb=[4.0, 0.0, -inf, 0.0],
                  row_ub=[inf, 7.0, 9.0, 8.0])
    assert lp_by_name(pb) == (
        {"cap[a,p1]": [4.0, inf, {"x": 1.0}], "cap[b,p1]": [0.0, 7.0, {"y": 2.0}],
         "bal[a]": [-inf, 9.0, {"x": 3.0, "y": 5.0}], "cap[b,p2]": [0.0, 8.0, {}]},
        {"x": (0.0, 5.0, 1.0), "y": (0.0, 1.0, 2.0)})
    assert row_terms(pb, "cap") == {"cap[a,p1]": {"x": 1.0}, "cap[b,p1]": {"y": 2.0}, "cap[b,p2]": {}}
    assert row_terms(pb, "bal", "a") == {"bal[a]": {"x": 3.0, "y": 5.0}}
    assert row_bounds(pb, "cap", "b,") == {"cap[b,p1]": (0.0, 7.0), "cap[b,p2]": (0.0, 8.0)}


def test_the_same_lp() -> None:
    assert_same_lp(_problem(), _problem())


@pytest.mark.parametrize("changed", [
    {"row_names": ["q"]}, {"col_names": ["y", "x"]}, {"col_ptr": [0, 2, 2]}, {"row_idx": [0, 1]}, {"val": [1.0, 3.5]},
    {"row_lb": [4.5]}, {"row_ub": [9.0]}, {"sense_char": ["="]}, {"col_obj": [1.0, 2.5]}, {"col_lb": [0.0, 1.0]},
    {"col_ub": [6.0, 1.0]}, {"col_int": [False, False]}], ids=lambda changed: next(iter(changed)))
def test_an_lp_that_differs_in_one_place(changed) -> None:
    with pytest.raises(AssertionError, match=next(iter(changed))):
        assert_same_lp(_problem(), _problem(**changed))
