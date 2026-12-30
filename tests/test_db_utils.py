"""``tests.db_utils.new_db`` writes the rows of a small model straight into the tables of its copy of the fixture.  What stands there must be what
``spinedb_api.import_data`` writes, and what is more than new rows is left to it."""
from __future__ import annotations

import sqlite3

import pytest

from tests.db_utils import FIXTURES, _import, _insert, b64, new_db, stored_values
from tests.engine._unit_db import add_override_alternative
from flextool.update_flextool.db_handle import open_database_mapping

pytestmark = pytest.mark.dev_tools


def _rows() -> dict:
    """Entities of one and of several dimensions (the relationship first, one entity of the fixture), a member of a value list, a number, a map, a yes / no
    and a null, an entity that is switched off, and a scenario of two alternatives."""
    rows: dict = {section: [] for section in ("alternatives", "entities", "entity_alternatives", "parameter_values", "scenarios", "scenario_alternatives")}
    add_override_alternative(rows, "mine", [
        ["node", "A", "node_type", b64("balance")], ["node", "A", "inflow", b64(-80.0)], ["node", "A", "penalty_up", b64(None)],
        ["unit__outputNode", ["u", "A"], "other_operational_cost", b64({"index_type": "str", "index_name": "period", "data": [["p2020", 3.0]]})],
        ["unit", "coal_plant", "entity_alternative.active", False]], ["init"],
        entities=[["unit__outputNode", ["u", "A"], None], ["node", "A", None], ["unit", "u", None], ["node", "west", None], ["group", "g", None], ["group__node", ["g", "A"], None]])
    return rows


def _tables(url: str) -> dict:
    connection = sqlite3.connect(url.removeprefix("sqlite:///"))
    try:
        tables = [name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return {name: connection.execute(f'SELECT {"id, comment, user" if name == "commit" else "*"} FROM "{name}"').fetchall() for name in tables}
    finally:
        connection.close()


def test_the_rows_stand_in_the_tables_as_an_import_writes_them(tmp_path) -> None:
    fixture, rows = FIXTURES / "tests.json", _rows()
    direct, imported = new_db(tmp_path / "direct.sqlite", fixture), new_db(tmp_path / "imported.sqlite", fixture)
    before = _tables(direct)
    assert _insert(tmp_path / "direct.sqlite", rows)
    with open_database_mapping(imported) as db:
        _import(db, rows)
    tables = _tables(direct)
    assert tables == _tables(imported)
    assert {name: len(tables[name]) - len(before[name]) for name in tables if tables[name] != before[name]} == {
        "commit": 1, "alternative": 1, "scenario": 1, "scenario_alternative": 2, "entity": 5, "entity_element": 4, "entity_alternative": 4, "parameter_value": 4}


def test_what_is_more_than_new_rows_is_left_to_spine(tmp_path) -> None:
    """A second value for a parameter replaces the first; a choice that the parameter does not have and an unknown entity are refused."""
    rows = {"alternatives": ["a"], "entities": [["node", "A", None]], "parameter_values": [["node", "A", "inflow", b64(-80.0), "a"]]}
    url = new_db(tmp_path / "db.sqlite", **rows)
    more = {"parameter_values": [["node", "A", "inflow", b64(-90.0), "a"]]}
    assert not _insert(tmp_path / "db.sqlite", more)
    with open_database_mapping(url) as db:
        _import(db, more)
    assert {key[1:3]: value for key, value in stored_values(url).items() if key[1] == ("A",)} == {(("A",), "inflow"): -90.0}
    for wrong, says in ((["node", "A", "node_type", b64("a lake"), "a"], "a lake"), (["node", "B", "inflow", b64(1.0), "a"], "B")):
        with pytest.raises(RuntimeError, match=says):
            new_db(tmp_path / "wrong.sqlite", **{**rows, "parameter_values": [wrong]})
