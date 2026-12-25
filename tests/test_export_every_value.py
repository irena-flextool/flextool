"""The Excel export writes every value of the database or stops with a message that names what it cannot write.

The sheets follow the type lists of the parameter definitions.  A database that FlexTool 4.8.1 or older upgraded from an
old version has definitions without a type list (which takes any type) and with a list that lacks the larger maps; a
value of such a parameter was on no sheet, and the export said nothing.  The databases here are the shipped schema with
the type lists of such a database; an expected value is the one stored before the export.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import openpyxl
import pytest
from spinedb_api import Array, Map, from_database, to_database

from flextool.cli import cmd_export_to_tabular
from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.export_to_tabular.sheet_config import UnexportableValueError
from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping


def _map(name: str, entries: dict) -> Map:
    return Map(list(entries), list(entries.values()), index_name=name)


def _time(*values: float) -> Map:
    return _map("time", {f"t{i}": v for i, v in enumerate(values, start=1)})


_PERIOD_TIME = _map("period", {"p1": _time(1.0, 2.0), "p2": _time(3.0, 4.0)})
_STOCHASTIC = _map("forecast", {"low": _map("branch_time", {"t1": _time(5.0, 6.0)}),
                                "high": _map("branch_time", {"t1": _time(7.0, 8.0)})})
_PRE_BUILT = "constraint_cumulative_pre_built_capacity_coeff"
#: The definitions an upgraded database had without a type list, each with a value.
UNTYPED = [
    ("reserve__upDown__group", ("r", "up", "g"), "reserve_duration", 2.0),
    ("group", ("g",), "use_for_representative_periods", "yes"),
    ("timeset", ("ts",), "timeset_weights", _map("timestep", {"t1": 1.5, "t2": 0.5})),
    ("unit", ("u",), _PRE_BUILT, _map("constraint", {"c": 2.0})),
    ("connection", ("k",), _PRE_BUILT, _map("constraint", {"c": 3.0})),
    ("storage", ("s",), "constraint_energy_cumulative_pre_built_capacity_coeff", _map("constraint", {"c": 4.0})),
]
#: Definitions whose list had only the number and the one-level map, with a value of each larger shape.
SHORT = [
    ("node", ("n1",), "penalty_up", _PERIOD_TIME), ("node", ("n2",), "penalty_up", _STOCHASTIC),
    ("group", ("g",), "co2_price", _PERIOD_TIME),
    ("unit__inputNode", ("u", "n1"), "other_operational_cost", _PERIOD_TIME),
    ("unit__outputNode", ("u", "n2"), "other_operational_cost", _PERIOD_TIME),
]


def _database(folder: Path, schema_db_url: str, values: list, types: dict | None = None,
              definitions: tuple = ()) -> str:
    """The shipped schema with the type lists *types* ``{(class, parameter): list}``, the *definitions* ``(class,
    parameter)`` added without one, and *values* in alternative ``base``."""
    path = folder / "source.sqlite"
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), path)
    url = f"sqlite:///{path.as_posix()}"
    with open_database_mapping(url) as db:
        for (cls, name), type_list in (types or {}).items():
            pdef = db.get_item("parameter_definition", entity_class_name=cls, name=name)
            db.update_parameter_definition(id=pdef["id"], parameter_type_list=type_list)
        for cls, name in definitions:
            db.add_parameter_definition(entity_class_name=cls, name=name)
        for cls, byname, name, value in values:
            dimensions = db.get_item("entity_class", name=cls)["dimension_name_list"] or (cls,)
            for entity_class, element in zip(dimensions, byname):
                if not db.get_item("entity", entity_class_name=entity_class, name=element):
                    db.add_entity(entity_class_name=entity_class, name=element)
            if not db.get_item("entity", entity_class_name=cls, entity_byname=byname):
                db.add_entity(entity_class_name=cls, entity_byname=byname)
            raw, kind = to_database(value)
            db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                                   alternative_name="base", value=raw, type=kind)
        db.commit_session("source")
        for (cls, name), type_list in (types or {}).items():
            pdef = db.get_item("parameter_definition", entity_class_name=cls, name=name)
            assert set(pdef["parameter_type_list"] or ()) == set(type_list)
    return url


def _plain(value):
    if isinstance(value, Map):
        return {str(i): _plain(v) for i, v in zip(value.indexes, value.values)}
    return [_plain(v) for v in value.values] if isinstance(value, Array) else value


def _round_trip(url: str, folder: Path, schema_db_url: str) -> dict:
    workbook, target = folder / "book.xlsx", folder / "target.sqlite"
    export_to_excel(url, str(workbook), verbose=False)
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), target)
    write_sheet_data_to_db(read_self_describing_excel(str(workbook), skip_sheets={"navigate"}),
                           f"sqlite:///{target.as_posix()}", purge_first=True, keep_entities=True)
    with open_database_mapping(f"sqlite:///{target.as_posix()}") as db:
        return {(pv["entity_class_name"], tuple(pv["entity_byname"]), pv["parameter_definition_name"]):
                _plain(from_database(pv["value"], pv["type"])) for pv in db.get_items("parameter_value")}


def _expected(values: list) -> dict:
    return {(cls, byname, name): _plain(value) for cls, byname, name, value in values}


def test_values_of_parameters_without_a_type_list_come_back(schema_db_url, tmp_path) -> None:
    url = _database(tmp_path, schema_db_url, UNTYPED, {(cls, name): () for cls, _byname, name, _value in UNTYPED})
    assert _round_trip(url, tmp_path, schema_db_url) == _expected(UNTYPED)


def test_values_of_a_shape_the_type_list_lacks_come_back(schema_db_url, tmp_path) -> None:
    """``penalty_up`` holds a period + time map on one node and a stochastic map on another: a sheet for each."""
    url = _database(tmp_path, schema_db_url, SHORT,
                    {(cls, name): ("1d_map", "float") for cls, _byname, name, _value in SHORT})
    assert _round_trip(url, tmp_path, schema_db_url) == _expected(SHORT)


def test_a_parameter_without_a_type_list_and_values_has_a_column(schema_db_url, tmp_path) -> None:
    """A place to fill in: text for the yes / no choice, a number for the hours."""
    names = {"group_c": "use_for_representative_periods", "reserve_group_c": "reserve_duration"}
    url = _database(tmp_path, schema_db_url, [], {("group", names["group_c"]): (),
                                                  ("reserve__upDown__group", names["reserve_group_c"]): ()})
    export_to_excel(url, str(tmp_path / "book.xlsx"), verbose=False)
    workbook = openpyxl.load_workbook(tmp_path / "book.xlsx")
    labels = {}
    for sheet, name in names.items():
        rows = list(workbook[sheet].iter_rows(values_only=True))
        types = next(row for row in rows if "data type" in row)
        labels[name] = types[next(row for row in rows if name in row).index(name)]
    assert labels == {"use_for_representative_periods": "string", "reserve_duration": "float"}


_UNEVEN = _map("period", {"p1": 1.0, "p2": _time(3.0, 4.0)})


@pytest.mark.parametrize(("value", "definitions", "named"), [
    # A map whose branches differ in depth fits no sheet's index columns.
    (("node", ("n1",), "penalty_up", _UNEVEN), (), "node n1 penalty_up in alternative base (map with uneven branches)"),
    # The solve sheets list their parameters: one of the user's own is on none.
    (("solve", ("s1",), "my_note", "x"), (("solve", "my_note"),), "solve s1 my_note in alternative base (str)"),
])
def test_a_value_without_a_place_stops_the_export(schema_db_url, tmp_path, value, definitions, named) -> None:
    url = _database(tmp_path, schema_db_url, [value, ("node", ("n2",), "penalty_up", 5.0)], definitions=definitions)
    with pytest.raises(UnexportableValueError) as refused:
        export_to_excel(url, str(tmp_path / "book.xlsx"), verbose=False)
    message = str(refused.value)
    assert message.startswith(f"The workbook has no place for 1 value of the database, so it is not written: {named}.")
    assert "Correct or remove the value in the database" in message
    assert not (tmp_path / "book.xlsx").exists()


def test_a_database_of_an_older_version_is_to_be_upgraded_first(schema_db_url, tmp_path, monkeypatch) -> None:
    """The discount rate of data version 81 was ``model.inflation_rate``, a name no sheet lists: the export command
    ends with the message, without a workbook."""
    url = _database(tmp_path, schema_db_url, [("model", ("m",), "inflation_rate", 0.02)],
                    definitions=(("model", "inflation_rate"),))
    with open_database_mapping(url) as db:
        raw, kind = to_database(81.0)
        db.update_parameter_definition(id=db.get_item("parameter_definition", entity_class_name="model",
                                                      name="version")["id"], default_value=raw, default_type=kind)
        db.commit_session("an older version")
    monkeypatch.setattr(sys, "argv", ["cmd_export_to_tabular", url, str(tmp_path / "book.xlsx")])
    with pytest.raises(SystemExit) as ended:
        cmd_export_to_tabular.main()
    assert "model m inflation_rate in alternative base (float)" in str(ended.value)
    assert (f"The database is at data version 81 and the sheets are for version {FLEXTOOL_DB_VERSION}: upgrade the "
            "database first") in str(ended.value)
    assert not (tmp_path / "book.xlsx").exists()


def test_a_parameter_left_out_by_the_chosen_groups_is_not_missing(schema_db_url, tmp_path) -> None:
    """``co2_price`` is in the group *emission*: an export of *basics* leaves it out as asked."""
    url = _database(tmp_path, schema_db_url, [("group", ("g",), "co2_price", 20.0), ("node", ("n1",), "inflow", 1.0)])
    export_to_excel(url, str(tmp_path / "book.xlsx"), include_groups=["basics"], verbose=False)
    assert (tmp_path / "book.xlsx").exists()
