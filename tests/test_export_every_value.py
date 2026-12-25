"""The Excel export writes every value of the database or stops with a message that names what it cannot write.

The export reads every sheet back as the import does and compares the values
(``export_to_tabular/workbook_check.py``).  The sheets follow the type lists of the parameter definitions.  A database that FlexTool 4.8.1 or older upgraded from an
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


def _tier(**facets) -> Map:
    return Map(list(facets), list(facets.values()))


#: Ladders as the documentation allows them: the last tier may leave out its quantity.  In the workbook that is a blank
#: cell, which the import reads as a null; both mean unlimited (``docs/reference/commodities.md``).
_LADDER = _map("tier", {"1": _tier(price=20.0, quantity=100.0), "2": _tier(price=30.0)})
_READ_LADDER = {"1": {"price": 20.0, "quantity": 100.0}, "2": {"price": 30.0, "quantity": None}}
LADDERS = [
    ("commodity", ("gas",), "price_ladder_annual", _LADDER),
    ("commodity", ("oil",), "price_ladder_annual", _map("period", {"p1": _LADDER, "p2": _LADDER})),
    ("commodity", ("gas",), "price_ladder_cumulative", _LADDER),
    ("constraint", ("c",), "fee_above", _LADDER),
]


def test_a_ladder_tier_without_a_quantity_goes_through_the_workbook_and_again(schema_db_url, tmp_path) -> None:
    """The first import turns the missing quantity into a null; the database with the null exports as well."""
    want = {(cls, byname, name): {"p1": _READ_LADDER, "p2": _READ_LADDER} if byname == ("oil",) else _READ_LADDER
            for cls, byname, name, _value in LADDERS}
    assert _round_trip(_database(tmp_path, schema_db_url, LADDERS), tmp_path, schema_db_url) == want
    again = tmp_path / "again"
    again.mkdir()
    assert _round_trip(f"sqlite:///{(tmp_path / 'target.sqlite').as_posix()}", again, schema_db_url) == want


def test_an_empty_text_comes_back(schema_db_url, tmp_path) -> None:
    """In the workbook it is ``(empty)`` in the text column: a blank cell is no value."""
    values = [("node", ("n1",), "unit_of_measure", ""), ("node", ("n2",), "unit_of_measure", "kg"),
              ("solve", ("s1",), "solver_arguments", _map("argument", {"a": "", "b": "x"}))]
    assert _round_trip(_database(tmp_path, schema_db_url, values), tmp_path, schema_db_url) == _expected(values)


def test_a_text_that_reads_as_a_number_stays_a_text(schema_db_url, tmp_path) -> None:
    """The solver option 10800 stored as text, and a timeset named 2030.  Beside a number of the same parameter the column
    takes numbers and texts, and the import would read a number: the export names the text."""
    values = [("solve", ("s1",), "solver_arguments", _map("argument", {"solver": "ipm", "time_limit": "10800"})),
              ("solve", ("s1",), "period_timeset", _map("period", {"p1": "2030"}))]
    assert _round_trip(_database(tmp_path, schema_db_url, values), tmp_path, schema_db_url) == _expected(values)
    folder = tmp_path / "beside"
    folder.mkdir()
    number = ("solve", ("s2",), "solver_arguments", _map("argument", {"threads": 4.0}))
    message = _refused(_database(folder, schema_db_url, [*values, number]), folder)
    assert message.startswith("The workbook cannot hold 1 value of the database, so it is not written: solve s1 "
                              "solver_arguments in alternative base (a map with 1 index level and the text '10800', which "
                              "a column that also has numbers gives back as a number).")


def test_a_period_and_time_fee_comes_back_beside_a_deeper_map(schema_db_url, tmp_path) -> None:
    """A fee takes no map of 3 levels that is not a ladder: the export names that one, not the valid fee."""
    valid = ("constraint", ("c1",), "fee_above", _PERIOD_TIME)
    assert _round_trip(_database(tmp_path, schema_db_url, [valid]), tmp_path, schema_db_url) == _expected([valid])
    folder = tmp_path / "beside"
    folder.mkdir()
    message = _refused(_database(folder, schema_db_url, [valid, ("constraint", ("c2",), "fee_above", _STOCHASTIC)]), folder)
    assert message.startswith("The workbook cannot hold 1 value of the database, so it is not written: constraint c2 "
                              "fee_above in alternative base (a map with 3 index levels).  constraint fee_above takes a "
                              "constant, or a map with 1 or 2 index levels, or a tier ladder")


def _refused(url: str, folder: Path) -> str:
    """The message of the refused export of *url*, which writes no file."""
    with pytest.raises(UnexportableValueError) as refused:
        export_to_excel(url, str(folder / "book.xlsx"), verbose=False)
    assert not (folder / "book.xlsx").exists()
    return str(refused.value)


_FOUR = _map("period", {"p1": _STOCHASTIC})


@pytest.mark.parametrize(("value", "kind"), [
    (("node", ("n1",), "penalty_up", _map("period", {"p1": 1.0, "p2": _time(3.0, 4.0)})),
     "a map whose branches differ in depth"),
    (("node", ("n1",), "penalty_up", _map("period", {"p1": None, "p2": _time(3.0, 4.0)})),
     "a map with a null in place of a whole branch"),
    # Beside a 3-level map on the same sheet; without a check the 3-level one was lost with it.
    (("node", ("n1",), "penalty_up", _FOUR), "a map with 4 index levels"),
    # In a column of numbers the first element came back as the number 1.
    (("node", ("n1",), "penalty_up", Array([1.0, 2.0])), "an array"),
    # No cell holds a map; the writer stopped with "Cannot convert ... to Excel".
    (("solve", ("s1",), "invest_periods", _STOCHASTIC), "a map with 3 index levels"),
    # The import strips a cell, and reads the text of a marker as what it stands for.
    (("node", ("n1",), "unit_of_measure", " kg"), "a text with a space at its start or end"),
    (("node", ("n1",), "unit_of_measure", "(null)"),
     "the text (null), which stands for a value without cells in a workbook"),
], ids=lambda x: x if isinstance(x, str) else "")
def test_a_value_the_import_would_not_give_back_stops_the_export(schema_db_url, tmp_path, value, kind) -> None:
    """Alone it is named, with what its parameter takes; the valid value beside it is not."""
    cls, byname, name, _value = value
    message = _refused(_database(tmp_path, schema_db_url, [value, ("node", ("n2",), "penalty_up", _STOCHASTIC)]), tmp_path)
    assert message.startswith("The workbook cannot hold 1 value of the database, so it is not written: "
                              f"{cls} {byname[0]} {name} in alternative base ({kind}).  {cls} {name} takes ")
    assert message.endswith("Correct or remove the value in the database and export again.")


def test_a_text_with_a_control_character_stops_the_export(schema_db_url, tmp_path) -> None:
    message = _refused(_database(tmp_path, schema_db_url, [("node", ("n1",), "unit_of_measure", "k\x07g")]), tmp_path)
    assert "node n1 unit_of_measure in alternative base (a text)" in message


def _at_version(url: str, version: int) -> str:
    with open_database_mapping(url) as db:
        raw, kind = to_database(float(version))
        db.update_parameter_definition(id=db.get_item("parameter_definition", entity_class_name="model",
                                                      name="version")["id"], default_value=raw, default_type=kind)
        db.commit_session("an older version")
    return url


def test_a_parameter_with_another_name_since_asks_for_the_upgrade(schema_db_url, tmp_path, monkeypatch) -> None:
    """The discount rate of data version 81 was ``model.inflation_rate``, a name no sheet lists: the export command
    ends with the message, without a workbook.  Nothing is to be corrected in the database."""
    url = _at_version(_database(tmp_path, schema_db_url, [("model", ("m",), "inflation_rate", 0.02)],
                                definitions=(("model", "inflation_rate"),)), 81)
    monkeypatch.setattr(sys, "argv", ["cmd_export_to_tabular", url, str(tmp_path / "book.xlsx")])
    with pytest.raises(SystemExit) as ended:
        cmd_export_to_tabular.main()
    assert str(ended.value) == (
        "The workbook cannot hold 1 value of the database, so it is not written: model m inflation_rate in alternative "
        "base (a number).  model inflation_rate is social_discount_rate since data version 82.  The database is at data "
        f"version 81, this FlexTool at {FLEXTOOL_DB_VERSION}: upgrade the database first (flextool-migrate-database), "
        "then export it.")
    assert not (tmp_path / "book.xlsx").exists()


def test_the_upgrade_is_not_the_advice_where_it_does_not_help(schema_db_url, tmp_path) -> None:
    """Also at an older version: a value of a type its parameter does not take.  A parameter of the user's own, which
    the solve sheets do not list, gets the upgrade only as the case of an old FlexTool parameter."""
    wrong = ("node", ("n1",), "penalty_up", Array([1.0, 2.0]))
    message = _refused(_at_version(_database(tmp_path, schema_db_url, [wrong]), 89), tmp_path)
    assert "node penalty_up takes a constant" in message and "upgrade" not in message
    own, definitions = ("solve", ("s1",), "my_note", "x"), (("solve", "my_note"),)
    current, older = tmp_path / "current", tmp_path / "older"
    current.mkdir()
    older.mkdir()
    message = _refused(_database(current, schema_db_url, [own], definitions=definitions), current)
    assert "solve my_note is no parameter of FlexTool.  Correct or remove the value" in message
    message = _refused(_at_version(_database(older, schema_db_url, [own], definitions=definitions), 89), older)
    assert "If it was one at the data version of the database" in message
    assert message.endswith("Correct or remove the value in the database and export again.")


def _samples(cls: str, name: str, types, choice: str | None) -> dict[str, object]:
    """``{alternative: value}``: a value of each type the schema gives a parameter, with a null and an ``inf`` in the
    maps, and the ladders with a tier without a quantity."""
    from flextool.engine.input._param_shapes import STOCHASTIC_TIME_PARAMS
    from flextool.export_to_tabular.sheet_config import _ladder_kind

    text = {"fixes": "group", "solver_arguments": "x"}.get(name, "yes" if name.endswith("periods") else None)
    a, b, inf = (text, text, text) if text else (1.5, 0.1 + 0.2, float("inf"))
    ladder = _ladder_kind(cls, name)
    out: dict[str, object] = {}
    if ladder is not None:
        out = {"ladder": _LADDER, "ladder_null": _map("tier", {"1": _tier(price=30.0, quantity=None)})}
        if ("map", 3) in types:
            out["ladder_period"] = _map("period", {"p1": _LADDER})
    if ladder == "only":
        return out
    samples = {("float", 0): 0.1 + 0.2, ("str", 0): choice or "a text", ("array", 0): Array(["p1", "p2"]),
               ("map", 1): _map("period", {"p1": a, "p2": None, "p3": inf}),
               ("map", 2): _map("period", {"p1": _time(a, b), "p2": _time(b, None)}),
               ("map", 3): _map("forecast", {"low": _map("branch_time", {"t1": _time(a, None)})}),
               ("map", 4): _map("period", {"p1": _map("branch", {"b": _map("time_start", {"t1": _time(1.0, 0.5)})})})}
    for i, (key, value) in enumerate(samples.items()):
        if key in types and not (key == ("map", 3) and ladder and (cls, name) not in STOCHASTIC_TIME_PARAMS):
            out[f"type{i}"] = value
    return out | {"null": None}


def test_a_value_of_every_type_of_every_parameter_is_exported(schema_db_url, tmp_path) -> None:
    """No valid value is refused: the check reads each one back as it is stored."""
    from flextool.update_flextool.shipped_schema import shipped_schema

    path = tmp_path / "source.sqlite"
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), path)
    url = f"sqlite:///{path.as_posix()}"
    count, alternatives = 0, set()
    with open_database_mapping(url) as db:
        choices: dict[str, str] = {}
        for item in db.get_items("list_value"):
            choices.setdefault(item["parameter_value_list_name"], item["parsed_value"])
        lists = {(d["entity_class_name"], d["name"]): d["parameter_value_list_name"]
                 for d in db.get_items("parameter_definition")}
        for (cls, name), types in sorted(shipped_schema().value_types.items()):
            if (cls, name) == ("model", "version"):
                continue
            dimensions = db.get_item("entity_class", name=cls)["dimension_name_list"] or (cls,)
            byname = tuple("up" if d == "upDown" else f"{d}_1" for d in dimensions)
            for entity_class, element in (*((d, (e,)) for d, e in zip(dimensions, byname)), (cls, byname)):
                if not db.get_item("entity", entity_class_name=entity_class, entity_byname=element):
                    db.add_entity(entity_class_name=entity_class, entity_byname=element)
            for alternative, value in _samples(cls, name, set(types), choices.get(lists[(cls, name)])).items():
                if alternative not in alternatives:
                    alternatives.add(alternative)
                    db.add_alternative(name=alternative)
                raw, kind = to_database(value)
                db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                                       alternative_name=alternative, value=raw, type=kind)
                count += 1
        db.commit_session("a value of every type")
    assert count > 2 * len(shipped_schema().value_types)  # a null and more
    export_to_excel(url, str(tmp_path / "book.xlsx"), verbose=False)
    assert (tmp_path / "book.xlsx").exists()


def test_a_parameter_left_out_by_the_chosen_groups_is_not_missing(schema_db_url, tmp_path) -> None:
    """``co2_price`` is in the group *emission*: an export of *basics* leaves it out as asked."""
    url = _database(tmp_path, schema_db_url, [("group", ("g",), "co2_price", 20.0), ("node", ("n1",), "inflow", 1.0)])
    export_to_excel(url, str(tmp_path / "book.xlsx"), include_groups=["basics"], verbose=False)
    assert (tmp_path / "book.xlsx").exists()
