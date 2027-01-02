"""A nodal-db file that was changed after the conversion: what a Spine database would refuse when it is written is refused when the
file is read, and a file that cannot be opened is described as what it is."""

from __future__ import annotations

import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing

import pytest

from flextool._errors import FlexToolConfigError, InputTooSlowError
from flextool.input_data import UnreadValue, load_input, nodal
from tests.db_utils import new_db
from tests.input_data._nodal import WRITER, change, needs_nodal_db, stopped_writer
from tests.input_data.nodal_files.case import rows

nodal_db = needs_nodal_db()


def _of(cls: str, parameter: str) -> str:
    return (f"parameter_definition_id in (select d.id from parameter_definition_current d join entity_class_current c "
            f"on c.id = d.entity_class_id where c.name = '{cls}' and d.name = '{parameter}')")


def _refused(file, scenario: str | None = "plan") -> str:
    with pytest.raises(FlexToolConfigError) as error:
        load_input(file, scenario) if scenario else load_input(file, alternatives="all")
    return str(error.value)


# -- values outside their list


@pytest.mark.parametrize("value", ["nonsense", "Balance", ""])
def test_a_value_outside_its_list_stops_the_run_and_not_a_load_of_everything(file, value):
    change(file, f"update value_scalar set v_str = '{value}' where {_of('node', 'node_type')}")
    said = _refused(file).split("\n")
    assert said[0] == "Input data found in a parameter could not be read."
    assert said[1] == "Entity class: node" and said[4:6] == ["Parameter: node_type", "Parameter type: str"]
    assert said[6].startswith(f"Reason: '{value}' is not in the value list 'node_type' (") and "balance" in said[6]
    kept = [v.value for v in load_input(file, alternatives="all").values("node", "node_type").stored()]
    assert kept and all(isinstance(v, UnreadValue) and f"'{value}' is not in the value list" in v.problem for v in kept)
    assert kept[0].stored.decode() == f'"{value}"'


def test_a_value_outside_its_list_in_another_scenario_does_not_stop_this_one(file):
    change(file, f"update value_scalar set v_str = 'nonsense' where {_of('node', 'node_type')} and alternative_id in "
                 "(select id from alternative_current where name = 'plan')")
    load_input(file, "forecasts")
    assert "'nonsense' is not in the value list" in _refused(file)


# -- defaults and members of value lists

_DEFAULT = f"update definition_value_scalar set {{}} where {_of('unit', 'efficiency')}"
_MEMBER = "update list_value set {} where v_str = 'balance'"
_THE_DEFAULT = "The default value of parameter 'efficiency' of class 'unit' could not be read: "
_THE_MEMBER = "A member of the value list 'node_type' could not be read: "
_KIND, _CONTENT = "its content is of the kind 'colour', which nodal-db does not have", "its content, or a part of it, is missing"


@pytest.mark.parametrize("statement, says", [
    (_DEFAULT.format("value_kind = 'colour'"), _THE_DEFAULT + _KIND),
    (_DEFAULT.format("v_float = null"), _THE_DEFAULT + _CONTENT),
    (_DEFAULT.format("value_kind = 'duration', v_dur_months = 3"), _THE_DEFAULT + _CONTENT),  # (nodal-db asks for both parts of a value too)
    (_MEMBER.format("value_kind = 'colour'"), _THE_MEMBER + _KIND),
    (_MEMBER.format("v_str = null"), _THE_MEMBER + _CONTENT)])
def test_a_default_or_a_member_that_cannot_be_read_is_what_the_run_names(file, statement, says):
    change(file, statement)
    assert _refused(file) == says


@pytest.mark.parametrize("to, why", [("value_kind = 'colour'", _KIND), ("v_float = null", _CONTENT)])
def test_a_load_of_everything_keeps_why_a_default_cannot_be_read(file, to, why):
    change(file, _DEFAULT.format(to))
    default = load_input(file, alternatives="all").definitions["unit", "efficiency"].default
    assert isinstance(default, UnreadValue) and default.problem == _THE_DEFAULT + why


@pytest.mark.parametrize("to, why", [("value_kind = 'colour'", _KIND), ("v_str = null", _CONTENT)])
def test_a_load_of_everything_does_not_blame_the_value_for_the_member(file, to, why):
    change(file, _MEMBER.format(to))
    data = load_input(file, alternatives="all")
    kept = [v.value.problem for v in data.values("node", "node_type").stored() if isinstance(v.value, UnreadValue)]
    assert kept and all(problem.endswith(f"\nReason: {_THE_MEMBER}{why}") for problem in kept)
    assert "commodity" in [v.value for v in data.values("node", "node_type").stored()]  # (a member that can be read)


def test_a_default_without_content_is_no_default(file):
    """``cleared`` is how nodal-db stores that there is none: not a fault."""
    change(file, _DEFAULT.format("value_kind = 'cleared', v_float = null"))
    assert load_input(file, alternatives="all").definitions["unit", "efficiency"].default is None


# -- what is missing, or stands twice

_ID = "(select id from {}_current where name = '{}')"
_ONE = f"entity_id = (select min(entity_id) from value_scalar where {_of('unit', 'existing')})"
_CLASS = _ID.format("entity_class", "{}")
#: The statements that make the file so, and what the message says is wrong.
NOT_WHOLE = {
    "an alternative of the scenario": (["update scenario_alternative set alternative_id = 987654 where rank = 2 and scenario_id = "
                                        + _ID.format("scenario", "plan")],
                                       "the scenario 'plan' has an alternative that is not in the file (id 987654)"),
    "an element": ([f"update entity_element set element_entity_id = 987654 where position = 2 and entity_id = {_ID.format('entity', 'park__city')}"],
                   "the entity 'park__city' of the class 'unit__outputNode' does not have its elements (unit, node)"),
    "the entity of a value": ([f"update value_scalar set entity_id = 987654 where {_of('unit', 'existing')} and {_ONE}"],
                              "a value of the parameter 'unit.existing' belongs to no entity of the file (id 987654)"),
    "the alternative of a value": ([f"update value_scalar set alternative_id = 987654 where {_of('unit', 'existing')}"],
                                   "a value of the parameter 'unit.existing' belongs to no alternative of the file (id 987654)"),
    "an entity of another class": ([f"update value_scalar set entity_id = {_ID.format('entity', 'city')} where {_of('unit', 'existing')} and {_ONE}"],
                                   "a value of the parameter 'unit.existing' belongs to the entity 'city', which is of another class"),
    "the parameter of a value": ([f"update value_scalar set parameter_definition_id = 987654 where {_of('node', 'node_type')} and entity_id = "
                                  + _ID.format("entity", "city")],
                                 "a value of the entity 'city' belongs to no parameter of the file (id 987654)"),
    "the parameter and the entity of a value": (
        [f"update value_scalar set parameter_definition_id = 987654, entity_id = 987655 where {_of('unit', 'existing')} and {_ONE}"],
        "a value belongs to no parameter of the file (id 987654)"),
    "the parameter of a default": ([f"update definition_value_scalar set parameter_definition_id = 987654 where {_of('unit', 'efficiency')}"],
                                   "a default value belongs to no parameter of the file (id 987654)"),
    "the parameter of a type": ([f"update parameter_type set parameter_definition_id = 987654 where {_of('solve', 'period_timeset')}"],
                                "an allowed type of value belongs to no parameter of the file (id 987654)"),
    "a value list": (["update parameter_definition set parameter_value_list_id = 987654 where name = 'node_type'"],
                     "the value list of the parameter 'node.node_type' is not in the file (id 987654)"),
    "the list of a member": (["update list_value set parameter_value_list_id = 987654 where id = (select min(id) from list_value)"],
                             "a member of a value list is in the file, but not the list itself (id 987654)"),
    "a dimension": (["update entity_class_dimension set dimension_class_id = 987654 where position = 2 and entity_class_id = "
                     + _CLASS.format("unit__outputNode")],
                    "dimension 2 of the class 'unit__outputNode' is no class of the file (id 987654)"),
    "a dimension that is a set": (["update entity_class_dimension set dimension_class_id = null, dimension_class_set_id = 987654 where "
                                   "position = 2 and entity_class_id = " + _CLASS.format("unit__outputNode")],
                                  "dimension 2 of the class 'unit__outputNode' is no set of classes of the file (id 987654)"),
    "a member of a set of classes": (["insert into class_set (id, name, valid_from_commit) values (7, 'things', 1)",
                                      "insert into class_set_member (class_set_id, member_class_id, valid_from_commit) values (7, 987654, 1)"],
                                     "a member of the set of classes 'things' is no class of the file (id 987654)"),
    "the class of a parameter": (["update parameter_definition set entity_class_id = 987654 where name = 'node_type'"],
                                 "the class of the parameter 'node_type' is not in the file (id 987654)"),
    "the class of an entity": (["update entity set entity_class_id = 987654 where name = 'city'"],
                               "the class of the entity 'city' is not in the file (id 987654)"),
    "one of two entities": ([f"update entity_element set element_entity_id = {_ID.format('entity', 'steam')} where element_entity_id = "
                             f"{_ID.format('entity', 'park')} and entity_id = {_ID.format('entity', 'park__city')}"],
                            "the class 'unit__outputNode' has the entity 'steam__city' twice"),
    "one of two defaults": (["drop index one_current_def_scalar",
                             f"insert into definition_value_scalar by name select * exclude (cp, cs) from definition_value_scalar where "
                             f"{_of('unit', 'efficiency')}"],
                            "the parameter 'unit.efficiency' has two default values"),
    "one of two values": (["drop index one_current_scalar",
                           "insert into value_scalar by name select * exclude (ce, cp, ca) from value_scalar where "
                           f"{_of('node', 'node_type')} and entity_id = {_ID.format('entity', 'city')}"],
                          "the parameter 'node.node_type' has two values for the entity 'city' in the alternative 'plan'"),
}


@pytest.mark.parametrize("missing", NOT_WHOLE)
def test_a_file_in_which_something_is_missing_is_refused(file, missing):
    statements, says = NOT_WHOLE[missing]
    change(file, *statements)
    for scenario in ("plan", None):
        assert _refused(file, scenario) == (f"{file} is not in order: {says}. Another program left the file like this. Repair it there, or "
                                            "convert the Spine database again.")


_ACTIVE = "update entity_alternative set {} where entity_id = " + _ID.format("entity", "s1")


@pytest.mark.parametrize("change_to, says", [
    ("entity_id = 987654", "the activity of an entity in the alternative 'low' belongs to no entity of the file (id 987654)"),
    ("alternative_id = 987654", "the activity of the entity 's1' of the class 'sleeper' belongs to no alternative of the file (id 987654)")],
    ids=["the entity", "the alternative"])
def test_what_is_missing_for_an_activity_is_named(file, change_to, says):
    change(file, _ACTIVE.format(change_to) + " and alternative_id = " + _ID.format("alternative", "low"))
    assert _refused(file, None) == (f"{file} is not in order: {says}. Another program left the file like this. Repair it there, or "
                                    "convert the Spine database again.")
    load_input(file, "plan")  # (a run reads what is active, and not these rows)


@pytest.mark.parametrize("scenario", ["plan", None])
def test_a_class_with_a_set_of_classes_as_a_dimension_is_refused(file, scenario):
    """FlexTool's template has none; nodal-db lets a class have one."""
    change(file, "insert into class_set (id, name, valid_from_commit) values (987654, 'things', 1)",
           f"update entity_class_dimension set dimension_class_id = null, dimension_class_set_id = 987654 where position = 2 "
           f"and entity_class_id = {_ID.format('entity_class', 'unit__outputNode')}")
    assert _refused(file, scenario) == (
        f"FlexTool cannot read {file}: dimension 2 of the class 'unit__outputNode' is a set of classes ('things'), which FlexTool does not "
        "have. Give the class a dimension that is one class, or convert the Spine database again.")


# -- NaN


def test_a_nan_is_refused_as_in_a_spine_database_and_an_infinite_number_is_not(file, tmp_path):
    change(file, f"update value_scalar set v_float = 'inf'::double where {_of('unit', 'existing')}")
    load_input(file, "plan")
    change(file, f"update value_scalar set v_float = 'nan'::double where {_of('unit', 'existing')}")
    said = _refused(file)
    assert said.startswith("A value of the input data is NaN (not a number)") and "\nEntity class: unit\n" in said
    spine = new_db(tmp_path / "case.sqlite", **rows())
    with closing(sqlite3.connect(tmp_path / "case.sqlite")) as database, database:
        database.execute("update parameter_value set value = 'NaN' where parameter_definition_id in (select p.id from parameter_definition p "
                         "join entity_class c on c.id = p.entity_class_id where c.name = 'unit' and p.name = 'existing')")
    assert _refused(spine) == said
    kept = [v.value for v in load_input(file, alternatives="all").values("unit", "existing").stored()]
    assert all(v.problem.startswith("A value of the input data is NaN") and v.stored == b"NaN" for v in kept)


# -- the second file that DuckDB keeps, and names and rights


def test_the_changes_of_a_stopped_program_are_read_and_its_files_left_alone(file):
    wal = stopped_writer(file)
    before = file.read_bytes(), wal.read_bytes()
    names = list(load_input(file, alternatives="all", parameters="names").whole.scenarios)
    assert "plan_b" in names and "plan" not in names
    assert (file.read_bytes(), wal.read_bytes()) == before


def test_the_changes_to_another_version_of_the_file_are_named(file, unpacked, tmp_path):
    wal = stopped_writer(file)
    file.write_bytes(unpacked)
    kept = wal.read_bytes()
    wal.unlink()
    change(file, "update scenario set name = 'other' where name = 'up'")  # (a later state of the file)
    wal.write_bytes(kept)
    said = _refused(file)
    assert f"because of the file {wal.name} beside it" in said and f"Move {wal.name} to another folder" in said
    assert "damaged" not in said
    wal.rename(tmp_path / "moved")
    assert "other" in load_input(file, alternatives="all", parameters="names").whole.scenarios


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs file permissions")
def test_a_file_that_may_not_be_read_is_not_called_damaged(file):
    file.chmod(0)
    try:
        said = _refused(file)
    finally:
        file.chmod(0o644)
    assert said.startswith(f"FlexTool may not read {file}: check the permissions") and "damaged" not in said


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs file permissions")
def test_a_link_into_a_folder_that_may_not_be_read(file):
    shut = file.parent / "shut"
    shut.mkdir()
    there = file.rename(shut / "m.duckdb")
    file.symlink_to(there)
    shut.chmod(0)
    try:
        said = _refused(file)
    finally:
        shut.chmod(0o755)
    assert said == (f"FlexTool may not read {there}, to which {file} leads: check the permissions of the file and its folder, and "
                    "whether another program has it open.")


@pytest.mark.parametrize("linked", [False, True], ids=["", "the file behind a link"])
def test_a_file_that_goes_away_just_before_it_is_opened(file, monkeypatch, linked):
    there = file
    if linked:
        there = file.rename(file.with_name("m.duckdb"))
        try:
            file.symlink_to(there)
        except OSError:
            pytest.skip("this system lets the user make no symbolic links")
    opened = nodal_db.open

    def open_too_late(path):
        there.unlink()
        return opened(path)

    monkeypatch.setattr(nodal_db, "open", open_too_late)
    assert _refused(file) == (f"{there}, to which {file} leads, is not there any more." if linked else f"{file} is not there any more.")


@pytest.mark.skipif(sys.platform == "win32", reason="no such file names on Windows")
@pytest.mark.parametrize("name", ["md:x.duckdb", ":memory:"])
def test_a_name_that_duckdb_takes_for_something_else(file, name, monkeypatch):
    monkeypatch.chdir(file.parent)
    file.rename(file.parent / name)
    assert "plan" in load_input(name, alternatives="all", parameters="names").whole.scenarios


@pytest.mark.skipif(sys.platform == "win32", reason="no such file names on Windows")
def test_a_question_mark_in_the_name_is_named(file):
    there = file.rename(file.with_name("ques?tion.duckdb"))
    assert _refused(there) == f"DuckDB cannot open {there}, as its path has a question mark. Rename the file or its folder."


# -- a read that takes too long


def test_a_read_that_does_not_end_stops_at_its_time_limit(file, monkeypatch):
    monkeypatch.setattr(nodal._Load, "_check_defaults", lambda *_: time.sleep(0.8))
    with pytest.raises(InputTooSlowError, match=r"was not read within 0\.5 seconds, so the reading was stopped"):
        load_input(file, "plan", time_limit=0.5)
    change(file, "create table free_again(a integer)")


@pytest.mark.skipif(sys.platform == "win32", reason="a signal to a child process is another thing on Windows")
def test_ctrl_c_ends_a_read_that_waits_for_its_file(file):
    """(That it also ends a query is for nodal-db's own tests.)"""
    code = ("import sys\nfrom flextool.input_data import load_input\nprint('reading', flush=True)\ntry:\n    load_input(sys.argv[1], 'plan')\n"
            "except KeyboardInterrupt:\n    print('stopped', flush=True)\n")
    writer = subprocess.Popen([sys.executable, "-c", WRITER, str(file)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              encoding="utf-8")
    assert writer.stdout.readline() == "open\n"
    process = subprocess.Popen([sys.executable, "-c", code, str(file)], stdout=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        assert process.stdout.readline() == "reading\n"
        time.sleep(2)
        process.send_signal(signal.SIGINT)
        assert process.communicate(timeout=15)[0] == "stopped\n"
    finally:
        process.kill()
        process.wait()
        writer.communicate("\n")
