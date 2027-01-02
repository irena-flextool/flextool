"""``load_input`` of a nodal-db file gives what it gives for the Spine database that the file was made from, and says what is
wrong with a file in the same words.  The file is stored (``nodal_files/make_case.py`` makes it): the converter is not in CI."""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from flextool import run_record
from flextool._errors import FlexToolConfigError, InputInUseError, InputVersionError
from flextool.input_data import ArrayValue, InputData, MapValue, UnreadValue, _when_free, load_input, load_when_free, nodal
from flextool.run_input import RunInput
from flextool.source_kinds import NODAL, file_state, is_nodal_file, kind_of_file, wal_of
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from tests.db_utils import new_db
from tests.input_data._nodal import PROPERTY, WRITER, change, needs_nodal_db, read_by_flextool, stopped_writer
from tests.input_data._waits import count_the_turns, when_told
from tests.input_data.nodal_files.case import rows

nodal_db = needs_nodal_db()


@pytest.fixture(scope="module")
def pair(tmp_path_factory, unpacked) -> tuple[str, Path]:
    """The Spine database and the nodal-db file with the same contents; the tests only read them."""
    folder = tmp_path_factory.mktemp("pair")
    (folder / "case.duckdb").write_bytes(unpacked)
    return new_db(folder / "case.sqlite", **rows()), folder / "case.duckdb"


def contents(value: object) -> object:
    """A value as plain data with the types of its keys; without the names of the levels, which a nodal-db file has from
    FlexTool's template."""
    if isinstance(value, MapValue):
        return value.key_type, [(key, contents(leaf)) for key, leaf in zip(value.indexes, value.values, strict=True)]
    return (value.value_type, list(value.values)) if isinstance(value, ArrayValue) else value


def asked(read: Callable[[], object]) -> object:
    """What *read* gives, or the message that it was not read."""
    try:
        return read()
    except KeyError as not_read:
        return str(not_read)


def everything(data: InputData) -> dict:
    whole = data.whole
    return {
        "scenario": (data.scenario, data.alternatives),
        "scenarios": dict(whole.scenarios),
        "classes": {c.name: (c.dimensions, c.active_by_default, c.description or None) for c in data.classes.values()},
        "value lists": dict(data.value_lists),
        "definitions": {key: (type(d.default), d.default, d.default_type, d.value_list, d.description or None)
                        for key, d in data.definitions.items()},
        "entities": {name: asked(lambda name=name: list(data.entities(name))) for name in data.classes},
        "values": {key: asked(lambda key=key: [(v.entity, v.alternative, v.type, v.origin, contents(v.value))
                                               for v in data.values(*key).stored()]) for key in data.definitions},
        "whole values": {key: [(v.entity, v.alternative, v.type, contents(v.value)) for v in table.stored()]
                         for key, table in whole.values.items()},
        "profiles": asked(lambda: {k: sorted(v) for k, v in whole.profile_alternatives.items()}),
        "storages": asked(lambda: {k: sorted(v) for k, v in whole.storage_alternatives.items()}),
        "metadata": dict(whole.metadata),
        "details": whole.details and {
            name: getattr(whole.details, name) for name in
            ("version", "alternative_descriptions", "scenario_descriptions", "entity_descriptions", "entity_names", "activity")},
    }


FEW = [("node", "inflow"), "solve"]


@pytest.mark.parametrize("arguments", [
    {"scenario": "up"}, {"scenario": "down"}, {"scenario": "low_only"}, {"scenario": "forecasts"}, {"scenario": "plan"},
    {"alternatives": "all"}, {"scenario": "up", "parameters": FEW}, {"alternatives": "all", "parameters": FEW},
    {"scenario": "up", "parameters": "names"}, {"alternatives": "all", "parameters": "names"},
    {"scenario": "up", "classes": ["farm__sleeper", "node"]}, {"alternatives": "all", "classes": ["farm__sleeper", "node"]},
    {"alternatives": "all", "parameters": "names", "classes": []},
], ids=str)
def test_the_input_is_that_of_the_spine_database(pair, arguments):
    spine, stored = (everything(load_input(source, **arguments)) for source in pair)
    for part, expected in spine.items():
        assert stored[part] == expected, part


def test_the_stored_file_is_up_to_date(pair):
    """Every new data version of FlexTool and every new schema version of nodal-db makes this fail, until the file is made again."""
    try:
        with nodal_db.open(str(pair[1])).reader() as reader:
            found = reader.properties["template_version"]
    except nodal_db.SchemaMismatch as exc:
        found = str(exc)
    assert found == str(FLEXTOOL_DB_VERSION), (
        "The stored nodal-db file is out of date: make it again with tests/input_data/nodal_files/make_case.py, whose first lines "
        "say how. It has to be made again with every FlexTool data version and every schema version of nodal-db.")


def test_the_values_by_hand(pair):
    data = load_input(pair[1], "up")
    got = {key: {v.entity: v.value for v in data.values(*key).stored()} for key in
           (("farm", "plain"), ("node", "inflow"), ("unit", "delay"), ("farm", "three"), ("farm", "load_named"), ("solve", "realized_periods"))}
    assert got["farm", "plain"] == {("b farm",): None}  # (the null of the higher alternative; the other farm is not active)
    assert got["node", "inflow"] == {("west",): -7.0, ("east",): -5.0}
    delay = got["unit", "delay"]["plant",]
    assert (delay.index_name, delay.key_type, delay.indexes, delay.values) == ("delay_hours", "float", [0.5, 2.0], [0.25, 0.75])
    three = got["farm", "three"]["b farm",]
    assert three.indexes == ["z", "a"] and three.values[1].indexes == ["p2", "p1"] and three.values[1].values[0].values == [5.0, 6.0]
    assert got["farm", "load_named"]["b farm",].key_type == "str"  # (a level named "load" of a parameter that is not FlexTool's)
    assert list(got["solve", "realized_periods"]["main",].values) == ["p2", "p1"]
    # s1 is switched off in the higher alternative, which says nothing of s2.
    assert list(data.entities("farm__sleeper")) == [("b farm", "s2")]


def test_the_run_record_gets_the_data_version(pair, monkeypatch):
    noted = {}
    monkeypatch.setattr(run_record, "active", lambda: type("Record", (), {"note_input": lambda self, **facts: noted.update(facts)})())
    load_input(pair[1], "up", parameters="names")
    assert noted == {"db_version": FLEXTOOL_DB_VERSION}


# -- what is refused, with the words of the Spine loader where it refuses the same


@pytest.mark.parametrize("arguments", [
    {"scenario": "no_such"}, {"scenario": "UP"}, {"scenario": "empty"}, {"scenario": "up", "parameters": ["no_such"]},
    {"scenario": "up", "classes": ["no_such"]}, {"scenario": "up", "alternatives": "all"}, {"scenario": "up", "alternatives": "one"},
    {"alternatives": "all", "parameters": ["unit"], "classes": ["node"]}], ids=str)
def test_what_cannot_be_read_is_refused_in_the_same_words(pair, arguments):
    said = []
    for source in pair:
        with pytest.raises((FlexToolConfigError, ValueError)) as error:
            load_input(source, **arguments)
        said.append((type(error.value), str(error.value)))
    assert said[0] == said[1]


def test_a_changed_default_is_refused_before_a_value_is_read(tmp_path, file):
    change(file, "update definition_value_scalar set v_float = 0.5 where valid_to_commit is null and parameter_definition_id in "
                 "(select d.id from parameter_definition_current d join entity_class_current c on c.id = d.entity_class_id "
                 "where c.name = 'unit' and d.name = 'efficiency')", UNREADABLE["a missing value"][0])
    with pytest.raises(FlexToolConfigError, match=r"(?s)1 default that differs from FlexTool's:\n  unit\.efficiency: 0\.5 \(FlexTool: 1\)") as error:
        load_input(file, "up")
    assert "flextool-reset-defaults" not in str(error.value)  # (that command changes Spine databases)
    with pytest.raises(FlexToolConfigError, match="1 default that differs"):
        load_input(file, alternatives="all", purpose="export")
    assert load_input(file, alternatives="all", parameters="names").definitions["unit", "efficiency"].default == 0.5


def test_an_export_that_is_refused_says_so(file):
    """A nodal-db file is made again, not upgraded; ``flextool-reset-defaults`` does not take one."""
    from flextool.export_to_tabular.db_reader import read_database

    change(file, "update definition_value_scalar set v_float = 0.5 where valid_to_commit is null and parameter_definition_id in "
                 "(select d.id from parameter_definition_current d join entity_class_current c on c.id = d.entity_class_id "
                 "where c.name = 'unit' and d.name = 'efficiency')")
    with pytest.raises(FlexToolConfigError) as error:
        read_database(str(file))
    assert str(error.value) == (
        f"{file} was not exported. The input database has 1 default that differs from FlexTool's:\n"
        "  unit.efficiency: 0.5 (FlexTool: 1)\n"
        "A workbook does not carry changed defaults, so the imported model would give other results.\n"
        "To put it right, give the value to the entities that should have it and set the default back to FlexTool's.")
    change(file, PROPERTY.format("90", "template_version"))
    with pytest.raises(FlexToolConfigError) as error:
        read_database(str(file))
    assert str(error.value) == (
        f"{file} was not exported. The input database is at FlexTool data version 90; this FlexTool needs version "
        f"{FLEXTOOL_DB_VERSION}. A nodal-db file cannot be upgraded yet: convert the Spine database again.")


def _of(parameter: str) -> str:
    return f"parameter_definition_id in (select id from parameter_definition_current where name = '{parameter}')"


def _axis(parameter: str, table: str) -> str:
    return f"(select axis1_id from {table} where {_of(parameter)})"


#: What makes a value unreadable: the statement, the parameter, its type and the reason in the message.
UNREADABLE = {
    "another kind of value": (f"update value_scalar set value_kind = 'colour' where {_of('plain')} and value_kind = 'float'",
                              "plain", "colour", "its content is of the kind 'colour', which nodal-db does not have"),
    "a missing value": (f"update value_scalar set v_float = null where {_of('plain')} and value_kind = 'float'",
                        "plain", "float", "its content, or a part of it, is missing"),
    "a text for a number key": (f"update axis_label set label = 'soon' where label = '0.5' and axis_id in {_axis('delay', 'value_array')}",
                                "delay", "map", "could not convert string to float: 'soon'"),
    "too few numbers": (f'update value_array set "values" = [1.0] where {_of("dated")}',
                        "dated", "map", "it does not have as many values as its keys ask for"),
    "a level without keys": (f"update value_array set axis2_id = null where {_of('three')}",
                             "three", "map", "one of its levels has no keys"),
    "too few keys": (f"delete from axis_label where pos = 0 and axis_id in {_axis('texts', 'value_long')}",
                     "texts", "map", "keys of one of its levels are missing, or do not fit together"),
    "a place without a key": (f"update value_long set i1_pos = 9 where i1_pos = 1 and {_of('texts')}",
                              "texts", "map", "a part of it stands at a place for which there is no key"),
    "another kind of a part": (f"update value_long set value_kind = 'colour' where i1_pos = 1 and {_of('texts')}",
                               "texts", "map", "a part of it is of a kind that nodal-db does not have"),
    "another kind of keys": (f"update axis set kind = 'colour' where id in {_axis('texts', 'value_long')}",
                             "texts", "map", "the keys of one of its levels are of a kind that nodal-db does not have"),
    "a missing part": (f"update value_long set v_str = null where i1_pos = 1 and {_of('texts')}",
                       "texts", "map", "its content, or a part of it, is missing"),
}


@pytest.mark.parametrize("case", UNREADABLE)
def test_an_unreadable_value_stops_a_run_and_not_a_load_of_everything(file, case):
    statement, parameter, type_, reason = UNREADABLE[case]
    change(file, statement)
    with pytest.raises(FlexToolConfigError) as error:
        load_input(file, "low_only")
    cls, entity = ("unit", "plant") if parameter == "delay" else ("farm", "b farm")
    lines = str(error.value).split("\n")
    assert lines == ["Input data found in a parameter could not be read.", f"Entity class: {cls}", f"Entity: {entity}",
                     "Alternative: low", f"Parameter: {parameter}", f"Parameter type: {type_}", f"Reason: {reason}"]
    kept = {v.alternative: v.value for v in load_input(file, alternatives="all").values(cls, parameter).stored() if v.entity == (entity,)}["low"]
    assert isinstance(kept, UnreadValue) and kept.problem == str(error.value)


@pytest.mark.parametrize("reason, says", [
    ("missing_axis", "the keys of one of its levels are not in the file"),  # (a foreign key of the file refuses the change)
    ("a word of a later version", "its keys and its content do not fit together")])
def test_a_reason_that_no_change_of_a_file_gives(reason, says):
    with pytest.raises(ValueError, match=f"^{says}$"):
        nodal._broken({"reason": reason, "form": "series", "value_kind": None})


def test_a_key_that_stands_twice(file):
    change(file, f"update axis_label set label = 'p2' where label = 'p1' and axis_id in (select axis1_id from value_long where {_of('period_timeset')})")
    with pytest.raises(FlexToolConfigError, match=r"(?s)^The key 'p2' stands twice in a map .*\nEntity: main\nAlternative: low\nParameter: period_timeset$"):
        load_input(file, "low_only")
    kept = {v.alternative: v.value for v in load_input(file, alternatives="all").values("solve", "period_timeset").stored()}
    assert kept["low"].problem.startswith("The key 'p2' stands twice in a map") and kept["high"].indexes == ["p3"]


@pytest.mark.parametrize("value, key, state, says", [
    ("90", "template_version", "older", r"is at FlexTool data version 90; this FlexTool needs version \d+\. .* convert the Spine database again\."),
    ("9999", "template_version", "newer", r"is at FlexTool data version 9999, newer than this FlexTool .* Update FlexTool"),
    ("new", "template_version", "unreadable", "'new' is no whole number"),
    ("other", "template_name", "no_version", "not a FlexTool database: it has the template 'other', not 'flextool'"),
    ("12", "schema_version", "schema", "has version 12 of nodal-db's schema; this FlexTool reads version 13.* convert the Spine database again"),
    ("14", "schema_version", "schema", "has version 14 of nodal-db's schema; this FlexTool reads version 13. Update FlexTool")])
def test_another_version_stops_before_a_value_is_read(file, value, key, state, says):
    change(file, PROPERTY.format(value, key), UNREADABLE["a missing value"][0])
    with pytest.raises(InputVersionError, match=says) as error:
        load_input(file, "up")
    assert error.value.state == state


def test_another_duckdb_database_is_named(tmp_path):
    change(tmp_path / "other.duckdb", "create table a as select 1 as b")
    with pytest.raises(InputVersionError, match="other.duckdb is a DuckDB database, but not a nodal-db file"):
        load_input(tmp_path / "other.duckdb", "up")


@pytest.mark.parametrize("length", [5000, 1_000_000])
def test_a_damaged_file_is_named(file, unpacked, length):
    file.write_bytes(unpacked[:length])
    with pytest.raises(FlexToolConfigError, match=r"case\.duckdb could not be read: the file is damaged or not complete"):
        load_input(file, "up")


def _opening_raises(monkeypatch, error: Exception) -> None:
    """Each opening of a file ends with the *error*, which no file of a test causes."""
    def reader(**_):
        raise error

    monkeypatch.setattr(nodal_db, "open", lambda _: SimpleNamespace(reader=reader))


def test_a_file_of_a_newer_duckdb_is_named(file, monkeypatch):
    error = nodal_db.VersionTooOld("too old")  # (the version is under a checksum of the file, so a file cannot be changed to have another)
    error.path, error.cause = str(file), "IO Error: Trying to read a database file with version number 1200"
    _opening_raises(monkeypatch, error)
    with pytest.raises(FlexToolConfigError, match=r'was written by another version of DuckDB .*pip install --upgrade "flextool\[nodal\]"'):
        load_input(file, "up")


def test_the_file_is_known_by_its_content(tmp_path, file, pair):
    file.rename(tmp_path / "model.sqlite")
    assert load_input(tmp_path / "model.sqlite", "up").scenario == "up"
    (tmp_path / "spine.duckdb").write_bytes(Path(pair[1]).with_suffix(".sqlite").read_bytes())
    assert load_input(tmp_path / "spine.duckdb", "up").scenario == "up"


def test_without_the_package_the_extra_is_named(file, monkeypatch):
    monkeypatch.setitem(sys.modules, "nodal_db", None)
    with pytest.raises(FlexToolConfigError, match=r'case\.duckdb is a nodal-db file\. .*pip install "flextool\[nodal\]"'):
        load_input(file, "up")


def test_an_old_package_is_named(file, monkeypatch):
    """One without the reading functions: 0.1 is on PyPI."""
    monkeypatch.setattr(nodal_db, "Database", object)
    with pytest.raises(FlexToolConfigError, match=r"version 0\.2 or newer; version \d+\.\d+\.\d+ is installed.*flextool\[nodal\]"):
        load_input(file, "up")


class _OldReader:
    """A reader of a build before the attribute ``problems``, which finds a fault in one of its functions."""

    def __init__(self, reader, function: str) -> None:
        self._reader, self._function = reader, function

    def __getattr__(self, name):
        return self._fault if name == self._function else getattr(self._reader, name)

    def _fault(self, *_):
        error = nodal_db.Inconsistent("the database is inconsistent")
        error.what, error.names, error.keys = "broken_value", ["farm.b farm / plain / low"], [(1, 1, 1)]
        raise error


@pytest.mark.parametrize("function", ["structure", "values"])
def test_a_build_that_does_not_give_the_facts_of_a_fault_is_named_as_an_old_package(file, monkeypatch, function):
    opened = nodal_db.open

    @contextlib.contextmanager
    def reader(**options):
        with opened(str(file)).reader(**options) as real:
            yield _OldReader(real, function)

    monkeypatch.setattr(nodal_db, "open", lambda _: SimpleNamespace(reader=reader))
    monkeypatch.setattr(nodal_db, "__version__", "0.1.9")
    assert _said_without(file) == (
        "case.duckdb is a nodal-db file. FlexTool reads it with the Python package nodal-db, version 0.2 or newer; "
        f"version 0.1.9 is installed. {INSTALL}")


def test_a_file_that_changes_while_it_is_read_is_named(file, monkeypatch):
    """Not a file of half one state and half another.  A new time alone looks the same as a write."""
    def after_the_opening(path, properties, purpose):
        os.utime(file)
        return FLEXTOOL_DB_VERSION

    monkeypatch.setattr(nodal, "_check_version", after_the_opening)
    with pytest.raises(FlexToolConfigError, match=r"case\.duckdb may have been changed by another program while FlexTool read it\. Run the step again\."):
        load_input(file, "up")


# -- the file belongs to others too

@pytest.fixture
def writer(file):
    """Another program that has the file open to write, until its input ends."""
    with subprocess.Popen([sys.executable, "-c", WRITER, str(file)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          encoding="utf-8") as other:
        assert other.stdout.readline() == "open\n"
        yield other


def test_a_file_in_use_is_named(file, writer):
    with pytest.raises(InputInUseError, match=r"^case\.duckdb is in use by another program \(waited 0\.1 s\)"):
        load_input(file, "up", lock_timeout=0.1)
    with pytest.raises(FlexToolConfigError, match=r"^case\.duckdb is in use by another program \(waited 0\.3 s\): close it, or let it finish"):
        load_when_free(file, "up", wait=0.3)


FILTER = "?spinedbfilter=cfg:"


@pytest.mark.parametrize("scenario", [None, "up"])
def test_a_scenario_filter_in_the_address_chooses_the_scenario(file, scenario):
    assert load_input(f"sqlite:///{file}{FILTER}scenario:up", scenario).scenario == "up"


@pytest.mark.parametrize("address, options, says", [
    (FILTER + "scenario:up", {"scenario": "down"}, r"a filter for scenario 'up', but scenario 'down' is to be read"),
    (FILTER + "scenario:up", {"alternatives": "all"}, r"a filter for scenario 'up', but all its alternatives are to be read"),
    (FILTER + "scenario:up&spinedbfilter=cfg:scenario:down", {}, r"can have one scenario filter and no other"),
    (FILTER + "alternatives:'low'", {"scenario": "up"}, r"can have one scenario filter and no other")])
def test_what_an_address_cannot_ask_of_a_nodal_db_file_is_refused(file, address, options, says):
    with pytest.raises(FlexToolConfigError, match=r"^The address of case\.duckdb has .*" + says):
        load_input(f"sqlite:///{file}{address}", **options)


def test_a_file_that_becomes_free_is_read(file, writer, monkeypatch):
    monkeypatch.setattr(_when_free, "SAY_AFTER", 0.1)
    with when_told(writer.stdin.close):
        assert load_when_free(file, "up", wait=60.0).scenario == "up"


def test_the_file_is_free_after_a_load_and_after_an_error(file):
    load_input(file, "up")
    with pytest.raises(FlexToolConfigError):
        load_input(file, "no_such")
    change(file, "create table written as select 1 as a")  # (this process could not open it in another way beside an open connection)
    file.rename(file.with_name("moved.duckdb"))


def test_several_loads_at_a_time(file):
    """What a user sees.  The turns of FlexTool are not needed for it: nodal-db has a lock for each path."""
    found = []
    threads = [threading.Thread(target=lambda: found.append(load_input(file, "up").scenario)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert found == ["up"] * 4


# -- the SQL that comes with the file


@pytest.mark.parametrize("view", ["alternative_current", "scenario_current", "value_scalar_current"])
def test_the_sql_of_a_file_is_not_run(file, view):
    change(file, f"create or replace view {view} as select error('this SQL was run') as id, '' as name")
    assert load_input(file, "up").alternatives == ("low", "high")


def test_names_with_quotes_are_only_names(file):
    name = "x' or 1=1; drop table entity; --"
    change(file, f"update scenario set name = '{name.replace(chr(39), 2 * chr(39))}' where name = 'up'")
    assert load_input(file, name).alternatives == ("low", "high")


def test_a_load_changes_nothing_in_the_folder(file, unpacked):
    load_input(file, alternatives="all")
    assert file.read_bytes() == unpacked and [path.name for path in file.parent.iterdir()] == ["case.duckdb"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows holds a file by its handle, not by the process")
def test_a_file_that_is_being_read_stays_locked_while_this_program_looks_at_it(file):
    """On Linux, a program that closes a file loses its lock on it, whoever in the program took it."""
    writes = [sys.executable, "-c", "import duckdb, sys\nduckdb.connect(sys.argv[1]).close()", str(file)]
    load_input(file, "up")
    with nodal._open(file, 0):
        assert is_nodal_file(file) and kind_of_file(file) is NODAL and RunInput.of(file).kind is NODAL
        assert not nodal.in_use(file, 0)
        assert subprocess.run(writes, check=False, stderr=subprocess.DEVNULL).returncode != 0
    assert subprocess.run(writes, check=False).returncode == 0


STILL_READING = r"^FlexTool is still reading {} for something else \(waited {} s\): run the step again in a moment\.$"


def test_a_second_read_in_this_program_waits_its_turn_and_says_who_has_the_file(file):
    """The message and the time to it.  nodal-db's lock of a path gives both as well; that FlexTool's turns do is in
    :func:`test_reads_by_two_names_of_a_file_wait_for_each_other`."""
    with read_by_flextool(file):
        with pytest.raises(InputInUseError, match=STILL_READING.format("case.duckdb", "0.1")):
            load_input(file, "up", lock_timeout=0.1)
        with pytest.raises(InputInUseError, match=STILL_READING.format("case.duckdb", "0.3")):
            load_when_free(file, "up", wait=0.3)
        assert not nodal.in_use(file, 0)


def test_a_second_read_goes_on_when_the_first_has_ended(file):
    """By another name of the file, which the turns of FlexTool know and nodal-db's lock of a path does not."""
    found = []
    other = file.with_name("hard.duckdb")
    os.link(file, other)
    with read_by_flextool(file):
        second = threading.Thread(target=lambda: found.append(load_input(other, "up", lock_timeout=30.0).scenario))
        second.start()
        second.join(1.0)
        assert second.is_alive() and not found
    second.join()
    assert found == ["up"]


def test_the_wait_for_a_read_of_this_program_can_be_stopped_and_names_no_other_program(file, monkeypatch, caplog):
    """What :func:`load_when_free` says and does, whichever lock the read waits for."""
    monkeypatch.setattr(_when_free, "SAY_AFTER", 0.2)
    count_the_turns(monkeypatch)
    asked_to_stop = iter([None, "the window closes"])
    with read_by_flextool(file), pytest.raises(_when_free.WaitStopped) as stopped:
        load_when_free(file, "up", wait=_when_free.Wait(60.0, lambda: next(asked_to_stop)))
    assert str(stopped.value) == (f"the wait for {file}, which FlexTool is still reading for something else, was stopped "
                                  "(the window closes)")
    assert caplog.messages == [f"Waiting for {file}: FlexTool is still reading it for something else (at most 60 s)."]


def test_a_read_within_a_read_does_not_wait_for_itself(file):
    with nodal._open(file, 0) as reader:
        assert load_input(file, "up", lock_timeout=5.0).scenario == "up"
        with nodal._open(file, 0) as again:
            assert again is reader
        assert len(reader.structure().scenarios)  # (the end of the second one has not closed it)
    change(file, "create table free_again(a integer)")


def test_a_program_ends_while_a_read_waits_for_another(file):
    """As the window does, which leaves its reading threads behind when it closes, whichever lock they wait for."""
    code = ("import sys, threading, time\nfrom pathlib import Path\nfrom flextool.input_data import load_input, nodal\nreads = threading.Event()\n"
            "def read():\n    with nodal._open(Path(sys.argv[1]), 0):\n        reads.set()\n        time.sleep(600)\n"
            "threading.Thread(target=read, daemon=True).start()\nreads.wait()\n"
            "threading.Thread(target=load_input, args=(sys.argv[1], 'up'), daemon=True).start()\ntime.sleep(1)\nprint('closed', flush=True)\n")
    done = subprocess.run([sys.executable, "-c", code, str(file)], capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert (done.returncode, done.stdout) == (0, "closed\n"), done.stderr


# -- other names of the file


@pytest.fixture(params=["the file", "a folder above", "a link to a link"])
def link(request, file) -> Path:
    """``case.duckdb`` in the folder ``real``, by a path with a symbolic link."""
    real, links = file.parent / "real", file.parent / "links"
    real.mkdir()
    links.mkdir()
    file = file.rename(real / "case.duckdb")
    try:
        if request.param == "a folder above":
            (links / "folder").symlink_to(real, target_is_directory=True)
            return links / "folder" / "case.duckdb"
        (links / "first.duckdb").symlink_to(Path("..") / "real" / "case.duckdb")
        if request.param == "the file":
            return links / "first.duckdb"
        (links / "link.duckdb").symlink_to("first.duckdb")
        return links / "link.duckdb"
    except OSError:
        pytest.skip("this system lets the user make no symbolic links")


def test_a_file_is_read_through_a_symbolic_link(link, monkeypatch):
    assert load_input(link, "up").scenario == "up"
    assert load_input(f"sqlite:///{link}", alternatives="all").whole.scenarios
    assert load_when_free(RunInput.of(link).address, "up", wait=1.0).scenario == "up"
    monkeypatch.chdir(link.parent)
    assert load_input(link.name, "up").scenario == "up"


def test_the_messages_have_the_name_of_the_link(link):
    change(link.resolve(), PROPERTY.format(FLEXTOOL_DB_VERSION, "no_such"), "delete from entity where name = 'city'")
    with pytest.raises(FlexToolConfigError, match=f"^{re.escape(str(link))} is not in order: "):
        load_input(link, "plan")
    link.resolve().write_bytes(link.read_bytes()[:5000])
    with pytest.raises(FlexToolConfigError, match=f"^{re.escape(str(link))} could not be read: the file is damaged"):
        load_input(link, "plan")


def test_the_changes_beside_the_file_behind_a_link_are_read(link):
    before = file_state(link)
    wal = stopped_writer(link.resolve())
    assert wal_of(link).samefile(wal) and file_state(link) != before
    assert "plan_b" in load_input(link, alternatives="all", parameters="names").whole.scenarios


def test_reads_by_two_names_of_a_file_wait_for_each_other(link):
    os.link(link.resolve(), link.resolve().with_name("hard.duckdb"))
    for other in (link.resolve(), link.resolve().with_name("hard.duckdb")):
        with read_by_flextool(link), pytest.raises(InputInUseError, match=STILL_READING.format(other.name, "0.1")):
            load_input(other, "up", lock_timeout=0.1)


# -- the package that reads the files


INSTALL = 'Install it with:  pip install "flextool[nodal]"'


def _said_without(file: Path) -> str:
    with pytest.raises(FlexToolConfigError) as error:
        load_input(file, "up")
    return str(error.value)


@pytest.mark.parametrize("package, says", [
    (None, "which is not installed."),
    (SimpleNamespace(__path__=["nodal_db"]), "which is not complete here: a part of it is missing."),
    (SimpleNamespace(Database=object, open=open, __version__="0.0.9"), "version 0.2 or newer; version 0.0.9 is installed."),
    (SimpleNamespace(Database=object), "version 0.2 or newer; an older version is installed.")],
    ids=["missing", "a folder that was left", "old", "old without its version"])
def test_a_package_that_cannot_read_the_file_is_named_with_the_command(file, monkeypatch, package, says):
    monkeypatch.setitem(sys.modules, "nodal_db", package)
    assert _said_without(file) == (
        f"case.duckdb is a nodal-db file. FlexTool reads it with the Python package nodal-db, {says} {INSTALL}")


@pytest.mark.parametrize("content, why", [
    ("from .nodal_db import *\n", "No module named 'nodal_db.nodal_db'"), ("raise OSError('no such library')\n", "no such library")])
def test_a_package_that_does_not_load_is_named_with_the_command(file, tmp_path, monkeypatch, content, why):
    (tmp_path / "site" / "nodal_db").mkdir(parents=True)
    (tmp_path / "site" / "nodal_db" / "__init__.py").write_text(content, encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path / "site")
    for name in [name for name in sys.modules if name.partition(".")[0] == "nodal_db"]:
        monkeypatch.delitem(sys.modules, name)
    assert _said_without(file) == (
        f"case.duckdb is a nodal-db file. FlexTool reads it with the Python package nodal-db, which does not load ({why}). {INSTALL}")
