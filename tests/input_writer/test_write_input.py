"""The writer of input data (:mod:`flextool.input_writer`): what is stored, that a write is done whole or not at all, and
what it refuses.  The database is the shipped schema with the node ``west``; its alternative is ``base``."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest
from spinedb_api import Array, DatabaseMapping, DateTime, Duration, Map, SpineDBAPIError, import_data, to_database
from spinedb_api.db_mapping_commit_mixin import DatabaseMappingCommitMixin
from spinedb_api.filters.renamer import entity_class_renamer_config
from spinedb_api.filters.scenario_filter import scenario_filter_config
from spinedb_api.filters.tools import append_filter_config
from spinedb_api.spine_db_server import closing_spine_db_server

from flextool._errors import InputVersionError
from flextool._resources import package_data_path
from flextool.input_data import ArrayValue, MapValue, UnreadValue, _when_free, load_input
from flextool.input_writer import (
    AddAlternative,
    AddEntity,
    AddToScenario,
    CannotWrite,
    InputWriteError,
    PutBack,
    RemoveAll,
    RemoveAlternative,
    RemoveValues,
    SetActivity,
    SetMetadata,
    SetScenario,
    SetValue,
    Wait,
    WaitStopped,
    keep_values,
    write_input,
)
from flextool.input_writer import spine as writer
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database
from flextool.update_flextool.left_journal import JournalLeftError, journal_of
from tests.db_utils import database_rows, new_db
from tests.input_data._waits import count_the_turns, when_told

WEST = ("west",)
MODEL = {"entities": [("node", "west"), ("model", "m")]}


@pytest.fixture
def db(tmp_path) -> Path:
    new_db(tmp_path / "calib.sqlite", **MODEL)
    return tmp_path / "calib.sqlite"


def west(parameter: str, value, alternative: str = "base") -> SetValue:
    return SetValue("node", WEST, parameter, alternative, value)


def time_map(**values) -> MapValue:
    return MapValue("time", "str", list(values), list(values.values()))


def stored(path: Path) -> dict:
    """``{(class, first name, parameter, alternative): (type, stored bytes)}``."""
    return {(cls, name[0], parameter, alternative): value
            for (cls, name, parameter, alternative), value in database_rows(path)["values"].items()}


def query(path: Path, sql: str) -> list[tuple]:
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(sql).fetchall()


def commits(path: Path) -> int:
    return query(path, 'SELECT count(*) FROM "commit"')[0][0]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refused(path: Path, *changes, **options) -> InputWriteError:
    """The error of a write that must leave the file as it is, byte for byte, and no handle on it."""
    before = digest(path)
    with pytest.raises(InputWriteError) as error:
        write_input(path, changes, "refused", **options)
    assert digest(path) == before
    can_be_renamed(path)
    return error.value


def can_be_renamed(path: Path) -> None:
    """On Windows a file that somebody has open cannot be; Linux tells which files the process has open."""
    if Path("/proc/self/fd").is_dir():
        assert path not in [Path(os.readlink(fd)) for fd in Path("/proc/self/fd").iterdir() if fd.is_symlink()]
    path.rename(path.with_suffix(".moved"))
    path.with_suffix(".moved").rename(path)


# -- values are replaced whole -------------------------------------------------------------------------------


def test_a_map_is_replaced_and_not_joined_with_the_stored_one(db):
    write_input(db, [west("inflow", time_map(t1=1.0, t2=2.0))], "first")
    before = commits(db)
    written = write_input(db, [west("inflow", time_map(t2=5.0, t3=6.0))], "second")
    assert stored(db) == {("node", "west", "inflow", "base"): (
        "map", b'{"index_type": "str", "rank": 1, "data": [["t2", 5.0], ["t3", 6.0]], "index_name": "time"}')}
    assert (written.changed, commits(db)) == (1, before + 1)
    assert query(db, 'SELECT comment FROM "commit" ORDER BY id DESC LIMIT 1') == [("second",)]


def test_a_shorter_array_replaces_a_longer_one(db):
    def solves(*names):
        return SetValue("model", ("m",), "solves", "base", ArrayValue("i", "str", list(names)))

    write_input(db, [solves("a", "b", "c")], "first")
    write_input(db, [solves("d")], "second")
    assert stored(db) == {("model", "m", "solves", "base"): ("array", b'{"value_type": "str", "data": ["d"]}')}


@pytest.mark.parametrize("removal_first", [True, False])
def test_removals_come_before_the_values_whatever_the_order_of_the_changes(db, removal_first):
    write_input(db, [
        AddAlternative("c"), AddEntity("node", ("north",)),
        west("energy_margin_adder", MapValue("period", "str", ["p1"], [time_map(t1=1.0)]), "c"),
        SetValue("node", ("north",), "energy_margin_method", "c", "inflow_adder")], "first")
    changes = [RemoveValues("node", "c"), west("energy_margin_adder", 7.0, "c")]
    write_input(db, changes if removal_first else changes[::-1], "second")
    assert stored(db) == {("node", "west", "energy_margin_adder", "c"): ("float", b"7.0")}


def test_a_null_hides_the_lower_value_and_a_removal_shows_it_again(db):
    write_input(db, [west("penalty_up", 5.0), SetActivity("node", WEST, "base", True), AddAlternative("b"), SetScenario("s", ["base", "b"])], "first")

    def read():
        return [value.value for value in load_input(db, "s").values("node", "penalty_up").stored()]

    write_input(db, [west("penalty_up", None, "b")], "a null")
    assert read() == [None]
    assert write_input(db, [RemoveValues("node", "b", parameter="penalty_up", entity=WEST)], "away").changed == 1
    assert read() == [5.0]


def test_the_same_again_is_no_commit(db):
    changes = [west("inflow", time_map(t1=1.0)), west("node_type", "commodity"), AddAlternative("b", "text"),
               SetScenario("s", ["base", "b"]), SetActivity("node", WEST, "b", False), AddEntity("node", ("east",))]
    assert write_input(db, changes, "first").changed == 6
    before = digest(db)
    assert write_input(db, iter(changes), "again").changed == 0
    assert write_input(db, [RemoveValues("node", "none"), RemoveAlternative("none")], "nothing there").changed == 0
    assert digest(db) == before


def test_a_choice_of_a_list_is_replaced_and_set_to_null(db):
    key = ("node", "west", "node_type", "base")
    write_input(db, [west("node_type", "commodity")], "first")
    write_input(db, [west("node_type", "balance")], "second")
    assert stored(db)[key] == ("str", b'"balance"')
    write_input(db, [west("node_type", None)], "third")
    assert stored(db)[key] == (None, b"null")


# -- all or nothing ------------------------------------------------------------------------------------------


def test_one_error_lists_every_fault_and_nothing_is_written(tmp_path):
    path = core_only(tmp_path)
    write_input(path, [AddEntity("node", WEST), AddEntity("timeset", ("rp",))], "model")
    weights = MapValue("period", "str", ["p1"], [1.0])
    error = refused(
        path, west("penalty_up", 3.0), AddAlternative("rp"),
        west("penalty_upp", 1.0), west("node_type", "balanced"),
        SetValue("timeset", ("rp",), "representative_period_weights", "rp", weights))
    assert error.problems == [
        "node 'west', parameter 'penalty_upp' (alternative 'base'): node has no parameter 'penalty_upp' (did you mean 'penalty_up'?)",
        "node 'west', parameter 'node_type' (alternative 'base'): 'balanced' is not in the list of node_type: balance, "
        "balance_within_period, commodity",
        "timeset 'rp', parameter 'representative_period_weights' (alternative 'rp'): belongs to the extension Complex solves "
        "(complex_solves), which the database does not have"]
    assert str(error) == "\n  - ".join(["calib.sqlite was not changed: 3 of the changes do not fit it.", *error.problems])
    assert list(database_rows(path)["alternatives"]) == ["base"]


def fail_after(monkeypatch, table: str) -> None:
    insert = DatabaseMappingCommitMixin._do_add_items

    def fails(self, connection, name, *items):
        insert(self, connection, name, *items)
        if name == table:
            raise RuntimeError("disk full, say")

    monkeypatch.setattr(DatabaseMappingCommitMixin, "_do_add_items", fails)


def test_an_error_after_the_rows_were_inserted_leaves_the_file_as_it_was(db, monkeypatch):
    write_input(db, [west("inflow", 1.0)], "first")
    fail_after(monkeypatch, "parameter_value")
    error = refused(db, AddAlternative("x"), west("inflow", 9.0), west("penalty_up", 5.0))
    assert str(error) == "calib.sqlite could not be written: disk full, say.  It was not changed."
    assert error.problems == []


@pytest.fixture
def full_disk(db):
    """A function after which no file grows above the size of the database and 3 MB: a real error of the system."""
    resource = pytest.importorskip("resource")
    limits, handler = resource.getrlimit(resource.RLIMIT_FSIZE), signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    yield lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (db.stat().st_size + 3_000_000, limits[1]))
    resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    signal.signal(signal.SIGXFSZ, handler)


def large_write():
    """More than the 2 MB that SQLite keeps in memory, so it writes to the file before the commit."""
    for number in range(1000):
        yield AddEntity("node", (f"n{number}",))
        yield SetValue("node", (f"n{number}",), "inflow", "base", time_map(**{f"t{step}": float(step) for step in range(700)}))


def test_a_full_disk_in_a_large_write_leaves_the_file_as_it_was(db, full_disk):
    full_disk()
    error = refused(db, *large_write())
    assert str(error).startswith("calib.sqlite could not be written: ") and str(error).endswith(".  It was not changed.")
    assert not journal_of(db).exists()
    assert load_input(db, alternatives="all").entities("node") == [WEST]


def test_what_cannot_be_taken_back_is_not_called_unchanged(db, full_disk, monkeypatch):
    def fails(path, timeout):
        raise JournalLeftError("the disk is gone")

    before = digest(db)
    full_disk()
    monkeypatch.setattr(writer, "take_back", fails)
    with pytest.raises(InputWriteError) as error:
        write_input(db, large_write(), "large")
    assert digest(db) != before and "not changed" not in str(error.value)
    assert str(error.value).endswith(
        ".  The disk is gone.")
    monkeypatch.undo()
    assert load_input(db, alternatives="all").entities("node") == [WEST] and digest(db) == before


def test_an_error_after_the_commit_is_no_failed_write(db, monkeypatch, caplog):
    """Spine asks the database for its number of commits after its own commit."""
    commit = DatabaseMapping.commit_session

    def fails(self, *args):
        commit(self, *args)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(DatabaseMapping, "commit_session", fails)
    before = commits(db)
    with caplog.at_level(logging.WARNING):
        assert write_input(db, [west("inflow", 4.0)], "done").changed == 1
    assert (stored(db), commits(db)) == ({("node", "west", "inflow", "base"): ("float", b"4.0")}, before + 1)
    assert [record.getMessage() for record in caplog.records] == [
        f"{db} was written.  After that came an error: database is locked."]
    can_be_renamed(db)


def test_a_locked_file_is_named_and_a_write_waits_for_it(db, monkeypatch):
    monkeypatch.setattr(_when_free, "SAY_AFTER", 0.1)
    holder = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
    try:
        holder.execute("BEGIN IMMEDIATE")
        before = digest(db)
        with pytest.raises(InputWriteError) as error:
            write_input(db, [west("inflow", 1.0)], "locked", wait=0.5)
        assert str(error.value) == (
            "calib.sqlite is in use by another program (waited 0.5 s): close it, or let it finish, and run the step again.  "
            "It was not changed.")
        assert digest(db) == before
        with when_told(lambda: holder.execute("ROLLBACK")):
            assert write_input(db, [west("inflow", 1.0)], "released", wait=60).changed == 1
    finally:
        holder.close()
    can_be_renamed(db)


def test_a_reader_at_the_time_of_the_commit_is_waited_for_too(db, monkeypatch, caplog):
    """A running read lets the write begin and stops its commit; a wait that may last longer says so."""
    monkeypatch.setattr(_when_free, "SAY_AFTER", 0.2)
    count_the_turns(monkeypatch)
    reader = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM entity").fetchone()
        before = digest(db)
        with caplog.at_level(logging.WARNING), pytest.raises(InputWriteError, match="is in use by another program"):
            write_input(db, [west("inflow", 1.0)], "read", wait=1)
        assert digest(db) == before
        assert [record.getMessage() for record in caplog.records] == [
            f"Waiting for {db}: another program is using it (at most 1 s)."]
    finally:
        reader.close()
    can_be_renamed(db)


def _held(db: Path, how: str) -> sqlite3.Connection:
    """Another program that writes to the *db*, or that reads it, which stops a commit."""
    other = sqlite3.connect(db, isolation_level=None)
    other.execute("BEGIN IMMEDIATE" if how == "writes" else "BEGIN")
    other.execute("SELECT * FROM entity").fetchone()
    return other


@pytest.mark.parametrize("how", ["writes", "reads"])
def test_a_wait_can_be_stopped(db, how):
    """The question comes after each turn, at the start of the write and at its commit."""
    before, asked = digest(db), []

    def stop() -> str | None:
        asked.append(True)
        return "stopped by the test" if len(asked) == 2 else None

    with closing(_held(db, how)), pytest.raises(WaitStopped) as error:
        write_input(db, [west("inflow", 1.0)], "stopped", wait=Wait(3600.0, stop))
    assert str(error.value) == f"the wait for {db}, which another program is using, was stopped (stopped by the test)"
    assert (len(asked), digest(db)) == (2, before)
    can_be_renamed(db)


@pytest.mark.parametrize("how", ["writes", "reads"])
def test_ctrl_c_ends_a_wait(db, how):
    before = digest(db)
    with closing(_held(db, how)), pytest.raises(KeyboardInterrupt):
        write_input(db, [west("inflow", 1.0)], "ctrl-c", wait=Wait(3600.0, lambda: signal.raise_signal(signal.SIGINT)))
    assert digest(db) == before
    can_be_renamed(db)


def test_a_large_change_waits_for_a_reader_only_at_its_commit(db, monkeypatch):
    """It is larger than the memory that SQLite takes for a change (2 MB), so its parts would go to the file earlier.  The reader
    ends when the commit asks for the first time whether to stop: one turn, and none for each of the parts."""
    value = MapValue("t", "str", [f"t{i:06}" for i in range(200_000)], [float(i) for i in range(200_000)])
    other, asked = _held(db, "reads"), []

    def stop() -> None:
        asked.append(True)
        other.close()

    try:
        assert write_input(db, [west("inflow", value)], "large", wait=Wait(3600.0, stop)).changed == 1
    finally:
        other.close()
    assert len(asked) == 1 and stored(db)["node", "west", "inflow", "base"][1] == to_database(
        Map(value.indexes, value.values, index_name="t"))[0]


def test_a_write_that_does_not_wait_says_nothing(db, monkeypatch, caplog):
    """However long its own work takes."""
    monkeypatch.setattr(_when_free, "SAY_AFTER", 1.0)
    apply = writer._Writer.apply

    def slowly(self):
        threading.Event().wait(1.5)
        return apply(self)

    monkeypatch.setattr(writer._Writer, "apply", slowly)
    with caplog.at_level(logging.WARNING):
        assert write_input(db, [west("inflow", 1.0)], "free", wait=30).changed == 1
    assert not [record for record in caplog.records if "Waiting" in record.getMessage()]


def test_an_open_idle_handle_does_not_disturb(db):
    with closing(sqlite3.connect(db)) as idle:
        idle.execute("SELECT count(*) FROM entity").fetchall()
        assert write_input(db, [west("inflow", 1.0)], "idle", wait=0.5).changed == 1


def test_a_read_only_file_is_refused(db):
    db.chmod(0o444)
    try:
        before = digest(db)
        with pytest.raises(InputWriteError) as error:
            write_input(db, [west("inflow", 1.0)], "read-only")
        assert str(error.value) == "calib.sqlite could not be written: the file is read-only.  It was not changed."
        assert digest(db) == before
    finally:
        db.chmod(0o644)


@pytest.mark.parametrize(("content", "said"), [(None, "does not exist"), (b"", "is empty"), (b"no database " * 99, "is not a database")])
def test_what_is_no_database_is_refused_with_its_path(tmp_path, content, said):
    path = tmp_path / "other.sqlite"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(InputWriteError) as error:
        write_input(path, [west("inflow", 1.0)], "none")
    assert said in str(error.value) and str(path) in str(error.value)
    assert (path.read_bytes() if path.exists() else None) == content


def test_a_database_at_another_version_is_refused(db):
    with open_database_mapping(db) as mapping:
        value, type_ = to_database(90.0)
        mapping.update_parameter_definition(entity_class_name="model", name="version", default_value=value, default_type=type_)
        mapping.commit_session("older")
    before = digest(db)
    with pytest.raises(InputVersionError, match="data version 90"):
        write_input(db, [west("inflow", 1.0)], "older")
    assert digest(db) == before


# -- kept values ---------------------------------------------------------------------------------------------


def test_kept_values_come_back_as_they_were_stored(tmp_path):
    as_series = (json.dumps({"data": [1.0, 2.0], "index": {"start": "2050-01-01 00:00:00", "resolution": "1h", "ignore_year": False,
                                                          "repeat": False}}).encode(), "time_series")
    older = (b'{"index_type": "str",  "data": {"t1": 1}}', "map")
    path = tmp_path / "kept.sqlite"
    new_db(path, **MODEL)
    with open_database_mapping(path) as mapping:
        for parameter, (value, type_) in {"inflow": as_series, "energy_margin_adder": older}.items():
            mapping.add_parameter_value(entity_class_name="node", entity_byname=WEST, parameter_definition_name=parameter,
                                        alternative_name="base", value=value, type=type_)
        mapping.commit_session("stored by others")
    kept = keep_values(path, "node", "base")
    # The same map in today's form: Spine takes the two for equal, and would leave the one that stands there.
    write_input(path, [RemoveValues("node", "base"), west("energy_margin_adder", MapValue("x", "str", ["t1"], [1.0])),
                       west("node_type", "commodity")], "others")
    assert len(stored(path)) == 2
    written = write_input(path, [PutBack(kept)], "back")
    assert stored(path) == {("node", "west", "inflow", "base"): as_series[::-1],
                            ("node", "west", "energy_margin_adder", "base"): older[::-1]}
    assert written.changed == 3        # one put back, one replaced, one removed


def test_nothing_kept_of_a_missing_alternative_removes_what_came(db):
    kept = keep_values(db, "node", "calib")
    write_input(db, [AddAlternative("calib"), west("inflow", 1.0, "calib"), west("node_type", "commodity", "calib")], "came")
    write_input(db, [PutBack(kept)], "back")
    assert stored(db) == {}


# -- alternatives, scenarios, entities, activity ---------------------------------------------------------------


def ranks(path: Path) -> list[tuple]:
    return query(path, "SELECT s.name, a.name, r.rank FROM scenario_alternative r JOIN scenario s ON s.id = r.scenario_id "
                       "JOIN alternative a ON a.id = r.alternative_id ORDER BY s.name, r.rank")


def test_an_alternative_goes_on_top_and_the_other_ranks_stay(db):
    write_input(db, [AddAlternative("wet"), AddAlternative("calib"), SetScenario("s", ["base", "wet"])], "first")
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("UPDATE scenario_alternative SET rank = rank - 1 WHERE rank = 1")
        connection.execute("UPDATE scenario_alternative SET rank = rank - 1 WHERE rank = 2")
    assert ranks(db) == [("s", "base", 0), ("s", "wet", 1)]
    assert write_input(db, [AddToScenario("s", "calib")], "on top").changed == 1
    assert ranks(db) == [("s", "base", 0), ("s", "wet", 1), ("s", "calib", 2)]
    before = digest(db)
    assert write_input(db, [AddToScenario("s", "calib")], "again").changed == 0
    assert digest(db) == before


def test_an_alternative_of_the_scenario_goes_on_top_when_it_is_told_to(db):
    """Below those that are named; the others keep their ranks, and what is in its place is no change."""
    write_input(db, [*(AddAlternative(name) for name in "abc"), SetScenario("s", ["base", "a", "b", "c"])], "first")
    assert write_input(db, [AddToScenario("s", "a", on_top=True, below=["c", "absent"])], "up").changed == 1
    assert ranks(db) == [("s", "base", 1), ("s", "b", 3), ("s", "a", 4), ("s", "c", 5)]
    before = digest(db)
    assert write_input(db, [AddToScenario("s", "a", on_top=True, below=["c"]), AddToScenario("s", "c", on_top=True)], "same").changed == 0
    assert digest(db) == before
    write_input(db, [AddToScenario("s", "a", on_top=True), AddAlternative("d"), AddToScenario("s", "d", on_top=True, below=["a"])], "top")
    assert [name for _, name, _ in ranks(db)] == ["base", "b", "c", "d", "a"]


def test_the_alternatives_of_a_scenario_are_set_as_a_whole(db):
    write_input(db, [AddAlternative("a"), AddAlternative("b"), SetScenario("s", ["base", "a", "b"], "text")], "first")
    write_input(db, [SetScenario("s", ["b", "base"]), AddAlternative("c"), AddToScenario("s", "c"),
                     SetScenario("t", ["a"]), AddToScenario("t", "b")], "second")
    assert ranks(db) == [("s", "b", 1), ("s", "base", 2), ("s", "c", 3), ("t", "a", 1), ("t", "b", 2)]
    assert database_rows(db)["scenarios"]["s"][0] == "text"


def test_an_alternative_is_removed_with_its_values_and_links(db):
    write_input(db, [AddAlternative("a", "old"), west("inflow", 1.0, "a"), west("penalty_up", 2.0, "a"), west("inflow", 3.0),
                     SetActivity("node", WEST, "a", False), SetScenario("s", ["base", "a"])], "first")
    assert write_input(db, [RemoveAlternative("a")], "away").changed == 1
    rows = database_rows(db)
    assert (list(rows["alternatives"]), rows["scenarios"]["s"][1], rows["activity"]) == (["base"], ("base",), {})
    assert stored(db) == {("node", "west", "inflow", "base"): ("float", b"3.0")}


def test_an_alternative_that_is_removed_and_made_again_holds_only_the_new_values(db):
    write_input(db, [AddAlternative("a", "old"), west("inflow", 1.0, "a"), west("penalty_up", 2.0, "a"), west("node_type", "commodity", "a"),
                     SetActivity("node", WEST, "a", False), SetScenario("s", ["base", "a"])], "first")
    write_input(db, [west("inflow", 9.0, "a"), west("node_type", "commodity", "a"), AddAlternative("a"), RemoveAlternative("a"),
                     AddToScenario("s", "a")], "again")
    rows = database_rows(db)
    assert stored(db) == {("node", "west", "inflow", "a"): ("float", b"9.0"), ("node", "west", "node_type", "a"): ("str", b'"commodity"')}
    assert (rows["alternatives"]["a"], rows["scenarios"]["s"][1], rows["activity"]) == (None, ("base", "a"), {})
    assert query(db, "SELECT count(*) FROM parameter_value") == [(2,)]


def test_entities_may_come_after_what_is_made_of_them(db):
    write_input(db, [SetValue("unit__outputNode", ("coal", "west"), "other_operational_cost", "base", 2.0),
                     SetActivity("unit__outputNode", ("coal", "west"), "base", True),
                     AddEntity("unit__outputNode", ("coal", "west")), AddEntity("unit", ("coal",)), AddEntity("node", WEST)], "first")
    rows = database_rows(db)
    assert rows["entities"]["unit__outputNode", ("coal", "west")] == ("coal__west", None)
    assert rows["activity"] == {("unit__outputNode", ("coal", "west"), "base"): True}
    assert rows["values"] == {("unit__outputNode", ("coal", "west"), "other_operational_cost", "base"): ("float", b"2.0")}
    write_input(db, [SetActivity("unit__outputNode", ("coal", "west"), "base", False), AddAlternative("base", "new text")], "second")
    rows = database_rows(db)
    assert (rows["activity"], rows["alternatives"]) == ({("unit__outputNode", ("coal", "west"), "base"): False}, {"base": "new text"})


def test_a_path_as_a_text_is_a_target(db, tmp_path, monkeypatch):
    """Whole, from the working folder, and with characters that mean something in a URL; the messages name the file."""
    odd = tmp_path / ("G #2 %25.sqlite" if os.name == "nt" else "G #2 ?a=b%25.sqlite")
    db.rename(odd)
    monkeypatch.chdir(tmp_path)
    for number, target in enumerate((str(odd), odd.name, os.path.join(".", odd.name)), 1):
        assert write_input(target, [west("inflow", float(number))], "text").changed == 1
        assert keep_values(target, "node", "base").rows[WEST, "inflow"].stored == (f"{number}.0".encode(), "float")
    for reads in (lambda path: write_input(path, [], "none"), lambda path: keep_values(path, "node", "base")):
        with pytest.raises(InputWriteError) as error:
            reads(str(tmp_path / "none.sqlite"))
        assert "none.sqlite" in str(error.value) and "does not exist" in str(error.value)


def test_a_windows_path_as_a_text_is_a_file(monkeypatch):
    """What the writer opens, as this cannot be tried on another system."""
    opened = []

    def mapping(url, **_options):
        opened.append(url)
        raise SpineDBAPIError("not here")

    monkeypatch.setattr(writer, "database_mapping", mapping)
    for path in (r"C:\models\calib.sqlite", "C:/models/calib.sqlite", r"\\server\share\calib.sqlite"):
        with pytest.raises(InputWriteError, match="not here"):
            write_input(path, [], "none")
        assert opened.pop() == Path(path)


def test_values_are_kept_while_another_program_writes(db):
    """The rows of the last commit, without a wait for the lock."""
    write_input(db, [west("inflow", 1.0)], "first")
    with closing(sqlite3.connect(db, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        assert keep_values(db, "node", "base", wait=0.2).rows[WEST, "inflow"].stored == (b"1.0", "float")
        other.execute("ROLLBACK")
        other.execute("BEGIN EXCLUSIVE")
        with pytest.raises(InputWriteError) as error:
            keep_values(db, "node", "base", wait=0.2)
        assert str(error.value) == ("calib.sqlite is in use by another program (waited 0.2 s): close it, or let it finish, and run "
                                    "the step again.")


def test_a_renamer_in_the_address_does_not_rename_what_is_kept(db):
    write_input(db, [west("inflow", 1.0)], "first")
    url = append_filter_config(f"sqlite:///{db}", entity_class_renamer_config(node="knot"))
    assert list(keep_values(url, "node", "base").rows) == [(WEST, "inflow")]


def test_a_filter_of_the_address_is_left_out(db):
    write_input(db, [AddAlternative("a"), SetScenario("s", ["base"])], "first")
    url = append_filter_config(f"sqlite:///{db.as_posix()}", scenario_filter_config("s"))
    write_input(url, [west("inflow", 1.0, "a")], "not in the scenario")
    assert stored(db) == {("node", "west", "inflow", "a"): ("float", b"1.0")}


def test_the_address_of_a_database_server_is_a_target(db):
    """Spine Toolbox gives a tool no other."""
    with closing_spine_db_server(f"sqlite:///{db.as_posix()}") as server:
        assert write_input(server, [west("inflow", 1.0)], "by its address").changed == 1
        with pytest.raises(InputWriteError, match="^calib.sqlite was not changed: 1 of the changes does not fit it"):
            write_input(server, [west("inflows", 1.0)], "by its address")
    assert stored(db) == {("node", "west", "inflow", "base"): ("float", b"1.0")}


# -- extensions ----------------------------------------------------------------------------------------------


def core_only(tmp_path: Path) -> Path:
    path = tmp_path / "calib.sqlite"
    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path), extensions=(), verbose=False)
    return path


def test_an_extension_comes_in_the_same_commit_as_its_values(tmp_path):
    path = core_only(tmp_path)
    changes = [AddEntity("timeset", ("rp",)),
               SetValue("timeset", ("rp",), "representative_period_weights", "base", MapValue("period", "str", ["p1"], [time_map(t1=1.0)]))]
    error = refused(path, *changes)
    assert len(error.problems) == 1 and "the extension Complex solves (complex_solves)" in error.problems[0]
    before = commits(path)
    written = write_input(path, changes, "weights", extensions=["complex_solves"])
    rows = database_rows(path)
    assert (written.extensions, commits(path)) == (("complex_solves",), before + 1)
    assert ("timeset", "representative_period_weights") in rows["definitions"]
    assert "flextool_extension:complex_solves" in dict(rows["metadata"])
    assert list(rows["values"]) == [("timeset", ("rp",), "representative_period_weights", "base")]
    assert write_input(path, changes, "again", extensions=["complex_solves"]) == (0, (), ())


def test_a_failed_write_takes_back_the_extension_too(tmp_path):
    path = core_only(tmp_path)
    refused(path, west("inflow", 1.0), extensions=["complex_solves"])


def test_nothing_is_there_to_remove_of_an_extension_that_the_database_lacks(tmp_path):
    path = core_only(tmp_path)
    assert write_input(path, [RemoveValues("timeset", "base", "representative_period_weights")], "none").changed == 0
    assert len(refused(path, RemoveValues("timeset", "base", "representative_weights")).problems) == 1


# -- what is refused: Spine is asked to check nothing of the many new values, so all of it is the writer's -------------


@pytest.mark.parametrize(("change", "problem"), [
    (west("penalty_up", "abc"),
     "node 'west', parameter 'penalty_up' (alternative 'base'): a text value; penalty_up takes a constant, or a map with 1 or 2 or 3 index levels."),
    (west("inflow", ArrayValue("i", "float", [1.0])),
     "node 'west', parameter 'inflow' (alternative 'base'): an array; inflow takes a constant, or a map with 1 or 3 index levels."),
    (west("node_type", 5.0), "node 'west', parameter 'node_type' (alternative 'base'): '5.0' is not in the list of node_type: "
                             "balance, balance_within_period, commodity"),
    (west("node_type", time_map(t1="balance")), "node 'west', parameter 'node_type' (alternative 'base'): node_type takes one of its "
                                                "list: balance, balance_within_period, commodity"),
    (west("node_type", "Balance"), "node 'west', parameter 'node_type' (alternative 'base'): 'Balance' is not in the list of node_type: "
                                   "balance, balance_within_period, commodity"),
    (west("inflow", MapValue("time", "str", ["t1", "t1"], [1.0, 2.0])),
     "node 'west', parameter 'inflow' (alternative 'base'): The key 't1' stands twice in a map of the input data, so FlexTool cannot "
     "tell which value to use. Remove one of the two."),
    (west("inflow", 1.0, "Base"), "node 'west', parameter 'inflow' (alternative 'Base'): there is no alternative 'Base' (did you mean 'base'?)"),
    (west("inflow", 1.0, ""), "node 'west', parameter 'inflow' (alternative ''): there is no alternative ''"),
    (SetValue("nod", WEST, "inflow", "base", 1.0),
     "nod 'west', parameter 'inflow' (alternative 'base'): there is no class 'nod' (did you mean 'node'?)"),
    (SetValue("node", ("wset",), "inflow", "base", 1.0),
     "node 'wset', parameter 'inflow' (alternative 'base'): there is no node 'wset' (did you mean 'west'?)"),
    (SetValue("node", ("west", "east"), "inflow", "base", 1.0),
     "node 'west, east', parameter 'inflow' (alternative 'base'): an entity of node has 1 name, not 2"),
    (SetValue("group", ("g",), "co2_method", "base", "none"),            # a class without any entity
     "group 'g', parameter 'co2_method' (alternative 'base'): there is no group 'g'"),
    (SetValue("group__node", ("g", "west"), "inflow", "base", 1.0),      # a class without any parameter
     "group__node 'g, west', parameter 'inflow' (alternative 'base'): there is no group__node 'g, west'; "
     "group__node has no parameter 'inflow'"),
    (AddEntity("unit__outputNode", ("coal", "west")), "unit__outputNode 'coal, west': there is no unit 'coal'"),
    (AddEntity("unit__outputNode", ("west",)),
     "unit__outputNode 'west': an entity of unit__outputNode has 2 names (unit, node), not 1"),
    (AddEntity("node", ("",)), "node '': a name is empty"),
    (AddEntity("nodes", ("x",)), "nodes 'x': there is no class 'nodes' (did you mean 'node'?)"),
    (SetActivity("node", ("east",), "base", True), "node 'east' (alternative 'base'): there is no node 'east' (did you mean 'west'?)"),
    (AddAlternative(""), "alternative '': a name is empty"),
    (SetScenario("", ["base"]), "scenario '': a name is empty"),
    (SetScenario("s", ["base", "wet"]), "scenario 's': there is no alternative 'wet'"),
    (SetScenario("s", ["base", "base"]), "scenario 's': the alternative 'base' is in the list twice"),
    (AddToScenario("s", "base"), "scenario 's': there is no scenario 's'"),
    (RemoveValues("nodes", "base"), "nodes: there is no class 'nodes' (did you mean 'node'?)"),
    (RemoveValues("node", "base", "inflows"), "node: node has no parameter 'inflows' (did you mean 'inflow'?)"),
])
def test_what_does_not_fit_the_database_is_refused(db, change, problem):
    (found,) = refused(db, change).problems
    assert found == problem


@pytest.mark.parametrize(("keys", "named"), [
    (("date_time", ["2020-01-01", "2020-01-01T00:00:00"]), "2020-01-01T00:00:00"),
    (("duration", ["1h", "1 hour"]), "1h"),
    (("float", [2**53, 2**53 + 1]), "9007199254740992.0"),              # (one number as it is stored)
    (("float", [1, 1.0]), "1.0"),
])
@pytest.mark.parametrize("nested", [False, True])
def test_two_forms_of_one_key_are_refused(db, keys, named, nested):
    key_type, indexes = keys
    value = MapValue("time", key_type, indexes, [1.0, 2.0])
    if nested:
        value = MapValue("period", "str", ["p1", "p2"], [time_map(t1=1.0), value])
    assert refused(db, west("inflow", value)).problems == [
        f"node 'west', parameter 'inflow' (alternative 'base'): The key '{named}' stands twice in a map of the input data, so "
        "FlexTool cannot tell which value to use. Remove one of the two."]


def test_values_of_an_own_list_are_put_back_whatever_their_type(db):
    """The members: a duration, a map and a number.  One that is no longer in the list is refused with its name."""
    members = {"wait": Duration("1h"), "steps": Map(["a"], [1.0]), "size": 2.0}
    with open_database_mapping(db) as mapping:
        mapping.add_parameter_value_list(name="own")
        for index, (name, member) in enumerate(members.items()):
            value, type_ = to_database(member)
            mapping.add_list_value(parameter_value_list_name="own", value=value, type=type_, index=index)
            mapping.add_parameter_definition(entity_class_name="node", name=name, parameter_value_list_name="own")
            mapping.add_parameter_value(entity_class_name="node", entity_byname=WEST, parameter_definition_name=name,
                                        alternative_name="base", value=value, type=type_)
        mapping.commit_session("own list")
    before, kept = stored(db), keep_values(db, "node", "base")
    assert before["node", "west", "wait", "base"] == ("duration", b'{"data": "1h"}')
    assert write_input(db, [PutBack(kept)], "the same").changed == 0
    write_input(db, [RemoveValues("node", "base")], "gone")
    assert write_input(db, [PutBack(kept)], "back").changed == 3
    assert stored(db) == before
    write_input(db, [RemoveValues("node", "base")], "gone")
    with open_database_mapping(db) as mapping:
        mapping.remove_list_value(parameter_value_list_name="own", index=0)
        mapping.commit_session("no duration")
    assert refused(db, PutBack(kept)).problems == [
        "node 'west', parameter 'wait' (alternative 'base'): '{\"data\": \"1h\"}' is not in the list of wait: 2.0, "
        + to_database(members["steps"])[0].decode()]


def test_a_name_that_is_taken_in_a_sister_class_is_among_the_problems(tmp_path):
    db = tmp_path / "own.sqlite"
    new_db(db)
    with open_database_mapping(db) as mapping:
        mapping.add_entity_class(name="place")
        for cls in ("node", "unit", "connection"):
            mapping.add_superclass_subclass(superclass_name="place", subclass_name=cls)
        mapping.commit_session("own superclass")
    write_input(db, [AddEntity("node", WEST)], "first")
    taken = "the name is taken by {}, and the classes of the superclass 'place' share their names"
    assert refused(db, AddEntity("unit", WEST), west("inflows", 1.0), AddEntity("unit", ("coal",)), AddEntity("connection", ("coal",))
                   ).problems == [
        "unit 'west': " + taken.format("node 'west'"), "unit 'coal': " + taken.format("connection 'coal'"),
        "connection 'coal': " + taken.format("unit 'coal'"),
        "node 'west', parameter 'inflows' (alternative 'base'): node has no parameter 'inflows' (did you mean 'inflow'?)"]
    assert write_input(db, [AddEntity("unit", ("coal",)), AddEntity("node", WEST)], "free names").changed == 1


@pytest.mark.parametrize(("value", "as_stored"), [
    (float("inf"), (b"Infinity", "float")),
    (time_map(t1=float("-inf"), NaN="NaN"),
     (b'{"index_type": "str", "rank": 1, "data": [["t1", -Infinity], ["NaN", "NaN"]], "index_name": "time"}', "map")),
    (ArrayValue("i", "float", [1.0, float("inf")]), (b'{"value_type": "float", "data": [1.0, Infinity]}', "array")),
])
def test_an_infinite_number_is_written(value, as_stored):
    assert writer.stored_form(value)[0] == as_stored


def test_an_infinite_number_is_read_again(db):
    """A limit that is left out in some time steps."""
    write_input(db, [west("inflow", time_map(t1=float("inf"), t2=2.0))], "no limit in t1")
    (value,) = load_input(db, alternatives="all").values("node", "inflow")
    assert value.value == time_map(t1=float("inf"), t2=2.0)


def test_a_value_in_an_alternative_that_goes_is_refused(db):
    write_input(db, [AddAlternative("a")], "first")
    assert refused(db, RemoveAlternative("a"), west("inflow", 1.0, "a")).problems == [
        "node 'west', parameter 'inflow' (alternative 'a'): there is no alternative 'a'"]


@pytest.mark.parametrize("value", [
    float("nan"), MapValue("time", "str", ["a", "b"], [float("inf"), float("nan")]), MapValue("time", "str", ["a"], [float("nan")]), MapValue("time", "str", ["a", "b"], [1.0]),
    MapValue("time", "str", [1], [1.0]), MapValue("time", "text", ["a"], [1.0]), MapValue("time", "date_time", ["noon-ish"], [1.0]),
    MapValue("time", "float", [float("inf")], [1.0]), MapValue("time", "str", ["a"], [ArrayValue("i", "float", [1.0])]), MapValue("time", "str", ["a"], [[]]),
    ArrayValue("i", "float", [1.0, float("nan")]), ArrayValue("i", "float", ["one"]), ArrayValue("i", "date_time", ["2020-01-01"]),
    10**400, UnreadValue(b"1"), [1.0, 2.0], {"t1": 1.0}, b"1.0",
])
def test_a_value_that_no_tool_should_give_is_an_error_of_the_tool(db, value):
    before = digest(db)
    with pytest.raises(ValueError, match="node 'west', parameter 'inflow'"):
        write_input(db, [west("inflow", value)], "fault")
    assert digest(db) == before


def test_other_faults_of_a_tool(db):
    write_input(db, [west("inflow", 1.0)], "to keep")
    kept = keep_values(db, "node", "base")
    for changes in ([west("inflow", 1.0), west("inflow", 1.0)], [SetScenario("s", ["base"]), SetScenario("s", ["base"])],
                    [SetActivity("node", WEST, "base", True), SetActivity("node", WEST, "base", False)], [("node", "west")],
                    [PutBack(kept), PutBack(kept)]):
        with pytest.raises(ValueError):
            write_input(db, changes, "fault")
    for make in (lambda: AddEntity("node", "west"), lambda: AddEntity("node", (5,)), lambda: AddEntity(None, WEST),
                 lambda: AddAlternative(5), lambda: RemoveAlternative(None), lambda: SetScenario("s", "base"),
                 lambda: AddToScenario("s", None), lambda: west(None, 1.0), lambda: west("inflow", 1.0, None),
                 lambda: SetActivity("node", WEST, "base", "false"), lambda: SetActivity("node", WEST, "base", None),
                 lambda: SetActivity("node", WEST, "base", 1), lambda: AddAlternative("a", 5), lambda: SetScenario("s", ["base"], 5),
                 lambda: SetActivity("node", WEST, 5, True), lambda: RemoveValues("node", None), lambda: RemoveValues("node", "base", 5)):
        with pytest.raises(ValueError):
            make()
    with pytest.raises(ValueError):
        write_input(db, [west("inflow", 1.0)], "")
    with pytest.raises(ValueError):
        write_input(db, [], "fault", extensions=["no_such"])


def test_entities_that_cannot_be_told_apart_are_refused(db):
    write_input(db, [AddEntity("unit", ("coal",)), AddEntity("unit__outputNode", ("coal", "west"))], "first")
    with closing(sqlite3.connect(db)) as connection, connection:         # (Spine refuses it, the tables take it)
        connection.execute("INSERT INTO entity (id, class_id, name) SELECT 999, class_id, 'other' FROM entity WHERE name = 'coal__west'")
        connection.execute("INSERT INTO entity_element SELECT 999, entity_class_id, element_id, dimension_id, position FROM entity_element")
    assert refused(db, SetValue("unit__outputNode", ("coal", "west"), "other_operational_cost", "base", 2.0)).problems == [
        "unit__outputNode 'coal, west', parameter 'other_operational_cost' (alternative 'base'): the database has two entities "
        "of this name"]


def test_a_superclass_and_a_class_of_links_are_refused(db):
    with open_database_mapping(db) as mapping:
        mapping.add_entity_class(name="place")
        mapping.add_superclass_subclass(superclass_name="place", subclass_name="connection")
        mapping.add_entity_class(name="place__node", dimension_name_list=("place", "node"))
        mapping.add_entity_class(name="unit__outputNode__node", dimension_name_list=("unit__outputNode", "node"))
        for cls in ("place", "place__node", "unit__outputNode__node"):
            mapping.add_parameter_definition(entity_class_name=cls, name="size")
        mapping.commit_session("classes that FlexTool does not have")
    write_input(db, [west("inflow", 1.0)], "the node is a node still")
    for cls, byname in (("place", WEST), ("place__node", ("west", "west")), ("unit__outputNode__node", ("coal", "west", "west"))):
        for change in (AddEntity(cls, byname), SetValue(cls, byname, "size", "base", 1.0)):
            (problem,) = refused(db, change).problems
            assert problem.endswith("FlexTool does not write to a superclass, or to a class that is made of one or of links")


def test_the_values_written_without_the_checks_of_spine_are_as_with_them(tmp_path):
    """New values go to the session by id and unchecked: the same rows as from Spine's own import."""
    values = [("node", "west", "penalty_up", 5.0, "base"), ("node", "west", "inflow", Map(["t1"], [1.0], index_name="time"), "base"),
              ("node", "west", "penalty_down", None, "base"), ("model", "m", "solves", Array(["a"]), "base"),
              ("node", "west", "node_type", "commodity", "base")]
    ours, spines = tmp_path / "ours.sqlite", tmp_path / "spines.sqlite"
    new_db(ours)
    new_db(spines)
    with open_database_mapping(spines) as mapping:
        _count, errors = import_data(mapping, entities=MODEL["entities"], parameter_values=values)
        assert not errors
        mapping.commit_session("import")
    write_input(ours, [
        west("penalty_up", 5.0), west("inflow", time_map(t1=1.0)), west("penalty_down", None), west("node_type", "commodity"),
        SetValue("model", ("m",), "solves", "base", ArrayValue("i", "str", ["a"])), AddEntity("node", WEST), AddEntity("model", ("m",))], "ours")
    assert database_rows(ours) == database_rows(spines)
    columns = ("SELECT parameter_definition_id, entity_class_id, type, value, alternative_id, commit_id IS NULL "
               "FROM parameter_value ORDER BY parameter_definition_id")
    assert query(ours, columns) == query(spines, columns)


# -- the stored form -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("value", "of_spine"), [
    (5, 5), (5.5, 5.5), (True, True), ("\u00e5 \"x\"", "\u00e5 \"x\""), (None, None),
    (MapValue("x", "str", ["a", "b"], [1.0, None]), Map(["a", "b"], [1.0, None])),
    (MapValue("time", "str", ["a", "b"], ["text", 2.5]), Map(["a", "b"], ["text", 2.5], index_name="time")),
    (MapValue("", "float", [1.0, 2.5], [1.0, 2.0]), Map([1.0, 2.5], [1.0, 2.0])),
    (MapValue("time", "date_time", ["2050-01-01 01:00", "2050-01-01T02:00:00"], [1.0, 2.0]),
     Map([DateTime("2050-01-01T01:00:00"), DateTime("2050-01-01T02:00:00")], [1.0, 2.0], index_name="time")),
    (MapValue("x", "duration", ["1h", "2 days"], [1.0, 2.0]), Map([Duration("1h"), Duration("2D")], [1.0, 2.0])),
    (MapValue("time", "str", [], []), Map([], [], index_type=str, index_name="time")),
    (MapValue("period", "str", ["p1", "p2"], [MapValue("x", "str", ["t1"], [MapValue("i", "float", [1.0], [2.0])]), 4.0]),
     Map(["p1", "p2"], [Map(["t1"], [Map([1.0], [2.0], index_name="i")]), 4.0], index_name="period")),
    (ArrayValue("i", "float", [1.0, 2.5]), Array([1.0, 2.5])),
    (ArrayValue("solve", "str", ["a", "b"]), Array(["a", "b"], index_name="solve")),
    (ArrayValue("i", "float", []), Array([])),
])
def test_the_stored_form_is_that_of_spine(value, of_spine):
    assert writer.stored_form(value)[0] == to_database(of_spine)


def test_a_map_that_was_read_is_written_as_it_was(tmp_path):
    db = tmp_path / "read.sqlite"
    stored_map = Map([DateTime("2050-01-01T00:00:00")], [1.0], index_name="time")
    new_db(db, **MODEL, parameter_values=[("node", "west", "inflow", stored_map, "base")])
    (value,) = load_input(db, alternatives="all").values("node", "inflow")
    before = digest(db)
    assert write_input(db, [west("inflow", value.value)], "again").changed == 0
    assert digest(db) == before


def test_all_data_goes_and_the_new_comes_in_one_commit(tmp_path):
    """The same names as before, so nothing of the old rows may stay with them; what is refused takes nothing away."""
    db = tmp_path / "old.sqlite"
    new_db(db, entities=[("node", "west"), ("node", "old")], alternatives=["base", "c"], scenarios=["s"], scenario_alternatives=[("s", "base", "c"), ("s", "c")],
           parameter_values=[("node", "west", "penalty_up", 5.0, "base"), ("node", "west", "inflow", 1.0, "base"),
                             ("node", "west", "node_type", "balance", "c")])
    new = [RemoveAll(), AddAlternative("base"), AddEntity("node", WEST), west("penalty_up", 7.0), SetScenario("s", ["base"])]
    before = digest(db)
    assert len(refused(db, *new, west("penalty_upp", 1.0)).problems) == 1
    assert digest(db) == before
    write_input(db, new, "new")
    rows = database_rows(db)
    assert rows["values"] == {("node", WEST, "penalty_up", "base"): ("float", b"7.0")}
    assert [entity for entity in rows["entities"] if entity[0] == "node"] == [("node", WEST)]
    assert (list(rows["alternatives"]), rows["scenarios"]) == (["base"], {"s": (None, ("base",))})
    write_input(db, [RemoveAll(keep_entities=True)], "empty")
    rows = database_rows(db)
    assert (rows["values"], list(rows["alternatives"])) == ({}, [])
    assert [entity for entity in rows["entities"] if entity[0] == "node"] == [("node", WEST)]


def test_the_rest_goes_without_what_needs_a_refused_change(tmp_path):
    """The unit west has the name of a node, whose class shares its names: with it go its activity, its link and the value of that."""
    db = tmp_path / "own.sqlite"
    new_db(db)
    with open_database_mapping(db) as mapping:
        mapping.add_entity_class(name="place")
        for cls in ("node", "unit"):
            mapping.add_superclass_subclass(superclass_name="place", subclass_name=cls)
        mapping.commit_session("own superclass")
    write_input(db, [AddAlternative("base"), AddEntity("node", WEST)], "a node")
    link = ("west", "west")
    changes = [AddEntity("unit", WEST, where="here"), SetActivity("unit", WEST, "base", True), AddEntity("unit__outputNode", link),
               SetValue("unit__outputNode", link, "other_operational_cost", "base", 1.0), west("inflow", 2.0),
               SetValue("node", WEST, "penalty_up", "base", float("nan"), where="there")]
    error = refused(db, *changes)
    assert [str(refusal) for refusal in error.refused] == [
        "node 'west', parameter 'penalty_up' (alternative 'base'): a number is not a number (NaN) (there)",
        "unit 'west': the name is taken by node 'west', and the classes of the superclass 'place' share their names (here)"]
    assert error.rest[:5] == (1, 0, 0, 0, 0)
    assert [str(refusal) for refusal in error.rest.left_out] == [
        "unit__outputNode 'west, west': needs unit 'west'", "unit 'west' (alternative 'base'): needs unit 'west'",
        "unit__outputNode 'west, west', parameter 'other_operational_cost' (alternative 'base'): needs unit__outputNode 'west, west'"]
    with pytest.raises(InputWriteError):                # one that was not accepted
        write_input(db, changes, "rest", without=error.refused[:1])
    assert write_input(db, changes, "rest", without=error.refused).changed == 1
    assert database_rows(db)["values"] == {("node", WEST, "inflow", "base"): ("float", b"2.0")}


#: One change of each kind that can be refused, and its fault; the database has the node west, base, a superclass place and no
#: extension.
UNFIT = {
    "class": (AddEntity("nod", ("new",)), "there is no class 'nod'"),
    "class of a value": (SetValue("nod", WEST, "inflow", "base", 1.0), "there is no class 'nod'"),
    "class of an activity": (SetActivity("nod", WEST, "base", True), "there is no class 'nod'"),
    "class of an extension": (AddEntity("reserve", ("new",)), "belongs to the extension Reserves (reserves)"),
    "superclass": (AddEntity("place", ("new",)), "does not write to a superclass"),
    "parameter": (SetValue("node", WEST, "penalty_upp", "base", 1.0), "node has no parameter 'penalty_upp'"),
    "parameter of an extension": (SetValue("timeset", ("rp",), "representative_period_weights", "base", time_map(t1=1.0)),
                                  "belongs to the extension Complex solves"),
    "alternative": (SetValue("node", WEST, "penalty_up", "bas", 1.0), "there is no alternative 'bas'"),
    "alternative of an activity": (SetActivity("node", WEST, "bas", True), "there is no alternative 'bas'"),
    "entity": (SetValue("node", ("wes",), "penalty_up", "base", 1.0), "there is no node 'wes'"),
    "element": (AddEntity("unit__outputNode", ("plant", "wes")), "there is no node 'wes'"),
    "number of names": (AddEntity("unit__outputNode", ("plant",)), "has 2 names"),
    "empty name": (AddEntity("node", ("",)), "a name is empty"),
    "empty alternative": (AddAlternative(""), "a name is empty"),
    "list member": (SetValue("node", WEST, "node_type", "base", "ballance"), "'ballance' is not in the list of node_type"),
    "type": (SetValue("node", WEST, "penalty_up", "base", "much"), "parameter 'penalty_up'"),
    "no number": (SetValue("node", WEST, "penalty_up", "base", float("nan"), where="D5"), "a number is not a number (NaN)"),
    "no change": (CannotWrite("a row", "names nothing"), "names nothing"),
    "scenario": (SetScenario("odd", ["base", "bas"]), "there is no alternative 'bas'"),
    "place in a scenario": (AddToScenario("none", "base"), "there is no scenario 'none'"),
    "removal": (RemoveValues("nod", "base"), "there is no class 'nod'"),
}
#: Changes that fit, of the classes of the others and of another one.
FIT = [AddAlternative("more", "a description"), AddEntity("node", ("east",)), AddEntity("unit", ("plant",)), AddEntity("timeset", ("rp",)),
       AddEntity("unit__outputNode", ("plant", "east")), SetActivity("node", ("east",), "base", True), SetValue("node", WEST, "inflow", "base", 2.0),
       SetValue("unit", ("plant",), "existing", "more", 3.0), SetScenario("good", ["base", "more"])]


@pytest.mark.parametrize("kind", [*UNFIT, "all"])
def test_the_rest_is_written_whatever_is_refused(tmp_path, kind):
    """What fits is written as if the rest had never been given: 2 values; east, plant, rp and the link; more; good; the activity."""
    clean, db = tmp_path / "clean.sqlite", tmp_path / "db.sqlite"
    for path in (clean, db):
        initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path), extensions=(), verbose=False)
        with open_database_mapping(path) as mapping:
            mapping.add_entity_class(name="place")
            mapping.add_superclass_subclass(superclass_name="place", subclass_name="connection")
            mapping.commit_session("own superclass")
        write_input(path, [AddAlternative("base"), AddEntity("node", WEST)], "before")
    write_input(clean, FIT, "the good ones")
    # Two kinds are values of the same parameter, which one write cannot set twice: "all" has them in alternatives of their own.
    unfit = [(AddAlternative(f"a{at}"), SetValue(change.cls, change.byname, change.parameter, f"a{at}", change.value, change.where))
             if isinstance(change, SetValue) and change.alternative == "base" else (change,)
             for at, (change, _fault) in enumerate(UNFIT.values())] if kind == "all" else [(UNFIT[kind][0],)]
    changes = [change for group in unfit for change in group] + FIT
    error = refused(db, *changes)
    faults = [fault for _change, fault in UNFIT.values()] if kind == "all" else [UNFIT[kind][1]]
    assert len(error.refused) == len(faults)
    assert all(any(fault in problem for problem in error.problems) for fault in faults)
    more = sum(len(group) - 1 for group in unfit)
    assert error.rest == (2, 4, 1 + more, 1, 1, ())
    write_input(db, changes, "the rest", without=error.refused)
    got, wanted = database_rows(db), database_rows(clean)
    assert [name for name in got["alternatives"] if not name.startswith("a")] == list(wanted["alternatives"])
    assert {key: rows for key, rows in got.items() if key != "alternatives"} == {
        key: rows for key, rows in wanted.items() if key != "alternatives"}


def test_what_needs_a_refused_alternative_or_scenario_goes_with_it(db):
    """An alternative without a name: its value, its activity and its scenario, and the place in that scenario."""
    write_input(db, [AddAlternative("base")], "before")
    error = refused(db, AddAlternative(""), west("inflow", 1.0, ""), SetActivity("node", WEST, "", True), SetScenario("s", ["base", ""]),
                    AddToScenario("s", "base", on_top=True), west("inflow", 2.0))
    assert [str(refusal) for refusal in error.rest.left_out] == [
        "node 'west' (alternative ''): needs the alternative ''", "node 'west', parameter 'inflow' (alternative ''): needs the alternative ''",
        "scenario 's': needs the alternative ''", "scenario 's': needs the scenario 's'"]
    assert error.rest[:5] == (1, 0, 0, 0, 0)


def test_the_rest_counts_what_the_database_has_as_changes_of_it(tmp_path):
    """There are west, base with a text and the scenario s.  New: east, a and t.  Changed: the text of west, and s, which gets a."""
    db = tmp_path / "there.sqlite"
    new_db(db, entities=[("node", "west")], alternatives=[("base", "a text")], scenarios=["s"], scenario_alternatives=[("s", "base")],
           parameter_values=[("node", "west", "inflow", 1.0, "base")])
    error = refused(db, CannotWrite("a row", "a fault"), AddEntity("node", WEST, "new"), AddEntity("node", ("east",)), AddAlternative("a"),
                    AddAlternative("base", "a text"), SetScenario("s", ["base", "a"]), SetScenario("t", ["base"]), west("inflow", 2.0),
                    west("penalty_up", 2.0), keep_existing=True)
    assert error.rest == (1, 1, 1, 1, 2, ())


@pytest.mark.parametrize(("there", "given", "order"), [
    ([("a", 1), ("b", 2)], ["base", "b", "a"], None),               # base would come where a is: refused
    ([("base", 1), ("a", 2), ("b", 3)], ["base", "b", "a"], True),
    ([("base", 1), ("a", 2), ("b", 3)], ["base", "b"], False),      # base below b in both
    ([("b", 5)], ["b", "a"], True),                                 # a comes at rank 2, below b
], ids=["refused", "turned", "fewer", "new one below"])
def test_a_scenario_that_keeps_another_order_is_named(tmp_path, there, given, order):
    db = tmp_path / "order.sqlite"
    new_db(db, alternatives=["base", "a", "b"], scenarios=["s"])
    with open_database_mapping(db) as mapping:
        for name, rank in there:
            mapping.add_scenario_alternative(scenario_name="s", alternative_name=name, rank=rank)
        mapping.commit_session("ranks")
    if order is None:
        assert "as alternative 1 of the scenario" in refused(db, SetScenario("s", given), keep_existing=True).problems[0]
        return
    assert write_input(db, [SetScenario("s", given)], "scenario", keep_existing=True).kept == (
        ("the scenario 's' with another order of alternatives",) if order else ())


def test_what_the_database_has_is_kept_and_named(tmp_path):
    db = tmp_path / "kept.sqlite"
    new_db(db, entities=[("node", "west")], alternatives=["base", "b", "x"], scenarios=["s", "t"],
           scenario_alternatives=[("s", "base"), ("t", "base", "x"), ("t", "x")],
           parameter_values=[("node", "west", "inflow", 1.0, "base")])
    write_input(db, [SetActivity("node", WEST, "base", False)], "activity")
    changes = [west("inflow", 2.0), west("penalty_up", 3.0), SetActivity("node", WEST, "base", True), SetScenario("s", ["base", "b"])]
    clash = SetScenario("t", ["base", "b"])             # x is second there
    with pytest.raises(InputWriteError) as raised:
        write_input(db, [*changes, clash], "add", keep_existing=True)
    assert raised.value.problems == [
        "scenario 't': the database has 'x' as alternative 2 of the scenario, where 'b' would come"]
    written = write_input(db, changes, "add", keep_existing=True)
    assert written.kept == ("node 'west', parameter 'inflow' (alternative 'base')", "the activity of node 'west' (alternative 'base')")
    rows = database_rows(db)
    assert rows["values"] == {("node", WEST, "inflow", "base"): ("float", b"1.0"), ("node", WEST, "penalty_up", "base"): ("float", b"3.0")}
    assert {name: stack for name, (_text, stack) in rows["scenarios"].items()} == {"s": ("base", "b"), "t": ("base", "x")}


def test_descriptions_and_metadata(tmp_path):
    db = tmp_path / "texts.sqlite"
    new_db(db, entities=[("node", "west")])
    write_input(db, [AddEntity("node", WEST, "a node"), AddEntity("node", ("east",), "new"), SetMetadata("m", "1")], "texts")
    assert write_input(db, [AddEntity("node", WEST)], "none").changed == 0
    write_input(db, [SetMetadata("m", "2", lambda stored, new: stored + new)], "joined")
    with open_database_mapping(db) as mapping:
        assert {item["name"]: item["description"] for item in mapping.find_entities(entity_class_name="node")} == {
            "west": "a node", "east": "new"}
        assert [item["value"] for item in mapping.get_items("metadata") if item["name"] == "m"] == ["12"]


def test_a_database_at_the_version_of_an_older_workbook(tmp_path):
    db = tmp_path / "now.sqlite"
    new_db(db)
    with pytest.raises(InputWriteError, match="is at data version .*, not 89.  It was not changed."):
        write_input(db, [AddEntity("node", WEST)], "old", data_version=89)
