"""``load_when_free``: a tool that writes reads with the waiting time and the words of its writes."""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import closing

import pytest

from flextool._errors import FlexToolConfigError
from flextool.input_data import _when_free, load_when_free
from tests.db_utils import new_db


@pytest.fixture
def path(tmp_path):
    new_db(tmp_path / "in.sqlite", alternatives=["base"], scenarios=[("s", True)], scenario_alternatives=[("s", "base")],
           entities=[("node", "west")], entity_alternatives=[("node", "west", "base", True)])
    return tmp_path / "in.sqlite"


def _locked(path) -> sqlite3.Connection:
    """Another program in the middle of its commit, when nobody can read."""
    connection = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    connection.execute("BEGIN EXCLUSIVE")
    return connection


def _wait_told(records) -> list[str]:
    return [record.getMessage() for record in records if record.name == _when_free.__name__]


@pytest.mark.parametrize("say_after, told", [(30.0, 0), (0.1, 1)])
def test_a_database_that_stays_locked_is_named(path, monkeypatch, caplog, say_after, told):
    monkeypatch.setattr(_when_free, "SAY_AFTER", say_after)
    with closing(_locked(path)), caplog.at_level(logging.WARNING), pytest.raises(FlexToolConfigError) as error:
        load_when_free(f"sqlite:///{path.as_posix()}", "s", wait=0.3)
    assert str(error.value) == "in.sqlite is in use by another program (waited 0.3 s): close it, or let it finish, and run the step again."
    assert _wait_told(caplog.records) == [f"Waiting for {path}: another program is using it (at most 0.3 s)."] * told


def test_a_database_that_becomes_free_is_read(path, monkeypatch, caplog):
    monkeypatch.setattr(_when_free, "SAY_AFTER", 0.1)
    with closing(_locked(path)) as other:
        release = threading.Timer(0.5, other.execute, ["ROLLBACK"])
        release.start()
        with caplog.at_level(logging.WARNING):
            data = load_when_free(path, "s", wait=60.0, classes=["node"])
        release.join()
    assert list(data.entities("node")) == [("west",)] and len(_wait_told(caplog.records)) == 1


def test_another_error_is_that_of_the_loader(path):
    with pytest.raises(FlexToolConfigError, match="no_such"):
        load_when_free(path, "no_such", wait=0.1)
