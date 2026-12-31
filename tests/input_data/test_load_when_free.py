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


class _Clock:
    """The time of ``Waiting``, which goes on only in the attempts and the pauses."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _turns(monkeypatch, wait, lasting) -> tuple[list[float], float]:
    """The turns of a wait on a database that stays locked, and the time of its end; the *n*-th attempt lasts *lasting(n, turn)*."""
    clock, turns = _Clock(), []
    monkeypatch.setattr(_when_free, "time", clock)

    def attempt(seconds: float) -> None:
        turns.append(seconds)
        clock.now += lasting(len(turns), seconds)
        raise sqlite3.OperationalError("database is locked")

    with pytest.raises((sqlite3.OperationalError, _when_free.WaitStopped)):
        _when_free.Waiting("in.sqlite", wait).turns(attempt)
    return turns, clock.now


def test_the_turns_of_a_wait_are_short_and_add_up_to_the_whole(monkeypatch):
    assert _turns(monkeypatch, 3.5, lambda n, turn: turn) == ([1.0, 1.0, 1.0, 0.5], 3.5)


def test_a_turn_that_ends_at_once_is_followed_by_a_pause(monkeypatch):
    turns, end = _turns(monkeypatch, 1.0, lambda n, turn: 0.0)
    assert 20 <= len(turns) <= 22 and end == pytest.approx(1.05, abs=0.06)


def test_a_read_that_was_locked_out_after_it_began_gets_longer_turns(monkeypatch):
    """Each attempt reads for 10 s before it is locked out: the turns double to at most 5 s."""
    turns, _ = _turns(monkeypatch, 28.0, lambda n, turn: 10.0)
    assert turns == [1.0, 2.0, 4.0]


def test_a_stop_is_asked_after_each_turn(monkeypatch):
    answers = iter([None, None, "stopped"])
    assert _turns(monkeypatch, _when_free.Wait(600.0, lambda: next(answers)), lambda n, turn: turn) == ([1.0] * 3, 3.0)
