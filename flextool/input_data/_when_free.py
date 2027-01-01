"""What FlexTool does while another program has a database locked: how long it waits, in what turns, and what it says.

The wait is made of short turns (:meth:`Waiting.turns`).  Inside one turn SQLite waits, and Python handles no signal then, so one
long wait would keep Ctrl+C and a stop from the FlexTool window waiting too."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from flextool._errors import FlexToolConfigError, InputInUseError
from flextool.input_data import InputData, load_input
from flextool.sqlite_url import sqlite_file_path
from flextool.update_flextool.db_handle import shown_url
from flextool.update_flextool.frozen import is_locked

_logger = logging.getLogger(__name__)
_T = TypeVar("_T")

#: After how many seconds of a longer wait for another program the log says what is waited for.
SAY_AFTER = 30.0
#: The line of the log, with the name of the database, who is using it and the seconds of the whole wait.
WAITING = "Waiting for %s: %s (at most %g s)."
#: How many seconds SQLite waits in one turn: Ctrl+C and a stop wait at most this long.
TURN = 1.0
#: The longest turn, for a read that was locked out after it had begun (:meth:`Waiting.turns`).
LONGEST_TURN = 5.0
#: The pause after a turn that ended at once (SQLite does not wait where that could be a deadlock).
_PAUSE = 0.05


class WaitStopped(FlexToolConfigError):
    """The wait for a database was asked to stop (:attr:`Wait.stop`).  Nothing was written."""


@dataclass(frozen=True, slots=True)
class Wait:
    """How long a database that another program is using is waited for: *seconds*, or until *stop*, which is asked after each
    turn, returns a reason."""

    seconds: float
    stop: Callable[[], str | None] = lambda: None


def in_use(name: str, wait: float) -> str:
    """The message for the database *name* that was still locked after *wait* seconds."""
    return str(InputInUseError(name, wait))


def _by_flextool(exc: Exception) -> bool:
    """Whether it is this program itself that is reading the database (a nodal-db file, in another thread)."""
    return isinstance(exc, InputInUseError) and exc.by_flextool


class Waiting:
    """One wait for the database *name*, from now or the last :meth:`start`."""

    def __init__(self, name: str, wait: float | Wait) -> None:
        self._name = name
        self._wait = wait if isinstance(wait, Wait) else Wait(wait)
        self.start()

    @property
    def seconds(self) -> float:
        return self._wait.seconds

    def start(self) -> None:
        """Count the time anew."""
        self._begun, self._said = time.monotonic(), self.seconds <= SAY_AFTER

    def turns(self, attempt: Callable[[float], _T]) -> _T:
        """What *attempt* returns.  It gets the seconds that SQLite may wait, and is made again as long as the database is locked:
        its error of the last turn is raised when the time is over, :class:`WaitStopped` when the wait is to stop.

        An attempt that lasted much longer than its turn had begun to read before it was locked out.  The next one gets a longer
        turn, so that a long read ends also beside a program that writes often."""
        longest = TURN
        while True:
            begun = time.monotonic()
            turn = min(longest, max(self._begun + self.seconds - begun, 0.0))
            if not self._said:
                turn = min(turn, max(self._begun + SAY_AFTER - begun, 0.0))
            try:
                return attempt(turn)
            except Exception as exc:
                now = time.monotonic()
                if not is_locked(exc) or now - self._begun >= self.seconds:
                    raise
                if reason := self._wait.stop():
                    user = "FlexTool is still reading for something else" if _by_flextool(exc) else "another program is using"
                    raise WaitStopped(f"the wait for {self._name}, which {user}, was stopped ({reason})") from exc
                used = "FlexTool is still reading it for something else" if _by_flextool(exc) else "another program is using it"
            if not self._said and now - self._begun >= SAY_AFTER:
                self._said = True
                _logger.warning(WAITING, self._name, used, self.seconds)
            if now - begun > 2 * longest:
                longest = min(2 * longest, LONGEST_TURN)
            if now - begun < _PAUSE:
                time.sleep(_PAUSE)


def load_when_free(source: str | os.PathLike[str], scenario: str | None, wait: float | Wait, options: dict[str, Any]) -> InputData:
    """:func:`flextool.input_data.load_when_free`."""
    return when_free(source, wait, lambda seconds: load_input(source, scenario, lock_timeout=seconds, **options))


def when_free(source: str | os.PathLike[str], wait: float | Wait, attempt: Callable[[float], _T]) -> _T:
    """What *attempt* returns, which reads the database *source* (:meth:`Waiting.turns`).  One that stays locked for the whole *wait*
    is an ``InputInUseError`` that names it."""
    path = sqlite_file_path(source)
    waiting = Waiting(str(path or shown_url(str(source))), wait)
    try:
        return waiting.turns(attempt)
    except Exception as exc:
        if isinstance(exc, WaitStopped) or not is_locked(exc):
            raise
        raise InputInUseError(path.name if path else shown_url(str(source)), waiting.seconds,
                              by_flextool=_by_flextool(exc)) from exc
