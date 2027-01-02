"""The waits for a database that another program has locked (``flextool.input_data._when_free``), without a race of seconds."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterator

from flextool.input_data import _when_free


class Clock:
    """The time of ``Waiting``, which goes on only in the attempts and the pauses."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def count_the_turns(monkeypatch) -> None:
    """Each attempt that finds the database locked lasts exactly the turn that it was given, for the clock of ``Waiting``.  SQLite
    waits for a real lock all the same, in several short sleeps, which Windows and macOS make longer than asked: one turn of 0.1 s can
    take the 0.3 s of a whole wait, which then ends before there is anything to say."""
    clock, turns = Clock(), _when_free.Waiting.turns

    def counted(self, attempt):
        def one(seconds: float):
            try:
                return attempt(seconds)
            except Exception:
                clock.now += seconds
                raise

        return turns(self, one)

    monkeypatch.setattr(_when_free, "time", clock)
    monkeypatch.setattr(_when_free.Waiting, "turns", counted)


class _Calls(logging.Handler):
    def __init__(self, call: Callable[[], object]) -> None:
        super().__init__(logging.WARNING)
        self._call = call

    def emit(self, _record: logging.LogRecord) -> None:
        self._call()


@contextlib.contextmanager
def when_told(call: Callable[[], object]) -> Iterator[None]:
    """In the block, *call* is made when the log says what is waited for, in the thread that waits: the sure sign that it does."""
    logger, handler = logging.getLogger(_when_free.__name__), _Calls(call)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
