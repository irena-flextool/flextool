"""How a long run that writes to the input database ends before its time: a stop from the FlexTool window, Ctrl+C, a failed solve,
a database that is lost.  The calibration and the net-load iteration end in the same way (:func:`end_unfinished`): what was
found is saved in a file, the database is put right, and one message tells both and what the database holds now."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from flextool._errors import FlexToolConfigError
from flextool.input_data._when_free import Wait, WaitStopped
from flextool.run_record import RUN_STOP_FILE_ENV, read_stop_reason

#: How many seconds the restore waits for a busy database after a stop, each time that it has to (at its start and at its commit).
#: The window ends the job 20 s after the stop, and itself waits 15 s when it is closed.
RESTORE_WAIT_S = 5.0


def stop_requested() -> str | None:
    """The reason in this process's stop file (``FLEXTOOL_RUN_STOP_FILE``), ``None`` when no stop was asked."""
    path = os.environ.get(RUN_STOP_FILE_ENV)
    return read_stop_reason(path) if path else None


#: How long a write or a read of a long run waits for a database that another program is using: hours of solves are not given up
#: for it.  The stop of the FlexTool window ends the wait.
LONG_WAIT = Wait(600.0, stop_requested)


class IterationInDatabase:
    """Of which iteration the values are that the database has: known, but for a write that was interrupted."""

    def __init__(self) -> None:
        self._written: int | None = None
        self._begun: int | None = None

    @property
    def any(self) -> bool:
        """Whether this run may have written."""
        return self._begun is not None

    @contextmanager
    def written(self, k: int) -> Iterator[None]:
        """The block writes the values of iteration *k*, whole or not at all: a ``FlexToolConfigError`` says that it did not."""
        self._begun = k
        try:
            yield
        except FlexToolConfigError:
            self._begun = self._written
            raise
        self._written = k

    def __str__(self) -> str:
        if self._written in (None, self._begun):
            return f"iteration {self._begun}"
        return f"iteration {self._written} or {self._begun}"


def was_stopped(why: BaseException) -> bool:
    """Whether the run ends because the user stopped it."""
    return isinstance(why, (KeyboardInterrupt, WaitStopped)) or stop_requested() is not None


def reason_of(why: BaseException) -> str:
    return "stopped with Ctrl+C" if isinstance(why, KeyboardInterrupt) else str(why) or type(why).__name__


def end_unfinished(why: BaseException, *, save: Callable[[], str | None], restore: Callable[[float | Wait], None],
                   restored: Callable[[], str], not_restored: Callable[[str], str]) -> str:
    """The message of a run that ends with *why*, a line for each step.

    *save* comes first: it saves what the run found and tells where, or ``None`` when there is nothing.  Then *restore* puts
    the database right; it gets the time to wait for it, which is short after a stop.  *restored* tells what the database holds
    then; *not_restored* the same after a failure, of which it gets the reason.  Ctrl+C during the restore is such a failure."""
    lines = [reason_of(why), save()]
    try:
        restore(RESTORE_WAIT_S if was_stopped(why) else LONG_WAIT)
    except (FlexToolConfigError, KeyboardInterrupt) as exc:
        lines.append(not_restored(f"{reason_of(exc).rstrip('.')}."))
    else:
        lines.append(restored())
    return "\n".join(line for line in lines if line)
