"""What FlexTool does while another program has a database locked: how long it waits, and what it says."""

from __future__ import annotations

import logging
import os
from typing import Any

from flextool._errors import FlexToolConfigError
from flextool.input_data._data import InputData
from flextool.input_data.spine import load_input
from flextool.sqlite_url import sqlite_file_path
from flextool.update_flextool.db_handle import shown_url
from flextool.update_flextool.frozen import is_locked

_logger = logging.getLogger(__name__)

#: After how many seconds of a longer wait for another program the log says what is waited for.
SAY_AFTER = 30.0
#: The line of the log, with the name of the database and the seconds of the whole wait.
WAITING = "Waiting for %s: another program is using it (at most %g s)."


def in_use(name: str, wait: float) -> str:
    """The message for the database *name* that was still locked after *wait* seconds."""
    return f"{name} is in use by another program (waited {wait:g} s): close it, or let it finish, and run the step again."


def load_when_free(source: str | os.PathLike[str], scenario: str | None, wait: float, options: dict[str, Any]) -> InputData:
    """:func:`flextool.input_data.load_when_free`."""
    path = sqlite_file_path(source)
    turns = [wait] if wait <= SAY_AFTER else [SAY_AFTER, wait - SAY_AFTER]
    for turn, seconds in enumerate(turns, 1):
        try:
            return load_input(source, scenario, lock_timeout=seconds, **options)
        except Exception as exc:
            if not is_locked(exc):
                raise
            locked = exc
        if turn < len(turns):
            _logger.warning(WAITING, path or shown_url(str(source)), wait)
    raise FlexToolConfigError(in_use(path.name if path else shown_url(str(source)), wait)) from locked
