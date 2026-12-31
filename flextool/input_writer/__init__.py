"""The one writer of input data: a tool gives its changes and they are written whole, in one commit, or not at all.

* :func:`write_input` takes the changes (:mod:`flextool.input_writer._changes`), in FlexTool's names and values;
* :func:`keep_values` keeps the values of a class in an alternative, for :class:`PutBack`;
* the changes are checked against the database by the rules and in the words of a run (:mod:`flextool.input_writer._checks`);
* :mod:`flextool.input_writer.spine` writes a Spine database and is the only module here that knows its format.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

from flextool.input_writer._changes import (
    AddAlternative,
    AddEntity,
    AddToScenario,
    Change,
    InputWriteError,
    KeptValues,
    PutBack,
    RemoveAlternative,
    RemoveValues,
    SetActivity,
    SetScenario,
    SetValue,
    Written,
)

__all__ = [
    "AddAlternative",
    "AddEntity",
    "AddToScenario",
    "Change",
    "InputWriteError",
    "KeptValues",
    "PutBack",
    "RemoveAlternative",
    "RemoveValues",
    "SetActivity",
    "SetScenario",
    "SetValue",
    "Written",
    "keep_values",
    "write_input",
]

#: How many seconds a write waits for a database that another program is using.  A step at the end of a long run waits longer.
WAIT_S = 30.0


def write_input(target: str | os.PathLike[str], changes: Iterable[Change], message: str, *,
                extensions: Iterable[str] = (), wait: float = WAIT_S) -> Written:
    """Write the *changes* to the input database *target* (a path, a URL or the address of a Spine DB server; a filter of the
    URL is left out), with the *extensions* that it lacks, in one commit with the text *message*.

    The changes may come in any order and are read once.  They are done as: extensions, removals, alternatives, entities,
    activity, values, scenarios.  Nothing to do is no error and no commit.  *wait* is how many seconds a database that
    another program is using is waited for; a wait that may last longer than half a minute is told in the log.

    Raises :class:`InputWriteError` when a change does not fit the database (with every such change), when the database
    is in use for longer than *wait*, and when it cannot be written; ``InputVersionError`` for one at another data
    version.  The database is then as it was.  A fault of the calling tool (the same value set twice, a value that is not
    a number) is a ``ValueError``."""
    from flextool.input_writer import spine

    return spine.write_input(target, changes, message, extensions=extensions, wait=wait)


def keep_values(target: str | os.PathLike[str], cls: str, alternative: str, *, wait: float = WAIT_S) -> KeptValues:
    """The values of the class *cls* in the *alternative* of the input database *target* as they are stored, for
    :class:`PutBack`; empty when there are none."""
    from flextool.input_writer import spine

    return spine.keep_values(target, cls, alternative, wait=wait)
