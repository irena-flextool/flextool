"""The one writer of input data: a tool gives its changes and they are written whole, in one commit, or not at all.

* :func:`write_input` takes the changes (:mod:`flextool.input_writer._changes`), in FlexTool's names and values;
* :func:`keep_values` keeps the values of a class in an alternative, for :class:`PutBack`;
* the changes are checked against the database by the rules and in the words of a run (:mod:`flextool.input_writer._checks`);
* :mod:`flextool.input_writer.spine` writes a Spine database and is the only module here that knows its format.
"""

from __future__ import annotations

import os
from collections.abc import Collection, Iterable

from flextool.input_data._when_free import Wait, WaitStopped
from flextool.input_writer._changes import (
    AddAlternative,
    AddEntity,
    AddToScenario,
    ByName,
    CannotWrite,
    Change,
    InputWriteError,
    KeptValues,
    PutBack,
    Refusal,
    RemoveAll,
    RemoveAlternative,
    RemoveValues,
    Rest,
    SetActivity,
    SetMetadata,
    SetScenario,
    SetValue,
    Written,
)

__all__ = [
    "AddAlternative",
    "AddEntity",
    "AddToScenario",
    "CannotWrite",
    "Change",
    "InputWriteError",
    "KeptValues",
    "PutBack",
    "Refusal",
    "RemoveAll",
    "RemoveAlternative",
    "RemoveValues",
    "Rest",
    "SetActivity",
    "SetMetadata",
    "SetScenario",
    "SetValue",
    "Wait",
    "WaitStopped",
    "Written",
    "keep_values",
    "numbers_of",
    "write_input",
]

#: How many seconds a write waits for a database that another program is using.  A step at the end of a long run waits longer.
WAIT_S = 30.0


def write_input(target: str | os.PathLike[str], changes: Iterable[Change], message: str, *,
                extensions: Iterable[str] = (), wait: float | Wait = WAIT_S, keep_existing: bool = False,
                without: Collection[Refusal] = (), data_version: int | None = None) -> Written:
    """Write the *changes* to the input database *target* (a path, a URL or the address of a Spine DB server; a filter of the
    URL is left out), with the *extensions* that it lacks, in one commit with the text *message*.

    The changes may come in any order and are read once.  They are done as: extensions, removals, alternatives, entities,
    activity, values, scenarios.  Nothing to do is no error and no commit.  *wait* is how many seconds a database that
    another program is using is waited for; a wait that may last longer than half a minute is told in the log.  Other programs
    can read meanwhile, but not during a large commit, nor while the commit waits for one that is still reading (at most *wait*).
    A :class:`Wait` also says when to stop waiting: :class:`WaitStopped`.  Ctrl+C is heard within about a second.

    With *keep_existing* a value or an activity that the database has stays, and so do the alternatives of a scenario: those of a
    :class:`SetScenario` come beside them, at the ranks of its list.  ``Written.kept`` names the values and activities, and a
    scenario whose alternatives are in another order than in the list.

    *without* are the refusals of an earlier call with the same changes (``InputWriteError.refused``): the changes that do not fit for
    just these reasons are left out, with those that need one of them, and the rest is written.

    *data_version* is for a file that is built at the version of an older workbook and upgraded after: the database must be at that
    version, and the types of the values, which are those of the current version, are not checked.

    A parameter that FlexTool does not have is written with a value of any type, also of one that its definition does not
    allow: a run does not check it either.

    Raises :class:`InputWriteError` when a change does not fit the database (with every such change), when the database
    is in use for longer than *wait*, and when it cannot be written; ``InputVersionError`` for one at another data
    version.  The database is then as it was; when the unfinished change of a full disk cannot be taken back at once, the
    message says so instead.  An error after the commit is a warning in the log, as the data is written.  A fault of the calling tool (the same value set twice, a value that is not
    a number) is a ``ValueError``."""
    from flextool.input_writer import spine

    return spine.write_input(target, changes, message, extensions=extensions, wait=wait, keep_existing=keep_existing,
                             without=without, data_version=data_version)


def keep_values(target: str | os.PathLike[str], cls: str, alternative: str, *, wait: float | Wait = WAIT_S) -> KeptValues:
    """The values of the class *cls* in the *alternative* of the input database *target* as they are stored, for
    :class:`PutBack`; empty when there are none.  It only reads, so another program may be writing until its commit."""
    from flextool.input_writer import spine

    return spine.keep_values(target, cls, alternative, wait=wait)


def numbers_of(kept: KeptValues) -> list[tuple[ByName, str, tuple, object]]:
    """The *kept* values for a table: ``(byname, parameter, keys, value)`` for each, or for each entry of a map with the keys that
    lead to it, in the order of the names."""
    from flextool.input_writer import spine

    return spine.numbers_of(kept)
