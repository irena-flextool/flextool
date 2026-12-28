"""What the window keeps about runs whose result folder cannot tell it: a run that failed before its folder existed,
and a run whose final run record could not be written.  Both live as long as the execution manager (one project
in one session); the run record on disk is the truth for every other run."""

from __future__ import annotations

import errno
import tempfile
from dataclasses import dataclass
from pathlib import Path

#: The words of an ``OSError`` the user can act on, by ``errno``.
_ERRNO_WORDS = {
    errno.ENOSPC: "no space left on the disk",
    errno.EACCES: "permission denied",
    errno.EPERM: "permission denied",
    errno.EROFS: "the disk is read-only",
}


def os_error_words(exc: OSError) -> str:
    """*exc* in plain words: ``no space left on the disk``, ``permission denied``, else its own text."""
    words = _ERRNO_WORDS.get(exc.errno) if exc.errno is not None else None
    if words is not None:
        return words
    return (exc.strerror or str(exc)).lower()


@dataclass(frozen=True)
class FailedRun:
    """A scenario run that failed before its result folder existed: the executed list shows it as a red row."""

    source_number: int
    scenario_name: str
    folder: Path
    reason: str
    finish_timestamp: str
    #: The job's log as the Execution jobs window showed it (▶ of the row shows it).
    log_lines: tuple[str, ...]


def shown_path(path: Path, project_path: Path) -> str:
    """*path* relative to the project when it is inside it (POSIX), else as it is."""
    try:
        return path.relative_to(project_path).as_posix()
    except ValueError:
        return str(path)


def missing_folder_reason(folder: Path, project_path: Path, returncode: int | None) -> str:
    """Why a failed run left no result folder *folder*: the deepest folder above it that exists cannot take a new
    file (a temporary file is tried there: permission denied, a full or read-only disk), else the exit code."""
    parent = folder.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    try:
        with tempfile.TemporaryFile(dir=parent):
            pass
    except OSError as exc:
        return f"could not write the results: {os_error_words(exc)} on {shown_path(parent, project_path)}"
    code = f" (exit code {returncode})" if returncode is not None else ""
    return f"the run failed before it made its result folder{code}"


def unwritten_record_reason(exc: OSError) -> str:
    """The reason of a run whose final run record could not be written."""
    return f"results may be incomplete: the run record could not be written ({os_error_words(exc)})"
