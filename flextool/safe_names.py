"""Names from input data that become file and folder names, and the folders FlexTool may empty or remove.

A scenario name is the name of its result folders (``output_parquet/<name>/``, ``output_csv/<name>/``,
``output_plots/<name>/``, and ``work/<name>_<N>/`` in the FlexTool window) and is passed to FlexTool's own commands
as an argument.  Input databases do not limit names, and they can come from someone else, so every place where a
run starts checks the name with :func:`output_name_problem`; the folder cleanups check with :func:`require_inside`
that what they empty or remove is inside the folder it belongs to; plot file names go through
:func:`safe_file_component`.

The rules (:func:`output_name_problem`) refuse only what cannot be a single folder name, or would be read as
something else: an empty name, ``.`` and ``..``, ``/`` and ``\\``, a control character, a leading ``-`` (it would be
read as an option of a FlexTool command), a drive prefix such as ``C:``, and the names Windows reserves for devices
(``CON``, ``NUL``, ``COM1``, ...).  On Windows also the characters ``< > : " | ? *`` and a trailing dot or space,
which Windows does not allow in file names.  Letters of any alphabet, digits, spaces and punctuation such as
``_ - . ( ) , + = @`` stay allowed.

Names inside the model are checked when a run reads its input (``input_derivation``): an entity name must not hold
what breaks reading the results back (:func:`lp_name_problem`), nor must a time step name; a period name is also
part of the name of a nested solve (:func:`period_name_problem`); a solve name is also part of file names on any
system (:func:`solve_name_problem`), and a result's display name in the ``rename`` section of the output settings
is a CSV file name and an Excel sheet name (:func:`display_name_problem`).
"""
from __future__ import annotations

import os
import re
import sys
from collections.abc import Collection, Iterable
from pathlib import Path

#: Device names Windows reserves, with or without an extension (``CON``, ``nul.txt``).
_WINDOWS_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                               *(f"LPT{i}" for i in range(1, 10))})
_WINDOWS_BAD_CHARS = frozenset('<>:"|?*')
_CONTROL = re.compile("[\x00-\x1f\x7f-\x9f]")
_DRIVE = re.compile(r"^[A-Za-z]:")
#: The end FlexTool gives the name of a roll of a rolling solve (``<solve>_roll_<n>``).
_ROLL_SUFFIX = re.compile(r"_roll_\d+$")


class UnsafeNameError(ValueError):
    """A name from the input data cannot be used as a file or folder name."""


class UnsafePathError(RuntimeError):
    """A folder FlexTool was about to empty or remove is not inside the folder it belongs to."""


def file_name_problem(name: object, *, windows: bool = True) -> str | None:
    """Why *name* cannot be (a part of) a file or folder name (``None`` when it can): empty, ``.`` or ``..``, ``/``
    or ``\\``, a control character, a name Windows reserves for devices, and with *windows* (the default: names from a
    database move between machines) the characters ``< > : " | ? *`` and a trailing dot or space."""
    if not isinstance(name, str) or not name:
        return "is empty"
    if name in (".", ".."):
        return "is '.' or '..'"
    reason = _file_character_problem(name, windows=windows)
    if reason is not None:
        return reason
    if _is_windows_reserved(name):
        return _RESERVED_REASON
    if windows and name.endswith((".", " ")):
        return _TRAILING_REASON
    return None


def windows_component_problem(part: str) -> str | None:
    """Why *part* (one component of a path that has no ``/`` or ``\\``) cannot be a file or folder name on
    Windows (``None`` when it can): a control character or one of ``< > : " | ? *``, a trailing dot or space, a
    name Windows reserves for devices.  The Windows rules of :func:`file_name_problem`, for a project package's
    member names."""
    if _CONTROL.search(part) or any(c in _WINDOWS_BAD_CHARS for c in part):
        return 'holds a character Windows does not allow in file names (< > : " | ? * or a control character)'
    if part.endswith((".", " ")):
        return _TRAILING_REASON
    if _is_windows_reserved(part):
        return _RESERVED_REASON
    return None


def typed_name_problem(name: str, what: str = "name") -> str | None:
    """Why *name*, typed in the FlexTool window for a project or a file in it, cannot be used (``None`` when it
    can), as a sentence: :func:`file_name_problem` (on every system: a project moves between machines), a leading
    or trailing space, and a leading ``.`` (the project list and the input sources hide such names, and a project
    import unpacks into ``.<name>.partial``).  *what* names it in the sentence ("project name")."""
    if not name.strip():
        return f"Enter a {what}."
    if name != name.strip():
        return f"The {what} '{name}' starts or ends with a space."
    reason = file_name_problem(name)
    if reason is not None:
        return f"The {what} '{name}' {reason}."
    if name.startswith("."):
        return f"The {what} '{name}' starts with '.', and FlexTool hides such names."
    return None


def _is_windows_reserved(name: str) -> bool:
    return name.split(".", 1)[0].rstrip(" ").upper() in _WINDOWS_RESERVED


_RESERVED_REASON = "is a name Windows reserves for devices (CON, PRN, AUX, NUL, COM1-9, LPT1-9)"
_TRAILING_REASON = "ends with a dot or a space, which Windows drops"


def _file_character_problem(name: str, *, windows: bool = True) -> str | None:
    """Why *name* cannot be any part of a file name for a character it holds (``None`` when it can): ``/`` or
    ``\\``, a control character, and with *windows* the characters ``< > : " | ? *``."""
    if "/" in name or "\\" in name:
        return "holds '/' or '\\'"
    if _CONTROL.search(name):
        return "holds a control character (such as a line break or an escape character)"
    if windows and any(c in _WINDOWS_BAD_CHARS for c in name):
        return 'holds a character Windows does not allow in file names (< > : " | ? *)'
    return None


def output_name_problem(name: object, *, windows: bool | None = None) -> str | None:
    """Why *name* cannot name a result folder or be passed to a FlexTool command (``None`` when it can):
    :func:`file_name_problem`, a leading ``-`` and a drive prefix.

    *windows* (default: whether this is Windows) adds the characters and trailing dots or spaces Windows does not
    allow in file names.
    """
    if isinstance(name, str) and name.startswith("-"):
        return "starts with '-'"
    if isinstance(name, str) and _DRIVE.match(name):
        return "starts with a drive letter and ':'"
    return file_name_problem(name, windows=(sys.platform == "win32") if windows is None else windows)


def lp_name_problem(name: str) -> str | None:
    """Why the entity name *name* cannot be an index of the model's variables and constraints (``None`` when it can):
    a comma or an edge ``'`` makes the LP names ``v_flow[a,b,...]`` ambiguous (the solver's messages, a saved LP, the
    keys of a kept start basis).  The results are read by index columns, but no later step has been checked with such a
    name."""
    if "," in name:
        return "holds a comma"
    if name.startswith("'") or name.endswith("'"):
        return "starts or ends with a single quote (')"
    return None


def solve_name_problem(name: str) -> str | None:
    """Why *name* cannot name a solve (``None`` when it can): :func:`lp_name_problem`, :func:`file_name_problem`
    (a solve's name is part of the names of its files, on any system) and an ending ``_roll_<number>``, which is how
    FlexTool names the rolls of a rolling solve."""
    reason = lp_name_problem(name) or file_name_problem(name)
    if reason is None and _ROLL_SUFFIX.search(name):
        reason = "ends with '_roll_<number>', which FlexTool gives the rolls of a rolling solve"
    return reason


def period_name_problem(name: str) -> str | None:
    """Why *name* cannot name a period (``None`` when it can): :func:`lp_name_problem` (a period is an index of the
    model's variables and constraints), a character a file name cannot hold (:func:`_file_character_problem`, on any
    system: a nested solve that runs one period of its parent is named ``<solve>_<period>``, which is part of the
    names of its files) and an ending ``_roll_<number>`` (that solve name would read as a roll of a rolling
    solve)."""
    reason = lp_name_problem(name) or _file_character_problem(name)
    if reason is None and _ROLL_SUFFIX.search(name):
        reason = "ends with '_roll_<number>', which FlexTool gives the rolls of a rolling solve"
    return reason


def display_name_problem(name: object) -> str | None:
    """Why *name* cannot be the display name of a result (a CSV file name and an Excel sheet name, ``None`` when it
    can): :func:`file_name_problem`, and the characters ``[ ]`` or a leading or trailing ``'`` Excel does not allow
    in a sheet name."""
    reason = file_name_problem(name)
    if reason is None and any(c in "[]" for c in name):  # type: ignore[union-attr]
        reason = "holds '[' or ']', which Excel does not allow in sheet names"
    if reason is None and (name.startswith("'") or name.endswith("'")):  # type: ignore[union-attr]
        reason = "starts or ends with a single quote ('), which Excel does not allow in sheet names"
    return reason


def names_among_processes(storages: Iterable[str], processes: Collection[str]) -> dict[str, str]:
    """``{storage: name}``, how the results and messages that list *storages* among the units and connections of the run (*processes*) name each: by its own
    name, or, where a unit or connection has that name (allowed: ``_validators/_names.py``), with " (storage)" after it, as often as it takes until no
    unit, connection or other storage has the name.  The only way back is this mapping: a storage may be called "x (storage)" itself."""
    storages = sorted(set(storages))
    taken, names = {*processes, *storages}, {}
    for storage in storages:
        name = storage
        while storage in processes and name in taken:
            name += " (storage)"
        taken.add(name)
        names[storage] = name
    return names


def describe_name(name: object) -> str:
    """*name* for a message: quoted, with control characters shown as ``\\xNN`` (Python's ``repr``, which also shows
    other characters that do not print, such as bidi controls, as ``\\uNNNN``, and keeps letters of any script)."""
    return repr(name)


def check_output_name(name: object, what: str = "scenario name") -> str:
    """*name* when it can name a result folder; else :class:`UnsafeNameError` with a message for the user."""
    reason = output_name_problem(name)
    if reason is not None:
        raise UnsafeNameError(
            f"The {what} {describe_name(name)} {reason}, so it cannot be used as a folder name. Rename it in the "
            "input data and run again.")
    return name  # type: ignore[return-value]


def require_inside(target: str | os.PathLike, root: str | os.PathLike) -> Path:
    """*target*, resolved, when it is *root* or inside it (both resolved); else :class:`UnsafePathError`.

    Call it before emptying or removing *target*.
    """
    resolved = Path(target).resolve()
    base = Path(root).resolve()
    if resolved != base and not resolved.is_relative_to(base):
        raise UnsafePathError(f"FlexTool did not empty or remove {target}: it is not inside {root}.")
    return resolved


def require_strictly_inside(target: str | os.PathLike, root: str | os.PathLike) -> Path:
    """Like :func:`require_inside`, but *target* must not be *root* itself."""
    resolved = require_inside(target, root)
    if resolved == Path(root).resolve():
        raise UnsafePathError(f"FlexTool did not remove {target}: it is the folder {root} itself.")
    return resolved


def safe_file_component(text: str, *, windows: bool | None = None) -> str:
    """*text* as one file name part, so a file named with it stays in its folder: ``/``, ``\\`` and control
    characters become ``_``, and so do ``< > : " | ? *`` on Windows (*windows*, default: whether this is Windows;
    elsewhere they are kept, so the plot file names there stay as they were); ``.`` or ``..`` as the whole text
    becomes ``_``; never empty."""
    bad = "/\\" + ("".join(sorted(_WINDOWS_BAD_CHARS)) if (sys.platform == "win32" if windows is None else windows)
                    else "")
    out = "".join("_" if (c in bad or _CONTROL.match(c)) else c for c in str(text))
    if out in ("", ".", ".."):
        return "_"
    return out


def result_workbook_name(folder: str) -> str:
    """File name of the Excel workbook of the results in ``output_parquet/<folder>/``: ``output_<folder>.xlsx``.

    Named after the result folder, not the scenario: the window's folders are ``<scenario>_<source number>``, so
    two input sources, or a scenario and one whose name extends it (``base_1``, ``base_10``), each get their own.
    """
    return f"output_{folder}.xlsx"


__all__ = [
    "UnsafeNameError", "UnsafePathError", "check_output_name", "describe_name", "display_name_problem",
    "file_name_problem", "lp_name_problem", "output_name_problem", "period_name_problem", "require_inside",
    "require_strictly_inside", "result_workbook_name", "safe_file_component", "solve_name_problem",
]
