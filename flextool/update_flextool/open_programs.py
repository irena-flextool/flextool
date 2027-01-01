"""The programs of FlexTool's Python environment that are open now, as far as they stand in the way of pip.

Windows locks the files of a running program, and an add-on that is removed under an open program breaks it.  So the
add-ons are installed and removed only while none of these runs (``addons.py``, the Update FlexTool dialog).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import PureWindowsPath

import psutil

#: Module run (``python -m``) to start the standalone Spine DB editor — the target of Spine Toolbox's
#: ``spine-db-editor`` console script.
SPINE_DB_EDITOR_MODULE = "spinetoolbox.spine_db_editor.main"
#: The FlexTool window and an engine run, by the script or module that is started.
_WINDOW = frozenset({"flextool", "flextool-gui", "flextool.gui", "flextool.gui.__main__"})
_RUN = frozenset({"flextool-run", "flextool_run_supervisor", "flextool.cli.cmd_run_flextool", "cmd_run_flextool"})
#: The interpreter options that take the next argument as their value.
_OPTIONS_WITH_VALUE = frozenset({"-X", "-W", "--check-hash-based-pycs"})


def program_stem(argument: str) -> str:
    """The name of the program file *argument*, without folder and ending, in lower case (either separator, so a
    Windows path reads the same anywhere)."""
    stem = PureWindowsPath(argument).name.lower()
    for suffix in (".exe", "-script.py", "-script.pyw", ".py", ".pyw"):
        stem = stem.removesuffix(suffix)
    return stem


def is_editor_command(cmdline: Sequence[str]) -> bool:
    """Whether *cmdline* runs the Spine DB editor: ``python -m spinetoolbox.spine_db_editor.main`` (how FlexTool
    starts it) or the ``spine-db-editor`` script (how a user may)."""
    return any(arg == SPINE_DB_EDITOR_MODULE or program_stem(arg) == "spine-db-editor" for arg in cmdline)


def _started(cmdline: Sequence[str]) -> tuple[str, str]:
    """``(program, its file)`` that *cmdline* starts: the script or the module (its file ``""``) of a Python command,
    else the program itself."""
    if not cmdline:
        return "", ""
    if not re.fullmatch(r"(python|pypy)[\d.]*w?", program_stem(cmdline[0])):
        return program_stem(cmdline[0]), cmdline[0]
    rest = iter(cmdline[1:])
    for arg in rest:
        if arg == "-m":
            return next(rest, ""), ""
        if arg == "-c":
            return "", ""
        if arg in _OPTIONS_WITH_VALUE:
            next(rest, "")
        elif not arg.startswith("-"):
            return program_stem(arg), arg
    return "", ""


def _program_file(process: psutil.Process, name: str) -> str | None:
    """The file that *process* was started from as *name* (the first word of its command line): a path, or a command
    that its shell found on PATH (``python`` of an activated environment); ``None`` when that does not tell."""
    if os.path.isabs(name):
        return name
    try:
        if os.path.dirname(name):
            return os.path.join(process.cwd(), name)
        found = shutil.which(name, path=process.environ().get("PATH", ""))
        exe = found or process.exe()
    except (psutil.Error, OSError):
        return None
    # The running file of an interpreter says nothing: a virtual environment's python may be a link to one outside it.
    return exe if exe and (found or not program_stem(exe).startswith(("python", "pypy"))) else None


def _in_environment(process: psutil.Process, cmdline: Sequence[str], script: str) -> bool:
    """Whether *process* runs from the environment of this Python, by the folder of its program or script; ``True``
    when neither tells."""
    paths = [p for p in (_program_file(process, cmdline[0]), script) if p and os.path.isabs(p)]
    if not paths:
        return True
    roots = {os.path.normcase(r) for r in (os.path.abspath(sys.prefix), os.path.realpath(sys.prefix))}
    folders = [f for p in paths for f in (os.path.dirname(os.path.abspath(p)), os.path.realpath(os.path.dirname(p)))]
    return any(os.path.normcase(folder + os.sep).startswith(tuple(root.rstrip(os.sep) + os.sep for root in roots))
               for folder in folders)


def _databases(cmdline: Iterable[str]) -> str:
    names = [PureWindowsPath(arg.split("?", 1)[0]).name for arg in cmdline if arg.startswith("sqlite:")]
    return f" ({', '.join(names)})" if names else ""


def open_programs(programs: Mapping[str, str]) -> list[str]:
    """What is open from this Python environment, as people read it: Spine DB editors with their databases, the
    add-on *programs* (``{started name: title}``), engine runs and FlexTool windows; each text once.

    This process and those that started it do not count, nor the runs that this process started (the window knows its
    own jobs).  A process that FlexTool may not read is not seen.
    """
    me = psutil.Process()
    own = {me.pid, *(p.pid for p in me.parents())}
    found: list[str] = []
    for process in psutil.process_iter(["name"]):
        name = (process.info.get("name") or "").lower()
        if process.pid in own or not any(part in name for part in ("python", "pypy", "spine", "flextool", *programs)):
            continue
        try:
            cmdline = process.cmdline()
            if not cmdline:
                continue
            program, script = _started(cmdline)
            if is_editor_command(cmdline):
                text = "the Spine DB Editor" + _databases(cmdline)
            elif program in programs:
                text = programs[program]
            elif program in _WINDOW:
                text = "another FlexTool window"
            elif program in _RUN and me.pid not in {p.pid for p in process.parents()}:
                text = "a FlexTool run that was started elsewhere"
            else:
                continue
            if _in_environment(process, cmdline, script) and text not in found:
                found.append(text)
        except (psutil.Error, OSError):
            continue
    return found
