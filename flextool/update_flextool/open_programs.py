"""The programs of FlexTool's Python environment that are open now, as far as they stand in the way of pip.

Windows locks the files of a running program, and an add-on that is removed under an open program breaks it.  So the
add-ons are installed and removed only while none of these runs (``addons.py``, the Update FlexTool dialog), unless the
user goes on all the same.  A program counts by the Python environment that it runs in, whatever its name is.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import sysconfig
from collections.abc import Iterable, Mapping, Sequence
from pathlib import PureWindowsPath

import psutil

#: Module run (``python -m``) to start the standalone Spine DB editor — the target of Spine Toolbox's
#: ``spine-db-editor`` console script.
SPINE_DB_EDITOR_MODULE = "spinetoolbox.spine_db_editor.main"
_WINDOW = frozenset({"flextool", "flextool-gui", "flextool.gui", "flextool.gui.__main__"})
#: How people know a program, by the script or module that is started.
_TITLES: dict[str, str] = {
    **dict.fromkeys(_WINDOW, "another FlexTool window"),
    **dict.fromkeys(("flextool-run", "flextool_run_supervisor", "flextool.cli.cmd_run_flextool", "cmd_run_flextool",
                     "run_flextool"), "a FlexTool run that was started elsewhere"),
    **dict.fromkeys(("flextool-assistant", "flextool.assistant", "flextool.assistant.cli"),
                    "an AI agent or a terminal that uses FlexTool's assistant"),
    **dict.fromkeys(("ipykernel_launcher", "ipykernel"), "a Jupyter notebook"),
    **dict.fromkeys(("flextool-update", "flextool.cli.cmd_update_flextool"), "another update of FlexTool or its add-ons"),
    "pip": "pip, which changes packages",
}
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


def _is_python(program: str) -> bool:
    return re.fullmatch(r"(python|pypy)[\d.]*w?", program_stem(program)) is not None


def _started(cmdline: Sequence[str]) -> tuple[str, str]:
    """``(program, its file)`` that *cmdline* starts: the script or the module (its file ``""``) of a Python command,
    else the program itself."""
    if not cmdline:
        return "", ""
    if not _is_python(cmdline[0]):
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


def _marked(folder: str) -> bool:
    """Whether *folder* is the top of a virtual or conda environment."""
    return os.path.isfile(os.path.join(folder, "pyvenv.cfg")) or os.path.isdir(os.path.join(folder, "conda-meta"))


def _is_here(path: str) -> bool:
    """Whether the file *path* belongs to the environment of this Python: the nearest environment above it is this one
    (a conda base has the other environments in its folder ``envs``)."""
    here = {os.path.normcase(p) for p in (os.path.abspath(sys.prefix), os.path.realpath(sys.prefix))}
    for folder in {os.path.dirname(os.path.abspath(path)), os.path.realpath(os.path.dirname(path))}:
        while True:
            if os.path.normcase(folder) in here:
                return True
            above = os.path.dirname(folder)
            if above == folder or _marked(folder):
                break
            folder = above
    return False


def _uses_our_files(process: psutil.Process) -> bool:
    """Whether *process* has a compiled file of this environment's packages loaded."""
    folders = tuple({os.path.normcase(os.path.join(os.path.realpath(sysconfig.get_path(kind)), "")) for kind in
                     ("purelib", "platlib")})
    try:
        return any(os.path.normcase(m.path).startswith(folders) for m in process.memory_maps())
    except (psutil.Error, OSError, AttributeError):  # AttributeError: psutil has no memory_maps on macOS
        return False


def _runs_here(process: psutil.Process, cmdline: Sequence[str], script: str, known: bool) -> bool:
    """Whether *process* runs from the environment of this Python, or has files of it loaded.

    In a Python that is no environment of its own (``/usr``) the folder says little: there only the *known* programs
    count by it, the others by what they have loaded.
    """
    python = _is_python(cmdline[0])
    if known or _marked(sys.prefix):
        paths = [_program_file(process, cmdline[0]), script if python else None]
        if not python:
            try:
                paths.append(process.exe())
            except (psutil.Error, OSError):
                pass
        if any(_is_here(p) for p in paths if p and os.path.isabs(p)):
            return True
    return python and _uses_our_files(process)


def _databases(cmdline: Iterable[str]) -> str:
    names = [PureWindowsPath(arg.split("?", 1)[0]).name for arg in cmdline if arg.startswith("sqlite:")]
    return f" ({', '.join(names)})" if names else ""


def open_programs(programs: Mapping[str, str]) -> list[str]:
    """What is open from this Python environment, as people read it: Spine DB editors with their databases, the
    add-on *programs* (``{started name: title}``), and every other program by its title or its name and process number;
    each text once.

    This process and those that started it do not count, nor the helpers that this process and the FlexTool window
    above it started (the window knows its own jobs), nor what an open program started itself.  Editors and add-ons
    always count.  A process that FlexTool may not read is not seen.
    """
    me = psutil.Process()
    above = me.parents()
    own = {me.pid, *(p.pid for p in above)}
    ours = {me.pid}
    for process in above:
        try:
            if _started(process.cmdline())[0] in _WINDOW:
                ours.add(process.pid)
        except (psutil.Error, OSError):
            continue
    found: list[tuple[int, str, list[int]]] = []      # process, text, the processes above it (none: always told)
    for process in psutil.process_iter(["name"]):
        if process.pid in own:
            continue
        try:
            cmdline = process.cmdline()
            if not cmdline:
                continue
            program, script = _started(cmdline)
            parents, known = [], True
            if is_editor_command(cmdline):
                text = "the Spine DB Editor" + _databases(cmdline)
            elif program in programs:
                text = programs[program]
            else:
                known = program in _TITLES
                text = _TITLES.get(program) or f"{program or 'a Python program'} (process {process.pid})"
                parents = [p.pid for p in process.parents()]
            if ours.isdisjoint(parents) and _runs_here(process, cmdline, script, known):
                found.append((process.pid, text, parents))
        except (psutil.Error, OSError):
            continue
    pids = {pid for pid, _text, _parents in found}
    return list(dict.fromkeys(text for _pid, text, parents in found if pids.isdisjoint(parents)))
