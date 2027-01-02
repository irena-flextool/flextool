"""The command lines and environments of the Python processes FlexTool starts.

``python -m module`` and ``python -c code`` put the current folder first on ``sys.path``, so a ``flextool/`` (or
``pip/``, ``polars/``, ...) folder in a project or workspace folder would be imported instead of the installed
package, and its code would run.  Every Python child FlexTool starts therefore runs with ``-P`` (Python 3.11+: do
not add the current folder or the script's folder to ``sys.path``), and its environment carries
``PYTHONSAFEPATH=1`` as a second guard, which also covers the Python processes that child starts in turn.
``PYTHONPATH`` keeps working.  The pip steps (updates, solver library repairs) get ``-P`` but not the variable, also
when FlexTool itself runs with it (:func:`pip_env`): pip runs the setup scripts of the packages it builds, and those
may import from their own folder.

This module uses the standard library only.  Two files cannot import it and spell the flag themselves:
``flextool_run_supervisor.py`` and ``flextool/env_check.py`` (both stdlib-only, loaded without importing the
``flextool`` package).  ``tests/test_child_python_safe_path.py`` checks every launcher.

A process that starts an engine run (the window's scenario runner, ``cmd_time_runs``; the ``flextool-run``
supervisor spells it itself) uses :func:`engine_env`, which also caps glibc's malloc arenas at
:data:`ARENA_CAP_VALUE` unless the environment already has a value.  glibc reads ``MALLOC_ARENA_MAX`` when a
process starts, so the cap must be in the engine's environment from the start: setting it inside the engine would
reach only the engine's own children.
"""
from __future__ import annotations

import os
import re
import shlex
import sys
from pathlib import Path
from typing import Mapping, Sequence

#: The interpreter flag that keeps the current folder off ``sys.path``.
SAFE_PATH_FLAG = "-P"
#: The environment variable with the same effect, inherited by grandchildren.
SAFE_PATH_ENV = "PYTHONSAFEPATH"
#: glibc's malloc arena cap (Linux; no effect without glibc) and the value an engine run starts with.
ARENA_CAP_ENV = "MALLOC_ARENA_MAX"
ARENA_CAP_VALUE = "4"


def python_argv(*args: str, python: str | None = None) -> list[str]:
    """``[python, "-P", *args]``; *python* defaults to :data:`sys.executable`."""
    return [python or sys.executable, SAFE_PATH_FLAG, *args]


def python_module_argv(module: str, *args: str, python: str | None = None) -> list[str]:
    """``[python, "-P", "-m", module, *args]``; *python* defaults to :data:`sys.executable`."""
    return python_argv("-m", module, *args, python=python)


#: The characters PowerShell reads as a single quote (doubled inside a single-quoted string).
_PS_QUOTES = "'\u2018\u2019\u201a\u201b"


def user_shell(os_name: str = os.name) -> str:
    """The shell that a command shown to the user is written for: PowerShell on Windows (the default shell of Windows
    Terminal; a cmd-quoted command fails there when the Python path has a space), a POSIX shell elsewhere."""
    return "powershell" if os_name == "nt" else "posix"


def _quote(text: str, shell: str) -> str:
    if shell == "posix":
        return shlex.quote(text)
    if shell == "cmd":
        return f'"{text}"'
    if shell == "powershell":
        return "'" + "".join(c * 2 if c in _PS_QUOTES else c for c in text) + "'"
    raise ValueError(f"unknown shell {shell!r} (posix, cmd or powershell)")


def quoted_for(argument: str | os.PathLike[str], shell: str | None = None) -> str:
    """*argument* (a path) as one word of a command line that a message shows, for *shell* (default
    :func:`user_shell`); without quotes where it needs none."""
    text, shell = os.fspath(argument), shell or user_shell()
    if shell != "posix" and re.fullmatch(r"[\w:\\/.+=~-]+", text):
        return text
    return _quote(text, shell)


def _console_python(python: str) -> str:
    """*python* for a command that the user types: the ``python.exe`` next to a ``pythonw.exe``, which has no console."""
    if Path(python).name.lower() == "pythonw.exe" and (console := Path(python).with_name("python.exe")).exists():
        return str(console)
    return python                      # kept as given: Path() turns "/" into a backslash on Windows


def command_line(argv: Sequence[str], shell: str | None = None) -> str:
    """The Python command *argv* as one line that the user can copy into *shell* (default :func:`user_shell`)."""
    shell = shell or user_shell()
    words = [quoted_for(word, shell) for word in (_console_python(argv[0]), *argv[1:])]
    return ("& " if shell == "powershell" and words[0].startswith("'") else "") + " ".join(words)


def database_command(module: str, db_path: str | Path, *, python: str | None = None, shell: str | None = None) -> str:
    """The command that runs the command line tool *module* on the database *db_path* (made absolute), as one line for
    *shell*: ``"posix"`` (``shlex``), ``"cmd"`` (every argument in double quotes, so ``&``, ``^``, ``|``, ``<`` and ``>`` stay text; a
    Windows path cannot hold ``"``, and cmd cannot escape ``%`` inside quotes) or ``"powershell"`` (``& 'arg' ...``,
    each single-quote character doubled: PowerShell reads ``'`` and U+2018, U+2019, U+201A, U+201B as single
    quotes).  Default: ``"cmd"`` on Windows, ``"posix"`` elsewhere.  *python* defaults to
    :data:`sys.executable`; a ``pythonw.exe`` is swapped for the ``python.exe`` next to it (a pythonw process has no
    console)."""
    argv = python_module_argv(module, str(Path(db_path).resolve()), python=_console_python(python or sys.executable))
    shell = shell or ("cmd" if os.name == "nt" else "posix")
    return ("& " if shell == "powershell" else "") + " ".join(_quote(a, shell) for a in argv)


def child_env(base: Mapping[str, str] | None = None, **extra: str) -> dict[str, str]:
    """A copy of *base* (default :data:`os.environ`) with ``PYTHONSAFEPATH=1`` and the *extra* variables."""
    env = dict(os.environ if base is None else base)
    env.update(extra)
    env[SAFE_PATH_ENV] = "1"
    return env


def engine_env(base: Mapping[str, str] | None = None, **extra: str) -> dict[str, str]:
    """:func:`child_env` for a process that runs the engine: also ``MALLOC_ARENA_MAX=4`` unless *base* or *extra*
    has a value (the user's value wins)."""
    env = child_env(base, **extra)
    env.setdefault(ARENA_CAP_ENV, ARENA_CAP_VALUE)
    return env


def pip_env(base: Mapping[str, str] | None = None, **extra: str) -> dict[str, str]:
    """A copy of *base* (default :data:`os.environ`) with the *extra* variables and without ``PYTHONSAFEPATH``, for
    the pip steps (see the module docstring)."""
    env = {k: v for k, v in (os.environ if base is None else base).items() if k != SAFE_PATH_ENV}
    env.update(extra)
    return env


__all__ = [
    "ARENA_CAP_ENV", "ARENA_CAP_VALUE", "SAFE_PATH_ENV", "SAFE_PATH_FLAG", "child_env", "command_line",
    "database_command",
    "engine_env",
    "pip_env", "python_argv", "python_module_argv", "quoted_for", "user_shell",
]
