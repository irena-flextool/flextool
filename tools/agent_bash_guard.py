"""Claude Code PreToolUse hook for Bash: refuse the pytest runs that cost an hour instead of minutes.

Refused (exit 2, the reason goes back to the agent):

* pytest with no test path (with or without ``-k``; ``-m smoke``, the one-minute gate, and ``-m release_only``, the
  minor-release group, are fine), or on ``tests`` / ``tests/engine`` / the repository as a whole, or on a glob that
  matches a folder (``tests/*``) (the full suite is about 5 h of worker time);
* a whole ``tests/test_scenarios_<group>.py`` module or the ``tests/test_scenarios_*.py`` glob (name the scenarios:
  ``tests/test_scenarios_basic.py::test_x`` or ``-k``);
* more than 8 workers: ``-n`` / ``--numprocesses`` above 8, ``auto`` or ``logical`` (16 and 32 on the development
  machine), and no ``-n`` at all, since the ``addopts`` of ``pyproject.toml`` give ``-n auto`` (``-p no:xdist`` or an
  ``-o addopts=...`` without ``-n`` runs without workers);
* a command the guard cannot parse that runs pytest (an unclosed quote).

The command is read as the shell reads it: every command of a list or pipeline (``;``, ``&&``, ``||``, ``|``, a new
line, ``( … )``), after the wrappers (``timeout``, ``heavy``, ``xvfb-run``, ``env``, ``uv run``, ``VAR=value``, …),
``python -m pytest`` and ``py.test`` alike, and the command string of ``bash -c`` / ``sh -c``.  Only positional
arguments count as test paths (the value of ``--ignore``, ``--deselect``, ``-k``, … does not).

Pick the modules with ``python tools/related_tests.py``.  When the full suite is really wanted (a milestone gate the
owner asked for), prefix the command with ``FLEXTOOL_FULL_SUITE=1``.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shlex
import sys
from pathlib import Path

BROAD_PATHS = {"tests", "./tests", "tests/engine", "./tests/engine", "."}
MAX_WORKERS = 8
#: Words that may precede the pytest command: wrappers, their options and VAR=value settings.
LAUNCHERS = {"timeout", "heavy", "/usr/local/bin/heavy", "xvfb-run", "-a", "nice", "env", "-u", "DISPLAY", "time",
             "uv", "run", "exec", "command"}
#: Shells whose ``-c`` string is a command of its own.
SHELLS = {"bash", "sh", "zsh", "dash"}
#: pytest options whose value is the next word (never a test path).
VALUE_OPTIONS = {"-k", "-m", "-p", "-c", "-o", "-n", "-W", "-r", "--ignore", "--ignore-glob", "--deselect",
                 "--rootdir", "--confcutdir", "--basetemp", "--tb", "--maxfail", "--dist", "--durations",
                 "--durations-min", "--timeout", "--junitxml", "--junit-xml", "--log-level", "--log-file",
                 "--log-cli-level", "--numprocesses", "--maxprocesses", "--shard", "--import-mode", "--override-ini",
                 "--cov", "--cov-report", "--color", "--capture", "--pyargs-root"}
_PUNCTUATION = "();<>|&\n"
_PYTEST = re.compile(r"(^|/)(pytest|py\.test)$")


def _is_launcher(word: str) -> bool:
    return word in LAUNCHERS or "=" in word or re.fullmatch(r"\d+[smh]?", word) is not None


_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")


def _without_heredoc_bodies(command: str) -> str:
    """*command* without the bodies of its here-documents (``<<EOF`` … ``EOF``): they are text, not commands."""
    out: list[str] = []
    ends: list[str] = []
    for line in command.split("\n"):
        if ends:
            if line.strip() == ends[0]:
                ends.pop(0)
            continue
        out.append(line)
        ends += [m.group(2) for m in _HEREDOC.finditer(line.replace("<<<", "   "))]
    return "\n".join(out)


def _tokens(command: str) -> list[str]:
    lex = shlex.shlex(_without_heredoc_bodies(command), posix=True, punctuation_chars=_PUNCTUATION)
    lex.whitespace_split = True
    lex.whitespace = " \t\r"
    lex.commenters = ""
    return list(lex)


def _commands(tokens: list[str]) -> list[list[str]]:
    """The simple commands of a token list: split at the separators, redirections (and their targets) left out."""
    out: list[list[str]] = [[]]
    skip = False
    for tok in tokens:
        if skip:
            skip = False
            continue
        if tok and all(c in _PUNCTUATION for c in tok):
            if "<" in tok or ">" in tok:
                skip = True
            elif out[-1]:
                out.append([])
            continue
        out[-1].append(tok)
    return [c for c in out if c]


def _worker_values(args: list[str]) -> list[str] | None:
    """The worker counts the pytest *args* give (``-n``, ``--numprocesses``, also inside ``-o addopts=...``); None
    when they give none and the ``addopts`` default applies."""
    values: list[str] = []
    override = False
    for k, a in enumerate(args):
        nxt = args[k + 1] if k + 1 < len(args) else ""
        if a in ("-n", "--numprocesses"):
            values.append(nxt)
        elif a.startswith("--numprocesses="):
            values.append(a.split("=", 1)[1])
        elif a.startswith("-n") and not a.startswith("--"):
            values.append(a[2:].lstrip("="))
        elif a in ("-o", "--override-ini") or a.startswith("--override-ini="):
            setting = a.split("=", 1)[1] if a.startswith("--override-ini=") else nxt
            if setting.startswith("addopts="):
                override = True
                inner = _worker_values(shlex.split(setting[len("addopts="):]))
                values += inner or []
        elif a == "-p" and nxt == "no:xdist":
            override = True
    if not values and not override:
        return None
    return values


def _positional(args: list[str]) -> list[str]:
    out: list[str] = []
    skip = False
    for a in args:
        if skip:
            skip = False
        elif a in VALUE_OPTIONS:
            skip = True
        elif not a.startswith("-"):
            out.append(a)
    return out


def _is_broad(path: str, cwd: Path | None) -> bool:
    if path.rstrip("/") in {b.rstrip("/") for b in BROAD_PATHS}:
        return True
    if cwd is None:
        return False
    p = Path(os.path.expanduser(path))
    p = p if p.is_absolute() else cwd / p
    if not p.is_dir():
        return False
    p = p.resolve()
    return (p.name == "tests" or (p.name == "engine" and p.parent.name == "tests")
            or ((p / "tests").is_dir() and (p / "pyproject.toml").is_file()))


def _pytest_problems(args: list[str], cwd: Path | None) -> list[str]:
    found: list[str] = []
    paths = [a for a in _positional(args) if "tests" in a or a.endswith(".py") or a == "." or a.startswith(("/", "~"))]
    smoke = any(args[k] == "-m" and args[k + 1] in {"smoke", "release_only"} for k in range(len(args) - 1))
    if not paths and not smoke and "--pyargs" not in args:
        found.append("pytest without a test path runs the whole suite (a -k keyword sweep too; the value of "
                     "--ignore / --deselect is no test path)")
    for p in paths:
        target = p.split("::")[0]
        if _is_broad(target, cwd):
            found.append(f"pytest on {p!r} is a directory sweep")
        elif any(c in target for c in "*?[") and cwd is not None:
            pattern = os.path.expanduser(target)
            matches = glob.glob(pattern if os.path.isabs(pattern) else str(cwd / pattern))
            if any(os.path.isdir(m) for m in matches):
                found.append(f"pytest on {p!r} matches folders: a directory sweep")
    if any(re.search(r"tests/test_scenarios_[^/:]*\.py$", p) for p in paths) and "-k" not in args:
        found.append("a whole tests/test_scenarios_*.py module: name the scenarios (::test_x or -k)")
    values = _worker_values(args)
    if values is None:
        found.append(f"pytest without -n runs the addopts default -n auto (16 workers here): pass -n {MAX_WORKERS} "
                     "or fewer")
    for n in values or ():
        if not (n.isdigit() and int(n) <= MAX_WORKERS):
            found.append(f"-n {n}: at most -n {MAX_WORKERS}")
    return found


def problems(command: str, cwd: Path | None = None) -> list[str]:
    """Why *command* (run in *cwd*, when known) is refused; empty when it is not."""
    if "FLEXTOOL_FULL_SUITE=1" in command:
        return []
    try:
        tokens = _tokens(command)
    except ValueError:
        if re.search(r"(^|[\s/;&|(])(pytest|py\.test)(\s|$)", _without_heredoc_bodies(command)):
            return ["the command runs pytest and cannot be parsed (an unclosed quote?)"]
        return []
    found: list[str] = []
    for words in _commands(tokens):
        i = 0
        while i < len(words) and _is_launcher(words[i]):
            i += 1
        if i < len(words) and Path(words[i]).name in SHELLS:
            flag = next((k for k in range(i + 1, len(words)) if re.fullmatch(r"-[a-z]*c[a-z]*", words[k])), None)
            if flag is not None and flag + 1 < len(words):
                found += problems(words[flag + 1], cwd)
            continue
        at = next((k for k, w in enumerate(words) if _PYTEST.search(w)), None)
        if at is None or not (words[at - 1:at] == ["-m"] or all(_is_launcher(w) for w in words[:at])):
            continue
        found += _pytest_problems(words[at + 1:], cwd)
    return found


def main() -> int:
    try:
        event = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        return 0
    cwd = event.get("cwd")
    found = problems(event.get("tool_input", {}).get("command", ""), Path(cwd) if cwd else None)
    if not found:
        return 0
    print("Refused: " + "; ".join(found) + ".  Run only the modules your change touches "
          "(python tools/related_tests.py lists them); prefix FLEXTOOL_FULL_SUITE=1 only for a full-suite gate "
          "the owner asked for.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
