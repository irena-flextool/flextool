"""Ctrl+C at a question of a command ends it at once, with its message and no traceback, in a real (pseudo) terminal.

Importing polars lets the system go on with a read that Ctrl+C interrupted, so that the program seems to ignore it
(``flextool/cli/_console.py``, ``let_ctrl_c_end_a_read``); a test that only replaces ``isatty`` cannot see that."""
from __future__ import annotations

import ast
import os
import select
import signal
import sys
import time
from pathlib import Path

import pytest

import flextool
from flextool._child_python import child_env
from flextool.process_inputs.refused_items import EXIT_REFUSED
from tests.db_utils import new_db
from tests.process_inputs.test_refused_items import ODD, workbook
from tests.update_flextool.test_addons import MadeUp

pty = pytest.importorskip("pty", reason="no pseudo-terminals on Windows")

#: Seconds until the question comes (a cold start on a busy machine), and until the program must have ended after Ctrl+C.
TO_ASK, TO_END = 90, 20


def ctrl_c_at(question: str, argv: list[str], folder: Path) -> tuple[int, str]:
    """Run ``python`` with *argv* in a terminal, press Ctrl+C at the *question*; the exit status and all that the terminal showed."""
    env = child_env()
    pid, terminal = pty.fork()
    if pid == 0:
        os.chdir(folder)
        os.execve(sys.executable, [sys.executable, *argv], env)
    shown, until, pressed = b"", time.monotonic() + TO_ASK, False
    try:
        while time.monotonic() < until:
            if select.select([terminal], [], [], 0.2)[0]:
                try:
                    more = os.read(terminal, 65536)
                except OSError:
                    more = b""
                if not more:            # the other side is closed (an error on Linux, nothing to read on macOS): the program has ended
                    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), shown.decode().replace("\r\n", "\n")
                shown += more
            elif question.encode() in shown and not pressed:        # (it waits for the answer)
                os.write(terminal, b"\x03")
                pressed, until = True, time.monotonic() + TO_END
        os.killpg(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        pytest.fail(f"{'still running after Ctrl+C' if pressed else 'never asked'}: {shown.decode()[-2000:]}")
    finally:
        os.close(terminal)


@pytest.mark.parametrize("system", ["Linux", "macOS"])
def test_the_end_of_the_program_is_seen(tmp_path, monkeypatch, system):
    """The terminal of a program that has ended gives an error on Linux, and an empty read on macOS."""
    read = os.read

    def read_there(terminal: int, size: int) -> bytes:
        try:
            shown = read(terminal, size)
        except OSError:
            shown = b""
        if not shown and system == "Linux":
            raise OSError(5, "Input/output error")
        return shown

    monkeypatch.setattr(os, "read", read_there)
    monkeypatch.setattr(sys.modules[__name__], "TO_ASK", 20)
    assert ctrl_c_at("never asked", ["-c", "import sys; print('done'); sys.exit(3)"], tmp_path) == (3, "done\n")


@pytest.mark.parametrize("command", ["direct", "any workbook", "workflow"])
def test_the_import_writes_nothing(tmp_path, command):
    target = tmp_path / "db.sqlite"
    new_db(target, entities=[("node", "old")])
    book, before, url = workbook(tmp_path / "odd.xlsx", ODD), target.read_bytes(), f"sqlite:///{target}"
    there = sorted(path.name for path in tmp_path.iterdir())
    argv = {"direct": ["flextool.cli.cmd_read_self_describing_tabular_input", str(book), url],
            "any workbook": ["flextool.cli.cmd_read_tabular_input", url, "--tabular-file-path", str(book)],
            "workflow": ["flextool.cli.cmd_execute_flextool_workflow", url, f"sqlite:///{tmp_path / 'info.sqlite'}", "s",
                         "--tabular-file-path", str(book)]}[command]
    status, shown = ctrl_c_at("[y/N]", ["-m", *argv], tmp_path)
    after = shown[shown.index("[y/N]"):]
    assert status == EXIT_REFUSED
    assert "Nothing was written." in after
    assert "Traceback" not in shown
    assert target.read_bytes() == before
    assert sorted(path.name for path in tmp_path.iterdir() if path.name != "info.sqlite") == there


def test_nothing_is_trusted(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    status, shown = ctrl_c_at("[y/N]", ["-c", "import polars, sys; from flextool.cli.cmd_trust_workspace import main; "
                                        f"sys.exit(main([{str(folder)!r}]))"], tmp_path)
    assert status == 1
    assert "Nothing changed." in shown
    assert "Traceback" not in shown


#: ``flextool-update`` on the made-up packages below the folder ``argv[1]``: it has no pip and does not look at the open programs.
_UPDATE = """
import sys
from flextool.cli.cmd_update_flextool import main
from flextool.update_flextool import addons, environment_packages

prefix, *words = sys.argv[1:]
sys.prefix = prefix
environment_packages._search_path = lambda: [prefix + "/site-packages"]
addons.open_programs = lambda _programs: []
addons._pip = lambda _argv: print("pip ran")
addons._pip_problems = dict
sys.exit(main(words))
"""


@pytest.mark.parametrize("words", [("--remove", "toolbox"), ("--clean-up",)])
def test_no_package_is_removed(tmp_path, words):
    made_up = MadeUp(tmp_path / "env")
    made_up.add("flextool", 'spinetoolbox; extra == "toolbox"', extras=("toolbox",))
    made_up.add("spinetoolbox", "a")
    made_up.add("a")
    if words == ("--clean-up",):
        made_up.leftover("a")

    def files():
        return {path: path.read_bytes() for path in (tmp_path / "env").rglob("*") if path.is_file()}

    before = files()
    status, shown = ctrl_c_at("Go on? [y/N]", ["-c", _UPDATE, str(tmp_path / "env"), *words], tmp_path)
    assert shown.split("Go on? [y/N]")[1].replace("^C", "").strip() == "Stopped. 'flextool-update --list' tells what is installed."
    assert status == 130
    assert "pip ran" not in shown
    assert files() == before


@pytest.mark.parametrize("read", ["read_line", "secret"])
def test_the_chat_hears_it(tmp_path, read):
    code = ("import polars\n"
            "from flextool.assistant._chat_terminal import Terminal\n"
            "try:\n"
            f"    Terminal.real(no_color=True).{read}('say: ')\n"
            "except KeyboardInterrupt:\n"
            "    print('heard')\n")
    status, shown = ctrl_c_at("say: ", ["-c", code], tmp_path)
    assert status == 0
    assert "heard" in shown


#: The check of the processor asks before polars is imported, by its own rule with the standard library only.
_MAY_CALL_INPUT = {"cli/_console.py", "env_check.py"}


def test_every_question_is_asked_through_the_helper():
    root, found = Path(flextool.__file__).parent, set()
    for path in root.rglob("*.py"):
        nodes = list(ast.walk(ast.parse(path.read_text(encoding="utf-8"))))
        uses = [node.ctx for node in nodes if isinstance(node, ast.Name) and node.id == "input"]
        own = any(isinstance(node, ast.arg) and node.arg == "input" for node in nodes)
        if uses and not own and all(isinstance(use, ast.Load) for use in uses):     # (else it is a variable of that name)
            found.add(path.relative_to(root).as_posix())
    assert found <= _MAY_CALL_INPUT
