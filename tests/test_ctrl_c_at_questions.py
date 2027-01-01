"""Ctrl+C at a question of a command ends it at once, with its message and no traceback, in a real (pseudo) terminal.

Importing polars lets the system go on with a read that Ctrl+C interrupted, so that the program seems to ignore it
(``flextool/cli/_console.py``, ``let_ctrl_c_end_a_read``); a test that only replaces ``isatty`` cannot see that."""
from __future__ import annotations

import os
import select
import signal
import sys
import time
from pathlib import Path

import pytest

from flextool._child_python import child_env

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
                    shown += os.read(terminal, 65536)
                except OSError:         # the other side is closed: the program has ended
                    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), shown.decode().replace("\r\n", "\n")
                if not shown:
                    break
            elif question.encode() in shown and not pressed:        # (it waits for the answer)
                os.write(terminal, b"\x03")
                pressed, until = True, time.monotonic() + TO_END
        os.killpg(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        pytest.fail(f"{'still running after Ctrl+C' if pressed else 'never asked'}: {shown.decode()[-2000:]}")
    finally:
        os.close(terminal)


def test_nothing_is_trusted(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    status, shown = ctrl_c_at("[y/N]", ["-c", "import polars, sys; from flextool.cli.cmd_trust_workspace import main; "
                                        f"sys.exit(main([{str(folder)!r}]))"], tmp_path)
    assert status == 1
    assert "Nothing changed." in shown
    assert "Traceback" not in shown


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
