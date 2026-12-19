"""The faulthandler watchdog of the test workers (``tests/_support/watchdog.py``).

It must end a test stuck in C code that holds the GIL, which pytest-timeout's ``thread`` method cannot do, and
leave the stack dump in a file (xdist drops a worker's stderr).
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from tests._support import watchdog

REPO = Path(__file__).resolve().parents[1]

# Holds the GIL in C: a ``PyDLL`` call does not release it, so no Python thread (pytest-timeout's timer included)
# can run until the call returns.
_GIL_HOLDING_TEST = """
import ctypes
import sys


def test_hold_the_gil_in_c():
    if sys.platform == "win32":
        ctypes.PyDLL("kernel32").Sleep(30000)
    else:
        ctypes.PyDLL(None).sleep(30)
"""

_ARMED_TEST = """
from tests._support import watchdog


def test_armed_state():
    assert watchdog.WATCHDOG.armed is {expected}
"""


def _run_pytest(tmp_path: Path, test_source: str, *args: str) -> tuple[subprocess.CompletedProcess, Path, float]:
    """Run pytest on *test_source* in a fresh process with only pytest-timeout and the watchdog plugin."""
    # The suite's timeout method: a ``signal`` timer would interrupt the C sleep (EINTR) on POSIX.
    (tmp_path / "pytest.ini").write_text("[pytest]\ntimeout_method = thread\n", encoding="utf-8")
    (tmp_path / "test_inner.py").write_text(textwrap.dedent(test_source), encoding="utf-8")
    dumps = tmp_path / "dumps"
    env = {**os.environ, watchdog.DIR_ENV: str(dumps), "PYTHONPATH": str(REPO)}
    env.pop("PYTEST_XDIST_WORKER", None)
    env.pop("PYTEST_TIMEOUT", None)
    env.pop("PYTEST_ADDOPTS", None)
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests._support.watchdog", "-p", "no:cacheprovider",
         "-p", "no:xdist", "-c", str(tmp_path / "pytest.ini"), "--rootdir", str(tmp_path),
         str(tmp_path / "test_inner.py"), *args],
        cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    return proc, dumps, time.monotonic() - started


def test_the_watchdog_is_armed_during_a_test_with_a_timeout():
    """This test runs under the suite's pytest-timeout timeout, so the watchdog is armed now."""
    assert watchdog.WATCHDOG.armed


def test_the_hooks_arm_with_the_timeout_plus_the_grace_and_cancel(tmp_path, monkeypatch, pytestconfig):
    calls: list[tuple] = []
    monkeypatch.setattr(watchdog.faulthandler, "dump_traceback_later",
                        lambda seconds, exit, file: calls.append(("arm", seconds, exit, file)))
    monkeypatch.setattr(watchdog.faulthandler, "cancel_dump_traceback_later", lambda: calls.append(("cancel",)))
    monkeypatch.setenv(watchdog.DIR_ENV, str(tmp_path))
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw7")
    dog = watchdog._Watchdog()
    monkeypatch.setattr(watchdog, "WATCHDOG", dog)

    class _Item:
        nodeid = "tests/x.py::test_y"
        config = pytestconfig

    class _Settings:
        timeout = 900

    hook = watchdog.pytest_timeout_set_timer(_Item, _Settings)
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(None)
    grace = float(pytestconfig.getini(watchdog.GRACE_INI))
    assert grace == watchdog.DEFAULT_GRACE_S
    assert calls == [("arm", 900 + grace, True, dog.file)]
    assert dog.path == tmp_path / f"gw7-{os.getpid()}.log"
    assert dog.path.read_text(encoding="utf-8").startswith("tests/x.py::test_y\n")

    hook = watchdog.pytest_timeout_cancel_timer(_Item)
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(None)
    assert calls[-1] == ("cancel",) and not dog.armed

    dog.close()
    assert len(calls) == 2  # a cancelled watchdog is not cancelled twice
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("timeout, armed", [("5", True), ("0", False)], ids=["timeout", "no_timeout"])
def test_a_run_without_a_timeout_arms_nothing(tmp_path, timeout, armed):
    proc, dumps, _ = _run_pytest(tmp_path, _ARMED_TEST.format(expected=armed), f"--timeout={timeout}")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not dumps.exists() or list(dumps.iterdir()) == []  # a clean exit deletes its file


def test_the_watchdog_ends_a_test_that_holds_the_gil_in_c(tmp_path):
    """pytest-timeout's 1 s timer cannot run while the test holds the GIL in a 30 s C call; the watchdog (1 s
    grace) ends the process after 2 s and leaves the test's name and stack in its file."""
    proc, dumps, elapsed = _run_pytest(tmp_path, _GIL_HOLDING_TEST, "--timeout=1", "-o",
                                       f"{watchdog.GRACE_INI}=1")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert elapsed < 25, f"the process ran {elapsed:.0f} s: the watchdog did not end it"
    files = list(dumps.iterdir())
    assert len(files) == 1 and files[0].name.startswith("main-")
    dump = files[0].read_text(encoding="utf-8")
    assert dump.startswith("test_inner.py::test_hold_the_gil_in_c\n")
    assert "Timeout (0:00:02)!" in dump
    assert "in test_hold_the_gil_in_c" in dump.split("Timeout", 1)[1]  # the stack of the stuck test
    if getattr(sys, "_is_gil_enabled", lambda: True)():
        assert "Timeout +++" not in proc.stdout + proc.stderr, "pytest-timeout fired: the GIL was not held"
