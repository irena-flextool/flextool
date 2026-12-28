"""The watchdog of the test workers (``tests/_support/watchdog.py``).

It must end a test stuck in C code that holds the GIL, which pytest-timeout's ``thread`` method cannot do, and
leave the stacks in a file (xdist drops a worker's output): also of a test that pytest-timeout ends, and the native
stacks that the watcher takes of a stuck process (the controller of an xdist worker, a child process without xdist).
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

pytestmark = pytest.mark.dev_tools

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

# Sleeps in Python (the GIL is free): pytest-timeout's timer ends it.
_SLEEPING_TEST = """
import time


def test_sleep_past_the_timeout():
    time.sleep(60)
"""

_ARMED_TEST = """
from tests._support import watchdog


def test_armed_state():
    assert watchdog.WATCHDOG.armed is {expected}
"""

_THREADS_TEST = """
import threading


def test_threads():
    assert [t.name for t in threading.enumerate() if "watchdog" in t.name] == {expected}
"""


def _run_pytest(tmp_path: Path, test_source: str, *args: str,
                xdist: bool = False) -> tuple[subprocess.CompletedProcess, Path, float]:
    """Run pytest on *test_source* in a fresh process with only pytest-timeout and the watchdog plugin (and one
    xdist worker when *xdist*)."""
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
         *(["-n", "1"] if xdist else ["-p", "no:xdist"]), "-c", str(tmp_path / "pytest.ini"), "--rootdir", str(tmp_path),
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

    before = time.time()
    hook = watchdog.pytest_timeout_set_timer(_Item, _Settings)
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(None)
    grace = float(pytestconfig.getini(watchdog.GRACE_INI))
    assert grace == watchdog.DEFAULT_GRACE_S
    assert calls == [("arm", 900 + grace, True, dog.file)]
    assert dog.path == tmp_path / f"gw7-{os.getpid()}.log"
    head = dog.path.read_text(encoding="utf-8")
    assert head.startswith("tests/x.py::test_y\n")
    # The Python dump 30 s (the largest lead, under a quarter of 900 s) before pytest-timeout's 900 s; the watcher
    # reads the deadlines from the file.
    assert dog.timer is not None and dog.timer.interval == 870
    deadlines = watchdog._DEADLINES.search(head)
    assert deadlines is not None
    arm = float(deadlines["arm"])
    assert before - 0.001 <= arm <= time.time() + 0.001  # written to the millisecond
    assert float(deadlines["dump"]) == pytest.approx(arm + 870, abs=0.01)
    assert float(deadlines["kill"]) == pytest.approx(arm + 900 + grace, abs=0.01)
    timer = dog.timer

    hook = watchdog.pytest_timeout_cancel_timer(_Item)
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(None)
    assert calls[-1] == ("cancel",) and not dog.armed
    assert dog.timer is None and timer.finished.is_set()

    dog.close()
    assert len(calls) == 2  # a cancelled watchdog is not cancelled twice
    assert list(tmp_path.iterdir()) == []


def test_the_watcher_snapshots_a_worker_past_its_dump_deadline_once(tmp_path, monkeypatch):
    """A file whose dump deadline has passed gets one native snapshot per arm; one before it none."""
    taken: list[int] = []
    monkeypatch.setattr(watchdog, "native_snapshot", lambda pid: taken.append(pid) or f"stacks of {pid}\n")

    def worker_file(name: str, arm: float, dump_at: float) -> Path:
        path = tmp_path / name
        path.write_text(f"tests/x.py::test_y\nwatchdog armed\ndeadlines: arm={arm:.3f} dump_at={dump_at:.3f} "
                        f"kill_at={dump_at + 90:.3f}\n", encoding="utf-8")
        return path

    worker_file("gw0-101.log", 1000.0, 1870.0)
    worker_file("gw1-102.log", 1000.0, 2500.0)
    assert watchdog.watch_once(tmp_path, now=2000.0) == [tmp_path / "gw0-101.native.txt"]
    assert taken == [101]
    assert (tmp_path / "gw0-101.native.txt").read_text(encoding="utf-8").endswith("stacks of 101\n")
    assert watchdog.watch_once(tmp_path, now=2001.0) == []  # once per arm
    worker_file("gw0-101.log", 2002.0, 2003.0)  # the worker's next test
    assert watchdog.watch_once(tmp_path, now=2004.0) == [tmp_path / "gw0-101.native.txt"]
    assert taken == [101, 101]


@pytest.mark.parametrize("timeout, armed", [("5", True), ("0", False)], ids=["timeout", "no_timeout"])
def test_a_run_without_a_timeout_arms_nothing(tmp_path, timeout, armed):
    proc, dumps, _ = _run_pytest(tmp_path, _ARMED_TEST.format(expected=armed), f"--timeout={timeout}")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not dumps.exists() or list(dumps.iterdir()) == []  # a clean exit deletes its file


@pytest.mark.parametrize("xdist, names", [(True, ["flextool-test-watchdog"]), (False, [])], ids=["xdist", "alone"])
def test_a_process_that_runs_tests_without_xdist_has_no_thread_of_the_watchdog(tmp_path, xdist, names):
    """A second thread can run the garbage collector: it aborts a process that has Tk objects to free."""
    proc, dumps, _ = _run_pytest(tmp_path, _THREADS_TEST.format(expected=names), "--timeout=60", xdist=xdist)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert list(dumps.iterdir()) == []


def test_the_watchdog_ends_a_test_that_holds_the_gil_in_c(tmp_path):
    """pytest-timeout's 2 s timer cannot run while the test holds the GIL in a 30 s C call; the watchdog (3 s
    grace) ends the process after 5 s and leaves the test's name and stack in its file.  The watcher, a process of its
    own, took the native snapshot before (from 1.5 s on, it looks once a second)."""
    proc, dumps, elapsed = _run_pytest(tmp_path, _GIL_HOLDING_TEST, "--timeout=2", "-o",
                                       f"{watchdog.GRACE_INI}=3")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert elapsed < 25, f"the process ran {elapsed:.0f} s: the watchdog did not end it"
    (log,) = dumps.glob("*.log")
    assert log.name.startswith("main-")
    dump = log.read_text(encoding="utf-8")
    assert dump.startswith("test_inner.py::test_hold_the_gil_in_c\n")
    assert "Timeout (0:00:05)!" in dump
    assert "in test_hold_the_gil_in_c" in dump.split("Timeout", 1)[1]  # the stack of the stuck test
    if getattr(sys, "_is_gil_enabled", lambda: True)():
        assert "Timeout +++" not in proc.stdout + proc.stderr, "pytest-timeout fired: the GIL was not held"
    native = log.with_name(log.stem + watchdog.NATIVE_SUFFIX).read_text(encoding="utf-8")
    assert f"native snapshot of pid {log.stem.split('-')[1]}" in native


def test_a_worker_that_pytest_timeout_ends_leaves_its_stacks(tmp_path):
    """Under xdist, pytest-timeout's own stack dump is lost with the worker's output.  The test sleeps in Python
    past its 8 s timeout: the worker's file holds the test's Python stack, written 2 s (a quarter of 8 s) before
    pytest-timeout ends it, and the controller wrote the worker's native snapshot (``gdb`` on Linux, ``sample`` on
    macOS)."""
    proc, dumps, elapsed = _run_pytest(tmp_path, _SLEEPING_TEST, "--timeout=8", xdist=True)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "crashed while running" in proc.stdout, proc.stdout
    assert elapsed < 50, f"the run took {elapsed:.0f} s"
    (log,) = dumps.glob("gw0-*.log")
    dump = log.read_text(encoding="utf-8")
    assert dump.startswith("test_inner.py::test_sleep_past_the_timeout\n")
    stacks = dump.split("--- Python stacks 2 s before pytest-timeout's timeout", 1)[1]
    assert "in test_sleep_past_the_timeout" in stacks.split("--- end of Python stacks ---", 1)[0]
    pid = log.stem.split("-")[1]
    native = log.with_name(log.stem + watchdog.NATIVE_SUFFIX).read_text(encoding="utf-8")
    assert f"native snapshot of pid {pid}" in native
