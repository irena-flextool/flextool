"""A per-test watchdog that leaves a stuck test's stacks in a file and ends a worker stuck in native code.

pytest-timeout's ``thread`` method arms a Python ``threading.Timer``: at the timeout it writes the stacks to the
worker's terminal and calls ``os._exit``.  Under xdist that terminal output is lost (xdist does not forward a
worker's output), and the timer needs the GIL, so a test stuck in C code that holds the GIL (a highspy call that
does not release it, polars outside ``allow_threads``) is never ended and the CI job runs to its cap.

This plugin (``pytest_plugins`` of ``tests/conftest.py``) wraps pytest-timeout's ``pytest_timeout_set_timer`` /
``pytest_timeout_cancel_timer`` hooks, so it arms exactly when pytest-timeout arms, with pytest-timeout's timeout
*T* (marker, ``--timeout``, ``PYTEST_TIMEOUT``, ini, ``func_only``).  With no timeout (``--timeout=0``)
pytest-timeout does not call the hooks, so nothing is armed.  For each test it writes, to the worker's file:

* at ``T - lead`` (lead: a quarter of *T*, at most 30 s), in an xdist worker: every Python thread's stack, from a
  Python timer (``faulthandler.dump_traceback``).  This is the dump of a test that pytest-timeout then ends at *T*
  (without xdist pytest-timeout's own dump reaches the terminal);
* at ``T + grace`` (ini ``flextool_watchdog_grace``, 60 s): every Python thread's stack from ``faulthandler``'s C
  watchdog, which then ends the process (``_exit(1)``) without the GIL: the case pytest-timeout cannot reach.

A process that runs no tests watches the files: when a test passes ``T - lead`` it writes the native stacks of the
test's process and a memory and process snapshot to ``<file stem>.native.txt`` (macOS ``sample``, Linux ``gdb``;
Windows has the snapshot only).  Under xdist that is the controller, in a thread.  Without xdist it is a child process,
started at the first test: it needs nothing from the stuck process, and a thread beside the tests would now and then
run the garbage collector, which aborts the process when it frees Tk objects outside their thread
(``Tcl_AsyncDelete``).  So the watchdog has no Python thread in a process that runs tests without xdist, as the window
tests do.  On Linux a process that runs tests allows any process of the user to trace it (``PR_SET_PTRACER``), as
Yama's default lets only a tracer's own descendants be traced.

The files are ``<folder>/<worker>-<pid>.log``.  The folder is ``FLEXTOOL_TEST_WATCHDOG_DIR``, else
``<temp>/flextool_test_watchdog``.  At each arm the file is rewritten with the test's node id and its deadlines; a
worker that ends cleanly deletes its files, so a file left behind names the test of a worker that was killed, with
the stacks.  The CI workflows print the folder and upload it as an artifact.
"""
from __future__ import annotations

import faulthandler
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import IO

import pytest

DIR_ENV = "FLEXTOOL_TEST_WATCHDOG_DIR"
GRACE_INI = "flextool_watchdog_grace"
DEFAULT_GRACE_S = 60.0
#: The longest lead of the Python dump before pytest-timeout's timeout.
MAX_LEAD_S = 30.0
#: How often the session's process looks at its workers' files.
POLL_S = 1.0
#: The line of a file that gives the watcher its deadlines (seconds since the epoch).
_DEADLINES = re.compile(r"^deadlines: arm=(?P<arm>\S+) dump_at=(?P<dump>\S+) kill_at=(?P<kill>\S+)$", re.M)
#: The worker's file name: ``<worker>-<pid>.log``.
_FILE_NAME = re.compile(r"^(?P<worker>.+)-(?P<pid>\d+)\.log$")
NATIVE_SUFFIX = ".native.txt"


def lead_seconds(timeout: float) -> float:
    """How long before pytest-timeout's *timeout* the Python stacks are written."""
    return min(MAX_LEAD_S, float(timeout) / 4)


def watchdog_folder() -> Path:
    return Path(os.environ.get(DIR_ENV) or Path(tempfile.gettempdir()) / "flextool_test_watchdog")


def _in_xdist_worker() -> bool:
    return "PYTEST_XDIST_WORKER" in os.environ


def _allow_tracing() -> None:
    """Linux: let any process of this user trace this one (Yama ``ptrace_scope`` 1 allows only a tracer's own
    descendants; the watcher's ``gdb`` is not one).  No effect elsewhere or without Yama."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        pr_set_ptracer, pr_set_ptracer_any = 0x59616D61, ctypes.c_ulong(-1)
        ctypes.CDLL(None, use_errno=True).prctl(pr_set_ptracer, pr_set_ptracer_any, 0, 0, 0)
    except (OSError, AttributeError):
        pass


def _write(fd: int, text: str) -> None:
    """Write *text* to the file's descriptor, where faulthandler writes too (no buffer that could lag behind)."""
    os.write(fd, text.encode("utf-8"))


class _Watchdog:
    """The watchdog file of this process, its Python timer and whether faulthandler's timer is armed."""

    def __init__(self) -> None:
        self.file: IO[str] | None = None
        self.path: Path | None = None
        self.armed = False
        self.timer: threading.Timer | None = None
        self._lock = threading.Lock()

    def _open(self) -> IO[str]:
        if self.file is None:
            folder = watchdog_folder()
            folder.mkdir(parents=True, exist_ok=True)
            worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
            self.path = folder / f"{worker}-{os.getpid()}.log"
            self.file = open(self.path, "w+", encoding="utf-8")  # noqa: SIM115 -- kept open for faulthandler
            _allow_tracing()
        return self.file

    @property
    def native_path(self) -> Path | None:
        return None if self.path is None else self.path.with_name(self.path.stem + NATIVE_SUFFIX)

    def arm(self, nodeid: str, timeout: float, grace: float) -> None:
        """Arm the Python dump at ``timeout - lead`` and faulthandler's dump and exit at ``timeout + grace``."""
        self.cancel()
        file = self._open()
        native = self.native_path
        if native is not None:
            native.unlink(missing_ok=True)  # a previous test's snapshot
        now = time.time()
        dump_in = float(timeout) - lead_seconds(timeout)
        kill_in = float(timeout) + float(grace)
        with self._lock:
            fd = file.fileno()
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            _write(fd, f"{nodeid}\nwatchdog armed for {kill_in:g} s at {time.strftime('%Y-%m-%d %H:%M:%S')} "
                       f"(pytest-timeout {float(timeout):g} s, grace {float(grace):g} s)\n"
                       f"deadlines: arm={now:.3f} dump_at={now + dump_in:.3f} kill_at={now + kill_in:.3f}\n")
        faulthandler.dump_traceback_later(kill_in, exit=True, file=file)
        self.armed = True
        if not _in_xdist_worker():
            return
        self.timer = threading.Timer(dump_in, self._dump_python, (timeout - dump_in,))
        self.timer.daemon = True
        self.timer.name = "flextool-test-watchdog"
        self.timer.start()

    def _dump_python(self, lead: float) -> None:
        with self._lock:
            file = self.file
            if file is None or not self.armed:
                return
            fd = file.fileno()
            _write(fd, f"\n--- Python stacks {lead:g} s before pytest-timeout's timeout, "
                       f"{time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
            faulthandler.dump_traceback(file=file, all_threads=True)
            _write(fd, "--- end of Python stacks ---\n")

    def cancel(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        if self.armed:
            faulthandler.cancel_dump_traceback_later()
            self.armed = False

    def close(self) -> None:
        """Cancel, close and delete the files: a clean exit leaves nothing behind."""
        self.cancel()
        if self.file is not None:
            self.file.close()
            self.file = None
        if self.path is not None:
            native = self.native_path
            self.path.unlink(missing_ok=True)
            if native is not None:
                native.unlink(missing_ok=True)
            self.path = None


WATCHDOG = _Watchdog()


# --- the watcher -----------------------------------------------------------------------------------------------------
def _run(cmd: list[str], timeout: float = 60.0) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"$ {' '.join(cmd)}\n(failed: {exc})\n"
    return f"$ {' '.join(cmd)}  (exit {proc.returncode})\n{proc.stdout}{proc.stderr}\n"


def _run_or_sudo(cmd: list[str], timeout: float = 60.0) -> str:
    """*cmd*; when it fails and passwordless ``sudo`` is there (CI runners), once more under ``sudo -n``."""
    out = _run(cmd, timeout)
    if "(exit 0)" not in out.splitlines()[0] and shutil.which("sudo"):
        out += _run(["sudo", "-n", *cmd], timeout)
    return out


def native_snapshot(pid: int) -> str:
    """The native stacks of process *pid* and a memory and process snapshot of the computer."""
    parts: list[str] = []
    if sys.platform == "darwin":
        parts.append(_run_or_sudo(["sample", str(pid), "5", "-mayDie"], timeout=90))
        parts.append(_run(["vm_stat"]))
        parts.append(_run(["top", "-l", "1", "-n", "20", "-o", "cpu", "-stats",
                           "pid,command,cpu,threads,mem,state,time"]))
    elif sys.platform.startswith("linux"):
        gdb = shutil.which("gdb")
        if gdb:
            parts.append(_run_or_sudo([gdb, "-p", str(pid), "-batch", "-nx", "-iex", "set debuginfod enabled off",
                                       "-ex", "thread apply all bt"],
                                      timeout=120))
        else:
            parts.append("(no gdb: no native stacks)\n")
        parts.append(_run(["free", "-m"]))
        parts.append(_run(["top", "-b", "-n", "1", "-w", "200"]))
    else:
        parts.append("(no native stack tool on this system)\n")
        parts.append(_run(["tasklist", "/v"]))
    if sys.platform != "win32":
        parts.append(_run(["ps", "-A", "-o", "pid,ppid,pcpu,pmem,rss,state,etime,command"]))
    return "".join(parts)


def _due(path: Path, now: float) -> tuple[int, str] | None:
    """``(pid, arm stamp)`` of a worker file whose test passed its dump deadline and has no snapshot for this arm."""
    match = _FILE_NAME.match(path.name)
    if match is None:
        return None
    try:
        deadlines = _DEADLINES.search(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    if deadlines is None or now < float(deadlines["dump"]):
        return None
    native = path.with_name(path.stem + NATIVE_SUFFIX)
    try:
        if native.read_text(encoding="utf-8", errors="replace").startswith(f"arm={deadlines['arm']}\n"):
            return None
    except OSError:
        pass
    return int(match["pid"]), deadlines["arm"]


def watch_once(folder: Path, now: float | None = None) -> list[Path]:
    """Write the native snapshot of every worker whose test passed its dump deadline; return the files written."""
    written = []
    now = time.time() if now is None else now
    for path in sorted(folder.glob("*.log")) if folder.is_dir() else []:
        due = _due(path, now)
        if due is None:
            continue
        pid, arm = due
        native = path.with_name(path.stem + NATIVE_SUFFIX)
        head = f"arm={arm}\nnative snapshot of pid {pid} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        native.write_text(head, encoding="utf-8")  # first: one snapshot per arm, also when it takes long
        native.write_text(head + native_snapshot(pid), encoding="utf-8")
        written.append(native)
    return written


def watch(folder: Path, stop: threading.Event) -> None:
    """Call :func:`watch_once` every :data:`POLL_S` until *stop* is set."""
    while not stop.wait(POLL_S):
        try:
            watch_once(folder)
        except Exception as exc:  # noqa: BLE001 -- the watcher never stops the session
            print(f"flextool test watchdog: {type(exc).__name__}: {exc}", file=sys.stderr)


class _Watcher:
    """:func:`watch` in a daemon thread (of the xdist controller) or in a child process (without xdist)."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.child: subprocess.Popen | None = None

    def start_thread(self) -> None:
        self.thread = threading.Thread(target=watch, args=(watchdog_folder(), self.stop),
                                       name="flextool-test-watchdog-watcher", daemon=True)
        self.thread.start()

    def start_child(self) -> None:
        """This file as a program, once.  It ends when its stdin closes: at :meth:`close`, or when this process
        dies.  ``-I``: its folder is not on the child's import path."""
        if self.child is None:
            self.child = subprocess.Popen([sys.executable, "-I", __file__, str(watchdog_folder())],
                                          stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def close(self) -> None:
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
            self.thread = None
        if self.child is not None:
            self.child.stdin.close()
            try:
                self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
            self.child = None


WATCHER = _Watcher()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(GRACE_INI, "seconds the faulthandler watchdog waits after the pytest-timeout timeout "
                  f"(tests/_support/watchdog.py; default {DEFAULT_GRACE_S:g})", default=str(DEFAULT_GRACE_S))


def pytest_configure(config: pytest.Config) -> None:
    # xdist has set ``dist`` and ``tx`` by now: with both, this process is the controller and runs no test.
    if config.getoption("dist", "no") != "no" and config.getoption("tx", None):
        WATCHER.start_thread()


def grace_seconds(config: pytest.Config) -> float:
    return float(config.getini(GRACE_INI))


def watchdog_seconds(config: pytest.Config, timeout: float) -> float:
    """The delay of faulthandler's dump and exit for a test whose pytest-timeout timeout is *timeout*."""
    return float(timeout) + grace_seconds(config)


@pytest.hookimpl(wrapper=True, optionalhook=True)
def pytest_timeout_set_timer(item: pytest.Item, settings):
    WATCHDOG.arm(item.nodeid, settings.timeout, grace_seconds(item.config))
    if not _in_xdist_worker():
        WATCHER.start_child()
    return (yield)


@pytest.hookimpl(wrapper=True, optionalhook=True)
def pytest_timeout_cancel_timer(item: pytest.Item):
    WATCHDOG.cancel()
    return (yield)


def pytest_unconfigure(config: pytest.Config) -> None:
    WATCHER.close()
    WATCHDOG.close()


def _main(folder: str) -> None:
    """The child process of :meth:`_Watcher.start_child`."""
    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.read(), stop.set()), daemon=True).start()
    watch(Path(folder), stop)


if __name__ == "__main__":
    _main(sys.argv[1])
