"""A per-test watchdog that ends a worker stuck in native code, even while that code holds the GIL.

pytest-timeout's ``thread`` method arms a Python ``threading.Timer``: the timer needs the GIL to dump the stacks and
call ``os._exit``, so a test stuck in C code that holds the GIL (a highspy call that does not release it, polars
outside ``allow_threads``) is never ended and the CI job runs to its cap.  ``faulthandler``'s watchdog is a C
thread: it writes every Python thread's stack and calls ``_exit`` without the GIL.

This plugin (``pytest_plugins`` of ``tests/conftest.py``) wraps pytest-timeout's ``pytest_timeout_set_timer`` /
``pytest_timeout_cancel_timer`` hooks, so it arms exactly when pytest-timeout arms, with pytest-timeout's timeout
(marker, ``--timeout``, ``PYTEST_TIMEOUT``, ini, ``func_only``) plus a grace (ini ``flextool_watchdog_grace``,
60 s): pytest-timeout ends an ordinary hang first, the watchdog only a hang pytest-timeout cannot reach.  With no
timeout (``--timeout=0``) pytest-timeout does not call the hooks, so nothing is armed.

The dump goes to ``<folder>/<worker>-<pid>.log``: xdist does not forward a worker's stderr.  The folder is
``FLEXTOOL_TEST_WATCHDOG_DIR``, else ``<temp>/flextool_test_watchdog``.  At each arm the file is rewritten with
the test's node id; a worker that ends cleanly deletes its file, so a file left behind names the test of a worker
that was killed (with faulthandler's stacks when the watchdog killed it, without them when pytest-timeout did).
The CI workflows print the folder and upload it as an artifact.
"""
from __future__ import annotations

import faulthandler
import os
import tempfile
import time
from pathlib import Path
from typing import IO

import pytest

DIR_ENV = "FLEXTOOL_TEST_WATCHDOG_DIR"
GRACE_INI = "flextool_watchdog_grace"
DEFAULT_GRACE_S = 60.0


class _Watchdog:
    """The watchdog file of this process and whether faulthandler's timer is armed."""

    def __init__(self) -> None:
        self.file: IO[str] | None = None
        self.path: Path | None = None
        self.armed = False

    def _open(self) -> IO[str]:
        if self.file is None:
            folder = Path(os.environ.get(DIR_ENV) or Path(tempfile.gettempdir()) / "flextool_test_watchdog")
            folder.mkdir(parents=True, exist_ok=True)
            worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
            self.path = folder / f"{worker}-{os.getpid()}.log"
            self.file = open(self.path, "w+", encoding="utf-8")  # noqa: SIM115 -- kept open for faulthandler
        return self.file

    def arm(self, nodeid: str, seconds: float) -> None:
        file = self._open()
        file.seek(0)
        file.truncate()
        file.write(f"{nodeid}\nwatchdog armed for {seconds:g} s at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        file.flush()
        faulthandler.dump_traceback_later(seconds, exit=True, file=file)
        self.armed = True

    def cancel(self) -> None:
        if self.armed:
            faulthandler.cancel_dump_traceback_later()
            self.armed = False

    def close(self) -> None:
        """Cancel, close and delete the file: a clean exit leaves nothing behind."""
        self.cancel()
        if self.file is not None:
            self.file.close()
            self.file = None
        if self.path is not None:
            self.path.unlink(missing_ok=True)
            self.path = None


WATCHDOG = _Watchdog()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(GRACE_INI, "seconds the faulthandler watchdog waits after the pytest-timeout timeout "
                  f"(tests/_support/watchdog.py; default {DEFAULT_GRACE_S:g})", default=str(DEFAULT_GRACE_S))


def watchdog_seconds(config: pytest.Config, timeout: float) -> float:
    """The watchdog's delay for a test whose pytest-timeout timeout is *timeout*."""
    return float(timeout) + float(config.getini(GRACE_INI))


@pytest.hookimpl(wrapper=True, optionalhook=True)
def pytest_timeout_set_timer(item: pytest.Item, settings):
    WATCHDOG.arm(item.nodeid, watchdog_seconds(item.config, settings.timeout))
    return (yield)


@pytest.hookimpl(wrapper=True, optionalhook=True)
def pytest_timeout_cancel_timer(item: pytest.Item):
    WATCHDOG.cancel()
    return (yield)


def pytest_unconfigure(config: pytest.Config) -> None:
    WATCHDOG.close()
