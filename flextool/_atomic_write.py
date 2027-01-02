"""Writing a text file so that no reader, and no writer killed half way, ever sees half of it.

:func:`write_text_atomic` writes the text to a temp file next to the target, ``<name>.<pid>-<start ms>.<random>.tmp``
(:func:`temp_name`; the process start time tells a reused process id apart, so a purge can tell a left-behind temp
file from a live writer's: :func:`temp_writer`), flushes it to disk and moves it over the target with
``os.replace``; :func:`copy_file_atomic` copies a file the same way.  On Windows a replace fails while another program has the target open for that moment (a sharing
violation): it is retried after each wait of :data:`SHARING_WAITS` (:func:`retry_sharing`).

Only the standard library is imported at module level (``psutil`` inside a function).
"""
from __future__ import annotations

import contextlib
import os
import secrets
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")

_WINDOWS = sys.platform == "win32"
#: On Windows a delete, replace or create fails while another process has the file open (a sharing violation, or a
#: delete still pending): retried after each of these waits (0.63 s in all), then the ``PermissionError`` is raised.
SHARING_WAITS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
SHARING_TOTAL = sum(SHARING_WAITS)


def retry_sharing(op: Callable[[], T], *, missing_ok: bool = False, deadline: float | None = None,
                  windows: bool | None = None, sleep: Callable[[float], None] = time.sleep,
                  clock: Callable[[], float] = time.monotonic) -> T | None:
    """Run *op*; on Windows (*windows*, default: this platform) a ``PermissionError`` is retried after each wait of
    :data:`SHARING_WAITS` that ends before *deadline* (on *clock*), then raised.  ``FileNotFoundError``: ``None``
    with *missing_ok*, else raised.  Not on Windows *op* runs once: a POSIX ``PermissionError`` is a permission
    problem, not a sharing one."""
    waits = iter(SHARING_WAITS if (_WINDOWS if windows is None else windows) else ())
    while True:
        try:
            return op()
        except FileNotFoundError:
            if missing_ok:
                return None
            raise
        except PermissionError:
            wait = next(waits, None)
            if wait is None or (deadline is not None and clock() + wait > deadline):
                raise
            sleep(wait)


# --- the writing process -----------------------------------------------------------------------------------------
def process_start_time(pid: int) -> float | None:
    """The start time of process *pid* (seconds since the epoch), or ``None`` when it cannot be read."""
    try:
        import psutil
    except ImportError:
        return None
    try:
        return float(psutil.Process(pid).create_time())
    except Exception:       # noqa: BLE001  (gone, access denied, zombie: all mean "cannot say")
        return None


_OWN_START: dict[int, float | None] = {}     # keyed by process id: a forked child has its own


def own_start_time() -> float | None:
    """This process's start time (:func:`process_start_time`), read once per process."""
    pid = os.getpid()
    if pid not in _OWN_START:
        _OWN_START[pid] = process_start_time(pid)
    return _OWN_START[pid]


def temp_name(path: Path) -> Path:
    """The temp file a writer of *path* uses: ``<name>.<pid>-<start ms>.<random>.tmp`` in the same folder (``<pid>``
    alone when the process's start time cannot be read)."""
    start = own_start_time()
    writer = f"{os.getpid()}-{int(start * 1000)}" if start is not None else str(os.getpid())
    return path.with_name(f"{path.name}.{writer}.{secrets.token_hex(4)}.tmp")


def temp_writer(name: str) -> tuple[int, float | None] | None:
    """The writer's process id and start time (seconds, ``None`` when the name has none) in a temp file name of
    :func:`temp_name`, or ``None`` for a name that is not one.  Names of both forms (with and without the start
    time) are read."""
    parts = name.rsplit(".", 3)
    if len(parts) != 4 or parts[3] != "tmp":
        return None
    pid, dash, start = parts[1].partition("-")
    if not pid.isdigit() or (dash and not start.isdigit()):
        return None
    return int(pid), (int(start) / 1000.0 if dash else None)


# --- writing -----------------------------------------------------------------------------------------------------
def _create_temp(path: Path, data: bytes, private: bool) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = temp_name(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(temp, flags, 0o600 if private else 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            temp.unlink()
        raise
    return temp


def _replace(temp: Path, path: Path) -> None:
    try:
        retry_sharing(lambda: os.replace(temp, path))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise


def write_text_atomic(path: Path, text: str, *, private: bool = False) -> None:
    """Write *text* (UTF-8, LF) to *path* through a temp file and ``os.replace``.

    The folder is created right before the temp file; when a purge removed it in between, the write is tried once
    more.  *private* creates the temp file readable by the owner only (0600 on POSIX), before any byte is written.
    """
    path = Path(path)
    data = text.replace("\r\n", "\n").encode("utf-8")
    try:
        temp = _create_temp(path, data, private)
    except FileNotFoundError:
        temp = _create_temp(path, data, private)
    try:
        _replace(temp, path)
    except FileNotFoundError:
        # The folder went away between the temp file and the replace (a purge); write it all again.
        temp = _create_temp(path, data, private)
        _replace(temp, path)


# --- copying a file ----------------------------------------------------------------------------------------------
def copy_file_atomic(source: Path, target: Path, *, keep_owner: bool = True, finish: Callable[[Path], None] | None = None,
                     temp: Path | None = None) -> None:
    """Make *target* a copy of *source* (its mode and times too, and with *keep_owner* its owner and group where this user may give
    them away) through a temp file and ``os.replace``: under the name *target* there is a whole copy, on the disk, or what was there
    before.  *finish* gets the temp file when the copy is made, and an error of it leaves *target* as it was.  *temp* is for a caller that
    lets nobody else write *target*: the temp file, in place of the longer :func:`temp_name`."""
    temp = temp or temp_name(target)
    try:
        shutil.copy2(source, temp)
        if keep_owner:
            _give_to(temp, *_owner(source))
        if finish is not None:
            finish(temp)
        flush_to_disk(temp)
    except BaseException:
        with contextlib.suppress(OSError):
            temp.unlink()
        raise
    _replace(temp, target)
    if not _WINDOWS:
        with contextlib.suppress(OSError):      # (some network folders cannot)
            flush_to_disk(target.parent)


def flush_to_disk(path: Path) -> None:
    """Wait until what was written to the file *path* (or the names in the folder *path*, not on Windows) is on the disk."""
    handle = os.open(path, os.O_RDWR if _WINDOWS else os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _owner(path: Path) -> tuple[int, int]:
    status = path.stat()
    return status.st_uid, status.st_gid


def _give_to(path: Path, owner: int, group: int) -> None:
    """Only the system's administrator may change the owner; a user may choose among the own groups."""
    if not hasattr(os, "chown") or _owner(path) == (owner, group):
        return
    for uid in (owner, -1):
        with contextlib.suppress(OSError):
            os.chown(path, uid, group)
            return
