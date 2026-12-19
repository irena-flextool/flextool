"""An exclusive, cross-process file lock (``fcntl.flock`` on POSIX, ``msvcrt.locking`` on Windows).

The lock is taken on a sidecar file (for example ``<db>.lock``), never on a SQLite file itself: on Windows SQLite
keeps its own byte-range locks at fixed offsets of the database file (the pending byte at 1 GiB), and
``msvcrt.locking`` locks are mandatory, so a lock on the database file could block SQLite's own reads and writes.

``flock`` and ``msvcrt.locking`` locks belong to the open descriptor or handle, so a crash or a kill releases them.
On POSIX a lock is waited for in the kernel; on Windows it is polled, and *timeout* bounds the wait there.

The lock file is removed when the lock is released, so no file is left beside the database.  That is safe because
the holder checks, once it has the lock, that the path still names the file it locked (:func:`_same_file`); a
waiter that locked a file removed meanwhile lets it go and opens the path again.  On POSIX the holder removes the
file while it still holds the lock; on Windows a file another handle has open cannot be removed, so the holder
removes it after closing and leaves it when another process has it open (that process removes it in turn).  A crash
leaves the file; :func:`remove_if_free` removes such a leftover when no one holds its lock.
"""
from __future__ import annotations

import errno
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

#: The ``msvcrt.locking`` errors that mean "another handle holds the lock"; any other error is not retried.
#: ``errno.EDEADLOCK`` exists on Windows and Linux only (macOS has just ``EDEADLK``), so it is looked up softly.
_WINDOWS_HELD = {errno.EACCES, getattr(errno, "EDEADLOCK", errno.EDEADLK)}
#: The poll interval of the Windows wait, in seconds.
_POLL_S = 0.05


class FileLockError(OSError):
    """A file lock could not be taken: the file system does not support it, or the wait timed out."""

    def __str__(self) -> str:
        return str(self.strerror)


class FileLockTimeout(FileLockError, TimeoutError):
    """Another process held the lock for longer than the timeout (Windows)."""


def _name(lock_fh) -> str:
    return str(getattr(lock_fh, "name", "the lock file"))


def _unsupported(lock_fh, exc: OSError) -> FileLockError:
    return FileLockError(
        exc.errno,
        f"Cannot lock {_name(lock_fh)}: the file system does not support file locks ({exc.strerror or exc}). "
        f"Copy the database to a local folder and use the copy.",
    )


def try_lock_exclusive(lock_fh) -> bool:
    """Take an exclusive lock on an open file handle without waiting; return whether it was taken.

    Raises :class:`FileLockError` when the file system does not support the lock.
    """
    try:
        import fcntl
    except ImportError:
        import msvcrt

        # ``msvcrt.locking`` locks ``nbytes`` from the current file position: lock a single byte at offset 0.
        lock_fh.seek(0)
        try:
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno in _WINDOWS_HELD:
                return False
            raise _unsupported(lock_fh, exc) from exc
        return True
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EACCES):
            return False
        raise _unsupported(lock_fh, exc) from exc
    return True


def lock_exclusive(lock_fh, *, timeout: float | None = None) -> None:
    """Take an exclusive lock on an open file handle, waiting for it.

    On POSIX the wait is in the kernel and unbounded.  On Windows the lock is polled (``LK_LOCK`` gives up after
    about 10 s), for at most *timeout* seconds when it is given; then :class:`FileLockTimeout` names the lock file.
    Raises :class:`FileLockError` when the file system does not support the lock.
    """
    try:
        import fcntl
    except ImportError:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not try_lock_exclusive(lock_fh):
            if deadline is not None and time.monotonic() >= deadline:
                raise FileLockTimeout(
                    errno.ETIMEDOUT,
                    f"Another process held the lock {_name(lock_fh)} for more than {timeout:g} s. If no other "
                    f"FlexTool is running on this database, delete the lock file and try again.",
                ) from None
            time.sleep(_POLL_S)
        return
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
    except OSError as exc:
        raise _unsupported(lock_fh, exc) from exc


def unlock(lock_fh) -> None:
    """Release a lock taken by :func:`lock_exclusive` or :func:`try_lock_exclusive` (portable)."""
    try:
        import fcntl
    except ImportError:
        import msvcrt

        lock_fh.seek(0)
        try:
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _same_file(lock_fh, lock_path: str | os.PathLike) -> bool:
    """Whether *lock_path* still names the file open as *lock_fh* (it may have been removed or replaced)."""
    try:
        here, there = os.fstat(lock_fh.fileno()), os.stat(lock_path)
    except FileNotFoundError:
        return False
    return (here.st_dev, here.st_ino) == (there.st_dev, there.st_ino)


def _release_and_remove(lock_fh, lock_path: str | os.PathLike) -> None:
    """Release the lock held on *lock_fh*, close it and remove *lock_path* (the order is the module docstring's)."""
    windows = os.name == "nt"
    try:
        if not windows:
            try:
                os.unlink(lock_path)
            except OSError:
                pass
        unlock(lock_fh)
    finally:
        lock_fh.close()
    if windows:
        try:
            os.unlink(lock_path)
        except OSError:
            pass                    # another process has it open: it removes the file when it is done


#: The waits between the tries to open a lock file Windows refuses while it is being removed (seconds).
_OPEN_RETRY_S = (0.05, 0.1, 0.2, 0.4, 0.8)


def _open_lock_file(lock_path: str | os.PathLike):
    """Open (create) *lock_path* for locking.  On Windows a removed file stays "delete pending" while another program
    (an antivirus, an indexer, a sync client) still has it open, and opening the name is refused meanwhile: try
    again a few times with a growing wait, then raise :class:`FileLockError` naming the file."""
    for wait in (*_OPEN_RETRY_S, None):
        try:
            return open(lock_path, "a", encoding="utf-8")
        except PermissionError as exc:
            if wait is None:
                raise FileLockError(
                    exc.errno,
                    f"Cannot open the lock file {lock_path}: {exc.strerror or exc}. Another program (an antivirus or "
                    f"a sync client) may still hold it; try again in a moment.",
                ) from exc
            time.sleep(wait)
    raise AssertionError("unreachable")


@contextmanager
def exclusive_file_lock(
    lock_path: str | os.PathLike,
    *,
    timeout: float | None = None,
    on_wait: Callable[[], None] | None = None,
) -> Iterator[None]:
    """Hold an exclusive lock on *lock_path* (created if missing, removed on release) for the ``with`` block.

    When the lock is not free at once, *on_wait* is called once before waiting.  *timeout* bounds the wait on
    Windows (see :func:`lock_exclusive`).
    """
    waited = False
    while True:
        lock_fh = _open_lock_file(lock_path)
        try:
            if not try_lock_exclusive(lock_fh):
                if on_wait is not None and not waited:
                    on_wait()
                waited = True
                lock_exclusive(lock_fh, timeout=timeout)
            if _same_file(lock_fh, lock_path):
                break
            unlock(lock_fh)         # the holder before removed this file: lock the one the path names now
        except BaseException:
            lock_fh.close()
            raise
        lock_fh.close()
    try:
        yield
    finally:
        _release_and_remove(lock_fh, lock_path)


def remove_if_free(lock_path: str | os.PathLike) -> bool:
    """Remove a lock file no one holds (a leftover of a crash or of a FlexTool that left its lock files); returns
    whether it was removed.  A held lock, or a file system without locks, leaves it."""
    try:
        lock_fh = open(lock_path, "r+", encoding="utf-8")
    except OSError:
        return False
    try:
        locked = try_lock_exclusive(lock_fh)
    except FileLockError:
        locked = False
    if not locked or not _same_file(lock_fh, lock_path):
        if locked:
            unlock(lock_fh)
        lock_fh.close()
        return False
    _release_and_remove(lock_fh, lock_path)
    return not os.path.exists(lock_path)
