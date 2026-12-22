"""Stopping an auxiliary job so that the engine runs under its ``flextool-run`` supervisors are recorded as
killed (:func:`stop_aux_tree`)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import psutil

from flextool._process_tree import kill_process_tree
from flextool.gui.execution_manager._helpers import logger
from flextool.run_record import write_stop_request

#: How long the ``flextool-run`` supervisors of a stopped auxiliary job get to stop their engines and record the
#: runs as killed, before what is left of the job's processes is killed.
AUX_STOP_GRACE_S = 10.0
#: How long the own process of a job that ends cleanly on its stop file (a calibration: it puts the earlier
#: calibration back) gets after its supervisors stopped, before it is killed.
AUX_RESTORE_GRACE_S = 20.0


def _is_run_supervisor(process: psutil.Process) -> bool:
    """Whether *process* is a ``flextool-run`` supervisor (``python -m flextool_run_supervisor``, the console
    script ``flextool-run``)."""
    try:
        cmdline = process.cmdline()
    except (psutil.Error, OSError):
        return False
    if not cmdline:
        return False
    if any("flextool_run_supervisor" in part for part in cmdline):
        return True
    return os.path.basename(cmdline[0]).lower() in ("flextool-run", "flextool-run.exe")


def _kill_quietly(process: psutil.Process) -> None:
    try:
        process.kill()
    except (psutil.Error, OSError):
        pass


def stop_aux_tree(
    proc: subprocess.Popen, stop_file: Path, reason: str, *, grace_s: float = AUX_STOP_GRACE_S,
    own_grace_s: float | None = None,
) -> None:
    """Stop an auxiliary job (a calibration, a representative-period iteration) so that each engine run under it
    is recorded as ``killed`` with *reason*.

    Its ``flextool-run`` supervisors own the engines' run records, so they are not killed with the rest: *reason*
    goes into *stop_file* first (a supervisor started meanwhile then starts nothing), the job's process tree is
    listed, the job's own process and everything that is neither a supervisor nor under one is killed (also the
    processes an engine started, so its pipe closes at once), each supervisor gets *grace_s* to kill its engine
    and finish the record, and then whatever is left is killed.  The folder of *stop_file* (the job's own,
    from ``tempfile.mkdtemp``) is removed at the end.  Blocking: run it in its own thread.

    With *own_grace_s* the job's own process reads *stop_file* itself and ends cleanly on it (a calibration ends
    through its restore, so the database keeps the latest calibration that finished): it is not killed with the
    rest, but given *own_grace_s* after its supervisors stopped, and killed only if it is still running then.
    """
    try:
        write_stop_request(stop_file, reason)
    except OSError as exc:
        logger.warning("Cannot write the stop file %s (%s); killing the job's processes.", stop_file, exc)
        kill_process_tree(proc)
        shutil.rmtree(stop_file.parent, ignore_errors=True)
        return
    try:
        snapshot = psutil.Process(proc.pid).children(recursive=True)
    except (psutil.Error, OSError):
        snapshot = []
    parents: dict[int, int] = {}
    for process in snapshot:
        try:
            parents[process.pid] = process.ppid()
        except (psutil.Error, OSError):
            pass
    supervisors = [process for process in snapshot if _is_run_supervisor(process)]
    supervisor_pids = {process.pid for process in supervisors}

    def under_supervisor(pid: int) -> int:
        """How many levels below a supervisor *pid* is (0: not under one)."""
        depth, current = 0, pid
        while current in parents:
            current = parents[current]
            depth += 1
            if current in supervisor_pids:
                return depth
        return 0

    if own_grace_s is None:
        try:
            proc.kill()
        except OSError:
            pass
    for process in snapshot:
        if process.pid in supervisor_pids:
            continue
        # Not under a supervisor, or below a supervisor's engine (the engine's own children): killed now.
        if under_supervisor(process.pid) != 1:
            _kill_quietly(process)
    if supervisors:
        _gone, alive = psutil.wait_procs(supervisors, timeout=grace_s)
        if alive:
            logger.warning("%d flextool-run supervisor(s) did not stop within %.0f s; their run records stay as "
                           "they are.", len(alive), grace_s)
    if own_grace_s is not None:
        try:
            proc.wait(timeout=own_grace_s)
        except subprocess.TimeoutExpired:
            logger.warning("A stopped job did not end within %.0f s of its stop; killing it.", own_grace_s)
            try:
                proc.kill()
            except OSError:
                pass
    for process in snapshot:
        _kill_quietly(process)
    shutil.rmtree(stop_file.parent, ignore_errors=True)
