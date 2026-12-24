"""The commercial path: the solver's program found on ``PATH``, run with its log shown as it writes it
(watchdog, process-tree stop) and :func:`_solve_commercial_subprocess`.

Part of :mod:`flextool.engine.solve._subprocess_solve` (see the package docstring)."""
from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple

import numpy as np

from flextool.engine.solve._subprocess_solve._commercial_results import (
    _NO_SOLUTION_REASONS,
    _PARSERS,
    _is_sparse_result,
    _looks_like_license_error,
    _warn_unknown_gurobi_parameters,
)
from flextool.engine.solve._subprocess_solve._commercial_scripts import (
    _SCRIPTS,
    _write_commercial_opt_file,
    commercial_params,
    xpress_mip_log_overrides,
)
from flextool.engine.solve._subprocess_solve._common import (
    _DUAL_CAPABLE_SOLVERS,
    SolveOutcomeError,
    SubprocessSolutionMismatch,
    _col_names_from_vars,
    _generic_col_id,
    _generic_row_id,
    _remove_old_results,
    _row_names_from_cstrs,
    _set_objective_constant,
    _SolHighsShim,
)

if TYPE_CHECKING:
    from polar_high import Problem, Solution

    from flextool.run_options import RunOptions


# ---------------------------------------------------------------------------
# Per-solver CLI dispatch (copied from polar-high's _mps_fallback.py)
# ---------------------------------------------------------------------------
# Source: ``polar-high-opt/src/polar_high/solvers/_mps_fallback.py``.
# We copy verbatim (with imports adapted) rather than reuse the upstream
# ``run_via_file`` because that entry point materialises an ``LpView`` —
# the memory-greedy path we spent days bounding via ``Problem.write_mps``.
# The duplication keeps both repos independent of each other on this
# memory-critical code path.

_BINARY_NAMES: dict[str, str] = {
    "gurobi": "gurobi_cl",
    "cplex": "cplex",
    "xpress": "optimizer",
    "copt": "copt_cmd",
}

_POSIX_INSTALL_DIRS: dict[str, list[str]] = {
    "gurobi": [
        "/opt/gurobi/bin",
        "/opt/gurobi/linux64/bin",
        "/Library/gurobi/bin",
        os.path.expanduser("~/gurobi/bin"),
    ],
    "cplex": [
        "/opt/ibm/ILOG/CPLEX_Studio/cplex/bin/x86-64_linux",
        "/opt/ibm/ILOG/CPLEX_Studio/cplex/bin",
        "/opt/cplex/bin",
        os.path.expanduser("~/cplex/bin"),
    ],
    "xpress": [
        "/opt/xpressmp/bin",
        "/opt/fico/xpress/bin",
        os.path.expanduser("~/xpressmp/bin"),
    ],
    "copt": [
        "/opt/copt/bin",
        "/opt/copt71/bin",
        os.path.expanduser("~/copt/bin"),
    ],
}


def _find_solver_binary(solver_name: str) -> Path | None:
    """Return the absolute path to the solver's CLI binary, or ``None``.

    Lookup order: the folders of ``$PATH``, then a small set of conventional POSIX install dirs.  Only absolute
    ``PATH`` folders are searched, and on Windows only ``<name>.exe`` and never the current folder (which
    :func:`shutil.which` searches first there): a run's current folder is the workspace, and a received workspace
    must not bring its own ``gurobi_cl.exe`` (item 240 B2; the path also goes into a solver wrapper's arguments,
    so it must not depend on the current folder).  Returns ``None`` on miss; the caller raises a user-actionable
    error.
    """
    bin_name = _BINARY_NAMES.get(solver_name)
    if bin_name is None:
        return None
    windows = os.name == "nt"
    file_name = f"{bin_name}.exe" if windows else bin_name
    try:
        cwd = os.path.normcase(os.path.realpath(os.getcwd()))
    except OSError:
        cwd = None
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        if not folder or not os.path.isabs(folder):
            continue  # an empty or relative entry is the current folder, or depends on it
        if windows and cwd is not None and os.path.normcase(os.path.realpath(folder)) == cwd:
            continue
        candidate = Path(folder) / file_name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return Path(os.path.abspath(candidate))
    if os.name == "posix":
        for d in _POSIX_INSTALL_DIRS.get(solver_name, []):
            candidate = Path(d) / bin_name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    return None


# ---------------------------------------------------------------------------
# Commercial solver process: live log, watchdog, process-tree stop (item 238)
# ---------------------------------------------------------------------------

#: How the solver is named in the ``Running <Solver> (<program>)`` line that opens its log block (the FlexTool
#: window greys the block from that line: ``flextool.console_markers.SOLVER_BLOCK_STARTS``, pinned by a test).
_DISPLAY_NAMES: dict[str, str] = {
    "gurobi": "Gurobi",
    "cplex": "CPLEX",
    "xpress": "Xpress",
    "copt": "COPT",
}

#: After the solver exits, how long its log readers may still take: a process the solver started (a licence
#: heartbeat) can hold the output pipes open for ever.
_READER_JOIN_S = 10.0
#: How often the solver's child processes are listed while it runs (for the stop of an orphan).
_CHILD_SNAPSHOT_S = 1.0
#: Lines of the solver log a failure message carries when the log was not shown (``--solver-log-level silent``).
_LOG_TAIL_LINES = 20


class _SolverRun(NamedTuple):
    """What the solver process gave: exit code (``None`` when FlexTool stopped it), its output streams (the same
    text ``capture_output`` gave), every line in arrival order, and whether the watchdog stopped it."""

    returncode: int | None
    stdout: str
    stderr: str
    lines: list[str]
    timed_out: bool


def _pipe_reader(name: str, pipe: Any, out: "queue.Queue[tuple[str, str | None]]") -> None:
    """Put each line of *pipe* on *out* as ``(name, line)``, then ``(name, None)``.  Nothing else: every write to
    the console happens on the main thread."""
    try:
        for line in iter(pipe.readline, ""):
            out.put((name, line))
    except (OSError, ValueError):
        pass
    finally:
        out.put((name, None))
        try:
            pipe.close()
        except OSError:
            pass


def _stdin_writer(pipe: Any, text: str) -> None:
    """Write the command script to the solver and close its stdin.  A solver that exits without reading it
    (``BrokenPipeError``) is told by its exit code."""
    try:
        pipe.write(text)
    except (OSError, ValueError):
        pass
    finally:
        try:
            pipe.close()
        except (OSError, ValueError):
            pass


def _run_solver_process(
    argv: list[str],
    *,
    stdin_text: str | None,
    cwd: Path,
    watchdog: float | None,
    echo: bool,
    log_path: Path | None,
    logger: logging.Logger | None = None,
    label: str = "solver",
) -> _SolverRun:
    """Run a commercial solver's program and show its log as it writes it.

    Two reader threads put the stdout and stderr lines on one queue; this (main) thread takes them in arrival
    order, writes them to ``sys.stdout`` when *echo* (one whole line per write, flushed, so the run log copy and
    the FlexTool window read whole lines), to *log_path* (UTF-8) and to the buffers the parsers read.  A last line
    without a newline (a solver prompt, a killed solver) gets one on the console and in the file; the buffers keep
    the raw text.  The pipes are decoded with the locale's encoding, as ``text=True`` did, and an undecodable byte
    becomes U+FFFD instead of an error.

    The solver stays in FlexTool's process group (no session of its own), so a signal to that group (a closed
    terminal, a dropped SSH session, ``kill -- -<pgid>``) ends it with FlexTool.  It is stopped with everything it
    started when the *watchdog* (seconds) runs out, when this thread is interrupted (Ctrl-C) or fails, and when,
    :data:`_READER_JOIN_S` after the solver exited, its output is still open (a process it started holds it).
    """
    import locale
    import threading
    import time

    import psutil

    from flextool._process_tree import kill_solver_tree, pipe_inode, processes_holding_pipes

    encoding = locale.getpreferredencoding(False)
    proc: subprocess.Popen | None = None
    readers: list[threading.Thread] = []
    inodes: tuple[int | None, ...] = ()
    lines_q: "queue.Queue[tuple[str, str | None]]" = queue.Queue()
    buffers: dict[str, list[str]] = {"stdout": [], "stderr": []}
    lines: list[str] = []
    out = sys.stdout if echo else None
    log_fh = None
    known_children: dict[int, psutil.Process] = {}
    timed_out = False
    finished = False

    def _take(item: tuple[str, str | None]) -> None:
        nonlocal out, log_fh
        name, line = item
        if line is None:
            return
        buffers[name].append(line)
        lines.append(line)
        shown = line if line.endswith("\n") else line + "\n"
        if log_fh is not None:
            try:
                log_fh.write(shown)
                log_fh.flush()
            except (OSError, ValueError):
                log_fh = None
        if out is not None:
            try:
                out.write(shown)
                out.flush()
            except (OSError, ValueError, AttributeError):
                # A closed console (the FlexTool window was closed, ``pythonw``): keep reading for the parsers.
                out = None

    def _snapshot_children() -> None:
        try:
            for child in psutil.Process(proc.pid).children(recursive=True):
                known_children.setdefault(child.pid, child)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    def _leftovers() -> list[psutil.Process]:
        """The solver's children seen while it ran, and whatever holds its output open now."""
        return [*known_children.values(), *processes_holding_pipes(inodes)]

    def _reading() -> bool:
        return any(th.is_alive() for th in readers)

    def _take_until(deadline_at: float) -> None:
        """Show the log while a reader still runs (its pipe is open), until *deadline_at*."""
        while _reading() and time.monotonic() < deadline_at:
            try:
                _take(lines_q.get(timeout=0.2))
            except queue.Empty:
                pass

    try:
        # Inside the ``try``: an interrupt from here on stops the solver.
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            text=True,
            encoding=encoding,
            errors="replace",
            bufsize=1,
        )
        inodes = (pipe_inode(proc.stdout), pipe_inode(proc.stderr))
        readers = [
            threading.Thread(target=_pipe_reader, args=("stdout", proc.stdout, lines_q), daemon=True),
            threading.Thread(target=_pipe_reader, args=("stderr", proc.stderr, lines_q), daemon=True),
        ]
        threads = list(readers)
        if stdin_text is not None:
            threads.append(threading.Thread(target=_stdin_writer, args=(proc.stdin, stdin_text), daemon=True))
        for th in threads:
            th.start()
        if log_path is not None:
            try:
                log_fh = open(log_path, "w", encoding="utf-8", newline="")
            except OSError as exc:
                if logger is not None:
                    logger.warning("Could not write the %s log to %s: %s", label, log_path, exc)
        start = time.monotonic()
        deadline = start + watchdog if watchdog is not None else None
        last_snapshot = start - _CHILD_SNAPSHOT_S

        # While the solver runs.
        while proc.poll() is None:
            try:
                _take(lines_q.get(timeout=0.2))
            except queue.Empty:
                pass
            now = time.monotonic()
            if now - last_snapshot >= _CHILD_SNAPSHOT_S:
                last_snapshot = now
                _snapshot_children()
            if deadline is not None and now > deadline and proc.poll() is None:
                timed_out = True
                kill_solver_tree(proc, known_children.values())
                break
        # After it exited (or was stopped): the readers end when nothing holds the output open any more.  The
        # bound is on them, not on the queue: a slow console still has lines to show of a closed output.
        _take_until(time.monotonic() + _READER_JOIN_S)
        if _reading():
            msg = (
                f"The output of {label} stayed open after it exited: a process it started is still running. "
                "FlexTool stopped it and stops reading the log there."
            )
            (logger or logging.getLogger(__name__)).warning(msg)
            kill_solver_tree(proc, _leftovers())
            _take_until(time.monotonic() + 2.0)
        # The rest of what was read, without a time limit (it is all on the queue).
        while True:
            try:
                _take(lines_q.get_nowait())
            except queue.Empty:
                break
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        finished = True
    finally:
        if not finished and proc is not None:
            # Interrupted (Ctrl-C) or failed here: never leave the solver running.
            kill_solver_tree(proc, _leftovers())
        if log_fh is not None:
            try:
                log_fh.close()
            except OSError:
                pass

    assert proc is not None
    return _SolverRun(
        returncode=None if timed_out else proc.returncode,
        stdout="".join(buffers["stdout"]),
        stderr="".join(buffers["stderr"]),
        lines=lines,
        timed_out=timed_out,
    )


def _solver_log_reference(run: _SolverRun, *, echoed: bool, log_path: Path | None) -> str:
    """The end of a failure message: where the solver's log is (shown above when it was echoed; else its last
    lines)."""
    where = f" and in {log_path}" if log_path is not None else ""
    if echoed:
        return f"Its log is above{where}." if run.lines else "It wrote no log."
    if not run.lines:
        return "It wrote no log."
    tail = "".join(run.lines[-_LOG_TAIL_LINES:])
    if not tail.endswith("\n"):
        tail += "\n"
    saved = f"\n(The whole log is in {log_path}.)" if log_path is not None else ""
    return f"The end of its log:\n{tail.rstrip(chr(10))}{saved}"


# ---------------------------------------------------------------------------
# Commercial-solver subprocess path (new)
# ---------------------------------------------------------------------------


def _solve_commercial_subprocess(
    problem: "Problem",
    solver_name: str,
    options: dict[str, Any] | None,
    *,
    solve_name: str,
    logger: logging.Logger | None,
    work_folder: Path | None,
    option_layers: Mapping[str, str] | None = None,
    run_options: "RunOptions | None" = None,
) -> "Solution":
    """Solve via a commercial solver's CLI binary.

    1. ``problem.write_mps(release=True, emit_names=False)`` produces the
       MPS via the cheap polars writer (peak ~2-3 GB on a 9.9 M-row LP),
       using GENERIC ``C0000001`` / ``R0000002`` names.  Free-format MPS
       is whitespace-delimited with no portable quoting, so real
       FlexTool entity names — which routinely contain spaces (e.g.
       ``Battery Farm``) — cannot go in the file without corrupting it.
       We keep the real names in memory instead and map back by index.
    2. Locate ``gurobi_cl`` / ``cplex`` / ``optimizer`` / ``copt_cmd``
       via :func:`_find_solver_binary`.
    3. Spawn the binary in the output folder with the per-solver argv +
       stdin script and bare file names (no path, so no console quoting
       rule matters); the stdin script is also written there as
       ``<solve>.script`` for a replay by hand.  After a
       ``Running <Solver> (<program>)`` line, the solver's log streams to
       ``sys.stdout`` as it writes it and is saved as ``<solve>.log``
       (:func:`_run_solver_process`); ``--solver-log-level silent`` hides
       it (no line, no echo) but it is still read and saved.  A failure
       message points to the log instead of repeating it.
    4. Parse the .sol with the per-solver parser; map its generic-named
       primal (and duals, for :data:`_DUAL_CAPABLE_SOLVERS`) back by
       *index* onto the real ``col_id`` / ``row_id`` names rebuilt from
       ``problem._vars`` (:func:`_col_names_from_vars`) and the pre-release
       ``_cstrs`` snapshot (:func:`_row_names_from_cstrs`).
    5. Wrap as a :class:`polar_high.Solution` backed by a
       :class:`_SolHighsShim` so the existing output writer paths Just
       Work — no parent-side ``highspy.Highs.readModel`` (which used to
       OOM on large LPs and hard-fail on entity names containing spaces).

    ``options`` is the resolved parameter set
    (``_solver_dispatch.resolve_commercial_options``: ``<solver>.opt`` <
    ``solver_mip_gap`` < ``solver_arguments`` < flags), written next to the
    MPS as the record of what was passed.  Each per-solver script builder
    turns it into the CLI's form (Gurobi:
    ``gurobi_cl <Name>=<value> ... ResultFile=<x>.json <mps>``;
    CPLEX/Xpress/COPT: inline ``set``/``setControl`` lines piped on stdin
    before the ``read``/``optimize`` pair).  The native time limit among
    them sets the watchdog (``2 x limit + 600 s``): the solver enforces the
    limit itself, the watchdog only catches a hung process.

    The parsed status (``Solution.shim_status``) names a solve stopped by a
    limit with a solution (``TIME_LIMIT``, ``NODE_LIMIT``, ``SOLUTION_LIMIT``,
    ...: Gurobi from its JSON result file, else its console; COPT / Xpress
    from the console; CPLEX from its solution file); ``Solution.shim_mip_gap``
    carries the gap the solver reported, when known, and
    ``Solution.shim_solver`` the solver.  The acceptance check decides what
    that means (``_acceptance.classify_acceptance``).
    """
    from polar_high import Solution

    from flextool import run_record
    from flextool.engine.solve._solver_dispatch import FlexToolUserError, local_solver_wrapper

    # This computer's solver wrapper (item 240 B2), checked before anything is written; again just before start.
    wrapper = local_solver_wrapper(solver_name)
    binary = _find_solver_binary(solver_name)
    if binary is None:
        raise RuntimeError(
            f"{solver_name!r} CLI binary "
            f"({_BINARY_NAMES.get(solver_name)!r}) was not found on $PATH "
            f"or in the conventional install directories. Install the "
            f"solver and ensure its 'bin' directory is on $PATH."
        )
    via = f" (started through the solver wrapper {wrapper.program})" if wrapper is not None else ""

    cleanup = work_folder is None
    if work_folder is not None:
        out_dir = Path(work_folder) / "solve_data" / "subprocess"
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(tempfile.mkdtemp(prefix=f"flextool_{solver_name}_"))

    from flextool.engine.solve._solver_dispatch import (
        commercial_time_limit,
        commercial_watchdog_seconds,
    )

    # The solver runs in ``out_dir`` and gets bare file names: a folder name with a space, or a Windows path's
    # backslashes, then needs no quoting or escaping rule of any solver's console (none of which FlexTool can
    # check here).  The name keeps letters, digits, ``_``, ``.`` and ``-`` only: one plain token everywhere.
    safe_name = re.sub(r"[^\w.\-]", "_", solve_name) or "solve"
    mps_path = out_dir / f"{safe_name}.mps"
    # Gurobi writes a JSON result file for a ``.json`` name: it carries the
    # status, gap and solution count whatever the console logging.
    sol_path = out_dir / (f"{safe_name}.json" if solver_name == "gurobi" else f"{safe_name}.sol")
    opt_path = out_dir / f"{safe_name}.opt"

    time_limit = commercial_time_limit(solver_name, dict(options or {}))
    watchdog = commercial_watchdog_seconds(time_limit)

    try:
        if logger is not None:
            logger.info(
                "subprocess[%s]: building LP for %r, writing MPS to %s",
                solver_name, solve_name, mps_path,
            )
        # Capture the real constraint names BEFORE releasing.  Only the
        # dual-returning parsers need them (Gurobi/COPT/Xpress ResultFiles
        # carry primal values only), and ``write_mps(release=True)`` drops
        # ``_cstrs``.  Real *column* names survive release via ``_vars`` and
        # are rebuilt after the solve.
        real_row_names: list[str] = (
            _row_names_from_cstrs(problem)
            if solver_name in _DUAL_CAPABLE_SOLVERS else []
        )
        # Emit GENERIC, whitespace-safe names (``C0000001`` / ``R0000002`` …)
        # rather than the real entity-bearing names.  Free-format MPS is
        # whitespace-delimited with no portable quoting, so a real name
        # containing a space — common in FlexTool entity names, e.g. a node
        # inside ``v_flow[Battery Farm,…]`` — would split mid-token and the
        # solver silently mis-parses the column, returning a WRONG answer
        # (verified: obj changes, primal unrecoverable).  We don't need real
        # names in the file: the solution is mapped back by *index* below and
        # the real names come from the in-memory Problem.  This makes the
        # commercial path whitespace-agnostic, exactly like the in-process
        # HiGHS path.
        # The MPS file carries no objective constant (``add_obj_constant``);
        # the solver's objective leaves it out and the Solution adds it back.
        obj_offset = float(getattr(problem, "_obj_offset", 0.0) or 0.0)
        # Whether the problem has an integer column, taken before the release: Xpress needs ``mipoptimize`` for
        # a MIP, and its parser judges a MIP by the log.
        from flextool.engine.solve._solver_dispatch import problem_is_mip

        is_mip = problem_is_mip(getattr(problem, "_vars", None))
        problem.write_mps(str(mps_path), release=True, emit_names=False)

        # The resolved parameters as (name, value) pairs: the script builder emits one argument or line per
        # pair, and ``<solve>.opt`` records them next to the MPS (not written when there are none).
        params = commercial_params(options)
        _write_commercial_opt_file(params, opt_path)
        if solver_name == "xpress" and is_mip:
            from flextool.engine.solve._solver_dispatch import note_xpress_mip_log_overrides

            note_xpress_mip_log_overrides(xpress_mip_log_overrides(params), option_layers)

        argv, stdin_text = _SCRIPTS[solver_name](
            binary, Path(mps_path.name), Path(sol_path.name), params, is_mip=is_mip,
        )
        if stdin_text is not None:
            # The command script piped to the console (CPLEX / Xpress / COPT), next to the MPS: replay it by hand
            # with ``cd <this folder> && <solver program> < <solve>.script``.
            (out_dir / f"{safe_name}.script").write_text(stdin_text, encoding="utf-8")

        if logger is not None:
            logger.info(
                "subprocess[%s]: spawning %s for %r",
                solver_name, binary, solve_name,
            )
        from flextool.run_options import RunOptions

        opts = run_options if run_options is not None else RunOptions.from_env()
        echo = opts.value("solver_log_level") != "silent"
        log_path = None if cleanup else out_dir / f"{safe_name}.log"
        display = _DISPLAY_NAMES.get(solver_name, solver_name)
        running = f"Running {display} ({binary})"
        if wrapper is not None:
            # The files may have changed since the run's start: check the wrapper again (cheap), then start the
            # solver's program behind it.  The line still starts with ``Running <Solver>`` (the window's greying).
            wrapper = local_solver_wrapper(solver_name)
            if wrapper is None:
                raise FlexToolUserError(
                    f"The solver wrapper of {display} was removed during the run (solve {solve_name!r}); start the "
                    "run again.")
            argv = [*wrapper.argv, *argv]
            running += f" through the solver wrapper {wrapper.shown()} (from {wrapper.source})"
            run_record.active().note_solver_wrapper(solver_name, wrapper.record())
        if echo:
            print(running, flush=True)
        elif logger is not None:
            logger.info("%s", running)
        # An earlier run's result in the persistent work folder must not be read as this solve's when the
        # solver writes none (CPLEX or COPT without a solution, a crash or a wrapper that exits 0).  Every
        # name a parser probes: Xpress appends ``.slx`` / ``.prt`` to the base name, or replaces its suffix.
        _remove_old_results([
            sol_path,
            Path(str(sol_path) + ".slx"), Path(str(sol_path) + ".prt"),
            sol_path.with_suffix(".slx"), sol_path.with_suffix(".prt"),
        ])
        run = _run_solver_process(
            argv, stdin_text=stdin_text, cwd=out_dir, watchdog=watchdog, echo=echo,
            log_path=log_path, logger=logger, label=f"{display} ({binary}){via}",
        )
        log_ref = _solver_log_reference(run, echoed=echo, log_path=log_path)
        if run.timed_out:
            from flextool.engine.solve._solver_dispatch._commercial_options import _WATCHDOG_FACTOR, _WATCHDOG_GRACE_S

            raise SolveOutcomeError(
                f"{solver_name!r}{via} did not stop at its own time limit of "
                f"{time_limit:g} s for solve {solve_name!r}: FlexTool stopped it "
                f"after {watchdog:g} s ({_WATCHDOG_FACTOR:g} x the limit + {_WATCHDOG_GRACE_S:g} s). {log_ref}"
            )

        stdout = run.stdout
        stderr = run.stderr
        if solver_name == "gurobi":
            _warn_unknown_gurobi_parameters(stdout + "\n" + stderr, option_layers, solve_name, logger)

        if run.returncode != 0:
            msg = (
                f"{solver_name!r} CLI for solve {solve_name!r}{via} exited with "
                f"returncode={run.returncode}. {log_ref}"
            )
            # MPS+sol preserved when work_folder was given; otherwise
            # the finally-block has already cleaned them up.
            if _looks_like_license_error(stdout, stderr):
                raise RuntimeError(f"LICENSE: {msg}")
            raise RuntimeError(msg)

        parsed = _PARSERS[solver_name](sol_path, stdout, is_mip=is_mip)
        status_str, objective, primal, dual = parsed.status, parsed.objective, parsed.primal, parsed.dual
        if primal is None:
            # A status the solver reported (infeasible, a limit) is the reason; the licence
            # check reads free log text, and a size-limited licence's banner (COPT: "No license
            # found. Starting COPT with size limitations") is not a failure.
            if status_str in _NO_SOLUTION_REASONS:
                raise SolveOutcomeError(
                    f"{solver_name!r} reports that solve {solve_name!r} "
                    f"{_NO_SOLUTION_REASONS[status_str]}; there is no solution "
                    f"to use. {log_ref}"
                )
            if _looks_like_license_error(stdout, stderr):
                raise RuntimeError(
                    f"{solver_name!r} CLI for solve {solve_name!r}{via} returned "
                    f"no usable solution and its output reports a licence error. {log_ref}"
                )
            raise RuntimeError(
                f"{solver_name!r} CLI{via} produced no solution file we could "
                f"parse at {sol_path} for solve {solve_name!r}. {log_ref}"
            )

        optimal = status_str == "OPTIMAL"

        # Real, ``col_id``-indexed column names come from the surviving
        # ``_vars`` (never from the MPS — which now carries only generic
        # names).  The ``.sol`` primal is keyed by those generic names, so
        # we map each value back by *index*: ``C0000001`` → ``col_id`` 0.
        # No real (possibly space-bearing) name is ever round-tripped
        # through the whitespace-delimited MPS/.sol.
        col_names = _col_names_from_vars(problem)
        n_cols = len(col_names)
        col_value = np.zeros(n_cols, dtype=np.float64)
        primal_dict = primal or {}
        mapped = 0
        unrecognised: list[str] = []
        for gname, val in primal_dict.items():
            cid = _generic_col_id(gname)
            if cid is None or not (0 <= cid < n_cols):
                unrecognised.append(gname)
                continue
            col_value[cid] = float(val)
            mapped += 1
        # Mapping such a file would put values on the wrong variables or leave columns at 0 (as the HiGHS path,
        # :func:`._highs_subprocess._parse_highs_sol`, the solve stops).
        if unrecognised:
            raise SubprocessSolutionMismatch(
                f"{solver_name!r} result file {sol_path} for solve {solve_name!r} names {len(unrecognised)} "
                f"column(s) the LP does not have (e.g. {unrecognised[0]!r}); the solution is not used. {log_ref}"
            )
        # A sparse result file (Gurobi JSON, Xpress SLX) lists only the non-zero values; the others list all.
        if mapped < n_cols and not _is_sparse_result(solver_name, sol_path):
            raise SubprocessSolutionMismatch(
                f"{solver_name!r} result file {sol_path} for solve {solve_name!r} has values for {mapped} of the "
                f"LP's {n_cols} columns; the solution is not used. {log_ref}"
            )

        # Duals: only the dual-capable parsers return a dict (Gurobi/COPT/
        # Xpress carry none).  Their ``.sol`` keys duals by the generic row
        # name (``R0000002`` → ``row_id`` 0); map onto the real constraint
        # names captured before release so downstream name-based dual
        # lookups keep working.
        row_names = real_row_names
        row_dual = np.zeros(len(row_names), dtype=np.float64)
        if dual and row_names:
            for gname, dv in dual.items():
                rid = _generic_row_id(gname)
                if rid is not None and 0 <= rid < len(row_names):
                    row_dual[rid] = float(dv)
        col_dual = np.zeros(n_cols, dtype=np.float64)

        # Wrap the parsed arrays in the same duck-typed shim the HiGHS
        # save-memory path uses.  Downstream writers consume
        # ``allVariableNames()`` / ``getSolution()`` / ``getLp().row_names_``
        # / ``passColName()`` identically to a live ``highspy.Highs`` — no
        # 33 GB sidecar ``readModel``, no MPS text round-trip.
        obj = objective if objective is not None else 0.0
        h = _SolHighsShim(
            col_names=col_names,
            row_names=row_names,
            col_value=col_value,
            col_dual=col_dual,
            row_dual=row_dual,
            objective=obj,
        )

        sol = Solution(
            optimal=optimal,
            obj=obj + obj_offset,
            col_value=col_value,
            row_dual=row_dual,
            col_dual=col_dual,
            col_names=col_names,
            row_names=row_names,
            vars=dict(problem._vars),
            highs=h,
        )
        _set_objective_constant(sol, obj_offset)
        # The status parsed from the solution file (OPTIMAL / INFEASIBLE /
        # UNBOUNDED / a limit / OTHER); the acceptance check records it
        # as the solve's model status (no HiGHS diagnostics exist here).
        # A primal is always there (a result without one is refused above).
        sol.shim_status = status_str
        sol.shim_primal_feasible = True
        sol.shim_solver = solver_name
        sol.shim_mip_gap = parsed.mip_gap
        return sol
    finally:
        if cleanup:
            # out_dir is a dedicated per-solve tempdir; remove it wholesale
            # so solver-written sidecars (Xpress' .slx/.prt, .hdr/.asc,
            # per-solver logs) don't leak or block an rmdir.
            shutil.rmtree(out_dir, ignore_errors=True)
