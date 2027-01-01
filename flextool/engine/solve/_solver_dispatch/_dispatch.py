""":func:`run_one_solve`, which sends a solve to in-process HiGHS or to
:func:`flextool.engine.solve._subprocess_solve.solve_via_subprocess`; :func:`problem_is_mip`; and the
licence probe (:func:`probe_solver_licenses`).

Part of :mod:`flextool.engine.solve._solver_dispatch` (see the package docstring)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping

from flextool.engine.input._solve_config import SolverConfig
from flextool.engine.solve._solver_dispatch._commercial_options import (
    CommercialOption,
    commercial_opt_file_layer,
    resolve_commercial_options,
    warn_highs_only_options,
)
from flextool.engine.solve._solver_dispatch._common import FlexToolSolveOutcomeError, FlexToolUserError

if TYPE_CHECKING:
    from polar_high import Problem

    from flextool._solver_config_source import SolverOptionFiles
    from flextool.run_options import RunOptions


def problem_is_mip(vars_map: Mapping[str, Any] | None) -> bool:
    """Whether a problem (its ``name -> Var`` map) has an integer column."""
    for var in (vars_map or {}).values():
        if getattr(var, "integer", False):
            frame = getattr(var, "frame", None)
            if frame is None or getattr(frame, "height", 1) > 0:
                return True
    return False


def integer_variables(sol: Any) -> frozenset[str]:
    """The names of the integer variables of the problem that *sol* solves: also where it is the solution of the LP with the integers fixed
    (``_orchestration._fixed_integers``), in which they are continuous."""
    flagged = (name for name, var in (getattr(sol, "_vars", None) or {}).items() if getattr(var, "integer", False))
    return frozenset(getattr(sol, "fixed_integers", None) or ()).union(flagged)


# ---------------------------------------------------------------------------
# Single-solve dispatch
# ---------------------------------------------------------------------------


def run_one_solve(
    problem: "Problem",
    solver_config: SolverConfig,
    logger: logging.Logger | None = None,
    *,
    save_memory: bool = False,
    solve_name: str | None = None,
    work_folder: "Path | None" = None,
    run_options: "RunOptions | None" = None,
    solver_config_dir: "Path | None" = None,
    commercial_options: "list[CommercialOption] | None" = None,
    solver_option_files: "SolverOptionFiles | None" = None,
    pre_run_check: "Callable[[dict, object], Mapping[str, object] | None] | None" = None,
    second_solve: "Callable[..., dict] | None" = None,
):
    """Dispatch *problem* to the chosen solver.

    The in-process HiGHS path is a direct call to
    ``problem.solve(keep_solver=True)``, which preserves streaming and the
    live ``Solution.highs``.  Both
    HiGHS paths (in-process and ``save_memory`` subprocess) solve with the
    options already stored on *problem* (``set_solver_options`` with the
    resolved set, then autoscale Layer 3); *solver_config* selects the
    solver only.

    The commercial path (gurobi / cplex / xpress / copt) routes through
    :func:`flextool.engine.solve._subprocess_solve.solve_via_subprocess`,
    which spawns the solver's CLI binary against an MPS written by
    ``Problem.write_mps``, streams its log and reads the result file back
    into a duck-typed ``_SolHighsShim`` handle.  Downstream consumers
    (``flex_data/_handoff.py``, ``_co2_accumulators.py``,
    ``process_outputs/read_parameters.py``) see a uniform
    :class:`polar_high.Solution` shape regardless of which solver ran.

    Parameters
    ----------
    problem
        The :class:`polar_high.Problem` to solve.
    solver_config
        Resolved per-solve configuration (defaults to HiGHS/direct when
        no ``solver_*`` parameter is authored on the solve).
    logger
        Optional logger (subprocess progress, option warnings).  Errors are
        raised as :class:`FlexToolUserError` and logged once by the caller
        (``cmd_run_flextool``), not here.
    save_memory
        When True on the HiGHS path, divert to
        :func:`flextool.engine.solve._subprocess_solve.solve_via_subprocess`:
        polar-high writes the LP to a temp MPS file via
        ``Problem.write_mps(release=True)`` (a direct polars→MPS writer
        that never builds a ``highspy.Highs`` instance, peaking at
        ~2-3 GB on the largest LPs vs ~45 GB for HiGHS' own
        ``writeModel``), then a ``flextool.cli.cmd_solve_mps``
        subprocess solves the MPS in a clean address space.  The
        parent reads the solution back via a read-only ``highspy.Highs``
        and wraps it as a ``polar_high.Solution`` identical in shape
        to the in-process return.  Trades file I/O for HiGHS' active-
        solve memory living outside the parent process.  Also disables
        warm-LP reuse for the cascade — the Problem is in ``_released``
        state after the write.  Silently ignored on the commercial path.
    solve_name
        Used by the subprocess path to name MPS/options/solution files.
        Defaults to ``"solve"`` when omitted.
    work_folder
        When provided, the subprocess path keeps its MPS/options/sol
        files under ``<work_folder>/solve_data/subprocess/`` for post-
        mortem inspection.  ``None`` uses a self-cleaning tempdir.
        Ignored on the in-process path.
    run_options
        The run's operator options, handed to the subprocess path (warm-start
        basis cache).  ``None`` reads the environment.
    solver_config_dir
        A folder whose ``<solver>.opt`` the commercial path reads, for a caller
        without *solver_option_files*.
    commercial_options
        The commercial parameters already resolved by the caller
        (:func:`resolve_commercial_options`, as the orchestrator does for its
        ``Solver args`` line); ``None`` resolves them here.
    solver_option_files
        The run's option files, read once at run start (``run_chain_from_db``);
        win over *solver_config_dir*.  With neither, the folder is resolved like
        a run without a database (:func:`commercial_opt_file_layer`).
    pre_run_check
        HiGHS only: polar-high's ``pre_run_check(ranges, highs)``, called with
        the ranges of the LP actually built right before the solver runs (the
        scaling guard's roll recheck).  In-process it is
        ``Problem.solve(pre_run_check=)``; with *save_memory* it runs in
        ``Problem.write_mps(pre_run_check=)`` (no solver instance, ``None``)
        and the options it returns go into the child's option file.  An
        exception from it propagates before any solver runs.  Ignored on the
        commercial path.
    second_solve
        With *save_memory* only, of a problem with integers: what the child needs
        to solve it once more with them fixed (:func:`solve_via_subprocess`).

    Returns
    -------
    polar_high.Solution
        The native polar-high Solution.  On the subprocess paths the
        contained ``highs`` is a :class:`_SolHighsShim` holding the parsed
        primal / duals (no ``highspy.Highs`` is built in the parent).

    Raises
    ------
    FlexToolUserError
        If the requested solver's Python wrapper is not installed, the
        license check fails, or the solver returns a model-level error.
    """
    if solver_config.name == "highs":
        # HiGHS: the Problem already holds the one resolved option set
        # (engine baseline < highs.opt < solve.solver_mip_gap <
        # solver_arguments < CLI flags, ``_resolve_effective_highs_options``)
        # plus the autoscale Layer-3 keys merged on top, so both branches
        # below use ``problem._solver_options`` and never re-derive a
        # partial set from ``solver_config``.
        if save_memory:
            # Subprocess path: write MPS via Problem.write_mps directly
            # from polars frames, spawn flextool.cli.cmd_solve_mps, read
            # solution back.  The options reach the subprocess through the
            # .opt file written by solve_via_subprocess (write_mps itself
            # runs no solver and takes no options).
            from flextool.engine.solve._subprocess_solve import (
                solve_via_subprocess,
            )
            effective_opts = dict(getattr(problem, "_solver_options", None) or {})
            return solve_via_subprocess(
                problem,
                "highs",
                effective_opts,
                solve_name=solve_name or "solve",
                logger=logger,
                work_folder=work_folder,
                run_options=run_options,
                pre_run_check=pre_run_check,
                second_solve=second_solve,
            )
        # Names reach HiGHS only when a HiGHS option writes a file with them.
        if pre_run_check is not None:
            return problem.solve(keep_solver=True, highs_names="auto", pre_run_check=pre_run_check)
        return problem.solve(keep_solver=True, highs_names="auto")

    # Commercial path.  Always subprocess: write MPS via the cheap
    # ``Problem.write_mps`` (polars→MPS, no LpView), spawn the solver's
    # CLI binary, parse the result file.  The in-process commercial-solver
    # dispatch was retired alongside the in-process cold-HiGHS path —
    # the goal is a single hard memory bound (~2-3 GB for write_mps on
    # the largest LPs) for every cold solve regardless of solver.
    #
    # The options are the one stack of :func:`resolve_commercial_options`
    # (``<solver>.opt`` < solver_mip_gap < solver_arguments < flags /
    # FLEXTOOL_SOLVER_*); the resolved time limit also sets the watchdog.
    from flextool.engine.solve._subprocess_solve import (
        _BINARY_NAMES,
        solve_via_subprocess,
    )
    if solver_config.name not in _BINARY_NAMES and solver_config.name != "highs":
        # Unknown solver name — fail clean before we try anything else.
        from polar_high.solvers import available_solvers
        msg = (
            f"Unknown solver {solver_config.name!r}.  Supported solvers: "
            f"highs, gurobi, cplex, xpress, copt.  Installed wrappers: "
            f"{available_solvers}."
        )
        raise FlexToolUserError(msg)
    if commercial_options is None:
        opt_text, opt_label, opt_untrusted = commercial_opt_file_layer(
            solver_config.name,
            solver_option_files=solver_option_files,
            solver_config_dir=solver_config_dir,
            run_options=run_options,
        )
        commercial_options = resolve_commercial_options(
            solver_config.name,
            opt_file=opt_label,
            opt_text=opt_text,
            opt_untrusted=opt_untrusted,
            solver_config=solver_config,
            run_options=run_options,
            solve_name=solve_name,
            logger=logger,
            is_mip=problem_is_mip(getattr(problem, "_vars", None)),
        )
    warn_highs_only_options(solver_config.name, run_options, logger)
    options = {o.name: o.value for o in commercial_options}
    option_layers = {o.name: o.layer for o in commercial_options}
    try:
        sol = solve_via_subprocess(
            problem,
            solver_config.name,
            options,
            solve_name=solve_name or "solve",
            logger=logger,
            work_folder=work_folder,
            run_options=run_options,
            option_layers=option_layers,
        )
        # The options the solve ran with: its feasibility tolerance and whether its barrier ran crossover decide
        # the noise floor of its values (output._solution_noise).
        sol.flextool_commercial_options = commercial_options
        return sol
    except RuntimeError as e:
        msg = str(e)
        from flextool.engine.solve._subprocess_solve import SolveOutcomeError

        if isinstance(e, SolveOutcomeError):
            raise FlexToolSolveOutcomeError(
                f"Solver {solver_config.name!r} failed for solve {solve_name or 'solve'!r}: {msg}"
            ) from e
        if msg.startswith("LICENSE: "):
            user_msg = (
                f"Solver {solver_config.name!r} subprocess failed a "
                f"license check.  Details: {msg[len('LICENSE: '):]}.  "
                f"See docs/solvers/{solver_config.name}.md#licensing "
                f"for help."
            )
            raise FlexToolUserError(user_msg) from e
        if "was not found on $PATH" in msg:
            user_msg = (
                f"Solver {solver_config.name!r} CLI binary is not "
                f"installed on this system.  {msg}  See "
                f"docs/solvers/{solver_config.name}.md for installation "
                f"instructions."
            )
            raise FlexToolUserError(user_msg) from e
        raise FlexToolUserError(
            f"Solver {solver_config.name!r} failed for solve {solve_name or 'solve'!r}: {msg}"
        ) from e


_LICENSE_PROBE_CACHE: dict[str, str] | None = None


def probe_solver_licenses() -> dict[str, str]:
    """Return ``{solver_name: status}`` for every solver in
    ``polar_high.solvers.available_solvers``.

    Status values:

    - ``"installed"`` — wrapper installed, license check passed (with
      either a free test license or a commercial one), trivial solve
      completed.  Neutral wording — does not imply the user holds a
      full commercial entitlement; a free trial license counts too.
    - ``"no-license"`` — wrapper installed but the solver refused on
      license grounds (commercial trial expired, no licence file, etc.).
    - ``"not-installed"`` — Python wrapper isn't on this system.
    - ``"probe-failed"`` — any other exception during the probe; the
      solver may or may not be functional on a real problem.

    The probe runs a 1-variable, 0-constraint LP through
    ``polar_high.solvers.solve(...)`` per solver.  Solver chatter on
    stdout is suppressed.  Result cached at module level so repeat
    cascade runs in the same Python process don't re-probe.

    Used by ``_orchestration.run_chain_from_db`` to print one INFO line
    per cascade, giving users a quick "is gurobi actually working on
    this machine" hint.
    """
    global _LICENSE_PROBE_CACHE
    if _LICENSE_PROBE_CACHE is not None:
        return _LICENSE_PROBE_CACHE
    import io
    import os
    from contextlib import redirect_stdout, redirect_stderr
    # Tests set FLEXTOOL_SKIP_SOLVER_PROBE=1 in conftest to avoid the
    # FICO Xpress Community LicenseWarning (and other startup chatter)
    # that the probe triggers via xpress.problem().  Skip silently and
    # cache an empty dict so callers' .items() iteration is a no-op.
    if os.environ.get("FLEXTOOL_SKIP_SOLVER_PROBE"):
        _LICENSE_PROBE_CACHE = {}
        return _LICENSE_PROBE_CACHE
    import polars as pl
    from polar_high import Problem
    from polar_high.solvers import (
        LicenseError,
        SolverError,
        SolverNotAvailableError,
        available_solvers,
    )
    from polar_high.solvers import solve as polar_solve

    statuses: dict[str, str] = {}
    # HiGHS / Xpress write probe chatter via C-level handles that
    # ``redirect_stdout`` alone can't catch.  Redirect the underlying
    # file descriptors for the duration of each probe so the startup
    # log stays clean.
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    try:
        for solver_name in available_solvers:
            try:
                p = Problem()
                df = pl.DataFrame({"i": [0]})
                v = p.add_var(
                    "x", dims=("i",), index=df, lower=0.0, upper=10.0,
                )
                p.set_objective(v.to_expr())
                os.dup2(devnull_fd, 1)
                os.dup2(devnull_fd, 2)
                # Some solver packages (gurobipy) log through Python
                # ``logging``, whose handlers hold their own stream objects:
                # mute logging too, or the chatter reaches the run log copy
                # (``flextool.run_record``) although the console is silent.
                _logging_disabled = logging.root.manager.disable
                logging.disable(logging.CRITICAL)
                try:
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        polar_solve(p, solver_name=solver_name)
                finally:
                    logging.disable(_logging_disabled)
                # The probe only confirms that a license file (free
                # test license or commercial) is *installed* — not that
                # the user holds a full commercial entitlement.  Use
                # the neutral "installed" wording to avoid overstating.
                statuses[solver_name] = "installed"
            except LicenseError:
                statuses[solver_name] = "no-license"
            except SolverNotAvailableError:
                statuses[solver_name] = "not-installed"
            except SolverError:
                statuses[solver_name] = "solver-error"
            except Exception:  # noqa: BLE001 — probe should never crash startup
                statuses[solver_name] = "probe-failed"
            finally:
                os.dup2(saved_stdout_fd, 1)
                os.dup2(saved_stderr_fd, 2)
    finally:
        os.close(devnull_fd)
        os.close(saved_stdout_fd)
        os.close(saved_stderr_fd)
    _LICENSE_PROBE_CACHE = statuses
    return statuses
