""":func:`solve_via_subprocess`, the one entry point: objective-valued options mapped for the solver, then
the HiGHS or the commercial path.

Part of :mod:`flextool.engine.solve._subprocess_solve` (see the package docstring)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from flextool.engine.solve._subprocess_solve._commercial_scripts import _SCRIPTS
from flextool.engine.solve._subprocess_solve._commercial_subprocess import _solve_commercial_subprocess
from flextool.engine.solve._subprocess_solve._highs_subprocess import _solve_highs_subprocess

if TYPE_CHECKING:
    from polar_high import Problem, Solution

    from flextool.run_options import RunOptions


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def solve_via_subprocess(
    problem: "Problem",
    solver_name: str,
    options: dict[str, Any] | None,
    *,
    solve_name: str,
    logger: logging.Logger | None = None,
    work_folder: Path | None = None,
    run_options: "RunOptions | None" = None,
    option_layers: Mapping[str, str] | None = None,
    pre_run_check: Any = None,
    second_solve: Any = None,
) -> "Solution":
    """Solve *problem* via the appropriate CLI subprocess; return a Solution.

    Parameters
    ----------
    problem
        The :class:`polar_high.Problem` to solve.  Its LP source is
        written to MPS via :meth:`Problem.write_mps(release=True)`,
        leaving the Problem in ``_released`` state.
    solver_name
        ``"highs"`` for HiGHS (routes to ``flextool.cli.cmd_solve_mps``)
        or one of ``"gurobi"`` / ``"cplex"`` / ``"xpress"`` / ``"copt"``
        for the commercial CLIs.
    options
        Effective solver options, objective-valued ones (targets, bounds,
        cutoffs, absolute gaps) in unscaled currency: they are mapped to the
        solver's value for *problem* before any file is written
        (:func:`flextool.engine.solve._objective_options.translate_for_solver`).
        For HiGHS, written as a HiGHS ``.opt``
        file ingested by the subprocess.  For commercial solvers, the
        already-resolved parameter set (name -> value, final order; see
        ``_solver_dispatch.resolve_commercial_options``), written next to
        the MPS and fed to the CLI via the per-solver mechanism.  Its
        native time limit also sets the subprocess watchdog
        (``2 x limit + 600 s``).
    solve_name
        Used to name the MPS / .opt / .sol files.
    logger
        Optional :class:`logging.Logger`.
    work_folder
        When given, intermediate files live under
        ``<work_folder>/solve_data/subprocess/`` for post-mortem.
        ``None`` uses a self-cleaning temp dir.
    run_options
        The run's operator options; the HiGHS path reads ``warm_start`` and
        ``basis_cache_dir`` from them, the commercial path
        ``solver_log_level`` (``silent`` hides the solver's log).  ``None``
        reads the environment.
    option_layers
        Commercial solvers: parameter name -> the layer that set it (option
        file path, ``solver_arguments of solve X``, a flag), named in the
        warning about a parameter the solver does not know.
    pre_run_check
        HiGHS only: polar-high's ``pre_run_check``, run by
        :meth:`Problem.write_mps` on the LP before the file is written (a raise
        leaves no file and no child); the options it returns are added to the
        child's option file.
    second_solve
        HiGHS only, of a problem with integers: ``(variables, constraints) -> dict``, what the child
        needs to solve it once more with the integers fixed (:class:`~._highs_subprocess.SecondSolve`).

    Returns
    -------
    polar_high.Solution
        Carries a :class:`_SolHighsShim` bound to the parsed
        primal/dual arrays, and the recovered column/row names.
    """
    # Objective targets, bounds, cutoffs and absolute gaps are written in
    # unscaled currency; the solver reads them against the objective of the
    # MPS file (``scale_the_objective`` × the cost, without the objective
    # constant, and for HiGHS × ``2**(user_objective_scale + user_bound_scale)`` of these options).
    # Mapped here, once, before the option file is written; the child and the
    # CLIs apply the file as it is.
    if solver_name == "highs" or solver_name in _SCRIPTS:
        from flextool.engine.solve._objective_options import translate_for_solver

        options, _translated = translate_for_solver(
            problem, solver_name, "mps", options,
        )
    if solver_name == "highs":
        return _solve_highs_subprocess(
            problem, options, solve_name=solve_name, logger=logger,
            work_folder=work_folder, run_options=run_options,
            pre_run_check=pre_run_check, second_solve=second_solve,
        )
    if solver_name in _SCRIPTS:
        return _solve_commercial_subprocess(
            problem, solver_name, options, solve_name=solve_name,
            logger=logger, work_folder=work_folder, option_layers=option_layers,
            run_options=run_options,
        )
    raise ValueError(
        f"solve_via_subprocess: unknown solver_name={solver_name!r}; "
        f"expected 'highs' or one of {sorted(_SCRIPTS)}"
    )
