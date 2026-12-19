"""Subprocess solver driver — the only cold-solve path in FlexTool.

After the in-process cold-solve retirement, this module is the *single*
entry point for any solve that isn't going through the warm-active
HiGHS path:

* HiGHS with ``--save-memory`` (or with ``warm=False`` and the
  soft-promote rule fired in ``_orchestration._cascade``) — written via
  :meth:`polar_high.Problem.write_mps`, solved by
  :mod:`flextool.cli.cmd_solve_mps`.
* Non-HiGHS solvers (``gurobi`` / ``cplex`` / ``xpress`` / ``copt``) —
  written via the same :meth:`Problem.write_mps`, solved by the
  solver's CLI binary discovered on ``$PATH`` (with a small set of
  conventional install dirs as fallback).

The default HiGHS path in ``_orchestration._cascade`` (warm-active
:class:`polar_high.WarmProblem`) does **not** call this module.

**Non-HiGHS contract**: commercial solvers (Gurobi/CPLEX/Xpress/COPT)
*always* go through subprocess regardless of ``--save-memory``.  This
keeps every cold solve at the bound peak-memory footprint
:meth:`Problem.write_mps` was designed to deliver (~2-3 GB on a 9.9 M
row LP vs ~45 GB for HiGHS' own ``writeModel``).  The corollary: there
is no in-process Gurobi/CPLEX/Xpress/COPT dispatch in FlexTool at all.

The child process has a clean address space — none of FlexTool's
~7-11 GB of polars frames, no glibc fragmentation from upstream
preprocessing.  When it finishes, the parent reads the solution back:

* HiGHS path writes the MPS with GENERIC ``C…``/``R…`` names too and
  parses the subprocess-written .sol directly (:func:`_parse_highs_sol`):
  each primal / dual value goes to the col_id / row id its generic name
  encodes, every name and count is checked against the LP (a mismatch
  raises :class:`SubprocessSolutionMismatch`), and the real names come
  from the Problem (row names taken before the release, column names
  from the surviving ``_vars``).
* Commercial path writes the MPS with GENERIC ``C…``/``R…`` names
  (``emit_names=False``) so real entity names — which routinely contain
  spaces, illegal in whitespace-delimited free-format MPS — never
  corrupt the file.  It parses the solver-native .sol with the parsers
  imported from polar-high's ``_mps_fallback`` (copied verbatim so the
  parsers stay free of the ``LpView`` materialisation polar-high uses
  upstream of them), then maps the generic-named primal/dual back by
  *index* onto the real names rebuilt from the Problem's surviving
  ``_vars`` (:func:`_col_names_from_vars`) and pre-release ``_cstrs``
  (:func:`_row_names_from_cstrs`).

Neither path re-reads the MPS through :meth:`highspy.Highs.readModel`
in the parent: that used to spike tens of GB of RSS on large LPs, and
hard-failed on FlexTool's own free-format MPS whenever an entity name
contained a space.  Instead both wrap the parsed arrays in a
:class:`_SolHighsShim`, giving downstream output writers a uniform
``Solution.highs`` shape — they keep doing
``h.allVariableNames() + h.getSolution()`` regardless of which solver
produced the result.

Loses warm-LP reuse for the cascade — ``write_mps(release=True)``
puts the Problem in ``_released`` state and it can't be resolved.
Already documented on the ``--save-memory`` flag.

Modules
-------

* ``_common`` — what both paths share: the removal of an earlier run's result files, the real column / row names
  and the generic MPS names, :class:`SolveOutcomeError` / :class:`SubprocessSolutionMismatch`,
  :class:`_SolHighsShim` and the last check of a solver's command lines.
* ``_highs_subprocess`` — the HiGHS ``--save-memory`` path: warm-start A/B gate and cold probe, the child's
  option files, the ``.sol`` reader, :func:`resolve_basis_cache_dir` and :func:`_solve_highs_subprocess`.
* ``_commercial_scripts`` — the per-solver command line / stdin script (:data:`_SCRIPTS`) and the native
  ``.opt`` files.
* ``_commercial_results`` — the per-solver result parsers (:data:`_PARSERS`), licence-failure phrases and the
  reasons of a status without a solution.
* ``_commercial_subprocess`` — the solver binary lookup, the solver process with its live log and watchdog,
  and :func:`_solve_commercial_subprocess`.
* ``_entry`` — :func:`solve_via_subprocess`.

The package re-exports the public names and the private names that modules outside it import.  A test patches
a name on the submodule whose code reads it (``_find_solver_binary`` / ``_run_solver_process`` /
``_READER_JOIN_S`` on ``_commercial_subprocess``, ``_solve_commercial_subprocess`` on ``_entry``,
``_WARM_AB_MARGIN`` / ``_write_highs_option_files`` on ``_highs_subprocess``).
"""
from __future__ import annotations

from flextool.engine.solve._subprocess_solve._common import (
    SolveOutcomeError as SolveOutcomeError,
    SubprocessSolutionMismatch as SubprocessSolutionMismatch,
    _col_names_from_vars as _col_names_from_vars,
    _generic_col_id as _generic_col_id,
    _generic_row_id as _generic_row_id,
    _row_names_from_cstrs as _row_names_from_cstrs,
    _SolHighsShim as _SolHighsShim,
)
from flextool.engine.solve._subprocess_solve._highs_subprocess import (
    _describe_child_exit as _describe_child_exit,
    _highs_option_pairs as _highs_option_pairs,
    _highs_sol_status as _highs_sol_status,
    _parse_highs_sol as _parse_highs_sol,
    _read_highs_primal_feasible as _read_highs_primal_feasible,
    _run_cold_probe as _run_cold_probe,
    _solve_highs_subprocess as _solve_highs_subprocess,
    _write_highs_option_files as _write_highs_option_files,
    resolve_basis_cache_dir as resolve_basis_cache_dir,
)
from flextool.engine.solve._subprocess_solve._commercial_scripts import (
    _SCRIPTS as _SCRIPTS,
    _format_native_opt_value as _format_native_opt_value,
    _gurobi_script as _gurobi_script,
    _join_script as _join_script,
    _native_opt_lines as _native_opt_lines,
    _parse_native_opt_file as _parse_native_opt_file,
    _parse_native_opt_text as _parse_native_opt_text,
    _read_native_opt_text as _read_native_opt_text,
    _write_commercial_opt_file as _write_commercial_opt_file,
    _xpress_script as _xpress_script,
    commercial_params as commercial_params,
)
from flextool.engine.solve._subprocess_solve._commercial_results import (
    _NO_SOLUTION_REASONS as _NO_SOLUTION_REASONS,
    _ParsedSolution as _ParsedSolution,
    _cplex_status as _cplex_status,
    _looks_like_license_error as _looks_like_license_error,
    _parse_copt_sol as _parse_copt_sol,
    _parse_cplex_sol as _parse_cplex_sol,
    _parse_gurobi_json as _parse_gurobi_json,
    _parse_xpress_sol as _parse_xpress_sol,
)
from flextool.engine.solve._subprocess_solve._commercial_subprocess import (
    _BINARY_NAMES as _BINARY_NAMES,
    _DISPLAY_NAMES as _DISPLAY_NAMES,
    _SolverRun as _SolverRun,
    _find_solver_binary as _find_solver_binary,
    _run_solver_process as _run_solver_process,
    _solve_commercial_subprocess as _solve_commercial_subprocess,
)
from flextool.engine.solve._subprocess_solve._entry import solve_via_subprocess

__all__ = ["solve_via_subprocess"]
