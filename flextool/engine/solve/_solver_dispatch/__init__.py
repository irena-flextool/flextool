"""Multi-solver dispatch helpers (Phases 2 + 3 of the FlexTool multi-solver port).

This module owns:

* :func:`resolve_commercial_options` — the parameters a commercial solve
  passes to its solver: the option file, the solve's ``solver_mip_gap`` and
  ``solver_arguments`` and the operator flags, under native names.
* :func:`run_one_solve` — dispatch a single :class:`polar_high.Problem`
  to either ``Problem.solve()`` (in-process HiGHS, default — preserves
  streaming + ``Solution.highs``) or
  :func:`flextool.engine.solve._subprocess_solve.solve_via_subprocess`
  (every cold path — HiGHS via ``cmd_solve_mps`` and commercial solvers
  via their CLI binaries; both return real ``polar_high.Solution``
  objects with the HiGHS instance read back from the MPS).
* :class:`FlexToolUserError` — surface user-facing errors from the
  commercial path with actionable hints.

See ``specs/flextool-multi-solver-handoff.md`` Step 3 for the design
rationale and the canonical _PARAM_MAP table.

Modules
-------

* ``_common`` — :class:`FlexToolUserError`, :class:`FlexToolSolveOutcomeError` and :data:`_PARAM_MAP`.
* ``_option_checks`` — :func:`validate_solver_option`, the input database's limits
  (:func:`check_database_solver_option`, :func:`is_path_option`, :func:`is_server_option`,
  :func:`solver_workspace`), FlexTool 3 HiGHS settings on a commercial solve and the warning about an unlisted
  name from the run's own files.
* ``_highs_option_values`` — :func:`_resolve_effective_highs_options` with the ``highs.opt`` reader, the dropped
  solution-file options and :func:`typed_highs_option_value`.
* ``_commercial_options`` — :class:`CommercialOption`, :func:`resolve_commercial_options`, the option-file layer,
  the time limit and the watchdog, and the once-per-run notes and warnings of a commercial solve.
* ``_run_checks`` — the checks of a run before its first solve (:func:`check_run_solver_options`,
  :func:`check_run_solver_wrappers`, :func:`warn_solver_precommands`), :func:`untrusted_option_file_problems`
  and :func:`reset_run_warnings`.
* ``_dispatch`` — :func:`run_one_solve`, :func:`problem_is_mip`, :func:`integer_variables` and :func:`probe_solver_licenses`.

The package re-exports the public names and the private names that modules outside it import.  A name a test
patches is patched on the submodule whose code reads it (``_WATCHDOG_GRACE_S`` and ``_warned_thread_overrides`` on
``_commercial_options``, ``_warned_ignored_highs_opt_keys`` on ``_highs_option_values``); ``run_one_solve`` on the
package (``_cascade`` imports it from there).  The once-per-run warning sets and the flags a function rebinds
(``_warned_ignored_highs_opt_keys``, ``_LICENSE_PROBE_CACHE``) are not re-exported.
"""
from __future__ import annotations

from flextool.engine.solve._solver_catalogue import commercial_option_key
from flextool.engine.solve._solver_dispatch._common import (
    _PARAM_MAP,
    FlexToolSolveOutcomeError as FlexToolSolveOutcomeError,
    FlexToolUserError,
)
from flextool.engine.solve._solver_dispatch._option_checks import (
    _CPLEX_SWITCH_WORDS as _CPLEX_SWITCH_WORDS,
    _CPLEX_TEXT_PARAMETERS as _CPLEX_TEXT_PARAMETERS,
    _FLEXTOOL3_HIGHS_OPTIONS as _FLEXTOOL3_HIGHS_OPTIONS,
    _HIGHS_FILE_NAME_OPTIONS as _HIGHS_FILE_NAME_OPTIONS,
    _PATH_OPTIONS as _PATH_OPTIONS,
    _SERVER_OPTION_PREFIXES as _SERVER_OPTION_PREFIXES,
    _SERVER_OPTIONS as _SERVER_OPTIONS,
    _cplex_value_is_a_name_word as _cplex_value_is_a_name_word,
    _option_key as _option_key,
    check_database_solver_option,
    drop_flextool3_highs_option,
    is_path_option,
    is_server_option,
    solver_workspace,
    validate_solver_option as validate_solver_option,
    warn_unlisted_trusted_option,
)
from flextool.engine.solve._solver_dispatch._highs_option_values import (
    _highs_opt_lines as _highs_opt_lines,
    _parse_highs_opt_file,
    _parse_highs_opt_text as _parse_highs_opt_text,
    _resolve_effective_highs_options,
)
from flextool.engine.solve._solver_dispatch._commercial_options import (
    TOOLBOX_THREADS_LAYER as TOOLBOX_THREADS_LAYER,
    CommercialOption,
    _note_thread_override as _note_thread_override,
    _operator_native_overrides as _operator_native_overrides,
    commercial_opt_file_layer as commercial_opt_file_layer,
    commercial_time_limit,
    commercial_watchdog_seconds,
    note_xpress_mip_log_overrides as note_xpress_mip_log_overrides,
    resolve_commercial_options,
    warn_highs_only_options as warn_highs_only_options,
)
from flextool.engine.solve._solver_dispatch._run_checks import (
    check_run_solver_options,
    check_run_solver_settings as check_run_solver_settings,
    check_run_solver_wrappers as check_run_solver_wrappers,
    local_solver_wrapper as local_solver_wrapper,
    reset_run_warnings as reset_run_warnings,
    screen_solver_option_file,
    untrusted_option_file_problems,
    warn_solver_precommands as warn_solver_precommands,
)
from flextool.engine.solve._solver_dispatch._dispatch import (
    probe_solver_licenses,
    integer_variables,
    problem_is_mip,
    run_one_solve,
)

__all__ = [
    "_PARAM_MAP",
    "CommercialOption",
    "FlexToolUserError",
    "commercial_option_key",
    "commercial_time_limit",
    "commercial_watchdog_seconds",
    "integer_variables",
    "problem_is_mip",
    "resolve_commercial_options",
    "_parse_highs_opt_file",
    "_resolve_effective_highs_options",
    "check_database_solver_option",
    "screen_solver_option_file",
    "untrusted_option_file_problems",
    "check_run_solver_options",
    "drop_flextool3_highs_option",
    "is_path_option",
    "is_server_option",
    "probe_solver_licenses",
    "solver_workspace",
    "run_one_solve",
    "warn_unlisted_trusted_option",
]
