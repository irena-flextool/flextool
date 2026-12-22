"""What a run checks once before its first solve (the ``solver_arguments`` of its solves, this computer's solver
wrappers, ``solver_precommand``, which is never run), the screen of an option file that gets the input
database's rules, and :func:`reset_run_warnings`, which forgets the once-per-run warnings.

Part of :mod:`flextool.engine.solve._solver_dispatch` (see the package docstring)."""
from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping

from flextool._solver_option_rules import _is_number, cplex_set_word_problem, native_opt_lines
from flextool._solver_option_rules import highs_opt_lines as _highs_opt_lines
from flextool.engine.solve import _solver_catalogue
from flextool.engine.solve._solver_catalogue import commercial_option_key
from flextool.engine.solve._solver_dispatch._commercial_options import (
    _FLEXTOOL_OWN_OPTIONS,
    _warned_dropped_options,
    _warned_highs_only,
    _warned_thread_overrides,
    _warned_xpress_mip_log,
)
from flextool.engine.solve._solver_dispatch._common import FlexToolUserError
from flextool.engine.solve._solver_dispatch._highs_option_values import _HIGHS_OPT_IGNORED_KEYS
from flextool.engine.solve._solver_dispatch._option_checks import (
    _short,
    _warned_flextool3_options,
    _warned_unlisted_allowed,
    _warned_unlisted_trusted,
    check_database_solver_option,
    drop_flextool3_highs_option,
    is_path_option,
    is_plain_file_name,
    is_server_option,
    validate_solver_option,
)


#: Ends the refusals :func:`untrusted_option_file_problems` collects, so the reason can be cut out of the message.
_SCREEN_END = "\x1f"


def screen_solver_option_file(solver: str, text: str) -> list[str]:
    """The lines of *solver*'s option file *text* that a file sent to someone else must not carry unseen.

    The input database's rules for a path or a server (:func:`is_server_option`, :func:`is_path_option` with
    :func:`is_plain_file_name`, read from FlexTool's list of the solver's parameters as a run reads them): an
    option that connects the solver to another computer, or one that names a file or folder by more than a plain
    file name; and a CPLEX name that starts with the word ``set``
    (:func:`flextool._solver_option_rules.cplex_set_word_problem`), which a run refuses.  One message per such
    line, ``line N: <name> <value> ...`` (a server option's value shown as ``<hidden>``); an empty list when the
    file is clean.  A project export leaves a file with a message out of the package
    (``flextool.project_package.screen_export_solver_config``)."""
    highs = solver == "highs"
    problems: list[str] = []
    for lineno, name, value in (_highs_opt_lines(text) if highs else native_opt_lines(text)):
        shown = f"{name} = {value}" if highs else f"{name} {value}"
        if is_server_option(solver, name):
            # The value can be a licence key or a password: the message names the option, never its value.
            shown = f"{name} = <hidden>" if highs else f"{name} <hidden>"
            problems.append(f"line {lineno}: {shown} connects the solver to another computer (a server, cloud or "
                            "licence service) or carries its credentials")
        elif value and is_path_option(solver, name) and not _is_number(value) and not is_plain_file_name(value):
            problems.append(f"line {lineno}: {shown} names a file or folder outside the solve's work folder")
        elif (reason := cplex_set_word_problem(solver, name)) is not None:
            problems.append(f"line {lineno}: {shown} {reason}")
    return problems


def untrusted_option_file_problems(solver: str, text: str) -> list[str]:
    """The lines of *solver*'s option file *text* that a run refuses while the file gets the input database's
    rules (item 240 B3: a folder this computer did not set up, such as an imported project's ``solver_config/``):
    the same checks as such a run (:func:`validate_solver_option`, then :func:`check_database_solver_option` on
    each line; a line FlexTool drops anyway, :data:`_HIGHS_OPT_IGNORED_KEYS` / :data:`_FLEXTOOL_OWN_OPTIONS`, is
    skipped), with this computer's switch for unlisted names.  One message per refused line, ``line N: <name>
    <value>: <why>``; a server option's value is shown as ``<hidden>`` (it can be a licence key or a password).
    Project import and the first open of an imported project hold back a file with a message
    (``flextool.project_package.settle_shipped_solver_config``), so the import and the run follow one rule."""
    highs = solver == "highs"
    own = _FLEXTOOL_OWN_OPTIONS.get(solver, frozenset())
    problems: list[str] = []
    for lineno, name, value in (_highs_opt_lines(text) if highs else native_opt_lines(text)):
        if (name in _HIGHS_OPT_IGNORED_KEYS) if highs else (commercial_option_key(solver, name) in own):
            continue
        where = f"line {lineno}"
        try:
            validate_solver_option(solver, name, value, where)
            check_database_solver_option(solver, name, value, where, untrusted=_SCREEN_END)
        except FlexToolUserError as exc:
            message = str(exc)
            reason = message.split(f" from {where}: ", 1)[-1]
            # validate_solver_option ends with the general naming rule; a database refusal with the marker.
            reason = reason.split(" A solver option name is ", 1)[0].split(_SCREEN_END, 1)[0].strip()
            shown_value = "<hidden>" if is_server_option(solver, name) else value
            shown = f"{name} = {shown_value}" if highs else f"{name} {shown_value}"
            problems.append(f"line {lineno}: {shown.strip()}: {reason.rstrip('.')}")
    return problems


def check_run_solver_options(
        solver_settings: Any, logger: logging.Logger | None = None, *,
        solves: "Iterable[str] | None" = None, shown_as: Mapping[str, str] | None = None) -> None:
    """Check the ``solver_arguments`` of the run's solves under the solver each uses, before the run's first solve
    (item 240 B1), so that a refused option stops the run in seconds, not after hours of earlier solves.

    *solver_settings* is :class:`flextool.engine.input._solve_config.SolverSettings` (``solvers``: solve ->
    solver, HiGHS when absent; ``arguments``: solve -> the database map).  *solves*: the solves the run runs
    (:meth:`~flextool.engine.input._solve_config.SolveConfig.solves_in_run`); ``None`` checks every solve of
    *solver_settings*.  A solve the model does not run is not checked: its options never reach a solver, so they
    must not stop the run (review b1 F7).  *shown_as*: the database solve a solve was made from (a 2-D period
    map's ``<solve>_<period>``), named in the message and checked once.  The same checks as each solve's own
    (:func:`resolve_commercial_options`, :func:`_resolve_effective_highs_options`), which stay for rolls,
    duplicated solves and direct callers."""
    from flextool.engine.solve._subprocess_solve import _format_native_opt_value

    solvers = getattr(solver_settings, "solvers", None) or {}
    all_arguments = getattr(solver_settings, "arguments", None) or {}
    names = list(all_arguments) if solves is None else [s for s in dict.fromkeys(solves) if s in all_arguments]
    checked: set[str] = set()
    for solve in names:
        arguments = all_arguments[solve]
        solver = solvers.get(solve) or "highs"
        if solver not in _solver_catalogue.SOLVERS:
            continue
        shown = (shown_as or {}).get(solve, solve)
        if shown in checked:
            continue
        checked.add(shown)
        where = f"solver_arguments of solve {shown}"
        for name, value in (arguments or {}).items():
            if value is None or drop_flextool3_highs_option(solver, name, value, where, logger):
                continue
            text = value if solver == "highs" else _format_native_opt_value(value)
            validate_solver_option(solver, name, text, where)
            check_database_solver_option(solver, name, text, where)


_warned_precommands: set[str] = set()


def reset_run_warnings() -> None:
    """Forget the once-per-run option warnings; ``run_chain_from_db`` calls it at the start of every run, so a
    second run in the same process (GUI, tests) warns again."""
    _warned_dropped_options.clear()
    _warned_highs_only.clear()
    _warned_precommands.clear()
    _warned_unlisted_allowed.clear()
    _warned_unlisted_trusted.clear()
    _warned_flextool3_options.clear()
    _warned_thread_overrides.clear()
    _warned_xpress_mip_log.clear()


def local_solver_wrapper(solver: str):
    """This computer's wrapper of the commercial *solver*
    (:func:`flextool._local_solver_settings.solver_wrapper`: ``FLEXTOOL_SOLVER_WRAPPER_<SOLVER>``, else
    ``solver_settings.json``), checked, or ``None``; a wrapper that cannot be used is a :class:`FlexToolUserError`
    naming where it was set (item 240 B2).  HiGHS has none: it runs inside FlexTool."""
    from flextool._local_solver_settings import WRAPPER_SOLVERS, LocalSolverSettingsError, solver_wrapper

    if solver not in WRAPPER_SOLVERS:
        return None
    try:
        return solver_wrapper(solver)
    except LocalSolverSettingsError as exc:
        raise FlexToolUserError(f"{exc} No solve was started.") from exc


def check_run_solver_settings(solve_cfg: Any, logger: logging.Logger | None = None) -> None:
    """The checks of a run's solver settings before anything else of the run, on its ``SolveConfig`` (item 236 A3,
    item 240 B1 / B2): a warning for each ``solver_precommand`` (never run), the ``solver_arguments`` of every
    solve the run runs under its solver (a solve the model does not run is not checked: its options never reach a
    solver), and this computer's wrapper of every commercial solver the run uses."""
    warn_solver_precommands(solve_cfg.solver_settings.precommand, logger)
    run_solves = solve_cfg.solves_in_run()
    check_run_solver_options(solve_cfg.solver_settings, logger, solves=run_solves,
                             shown_as=solve_cfg.database_solve_names())
    check_run_solver_wrappers(solve_cfg.solver_settings, solves=run_solves)


def check_run_solver_wrappers(solver_settings: Any, *, solves: "Iterable[str] | None" = None) -> None:
    """Check this computer's wrapper of every commercial solver the run's solves use, before the first solve, so
    an unusable wrapper stops the run before any model is written (item 240 B2).  *solves*: the solves the run
    runs (``None``: every solve of *solver_settings*), as in :func:`check_run_solver_options`."""
    solvers = getattr(solver_settings, "solvers", None) or {}
    used = solvers if solves is None else {s: solvers[s] for s in solves if s in solvers}
    for solver in sorted({name for name in used.values() if name}):
        local_solver_wrapper(solver)


def warn_solver_precommands(precommands: Mapping[str, Any] | None, logger: logging.Logger | None = None) -> None:
    """One warning per run for each solve whose ``solver_precommand`` has a value: it is not run (item 236 A3).

    *precommands* is ``SolverSettings.precommand`` (solve name -> the database value, as read; rolls and
    duplicated solves do not copy it).  A command stored in a database is never run: a database from someone
    else could otherwise run any program on this computer.  Nothing here starts a process.
    """
    for solve, value in (precommands or {}).items():
        text = "" if value is None else str(value).strip()
        if not text or solve in _warned_precommands:
            continue
        _warned_precommands.add(solve)
        (logger or logging.getLogger(__name__)).warning(
            "solver_precommand of solve %s (%s) is not run: FlexTool does not run commands stored in a database, "
            "for safety (a database from someone else could otherwise run any program on this computer). To hold "
            "a floating licence, use your solver's own licence server setup, or set the program as a solver "
            "wrapper on this computer instead: FlexTool window Solver options, On this computer, or "
            "FLEXTOOL_SOLVER_WRAPPER_<SOLVER> (see 'Running a solver through a wrapper' in docs/solvers/index.md).",
            solve, _short(text),
        )
