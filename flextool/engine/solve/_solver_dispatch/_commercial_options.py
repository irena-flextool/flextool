"""The parameters of a commercial solve (:func:`resolve_commercial_options`: option file < ``solver_mip_gap`` <
``solver_arguments`` < the operator layer), the lines printed when the run's thread budget or a MIP's Xpress
log controls replace a value, the option-file layer, the time limit and the watchdog, and the warning about
HiGHS-only flags on a commercial solve.

Part of :mod:`flextool.engine.solve._solver_dispatch` (see the package docstring)."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple, Sequence

from flextool.engine.input._solve_config import SolverConfig
from flextool.engine.solve._solver_catalogue import commercial_option_key
from flextool.engine.solve._solver_dispatch._common import _PARAM_MAP
from flextool.engine.solve._solver_dispatch._option_checks import (
    _as_number,
    _declared_option_type,
    _not_whole_number,
    _short,
    check_database_solver_option,
    drop_flextool3_highs_option,
    validate_solver_option,
    warn_unlisted_trusted_option,
)

if TYPE_CHECKING:
    from flextool._solver_config_source import SolverOptionFiles
    from flextool.run_options import RunOptions


def _refuse_fractional_integer_option(solver: str, option: "CommercialOption") -> None:
    """Refuse a commercial option whose value is a number that is not whole where *solver*'s list says the
    parameter is an integer (a whole number written ``3.0`` is already passed as ``3`` by
    :func:`flextool.engine.solve._subprocess_solve._format_native_opt_value`)."""
    if _declared_option_type(solver, option.name) != "int":
        return
    number = _as_number(option.value)
    if isinstance(number, float) and not (math.isfinite(number) and number.is_integer()):
        raise _not_whole_number(solver, option.name, option.value, option.layer)


# ---------------------------------------------------------------------------
# Commercial option stack (item 230)
# ---------------------------------------------------------------------------
#
# One stack for every solver, lowest -> highest:
#   1. ``<solver>.opt`` (the run's solver-config folder);
#   2. the solve's ``solver_mip_gap`` (translated through :data:`_PARAM_MAP`);
#   3. the solve's ``solver_arguments`` (raw native names);
#   4. the operator layer: ``--solver-time-limit`` / ``--solver-mip-gap``, else
#      ``FLEXTOOL_SOLVER_TIME_LIMIT`` / ``FLEXTOOL_SOLVER_MIP_GAP``, and the thread
#      budget (``--threads`` / ``FLEXTOOL_THREADS``; item 232): it replaces the
#      solver's thread count, also a value meaning all cores, with one printed
#      line per run (:func:`_note_thread_override`).
# Names are compared as the solver reads them (:func:`commercial_option_key`:
# without case; CPLEX ``.`` read as a space; Gurobi without ``_``; Xpress
# without an ``XPRS_`` prefix), so ``MIPGap`` in the file and ``mip_gap`` in
# solver_arguments are one parameter: one line, at the position of its first appearance, with the
# highest layer's value and spelling (CPLEX: always the interactive spelling,
# since the dotted one is not a ``set`` command).

#: FlexTool's own result-file parameter, compared as :func:`commercial_option_key`: FlexTool adds it to the
#: solver's command (Gurobi ``ResultFile=`` in ``_gurobi_script``) and reads the solution from that file, so
#: it is dropped from every layer with one warning.  The other solvers get their result file through a
#: ``write`` command of their script, not an option.
_FLEXTOOL_OWN_OPTIONS: dict[str, frozenset[str]] = {
    "gurobi": frozenset({"resultfile"}),
}

#: Flags / environment variables that only HiGHS reads.  Given on a run whose
#: solve goes to a commercial solver, they are named once in a warning.
_HIGHS_ONLY_OPTIONS = (
    "highs_threads", "presolve", "user_bound_scale",
    "highs_time_limit", "highs_mip_gap",
)

#: Commercial watchdog: the solver enforces its own time limit; FlexTool's
#: subprocess timeout only guards a hung process.  Reading a large MPS before
#: the limit starts and writing the result file after it can take minutes,
#: hence the generous grace (``2 x limit + 600 s``).
_WATCHDOG_FACTOR = 2.0
_WATCHDOG_GRACE_S = 600.0

#: Warnings given once per run (cleared by :func:`reset_run_warnings` at the start of each run).
_warned_dropped_options: set[tuple[str, str, str]] = set()
_warned_highs_only: set[tuple[str, ...]] = set()


_warned_thread_overrides: set[tuple[str, str, str]] = set()
#: (control, value) pairs of an Xpress MIP log control already reported as set back to 1 in this run.
_warned_xpress_mip_log: set[tuple[str, str]] = set()


class CommercialOption(NamedTuple):
    """One parameter passed to a commercial solver: native name, value text and the layer that set it."""

    name: str
    value: str
    layer: str


def _native_value(solver: str, knob: str, value: object, *, is_mip: bool = False) -> str:
    """Text of a convenience-knob value for *solver*: Xpress ``MAXTIME`` is an
    integer control, so a time limit is rounded up to whole seconds.  On a MIP
    (*is_mip*) it is then negated: a positive ``MAXTIME`` stops a MIP only once it
    has an integer solution, a negative one is a hard limit of its absolute value
    (:func:`commercial_time_limit`), and FlexTool's time limit is a hard limit.
    ``-ceil(t)``, not ``ceil(-t)``: 59.5 s gives ``-60``, never ``-59``."""
    from flextool.engine.solve._subprocess_solve import _format_native_opt_value

    if solver == "xpress" and knob == "time_limit":
        seconds = int(math.ceil(float(value)))
        return str(-seconds if is_mip else seconds)
    return _format_native_opt_value(value)


def _operator_native_overrides(
    solver: str, run_options: "RunOptions | None", *, is_mip: bool = False,
) -> list[CommercialOption]:
    """The operator layer of a commercial solve: the time limit and the MIP gap
    given by flag or by ``FLEXTOOL_SOLVER_*``, and the run's thread budget, under
    *solver*'s native names.

    threads: the run's budget (``--threads`` / ``FLEXTOOL_THREADS``, else a Spine
    Toolbox run's default of 1: :func:`flextool._thread_budget.solver_budget`)
    replaces the solver's thread count; without them the option file and
    ``solver_arguments`` keep it (as for HiGHS).  *is_mip*: an Xpress time limit becomes a hard
    ``MAXTIME -<limit>`` (:func:`_native_value`).  The HiGHS-only ``FLEXTOOL_HIGHS_TIME_LIMIT`` /
    ``FLEXTOOL_HIGHS_MIP_GAP`` / ``--highs-threads`` do not apply.  A registry
    default (and an unset budget, which is the available cores) adds nothing.
    """
    from flextool._thread_budget import solver_budget
    from flextool.run_options import OPTIONS, RunOptions

    opts = run_options if run_options is not None else RunOptions.from_env()
    names = _PARAM_MAP[solver]
    out: list[CommercialOption] = []
    for knob, key in (
        ("time_limit", "solver_time_limit"), ("mip_gap", "solver_mip_gap"), ("threads", "threads"),
    ):
        resolved = opts.resolved.get(key)
        if resolved is None or resolved.source not in ("cli", "env") or resolved.value is None:
            budget = solver_budget(opts) if knob == "threads" else None
            if budget is not None and budget[1] == "toolbox":
                out.append(CommercialOption(names[knob], _native_value(solver, knob, budget[0], is_mip=is_mip),
                                            TOOLBOX_THREADS_LAYER))
            continue
        spec = OPTIONS[key]
        layer = f"flag {spec.flag}" if resolved.source == "cli" else f"environment variable {spec.env}"
        out.append(CommercialOption(names[knob], _native_value(solver, knob, resolved.value, is_mip=is_mip), layer))
    return out


def resolve_commercial_options(
    solver: str,
    *,
    opt_file: Path | str | None,
    solver_config: SolverConfig | None,
    run_options: "RunOptions | None",
    solve_name: str | None = None,
    logger: logging.Logger | None = None,
    opt_text: str | None = None,
    opt_untrusted: str | None = None,
    is_mip: bool = False,
) -> list[CommercialOption]:
    """The parameters a commercial solve passes to *solver*, in final order.

    Layers (lowest -> highest): *opt_file* < the solve's ``solver_mip_gap`` <
    its ``solver_arguments`` < the operator layer
    (:func:`_operator_native_overrides`).  See the block comment above for the
    merge rule.  *opt_text* is the option file's text as the run read it at its
    start; when given, *opt_file* only names the file in messages (else the file
    is read).  Trust follows the source: the solve's ``solver_mip_gap`` and
    ``solver_arguments`` come from the input database and are also checked by
    :func:`check_database_solver_option` (only names in FlexTool's list of the
    solver's parameters; a path option takes only a plain file name, which lands
    in the solve's work folder; no server options); the option file and the flags
    may hold both, and an option-file name that is not in the list is warned
    about once per run and passed (:func:`warn_unlisted_trusted_option`).  A
    FlexTool 3 HiGHS setting in ``solver_arguments`` is left out with one warning
    (:func:`drop_flextool3_highs_option`).  Every layer passes
    :func:`validate_solver_option`.  FlexTool's own result-file parameter
    (:data:`_FLEXTOOL_OWN_OPTIONS`) is dropped from every layer with one warning
    per run for each name and kind of layer.  *opt_untrusted* (``None``: the
    option file is trusted) says why the option file gets the database's rules
    instead (item 240 B3, a folder found outside a workspace this computer set
    up): each of its lines is then checked like ``solver_arguments``.  *is_mip*
    (the problem has an integer column): FlexTool's own Xpress time limit (the
    time-limit flag or its environment variable) is passed as a hard
    ``MAXTIME -<limit>`` (:func:`_native_value`); a ``MAXTIME`` written in the
    option file or ``solver_arguments`` is passed as written.
    """
    from flextool.engine.solve._subprocess_solve import (
        _format_native_opt_value,
        _native_opt_lines,
        _parse_native_opt_text,
        _read_native_opt_text,
    )

    of_solve = f" of solve {solve_name}" if solve_name else ""
    own = _FLEXTOOL_OWN_OPTIONS.get(solver, frozenset())
    entries: list[CommercialOption] = []
    if opt_text is None and opt_file is not None:
        opt_text = _read_native_opt_text(Path(opt_file))
    file_options: dict[str, str] = {}
    file_label = str(opt_file) if opt_file is not None else f"{solver}.opt"
    if opt_text is not None:
        for lineno, name, value in _native_opt_lines(opt_text):
            if commercial_option_key(solver, name) not in own:  # dropped below, never passed on
                where = f"{file_label}, line {lineno}"
                validate_solver_option(solver, name, value, where)
                if opt_untrusted is None:
                    warn_unlisted_trusted_option(solver, name, where, logger)
                else:
                    check_database_solver_option(solver, name, value, where, untrusted=opt_untrusted)
        file_options = _parse_native_opt_text(opt_text)
    entries += [CommercialOption(k, v, file_label) for k, v in file_options.items()]
    n_file_entries = len(entries)
    if solver_config is not None:
        if solver_config.mip_gap is not None:
            entries.append(CommercialOption(
                _PARAM_MAP[solver]["mip_gap"], _native_value(solver, "mip_gap", solver_config.mip_gap),
                f"solver_mip_gap{of_solve}",
            ))
        entries += [
            CommercialOption(str(k), _format_native_opt_value(v), f"solver_arguments{of_solve}")
            for k, v in solver_config.options.items()
            if v is not None
            and not drop_flextool3_highs_option(solver, k, v, f"solver_arguments{of_solve}", logger)
        ]
    # The input database's layers: a path option takes a plain file name (the solver runs in the solve's work
    # folder, so the file lands there) and a server option is refused, before any option is dropped or merged.
    for option in entries[n_file_entries:]:
        validate_solver_option(solver, option.name, option.value, option.layer)
        check_database_solver_option(solver, option.name, option.value, option.layer)
    n_checked = len(entries)
    thread_key = commercial_option_key(solver, _PARAM_MAP[solver]["threads"])
    replaced_threads = None  # the lower layers' winning thread count, which the run's budget replaces
    for option in entries:
        if commercial_option_key(solver, option.name) == thread_key:
            replaced_threads = option
    operator = _operator_native_overrides(solver, run_options, is_mip=is_mip)
    entries += operator
    for option in entries:
        _refuse_fractional_integer_option(solver, option)
    budget = next((o for o in operator if commercial_option_key(solver, o.name) == thread_key), None)
    if budget is not None and replaced_threads is not None:
        _note_thread_override(solver, replaced_threads, budget)

    merged: dict[str, CommercialOption] = {}
    for position, option in enumerate(entries):
        key = commercial_option_key(solver, option.name)
        if key in own:
            # One warning per run for each name and kind of layer (the option file, a solve's solver_mip_gap /
            # solver_arguments, the flags), not one per solve or roll: it names the first layer that set it.
            warn_key = (solver, key, option.layer.split(" of solve ", 1)[0])
            if warn_key not in _warned_dropped_options:
                _warned_dropped_options.add(warn_key)
                (logger or logging.getLogger(__name__)).warning(
                    "Ignoring %s option %s %s in %s: FlexTool names the solver's result file itself and reads "
                    "the solution from it.",
                    solver, option.name, _short(option.value), option.layer,
                )
            continue
        if position >= n_checked:  # the option file and the database layers were checked above
            # The operator layer (time limit, MIP gap, the run's thread budget of item 232): the general check and
            # FlexTool's list of the solver's parameters, as for the run's other trusted sources (item 240 B1).
            validate_solver_option(solver, option.name, option.value, option.layer)
            warn_unlisted_trusted_option(solver, option.name, option.layer, logger)
        merged[key] = option._replace(name=key) if solver == "cplex" else option
    return list(merged.values())


def note_xpress_mip_log_overrides(
    overrides: Sequence[tuple[str, str, str]], option_layers: Mapping[str, str] | None,
) -> None:
    """One printed line per run for each Xpress log control a MIP solve sets back to 1
    (:func:`flextool.engine.solve._subprocess_solve._commercial_scripts.xpress_mip_log_overrides`): FlexTool reads how a MIP search
    ended from the log.  Printed, as :func:`_note_thread_override`, next to the solve's ``Solver args`` line."""
    layers = {commercial_option_key("xpress", k): v for k, v in (option_layers or {}).items()}
    for name, value, old in overrides:
        if (name, old) in _warned_xpress_mip_log:
            continue
        _warned_xpress_mip_log.add((name, old))
        where = layers.get(name.casefold())
        print(
            f"xpress uses {name} {value} on a MIP instead of {name} {old}"
            f"{f' in {where}' if where else ''}: FlexTool reads how a MIP search ended from the Xpress log, "
            f"which {name} {old} would leave out.",
            flush=True,
        )


#: The operator layer's name for the thread count of a Spine Toolbox run that gives no ``--threads`` /
#: ``FLEXTOOL_THREADS`` (:data:`flextool._thread_budget.TOOLBOX_DEFAULT_THREADS`).
TOOLBOX_THREADS_LAYER = "Spine Toolbox run's default"


def _thread_number(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _note_thread_override(solver: str, old: CommercialOption, new: CommercialOption) -> None:
    """One printed line per run when the run's thread budget *new* replaces a different thread count *old*
    of the option file or the input database (item 232).

    Printed, not logged: it sits just before the solve's printed ``Solver args`` line, where ``logger.info``
    does not reach the console.  Once per solver, kind of layer and old value, so rolls and repeated solves
    print it once.  The advice to raise ``--threads`` (``FLEXTOOL_THREADS`` when the budget came from it) is
    added only when the budget lowers the thread count (an "all cores" value: Gurobi / CPLEX ``0``, Xpress / COPT ``<= 0``, or a larger number).
    """
    old_number, new_number = _thread_number(old.value), _thread_number(new.value)
    if old_number is not None and old_number == new_number:
        return
    warn_key = (solver, old.layer.split(" of solve ", 1)[0], old.value)
    if warn_key in _warned_thread_overrides:
        return
    _warned_thread_overrides.add(warn_key)
    all_cores = old_number is not None and (old_number == 0 or (solver in ("xpress", "copt") and old_number < 0))
    lowers = all_cores or (old_number is not None and new_number is not None and old_number > new_number)
    if not lowers:
        tail = ""
    elif new.layer == TOOLBOX_THREADS_LAYER:
        tail = (" For more solver threads add --threads N to the FlexTool tool's arguments in Spine Toolbox "
                "(or set FLEXTOOL_THREADS).")
    elif new.layer.startswith("environment variable "):
        env_name = new.layer.removeprefix("environment variable ")
        tail = f" For more solver threads raise {env_name} (or give --threads)."
    else:
        tail = " For more solver threads raise --threads (Threads per run in the FlexTool window)."
    print(
        f"{solver} uses {new.name} {new.value}, the run's thread budget ({new.layer}), instead of {old.name} "
        f"{old.value}{' (all cores)' if all_cores else ''} in {old.layer}.{tail}",
        flush=True,
    )


def commercial_opt_file_layer(
    solver: str,
    *,
    solver_option_files: "SolverOptionFiles | None",
    solver_config_dir: "Path | None" = None,
    run_options: "RunOptions | None" = None,
) -> tuple[str | None, str | None, str | None]:
    """The option-file layer of a commercial solve: ``(text, where it came from, untrusted note)``, or
    ``(None, None, None)``.

    The run's files read at its start win (*solver_option_files*); else ``<solver_config_dir>/<solver>.opt``
    (a folder the caller named: trusted); else the folder
    :func:`flextool._solver_config_source.resolve_solver_config_source` picks without a database
    (``--solver-config-dir`` / ``FLEXTOOL_SOLVER_CONFIG_DIR``, the current folder, the packaged default), for a
    caller outside ``run_chain_from_db``.  The note is ``None`` for a trusted file, else
    :meth:`~flextool._solver_config_source.SolverOptionFiles.untrusted_note` (item 240 B3).
    """
    from flextool._solver_config_source import read_solver_option_files, resolve_solver_config_source

    files = solver_option_files
    if files is None:
        if solver_config_dir is not None:
            path = Path(solver_config_dir) / f"{solver}.opt"
            try:
                return path.read_text(encoding="utf-8"), str(path), None
            except OSError:
                return None, None, None
        source = resolve_solver_config_source(run_options=run_options)
        files = read_solver_option_files(source, (solver,))
    text = files.text(solver)
    if text is None:
        return None, None, None
    return text, files.origin(solver), files.untrusted_note(solver)


def commercial_time_limit(solver: str, options: "list[CommercialOption] | Mapping[str, Any] | None") -> float | None:
    """The time limit (seconds) among the resolved *options* of *solver*, else ``None``.

    Read from the native time-limit name only (Xpress also ``TIMELIMIT``).  A
    value that is not a positive finite number (Gurobi's ``inf``) gives ``None``.
    Xpress ``MAXTIME``: a positive value stops an LP at the limit, and a MIP only
    once it has a solution; a negative value is a hard limit of its absolute
    value (xpress 46.01: ``MAXTIME -1`` and ``1`` both stop at 1 s on a MIP with
    incumbents, only ``-1`` without one; rechecked with 9.8.1 / 46.01.02: ``MAXTIME
    2`` ran on past 20 s on a MIP without an integer solution), so its absolute
    value is the limit and the watchdog stops a MIP that finds no solution.
    """
    if not options or solver not in _PARAM_MAP:
        return None
    wanted = {commercial_option_key(solver, _PARAM_MAP[solver]["time_limit"])}
    if solver == "xpress":
        wanted.add("timelimit")
    items = (
        [(o.name, o.value) for o in options] if isinstance(options, list) else list(options.items())
    )
    limit: float | None = None
    for name, value in items:
        if commercial_option_key(solver, name) not in wanted:
            continue
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if solver == "xpress" and commercial_option_key(solver, name) == "maxtime":
            v = abs(v)
        limit = v if math.isfinite(v) and 0.0 < v < 1e15 else None
    return limit


def commercial_watchdog_seconds(time_limit: float | None) -> float | None:
    """The subprocess timeout of a commercial solve with *time_limit*: ``2 x limit + 600 s``; no limit, no
    watchdog."""
    if time_limit is None:
        return None
    return _WATCHDOG_FACTOR * float(time_limit) + _WATCHDOG_GRACE_S


def warn_highs_only_options(solver: str, run_options: "RunOptions | None", logger: logging.Logger | None) -> None:
    """One warning per run (per distinct set) naming the HiGHS-only flags / variables given while a solve runs
    on the commercial *solver*."""
    from flextool.run_options import OPTIONS, RunOptions

    opts = run_options if run_options is not None else RunOptions.from_env()
    given = []
    for key in _HIGHS_ONLY_OPTIONS:
        resolved = opts.resolved.get(key)
        if resolved is None or resolved.source not in ("cli", "env"):
            continue
        spec = OPTIONS[key]
        given.append(spec.flag if resolved.source == "cli" and spec.flag else spec.env)
    # ``silent`` hides a commercial solver's log too and ``normal`` is the default; only ``verbose`` (HiGHS'
    # developer log level) has no commercial meaning.
    level = opts.resolved.get("solver_log_level")
    if level is not None and level.source in ("cli", "env") and level.value == "verbose":
        spec = OPTIONS["solver_log_level"]
        name = spec.flag if level.source == "cli" and spec.flag else spec.env
        given.append(f"{name} verbose" if level.source == "cli" else f"{name}=verbose")
    if not given:
        return
    warn_key = (solver, *given)
    if warn_key in _warned_highs_only:
        return
    _warned_highs_only.add(warn_key)
    (logger or logging.getLogger(__name__)).warning(
        "%s only applies to HiGHS; this solve runs on %s and does not use it. Set %s's own parameter in the "
        "solve's solver_arguments or in %s.opt instead.",
        ", ".join(given), solver, solver, solver,
    )
