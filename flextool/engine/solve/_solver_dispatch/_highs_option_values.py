"""The effective HiGHS options of a solve (:func:`_resolve_effective_highs_options`): the ``highs.opt`` reader,
the solution-file options it drops, a database file name placed in the solve's work folder, and values in
the type HiGHS declares (:func:`typed_highs_option_value`).

Part of :mod:`flextool.engine.solve._solver_dispatch` (see the package docstring)."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Mapping

from flextool._solver_option_rules import highs_opt_lines as _highs_opt_lines
from flextool.engine.input._solve_config import SolverConfig
from flextool.engine.solve._solver_dispatch._common import _PARAM_MAP, FlexToolUserError
from flextool.engine.solve._solver_dispatch._option_checks import (
    _HIGHS_FILE_NAME_OPTIONS,
    _as_number,
    _declared_option_type,
    _not_whole_number,
    _option_key,
    _short,
    check_database_solver_option,
    validate_solver_option,
    warn_unlisted_trusted_option,
)


# ---------------------------------------------------------------------------
# Effective HiGHS-options resolver (Batch C.1)
# ---------------------------------------------------------------------------


def _parse_highs_opt_file(path: Path | None) -> dict[str, str]:
    """Parse a HiGHS-style ``key=value`` options file into a flat dict.

    HiGHS' ``highs.opt`` syntax is one ``key = value`` line per option
    with optional surrounding whitespace; lines starting with ``#`` and
    blank lines are comments and skipped.  Unknown / malformed lines
    are also skipped (HiGHS itself tolerates them) so the floor never
    fails the engine; the user sees the misparse in HiGHS' own warning
    output when it loads the file.

    Returns an empty dict when *path* is None or does not exist — that
    is the steady state for in-process engine runs (the file is read
    by HiGHS on the CLI path only).  The resolver still calls this
    helper so a future change to wire the file through
    ``set_solver_options`` is a one-call edit.
    """
    if path is None or not path.is_file():
        return {}
    return _parse_highs_opt_text(path.read_text(encoding="utf-8"))


def _parse_highs_opt_text(text: str) -> dict[str, str]:
    """The ``key=value`` options of a ``highs.opt`` text (rules of :func:`_parse_highs_opt_file`)."""
    return {key: val for _, key, val in _highs_opt_lines(text)}


#: Solution-file options that older ``highs.opt.template`` versions shipped
#: (a GLPK-era leftover: ``write_solution_style=2`` is the glpsol format).
#: Every project created before the template was cleaned has a copy, so every
#: solve wrote an unused ``flextool.sol`` and HiGHS warned "The cost row for
#: the Glpsol solution file is reported last".  Nothing reads that file, so
#: the ``highs.opt`` layer drops these keys.  A solution file can still be
#: requested deliberately through the solve's ``solver_arguments`` (a plain
#: file name, written in the solve's work folder).
_HIGHS_OPT_IGNORED_KEYS: dict[str, str] = {
    "write_solution_to_file": "true",
    "solution_file": "flextool.sol",
    "write_solution_style": "2",
}
_warned_ignored_highs_opt_keys = False


def _drop_solution_file_options(
    options: dict[str, str], path: Path | None
) -> dict[str, str]:
    """Remove the solution-file keys from a parsed ``highs.opt`` dict.

    The exact old-template lines are dropped silently: FlexTool put them
    there, not the user, and nothing needs to be done about them.  Any other
    value for these keys was set by hand, so it is dropped with a one-time
    warning that says where to request a solution file instead.
    """
    global _warned_ignored_highs_opt_keys
    ignored = {k: options.pop(k) for k in list(options) if k in _HIGHS_OPT_IGNORED_KEYS}
    customised = {
        k: v for k, v in ignored.items()
        if v.strip().lower() != _HIGHS_OPT_IGNORED_KEYS[k]
    }
    if customised and not _warned_ignored_highs_opt_keys:
        _warned_ignored_highs_opt_keys = True
        logging.getLogger(__name__).warning(
            "Ignoring solution-file options in %s (%s): FlexTool reads its "
            "results from the solver directly and does not use a solution "
            "file. To have HiGHS write one anyway, set these options in the "
            "solve's solver_arguments (solution_file takes a plain file name "
            "there, written in the solve's work folder).",
            path,
            ", ".join(f"{k}={v}" for k, v in customised.items()),
        )
    return options


def _in_workspace(key: object, value: Any, workspace: Path | None) -> Any:
    """A plain file name that a database-rules layer gives a HiGHS file option, as a path in *workspace* (created
    when needed); any other value as it is."""
    if (
        workspace is not None and _option_key("highs", key) in _HIGHS_FILE_NAME_OPTIONS
        and isinstance(value, str) and value
    ):
        workspace.mkdir(parents=True, exist_ok=True)
        return str(workspace / value)
    return value


def typed_highs_option_value(name: object, value: Any, where: str) -> Any:
    """*value* in the type HiGHS declares for option *name*, for ``setOptionValue`` (in-process) and the
    ``--save-memory`` child's option files alike.

    The input database stores every number as a float and ``solver_arguments`` arrive as its text (``3.0``),
    which HiGHS refuses for an integer option (``3.0``) and for a switch (``1.0``).  An integer option gets a
    whole number as an integer (``3.0`` -> ``3``); a switch gets 1 / 0 as true / false.  A text value stays text
    (``"3.0"`` -> ``"3"``, ``"1.0"`` -> ``"true"``; an integer text such as ``"3"`` unchanged), a number becomes an
    ``int`` / ``bool``.  A number that is not whole (an integer option) or not 0 or 1 (a switch) is a
    :class:`FlexToolUserError` naming the option and *where*.  Anything else (a word, a ``double`` or text option,
    an option neither FlexTool's list nor the installed HiGHS knows) is passed as it is, for HiGHS to judge.
    """
    kind = _declared_option_type("highs", name)
    if kind not in ("int", "bool"):
        return value
    number = _as_number(value)
    if number is None or (isinstance(value, str) and isinstance(number, int) and (kind == "int" or number in (0, 1))):
        return value  # a word for HiGHS to judge, or an integer text HiGHS reads as it is
    if kind == "int":
        if not isinstance(number, int):
            if not (math.isfinite(number) and number.is_integer()):
                raise _not_whole_number("highs", name, value, where)
            number = int(number)
        return str(number) if isinstance(value, str) else number
    if number in (0, 1):
        if isinstance(value, str):
            return "true" if number == 1 else "false"
        return number == 1
    raise FlexToolUserError(
        f"HiGHS option {_short(str(name))} is a switch (true / false, or 1 / 0), and {where} gives it "
        f"{_short(str(value))}. Correct the value there and run again."
    )


def _resolve_effective_highs_options(
    *,
    solver_arguments_map: Mapping[str, Any] | None,
    highs_opt_path: Path | None,
    cli_overrides: Mapping[str, Any] | None,
    baseline: Mapping[str, Any] | None = None,
    solver_config: SolverConfig | None = None,
    highs_opt_text: str | None = None,
    solve_name: str | None = None,
    workspace: Path | None = None,
    highs_opt_untrusted: str | None = None,
) -> dict[str, Any]:
    """Resolve the effective HiGHS solver options for one solve.

    This is the one option set every HiGHS solve receives: warm, cold,
    ``--save-memory`` / subprocess and the Benders master and regions.

    Precedence (lowest → highest):

    1. ``baseline`` — engine-pinned defaults from
       :func:`flextool.engine.solve._orchestration._highs_options._baseline_highs_options`
       (Curtis-Reid simplex scale + the four determinism keys from
       :data:`flextool.engine.solve._determinism.DETERMINISM_OPTIONS`).
       Each higher layer may overwrite these — operator intent wins.
    2. ``highs.opt`` — floor parsed from ``solver_config/highs.opt``
       via :func:`_parse_highs_opt_file`.  Project-level defaults the
       user has committed to disk.  Solution-file keys are dropped from
       this layer (:func:`_drop_solution_file_options`).
    3. ``solver_config`` — the MIP gap of the active solve
       (``solve.solver_mip_gap`` → ``mip_rel_gap``), translated through
       :data:`_PARAM_MAP`.
    4. ``solver_arguments`` — the 1d-map authored on the active
       solve's ``solver_arguments`` parameter (Batch C.1+).  Raw
       options win over the convenience knobs.  From the input database:
       a file option takes a plain file name, placed in *workspace*, and
       no path (:func:`check_database_solver_option`).
    5. ``cli_overrides`` — keys injected by CLI flags
       (``--highs-threads``, ``--solver-time-limit``, …) via
       :func:`flextool.engine.solve._orchestration._highs_options._operator_highs_overrides`.
       Highest precedence; the operator's command-line intent is
       authoritative.

    Empty / ``None`` layers are skipped cleanly.

    Parameters
    ----------
    solver_arguments_map
        The 1d-map dict authored on the solve's ``solver_arguments``
        parameter.  ``None`` and ``{}`` are equivalent.
    highs_opt_path
        Path to ``solver_config/highs.opt`` (or any equivalent).
        ``None`` skips this layer.
    highs_opt_text
        The ``highs.opt`` text the run read at its start
        (:class:`flextool._solver_config_source.SolverOptionFiles`); when
        given it is the layer and *highs_opt_path* only names it in messages.
    cli_overrides
        Dict of HiGHS option-keys → values to apply at the top of the
        precedence chain.  ``None`` and ``{}`` are equivalent.
    baseline
        Optional engine-pinned floor below all other layers.  When
        ``None`` an empty dict is used (callers that want the
        determinism + scale floor pass it explicitly).
    solver_config
        The active solve's :class:`SolverConfig`; only its ``mip_gap`` is
        read (a ``None`` value and a ``None`` config skip the layer).
    solve_name
        The solve, named in the message refusing an option
        (:func:`validate_solver_option`; every layer but *baseline* is checked).
    workspace
        The solve's work folder for solver files (:func:`solver_workspace`).
        ``solver_arguments`` and ``solver_mip_gap`` come from the input
        database, so they are also checked by
        :func:`check_database_solver_option`, and a plain file name they give
        a HiGHS file option (:data:`_PATH_OPTIONS`) becomes a path in
        *workspace* (created when needed; ``None`` leaves the name as it is,
        a file in the current folder).
    highs_opt_untrusted
        ``None``: the ``highs.opt`` layer is trusted.  Else it is a file the run found on its own outside a
        workspace this computer set up (item 240 B3,
        :meth:`flextool._solver_config_source.SolverOptionFiles.untrusted_note`): each of its lines gets the
        database's rules (:func:`check_database_solver_option`, this text ending a refusal), and a plain file name
        it gives a file option is placed in *workspace*, as for ``solver_arguments``.

    Returns
    -------
    dict[str, Any]
        The final option dict ready to forward to
        ``polar_high.Problem.set_solver_options``.
    """
    options: dict[str, Any] = dict(baseline) if baseline else {}
    if highs_opt_text is None and highs_opt_path is not None and highs_opt_path.is_file():
        highs_opt_text = highs_opt_path.read_text(encoding="utf-8")
    of_solve = f" of solve {solve_name}" if solve_name else ""
    file_options: dict[str, Any] = {}
    file_label = str(highs_opt_path) if highs_opt_path is not None else "highs.opt"
    if highs_opt_text is not None:
        for lineno, key, val in _highs_opt_lines(highs_opt_text):
            if key not in _HIGHS_OPT_IGNORED_KEYS:  # dropped below, never passed on
                validate_solver_option("highs", key, val, f"{file_label}, line {lineno}")
                if highs_opt_untrusted is None:
                    warn_unlisted_trusted_option("highs", key, f"{file_label}, line {lineno}")
                else:
                    check_database_solver_option(
                        "highs", key, val, f"{file_label}, line {lineno}", untrusted=highs_opt_untrusted)
        file_options = _parse_highs_opt_text(highs_opt_text)
    file_options = _drop_solution_file_options(file_options, highs_opt_path)
    if highs_opt_untrusted is not None:
        file_options = {key: _in_workspace(key, value, workspace) for key, value in file_options.items()}
    if file_options:
        # The line a value comes from (the last one of a repeated name, which is the one kept).
        file_lines = {key: lineno for lineno, key, _val in _highs_opt_lines(highs_opt_text or "")}
        file_options = {
            key: typed_highs_option_value(key, val, f"{file_label}, line {file_lines.get(key)}")
            for key, val in file_options.items()
        }
    options.update(file_options)
    if solver_config is not None and solver_config.mip_gap is not None:
        key, value, where = _PARAM_MAP["highs"]["mip_gap"], solver_config.mip_gap, f"solver_mip_gap{of_solve}"
        validate_solver_option("highs", key, value, where)
        check_database_solver_option("highs", key, value, where)
        options[key] = typed_highs_option_value(key, value, where)
    if solver_arguments_map:
        for key, value in solver_arguments_map.items():
            validate_solver_option("highs", key, value, f"solver_arguments{of_solve}")
            check_database_solver_option("highs", key, value, f"solver_arguments{of_solve}")
            value = typed_highs_option_value(key, value, f"solver_arguments{of_solve}")
            options[str(key)] = _in_workspace(key, value, workspace)
    if cli_overrides:
        for key, value in cli_overrides.items():
            validate_solver_option("highs", key, value, "the run's flags or environment variables")
            warn_unlisted_trusted_option("highs", key, "the run's flags or environment variables")
            options[str(key)] = typed_highs_option_value(key, value, "the run's flags or environment variables")
    return options
