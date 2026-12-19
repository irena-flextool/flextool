"""The command line or stdin script of each commercial solver (Gurobi, CPLEX, Xpress, COPT) from the
resolved parameters, and the native ``.opt`` files: their reader, the value format and the record of
what was passed.

Part of :mod:`flextool.engine.solve._subprocess_solve` (see the package docstring)."""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from flextool._solver_option_rules import native_opt_lines as _native_opt_lines
from flextool.engine.solve._subprocess_solve._common import _check_command_lines


#: The parameters handed to a commercial solver: ``(native name, value text)`` pairs in final order
#: (:func:`commercial_params`).
CommercialParams = tuple[tuple[str, str], ...]


def commercial_params(options: "Mapping[str, Any] | Sequence[tuple[str, Any]] | None") -> CommercialParams:
    """The resolved commercial *options* (name -> value, final order; or such pairs) as :data:`CommercialParams`:
    each value formatted by :func:`_format_native_opt_value`, ``None`` values left out."""
    pairs = options.items() if isinstance(options, Mapping) else (options or ())
    return tuple((str(name), _format_native_opt_value(value)) for name, value in pairs if value is not None)


def _check_params(solver: str, params: CommercialParams) -> None:
    """Last check of the pairs a script builder emits (item 240 B4): each is one parameter with one value, so it
    becomes exactly one argument or script line.  The options were checked when they were read
    (``_solver_dispatch.validate_solver_option``), so a failure here is an internal error; the solver is not
    started."""
    from flextool.engine.solve._solver_dispatch import FlexToolUserError

    for name, value in params:
        words = name.split(" ") if solver == "cplex" else [name]
        if value and not any(ch.isspace() for ch in value) and all(w and not any(ch.isspace() for ch in w)
                                                                    for w in words):
            continue
        raise FlexToolUserError(
            f"FlexTool did not start {solver}: the parameter {name[:80]!r} = {value[:80]!r} is not one name and one "
            "value. This is an internal check on the solver options; please report it with the solve's solver "
            "options."
        )


def _gurobi_script(
    binary: Path, mps_path: Path, sol_path: Path, params: CommercialParams = (), *, is_mip: bool = False,
) -> tuple[list[str], str | None]:
    """``gurobi_cl [<Name>=<value> ...] ResultFile=<sol> <mps>``.

    Each of *params* (:func:`commercial_params`) becomes one ``<Name>=<value>`` argument before the model file —
    the only way ``gurobi_cl`` takes parameters on its command line.  (It
    has no parameter-file argument: ``ReadParams=<file>`` is reported as
    ``Unknown parameter: 'ReadParams' (ignored)`` and the solve then runs
    at Gurobi's defaults.)  The same pairs are written next to the MPS as the
    record of what was passed (:func:`_write_commercial_opt_file`).  *is_mip* is not used: ``gurobi_cl`` solves
    an LP and a MIP alike.
    """
    _check_params("gurobi", params)
    argv: list[str] = [str(binary)]
    for name, value in params:
        argv.append(f"{name}={value}")
    argv.append(f"ResultFile={sol_path}")
    argv.append(str(mps_path))
    _check_command_lines("gurobi", "argument", argv, len(params) + 3)
    return argv, None


def _cplex_script(
    binary: Path, mps_path: Path, sol_path: Path, params: CommercialParams = (), *, is_mip: bool = False,
) -> tuple[list[str], str]:
    """CPLEX interactive optimizer: pipe commands on stdin.

    Each of *params* becomes ``set <name> <value>``, emitted *before* the ``read``/``optimize``
    pair so parameter values are in effect when the model loads.  *is_mip* is not used: ``optimize`` solves an
    LP and a MIP alike.
    """
    _check_params("cplex", params)
    pre = [f"set {name} {value}" for name, value in params]
    fixed = [
        f"read {mps_path}",
        "optimize",
        f"write {sol_path} sol",
        "quit",
    ]
    return [str(binary)], _join_script("cplex", pre, fixed)


#: Xpress controls a MIP's log needs, and the values that hide it: FlexTool reads how a MIP search ended from
#: the log (:func:`_xpress_mip_status`).  ``OUTPUTLOG`` other than 1 (0 no output, 2 / 3 only warnings and
#: errors) and ``MIPLOG 0`` leave out the ``*** Search completed ***``, ``Final MIP objective`` and ``Number of
#: solutions found`` lines (xpress 9.8.1 library); every other ``MIPLOG`` (1, 2, 3, a negative value) prints them.
_XPRESS_MIP_LOG_CONTROLS = (("OUTPUTLOG", lambda v: v != 1.0), ("MIPLOG", lambda v: v == 0.0))


def xpress_mip_log_overrides(params: CommercialParams) -> list[tuple[str, str, str]]:
    """The Xpress controls a MIP solve sets back to 1 after *params*, as ``(name, "1", the value it replaces)``:
    ``OUTPUTLOG`` when *params*' last one is not 1, ``MIPLOG`` when it is 0 (see
    :data:`_XPRESS_MIP_LOG_CONTROLS`).  A control *params* does not set keeps Xpress' default, which logs."""
    from flextool.engine.solve._solver_catalogue import commercial_option_key

    last: dict[str, str] = {}
    for name, value in params:
        last[commercial_option_key("xpress", name)] = value
    out: list[tuple[str, str, str]] = []
    for name, hides in _XPRESS_MIP_LOG_CONTROLS:
        value = last.get(name.casefold())
        if value is None:
            continue
        try:
            number = float(value)
        except ValueError:
            number = math.nan
        if math.isnan(number) or hides(number):
            out.append((name, "1", value))
    return out


def _xpress_script(
    binary: Path, mps_path: Path, sol_path: Path, params: CommercialParams = (), *, is_mip: bool = False,
) -> tuple[list[str], str]:
    """Xpress optimizer console script via stdin.

    Each of *params* becomes ``setControl <NAME> <value>``, emitted *before* ``readprob``/
    ``lpoptimize`` so controls are in effect for the solve.  A MIP (*is_mip*) is solved by ``mipoptimize``:
    ``lpoptimize`` would solve only its LP relaxation.  An LP keeps ``lpoptimize``.  A MIP whose *params* would
    hide the log FlexTool reads gets ``setControl OUTPUTLOG 1`` / ``setControl MIPLOG 1`` after them
    (:func:`xpress_mip_log_overrides`).
    """
    _check_params("xpress", params)
    pre = [f"setControl {name} {value}" for name, value in params]
    if is_mip:
        pre += [f"setControl {name} {value}" for name, value, _ in xpress_mip_log_overrides(params)]
    fixed = [
        f"readprob {mps_path}",
        "mipoptimize" if is_mip else "lpoptimize",
        # Force the MPS-like **SLX** solution (name-based, whitespace-
        # safe) for the primal — Xpress' default ``writesol`` emits an
        # index-based ``.asc``/``.hdr`` CSV pair with no usable
        # name→value mapping.  ``writeprtsol`` carries the objective
        # value SLX omits.  Xpress appends ``.slx`` / ``.prt`` to the
        # base path; :func:`_parse_xpress_sol` looks for those.
        f"writeslxsol {sol_path}",
        f"writeprtsol {sol_path}",
        "quit",
    ]
    return [str(binary)], _join_script("xpress", pre, fixed)


def _copt_script(
    binary: Path, mps_path: Path, sol_path: Path, params: CommercialParams = (), *, is_mip: bool = False,
) -> tuple[list[str], str]:
    """COPT's ``copt_cmd`` script via stdin.

    Each of *params* becomes ``set <ParamName> <value>``, emitted *before* ``read``/``optimize``.  *is_mip* is
    not used: ``optimize`` solves an LP and a MIP alike.
    """
    _check_params("copt", params)
    pre = [f"set {name} {value}" for name, value in params]
    fixed = [
        f"read {mps_path}",
        "optimize",
        f"write {sol_path}",
        "quit",
    ]
    return [str(binary)], _join_script("copt", pre, fixed)


def _join_script(solver: str, pre: list[str], fixed: list[str]) -> str:
    """The stdin script of a console solver: the parameter lines *pre*, then the *fixed* commands, each ending
    in a line break; checked by :func:`_check_command_lines`."""
    lines = pre + fixed
    _check_command_lines(solver, "line", lines, len(pre) + len(fixed))
    return "\n".join(lines + [""])


_SCRIPTS = {
    "gurobi": _gurobi_script,
    "cplex": _cplex_script,
    "xpress": _xpress_script,
    "copt": _copt_script,
}


# ---------------------------------------------------------------------------
# Per-solver option-file handling
# ---------------------------------------------------------------------------
# Each commercial solver gets a baseline ``solver_config/<solver>.opt``
# (shipped as a template, user-editable), written in the *solver's own*
# parameter syntax — see the comment header in each template.
# ``_solver_dispatch.resolve_commercial_options`` merges it with the solve's
# ``solver_mip_gap`` / ``solver_arguments`` and the operator's flags into one
# ordered parameter set; :func:`commercial_params` turns it into ``(name,
# value)`` pairs, which the per-solver script turns into the CLI's form
# (Gurobi: one ``Name=value`` argv token per parameter; CPLEX/Xpress/COPT:
# inline set/setControl commands on stdin), and :func:`_write_commercial_opt_file`
# writes next to the MPS as the record of what was passed (nothing reads it back).


def _parse_native_opt_file(path: Path) -> dict[str, str]:
    """Parse a native solver ``.opt`` file into a name → value dict.

    Format (shared across all four commercial baselines):

    * ``#`` introduces a comment line; blank lines are ignored.
    * Every other line is split on the *first* whitespace run into a
      ``(name, value)`` pair.  The name may contain a single internal
      space when needed (CPLEX uses dotted-or-spaced names like
      ``mip tolerances mipgap``) — the parser uses :func:`str.rsplit`
      with ``maxsplit=1`` so the **last** whitespace-separated token is
      the value and everything before is the name.

    Returns an empty dict when the file is missing or unreadable.
    """
    text = _read_native_opt_text(path)
    return {} if text is None else _parse_native_opt_text(text)


def _read_native_opt_text(path: Path) -> str | None:
    """The text of a native ``.opt`` file, read as UTF-8 without a leading BOM (as the run's solver_config
    folders are read); ``None`` when it is missing, unreadable or not UTF-8 text (with a warning)."""
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        logging.getLogger(__name__).warning("Not reading %s: it is not UTF-8 text (%s).", path, exc)
        return None
    except OSError:
        return None


def _parse_native_opt_text(text: str) -> dict[str, str]:
    """The ``name value`` lines of a native ``.opt`` text (rules of :func:`_parse_native_opt_file`)."""
    return {name: value for _, name, value in _native_opt_lines(text)}


def _format_native_opt_value(v: object) -> str:
    """Render *v* for a native solver opt-file line.

    Booleans become ``1`` / ``0`` (Gurobi/COPT accept either word or
    int; the int form is portable across CPLEX/Xpress too).  A whole number
    is written without its ``.0`` (``Threads 1``, not ``Threads 1.0``), as a
    float or as the text of one (``solver_arguments`` values arrive as
    ``str(float)``): the database stores every number as a float, and an
    integer parameter may refuse ``1.0`` (the Xpress library does), while a
    float parameter reads ``1`` as 1.0.
    """
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return str(int(v))
    if isinstance(v, str) and _WHOLE_NUMBER_TEXT.match(v):
        return v.strip().split(".", 1)[0]
    return str(v)


#: The text of a whole number written as a float (``1.0``, ``-3.00``), as ``str(float)`` gives it.
_WHOLE_NUMBER_TEXT = re.compile(r"^\s*-?\d{1,15}\.0+\s*$")


def _write_commercial_opt_file(
    options: "Mapping[str, Any] | Sequence[tuple[str, Any]] | None",
    out_path: Path,
) -> Path | None:
    """Write the resolved commercial *options* (name -> value, final order; or :data:`CommercialParams`) to
    *out_path*.

    One ``<name> <value>`` line per parameter, the layout of the baseline
    files: the record of what was passed (``<solve>.opt`` next to the MPS; the
    script builders take the pairs themselves).  Returns ``None`` when there is
    nothing to pass (no file is written).
    """
    lines = [f"{name} {value}\n" for name, value in commercial_params(options)]
    if not lines:
        return None
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path
