"""What a commercial solver's result file and console log say about a solve: the per-solver parsers
(:data:`_PARSERS`), the licence-failure phrases, the reasons of a status without a solution and the
warning about a parameter Gurobi does not know.

Part of :mod:`flextool.engine.solve._subprocess_solve` (see the package docstring)."""
from __future__ import annotations

import json
import logging
import mmap
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Mapping, NamedTuple

from flextool.engine.solve._acceptance import LIMIT_SHIM_STATUSES
from flextool.engine.solve._subprocess_solve._common import SubprocessSolutionMismatch, _generic_col_id


def _unreadable(path: Path, what: str) -> SubprocessSolutionMismatch:
    """The error for a value the result file *path* gives that does not parse (*what* quotes it): reading on would
    leave that column at 0."""
    return SubprocessSolutionMismatch(
        f"The solver's result file {path} has a value that is not a number ({what}); the solution is not used."
    )


class _ParsedSolution(NamedTuple):
    """What a commercial result file (and the solver's console output) says about a solve.

    ``primal`` is ``None`` when there is no solution; ``mip_gap`` is the
    relative gap the solver reported (a fraction), when known.
    """

    status: str
    objective: float | None
    primal: dict[str, float] | None
    dual: dict[str, float] | None
    mip_gap: float | None = None


#: Gurobi ``Status`` codes (``SolutionInfo.Status`` of a JSON result file).
_GUROBI_STATUS = {
    2: "OPTIMAL", 3: "INFEASIBLE", 4: "INF_OR_UNBD", 5: "UNBOUNDED", 6: "CUTOFF", 7: "ITERATION_LIMIT",
    8: "NODE_LIMIT",
    9: "TIME_LIMIT", 10: "SOLUTION_LIMIT", 11: "INTERRUPTED", 12: "NUMERIC", 13: "SUBOPTIMAL",
    15: "USER_OBJ_LIMIT", 16: "WORK_LIMIT", 17: "MEM_LIMIT",
}
_GUROBI_JSON_INFO = re.compile(rb'"SolutionInfo"\s*:\s*(\{[^{}]*\})')
_GUROBI_JSON_VAR = re.compile(rb'"VarName"\s*:\s*"([^"]*)"\s*,\s*"X"\s*:\s*([^,}\s]+)')
#: Console lines of a solve stopped by its time limit (Gurobi / COPT / Xpress).
_GUROBI_TIME_LIMIT = re.compile(r"^\s*Time limit reached\s*$", re.MULTILINE)
#: Console lines of a Gurobi solve stopped by another limit or an interrupt (the ``.sol`` text has no status).
_GUROBI_OTHER_STOP = re.compile(
    r"^\s*(Solution limit|Node limit|Iteration limit|Work limit|Memory limit|Interrupt request|Solve interrupted)"
    r"\b", re.MULTILINE | re.IGNORECASE,
)
_GUROBI_STOP_STATUS = {
    "solution limit": "SOLUTION_LIMIT", "node limit": "NODE_LIMIT", "iteration limit": "ITERATION_LIMIT",
    "work limit": "WORK_LIMIT", "memory limit": "MEM_LIMIT", "interrupt request": "INTERRUPTED",
    "solve interrupted": "INTERRUPTED",
}
#: Console lines of a Gurobi solve that finished: ``Optimal solution found (tolerance ...)`` (MIP),
#: ``Optimal objective  <v>`` (LP).
_GUROBI_OPTIMAL = re.compile(r"^\s*Optimal (solution found|objective)\b", re.MULTILINE)
_GUROBI_GAP = re.compile(r"^Best objective [^,]*, best bound [^,]*, gap ([-+\d.eE]+)%", re.MULTILINE)
#: COPT's summary of how a MIP ended (``MIP status      : solved`` / ``: stopped (time limit reached)`` /
#: ``: stopped (node limit reached)``) and of an LP (``Status: Optimal  Objective: ...``, ``Status: Timeout``,
#: ``Status: IterLimit``); FlexTool reads the last of each.
_COPT_MIP_STATUS = re.compile(r"^\s*MIP status\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_COPT_LP_STATUS = re.compile(r"^\s*Status:\s*(\w+)", re.MULTILINE)
#: COPT LP ``Status:`` words, as FlexTool's status names (another word becomes its upper-case self).
_COPT_LP_STATUS_NAMES = {
    "optimal": "OPTIMAL", "infeasible": "INFEASIBLE", "unbounded": "UNBOUNDED", "infororunb": "INF_OR_UNBD",
    "timeout": "TIME_LIMIT", "iterlimit": "ITERATION_LIMIT", "interrupted": "INTERRUPTED",
}
_COPT_GAP = re.compile(r"^Best gap\s*:\s*([-+\d.eE]+)%", re.MULTILINE)
_CPLEX_GAP = re.compile(r"gap\s*=\s*[^,()]*,\s*([-+\d.eE]+)%")
_XPRESS_TIME_LIMIT = re.compile(r"MAXTIME limit reached|\*\*\* Time limit reached \*\*\*|time limit hit",
                                re.IGNORECASE)
#: How an Xpress MIP search ended, from its log.  The print solution cannot tell: after a search stopped by a
#: limit it still says ``Optimal solution found`` (that is the LP at the last node), and after a search stopped
#: before any integer solution the SLX file holds the LP relaxation.  Verified with the ``xpress`` 9.8.1 Python
#: package (the library's log, which the console prints); the console's own wording is not verified.
#: ``STOPPING - MAXNODE limit reached (MAXNODE=5  nodes=5).`` / ``... MAXMIPSOL ...`` / ``... MAXTIME ...``.
_XPRESS_MIP_STOP = re.compile(r"^\s*STOPPING - (MAXTIME|MAXNODE|MAXMIPSOL) limit reached", re.MULTILINE)
_XPRESS_MIP_STOP_STATUS = {"MAXTIME": "TIME_LIMIT", "MAXNODE": "NODE_LIMIT", "MAXMIPSOL": "SOLUTION_LIMIT"}
_XPRESS_SEARCH_COMPLETED = re.compile(r"^\s*\*\*\* Search completed \*\*\*", re.MULTILINE)
_XPRESS_SEARCH_UNFINISHED = re.compile(r"^\s*\*\*\* Search unfinished \*\*\*", re.MULTILINE)
_XPRESS_INTEGER_INFEASIBLE = re.compile(r"^\s*Problem is integer infeasible\b", re.MULTILINE)
#: ``Problem is unbounded`` after ``*** Search completed ***`` (mipstatus 7); the log may still count heuristic
#: solutions and print a ``Final MIP objective``.
_XPRESS_UNBOUNDED = re.compile(r"^\s*Problem is unbounded\b", re.MULTILINE)
#: ``  Number of solutions found / nodes   :        11 /      4693``: the integer solutions of the search.
_XPRESS_MIP_SOLUTIONS = re.compile(r"^\s*Number of solutions found / nodes\s*:\s*(\d+)\s*/", re.MULTILINE)
#: ``Final MIP objective                   : 2.300000000000000e+01`` (written only when a solution exists) and
#: ``Final MIP bound                       : 0.000000000000000e-01``.
_XPRESS_FINAL_OBJECTIVE = re.compile(r"^\s*Final MIP objective\s*:\s*(\S+)", re.MULTILINE)
_XPRESS_FINAL_BOUND = re.compile(r"^\s*Final MIP bound\s*:\s*(\S+)", re.MULTILINE)
#: ``gurobi_cl``'s message for a parameter name it does not know (it then solves on without it).
_GUROBI_UNKNOWN_PARAMETER = re.compile(r"Unknown parameter:?\s*'([^']+)'")


def _percent(match: "re.Match[str] | None") -> float | None:
    if match is None:
        return None
    try:
        return float(match.group(1)) / 100.0
    except ValueError:
        return None


def _parse_gurobi_json(path: Path) -> _ParsedSolution | None:
    """Parse a Gurobi JSON result file (``ResultFile=<x>.json``), else ``None`` when *path* is not one.

    ``SolutionInfo`` carries ``Status`` / ``ObjVal`` / ``MIPGap`` / ``SolCount``
    whatever the console logging; ``Vars`` lists the non-zero values only and
    is absent when there is no solution.  Read through ``mmap`` with a bytes
    regex, so a large file is not loaded as Python objects.
    """
    try:
        with path.open("rb") as fh:
            if not fh.read(64).lstrip().startswith(b"{"):
                return None
            fh.seek(0)
            try:
                data = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            except ValueError:  # empty file
                return None
            try:
                m = _GUROBI_JSON_INFO.search(data)
                info = json.loads(m.group(1)) if m else {}
                has_solution = data.find(b'"Vars"') >= 0
                primal = {
                    name.decode(): float(value)
                    for name, value in _GUROBI_JSON_VAR.findall(data)
                } if has_solution else None
            finally:
                data.close()
    except (OSError, ValueError):
        return None
    status = _GUROBI_STATUS.get(info.get("Status"), "OTHER")
    objective = info.get("ObjVal") if has_solution else None
    gap = info.get("MIPGap")
    return _ParsedSolution(
        status,
        float(objective) if isinstance(objective, (int, float)) else None,
        primal,
        None,
        float(gap) if isinstance(gap, (int, float)) and has_solution and abs(gap) < 1e99 else None,
    )


def _parse_gurobi_sol(path: Path, stdout: str = "", *, is_mip: bool = False) -> _ParsedSolution:
    """Parse a Gurobi result file: JSON (status, gap, non-zero values) first,
    else the ``.sol`` text format (values only).

    With the text format the status comes from the console output: a primal
    with ``Time limit reached`` in *stdout* is ``TIME_LIMIT``, one with another
    limit or an interrupt (``Node limit reached``, ...) carries that status (with
    the console's gap), one
    with ``Optimal solution found`` / ``Optimal objective`` is ``OPTIMAL``.  With
    none of these (console logging off, ``LogToConsole 0``) how the solve ended
    is unknown: ``NO_STATUS``, which the acceptance check rejects, since a solve
    stopped by a node limit or an interrupt would read the same.  (FlexTool asks
    for a JSON result file, which carries the status whatever the logging.)
    """
    parsed = _parse_gurobi_json(path) if path.is_file() else None
    if parsed is not None:
        if parsed.status in LIMIT_SHIM_STATUSES and parsed.mip_gap is None:
            parsed = parsed._replace(mip_gap=_percent(_GUROBI_GAP.search(stdout)))
        return parsed
    status, objective, primal = _parse_sol_text(path)
    if primal and _GUROBI_TIME_LIMIT.search(stdout):
        return _ParsedSolution("TIME_LIMIT", objective, primal, None, _percent(_GUROBI_GAP.search(stdout)))
    if primal:
        stop = _GUROBI_OTHER_STOP.search(stdout)
        if stop is not None:
            # Another limit (a MIP keeps its solution, the gap named) or an interrupt (rejected by name).
            return _ParsedSolution(
                _GUROBI_STOP_STATUS[stop.group(1).lower()], objective, primal, None,
                _percent(_GUROBI_GAP.search(stdout)),
            )
        if not _GUROBI_OPTIMAL.search(stdout):
            return _ParsedSolution("NO_STATUS", objective, primal, None)
    return _ParsedSolution(status, objective, primal, None)


def _parse_sol_text(
    path: Path,
) -> tuple[str, float | None, dict[str, float] | None]:
    """Parse a Gurobi / COPT ``.sol`` text file (``<name> <value>`` lines).

    Returns ``(status_str, objective, primal_dict)`` where ``status_str`` is
    ``"OPTIMAL"`` when there are values, else ``"OTHER"``.  A value line whose
    value does not parse raises :class:`SubprocessSolutionMismatch`.
    """
    if not path.is_file():
        return "OTHER", None, None
    objective: float | None = None
    primal: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                # Gurobi writes ``# Objective value = <v>``; COPT writes
                # ``# Objective value <v>`` (no ``=``) — accept either.
                m = re.search(r"[Oo]bjective\s+value\s*=?\s*([-\d.eE+inf]+)", line)
                if m:
                    try:
                        objective = float(m.group(1))
                    except ValueError:
                        objective = None
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    primal[parts[0]] = float(parts[1])
                except ValueError:
                    raise _unreadable(path, repr(line)) from None
    status = "OPTIMAL" if primal else "OTHER"
    return status, objective, (primal or None)


def _copt_status(stdout: str) -> str | None:
    """How a COPT solve ended, from its console log; ``None`` when the log does not say (logging off).

    A MIP's last ``MIP status`` line: ``solved`` is ``OPTIMAL``; ``stopped (time limit reached)`` is
    ``TIME_LIMIT``; ``stopped (node limit reached)`` ``NODE_LIMIT``; another ``stopped (...)`` is
    ``INTERRUPTED`` when it names an interrupt, else ``STOPPED``; ``infeasible`` / ``unbounded`` as named.  Else
    an LP's last ``Status:`` word (:data:`_COPT_LP_STATUS_NAMES`; another word, e.g. ``Numerical``, becomes
    ``NUMERICAL``).  Only ``OPTIMAL`` is optimal: a MIP stopped by its time or node limit keeps its solution (the
    limit rule of :mod:`flextool.engine.solve._acceptance`, every search limit); an LP at a limit, an interrupt and
    an unnamed stop are rejected by name.
    """
    mip = _COPT_MIP_STATUS.findall(stdout)
    if mip:
        text = mip[-1].lower()
        if text.startswith("solved"):
            return "OPTIMAL"
        if text.startswith("stopped"):
            if "time limit" in text:
                return "TIME_LIMIT"
            if "node limit" in text:
                return "NODE_LIMIT"
            return "INTERRUPTED" if "interrupt" in text else "STOPPED"
        if "infeasible or unbounded" in text:
            return "INF_OR_UNBD"
        if "infeasible" in text:
            return "INFEASIBLE"
        if "unbounded" in text:
            return "UNBOUNDED"
        return "OTHER"
    lp = _COPT_LP_STATUS.findall(stdout)
    if lp:
        word = lp[-1]
        return _COPT_LP_STATUS_NAMES.get(word.lower(), word.upper())
    return None


def _parse_copt_sol(path: Path, stdout: str = "", *, is_mip: bool = False) -> _ParsedSolution:
    """COPT's ``.sol`` has Gurobi's text layout and no status; the status comes from the console
    (:func:`_copt_status`).

    A status is kept with or without a solution file (COPT writes none when it has no solution), so a run
    without one is told why (``stopped at its time limit before finding a solution``).  Values with no status
    in the log (``Logging 0`` / ``LogToConsole 0``) are ``NO_STATUS``: how the solve ended is unknown, so the
    acceptance check rejects them.
    """
    _, objective, primal = _parse_sol_text(path)
    status = _copt_status(stdout)
    if status is None:
        return _ParsedSolution("NO_STATUS" if primal else "OTHER", objective, primal, None)
    gap = _percent(_COPT_GAP.search(stdout)) if primal and status in LIMIT_SHIM_STATUSES else None
    return _ParsedSolution(status, objective if primal else None, primal, None, gap)


#: CPLEX ``solutionStatusValue`` codes (``CPX_STAT_*`` for LP, ``CPXMIP_*`` for MIP; the CPLEX reference manual,
#: "Solution status codes"), read first.  A limit or an abort is never optimal: a MIP with a solution at a time,
#: node, solution or iteration limit keeps it (the limit rule of :mod:`flextool.engine.solve._acceptance`, every
#: search limit); an LP at a limit, an objective-limit abort (12 / 21 / 22, LP only) and an interrupt are rejected
#: by name.  (128 / 130 are the populate codes, unused by FlexTool and not verified here.)
#: "Optimal with unscaled infeasibilities" (5, 115) breaks the feasibility tolerances once unscaled, and an
#: "unbounded optimal face" (20, barrier without crossover) returns an interior point of an unbounded face, not a
#: vertex: neither is a certified optimum, and FlexTool has no diagnostics of a solver run as a program to verify
#: one, so both are rejected (as HiGHS' uncertified ``kUnknown`` is without diagnostics that show a feasible
#: primal).  A code not listed falls back to the phrase table.
_CPLEX_STATUS_CODES: Mapping[int, str] = {
    1: "OPTIMAL", 101: "OPTIMAL", 102: "OPTIMAL", 128: "OPTIMAL", 129: "OPTIMAL",
    2: "UNBOUNDED", 118: "UNBOUNDED",
    3: "INFEASIBLE", 103: "INFEASIBLE",
    4: "INF_OR_UNBD", 119: "INF_OR_UNBD",
    5: "OPTIMAL_INFEASIBLE", 115: "OPTIMAL_INFEASIBLE",
    20: "OPTIMAL_FACE_UNBOUNDED",
    6: "NUMERIC",
    10: "ITERATION_LIMIT",
    11: "TIME_LIMIT", 25: "TIME_LIMIT", 107: "TIME_LIMIT", 108: "TIME_LIMIT", 131: "TIME_LIMIT", 132: "TIME_LIMIT",
    12: "OBJECTIVE_LIMIT", 21: "OBJECTIVE_LIMIT", 22: "OBJECTIVE_LIMIT",
    13: "INTERRUPTED", 113: "INTERRUPTED", 114: "INTERRUPTED",
    104: "SOLUTION_LIMIT", 130: "SOLUTION_LIMIT",
    105: "NODE_LIMIT", 106: "NODE_LIMIT",
    111: "MEM_LIMIT", 112: "MEM_LIMIT",
}

#: CPLEX ``solutionStatusString`` phrases, checked in order (``CPXgetstatstring``), for a file without a known
#: ``solutionStatusValue``.  An unrecognised string stays ``OTHER`` (rejected, naming the solver status).
_CPLEX_STATUS_PHRASES: tuple[tuple[str, str], ...] = (
    ("non-optimal", "OTHER"),
    ("nonoptimal", "OTHER"),
    ("unscaled infeasibilities", "OPTIMAL_INFEASIBLE"),   # "[integer] optimal with unscaled infeasibilities"
    ("face unbounded", "OPTIMAL_FACE_UNBOUNDED"),         # "optimal face unbounded"
    ("time limit", "TIME_LIMIT"),          # also "deterministic time limit exceeded"
    ("node limit", "NODE_LIMIT"),
    ("solution limit", "SOLUTION_LIMIT"),
    ("iteration limit", "ITERATION_LIMIT"),
    ("memory limit", "MEM_LIMIT"),
    ("abort", "INTERRUPTED"),
    ("infeasible or unbounded", "INF_OR_UNBD"),
    ("optimal", "OPTIMAL"),                # "optimal", "integer optimal solution", "integer optimal, tolerance"
    ("infeasible", "INFEASIBLE"),
    ("unbounded", "UNBOUNDED"),
)

#: The interactive optimizer's line for a solve stopped by a time limit (``Time limit exceeded, no solution.``,
#: ``Deterministic time limit exceeded``): the reason when CPLEX wrote no solution file.
_CPLEX_TIME_LIMIT_TEXT = re.compile(r"time limit exceeded", re.IGNORECASE)


def _cplex_status(status_str: str, status_value: int | None = None) -> str:
    """The status of a CPLEX solution header: its ``solutionStatusValue`` when known
    (:data:`_CPLEX_STATUS_CODES`), else its ``solutionStatusString`` (lower case); ``OTHER`` when neither is
    recognised or both are empty."""
    if status_value is not None and status_value in _CPLEX_STATUS_CODES:
        return _CPLEX_STATUS_CODES[status_value]
    for phrase, status in _CPLEX_STATUS_PHRASES:
        if phrase in status_str:
            return status
    return "OTHER"


def _parse_cplex_sol(path: Path, stdout: str = "", *, is_mip: bool = False) -> _ParsedSolution:
    """Parse CPLEX XML ``.sol`` via :mod:`xml.etree.ElementTree`; the gap of a
    MIP stopped by a limit comes from the console (``gap = ..., X%``).

    CPLEX writes no file without a solution; a console that says ``time limit exceeded`` then gives
    ``TIME_LIMIT`` (no solution), so the run is told it stopped at its limit.
    """
    if not path.is_file():
        return _ParsedSolution("TIME_LIMIT" if _CPLEX_TIME_LIMIT_TEXT.search(stdout) else "OTHER", None, None, None)
    try:
        tree = ET.parse(path)
    except ET.ParseError:
        return _ParsedSolution("OTHER", None, None, None)
    root = tree.getroot()
    if root.tag == "CPLEXSolutions":
        children = list(root)
        if not children:
            return _ParsedSolution("OTHER", None, None, None)
        root = children[0]
    objective: float | None = None
    status = "OTHER"
    status_str = ""
    header = root.find("header")
    if header is not None:
        obj_str = header.get("objectiveValue")
        if obj_str is not None:
            try:
                objective = float(obj_str)
            except ValueError:
                pass
        status_str = (header.get("solutionStatusString") or "").strip().lower()
        try:
            status_value: int | None = int(header.get("solutionStatusValue") or "")
        except ValueError:
            status_value = None
        status = _cplex_status(status_str, status_value)
        if status_value is not None:
            status_str = status_str or str(status_value)
    primal: dict[str, float] = {}
    vars_el = root.find("variables")
    if vars_el is not None:
        for v in vars_el.findall("variable"):
            name = v.get("name")
            val_str = v.get("value")
            if name is None or val_str is None:
                raise _unreadable(path, f"variable {name!r} without a name or value")
            try:
                primal[name] = float(val_str)
            except ValueError:
                raise _unreadable(path, f"variable {name!r} value {val_str!r}") from None
    dual: dict[str, float] = {}
    cons_el = root.find("linearConstraints")
    if cons_el is not None:
        for c in cons_el.findall("constraint"):
            name = c.get("name")
            dual_str = c.get("dual")
            if name is None or dual_str is None:   # a MIP solution has no duals
                continue
            try:
                dual[name] = float(dual_str)
            except ValueError:
                raise _unreadable(path, f"constraint {name!r} dual {dual_str!r}") from None
    if status == "OTHER" and primal and not status_str:
        # A file without a status string: the values are all there is to go on.
        status = "OPTIMAL"
    gaps = _CPLEX_GAP.findall(stdout) if status in LIMIT_SHIM_STATUSES else []
    gap = None
    if gaps:
        try:
            gap = float(gaps[-1]) / 100.0
        except ValueError:
            gap = None
    return _ParsedSolution(status, objective, (primal or None), (dual or None), gap)


def _parse_xpress_sol(path: Path, stdout: str = "", *, is_mip: bool = False) -> _ParsedSolution:
    """Parse the Xpress solution written by :func:`_xpress_script`.

    We force Xpress to emit the MPS-like **SLX** solution (name-based,
    whitespace-safe) for the primal plus the **print** solution for the
    objective — rather than the default ``writesol`` output, which is an
    index-based ``.asc``/``.hdr`` CSV pair carrying no usable name→value
    mapping.  Xpress appends ``.slx`` / ``.prt`` to the base path passed
    to ``writeslxsol`` / ``writeprtsol``, so look for those next to
    *path* (with a couple of fallbacks for console-version differences).

    SLX body lines look like ``  C C0000001   10`` (indicator, name,
    value); the print solution carries one
    ``Objective function value is <v>`` line.

    A MIP (*is_mip*) is judged by its log (:func:`_xpress_mip_status`), never by the print solution: its values
    are used only when the log shows an integer solution.
    """
    def _first_existing(cands: list[Path]) -> Path | None:
        for c in cands:
            if c.is_file():
                return c
        return None

    primal: dict[str, float] = {}
    slx = _first_existing(
        [Path(str(path) + ".slx"), path, path.with_suffix(".slx")]
    )
    if slx is not None:
        for raw in slx.read_text(encoding="utf-8").splitlines():
            parts = raw.split()
            # Data rows end in a generic column name and its value; the other lines (``NAME <problem>``,
            # ``ENDATA``) are headers, whatever their last token.
            if len(parts) < 2 or _generic_col_id(parts[-2]) is None:
                continue
            try:
                primal[parts[-2]] = float(parts[-1])
            except ValueError:
                raise _unreadable(slx, repr(raw)) from None

    objective: float | None = None
    unfinished = False
    prt = _first_existing(
        [Path(str(path) + ".prt"), path.with_suffix(".prt")]
    )
    if prt is not None:
        prt_text = prt.read_text(encoding="utf-8")
        # ``Problem is unfinished`` (the print solution's statistics) where a
        # finished solve says ``Optimal solution found``.
        unfinished = "Problem is unfinished" in prt_text
        m = re.search(
            r"[Oo]bjective\s+function\s+value\s+is\s+([-\d.eE+]+)",
            prt_text,
        )
        if m:
            try:
                objective = float(m.group(1))
            except ValueError:
                objective = None

    if is_mip:
        return _xpress_mip_result(stdout, primal, objective)
    if not primal:
        status = "OTHER"
    elif _XPRESS_TIME_LIMIT.search(stdout):
        status = "TIME_LIMIT"
    elif unfinished:
        status = "UNFINISHED"
    else:
        status = "OPTIMAL"
    return _ParsedSolution(status, objective, (primal or None), None)


def _last_float(pattern: "re.Pattern[str]", text: str) -> float | None:
    """The number of *pattern*'s last match in *text*, else ``None``."""
    found = pattern.findall(text)
    if not found:
        return None
    try:
        return float(found[-1])
    except ValueError:
        return None


def _xpress_mip_status(stdout: str) -> str:
    """How an Xpress MIP search ended, from its log (library-verified wording, see :data:`_XPRESS_MIP_STOP`).

    ``Problem is integer infeasible`` → ``INFEASIBLE``; ``Problem is unbounded`` → ``UNBOUNDED`` (the log also
    says ``*** Search completed ***``); a ``STOPPING - <limit> limit reached`` line → that limit's status; ``*** Search completed ***`` → ``OPTIMAL``; any other ``*** Search unfinished ***`` →
    ``UNFINISHED``; a log with none of these → ``OTHER``.
    """
    if _XPRESS_INTEGER_INFEASIBLE.search(stdout):
        return "INFEASIBLE"
    if _XPRESS_UNBOUNDED.search(stdout):
        return "UNBOUNDED"
    stops = _XPRESS_MIP_STOP.findall(stdout)
    if stops:
        return _XPRESS_MIP_STOP_STATUS[stops[-1]]
    if _XPRESS_TIME_LIMIT.search(stdout):
        return "TIME_LIMIT"
    if _XPRESS_SEARCH_UNFINISHED.search(stdout):
        return "UNFINISHED"
    if _XPRESS_SEARCH_COMPLETED.search(stdout):
        return "OPTIMAL"
    return "OTHER"


def _xpress_mip_result(stdout: str, primal: dict[str, float], prt_objective: float | None) -> _ParsedSolution:
    """The result of an Xpress MIP: the SLX values count only when the log shows an integer solution
    (``Number of solutions found`` above 0, or a ``Final MIP objective`` line).  Without one the SLX file holds
    the LP relaxation (or nothing), so there is no solution and the run stops.  The objective is the log's
    ``Final MIP objective`` (full precision), else the print solution's; the relative gap of a search stopped by
    a limit is ``|objective - bound| / max(|objective|, |bound|)`` (Xpress' ``MIPRELSTOP`` measure) from the
    log's final objective and bound."""
    status = _xpress_mip_status(stdout)
    final_objective = _last_float(_XPRESS_FINAL_OBJECTIVE, stdout)
    counts = _XPRESS_MIP_SOLUTIONS.findall(stdout)
    has_solution = (int(counts[-1]) > 0) if counts else final_objective is not None
    if status in ("INFEASIBLE", "UNBOUNDED") or not has_solution or not primal:
        if status in ("OPTIMAL", "OTHER"):
            status = "NO_INTEGER_SOLUTION"
        return _ParsedSolution(status, None, None, None)
    objective = final_objective if final_objective is not None else prt_objective
    gap = None
    bound = _last_float(_XPRESS_FINAL_BOUND, stdout)
    if status in LIMIT_SHIM_STATUSES and objective is not None and bound is not None:
        scale = max(abs(objective), abs(bound))
        gap = abs(objective - bound) / scale if scale > 0.0 else 0.0
    return _ParsedSolution(status, objective, primal, None, gap)


#: Each parser takes ``(path, stdout, *, is_mip)``; only Xpress' reads *is_mip* (its print solution cannot tell
#: how a MIP search ended).
_PARSERS = {
    "gurobi": _parse_gurobi_sol,
    "cplex": _parse_cplex_sol,
    "xpress": _parse_xpress_sol,
    "copt": _parse_copt_sol,
}


# Phrases of a licence *failure* in the solvers' output.  A bare mention of
# "license" is not one: every Gurobi run prints a banner such as ``Using
# license file /opt/gurobi/gurobi.lic`` or ``Restricted license - for
# non-production use only - expires 2027-11-24``, so an infeasible or
# otherwise failed solve would be misreported as a licensing problem.
# ``licen[cs]e`` accepts both spellings; matched case-insensitively.
_LICENSE_ERROR_PATTERNS = tuple(re.compile(p, re.IGNORECASE) for p in (
    # Gurobi "No Gurobi license found", CPLEX "no license found", Xpress/COPT "No license found"
    r"\bno\s+(?:valid\s+)?(?:\w+\s+)?licen[cs]e\s+(?:file\s+)?(?:was\s+)?found",
    # "license expired", "license has expired", "licence is expired" (not the banner's "expires <date>")
    r"\blicen[cs]e\s+(?:has\s+|is\s+)?expired",
    # Gurobi "License not valid", "Request denied: license not valid", "license is not valid for this host"
    r"\blicen[cs]e\b[^\n]{0,60}?\bnot\s+valid",
    r"\binvalid\s+licen[cs]e",
    # "Failed to obtain license", "Unable to check out license", "Failed to set up a license", "Fail to ..."
    r"\b(?:failed|fail|unable|cannot|could\s+not)\s+(?:to\s+)?(?:obtain|get|set\s+up|find|locate|open|read|"
    r"check\s*out|validate|verify|initiali[sz]e)\s+(?:a\s+|the\s+|any\s+)?(?:\w+\s+)?licen[cs]e",
    # "license error", "licensing error", "license check failed", "license not found", "licence unavailable"
    r"\blicen[cs](?:e|ing)\s+(?:error|failure|failed|check\s+failed|not\s+found|unavailable|denied|problem)",
    # Gurobi size-limited (pip) licence / CPLEX Community Edition limits
    r"\bsize-limited\s+licen[cs]e",
    r"\bpromotional\s+version",
    # Gurobi "HostID mismatch"
    r"\bhostid\s+mismatch",
    # Gurobi token server / Web License Service
    r"\bno\s+tokens?\s+(?:available|left)",
    r"\b(?:connect|contact)\w*\s+(?:to\s+)?(?:the\s+)?token\s+server",
    r"\btoken\s+server\b[^\n]{0,60}?\b(?:error|unavailable|refused|failed|not\s+respond)",
    r"\bweb\s+licen[cs]e\s+service\b[^\n]{0,60}?\b(?:error|failed|unavailable|denied|invalid|expired)",
))


def _looks_like_license_error(*texts: str) -> bool:
    """Whether the solver output reports a licence failure (not merely mentions a licence)."""
    blob = "\n".join(t for t in texts if t)
    return any(p.search(blob) for p in _LICENSE_ERROR_PATTERNS)


#: A result-file status without a solution, and how the error names it.
_NO_SOLUTION_REASONS = {
    "INFEASIBLE": "is infeasible",
    "UNBOUNDED": "is unbounded",
    "INF_OR_UNBD": "is infeasible or unbounded",
    "TIME_LIMIT": "stopped at its time limit before finding a solution",
    "ITERATION_LIMIT": "stopped at its iteration limit before finding a solution",
    "NODE_LIMIT": "stopped at its node limit before finding a solution",
    "SOLUTION_LIMIT": "stopped at its solution limit before finding a solution",
    "WORK_LIMIT": "stopped at its work limit before finding a solution",
    "USER_OBJ_LIMIT": "stopped at its objective limit (BestObjStop or BestBdStop) before finding a solution",
    "CUTOFF": "found no solution better than its objective cutoff (Cutoff)",
    "OBJECTIVE_LIMIT": "stopped at an objective limit before finding a solution",
    "MEM_LIMIT": "stopped at its memory limit before finding a solution",
    "INTERRUPTED": "was interrupted before finding a solution",
    "UNFINISHED": "stopped unfinished before finding a solution",
    "NO_INTEGER_SOLUTION": (
        "found no integer solution (its log shows none; FlexTool reads how a MIP search ended from the Xpress log, "
        "which needs the controls OUTPUTLOG 1 and MIPLOG other than 0)"
    ),
}


def _is_sparse_result(solver_name: str, sol_path: Path) -> bool:
    """Whether the result file lists only the non-zero values: Xpress' SLX solution (its reader sets an absent
    column to zero) and a Gurobi JSON result file.  The other formats (Gurobi and COPT ``.sol`` text, CPLEX XML) list
    every column."""
    if solver_name == "xpress":
        return True
    if solver_name != "gurobi" or not sol_path.is_file():
        return False
    with sol_path.open("rb") as fh:
        return fh.read(64).lstrip().startswith(b"{")


def _warn_unknown_gurobi_parameters(
    output: str,
    option_layers: Mapping[str, str] | None,
    solve_name: str,
    logger: logging.Logger | None,
) -> None:
    """One warning for the ``Unknown parameter: '<name>' (ignored)`` lines of ``gurobi_cl``, naming each parameter
    and where it was set; each parameter is named once per run (every roll of a rolling solve passes the same
    options).  Gurobi solves on without them.  The lines are part of Gurobi's console log, so they are not seen
    when the log is off (``LogToConsole 0`` / ``OutputFlag 0``)."""
    from flextool.engine._behaviour_changes import mark_once

    names = [n for n in dict.fromkeys(_GUROBI_UNKNOWN_PARAMETER.findall(output))
             if mark_once(("gurobi_unknown_parameter", n))]
    if not names:
        return
    from flextool.engine.solve._solver_dispatch import commercial_option_key

    layers = {commercial_option_key("gurobi", k): v for k, v in (option_layers or {}).items()}
    log = logger or logging.getLogger(__name__)
    listed = []
    for name in names:
        where = layers.get(commercial_option_key("gurobi", name))
        listed.append(f"{name!r}" + (f" (set in {where})" if where else ""))
    log.warning(
        "Gurobi does not know the parameter%s %s and solved solve %s without %s. Check the spelling against the "
        "Gurobi parameter list.", "s" if len(names) > 1 else "", ", ".join(listed), solve_name,
        "them" if len(names) > 1 else "it",
    )
