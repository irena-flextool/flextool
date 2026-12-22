"""Solver option rules that need no engine: reading the option lines of a ``<solver>.opt`` text, the solvers'
name forms and the CPLEX ``set`` rule.

The engine (:mod:`flextool.engine.solve._solver_dispatch`, :mod:`flextool.engine.solve._subprocess_solve`) uses
the line readers, the CPLEX ``set`` rule and the name keys (:func:`commercial_option_key`).  Which options name a
file or folder or another computer comes from FlexTool's list of each solver's parameters (item 240 B1), in the
engine (:func:`flextool.engine.solve._solver_dispatch.is_path_option` / ``is_server_option``): a run, the project
import screen and the project export's privacy screen
(:func:`flextool.engine.solve._solver_dispatch.screen_solver_option_file`) all read that one table.
"""
from __future__ import annotations

#: The UTF-8 byte order mark as a character: some Windows editors write it at the start of a text file.
_BOM = "\ufeff"


def _without_bom(text: str) -> str:
    """*text* without a leading byte order mark, which would otherwise become part of the first option's name."""
    return text[1:] if text.startswith(_BOM) else text


def highs_opt_lines(text: str) -> list[tuple[int, str, str]]:
    """``(line number, key, value)`` of every option line of a ``highs.opt`` text, in file order (a leading
    UTF-8 byte order mark ignored)."""
    out: list[tuple[int, str, str]] = []
    for lineno, line in enumerate(_without_bom(text).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            continue
        key, _, val = stripped.partition("=")
        out.append((lineno, key.strip(), val.strip()))
    return out



def native_opt_lines(text: str) -> list[tuple[int, str, str]]:
    """``(line number, name, value)`` of every parameter line of a native ``.opt`` text (Gurobi, CPLEX, Xpress,
    COPT: ``name value``, the value the last word), in file order; blank lines and ``#`` comments skipped, a
    leading UTF-8 byte order mark ignored.  A line of one word is a name without a value: its value is ``""``,
    which ``_solver_dispatch.validate_solver_option`` refuses (it is not skipped without a word)."""
    out: list[tuple[int, str, str]] = []
    for lineno, raw in enumerate(_without_bom(text).splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if " " not in line and "\t" not in line:
            out.append((lineno, line, ""))
            continue
        name, value = line.rsplit(maxsplit=1)
        out.append((lineno, name.strip(), value.strip()))
    return out


def commercial_option_key(solver: str, name: str) -> str:
    """The comparison key of a commercial parameter name: one key for every spelling the solver reads as the
    same parameter, so that the file-path filter and the merge of the layers match what the solver does.

    Every solver: case-folded, runs of whitespace collapsed.  CPLEX: ``.`` read as a space.  Gurobi: ``_``
    after the first character removed (the Gurobi library (``GRBsetparam``, 13.0.2) reads ``Log_File``,
    ``LOG_FILE`` and ``M_I_P_Gap`` as ``LogFile`` / ``MIPGap``, but refuses a leading ``_``; it ignores no
    other character).  Xpress: one leading ``xprs_`` removed (the library's control lookup, xpress 46.01.02,
    reads ``XPRS_MAXTIME`` / ``xprs_maxtime`` as ``MAXTIME``, but not ``XPRS_XPRS_MAXTIME`` or ``XPRSMAXTIME``).
    COPT (coptpy 8.0.4) only ignores case; HiGHS names are exact.
    """
    key = str(name).strip()
    if solver == "cplex":
        key = key.replace(".", " ")
    key = " ".join(key.split()).casefold()
    if solver == "gurobi":
        key = key[:1] + key[1:].replace("_", "")
    elif solver == "xpress" and key.startswith("xprs_"):
        key = key[len("xprs_"):]
    return key


#: CPLEX: the Interactive Optimizer command FlexTool puts before every ``cplex.opt`` line (``set <name> <value>``).
_CPLEX_SET_WORD = "set"


def _option_key(solver: str, name: str) -> str:
    """The name as *solver* reads it: :func:`commercial_option_key`; HiGHS lower case (a superset of its exact
    names, so that no spelling slips past the database check)."""
    return str(name).strip().casefold() if solver == "highs" else commercial_option_key(solver, name)


def cplex_set_word_problem(solver: str, name: object) -> str | None:
    """Why a CPLEX option *name* that starts with the word ``set`` (``set lpmethod``, ``set lo``) cannot be used,
    else ``None``.  FlexTool writes each option as ``set <name> <value>``, so the line would reach CPLEX as
    ``set set ...``, which CPLEX refuses; no CPLEX parameter name starts with ``set``."""
    if solver != "cplex":
        return None
    words = " ".join(str(name).replace(".", " ").split()).casefold().split(" ")
    if words[0] != _CPLEX_SET_WORD:
        return None
    return ("starts with 'set', which FlexTool writes itself (the line would reach CPLEX as 'set set ...'); "
            "write the parameter name without it")


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


__all__ = [
    "commercial_option_key",
    "cplex_set_word_problem",
    "highs_opt_lines",
    "native_opt_lines",
]
