"""The checks of a solver option's name and value from every source (:func:`validate_solver_option`), the input
database's limits (:func:`check_database_solver_option`: FlexTool's list of each solver's parameters, path,
server and settings-file options), FlexTool 3 HiGHS settings on a commercial solve, the warning about an
unlisted name from the run's own files, and the type FlexTool's list gives a name.

Part of :mod:`flextool.engine.solve._solver_dispatch` (see the package docstring)."""
from __future__ import annotations

import logging
import re
from pathlib import Path

from flextool._solver_option_rules import cplex_set_word_problem
from flextool.engine.solve import _solver_catalogue
from flextool.engine.solve._solver_catalogue import (
    CPLEX_PATH_FIRST_WORDS,
    PATH_NAME_WORDS,
    SERVER_PREFIXES,
    Entry,
    catalogue_key,
    commercial_option_key,
    cplex_full_names,
    highs_live_type,
    rule_class,
    suggest,
)
from flextool.engine.solve._solver_dispatch._common import FlexToolUserError


# ---------------------------------------------------------------------------
# Solver option names and values (item 236 A1)
# ---------------------------------------------------------------------------
#
# Every option that reaches a solver (an option file, the solve's
# ``solver_mip_gap`` / ``solver_arguments``, the run's flags and environment
# variables) is checked here before the solve starts.  CPLEX, Xpress and COPT
# get their options as lines of a command script, Gurobi as ``Name=value``
# arguments and HiGHS (``--save-memory``) as lines of an option file, so a
# line break, separator or space in a name or value could add commands or
# address another parameter.  Such an option is refused, never cleaned up.

#: An option name: a letter, then letters, digits, ``_`` and ``.``.
_OPTION_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.]*")
#: CPLEX also takes its interactive spelling: such words separated by single spaces (``mip tolerances mipgap``).
_CPLEX_OPTION_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.]*(?: [A-Za-z][A-Za-z0-9_.]*)*")
#: An option value: a number (``-1``, ``1e-4``, ``inf``) or one word; ``/``, ``\`` and ``:`` let a path through.
_OPTION_VALUE = re.compile(r"[A-Za-z0-9_.+\-/\\:]*")
_OPTION_NAME_MAX = 64
_OPTION_VALUE_MAX = 255
#: CPLEX parameters whose value is text, as :func:`commercial_option_key` forms: the string parameters of FlexTool's
#: CPLEX list (``Cplex().parameters``'s four and the Interactive Optimizer's ``logfile`` and ``distmip config``).
#: Every other CPLEX parameter takes a number.
_CPLEX_TEXT_PARAMETERS = frozenset(
    key for key, entry in _solver_catalogue.load("cplex").entries.items() if entry.type == "string"
)
#: Words that may stand for a switch's value (the Interactive Optimizer's yes / no and the like); no CPLEX parameter
#: name has these words, so such a value cannot be the missing last word of a name.
_CPLEX_SWITCH_WORDS = frozenset({"yes", "no", "y", "n", "on", "off", "true", "false"})


def _describe_character(ch: str) -> str:
    """Plain words for a refused character."""
    if ch in "\n\r\x0b\x0c\x1c\x1d\x1e\x85  ":
        return "a line break"
    if ch.isspace():
        return "a space"
    if not ch.isprintable():
        return f"a control character ({ch!r})"
    if ch in "'\"`":
        return "a quote"
    return f"the character {ch!r}"


def _short(text: str, limit: int = 80) -> str:
    """``repr`` of *text*, cut to *limit* characters (a message names hidden characters but stays one line)."""
    shown = repr(text)
    return shown if len(shown) <= limit else shown[: limit - 3] + "..."


def _cplex_value_is_a_name_word(name: str, value: str) -> bool:
    """Whether the CPLEX line ``<name> <value>`` reads as a parameter name without its value.

    ``mip tolerances mipgap`` (no value) reads as parameter ``mip tolerances`` with the value ``mipgap``, and the
    Interactive Optimizer then takes the script's next line as the value.  Every CPLEX parameter but
    :data:`_CPLEX_TEXT_PARAMETERS` takes a number (or a switch word), so a value that could be the last word of a
    parameter name (a letter, then letters, digits, ``_`` and ``.``) means the value is missing.  A text parameter
    is recognised also abbreviated, as CPLEX accepts.
    """
    if (
        _OPTION_NAME.fullmatch(value) is None or _is_number(value) or value.casefold() in _CPLEX_SWITCH_WORDS
    ):
        return False
    words = commercial_option_key("cplex", name).split(" ")
    return not any(
        len(words) == len(full.split(" ")) and all(f.startswith(w) for w, f in zip(words, full.split(" ")))
        for full in _CPLEX_TEXT_PARAMETERS
    )


def _cplex_group_members(name: str) -> list[str]:
    """The listed CPLEX parameters of which *name* names a group: every word of *name* abbreviates the same word
    of the parameter, which has more words (``mip tolerances`` -> ``mip tolerances mipgap``, ...).  Empty when
    *name* is a listed parameter or abbreviates one of as many words (then it is a parameter name, checked as
    such).  The Interactive Optimizer answers ``set <group> <value>`` with a prompt for the parameter, which takes
    the script's next line, so a group is refused from every source (item 240 review b1 F6)."""
    catalogue = _solver_catalogue.load("cplex")
    key = commercial_option_key("cplex", name)
    if not key or key in catalogue.entries:
        return []
    words = key.split(" ")
    members: list[str] = []
    for full in catalogue.entries:
        full_words = full.split(" ")
        if len(full_words) >= len(words) and all(f.startswith(w) for w, f in zip(words, full_words)):
            if len(full_words) == len(words):
                return []
            members.append(full)
    return sorted(members)


def validate_solver_option(solver: str, name: object, value: object, where: str) -> None:
    """Refuse a solver option whose *name* or *value* could change the solver's command script or arguments.

    *where* names the source in the message: the option file and its line, ``solver_arguments of solve X``,
    ``solver_mip_gap of solve X`` or the flag / environment variable.  Raises :class:`FlexToolUserError`.
    Booleans and ``None`` pass; other numbers are checked as their text.  A text value must not be empty (an
    option-file line without a value arrives here as an empty value): CPLEX would read the script's next line as
    the value, Gurobi and Xpress dropped it, and HiGHS' option-file reader (the ``--save-memory`` solve before
    item 240 B4) refuses it.  A CPLEX value must not be a word where CPLEX expects a number
    (:func:`_cplex_value_is_a_name_word`).
    """
    if value is None or isinstance(value, bool):
        value_text = ""
    else:
        value_text = str(value)
    name_text = str(name)
    name_rule = _CPLEX_OPTION_NAME if solver == "cplex" else _OPTION_NAME
    problem: str | None = None
    if not name_text:
        problem = "the name is empty"
    elif len(name_text) > _OPTION_NAME_MAX:
        problem = f"the name is longer than {_OPTION_NAME_MAX} characters"
    elif name_rule.fullmatch(name_text) is None:
        bad = next(
            (ch for ch in name_text if not re.fullmatch(r"[A-Za-z0-9_.]", ch) and not (solver == "cplex" and ch == " ")),
            None,
        )
        if bad is not None:
            problem = f"the name contains {_describe_character(bad)}"
        elif not name_text[0].isalpha():
            problem = "the name does not start with a letter"
        else:
            problem = "the name's words are not separated by single spaces, each starting with a letter"
    elif isinstance(value, str) and not value.strip():
        problem = "the value is empty or missing"
    elif (set_word := cplex_set_word_problem(solver, name_text)) is not None:
        problem = f"the name {set_word}"
    elif len(value_text) > _OPTION_VALUE_MAX:
        problem = f"the value is longer than {_OPTION_VALUE_MAX} characters"
    elif _OPTION_VALUE.fullmatch(value_text) is None:
        bad = next(ch for ch in value_text if not re.fullmatch(r"[A-Za-z0-9_.+\-/\\:]", ch))
        problem = f"the value contains {_describe_character(bad)}"
    elif value_text.endswith("\\"):
        # A console that reads Tcl (Xpress) joins a line ending in a backslash with the next command.
        problem = "the value ends with a backslash"
    elif solver == "cplex" and _cplex_value_is_a_name_word(name_text, value_text):
        problem = (
            f"the value is missing: {_short(name_text + ' ' + value_text)} reads as a parameter name, since every "
            "CPLEX parameter except " + ", ".join(sorted(_CPLEX_TEXT_PARAMETERS)) + " takes a number or a switch word"
        )
    elif solver == "cplex" and (members := _cplex_group_members(name_text)):
        problem = (
            f"{_short(name_text)} is a group of CPLEX parameters, not a parameter (it holds "
            + ", ".join(repr(m) for m in members[:3]) + (", ..." if len(members) > 3 else "")
            + "); the Interactive Optimizer would ask which one and take the script's next line as the answer, "
            "so name the parameter in full"
        )
    if problem is None:
        return
    name_rule_text = (
        "letters, digits, '_' and '.' (CPLEX: such words separated by single spaces)"
        if solver == "cplex" else "letters, digits, '_' and '.', starting with a letter"
    )
    raise FlexToolUserError(
        f"Refusing {solver} option {_short(name_text)} (value {_short(value_text)}) from {where}: {problem}. "
        f"A solver option name is {name_rule_text}; a value is a number or one word of letters, digits and "
        "'_ . + - / \\ :' (no spaces, quotes, ';', '#', '=', line breaks or a backslash at the end). "
        "Correct the option there and run again."
    )


# ---------------------------------------------------------------------------
# Options from the input database (item 236, owner decision 2026-11-12, option b)
# ---------------------------------------------------------------------------
#
# Trust follows the source.  The run's own machine is trusted: the
# ``solver_config/<solver>.opt`` files, the flags and the environment
# variables keep full paths and server settings.  The input database is not:
# a database can come from someone else, so a solve's ``solver_arguments``
# (and ``solver_mip_gap``) may not point a solver at a file outside the solve's
# work folder or at another machine.  An option that names a file, folder or
# path takes only a plain file name there, which lands in the solve's work
# folder (:func:`solver_workspace`); a Gurobi server / cloud / licence option and
# an Xpress remote-solving control are refused.  No option of the five solvers starts another program: FlexTool
# passes options only as ``set`` / ``setControl`` lines or ``Name=value``
# arguments, so the server options are the only other way out.  Both kinds are
# refused, never cleaned up; the general check (:func:`validate_solver_option`)
# applies to every source.
#
# Item 240 B1: the database may set only the parameters in FlexTool's list of the
# solver's parameters (:mod:`._solver_catalogue`), each with its class (``plain``,
# ``file``, ``local_only``, ``flextool``).  Any other name is refused with the
# closest listed one, unless this computer allows unlisted names
# (:mod:`flextool._local_solver_settings`); then the name rules below decide.
# HiGHS names that the installed HiGHS knows as a number or a switch pass too.

#: Words in an option name that mark a file, folder or path option (``LogFile``, ``workdir``, ``TUNEROUTPUTPATH``).
_PATH_NAME_WORDS = PATH_NAME_WORDS
#: CPLEX: a name whose first word is one of these is a path option too (``read`` / ``write`` commands).
_CPLEX_PATH_FIRST_WORDS = CPLEX_PATH_FIRST_WORDS


def _catalogue_keys(solver: str, *classes: str, reason: str | None = None, kind: str | None = None) -> frozenset[str]:
    entries = _solver_catalogue.load(solver).entries.values()
    return frozenset(
        e.key for e in entries
        if e.cls in classes and (reason is None or e.reason == reason) and (kind is None or e.type == kind)
    )


#: The file, folder and path options of each solver (FlexTool's solver lists, item 240 B1: class ``file``,
#: Gurobi's ``ResultFile`` and the setting-file options, class ``local_only`` with reason ``settings``), as
#: :func:`commercial_option_key` forms.  The name rule (:data:`_PATH_NAME_WORDS`) and these lists are the rule for
#: a name that is not listed, when this computer allows such names.
_PATH_OPTIONS: dict[str, frozenset[str]] = {
    s: _catalogue_keys(s, "file", "flextool") | _catalogue_keys(s, "local_only", reason="settings")
    for s in _solver_catalogue.SOLVERS
}
#: HiGHS' options whose value is a file name (``log_file``, ``solution_file``, ...): a plain file name from the
#: database becomes a path in the solve's work folder (the in-process HiGHS solve runs in the run's current folder).
_HIGHS_FILE_NAME_OPTIONS = _catalogue_keys("highs", "file", kind="string")

#: Options that connect the solver to another machine or carry its credentials (FlexTool's solver lists: class
#: ``local_only``, reason ``remote``), as :func:`commercial_option_key` forms.  Gurobi: Compute Server, Cluster
#: Manager, Instant Cloud, Web License Service, token server and distributed workers.  Xpress: the ``COMPUTE...``
#: controls of remote solving through the Insight Compute interface.  CPLEX: the Interactive Optimizer's
#: ``distmip config``.  COPT and HiGHS list none.
_SERVER_OPTIONS: dict[str, frozenset[str]] = {
    s: keys for s in _solver_catalogue.SOLVERS if (keys := _catalogue_keys(s, "local_only", reason="remote"))
}
#: A name with one of these prefixes is a server option too (a later solver version's new ones).
_SERVER_OPTION_PREFIXES: dict[str, tuple[str, ...]] = SERVER_PREFIXES

#: A plain file name: ASCII letters, digits, ``_ . + -``, starting with a letter, digit or ``_``.
_PLAIN_FILE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+\-]*")

#: Files a solver reads by itself from the folder it runs in, as lower case names.  Every solver runs in the same
#: work folder (``solve_data/subprocess``), so a file one solve writes there under such a name would set up the
#: next solve: ``gurobi.env`` (Gurobi's parameter file, read at start), ``license.dat`` / ``license.key`` /
#: ``client.ini`` (COPT's licence and its floating-licence or cluster client settings, coptpy 8.0.4),
#: ``xpauth.xpr`` and ``nethasp.ini`` (Xpress's licence file and its network-key settings, xpress 9.8.1).  CPLEX
#: 22.1.2 and HiGHS read no such file.  A name ending in ``.lic`` (Gurobi's licence file and others) is one too.
_SOLVER_READS_FILES = frozenset({"gurobi.env", "license.dat", "license.key", "client.ini", "xpauth.xpr", "nethasp.ini"})
_SOLVER_READS_SUFFIXES = (".lic",)


def _solver_reads_file(file_name: str) -> bool:
    """Whether *file_name* (a plain name) is one a solver reads by itself from its folder; case and trailing dots
    are ignored, as Windows does."""
    key = file_name.rstrip(".").casefold()
    return key in _SOLVER_READS_FILES or key.endswith(_SOLVER_READS_SUFFIXES)


def solver_workspace(work_folder: "Path | str | None") -> Path | None:
    """The solve's work folder for solver files: ``<work_folder>/solve_data/subprocess`` (where a commercial
    solver and the ``--save-memory`` HiGHS run), or ``None`` without a work folder."""
    return Path(work_folder) / "solve_data" / "subprocess" if work_folder is not None else None


def _option_key(solver: str, name: str) -> str:
    """The name as *solver* reads it: :func:`commercial_option_key`; HiGHS lower case (a superset of its exact
    names, so that no spelling slips past the database check)."""
    return str(name).strip().casefold() if solver == "highs" else commercial_option_key(solver, name)


def is_path_option(solver: str, name: object) -> bool:
    """Whether *name* is an option of *solver* that takes a file, folder or path.

    Names are compared as the solver reads them (:func:`_option_key`).  CPLEX: a name each of whose words
    abbreviates the listed name's word (``set log`` for ``set logfile``) is one too, since the Interactive
    Optimizer accepts any unique abbreviation.
    """
    key = _option_key(solver, str(name))
    listed = _PATH_OPTIONS.get(solver, frozenset())
    if key in listed or any(word in key for word in _PATH_NAME_WORDS):
        return True
    if solver != "cplex" or not key:
        return False
    words = key.split(" ")
    if words[0] == "set" and len(words) > 1:
        # ``set lo /tmp/x``: FlexTool writes ``set <name> <value>`` itself; judge the name the user meant
        # (:func:`flextool._solver_option_rules.cplex_set_word_problem` refuses the line from every source).
        words = words[1:]
        key = " ".join(words)
        if key in listed or any(word in key for word in _PATH_NAME_WORDS):
            return True
    if words[0] in _CPLEX_PATH_FIRST_WORDS:
        return True
    return any(
        len(words) == len(full.split(" ")) and all(f.startswith(w) for w, f in zip(words, full.split(" ")))
        for full in listed
    )


def is_server_option(solver: str, name: object) -> bool:
    """Whether *name* is an option of *solver* that connects to another machine or carries its credentials.

    CPLEX: also a name whose first word abbreviates ``distmip`` (the distributed MIP's machines, a later CPLEX's
    new ``distmip ...`` parameters), since the Interactive Optimizer accepts any unique abbreviation."""
    key = _option_key(solver, str(name))
    if key in _SERVER_OPTIONS.get(solver, frozenset()) or key.startswith(_SERVER_OPTION_PREFIXES.get(solver, ())):
        return True
    return solver == "cplex" and bool(key) and "distmip".startswith(key.split(" ")[0])


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _instead(solver: str) -> str:
    return (
        f"set it in the run's solver option file instead (solver_config/{solver}.opt, or that file in a folder "
        "given with --solver-config-dir): FlexTool trusts the files and the command line of the computer it runs "
        "on, not the input database."
    )


def _allow_unlisted():
    """This computer's switch for unlisted names (:func:`flextool._local_solver_settings.allow_unlisted_parameters`);
    an unreadable setting is a :class:`FlexToolUserError` naming it."""
    from flextool._local_solver_settings import LocalSolverSettingsError, allow_unlisted_parameters

    try:
        return allow_unlisted_parameters()
    except LocalSolverSettingsError as exc:
        raise FlexToolUserError(str(exc)) from exc


def _unlisted_remedy(solver: str) -> str:
    from flextool._local_solver_settings import ALLOW_UNLISTED_ENV, settings_path

    label = _solver_catalogue.SOLVER_LABEL[solver]
    return (
        f"A parameter of a newer {label} can be set in this computer's solver_config/{solver}.opt; or allow names "
        f"that are not in FlexTool's list from input databases on this computer: set the environment variable "
        f'{ALLOW_UNLISTED_ENV}=1, or write "allow_unlisted_parameters": true in {settings_path()}.'
    )


def _unlisted_problem(solver: str, name_text: str, *, database: bool = True) -> str:
    """Why an unlisted *name_text* is refused (*database*) or warned about, with the closest listed name (CPLEX:
    the full name an abbreviation stands for)."""
    catalogue = _solver_catalogue.load(solver)
    if solver == "cplex":
        full = cplex_full_names(catalogue, name_text)
        why = ("from the input database FlexTool takes CPLEX names only in full" if database else
               "FlexTool merges the option layers by full name, so an abbreviation and its full name are two lines")
        if len(full) == 1:
            return f"it is not a full CPLEX parameter name; write {full[0]!r} ({why})"
        if full:
            return ("it is not a full CPLEX parameter name; it abbreviates "
                    + ", ".join(repr(f) for f in full[:5]) + f" ({why})")
    problem = f"it is not in FlexTool's list of {catalogue.label} parameters ({catalogue.versions_text()})"
    close = suggest(catalogue, name_text)
    return problem + (f"; did you mean {close!r}?" if close else "")


#: Unlisted names that passed because this computer allows them, warned once per run: ``(solver, key)``.
_warned_unlisted_allowed: set[tuple[str, str]] = set()


def _remove(solver: str, untrusted: str | None) -> str:
    """The end of a refusal: what to do instead (the input database's, or an untrusted option file's)."""
    if untrusted is None:
        return f"Remove it from the database and {_instead(solver)}"
    return untrusted


def _database_entry(solver: str, name_text: str, value_text: str, where: str, untrusted: str | None = None) -> Entry:
    """The catalogue entry of a database option: the listed one; for HiGHS one the installed HiGHS knows as a
    number or a switch; else, when this computer allows unlisted names, one from the name rules (one warning per
    run and name).  Otherwise refused (:class:`FlexToolUserError`).  *untrusted*: the option is a line of an
    option file that gets the database's rules, and this is why (item 240 B3)."""
    catalogue = _solver_catalogue.load(solver)
    entry = catalogue.entry(name_text)
    if entry is not None:
        return entry
    key = catalogue_key(solver, name_text)
    head = f"Refusing {solver} option {_short(name_text)} (value {_short(value_text)}) from {where}: "
    if solver == "highs":
        live = highs_live_type(key)
        if live == "string":
            raise FlexToolUserError(
                head + f"it is a text option of the installed HiGHS that is not in FlexTool's list of HiGHS options "
                f"({catalogue.versions_text()}), so nobody has checked what its value may name. "
                + _remove(solver, untrusted)
            )
        if live in ("bool", "int", "double") and rule_class(solver, key) is None:
            return Entry(key, key, live, "plain")
    if solver == "cplex":
        _refuse_cplex_abbreviation(catalogue, name_text, head, untrusted)
    allow = _allow_unlisted()
    if not allow.value:
        problem = _unlisted_problem(solver, name_text)
        remedy = _unlisted_remedy(solver) if untrusted is None else untrusted
        raise FlexToolUserError(head + problem + ("" if problem.endswith("?") else ".") + " " + remedy)
    if (solver, key) not in _warned_unlisted_allowed:
        _warned_unlisted_allowed.add((solver, key))
        logging.getLogger(__name__).warning(
            "Passing %s option %s from %s although it is not in FlexTool's list of %s parameters (%s): names not "
            "in the list are allowed from input databases on this computer (%s).",
            solver, _short(name_text), where, catalogue.label, catalogue.versions_text(), allow.source,
        )
    if is_server_option(solver, name_text):
        return Entry(key, name_text, "unknown", "local_only", "remote")
    # Nobody has checked what an unlisted name's value may name, so it takes the rules of a file parameter: a
    # number, a switch or a plain file name, never a path or a file a solver reads by itself.
    return Entry(key, name_text, "unknown", "file")


def _refuse_cplex_abbreviation(catalogue: "_solver_catalogue.Catalogue", name_text: str, head: str,
                               untrusted: str | None) -> None:
    """Refuse a CPLEX name from the database that abbreviates a listed one (any class: ``d c`` stands for
    ``distmip config``, ``def`` for ``defaults``), whatever this computer allows: the Interactive Optimizer reads
    it as that parameter, and the switch for unlisted names is for a newer CPLEX's parameters, not for
    abbreviations (item 240 B1 decision D2: the database takes full names only)."""
    full = cplex_full_names(catalogue, name_text, every_class=True)
    if not full:
        return
    named = ", ".join(repr(f) for f in full[:5])
    usable = [f for f in full if catalogue.entries[f].cls in ("plain", "file")]
    if len(full) == 1 and usable:
        problem = f"it is not a full CPLEX parameter name; write {full[0]!r}"
    else:
        problem = f"it is not a full CPLEX parameter name; it abbreviates {named}"
    raise FlexToolUserError(
        head + problem + " (from the input database FlexTool takes CPLEX names only in full, whatever this "
        "computer allows for names that are not in its list). "
        + ("Write the full name in the database, or set the option in this computer's solver_config/cplex.opt."
           if usable and untrusted is None else _remove("cplex", untrusted))
    )


def check_database_solver_option(
        solver: str, name: object, value: object, where: str, *, untrusted: str | None = None) -> None:
    """Refuse an option from the input database (*where*: ``solver_arguments of solve X``) that is not in
    FlexTool's list of *solver*'s parameters, names a path or reaches another machine.

    *untrusted*: the option is a line of an option file that a run found on its own outside a workspace this
    computer set up (item 240 B3); it gets the same rules, and the refusal ends with *untrusted* (why, and how to
    trust the folder) instead of the database's remedy.

    The name must be listed (:func:`_database_entry`; HiGHS: or known to the installed HiGHS as a number or a
    switch; any solver: or allowed on this computer).  A ``file`` parameter takes a number, a boolean or a plain
    file name: ASCII, no ``/``, ``\\``, ``:`` or ``..``, not starting with ``.``, and not a file a solver reads by
    itself.  A ``local_only`` parameter (a server, cloud or licence setting; a text parameter nobody reviewed; a
    console command; an option that makes the solver read a settings file, such as Gurobi's ``InputFile`` and
    ``ConcurrentSettings``) is refused.  Run :func:`validate_solver_option` first; this check adds the database's limits
    only.  Raises :class:`FlexToolUserError` naming the option, its value and the source.
    """
    value_text = "" if value is None or isinstance(value, bool) else str(value)
    name_text = str(name)
    entry = _database_entry(solver, name_text, value_text, where, untrusted)
    head = f"Refusing {solver} option {_short(name_text)} (value {_short(value_text)}) from {where}: "
    origin = "the input database" if untrusted is None else "an option file that gets the input database's rules"
    if entry.cls == "local_only":
        if entry.reason == "remote":
            raise FlexToolUserError(
                head + f"it comes from {origin}, and an option that connects the solver to another "
                "computer (a server, cloud or licence service) or carries its credentials is not taken from there. "
                + _remove(solver, untrusted)
            )
        if entry.reason == "settings":
            raise FlexToolUserError(
                head + f"it comes from {origin}, and it makes {_solver_catalogue.SOLVER_LABEL[solver]} read a file "
                "of solver settings (a parameter file), which could set any parameter, those not taken from there "
                "included. " + _remove(solver, untrusted)
            )
        if entry.reason == "command":
            raise FlexToolUserError(
                head + f"it is a command of the {_solver_catalogue.SOLVER_LABEL[solver]} console, not a parameter. "
                + ("Remove it from the database." if untrusted is None else untrusted)
            )
        raise FlexToolUserError(
            head + "it is a text parameter that FlexTool has not checked for use from "
            + ("an input database" if untrusted is None else "an option file that gets the input database's rules")
            + ". "
            + _remove(solver, untrusted)
        )
    if entry.cls == "plain" and entry.type == "string" and any(ch in value_text for ch in "/\\:"):
        # A text parameter holds no file (code pages, masks, MPS names, format words), but what the solver does
        # with its value is not checked everywhere (CPLEX ``read fileencoding`` goes to its code-page converter),
        # so a path cannot reach it from the database (item 240 review b1 F4).
        raise FlexToolUserError(
            head + f"it comes from {origin}, where a text parameter takes no '/', '\\' or ':'; none of its "
            "values needs them. " + (f"For a value with them, {_instead(solver)}" if untrusted is None else untrusted)
        )
    if entry.cls not in ("file", "flextool") or not value_text or _is_number(value_text):
        return
    if (
        not value_text.isascii() or _PLAIN_FILE_NAME.fullmatch(value_text) is None or ".." in value_text
    ):
        kind = ("an option that is not in FlexTool's list (so nobody has checked what its value may name) takes "
                "only a number, a switch or a" if entry.type == "unknown" else
                "an option that names a file or folder takes only a")
        raise FlexToolUserError(
            head + f"it comes from {origin}, where {kind} "
            "plain file name (ASCII letters, digits and '_ . + -', starting with a letter, digit or '_'; no '/', "
            "'\\', ':' or '..'), and FlexTool puts that file in the solve's work folder (solve_data/subprocess). "
            + (f"For a file elsewhere, remove the option from the database and {_instead(solver)}"
               if untrusted is None else untrusted)
        )
    if _solver_reads_file(value_text):
        raise FlexToolUserError(
            head + f"it comes from {origin} and names a file that a solver reads by itself from the "
            "folder it runs in (its settings or licence file), so the next solve in the work folder would read it. "
            + (f"Give the file another name, or {_instead(solver)}" if untrusted is None
               else "Give the file another name. " + untrusted)
        )


#: The ``highs_method`` / ``highs_parallel`` / ``highs_presolve`` parameters of FlexTool 3 databases, folded into
#: ``solver_arguments`` by the v56 migration under HiGHS' names whatever the solve's solver.
_FLEXTOOL3_HIGHS_OPTIONS = frozenset({"solver", "parallel", "presolve"})
#: FlexTool 3 HiGHS options dropped from a commercial solve, warned once per run: ``(solver, name)``.
_warned_flextool3_options: set[tuple[str, str]] = set()


def drop_flextool3_highs_option(
        solver: str, name: object, value: object, where: str, logger: logging.Logger | None = None) -> bool:
    """Whether the database option *name* = *value* of a solve on the commercial *solver* is a FlexTool 3 HiGHS
    setting (``solver`` / ``parallel`` / ``presolve`` as the v56 migration writes them) to leave out: *solver* has
    no such parameter, or its value is a HiGHS word (``on``, ``off``, ``choose``, ``simplex``, ...) where every
    commercial parameter of that name takes a number.  One warning per run for each solver and name.  Leaving a
    database option out cannot widen what the database can do."""
    name_text = str(name)
    if solver == "highs" or name_text not in _FLEXTOOL3_HIGHS_OPTIONS or value is None:
        return False
    value_text = "1" if value is True else "0" if value is False else str(value)
    if _solver_catalogue.load(solver).entry(name_text) is not None and _is_number(value_text):
        return False
    if (solver, name_text) not in _warned_flextool3_options:
        _warned_flextool3_options.add((solver, name_text))
        label = _solver_catalogue.SOLVER_LABEL[solver]
        (logger or logging.getLogger(__name__)).warning(
            "Not passing %s=%s (%s) to %s: it is a HiGHS option, as FlexTool 3 databases set it for every solve "
            "(highs_method / highs_parallel / highs_presolve, moved into solver_arguments by the database "
            "migration), and this solve uses %s. Remove it from the solve's solver_arguments, or set %s's own "
            "parameter there.",
            name_text, _short(value_text), where, label, label, label,
        )
    return True


#: Names of the run's own option files and flags that are not in FlexTool's list, warned once per run:
#: ``(solver, source, key)``.
_warned_unlisted_trusted: set[tuple[str, str, str]] = set()


def warn_unlisted_trusted_option(
        solver: str, name: object, where: str, logger: logging.Logger | None = None) -> None:
    """One warning per run when *name*, from the run's own option file or flags (*where*: ``<file>, line N`` or
    the flags), is not in FlexTool's list of *solver*'s parameters (HiGHS: nor known to the installed HiGHS).  It
    is passed as written (item 240 B1 decision D3): the warning catches a misspelling or a CPLEX abbreviation,
    which the merge of the layers does not match to its full name."""
    catalogue = _solver_catalogue.load(solver)
    if catalogue.entry(name) is not None:
        return
    key = catalogue_key(solver, name)
    if solver == "highs" and highs_live_type(key) is not None:
        return
    source = where.split(", line ", 1)[0]
    if (solver, source, key) in _warned_unlisted_trusted:
        return
    _warned_unlisted_trusted.add((solver, source, key))
    problem = _unlisted_problem(solver, str(name), database=False)
    (logger or logging.getLogger(__name__)).warning(
        "%s: %s option %s: %s%s Passed to %s as written.", where, solver, _short(str(name)), problem,
        "" if problem.endswith("?") else ".", catalogue.label,
    )


def _declared_option_type(solver: str, name: object) -> str | None:
    """The type FlexTool's list of *solver*'s parameters gives *name* (HiGHS: else the installed HiGHS's type),
    or ``None`` when neither knows it."""
    entry = _solver_catalogue.load(solver).entry(name)
    if entry is not None:
        return entry.type
    if solver == "highs":
        return highs_live_type(catalogue_key("highs", name))
    return None


def _as_number(value: object) -> int | float | None:
    """*value* as a number: an ``int`` / ``float`` as it is, a text that reads as one (an integer text as an
    ``int``, so a large one keeps every digit); ``None`` for a boolean, a word or anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            pass
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _not_whole_number(solver: str, name: object, value: object, where: str) -> FlexToolUserError:
    return FlexToolUserError(
        f"{_solver_catalogue.SOLVER_LABEL[solver]} option {_short(str(name))} takes a whole number, and {where} "
        f"gives it {_short(str(value))}. Correct the value there and run again."
    )
