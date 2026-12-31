"""``flextool-reset-defaults``: set the changed defaults of a database back to FlexTool's and give their values to the
entities that relied on them, so that every scenario reads what the database said before.

:func:`reset_database` changes the file in place, with one commit:

1. refusals: another data version, a database that an old Spine library may have damaged (W-0490: a damaged default must
   be repaired, not written on the entities), a frozen database;
2. a backup beside the file, which stays;
3. :func:`stage_reset` stages everything in one session, and the comparison (:func:`~.shipped_defaults.default_differences`)
   must then find nothing;
4. the report is written beside the file, then the session is committed.

Before the commit nothing is in the database, so a failure needs no restore: the backup and the report are deleted.

What is written (:func:`stage_reset`), always in one alternative that is the lowest of every scenario
(:func:`~.db_migration.common.lowest_alternative`; a null row reads as no value and gets its value where it stands):

- a changed default: its value on the entities that rely on it, except where it cannot be used (:func:`_no_use`,
  :func:`_not_taken`: named in the report);
- an empty default: what a run read without one where that is not FlexTool's default (``v90.V90_CHANGED_DEFAULTS``), else
  nothing;
- a class whose ``active_by_default`` was changed: the old setting as an entity alternative.

**Whether results can change** is not known per parameter: FlexTool up to 4.8.1 used a changed default for some
parameters, for others only while no entity of the class had a value, and for others never.  The report therefore says
"can change" for every default whose value was written or left out, for an empty default whose effect is not known, and where an entity
can read the default beside a value of its own (:func:`_beside_own_values`).
"""
from __future__ import annotations

import contextlib
import datetime
import json
import logging
import sqlite3
import textwrap
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spinedb_api import to_database

from flextool.update_flextool.database_copy import DatabaseCopyError, check_schema, free_path, move_new, snapshot
from flextool.update_flextool.shipped_defaults import (
    UNREADABLE,
    DefaultDifference,
    default_differences,
    difference_line,
    lists_refusal,
)

ALTERNATIVE = "former_defaults"
ALTERNATIVE_TEXT = ("Made by flextool-reset-defaults: values that were parameter defaults of this database.  At the lowest "
                    "rank of every scenario, so a value in any other alternative wins.")
COMMIT = "flextool-reset-defaults: FlexTool's defaults, the former ones as values"
BACKUP_SUFFIX = ".before_defaults_reset.bak"
REPORT_SUFFIX = ".defaults_reset.txt"
#: Seconds to wait for a program that is writing to the database.
_BUSY_TIMEOUT_S = 5

Byname = tuple[str, ...]


class ResetRefused(DatabaseCopyError):
    """The database was not changed; the message says why and what to do.  *frozen*: because it is frozen."""

    def __init__(self, message: str, *, frozen: bool = False) -> None:
        super().__init__(message)
        self.frozen = frozen


@dataclass(frozen=True)
class Reset:
    """One default that was set back.  *written*: ``(entity, alternative)`` of each value (of each entity alternative for
    a class); *left_out*: ``(entity, why)``; *lost*: ``(entity, scenarios)`` of those left out that some scenarios could
    have used, which now have FlexTool's default; *notes*: more lines for the report."""

    difference: DefaultDifference
    can_change: bool
    written: tuple[tuple[Byname, str], ...] = ()
    left_out: tuple[tuple[Byname, str], ...] = ()
    lost: tuple[tuple[Byname, tuple[str, ...]], ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Staged:
    """*resets* in the order of the differences; *new_alternative*: the one that was made for the values, if any."""

    resets: tuple[Reset, ...]
    new_alternative: str | None = None

    @property
    def can_change(self) -> bool:
        return any(r.can_change for r in self.resets)


@dataclass(frozen=True)
class Outcome:
    staged: Staged
    backup: Path
    report: Path


class _Home:
    """The alternative of the values, found or made when the first one is written."""

    def __init__(self, db) -> None:
        self.db = db
        self.before = {a["name"] for a in db.get_items("alternative")}
        self.name: str | None = None

    def __call__(self) -> str:
        from flextool.update_flextool.db_migration.common import lowest_alternative

        if self.name is None:
            self.name = lowest_alternative(self.db, ALTERNATIVE, ALTERNATIVE_TEXT)
        return self.name


# -- what is staged --------------------------------------------------------------------------------------------------
def stage_reset(db, found: Iterable[DefaultDifference]) -> Staged:
    """Stage the reset of the differences *found* in the open mapping *db*; no commit.  Raises ``RuntimeError`` when a
    difference is left (nothing must be committed then)."""
    found = list(found)
    home = _Home(db)
    definitions = {(d["entity_class_name"], d["name"]): d for d in db.find_parameter_definitions()}
    # What an entity cannot use depends on other parameters, whose defaults may be among those that change: before them.
    left_out = {(d.entity_class, d.parameter): _no_use(db, d, definitions) for d in found if d.parameter is not None}
    built_in = _built_in_storages(db, definitions)
    resets = {}
    # The classes last: which scenario has an entity in its model is read with the old setting.
    for d in sorted(found, key=lambda d: d.parameter is None):
        resets[d.entity_class, d.parameter] = (
            _reset_class(db, d, home) if d.parameter is None
            else _reset_parameter(db, d, definitions[(d.entity_class, d.parameter)], home,
                                  left_out[(d.entity_class, d.parameter)], built_in))
    if rest := default_differences(db):
        raise RuntimeError("these defaults could not be set back: " + "; ".join(map(difference_line, rest)))
    made = home.name if home.name is not None and home.name not in home.before else None
    return Staged(tuple(resets[d.entity_class, d.parameter] for d in found), made)


def _reset_class(db, d: DefaultDifference, home: _Home) -> Reset:
    """The old setting for each entity that some scenario reads without an entity alternative, then FlexTool's setting:
    every scenario keeps its entities."""
    from flextool.update_flextool.db_migration.common import entity_activity, scenarios_or_all, winning_alternative

    scenarios = scenarios_or_all(db)
    _by_default, rows = entity_activity(db, d.entity_class)
    written = []
    for byname in sorted({tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name=d.entity_class)}):
        held = rows.get(byname, {})
        if any(winning_alternative(alternatives, held) is None for alternatives in scenarios.values()):
            db.add_entity_alternative(entity_class_name=d.entity_class, entity_byname=byname, alternative_name=home(),
                                      active=d.value)
            written.append((byname, home()))
    db.update_entity_class(id=db.get_item("entity_class", name=d.entity_class)["id"], active_by_default=d.shipped)
    return Reset(d, False, tuple(written))


def _reset_parameter(db, d: DefaultDifference, definition, home: _Home,
                     no_use: dict[Byname, tuple[str, tuple[str, ...]]], built_in: list[Byname]) -> Reset:
    from flextool.update_flextool.db_migration.common import place_former_default, scenarios_on_the_default
    from flextool.update_flextool.db_migration.v90 import (
        SENSE,
        V90_CHANGED_DEFAULTS,
        V90_METHOD_DEFAULTS,
        constraints_without_sense,
    )
    from flextool.update_flextool.db_migration.v91 import V91_METHOD_DEFAULTS

    key = (d.entity_class, d.parameter)
    relying = scenarios_on_the_default(db, *key)
    read = {(cls, name): _values_read(db, cls, name) for cls, name in _readers(key)}
    notes: tuple[str, ...] = ()
    written: list[tuple[Byname, str]] = []
    left_out: dict[Byname, str] = {}
    lost: dict[Byname, tuple[str, ...]] = {}
    if d.value is not None:
        if why := _not_taken(d, definition):
            left_out = dict.fromkeys(relying, why)
        else:
            left_out = {byname: why for byname, (why, _having) in no_use.items()}
            lost = {byname: having for byname, (_why, having) in no_use.items() if having}
            written = place_former_default(db, *key, d.value, home=home, skip=frozenset(no_use))
        can_change = bool(written or left_out)
    elif key in V90_CHANGED_DEFAULTS:
        unset = V90_CHANGED_DEFAULTS[key].unset
        written = place_former_default(db, *key, unset, home=home)
        notes = (f"a run read {_number(unset)} for an empty default",) if written else ()
        can_change = False
    elif key == SENSE:
        notes = tuple(f"now applies as {d.shipped}: {line}" for line in constraints_without_sense(db))
        can_change = bool(notes)
    else:
        read_alike = {**V90_METHOD_DEFAULTS.get(d.entity_class, {}), **V91_METHOD_DEFAULTS.get(d.entity_class, {})}
        can_change = d.parameter not in read_alike and bool(relying)
        if can_change:
            notes = ("no value stands for an empty default, so nothing was written; FlexTool's default now counts for: "
                     + _names(sorted(relying)),)
    value, type_ = to_database(d.shipped) if d.shipped is not None else (None, None)
    db.update_parameter_definition(id=definition["id"], default_value=value, default_type=type_)
    if beside := _beside_own_values(d, read, built_in):
        notes += beside
        can_change = True
    return Reset(d, can_change, tuple(written), tuple(sorted(left_out.items())), tuple(sorted(lost.items())), notes)


def _readers(key: tuple[str, str]) -> list[tuple[str, str]]:
    """The parameters, *key* first, whose entities read the default of *key* in the engine: those of the storage class that
    become *key* on the node or connection inside a storage, and ``discount_rate``, for which the engine takes the default
    of its first class for every class."""
    from flextool.engine.input._storage_view import BUILT_IN_ENGINE_PARAMETERS, NODE_PARAMETERS
    from flextool.engine.preprocess._annuity import DISCOUNT_RATE_CLASSES

    first, *others = [(cls, "discount_rate") for cls in DISCOUNT_RATE_CLASSES]
    engine = [key, *(others if key == first else [])]
    inside = {**{name: ("node", node_name) for name, node_name in NODE_PARAMETERS.items()}, **BUILT_IN_ENGINE_PARAMETERS}
    return [*dict.fromkeys([key, *engine, *(("storage", name) for name, becomes in inside.items() if becomes in engine)])]


def _values_read(db, cls: str, name: str) -> dict[Byname, list[Any]]:
    """``{entity: the value that each scenario with it in its model reads}`` (``None``: none); empty without the class or
    the parameter."""
    from flextool.update_flextool.db_migration.common import scenarios_or_all, scenarios_without, winning_value

    if not db.find_parameter_definitions(entity_class_name=cls, name=name):
        return {}
    scenarios = scenarios_or_all(db)
    rows: dict[Byname, dict[str, Any]] = {}
    for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name):
        rows.setdefault(tuple(pv["entity_byname"]), {})[pv["alternative_name"]] = pv["parsed_value"]
    bynames = {tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name=cls)}
    return {byname: [winning_value(alternatives, rows.get(byname, {})) for s, alternatives in scenarios.items()
                     if s not in absent]
            for byname, absent in scenarios_without(db, cls, bynames, scenarios).items()}


def _built_in_storages(db, definitions) -> list[Byname]:
    """The storages that have a built-in ``storage_method`` in a scenario: the engine makes a node and a connection of each,
    which read the defaults of those classes."""
    from flextool.engine.input._storage_view import NODE_IS_THE_STORAGE

    if _STORAGE_METHOD not in definitions:
        return []
    default = _storage_method_default(definitions)
    return sorted(byname for byname, methods in _values_read(db, *_STORAGE_METHOD).items()
                  if any((method or default) != NODE_IS_THE_STORAGE for method in methods))


def _storage_method_default(definitions) -> str:
    """What a storage without a ``storage_method`` has in the database (an empty default is read as the ``unset`` of
    ``V90_CHANGED_DEFAULTS``)."""
    from flextool.update_flextool.db_migration.v90 import V90_CHANGED_DEFAULTS

    return definitions[_STORAGE_METHOD]["parsed_value"] or V90_CHANGED_DEFAULTS[_STORAGE_METHOD].unset


def _beside_own_values(d: DefaultDifference, read: dict[tuple[str, str], dict[Byname, list[Any]]],
                       built_in: list[Byname]) -> tuple[str, ...]:
    """The lines for the entities that can read the default of *d* although nothing is written on them.

    - A map that leaves out a period or a step: the reader of the node and group penalties fills it from the default.
      Another parameter can have no value there (``co2_price``).  Neither that nor which periods each scenario's solves
      use is worked out here, so every map is named.
    - An entity of another class, without a value, that takes this default (:func:`_readers`).
    - The node and the connection that the engine makes of a built-in storage (*built_in*).
    - A model whose own value equals the old default: the engine reads it as no value."""
    from flextool.engine.input._storage_view import BUILT_IN_ENGINE_PARAMETERS
    from flextool.engine.preprocess.params._discount import EQUAL_TO_DEFAULT_IS_UNSET

    key = (d.entity_class, d.parameter)
    before, now = _default(d.value).removeprefix("the default "), _default(d.shipped).removeprefix("the default ")

    def named(test) -> str:
        by_class = [(cls, sorted(b for b, values in read[cls, name].items() if any(test(cls, v) for v in values)))
                    for cls, name in read]
        return ", ".join(f"{_names(bynames)} ({cls})" for cls, bynames in by_class if bynames)

    out = []
    if maps := named(lambda _cls, v: v is not None and not isinstance(v, (bool, int, float, str))):
        out.append(f"these have a map: {maps}.  Where a map leaves out a period or a time step that a run uses, the run can "
                   f"read the default there: {before} before, {now} now.  To keep the results, add the missing entries to "
                   "the map.")
    # For a class that has the default itself, "written on" says it.
    if others := named(lambda cls, v: v is None and cls != d.entity_class and key[1] == "discount_rate"):
        out.append(f"these have no value and can read this default: {others}: {before} before, {now} now.  To keep the "
                   "results, give them the value.")
    if built_in and d.entity_class in {cls for cls, _name in BUILT_IN_ENGINE_PARAMETERS.values()}:
        out.append(f"FlexTool makes a node and a connection of each built-in storage, which can read this default: "
                   f"{_names(built_in)}: {before} before, {now} now.")
    if d.entity_class == "model" and d.parameter in EQUAL_TO_DEFAULT_IS_UNSET:
        old = d.value if isinstance(d.value, (int, float)) else None
        if equal := named(lambda _cls, v: isinstance(v, (int, float)) and old is not None and float(v) == float(old)):
            out.append(f"own value equal to the changed default: {equal}.  An earlier run read it as no value and used "
                       f"{_number(EQUAL_TO_DEFAULT_IS_UNSET[d.parameter])}; now it counts.")
    return tuple(out)


def _not_taken(d: DefaultDifference, definition) -> str:
    """Why the default cannot be a value of its parameter (``""``: it can)."""
    from flextool.input_derivation._validators._value_types import _held_in_map, _map_depths
    from flextool.update_flextool.shipped_schema import shipped_schema

    if d.value is UNREADABLE:
        return "the default cannot be read"
    schema, key = shipped_schema(), (d.entity_class, d.parameter)
    value_list = schema.parameters[key].value_list
    if value_list and d.value not in schema.value_lists.get(value_list, ()):
        return "the parameter does not take this value"
    kind = to_database(d.value)[1] if isinstance(d.value, (bool, int, float, str)) else definition["default_type"]
    types = schema.value_types.get(key, ())
    if kind == "map":
        raw = definition["default_value"]
        depths = _map_depths(raw)
        taken = all(("map", depth) in types for depth in depths) if depths else any(name == "map" for name, _r in types)
        taken = taken and len(depths) <= 1 and all(held == "time_series" for held, _keys in _held_in_map(json.loads(raw)))
    elif kind == "time_series":                 # read as a map of its time stamps
        taken = ("map", 1) in types
    else:
        taken = any(name == kind for name, _rank in types)
    return "" if taken else "the parameter does not take a value of this type"


#: A solve uses its ``invest_solve_branching_method`` only with forecasts and with one of these.
_BRANCHING = ("solve", "invest_solve_branching_method")
_FORECASTS = "stochastic_branches"
_INVESTS = ("invest_periods", "realized_invest_periods")
_STORAGE_METHOD = ("storage", "storage_method")


def _no_use(db, d: DefaultDifference, definitions) -> dict[Byname, tuple[str, tuple[str, ...]]]:
    """``{entity: (why, scenarios)}``: the entities that would get the value of *d* although it is an input error on them, because
    their method has no use for it: a parameter of the built-in storage methods on a storage that is its node, and
    ``invest_solve_branching_method`` on a solve that has no forecasts or does not invest.  One such scenario is
    enough, since the value would stand in an alternative of every scenario; *scenarios*: the others, which had the default
    and could use it."""
    from flextool.engine.input._storage_view import BUILT_IN_PARAMETERS, NODE_IS_THE_STORAGE
    from flextool.update_flextool.db_migration.common import (
        scenarios_on_the_default,
        scenarios_or_all,
        scenarios_text,
        winning_value,
    )

    built_in = d.entity_class == _STORAGE_METHOD[0] and d.parameter in BUILT_IN_PARAMETERS
    if d.value is None or not (built_in or (d.entity_class, d.parameter) == _BRANCHING):
        return {}
    scenarios = scenarios_or_all(db)

    def read(name: str) -> dict[Byname, dict[str, Any]]:
        rows: dict[Byname, dict[str, Any]] = {}
        for pv in db.find_parameter_values(entity_class_name=d.entity_class, parameter_definition_name=name):
            rows.setdefault(tuple(pv["entity_byname"]), {})[pv["alternative_name"]] = pv["parsed_value"]
        return rows

    relying = scenarios_on_the_default(db, d.entity_class, d.parameter)
    out: dict[Byname, tuple[str, tuple[str, ...]]] = {}

    def split(byname: Byname, using, refusing: list[str], why: str) -> None:
        if refusing:
            having = tuple(s for s in using if s not in refusing)
            out[byname] = (f"in {scenarios_text(refusing)} {why}" if having else why, having)

    if built_in:
        default = _storage_method_default(definitions)
        methods = read(_STORAGE_METHOD[1])
        for byname, using in relying.items():
            split(byname, using, [s for s in using if (winning_value(scenarios[s], methods.get(byname, {})) or default)
                                  == NODE_IS_THE_STORAGE], f"it is {NODE_IS_THE_STORAGE}, which does not take the parameter")
        return out
    given = {name: read(name) for name in (_FORECASTS, *_INVESTS)}
    for byname, using in relying.items():
        def has(name: str, scenario: str, byname=byname) -> bool:
            return winning_value(scenarios[scenario], given[name].get(byname, {})) is not None

        split(byname, using, [s for s in using if not has(_FORECASTS, s) or not any(has(name, s) for name in _INVESTS)],
              f"only an investment solve with {_FORECASTS} takes the parameter")
    return out


# -- the report ------------------------------------------------------------------------------------------------------
def _number(value: Any) -> str:
    return repr(float(value)).removesuffix(".0") if isinstance(value, (int, float)) else str(value)


def _default(value: Any) -> str:
    """*value* in a sentence of the report."""
    if value is None:
        return "no default"
    if value is UNREADABLE or not isinstance(value, (bool, int, float, str)):
        return "the default of the database"
    return f"the default {_number(value)}"


def _names(bynames: Iterable[Byname]) -> str:
    return ", ".join(b[0] if len(b) == 1 else f"({', '.join(b)})" for b in bynames)


def _lines(reset: Reset) -> list[str]:
    """The lines of one default under its first line."""
    from flextool.update_flextool.db_migration.common import scenarios_text

    out = []
    by_alternative: dict[str, list[Byname]] = {}
    for byname, alternative in reset.written:
        by_alternative.setdefault(alternative, []).append(byname)
    for alternative, bynames in sorted(by_alternative.items()):
        n = len(bynames)
        what = (f"{'set to active' if reset.difference.value else 'set to not active'} for"
                if reset.difference.parameter is None else "written on")
        out.append(f"{what} {n} {'entity' if n == 1 else 'entities'}, in alternative {alternative}: {_names(bynames)}")
    lost = dict(reset.lost)
    by_reason: dict[tuple, list[Byname]] = {}
    for byname, why in reset.left_out:
        by_reason.setdefault((why, lost.get(byname, ())), []).append(byname)
    old, new = _default(reset.difference.value), _default(reset.difference.shipped)
    for (why, having), bynames in sorted(by_reason.items()):
        them, one = _names(bynames), len(bynames) == 1
        line = f"not written on {them}: {why}"
        if having:
            some = scenarios_text(having)
            line += (f".  {some[0].upper()}{some[1:]} had {old} for {'it' if one else 'them'} and now "
                     f"{'has' if len(having) == 1 else 'have'} {new.removeprefix('the default ')}.  To keep "
                     f"{old.removeprefix('the default ')} there, give {them} the value in an alternative that only "
                     f"{some} {'has' if len(having) == 1 else 'have'}.")
        out.append(line)
    if not out and reset.notes and reset.difference.value is not None:
        out.append("nothing written: no entity relied on it")
    out += reset.notes
    return out or ["set back; nothing written"]


_CAN_CHANGE = (
    "Earlier FlexTool versions used a changed default for some parameters, for others only while no entity had a value of "
    "its own, and for others never.  Which applies is not known for each parameter.  Now every entity that is named under "
    "\"written\" has the value.",
    "If a run stops with an input error that names one of these values, remove the value or complete the input as the "
    "message says.")


def report_text(path: Path, staged: Staged, backup: Path, today: str) -> str:
    out = [f"FlexTool: defaults reset, {today}", f"Database: {path}", f"Backup:   {backup.name}"]
    if staged.new_alternative is not None:
        out += _wrapped(f"New alternative: {staged.new_alternative}.  It is at the lowest rank of every scenario.  Add it "
                        "there to scenarios that you make later.")
    changing = [r for r in staged.resets if r.can_change]
    for title, texts, resets in (("Results can change", _CAN_CHANGE, changing),
                                 ("Results do not change", (), [r for r in staged.resets if not r.can_change])):
        if not resets:
            continue
        out += ["", f"{title} ({len(resets)})"]
        for text in texts:
            out += _wrapped(text)
        for reset in resets:
            out += ["", f"  {difference_line(reset.difference)}"]
            for line in _lines(reset):
                out += _wrapped(line, "    ", "      ")
    return "\n".join(out) + "\n"


def _wrapped(text: str, first: str = "", then: str = "") -> list[str]:
    return textwrap.wrap(text, 116, initial_indent=first, subsequent_indent=then, break_long_words=False,
                         break_on_hyphens=False)


# -- the file --------------------------------------------------------------------------------------------------------
def _open(path: Path):
    from flextool.sqlite_url import sqlite_url_string
    from flextool.update_flextool.db_handle import open_database_mapping

    return open_database_mapping(sqlite_url_string(path.resolve().as_posix()), create=False, upgrade=False,
                                 sqlite_timeout=_BUSY_TIMEOUT_S)


def _refuse(path: Path, found: list[DefaultDifference]) -> None:
    """Raise :class:`ResetRefused` for a database of W-0490, one whose value lists do not have FlexTool's defaults (a
    default outside its list cannot be stored), or a frozen one."""
    from flextool._child_python import quoted_for
    from flextool.update_flextool.frozen import read_frozen
    from flextool.update_flextool.value_list_history import possible_value_list_overwrite_ro

    after = (f"Repair the database first:  flextool-repair-value-list {quoted_for(path)}\n"
             "Then run flextool-reset-defaults on the repaired copy.")
    try:
        damaged = possible_value_list_overwrite_ro(path, strict=True)
    except Exception as exc:  # noqa: BLE001 - what cannot be ruled out is refused
        raise ResetRefused(f"{path.name} was not changed: its upgrade history cannot be read ({exc}), so an old fault in "
                           f"a Spine library (warning W-0490) cannot be ruled out.\n{after}") from exc
    if damaged:
        raise ResetRefused(f"{path.name} was not changed: an old fault in a Spine library may have changed some of its "
                           f"defaults (warning W-0490), and those must not be given to the entities.\n{after}")
    if lists := lists_refusal(found, path):
        raise ResetRefused(f"{path.name} was not changed.\n{lists}")
    if (info := read_frozen(path)) is not None:
        raise ResetRefused(
            f"{path.name} is frozen ({info.describe()}), so it was not changed. Reset a copy:\n"
            f"  flextool-migrate-database {quoted_for(path)} --copy-to NEW.sqlite\n  flextool-reset-defaults NEW.sqlite",
            frozen=True)


def _found(path: Path) -> list[DefaultDifference]:
    """The differences of the database *path*, which must be at this FlexTool's version (else ``FlexToolConfigError`` or
    :class:`ResetRefused` with the text of a run)."""
    from spinedb_api.exception import SpineDBVersionError
    from sqlalchemy.exc import OperationalError

    from flextool.input_data._database_checks import check_version, schema_version_message

    check_schema(path)
    try:
        with _open(path) as db:
            check_version(db, logging.getLogger(__name__))
            return default_differences(db)
    except SpineDBVersionError as exc:
        raise ResetRefused(schema_version_message(str(path), exc)) from exc
    except OperationalError as exc:             # spinedb_api takes the write lock when it opens a file
        if "locked" not in str(exc):
            raise
        raise ResetRefused(f"{path.name} is in use: close Spine Toolbox / the FlexTool GUI and try again.") from exc


def reset_database(path: Path, *, today: str | None = None) -> Outcome | None:
    """Reset the defaults of the database file *path* (module docstring); ``None`` when they are FlexTool's.  On any
    exception the database is as it was."""
    from flextool._atomic_write import write_text_atomic
    from flextool.update_flextool.migrate_before_run import migration_lock

    if not path.is_file():
        raise ResetRefused(f"There is no database file at {path}.")
    if not (found := _found(path)):
        return None
    _refuse(path, found)
    with migration_lock(path), _watched(path) as only_ours:
        backup = free_path(path.with_name(path.name + BACKUP_SUFFIX))
        move_new(snapshot(path, path.parent), backup)
        report: Path | None = None
        before: list[str] | None = None
        try:
            with _open(path) as db:
                found = default_differences(db)
                if not found:                   # another program has just set them back
                    backup.unlink()
                    return None
                before = [difference_line(d) for d in found]
                staged = stage_reset(db, found)
                report = free_path(path.with_name(path.name + REPORT_SUFFIX))
                write_text_atomic(report, report_text(path, staged, backup, today or datetime.date.today().isoformat()))
                only_ours(db)
                db.commit_session(COMMIT)
        except BaseException as exc:
            # A refusal comes before the commit, whatever another program has made of the differences.
            if before is None or isinstance(exc, ResetRefused) or _unchanged(path, before):
                backup.unlink(missing_ok=True)
                if report is not None:
                    report.unlink(missing_ok=True)
            else:
                exc.add_note(f"The database may have been changed. It is as it was in the backup {backup}.")
            raise
    return Outcome(staged, backup, report)


@contextlib.contextmanager
def _watched(path: Path) -> Iterator[Callable[[Any], None]]:
    """Watch *path* for commits of other programs from here on.  Call the function it gives with the open mapping right
    before its commit: the first row that the commit inserts takes SQLite's write lock, and if another program has
    committed since the start, the backup lacks that change, so the commit is then given up (:class:`ResetRefused`)."""
    from sqlalchemy import event

    from flextool.update_flextool.frozen import ro_uri

    with contextlib.closing(sqlite3.connect(ro_uri(path), uri=True, timeout=_BUSY_TIMEOUT_S)) as con:
        def version() -> int:
            return con.execute("PRAGMA data_version").fetchone()[0]     # changes when another connection commits

        start = version()

        def only_ours(db) -> None:
            def locked(_connection, _cursor, statement, *_args) -> None:
                if statement.lstrip()[:6].upper() == "INSERT" and version() != start:
                    raise ResetRefused(f"{path.name} was not changed by this command: another program changed it "
                                       "meanwhile. Close that program and try again.")

            event.listen(db.engine, "after_cursor_execute", locked)

        yield only_ours


def _unchanged(path: Path, before: list[str]) -> bool:
    """Whether the database still has the differences *before*: the one commit, which removes them all, was not made."""
    try:
        with _open(path) as db:
            return [difference_line(d) for d in default_differences(db)] == before
    except Exception:  # noqa: BLE001 - not known, so the backup stays
        return False
