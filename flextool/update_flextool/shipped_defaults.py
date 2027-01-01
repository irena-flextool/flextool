"""The defaults of a database compared with FlexTool's shipped ones (``schemas/spinedb_schema.json``): the parameter
defaults and the ``active_by_default`` of the entity classes.

FlexTool runs only a database with its own defaults (``input_data/_database_checks.check_defaults``): some readers take the
database's default, some take it only while no entity of the class has a value, and some have FlexTool's in Python.

:func:`input_differences` is the comparison of what the input loader has read; :func:`default_differences` the one over an
open ``DatabaseMapping`` (of the loader itself, which checks before it reads a value, and of the reset tool): one read of
all parameter definitions and one of the classes, then memory only (never a query per parameter: Spine databases are slow
when asked one by one).  :func:`differences` is the same over rows already read; :func:`differences_message` says it to the
user.

Two defaults are the same when their :func:`normal_default` is: numbers as floats (``1`` is ``1.0``); SQL ``NULL`` and
JSON ``null`` are both "no default"; a list default by its member's text (the text stored in place of the member's
reference, ``list_default_repair``, reads as no default, as the engine reads it); a boolean is not a yes / no text;
anything else (map, array, duration) by its type and content.  Left out: ``model.version`` (the data version) and a
definition or class that only one side has (an extension that is not installed, a parameter of the user's own).
"""
from __future__ import annotations

import functools
import json
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from spinedb_api import from_database, to_database

from flextool._child_python import quoted_for
from flextool.sqlite_url import sqlite_url_string
from flextool.update_flextool.extensions import shipped_definition_default, shipped_definitions
from flextool.update_flextool.shipped_schema import shipped_schema

if TYPE_CHECKING:
    from flextool.input_data._data import Definition, InputData
    from flextool.input_data._request import Purpose

#: The data version is stored in this definition's default.
VERSION_DEFINITION = ("model", "version")


#: How many differences the message names.
MESSAGE_LINES = 10


class _Unreadable:
    """The value of a default whose stored form cannot be parsed."""

    def __repr__(self) -> str:
        return "unreadable"


UNREADABLE = _Unreadable()


class DefaultDifference(NamedTuple):
    """A definition whose default is not FlexTool's (``None``: no default), or a class (*parameter* ``None``) whose
    ``active_by_default`` is not.  *lacking_list*: the database's value list of the definition, when it does not have
    FlexTool's default, so that the default cannot be set back (:func:`_with_lacking_lists`)."""

    entity_class: str
    parameter: str | None
    value: Any
    shipped: Any
    lacking_list: str | None = None


def normal_default(parsed: Any, value: bytes | None = None, type_: str | None = None) -> tuple:
    """The comparable form of a default: *parsed* as spinedb_api gives it; *value* and *type_*, its stored form, are
    read only for a value that is no scalar."""
    if parsed is None:
        return ("none",)
    if isinstance(parsed, bool):
        return ("bool", parsed)
    if isinstance(parsed, (int, float)):
        number = float(parsed)
        return ("number", number if number == number else "nan")
    if isinstance(parsed, str):
        return ("text", parsed)
    return ("other", type_, json.dumps(json.loads(value), sort_keys=True) if value is not None else repr(parsed))


@functools.cache
def _shipped() -> dict[tuple[str, str], tuple[Any, tuple]]:
    out = {}
    for key in shipped_definitions():
        default = shipped_definition_default(*key)
        out[key] = (default, normal_default(default))
    return out


@functools.cache
def shipped_method_defaults() -> dict[tuple[str, str], str]:
    """``{(class, parameter): member}``: FlexTool's default of each method parameter (a definition with a value list)
    that has one."""
    schema = shipped_schema()
    return {key: p.default for key, p in schema.parameters.items()
            if p.value_list and isinstance(p.default, str) and p.default in schema.value_lists.get(p.value_list, ())}


def default_differences(db) -> list[DefaultDifference]:
    """:func:`differences` of the open ``DatabaseMapping`` *db*, with their ``lacking_list``."""
    definitions = db.find_parameter_definitions()
    found = differences(
        ((d["entity_class_name"], d["name"], d["default_value"], d["default_type"], lambda d=d: d["parsed_value"])
         for d in definitions),
        ((c["name"], c["active_by_default"]) for c in db.find_entity_classes()))

    def stored_members() -> dict[str, list]:
        members: dict[str, list] = {}
        for value in db.find_list_values():
            members.setdefault(value["parameter_value_list_name"], []).append(value["value"])
        return members

    return _with_lacking_lists(
        found, {(d["entity_class_name"], d["name"]): d["parameter_value_list_name"] for d in definitions},
        stored_members, lambda shipped: to_database(shipped)[0])


def _with_lacking_lists(found: list[DefaultDifference], lists: Mapping[tuple[str, str], str | None],
                        members: Callable[[], Mapping[str, Collection]], as_member: Callable[[str], Any]
                        ) -> list[DefaultDifference]:
    """*found* with their ``lacking_list``: *lists* are the value lists of the definitions, *members* gives those of each
    list (called only when a method parameter differs) and *as_member* a shipped default in the form of the members."""
    if not any((d.entity_class, d.parameter) in shipped_method_defaults() for d in found):
        return found
    of_list = members()

    def lacking(d: DefaultDifference) -> str | None:
        key = (d.entity_class, d.parameter)
        name = lists.get(key) if key in shipped_method_defaults() else None
        return name if name is not None and as_member(d.shipped) not in of_list.get(name, ()) else None

    return [d._replace(lacking_list=lacking(d)) for d in found]


def differences(definitions: Iterable[tuple[str, str, bytes | None, str | None, Callable[[], Any]]],
                classes: Iterable[tuple[str, bool]]) -> list[DefaultDifference]:
    """What is not FlexTool's in the *definitions* ``(class, name, stored default, its type, a function that parses
    it)`` and the *classes* ``(name, active by default)``, sorted by class; a class comes before its parameters."""
    shipped_classes = shipped_schema().classes
    out = [DefaultDifference(name, None, bool(active), shipped_classes[name].active_by_default)
           for name, active in classes
           if name in shipped_classes and bool(active) != shipped_classes[name].active_by_default]
    shipped = _shipped()
    for cls, name, value, type_, parse in definitions:
        key = (cls, name)
        if key == VERSION_DEFINITION or key not in shipped:
            continue
        default, normal = shipped[key]
        try:
            parsed = parse() if value is not None else None
            # spinedb_api gives most values that it cannot decode as an exception, some as plain JSON; a table is a list.
            if isinstance(parsed, (Exception, dict)) or isinstance(parsed, list) and type_ != "table":
                parsed = UNREADABLE
            same = parsed is not UNREADABLE and normal_default(parsed, value, type_) == normal
        except Exception:  # noqa: BLE001 - whatever a broken value raises, it is named in the message
            parsed, same = UNREADABLE, False
        if not same:
            out.append(DefaultDifference(cls, name, parsed, default))
    return sorted(out, key=lambda d: (d.entity_class, d.parameter or ""))


class _Kind(NamedTuple):
    """A map, series or array of the input loader as a default: FlexTool ships none, so only its *kind* is told."""

    kind: str

    def type_(self) -> str:
        return self.kind


def input_differences(data: InputData) -> list[DefaultDifference]:
    """:func:`default_differences` of a database that the input loader has read with every alternative."""
    from flextool.input_data._data import ArrayValue, MapValue, UnreadValue

    def row(d: Definition) -> tuple[str, str, bytes | None, str | None, Callable[[], Any]]:
        value, type_ = d.default, d.default_type
        if isinstance(value, UnreadValue):
            return d.entity_class, d.name, value.stored, type_, lambda: from_database(value.stored, type_)
        if isinstance(value, (MapValue, ArrayValue)):
            return d.entity_class, d.name, b"null", type_, lambda: _Kind(d.default_origin or type_)
        return d.entity_class, d.name, None if value is None else b"", type_, lambda: value

    definitions = [d for d in data.definitions.values() if d.installed]
    found = differences(map(row, definitions),
                        ((c.name, c.active_by_default) for c in data.classes.values() if c.installed))
    return _with_lacking_lists(found, {(d.entity_class, d.name): d.value_list for d in definitions},
                               lambda: data.value_lists, lambda shipped: shipped)


def _shown(value: Any, shipped: Any = None) -> str:
    """*value* in the message; a text that could be taken for something else (beside a number *shipped*, empty, with
    blanks around it) in quotes."""
    if value is None:
        return "empty"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(float(value)).removesuffix(".0")       # in full: 1000000.5 is not 1e+06
    if isinstance(value, str):
        if isinstance(shipped, (int, float)):
            return f"{json.dumps(value, ensure_ascii=False)} (text)"
        return value if value and value == " ".join(value.split()) else json.dumps(value, ensure_ascii=False)
    if value is UNREADABLE:
        return repr(value)
    kind = "table" if isinstance(value, list) else value.type_().replace("_", " ")
    return f"{'an' if kind[0] in 'aeiou' else 'a'} {kind}"


def difference_line(difference: DefaultDifference) -> str:
    """``unit.efficiency: 0.9 (FlexTool: 1)``."""
    cls, parameter, value, shipped, _lacking = difference
    if parameter is None:
        return (f"{cls} (entity class): active_by_default {'yes' if value else 'no'} "
                f"(FlexTool: {'yes' if shipped else 'no'})")
    return f"{cls}.{parameter}: {_shown(value, shipped)} (FlexTool: {_shown(shipped)})"


def differences_message(found: list[DefaultDifference], overwritten: Collection[str] = (),
                        path: str | Path | None = None, purpose: Purpose = "run") -> str:
    """The message for a database with the differences *found*: at most :data:`MESSAGE_LINES` of them, and what to do.

    *overwritten*: the parameters (``class.parameter``) among them that an old Spine library probably changed
    (``value_list_history.overwritten_defaults``).  Their values must not go to the entities: the repair tool puts them
    right, and the general advice is for the other differences only.  *path*: the database file; with it, and nothing
    *overwritten*, the message ends with the command that resets the defaults.  When that command cannot help
    (:func:`not_flextools_lists`), the message says so and names what works.  *purpose*: what the database was to be used
    for; an export has a reason of its own, and its message has the command of the repair tool too."""
    lines = [f"  {difference_line(d)}" for d in found[:MESSAGE_LINES]]
    if len(found) > MESSAGE_LINES:
        lines.append(f"  and {len(found) - MESSAGE_LINES} more")
    others = [d for d in found if d.parameter is not None and f"{d.entity_class}.{d.parameter}" not in overwritten]
    changed = any(d.value is not None for d in others)
    # Only empty ones: nobody chose them, and there is no value to give.
    advice = ("give the value to the entities that should have it and set the default back to FlexTool's." if changed
              else "set the defaults to FlexTool's." if others else "")
    refusal = f"FlexTool does not {purpose} such a database"
    if purpose == "export":
        what = ["A workbook does not carry changed defaults, so the imported model would give other results."]
    elif changed:
        what = [f"{refusal}: a changed default would count for some entities and not for others."]
    else:
        what = [f"{refusal}."]
    if not overwritten and (lists := not_flextools_lists(found)):
        return "\n".join([_first_line(found), *lines, *what, lists, _what_works(path)])
    if overwritten:
        repair = "flextool-repair-value-list"
        what.append(f"An old fault in a Spine library has probably changed {listed(overwritten)} to cumulative_limits "
                    "(warning W-0490). Do not give this value to the entities. "
                    + (f"This command writes a repaired copy of the database, to export instead:  {repair} {quoted_for(path)}"
                       if purpose == "export" and path is not None else
                       f"The command {repair} writes a repaired copy of the database."))
        if advice:
            what.append(f"For the others, in the repaired copy: {advice}")
    elif changed:
        what.append(f"To put it right, {advice}")
    elif advice:
        what[0] += f" To put it right, {advice}"
    if any(d.parameter is None for d in found):
        what.append("For an entity class, set active_by_default back and give the entities their own entity "
                    "alternatives.")
    if path is not None and not overwritten:
        # "Both": the values and the defaults.
        what.append(f"This command does {'both' if changed else 'it'}:  flextool-reset-defaults {quoted_for(path)}")
    return "\n".join([_first_line(found), *lines, *what])


def _first_line(found: list[DefaultDifference]) -> str:
    count = "1 default that differs" if len(found) == 1 else f"{len(found)} defaults that differ"
    return f"The input database has {count} from FlexTool's:"


def not_flextools_lists(found: Iterable[DefaultDifference]) -> str:
    """The sentence on the value lists of the database that do not have FlexTool's default (``""``: none): that default
    cannot be set back in this database, by hand or by the command."""
    lacking = [f"the list {d.lacking_list}, of {d.entity_class}.{d.parameter}, does not have {d.shipped}"
               for d in found if d.lacking_list is not None]
    if not lacking:
        return ""
    if len(lacking) > MESSAGE_LINES:
        lacking = [*lacking[:MESSAGE_LINES], f"and {len(lacking) - MESSAGE_LINES} more"]
    return f"This database's own list of allowed values is not FlexTool's: {'; '.join(lacking)}."


def _what_works(path: str | Path | None) -> str:
    """What to do about a database with :func:`not_flextools_lists`.  Adding the missing value to the list by hand is not
    named: such a database can have other names that FlexTool does not know, whose values a run would not read; the
    import names them."""
    url = quoted_for(sqlite_url_string(Path(path).as_posix())) if path is not None else "sqlite:///MODEL.sqlite"
    return "\n".join([
        "flextool-reset-defaults cannot put this right, and neither can upgrading this file again. What you can do:",
        "- If you have an older copy of the database, upgrade that one with this FlexTool and run it. If its list is not "
        "FlexTool's either, this message comes again.",
        "- Or move the data to a new database through an Excel file:",
        f"    flextool-export-to-tabular {url} MODEL.xlsx",
        "    flextool-read-tabular-input sqlite:///NEW.sqlite --tabular-file-path MODEL.xlsx",
        "  If the second command names something that a FlexTool database does not take, correct it in the Excel file and "
        "run the command again.",
        "The new database has FlexTool's defaults: give the entities that should have another value a value of their "
        "own."])


def lists_refusal(found: Iterable[DefaultDifference], path: str | Path) -> str:
    """The text of the reset command for a database with :func:`not_flextools_lists` (``""``: it has none)."""
    lists = not_flextools_lists(found)
    return f"{lists}\n{_what_works(path)}" if lists else ""


def listed(names: Collection[str]) -> str:
    """``a, b and c``."""
    *first, last = names
    return f"{', '.join(first)} and {last}" if first else last
