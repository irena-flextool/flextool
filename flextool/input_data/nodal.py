"""Read a nodal-db file into an :class:`~flextool.input_data._data.InputData`.

The file is read with the reading functions of the package ``nodal_db``, which only this module imports. They give a model as
tables with the same columns for every version of the file, and refuse a file that they cannot read or that is not in
order: nothing here depends on how the file is stored, and no SQL of the file is run. What is FlexTool's own stays here: its
data version and defaults, its value lists and the forms of its values, and the sentences that say what is wrong.

The file is open from :func:`_open` to the end of its block, and no longer: nobody can write to it meanwhile. **Nothing in FlexTool
opens the file in another way in the block**, not even to look at its first bytes: on Linux, closing it there would end the
lock of the whole program. (``source_kinds.is_nodal_file`` remembers what it found for that reason.) For the same reason the
reads of one file in this program wait for each other, all of them in :func:`_turn`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any, Literal, NamedTuple

import polars as pl

from flextool import run_record
from flextool._errors import FlexToolConfigError, InputInUseError, InputTooSlowError, InputVersionError
from flextool.input_data._builder import WHOLE_PARAMETERS, InputBuilder, scalar_type
from flextool.input_data._data import (
    ArrayValue,
    ByName,
    InputData,
    MapValue,
    ParameterGroup,
    ParameterKey,
    SourceDetails,
    UnreadValue,
)
from flextool.input_data._request import (
    LONGEST_WAIT,
    Purpose,
    Wanted,
    check_alternatives,
    empty_scenario,
    no_such_scenario,
    unreadable_value,
    wanted_of,
)
from flextool.source_kinds import beside
from flextool.update_flextool.shipped_schema import shipped_schema

TEMPLATE = "flextool"
_AGAIN = "A nodal-db file cannot be upgraded yet: convert the Spine database again."

#: The levels of FlexTool's own parameters whose keys are numbers: nodal-db has no such kind of key, so they are texts in
#: the file (``NUMBER_DIMS`` of nodal-db-flextool, which writes them).
_NUMBER_LEVELS = frozenset({"delay_hours", "load"})
#: The form in which FlexTool has the keys of each kind of axis, and the column that holds them.
_KEY_TYPES = {"label": ("str", "texts"), "time_pattern": ("str", "texts"), "datetime": ("date_time", "times"),
              "period": ("date_time", "times"), "integer": ("float", "whole_numbers"), "float": ("float", "numbers")}
#: The name of a level for which the file has none, as of a Spine map without an index name.
_NO_NAME = "x"
#: In how long parts a read waits for another one of this program: on Windows, Ctrl+C has an effect only between them.
_PART_OF_WAIT = 0.2
_HEAD = ("parameter_id", "entity_id", "alternative_id")
_PAYLOAD = ("value_kind", "v_float", "v_int", "v_bool", "v_str", "v_datetime", "v_dur_months", "v_dur_micros")


def load_input(
    path: str | os.PathLike[str],
    scenario: str | None = None,
    *,
    alternatives: Literal["scenario", "all"] = "scenario",
    parameters: Iterable[str | ParameterKey] | Literal["names"] | None = None,
    classes: Iterable[str] | None = None,
    lock_timeout: float | None = None,
    purpose: Purpose = "use",
    logger: logging.Logger | None = None,
    time_limit: float | None = None,
) -> InputData:
    """The input in the nodal-db file *path*: the options, the result and the errors of
    :func:`flextool.input_data.spine.load_input`.

    *logger* changes nothing here: a nodal-db file is not migrated. A file that another program, or another thread of this
    one, is still using after *lock_timeout* seconds is an :class:`~flextool._errors.InputInUseError`. *time_limit* is how many
    seconds the reading may take after that (``None``: any). One that takes longer is an
    :class:`~flextool._errors.InputTooSlowError`."""
    check_alternatives(alternatives, scenario)
    if alternatives == "scenario" and scenario is None:
        raise FlexToolConfigError("No scenario to read: name one.")
    wanted = wanted_of(parameters, classes)
    path = Path(path)
    with _open(path, LONGEST_WAIT if lock_timeout is None else lock_timeout, time_limit) as reader:
        load = _Load(reader, path, scenario, wanted, _check_version(path, reader.properties, purpose))
        return load.read(defaults_for=purpose if scenario is not None or purpose == "export" else None)


# -- the file ------------------------------------------------------------------------------------------------


def _nodal_db(path: Path) -> Any:
    """The package ``nodal_db``, an optional one."""
    try:
        import nodal_db
    except Exception as exc:  # (a broken package can raise any error)
        why = "is not installed" if isinstance(exc, ModuleNotFoundError) and exc.name == "nodal_db" else f"does not load ({exc})"
        raise _cannot_read(path, f"which {why}") from exc
    database = getattr(nodal_db, "Database", None)
    if database is None:  # (Python also imports a folder that a removal has left)
        raise _cannot_read(path, "which is not complete here: a part of it is missing")
    if not hasattr(database, "reader"):
        raise _too_old(path, nodal_db)
    return nodal_db


def _cannot_read(path: Path, why: str) -> FlexToolConfigError:
    return FlexToolConfigError(f"{path.name} is a nodal-db file. FlexTool reads it with the Python package nodal-db, {why}. "
                               'Install it with:  pip install "flextool[nodal]"')


def _too_old(path: Path, nodal_db: Any) -> FlexToolConfigError:
    version = getattr(nodal_db, "__version__", None)
    found = "an older version" if version is None else f"version {version}"
    return _cannot_read(path, f"version 0.2 or newer; {found} is installed")


def _problems(path: Path, exc: Any) -> list[dict[str, Any]]:
    """The facts of each fault of an ``Inconsistent``. A build that does not give them yet is an old one, which shows only
    here: the class does not name the attribute."""
    if not hasattr(exc, "problems"):
        import nodal_db

        raise _too_old(path, nodal_db) from exc
    return exc.problems


@dataclass(eq=False)
class _Turns:
    """The reads of one file in this program, of which one goes on at a time."""

    lock: threading.Lock
    #: How many reads wait or go on.
    reads: int = 0
    #: The thread that reads now, and its reader.
    thread: int | None = None
    reader: Any = None


#: By the identity of the file (:func:`_identity`), as long as somebody reads it.
_turns: dict[Hashable, _Turns] = {}
_turns_lock = threading.Lock()


def _identity(file: Path) -> Hashable:
    """The same for every path of a file."""
    try:
        stat = file.stat()
    except OSError:
        return file
    return stat.st_dev, stat.st_ino


@contextmanager
def _turn(path: Path, file: Path, wait: float) -> Iterator[_Turns]:
    """Wait at most *wait* seconds until no other thread of this program reads the *file* of the user's *path*, and keep them away to
    the end of the block. The thread that reads it already goes on at once: waiting for itself would not end."""
    key = _identity(file)
    with _turns_lock:
        turns = _turns.setdefault(key, _Turns(threading.Lock()))
        turns.reads += 1
    try:
        if turns.thread == threading.get_ident():
            yield turns
            return
        ends = time.monotonic() + wait
        while not turns.lock.acquire(timeout=min(max(ends - time.monotonic(), 0.0), _PART_OF_WAIT)):
            if time.monotonic() >= ends:
                raise InputInUseError(path.name, wait, by_flextool=True)
        turns.thread = threading.get_ident()
        try:
            yield turns
        finally:
            turns.thread = turns.reader = None
            turns.lock.release()
    finally:
        with _turns_lock:
            turns.reads -= 1
            if not turns.reads:
                del _turns[key]


def being_read(path: Path) -> bool:
    """Whether a thread of this program is reading the nodal-db file *path* now, or waits to read it."""
    key = _identity(path.resolve())
    with _turns_lock:
        return key in _turns


def in_use(path: Path, wait: float) -> bool:
    """Whether another program still has the nodal-db file *path* open for writing after *wait* seconds.  ``False`` for one
    that this program is reading, and for one that cannot be opened for another reason, which :func:`load_input` tells."""
    try:
        with _open(path, wait):
            return False
    except InputInUseError as exc:
        return not exc.by_flextool
    except FlexToolConfigError:
        return False


@contextmanager
def _open(path: Path, wait: float, time_limit: float | None = None) -> Iterator[Any]:
    """A reader of the file, which is waited for *wait* seconds and closed at the end. What nodal-db finds wrong comes out as an
    error in FlexTool's words, with the *path* of the user: the file is opened by its own one, as nodal-db looks for the second
    file (``source_kinds.wal_of``) beside the name that it gets, and DuckDB beside the file behind a link.

    Within a read of the file in the same thread this is the reader of that one, with its time limit."""
    nodal_db = _nodal_db(path)
    file = path.resolve()
    begun = time.monotonic()
    try:
        with _turn(path, file, wait) as turns:
            if turns.reader is not None:
                yield turns.reader
                return
            left = max(wait - (time.monotonic() - begun), 0.0)
            with nodal_db.open(str(file)).reader(wait=left, time_limit=time_limit) as reader:
                turns.reader = reader
                yield reader
    except nodal_db.Busy as exc:
        raise InputInUseError(path.name, wait, by_flextool=exc.holder == "this_program") from exc
    except nodal_db.TimeLimit as exc:
        raise InputTooSlowError(f"{path} was not read within {exc.limit:g} seconds, so the reading was stopped.") from exc
    except nodal_db.SchemaMismatch as exc:
        raise InputVersionError(
            f"{path} has version {exc.found} of nodal-db's schema; this FlexTool reads version {exc.expected}. "
            + ("Update FlexTool, or convert the Spine database again with the version of nodal-db that belongs to this FlexTool."
               if exc.remedy == "update" else _AGAIN), "schema") from exc
    except nodal_db.NotNodalDb as exc:
        kind = "a DuckDB database, but not a nodal-db file" if exc.reason == "no_tables" else "not a nodal-db file"
        raise InputVersionError(f"{path} is {kind}.", "no_version") from exc
    except nodal_db.NodalDbError as exc:
        raise FlexToolConfigError(_not_readable(nodal_db, path, exc)) from exc


def _not_readable(nodal_db: Any, path: Path, exc: Exception) -> str:
    """What to say of a file that cannot be read for a reason that no caller looks for."""
    if isinstance(exc, nodal_db.Inconsistent):  # (at the opening; :meth:`_Load._wrong` has the others)
        return _not_in_order(path, f"a table in it is not as nodal-db makes it ({exc.names[0]})")
    if isinstance(exc, nodal_db.FileChanged):  # (also for a new time alone, which looks the same as a write)
        return f"{path} may have been changed by another program while FlexTool read it. Run the step again."
    if isinstance(exc, nodal_db.OutOfMemory):
        return f"There is not enough memory to read {path}. DuckDB says: {_first_line(exc.cause)}"
    if isinstance(exc, nodal_db.VersionTooOld):
        return (f"{path} was written by another version of DuckDB than the installed Python package nodal-db reads. Update the "
                f'package:  pip install --upgrade "flextool[nodal]"\nDuckDB says: {_first_line(exc.cause)}')
    if isinstance(exc, nodal_db.NoPermission):
        return _no_permission(path if Path(exc.path) == path.resolve() else exc.path)
    if isinstance(exc, nodal_db.UnreplayableWal):
        wal = Path(exc.wal).name
        return (f"{path} could not be read because of the file {wal} {beside(path)}. That file has changes to another version of "
                f"{path.name}: a program that was stopped left it there, or {path.name} was replaced since. Move {wal} to another "
                f"folder; {path.name} is then read without those changes.\nDuckDB says: {_first_line(exc.cause)}")
    if isinstance(exc, nodal_db.Damaged):
        return (f"{path} could not be read: the file is damaged or not complete. Use a copy of it, or convert the Spine database "
                f"again.\nDuckDB says: {_first_line(exc.cause)}")
    file = path.resolve()
    shown = f"{file}, to which {path} leads" if path.is_symlink() else path
    try:
        os.stat(file)  # (nodal-db calls a file that it cannot see one that is to be created)
    except PermissionError:
        return _no_permission(shown)
    except FileNotFoundError:
        return f"{shown}{',' if path.is_symlink() else ''} is not there any more."
    except OSError:
        pass
    if "?" in str(file):
        shown = f"{file}, to which {path} leads" if "?" not in str(path.absolute()) else path
        return f"DuckDB cannot open {shown}, as its path has a question mark. Rename the file or its folder."
    return f"{path} could not be read. nodal-db says: {exc}"


def _no_permission(refused: object) -> str:
    return (f"FlexTool may not read {refused}: check the permissions of the file and its folder, and whether another program has it "
            "open.")


def _first_line(text: str) -> str:
    return text.strip().split("\n")[0]


def _not_in_order(path: Path, what: str) -> str:
    """What to say of a file in which something is missing or stands twice. nodal-db looks for that when it writes, and DuckDB
    does not, so that another program can leave such a file; a Spine database refuses it."""
    return (f"{path} is not in order: {what}. Another program left the file like this. Repair it there, or convert the "
            "Spine database again.")


def _check_version(path: Path, properties: dict[str, str], purpose: Purpose) -> int:
    """The FlexTool data version of the file, which must be this FlexTool's (:class:`InputVersionError` if not)."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.data_version import newer_version_message

    template, version = properties.get("template_name"), properties.get("template_version")
    if template != TEMPLATE:
        what = "no template" if template is None else f"the template '{template}'"
        raise InputVersionError(
            f"{path} is a nodal-db file, but not a FlexTool database: it has {what}, not '{TEMPLATE}'.", "no_version")
    if version is None or not (version.isascii() and version.isdigit()):
        raise InputVersionError(
            f"The FlexTool data version of {path} is not readable: {version!r} is no whole number. {_AGAIN}", "unreadable")
    found = int(version)
    run_record.active().note_input(db_version=found)
    if found > FLEXTOOL_DB_VERSION:
        raise InputVersionError(newer_version_message(found, purpose=purpose), "newer", found)
    if found < FLEXTOOL_DB_VERSION:
        raise InputVersionError(
            f"The input database is at FlexTool data version {found}; this FlexTool needs version {FLEXTOOL_DB_VERSION}. {_AGAIN}",
            "older", found)
    return found


# -- reading -------------------------------------------------------------------------------------------------


class _Head(NamedTuple):
    """Where a stored value belongs, in ids of the file."""

    parameter: int
    entity: int
    alternative: int


class _Axis(NamedTuple):
    """The keys of one level of a map, in their order."""

    kind: str
    key_type: str
    keys: list


def _rows(table: Any, *columns: str) -> Iterator[tuple]:
    """The rows of a table of nodal-db, or of a frame, with these *columns*."""
    frame = table if isinstance(table, pl.DataFrame) else pl.DataFrame(table)
    return zip(*(frame.get_column(name).to_list() for name in columns), strict=True)


class _Load:
    """One load of the open file, which is at the data *version*."""

    def __init__(self, reader: Any, path: Path, scenario: str | None, wanted: Wanted, version: int) -> None:
        self._reader = reader
        self._path = path
        self._scenario = scenario
        self._wanted = wanted
        self._version = version
        self._dimensions: dict[str, list[str]] = {}
        self._parameters: dict[int, ParameterKey] = {}
        self._alternatives: dict[int, str] = {}
        self._entities: dict[int, tuple[str, ByName]] = {}

    def read(self, *, defaults_for: Purpose | None) -> InputData:
        from nodal_db import Inconsistent

        try:
            return self._read(defaults_for)
        except Inconsistent as exc:
            raise FlexToolConfigError(_not_in_order(self._path, self._wrong(exc.what, _problems(self._path, exc)[0]))) from exc

    def _wrong(self, what: str, problem: dict[str, Any]) -> str:
        """What is missing in the file, or stands twice, in FlexTool's words."""
        kind, cls, entity, missing = problem["kind"], problem["class_name"], problem["entity"], problem["missing"]
        parameter = f"the parameter '{cls}.{problem['parameter']}'"
        in_alternative = f"in the alternative '{problem['alternative']}'"
        id_ = "".join(f" (id {id_})" for id_ in list(missing.values())[:1])
        if what == "missing_owner":
            owner = next(iter(missing))
            if kind == "value" and owner == "entity" and entity is not None:
                return f"a value of {parameter} belongs to the entity '{entity}', which is of another class"
            of = {
                "default": "a default value",
                "type": "an allowed type of value",
                "activity": (f"the activity of the entity '{entity}' of the class '{cls}'" if entity is not None else
                             "the activity of an entity" + (f" {in_alternative}" if "alternative" not in missing else "")),
                "value": (f"a value of {parameter}" if owner != "parameter" else
                          f"a value of the entity '{entity}'" if entity is not None else "a value"),
            }.get(kind, f"'{problem['name']}'")
            return f"{of} belongs to no {owner} of the file{id_}"
        return {
            ("missing_class", "parameter"): f"the class of the parameter '{problem['parameter']}' is not in the file{id_}",
            ("missing_class", "entity"): f"the class of the entity '{entity}' is not in the file{id_}",
            ("missing_class", "dimension"): f"dimension {problem['position']} of the class '{cls}' is no "
                                            f"{'set of classes' if 'class_set' in missing else 'class'} of the file{id_}",
            ("missing_class", "class_set"): f"a member of the set of classes '{problem['class_set']}' is no class of the file{id_}",
            ("missing_value_list", "parameter"): f"the value list of {parameter} is not in the file{id_}",
            ("missing_value_list", "list_member"): f"a member of a value list is in the file, but not the list itself{id_}",
            ("missing_alternative", "scenario"): f"the scenario '{problem['scenario']}' has an alternative that is not in the file{id_}",
            ("elements", "entity"): f"the entity '{entity}' of the class '{cls}' does not have its elements "
                                    f"({', '.join(self._dimensions.get(cls, ())) or 'none'})",
            ("duplicate_entity", "entity"): f"the class '{cls}' has the entity '{entity}' twice",
            ("two_values", "default"): f"{parameter} has two default values",
            ("two_values", "value"): f"{parameter} has two values for the entity '{entity}' {in_alternative}",
        }.get((what, kind), f"something is missing, or stands twice, at '{problem['name']}'")

    def _read(self, defaults_for: Purpose | None) -> InputData:
        self._model = model = self._reader.structure()
        self._refuse_class_sets()
        self._alternatives = dict(_rows(model.alternatives, "id", "name"))
        scenarios = {name: [self._alternatives[id_] for id_ in ids] for name, ids in _rows(model.scenarios, "name", "alternative_ids")}
        if self._scenario is not None and self._scenario not in scenarios:  # (nodal-db ignores case)
            raise no_such_scenario(self._scenario)
        class_names = dict(_rows(model.classes, "id", "name"))
        self._dimensions = dict(_rows(model.classes, "name", "dimensions"))
        self._parameters = {id_: (class_names[cls], name) for id_, cls, name in _rows(model.parameters, "id", "class_id", "name")}
        self._lists = dict(_rows(model.value_lists, "id", "name"))
        self._list_of = {id_: value_list for id_, value_list in _rows(model.parameters, "id", "value_list_id") if value_list is not None}
        if defaults_for is not None:
            self._check_defaults(defaults_for)
        if self._scenario is not None and not scenarios[self._scenario]:
            raise empty_scenario()
        read_classes = self._wanted.classes_to_read(self._dimensions)
        self._read_keys = self._wanted.among(set(self._parameters.values()) | set(shipped_schema().parameters), read_classes)
        self._classes_read = None if read_classes is None else sorted(read_classes & set(self._dimensions))
        texts = [*_rows(model.metadata, "name", "value"),  # (and FlexTool's own markers, which nodal-db keeps as properties)
                 *((key.replace(":", "_", 1), value) for key, value in sorted(self._reader.properties.items()) if key.startswith("flextool:"))]
        self._builder = InputBuilder(
            list(self._alternatives.values()),
            scenarios,
            self._scenario,
            metadata=dict(texts),
            read=self._read_keys,
            read_classes=read_classes,
        )
        self._add_definitions(self._builder)
        entities = None
        if self._classes_read != []:
            entities = pl.DataFrame(self._reader.entities(self._scenario, self._classes_read))
            for id_, cls, name, elements, active in _rows(entities, "id", "class_id", "name", "element_names", "active"):
                self._entities[id_] = place = class_names[cls], tuple(elements) or (name,)
                self._builder.add_entity(*place, active=active is not False)
        if self._scenario is None:
            self._builder.add_details(self._read_details(texts, entities))
        if not self._wanted.names_only and entities is not None:
            self._read_values()
        return self._builder.build()

    def _refuse_class_sets(self) -> None:
        """Refuse a class with a dimension that is a set of classes: nodal-db has such, and FlexTool and Spine do not."""
        for cls, dimensions, are_sets in _rows(self._model.classes, "name", "dimensions", "dimension_is_set"):
            if any(are_sets or ()):
                at = are_sets.index(True)
                raise FlexToolConfigError(
                    f"FlexTool cannot read {self._path}: dimension {at + 1} of the class '{cls}' is a set of classes ('{dimensions[at]}'), "
                    "which FlexTool does not have. Give the class a dimension that is one class, or convert the Spine database again.")

    # -- definitions

    def _add_definitions(self, builder: InputBuilder) -> None:
        for name, dimensions, active, description in _rows(self._model.classes, "name", "dimensions", "active_by_default", "description"):
            builder.add_class(name, dimensions, active_by_default=bool(active), description=description)
        self._members: dict[str, list] = {name: [] for name in self._lists.values()}
        for of_list, *payload in _rows(self._model.list_members, "value_list_id", *_PAYLOAD):
            name = self._lists[of_list]
            self._members[name].append(self._own(payload, f"A member of the value list '{name}' could not be read: ")[0])
        for name, values in self._members.items():
            builder.add_value_list(name, values)
        for id_, description, value_list, *payload in _rows(self._model.parameters, "id", "description", "value_list_id", *_PAYLOAD):
            cls, name = self._parameters[id_]
            default, type_ = self._own(payload, f"The default value of parameter '{name}' of class '{cls}' could not be read: ")
            builder.add_definition(cls, name, default, type_, value_list=self._lists.get(value_list), description=description)

    def _own(self, payload: Sequence, problem: str) -> tuple[Any, str | None]:
        """The value and type of a default or of a member of a value list. A whole number stays one for a run, as from
        a Spine database."""
        try:
            value, type_ = _scalar(payload)
        except ValueError as exc:
            if self._scenario is not None:
                raise FlexToolConfigError(f"{problem}{exc}") from exc
            return UnreadValue(b"", f"{problem}{exc}"), payload[0]
        return (float(value) if type(value) is int and self._scenario is None else value), type_

    def _check_defaults(self, purpose: Purpose) -> None:
        """Refuse a file whose defaults or ``active_by_default`` flags are not FlexTool's, as
        :func:`~flextool.input_data._database_checks.check_defaults` does."""
        from flextool.update_flextool.shipped_defaults import differences_message, input_differences, not_flextools_lists

        builder = InputBuilder([], {})
        self._add_definitions(builder)
        found = input_differences(builder.build())
        if found and not (self._scenario is None and not_flextools_lists(found)):
            raise FlexToolConfigError(differences_message(found, purpose=purpose))

    def _read_details(self, texts: list[tuple[str, str]], entities: pl.DataFrame | None) -> SourceDetails:
        """What only a load of every alternative takes from the file."""
        descriptions: dict[str, dict[ByName, str]] = defaultdict(dict)
        names: dict[str, dict[ByName, str]] = defaultdict(dict)
        activity: dict[str, dict[ByName, dict[str, bool]]] = defaultdict(dict)
        if entities is not None:
            for id_, name, text in _rows(entities, "id", "name", "description"):
                cls, byname = self._entities[id_]
                if self._dimensions[cls]:
                    names[cls][byname] = name
                if text:
                    descriptions[cls][byname] = text
            for id_, alternative, active in _rows(self._reader.activity(), "entity_id", "alternative_id", "active"):
                if id_ in self._entities:
                    cls, byname = self._entities[id_]
                    activity[cls].setdefault(byname, {})[self._alternatives[alternative]] = active
        groups, group_of = self._read_groups()
        return SourceDetails(
            self._version,
            texts,
            dict(_rows(self._model.alternatives, "name", "description")),
            dict(_rows(self._model.scenarios, "name", "description")),
            dict(descriptions),
            dict(names),
            dict(activity),
            self._read_types(),
            groups,
            group_of,
        )

    def _read_types(self) -> dict[ParameterKey, tuple[str, ...]]:
        found: dict[ParameterKey, set[tuple[str, int]]] = defaultdict(set)
        for parameter, kind, levels, kinds in _rows(self._model.types, "parameter_id", "value_kind", "levels", "level_kinds"):
            type_ = _type_word(kind) if not levels else "array" if kinds == ["integer"] else "map"
            found[self._parameters[parameter]].add((type_, levels))
        return {
            key: tuple(f"{levels}d_map" if type_ == "map" else type_ for type_, levels in sorted(types))
            for key, types in found.items()
        }

    def _read_groups(self) -> tuple[dict[str, ParameterGroup], dict[ParameterKey, str]]:
        """The parameter groups, which nodal-db keeps for the programs that show a file, in one property."""
        try:
            shown = json.loads(self._reader.properties.get("presentation", "{}"))
            groups = {g["name"]: ParameterGroup(g["order"], g["color"]) for g in shown.get("parameter_groups", ())}
            member_of = dict(shown.get("parameter_group_membership", {}))
        except (ValueError, KeyError, TypeError, AttributeError):  # (they only order what is shown)
            return {}, {}
        named = ((key, member_of.get(".".join(key))) for key in self._parameters.values())
        return groups, {key: group for key, group in named if group in groups}

    # -- values

    def _read_values(self) -> None:
        """Choose the values by their keys, then read those: the scenario's, and the facts of the whole database."""
        keys = pl.DataFrame(self._reader.value_keys(self._scenario, self._classes_read))
        self._whole = {id_ for id_, key in self._parameters.items() if key in WHOLE_PARAMETERS}
        self._chosen: set[_Head] = set()
        to_read: dict[_Head, str] = {}
        for *ids, form, wins in _rows(keys, *_HEAD, "form", "wins"):
            head = _Head(*ids)
            self._builder.note_stored(*self._place(head), null=form == "cleared")
            if wins is not False and (self._read_keys is None or self._parameters[head.parameter] in self._read_keys):
                self._chosen.add(head)
            if head in self._chosen or head.parameter in self._whole:
                to_read[head] = form
        while to_read:
            to_read = self._read_some(to_read)

    def _read_some(self, to_read: dict[_Head, str]) -> dict[_Head, str]:
        """Add the values *to_read*, and give back those that are left after one that nodal-db could not read."""
        from nodal_db import Inconsistent

        columns = zip(*to_read, strict=True)
        keys = pl.DataFrame([pl.Series(name, ids, pl.Int64) for name, ids in zip(_HEAD, columns, strict=True)])
        self._axes: dict[int, _Axis] = {}
        try:
            for part in self._reader.values(keys):
                for id_, kind, *lists in _rows(part.axes, "id", "kind", *(columns := ("texts", "times", "whole_numbers", "numbers"))):
                    key_type, column = _KEY_TYPES[kind]
                    found = lists[columns.index(column)]
                    self._axes[id_] = _Axis(kind, key_type, found if key_type == "str" else
                                            [key.isoformat() for key in found] if column == "times" else list(map(float, found)))
                for head in self._add_part(part):
                    del to_read[head]
        except Inconsistent as exc:
            if exc.what != "broken_value":
                raise
            for problem in _problems(self._path, exc):
                head = _Head(*problem["key"])
                del to_read[head]
                type_ = _type_word(problem["value_kind"]) if problem["form"] == "scalar" else "map"
                self._add(head, type_, lambda problem=problem: _broken(problem))
            return to_read
        return {}

    def _add_part(self, part: Any) -> Iterator[_Head]:
        for *ids, payload in _with_payload(part.scalars):
            head = _Head(*ids)
            self._add(head, payload[0], lambda payload=payload: _scalar(payload))
            yield head
        for ids, of_value in groupby(_with_payload(part.entries, "axis_ids", "level_names", "at"), key=lambda row: row[:3]):
            head, entries = _Head(*ids), [row[3:] for row in of_value]
            self._add(head, "map", lambda head=head, entries=entries: self._map_of_entries(head.parameter, entries))
            yield head
        for *ids, axes, names, numbers, whole_numbers in _rows(part.series, *_HEAD, "axis_ids", "level_names", "numbers", "whole_numbers"):
            head, leaves = _Head(*ids), whole_numbers if numbers is None else numbers
            self._add(head, "map", lambda head=head, axes=axes, names=names, leaves=leaves: (
                self._map_of_series(head.parameter, axes, names, leaves)))
            yield head

    def _place(self, head: _Head) -> tuple[str, str, ByName, str]:
        return *self._parameters[head.parameter], self._entities[head.entity][1], self._alternatives[head.alternative]

    def _add(self, head: _Head, type_: str, read: Callable[[], tuple[Any, str | None]]) -> None:
        """Add the value that *read* gives; *type_* is for the message of one that cannot be read."""
        cls, parameter, byname, alternative = self._place(head)
        value: Any = None
        found: str | None = None
        problem: Exception | None = None
        try:
            value, found = read()
            self._check_listed(head.parameter, value)
        except ValueError as exc:
            problem = unreadable_value((cls, parameter), byname, alternative, found or type_, exc)
            problem.__cause__ = exc
        if head.parameter in self._whole:  # (it may belong to another scenario: only a value of this one stops the run)
            whole = (value, found) if problem is None else (UnreadValue(b""), type_)
            self._builder.add_whole_value(cls, parameter, byname, alternative, *whole)
        if head not in self._chosen:
            return
        if problem is None:
            try:
                self._builder.add_value(cls, parameter, byname, alternative, value, found)
                return
            except FlexToolConfigError as refused:  # (a key that stands twice, or a NaN)
                problem = refused
        if self._scenario is not None:
            raise problem
        self._builder.add_value(cls, parameter, byname, alternative, UnreadValue(b"" if value is None else _as_stored(value), str(problem)), found or type_)

    def _check_listed(self, definition: int, value: Any) -> None:
        """``ValueError`` for a *value* that is not in the value list of its parameter. A Spine database takes no such value, so
        that nothing after the loader looks at it."""
        value_list = self._lists.get(self._list_of.get(definition))
        if value_list is None or value is None:
            return
        members = self._members[value_list]
        if not any(value == member and isinstance(value, bool) == isinstance(member, bool) for member in members):
            for member in members:
                if isinstance(member, UnreadValue) and member.problem is not None:  # (it may be this value)
                    raise ValueError(member.problem)
            shown = f"'{value}'" if isinstance(value, str) else value if isinstance(value, (bool, int, float)) else "a map or an array"
            raise ValueError(f"{shown} is not in the value list '{value_list}' ({', '.join(map(str, members))})")

    def _levels(self, parameter: int, names: Sequence[str | None], axes: Sequence[int]) -> list[tuple[str, str, list]]:
        """The name, key type and keys of each level of a map on the *axes*."""
        levels = []
        for name, id_ in zip(names, axes, strict=True):
            _, key_type, keys = self._axes[id_]
            if name in _NUMBER_LEVELS and key_type == "str" and self._parameters[parameter] in shipped_schema().parameters:
                key_type, keys = "float", [float(key) for key in keys]
            levels.append((_NO_NAME if name is None else name, key_type, keys))
        return levels

    def _map_of_entries(self, parameter: int, entries: list[tuple]) -> tuple[Any, str]:
        """The map of a value that has texts or gaps, from its *entries* in their order: the axes, the names of the levels, the
        place at each axis and the payload."""
        paths, plain = [], True
        for (axes, names), alike in groupby(entries, key=lambda row: row[:2]):
            levels = self._levels(parameter, names, axes)
            for _, _, at, payload in alike:
                leaf, kind = _scalar(payload)
                if isinstance(leaf, UnreadValue):  # (a date or a duration)
                    leaf, plain = {"type": kind, **json.loads(leaf.stored)}, False
                paths.append((at, levels, leaf))
        return _finished(_nested(paths, 0), plain=plain, array=self._is_array(entries[0][0]))

    def _is_array(self, axes: Sequence[int]) -> bool:
        return self._axes[axes[-1]].kind == "integer"

    def _map_of_series(self, parameter: int, axes: list[int], names: list[str | None], leaves: list) -> tuple[Any, str]:
        """The map of a value with a number for each combination of its keys, of which the last level runs fastest."""
        levels = self._levels(parameter, names, axes)

        def under(depth: int, first: int) -> MapValue:
            name, key_type, keys = levels[depth]
            if depth == len(levels) - 1:
                return MapValue(name, key_type, keys, leaves if len(keys) == len(leaves) else leaves[first : first + len(keys)])
            step = math.prod(len(below) for _, _, below in levels[depth + 1 :])
            return MapValue(name, key_type, keys, [under(depth + 1, first + step * at) for at in range(len(keys))])

        return _finished(under(0, 0), plain=True, array=self._is_array(axes))


# -- the stored forms ----------------------------------------------------------------------------------------


def _with_payload(table: Any, *columns: str) -> Iterator[tuple]:
    """The rows of a table with a value in each: the ids, the *columns*, and the payload as one."""
    frame = pl.DataFrame(table)
    return zip(*(frame.get_column(name).to_list() for name in (*_HEAD, *columns)), _rows(frame, *_PAYLOAD), strict=True)


def _type_word(kind: str) -> str:
    """FlexTool's word for a *kind* of single value."""
    return {"string": "str", "int": "float"}.get(kind, kind)


#: Why a value cannot be read, by nodal-db's word for it.
_REASONS = {
    "levels": "one of its levels has no keys",
    "missing_axis": "the keys of one of its levels are not in the file",
    "unknown_axis_kind": "the keys of one of its levels are of a kind that nodal-db does not have",
    "axis_keys": "keys of one of its levels are missing, or do not fit together",
    "position": "a part of it stands at a place for which there is no key",
    "length": "it does not have as many values as its keys ask for",
    "unknown_kind": "a part of it is of a kind that nodal-db does not have",
    "no_content": "its content, or a part of it, is missing",
}


def _broken(problem: dict[str, Any]) -> tuple[Any, str | None]:
    if problem["reason"] == "unknown_kind" and problem["form"] == "scalar":
        raise _unknown_kind(problem["value_kind"])
    raise ValueError(_REASONS.get(problem["reason"], "its keys and its content do not fit together"))


def _unknown_kind(kind: str) -> ValueError:
    return ValueError(f"its content is of the kind '{kind}', which nodal-db does not have")


#: Which columns of a payload have the content of each kind.
_CONTENT = {"float": slice(0, 1), "int": slice(1, 2), "bool": slice(2, 3), "string": slice(3, 4), "date_time": slice(4, 5),
            "duration": slice(5, 7)}


def _scalar(payload: Sequence) -> tuple[Any, str | None]:
    """The value and type of one stored number, text or boolean; a date or duration, which no parameter takes, in the
    form in which a Spine database has it. ``ValueError`` for a duration that has no such form, and for a default or a member of
    a value list whose kind is unknown or whose content is missing: nodal-db tells that of values only."""
    kind, *columns = payload
    if kind is None or kind == "cleared":
        return None, None
    if kind not in _CONTENT:
        raise _unknown_kind(kind)
    content = columns[_CONTENT[kind]]
    if None in content:
        raise ValueError(_REASONS["no_content"])
    if kind == "duration":
        return _kept(_duration(*content)), kind
    (value,) = content
    return (_kept(value.isoformat()), kind) if kind == "date_time" else (value, scalar_type(value))


def _kept(text: str) -> UnreadValue:
    return UnreadValue(json.dumps({"data": text}).encode())


def _duration(months: int, microseconds: int) -> str:
    """A duration as Spine writes it, in its largest whole unit: ``1Y``, ``3M``, ``2D``, ``90m``."""
    if months and not microseconds:
        return f"{months // 12}Y" if months % 12 == 0 else f"{months}M"
    for unit, seconds in (("D", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        if not months and microseconds % (seconds * 1_000_000) == 0:
            return f"{microseconds // (seconds * 1_000_000)}{unit}"
    raise ValueError(f"a duration of {months} months and {microseconds} microseconds")


def _nested(paths: list[tuple], depth: int) -> MapValue:
    """The map of its leaves, each ``(the place of its key at each level, the levels, the leaf)``, in the order of the
    places."""
    name, key_type, keys = max((levels for _, levels, _ in paths), key=len)[depth]
    found: list[tuple[Any, Any]] = []
    for place, group in groupby(paths, key=lambda path: path[0][depth]):
        below = list(group)
        ends = [path for path in below if len(path[0]) == depth + 1]
        if ends and len(ends) < len(below):
            raise ValueError(f"the key '{keys[place]}' has both a value and keys below it")
        found += [(keys[place], leaf) for _, _, leaf in ends] or [(keys[place], _nested(below, depth + 1))]
    return MapValue(name, key_type, [key for key, _ in found], [leaf for _, leaf in found])


def _finished(value: MapValue, *, plain: bool, array: bool) -> tuple[Any, str]:
    """The value and type of a map that was read. *array*: its last level is the numbering of an array. One that holds
    an array below a key, or (not *plain*) a date or a duration, is kept unread, as from a Spine database."""
    if not array:
        return (value if plain else UnreadValue(_as_stored(value))), "map"
    whole = _with_arrays(value)
    if isinstance(whole, ArrayValue):
        return (whole if plain else UnreadValue(_as_stored(whole))), "array"
    return UnreadValue(_as_stored(whole)), "map"


def _with_arrays(value: MapValue) -> MapValue | ArrayValue:
    if value.values and isinstance(value.values[0], MapValue):
        return MapValue(value.index_name, value.key_type, value.indexes, [_with_arrays(leaf) for leaf in value.values])
    first = value.values[0]
    type_ = first["type"] if isinstance(first, dict) else scalar_type(first)
    return ArrayValue("i", type_, value.values)


def _as_stored(value: Any) -> bytes:
    """A value in the form in which a Spine database has it, for the tools that show what is kept unread."""
    if isinstance(value, UnreadValue):
        return value.stored

    def node(value: Any) -> Any:
        if isinstance(value, ArrayValue):
            return {"type": "array", "value_type": value.value_type,
                    "data": [leaf["data"] if isinstance(leaf, dict) else leaf for leaf in value.values]}
        if isinstance(value, MapValue):
            return {"type": "map", "index_type": value.key_type, "index_name": value.index_name,
                    "data": [[key, node(leaf)] for key, leaf in zip(value.indexes, value.values, strict=True)]}
        return value

    whole = node(value)
    if isinstance(whole, dict):
        del whole["type"]  # (the type of a whole value stands beside it)
    return json.dumps(whole).encode()
