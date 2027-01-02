"""Write input data to a Spine database: :func:`write_input` and :func:`keep_values`.

The database is opened once and locked for writing before anything of it is read, so that no other program changes it between
the checks and the commit.  Everything is one SQLite transaction: an error, also one inside the commit, leaves the file byte for
byte as it was.  SQLite does not always see to that itself: a commit larger than its memory goes to the file in parts, and
after a full disk they are taken back only by the next connection, which is therefore opened here at once.  The session and the engine are closed before the functions return or raise (Windows)."""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from spinedb_api import Asterisk, DatabaseMapping, SpineDBAPIError, SpineDBVersionError
from spinedb_api.exception import NothingToCommit
from spinedb_api.filters.tools import clear_filter_configs
from sqlalchemy import event

from flextool._errors import FlexToolConfigError
from flextool.input_data import ArrayValue, MapValue, StoredValue
from flextool.input_data._builder import scalar_type
from flextool.input_data._database_checks import check_version, schema_refusal
from flextool.input_data._when_free import TURN, Wait, Waiting, in_use
from flextool.input_data.spine import map_keys, map_value
from flextool.input_derivation._validators._common import value_label
from flextool.input_writer._changes import ByName, Change, InputWriteError, KeptValues, Refusal, Value, Written
from flextool.input_writer._checks import Choice, Facts, Plan, PlannedValue, problems
from flextool.sqlite_url import sqlite_file_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.data_version import stored_data_version
from flextool.update_flextool.db_handle import (
    DatabaseNotOpenedError,
    closed_after,
    database_mapping,
    database_url,
    named_as_the_user_does,
    open_read_only,
    shown_url,
)
from flextool.update_flextool.extensions import install_into, with_dependencies
from flextool.update_flextool.frozen import is_locked
from flextool.update_flextool.left_journal import JournalLeftError, take_back

_logger = logging.getLogger(__name__)

#: A value as Spine stores it: its text and its type.
Stored = tuple[bytes, str | None]
_NULL: Stored = (b"null", None)
#: The types of a stored scalar.
_SCALARS = (None, "float", "str", "bool")


def write_input(target: str | os.PathLike[str], changes: Iterable[Change], message: str, *,
                extensions: Iterable[str], wait: float | Wait, keep_existing: bool, without: Collection[Refusal],
                data_version: int | None) -> Written:
    """:func:`flextool.input_writer.write_input`."""
    if not message:
        raise ValueError("a write needs a message for the commit")
    extensions = sorted(with_dependencies(extensions))
    current = data_version in (None, FLEXTOOL_DB_VERSION)
    plan = Plan(changes, stored_form, types=current)
    done = Written(0, ())
    with _told(target, wait, "written") as file, _open_for_writing(file, data_version) as db:
        added = install_into(db, extensions) if extensions else frozenset()
        writer = _Writer(db, plan, current)
        kept = writer.keep_existing() if keep_existing else ()
        done = Written(0, (), kept)
        if found := problems(plan, writer.facts, keep_existing=keep_existing):
            left_out = plan.leave_out(found, writer.facts)
            rest = plan.rest(left_out, writer.facts, keep_existing=keep_existing)
            refused = list(found.values())
            if not set(refused) <= set(without):
                raise InputWriteError("\n  - ".join([
                    f"{file.name} was not changed: {len(refused)} of the changes {'does' if len(refused) == 1 else 'do'} not fit it.",
                    *map(str, refused)]), refused, rest)
        if keep_existing:
            kept += writer.other_orders()
            done = Written(0, (), kept)
        changed = writer.apply()
        if changed or added:
            done = Written(changed, tuple(sorted(added)), kept)
            if db.engine.dialect.name == "sqlite":
                event.listen(db.engine, "commit", lambda connection: _commit_when_free(connection, file.waiting))
            event.listen(db.session(), "after_commit", file.is_committed)
            try:
                db.commit_session(message)
            except NothingToCommit:                 # what was taken away came back as it was
                done = Written(0, (), kept)
    return done


def keep_values(target: str | os.PathLike[str], cls: str, alternative: str, *, wait: float | Wait) -> KeptValues:
    """:func:`flextool.input_writer.keep_values`."""
    with _told(target, wait, "read") as file:
        # The address without its filters: a renamer would hide the class.
        source = file.path or clear_filter_configs(str(file.source))
        rows = file.waiting.turns(lambda seconds: _rows_of(source, cls, alternative, seconds))
    return KeptValues(cls, alternative, rows)


def _rows_of(source: str | os.PathLike[str], cls: str, alternative: str, seconds: float) -> dict[tuple[ByName, str], PlannedValue]:
    with open_read_only(source, seconds) as (db, _instructions):
        check_version(db, _logger)
        return {(tuple(item["entity_byname"]), item["parameter_definition_name"]): _planned((item["value"], item["type"]))
                for item in db.find_parameter_values(entity_class_name=cls, alternative_name=alternative)}


def numbers_of(kept: KeptValues) -> list[tuple[ByName, str, tuple, Any]]:
    """:func:`flextool.input_writer.numbers_of`."""
    found: list[tuple[ByName, str, tuple, Any]] = []
    for (byname, parameter), planned in sorted(kept.rows.items(), key=lambda row: row[0]):
        stored, type_ = planned.stored
        value = map_value(json.loads(stored)) if type_ == "map" else json.loads(stored)
        found += [(byname, parameter, *cell) for cell in _cells(stored.decode() if value is None and type_ == "map" else value)]
    return found


def _cells(value: Any) -> Iterator[tuple[tuple, Any]]:
    if not isinstance(value, MapValue):
        yield (), value
        return
    for key, leaf in zip(value.indexes, value.values):
        for keys, number in _cells(leaf):
            yield (key, *keys), number


def _planned(stored: Stored) -> PlannedValue:
    value, type_ = stored
    return PlannedValue(stored, Choice(type_, json.loads(value) if type_ in _SCALARS else value))


# -- the stored form -----------------------------------------------------------------------------------------


def stored_form(value: Any) -> tuple[Stored, Value]:
    """The *value* of a parameter as Spine stores it, byte for byte (``spinedb_api.to_database``, which takes six times as long
    for an hourly year), and the value itself with the keys of its maps as they are stored: two forms of one time are one key.
    ``ValueError`` for what is no value of a parameter."""
    if isinstance(value, MapValue):
        value = _with_stored_keys(value)
        return (_text(_map_node(value)), "map"), value
    if isinstance(value, ArrayValue):
        return (_text(_array_node(value)), "array"), value
    if value is not None and not isinstance(value, (bool, int, float, str)):
        raise ValueError(f"a parameter cannot hold {type(value).__name__}")
    return (_text(value), scalar_type(value)), value


def _text(node: Any) -> bytes:
    try:
        return json.dumps(node, allow_nan=False).encode()
    except ValueError:                      # an infinite number (a limit that is left out) or NaN: which, is seen in the text
        text = json.dumps(node)
        json.loads(text, parse_constant=_refuse_nan)
        return text.encode()


def _refuse_nan(constant: str) -> None:
    if constant == "NaN":
        raise ValueError("a number is not a number (NaN)")


def _with_stored_keys(value: MapValue) -> MapValue:
    if len(value.indexes) != len(value.values):
        raise ValueError(f"a map has {len(value.indexes)} keys and {len(value.values)} values")
    leaves = value.values
    if not set(map(type, leaves)) <= {float, int, str, bool, type(None)}:
        leaves = [_with_stored_keys(leaf) if isinstance(leaf, MapValue) else leaf for leaf in leaves]
        for leaf in leaves:
            if leaf is not None and not isinstance(leaf, (float, int, str, MapValue)):
                raise ValueError(f"a map holds numbers, texts and maps, not {type(leaf).__name__}")
    return MapValue(value.index_name, value.key_type, _stored_keys(value), leaves)


def _map_node(value: MapValue) -> dict:
    leaves, below = value.values, 0
    if MapValue in map(type, leaves):
        leaves = [{"type": "map", **_map_node(leaf)} if isinstance(leaf, MapValue) else leaf for leaf in leaves]
        below = max(leaf["rank"] for leaf in leaves if isinstance(leaf, dict))
    return {"index_type": value.key_type, "rank": below + 1, "data": list(map(list, zip(value.indexes, leaves))),
            **_label_of(value.index_name, "x")}


def _stored_keys(value: MapValue) -> list:
    """The keys in their one stored form, whichever form of a date-time or duration they come in."""
    if value.key_type == "float":
        if not all(isinstance(key, (float, int)) and math.isfinite(key) for key in value.indexes):
            raise ValueError("a key of the map is not a (finite) number")
    elif not all(isinstance(key, str) for key in value.indexes):
        raise ValueError("a key of the map is not a text")
    try:
        return map_keys(value.key_type, value.indexes)
    except (SpineDBAPIError, ArithmeticError) as exc:
        raise ValueError(str(exc)) from exc


def _array_node(value: ArrayValue) -> dict:
    if value.value_type not in ("float", "str"):
        raise ValueError(f"an array holds numbers (float) or texts (str), not {value.value_type}")
    kinds = (float, int) if value.value_type == "float" else str
    if not all(entry is None or isinstance(entry, kinds) for entry in value.values):
        raise ValueError(f"an array of {'numbers' if value.value_type == 'float' else 'texts'} holds something else")
    data = [entry if entry is None or value.value_type == "str" else float(entry) for entry in value.values]
    return {"value_type": value.value_type, "data": data, **_label_of(value.index_name, "i")}


def _label_of(name: str, default: str) -> dict[str, str]:
    return {} if name in ("", default) else {"index_name": name}


# -- the open database ---------------------------------------------------------------------------------------


class _File:
    """The database of one call: where it is, its names for messages, and how far the call has come."""

    def __init__(self, target: str | os.PathLike[str], wait: float | Wait) -> None:
        self.source: str | os.PathLike[str] = target
        self.path: Path | None = None
        self.name = self.full_name = os.fspath(target)
        self._wait, self.waiting = wait, Waiting(self.full_name, wait)
        self.locked = self.committed = False

    def find(self) -> None:
        """Ask a server for the database behind its address, and tell a path from a URL as ``load_input`` does."""
        if isinstance(self.source, str):
            self.source = database_url(self.source)
        self.path = sqlite_file_path(self.source)
        if self.path is not None and "://" not in str(self.source):
            self.source = self.path
        self.full_name = str(self.path) if self.path is not None else shown_url(str(self.source))
        self.name = self.path.name if self.path is not None else self.full_name
        self.waiting = Waiting(self.full_name, self._wait)

    def is_committed(self, _session: Any) -> None:
        self.committed = True

    def after_a_failed_write(self) -> str:
        """Bring the file back to what it was, if SQLite has not done it, and say so."""
        try:
            if self.path is not None:
                take_back(self.path, 0)
        except JournalLeftError as exc:
            return f"{str(exc)[0].upper()}{str(exc)[1:]}."
        except sqlite3.Error:       # (locked by a program that came after this one: SQLite took the change back for it)
            pass
        return "It was not changed."


@contextmanager
def _told(target: str | os.PathLike[str], wait: float | Wait, done: str) -> Iterator[_File]:
    """The place of the database *target*.  What goes wrong in the block is an :class:`InputWriteError`, in which the database
    could not be *done* (``written`` or ``read``); after the commit it is a warning, as the values are in the database."""
    file = _File(target, wait)
    try:
        file.find()
        yield file
    except DatabaseNotOpenedError as exc:
        raise InputWriteError(str(exc)) from exc
    except FlexToolConfigError:
        raise
    except SpineDBVersionError as exc:
        raise schema_refusal(str(file.source), exc) from None
    except Exception as exc:
        if file.committed:
            _logger.warning("%s was written.  After that came an error: %s.", file.full_name, _reason(exc))
            return
        if is_locked(exc):
            said = in_use(file.name, file.waiting.seconds)
        elif file.locked or not isinstance(exc, SpineDBAPIError):
            said = f"{file.name} could not be {done}: {_reason(exc)}."
        else:
            raise InputWriteError(str(exc)) from exc
        raise InputWriteError(f"{said}  {file.after_a_failed_write()}" if done == "written" else said) from exc


@contextmanager
def _open_for_writing(file: _File, data_version: int | None) -> Iterator[DatabaseMapping]:
    """The database without the filters of its URL, locked for writing, at the *data_version* (``None``: this FlexTool's)."""
    with (named_as_the_user_does(file.full_name),
          closed_after(file.waiting.turns(lambda seconds: database_mapping(file.source, apply_filters=False, sqlite_timeout=seconds))) as db):
        if db.engine.dialect.name == "sqlite":
            sqlite = db.session().connection().connection.driver_connection
            file.waiting.turns(lambda seconds: _run_waiting(sqlite, "BEGIN IMMEDIATE", seconds))
            # The changes wait for nobody: a large one goes to the file before the commit where it can, and stays in memory
            # while another program reads.
            _wait_at_most(sqlite, 0)
        file.locked = True
        if data_version in (None, FLEXTOOL_DB_VERSION):
            check_version(db, _logger)
        elif (found := stored_data_version(db, "The input database")) != data_version:
            raise InputWriteError(f"{file.name} is at data version {found}, not {data_version}.  It was not changed.")
        yield db


def _wait_at_most(sqlite: sqlite3.Connection, seconds: float) -> None:
    """From now on a statement waits at most *seconds* for another program."""
    sqlite.execute(f"PRAGMA busy_timeout = {round(1000 * seconds)}")


def _run_waiting(sqlite: sqlite3.Connection, statement: str, seconds: float) -> None:
    _wait_at_most(sqlite, seconds)
    sqlite.execute(statement)


def _commit_when_free(connection: Any, waiting: Waiting) -> None:
    """Commit as soon as no other program reads.  SQLite keeps the change and lets nobody begin to read between two turns, so the
    readers come to an end.  The commit of SQLAlchemy, which comes next, then has nothing to do."""
    sqlite = connection.connection.driver_connection
    waiting.start()
    waiting.turns(lambda seconds: _run_waiting(sqlite, "COMMIT", seconds))
    _wait_at_most(sqlite, TURN)             # (Spine reads after its commit)


def _reason(exc: BaseException) -> str:
    """What went wrong, in the words of SQLite if it was its error: those around it name tables and statements."""
    seen: BaseException | None = exc
    while seen is not None and not isinstance(seen, sqlite3.Error):
        seen = seen.__cause__ or seen.__context__
    if seen is None:
        return str(exc).rstrip(".") or type(exc).__name__
    return "the file is read-only" if "readonly" in str(seen) else str(seen)


# -- writing -------------------------------------------------------------------------------------------------


class _Writer:
    """The :class:`Plan` against the open database *db*: what it has (:attr:`facts`), and the changes made in its session."""

    def __init__(self, db: DatabaseMapping, plan: Plan, current: bool) -> None:
        self._db, self._plan = db, plan
        #: Whether the file has values that are removed in this write: then Spine takes a new one of the same names for theirs.
        self._replaces_all = plan.remove_all is not None and db.query(db.parameter_value_sq.c.id).first() is not None
        if plan.remove_all is not None:     # first, so that nothing of it is among the facts; without a commit it is undone
            for remove in (db.remove_parameter_value, *(() if plan.remove_all.keep_entities else (db.remove_entity,)),
                           db.remove_alternative, db.remove_scenario):
                remove(id=Asterisk)
        classes = {item["name"]: item for item in db.find_entity_classes()}
        dimensions = {name: tuple(item["dimension_name_list"]) for name, item in classes.items()}
        superclass_of = {item["subclass_name"]: item["superclass_name"] for item in db.find_superclass_subclasses()}
        superclasses = set(superclass_of.values())
        odd = superclasses | {name for name, of in dimensions.items() if of}
        self._beside: set[str] = set()      # the scenarios that keep their alternatives (keep_existing)
        self._class_ids = {name: item["id"] for name, item in classes.items()}
        self._definitions = {(item["entity_class_name"], item["name"]): item for item in db.find_parameter_definitions()}
        self._lists: dict[str, dict[Choice, Stored]] = {item["name"]: {} for item in db.find_parameter_value_lists()}
        for item in db.find_list_values():
            stored = item["value"], item["type"]
            self._lists[item["parameter_value_list_name"]][_planned(stored).choice] = stored
        self._alternatives = {item["name"]: item for item in db.find_alternatives()}
        self._scenarios = {item["name"]: item for item in db.find_scenarios()}
        ranks: dict[str, dict[str, int]] = {name: {} for name in self._scenarios}
        for link in db.find_scenario_alternatives() if plan.scenarios else ():
            ranks[link["scenario_name"]][link["alternative_name"]] = link["rank"]
        grown = {superclass_of[cls] for cls in plan.entities if cls in superclass_of}
        wanted = {of for cls in plan.classes for of in (cls, *dimensions.get(cls, ()))} | {
            cls for cls, superclass in superclass_of.items() if superclass in grown}
        #: ``{class: {byname: ids}}``: one, but for entities that cannot be told apart.
        self._entities: dict[str, dict[ByName, list]] = {cls: {} for cls in wanted}
        for item in db.find_entities() if wanted else ():
            if (cls := item["entity_class_name"]) in wanted:
                self._entities[cls].setdefault(tuple(item["entity_byname"]), []).append(item["id"])
        self.facts = Facts(
            dimensions, superclasses | {name for name, of in dimensions.items() if odd.intersection(of)},
            {key: item["parameter_value_list_name"] for key, item in self._definitions.items()}, self._lists,
            superclass_of, self._alternatives, ranks, self._entities,
            {(cls, byname) for cls, there in self._entities.items() for byname, ids in there.items() if len(ids) > 1},
            self._has_description, current)

    def _has_description(self, kind: str, key: Any, description: str) -> bool:
        if kind == "entities":
            cls, byname = key
            item = self._db.get_item("entity", id=self._entities[cls][byname][0])
        else:
            item = (self._alternatives if kind == "alternatives" else self._scenarios)[key]
        return item["description"] == description

    def keep_existing(self) -> tuple[str, ...]:
        """Take the values and the activities that the database has out of the plan; what they are.  The scenarios keep the
        alternatives that they have."""
        rows, plan, kept = self._stored_rows(), self._plan, []
        for key in [key for key in plan.values if (key[0], key[2]) in self._definitions and self._row(rows, *key) is not None]:
            del plan.values[key]
            kept.append(value_label(key[0], key[2], StoredValue(key[1], key[3], None, None)))
        for cls, byname, alternative in list(plan.activity):
            if cls in self.facts.dimensions and self._db.get_item(
                    "entity_alternative", entity_class_name=cls, entity_byname=byname, alternative_name=alternative):
                del plan.activity[cls, byname, alternative]
                kept.append(f"the activity of {cls} '{', '.join(byname)}' (alternative '{alternative}')")
        self._beside = plan.scenarios.keys() & self.facts.scenarios.keys()
        return tuple(kept)

    def other_orders(self) -> tuple[str, ...]:
        """The scenarios of the plan that keep an order of the alternatives in which others count than in the plan's."""
        found = []
        for name in self._plan.scenarios:
            if name in self._beside:
                alternatives = self._plan.scenarios[name].alternatives
                ranks = {alternative: rank for rank, alternative in enumerate(alternatives, 1)} | dict(self.facts.scenarios[name])
                if sorted(alternatives, key=ranks.__getitem__) != list(alternatives):
                    found.append(f"the scenario '{name}' with another order of alternatives")
        return tuple(found)

    def apply(self) -> int:
        """Make the changes in the session; how many items changed."""
        rows = self._stored_rows()
        changed = self._remove_values(rows) + self._remove_alternatives() + self._add_alternatives() + self._add_entities()
        changed += self._set_activity() + self._set_values(rows) + self._set_scenarios() + self._set_metadata()
        return changed + (self._plan.remove_all is not None)

    def _stored_rows(self) -> dict[tuple[int, int], dict[int, int]]:
        """The ids of the stored values that the changes may concern: ``{(alternative, definition): {entity: value}}``."""
        plan, sq = self._plan, self._db.parameter_value_sq.c
        classes = {*(cls for cls, *_ in plan.values), *(removal.cls for removal in plan.removals)}
        names = {*(alternative for *_, alternative in plan.values), *(removal.alternative for removal in plan.removals)}
        alternatives = [id_ for name in names - set(plan.removed_alternatives) if (id_ := self._alternative_id(name)) is not None]
        rows: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)
        if alternatives and plan.remove_all is None:
            of_classes = [self._class_ids[cls].db_id for cls in classes if cls in self._class_ids and self._class_ids[cls].db_id is not None]
            for id_, entity, definition, alternative in self._db.query(
                    sq.id, sq.entity_id, sq.parameter_definition_id, sq.alternative_id).filter(
                    sq.alternative_id.in_(alternatives), sq.entity_class_id.in_(of_classes)):
                rows[alternative, definition][entity] = id_
        return rows

    def _alternative_id(self, name: str) -> int | None:
        """The id in the file; ``None`` for an alternative that is not in it."""
        return self._alternatives[name]["id"].db_id if name in self._alternatives else None

    def _remove_values(self, rows: dict[tuple[int, int], dict[int, int]]) -> int:
        """Remove what the plan does not write anew: a row that stays is updated."""
        gone: set[int] = set()
        for removal in self._plan.removals:
            alternative = self._alternative_id(removal.alternative)
            of_entity = None if removal.entity is None else {
                id_.db_id for id_ in self._entities[removal.cls].get(removal.entity, ())}
            for (cls, parameter), definition in self._definitions.items():
                if cls == removal.cls and removal.parameter in (None, parameter):
                    there = rows.get((alternative, definition["id"].db_id), {})
                    gone.update(row for entity, row in there.items() if of_entity is None or entity in of_entity)
        for cls, byname, parameter, alternative in self._plan.values if gone else ():
            gone.discard(self._row(rows, cls, byname, parameter, alternative))
        for row in gone:
            self._db.remove_parameter_value(id=row)
        return len(gone)

    def _row(self, rows: dict[tuple[int, int], dict[int, int]], cls: str, byname: ByName, parameter: str, alternative: str) -> int | None:
        ids = self._entities[cls].get(byname)
        there = rows.get((self._alternative_id(alternative), self._definitions[cls, parameter]["id"].db_id))
        return there.get(ids[0].db_id) if there and ids else None

    def _remove_alternatives(self) -> int:
        gone = [name for name in self._plan.removed_alternatives if name in self._alternatives]
        if gone:                    # what is not read yet would not go along, and be taken for that of a new one of the same name
            self._db.fetch_all("parameter_value", "entity_alternative", "scenario_alternative")
        for name in gone:
            self._db.remove_alternative(id=self._alternatives.pop(name)["id"])
        return len(gone)

    def _add_alternatives(self) -> int:
        changed = 0
        for name, description in self._plan.alternatives.items():
            item = self._alternatives.get(name)
            if item is None:
                self._alternatives[name] = self._db.add_alternative(name=name, description=description)
            elif description is not None and item["description"] != description:
                self._db.update_alternative(id=item["id"], description=description)
            else:
                continue
            changed += 1
        return changed

    def _add_entities(self) -> int:
        changed = 0
        for cls in sorted(self._plan.entities, key=lambda cls: len(self.facts.dimensions[cls])):
            there = self._entities[cls]
            for byname, description in self._plan.entities[cls].items():
                if byname not in there:
                    there[byname] = [self._db.add_entity(entity_class_name=cls, entity_byname=byname, description=description)["id"]]
                elif description is not None and self._db.get_item("entity", id=there[byname][0])["description"] != description:
                    self._db.update_entity(id=there[byname][0], description=description)
                else:
                    continue
                changed += 1
        return changed

    def _set_activity(self) -> int:
        changed = 0
        for (cls, byname, alternative), active in self._plan.activity.items():
            names = {"entity_class_name": cls, "entity_byname": byname, "alternative_name": alternative}
            item = self._db.get_item("entity_alternative", **names)
            if not item:
                self._db.add_entity_alternative(**names, active=active)
            elif item["active"] != active:
                self._db.update_entity_alternative(id=item["id"], active=active)
            else:
                continue
            changed += 1
        return changed

    def _set_values(self, rows: dict[tuple[int, int], dict[int, int]]) -> int:
        changed = 0
        for (cls, byname, parameter, alternative), planned in self._plan.values.items():
            definition = self._definitions[cls, parameter]
            stored = planned.stored
            of_list = self.facts.definitions[cls, parameter]
            if of_list is not None and stored != _NULL:
                stored = self._lists[of_list][planned.choice]       # (as the list has it: 1 or 1.0)
            value, type_ = stored
            row = self._row(rows, cls, byname, parameter, alternative)
            if row is not None:
                changed += self._replace(row, value, type_)
                continue
            if of_list is None and not self._replaces_all and alternative not in self._plan.removed_alternatives:
                # Checked already (_checks), and Spine's own checks take twice as long as the rest.
                self._db.add_item("parameter_value", check=False, entity_class_id=self._class_ids[cls], entity_id=self._entities[cls][byname][0],
                                  parameter_definition_id=definition["id"], alternative_id=self._alternatives[alternative]["id"],
                                  value=value, type=type_, list_value_id=None)
            else:
                self._db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=parameter,
                                             alternative_name=alternative, value=value, type=type_)
            changed += 1
        self._plan.values.clear()           # (they are in the session now, and the commit needs memory)
        return changed

    def _replace(self, row: int, value: bytes, type_: str | None) -> bool:
        item = self._db.get_item("parameter_value", id=row)
        if (item["value"], item["type"]) == (value, type_):
            return False
        if self._db.update_parameter_value(id=row, value=value, type=type_) is None:
            # Spine takes two forms of one value for equal and keeps the old one; a null between them does not let it.
            self._db.update_parameter_value(id=row, value=_NULL[0], type=_NULL[1])
            self._db.update_parameter_value(id=row, value=value, type=type_)
        return True

    def _set_scenarios(self) -> int:
        plan, db, changed = self._plan, self._db, 0
        ranks: dict[str, dict[str, Any]] = defaultdict(dict)
        for link in db.find_scenario_alternatives() if plan.scenarios or plan.appended else ():
            ranks[link["scenario_name"]][link["alternative_name"]] = link
        for name, scenario in plan.scenarios.items():
            item, was_so = self._scenarios.get(name), False
            if item is None:
                db.add_scenario(name=name, description=scenario.description)
            elif scenario.description is not None and item["description"] != scenario.description:
                db.update_scenario(id=item["id"], description=scenario.description)
            else:
                was_so = True
            there = sorted(ranks[name], key=lambda alternative: ranks[name][alternative]["rank"])
            if name in self._beside:
                links = {alternative: self._link(name, alternative, rank)
                         for rank, alternative in enumerate(scenario.alternatives, 1) if alternative not in ranks[name]}
                ranks[name] |= links
                was_so = was_so and not links
            elif there != list(scenario.alternatives):
                for link in ranks[name].values():
                    db.remove_scenario_alternative(id=link["id"])
                ranks[name] = {alternative: self._link(name, alternative, rank) for rank, alternative in enumerate(scenario.alternatives, 1)}
                was_so = False
            changed += not was_so
        for change in plan.appended:
            links = ranks[change.scenario]
            if change.alternative in links and not change.on_top:
                continue
            order = sorted(links, key=lambda alternative: links[alternative]["rank"])
            top = [change.alternative, *(name for name in order if name in change.below and name != change.alternative)]
            if order[-len(top):] == top:
                continue
            for name in top:
                if name in links:
                    db.remove_scenario_alternative(id=links.pop(name)["id"])
            first = max((link["rank"] for link in links.values()), default=0) + 1
            links |= {name: self._link(change.scenario, name, rank) for rank, name in enumerate(top, first)}
            changed += 1
        return changed

    def _set_metadata(self) -> int:
        changed = 0
        for name, change in self._plan.metadata.items():
            first, *others = [item for item in self._db.get_items("metadata") if item["name"] == name] or [None]
            value = change.value
            if first is None:
                self._db.add_metadata(name=name, value=value)
                changed += 1
                continue
            if change.joined is not None:
                stored = first["value"]
                for item in others:
                    stored = change.joined(stored, item["value"])
                value = change.joined(stored, value)
            for item in others:
                self._db.remove_metadata(id=item["id"])
            was_so = value == first["value"]
            if not was_so:
                self._db.update_metadata(id=first["id"], value=value)
            changed += bool(others) or not was_so
        return changed

    def _link(self, scenario: str, alternative: str, rank: int) -> Any:
        return self._db.add_scenario_alternative(scenario_name=scenario, alternative_name=alternative, rank=rank)
