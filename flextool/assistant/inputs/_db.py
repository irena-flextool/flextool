"""Input databases as the assistant holds them: every alternative, read once by the input loader; the scenario view.

**Opening** (:func:`load_uncached`).  :func:`flextool.input_data.load_input` opens the file read-only, reads every
alternative and closes it.  An exclusive lock held by a program that saves the database makes the open wait at most
:data:`SQLITE_TIMEOUT_S`, then the tools say the database is busy.  A database at another data version is refused with
the advice to upgrade it, or FlexTool, first.  One whose defaults are not FlexTool's is read, although a run refuses it:
:attr:`InputDB.changed_defaults` says what differs.  The texts of the behaviour-change markers are made only when a tool
asks for them (:attr:`InputDB.behaviour_notices`): loading a database never imports :mod:`flextool.engine`.

**One unfiltered load per file**.  :class:`InputDB` holds the loader's ``InputData``: the numbers of all values in flat
arrays, from which a :class:`ValueItem` makes a value when a tool needs it.  The scenario view (:class:`ScenarioView`)
chooses by the loader's own rules (:mod:`flextool.input_data._scenario_rules`) and holds only the scenario's activity;
views are kept in a small LRU per database (:data:`VIEW_LRU_SIZE` scenarios).  spinedb-api's scenario filter is the
oracle of the rules (``tests/assistant/test_input_scenario_view_matches_filter.py``).

Loaded databases are cached by ``(path, mtime_ns, size)``: a database replaced or saved is loaded again.  At most
:data:`LRU_SIZE` are kept.  An :class:`InputDB` is never changed after it is loaded: a changed file is a new ``InputDB``.
"""
from __future__ import annotations

import functools
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from flextool._errors import InputVersionError
from flextool.assistant.errors import ToolError
from flextool.assistant.inputs._values import shown
from flextool.input_data._data import Definition, InputData, ValueTable
from flextool.input_data._scenario_rules import active_entities, stated_activity, winners

if TYPE_CHECKING:
    from flextool.update_flextool.shipped_defaults import DefaultDifference

SQLITE_TIMEOUT_S = 5
#: The metadata name prefix of a behaviour-change marker: ``flextool.engine._behaviour_changes.MARKER_PREFIX``
#: (pinned equal in ``tests/assistant/test_model_facts.py``), here so that a load does not import the engine.
MARKER_PREFIX = "flextool_behaviour_change:"
#: The metadata name prefix of an installed extension: ``flextool.update_flextool.extensions.METADATA_PREFIX``
#: (pinned equal in ``tests/assistant/test_extension_tools.py``).
EXTENSION_PREFIX = "flextool_extension:"
LRU_SIZE = 2
#: Scenario views kept per database: two is the most one tool uses at once (compare_inputs); a running call
#: holds its views by reference, so an eviction never affects it.
VIEW_LRU_SIZE = 2


@dataclass(frozen=True, slots=True)
class SourceKey:
    path: str
    mtime_ns: int
    size: int


def source_key(path: Path) -> SourceKey:
    st = os.stat(path)
    return SourceKey(str(Path(path).absolute()), st.st_mtime_ns, st.st_size)


@dataclass(frozen=True, slots=True)
class ValueItem:
    """One stored value: its alternative and its row in the loader's table (the value is made on demand, never
    kept)."""

    alternative: str
    table: ValueTable
    row: int

    @property
    def entity(self) -> int:
        """The position of the entity in its class."""
        return int(self.table.entity[self.row])

    def parsed(self) -> Any:
        table, row = self.table, self.row
        return shown(table.value(row), table.types[row], table.origin(row))

    def same_stored(self, other: ValueItem) -> bool:
        """Whether two values of one parameter are the same, without making them; ``False`` may still be equal
        values."""
        table, a, b = self.table, self.row, other.row         # (both values of one parameter)
        if a == b:
            return True
        keys = table.keys_of(a)
        if table.types[a] != table.types[b] or keys is not table.keys_of(b):
            return False
        if keys is None:                                      # a null or an unread value
            return table.unread.get(a) == table.unread.get(b)
        first, second = int(table.start[a]), int(table.start[b])
        if table.kinds is None:
            return np.array_equal(table.numbers[first:first + keys.height], table.numbers[second:second + keys.height])
        return table.leaves(first, first + keys.height) == table.leaves(second, second + keys.height)


@dataclass(frozen=True, slots=True)
class DefinitionItem:
    stored: Definition
    group: str | None

    @property
    def value_list(self) -> str | None:
        return self.stored.value_list

    @property
    def description(self) -> str | None:
        return self.stored.description

    def default(self) -> Any:
        """The default as :meth:`ValueItem.parsed` gives a value; ``None``: there is none."""
        return shown(self.stored.default, self.stored.default_type, self.stored.default_origin)


@dataclass(frozen=True, slots=True)
class ClassItem:
    name: str
    dimensions: tuple[str, ...]
    active_by_default: bool
    description: str | None


@dataclass(frozen=True, slots=True)
class EntityItem:
    entity_class: str
    byname: tuple[str, ...]          # the entity's name per dimension (one name for a 0-dimensional entity)
    name: str
    elements: tuple[str, ...]        # element names of a multi-dimensional entity (empty for 0-dimensional)
    description: str | None
    position: int                    # in the class, as the loader's tables count


Byname = tuple[str, ...]
ValueKey = tuple[str, Byname, str]   # (class, entity byname, parameter)


@dataclass
class InputDB:
    """One input database with every alternative."""

    path: Path
    key: SourceKey
    data: InputData
    version: int = field(init=False)
    markers: dict[str, str] = field(init=False)             # behaviour-change id -> marker value
    extensions: frozenset[str] = field(init=False)          # installed extensions
    classes: dict[str, ClassItem] = field(init=False)
    entities: dict[str, dict[Byname, EntityItem]] = field(init=False)       # class -> byname -> entity
    definitions: dict[tuple[str, str], DefinitionItem] = field(init=False)  # (class, parameter)
    _by_name: dict[str, dict[str, EntityItem]] = field(init=False, repr=False)
    _tables: dict[str, list[tuple[str, ValueTable]]] = field(init=False, repr=False)  # class -> by parameter name
    _related: dict[tuple[str, str], list[EntityItem]] | None = field(default=None, repr=False)
    _views: "OrderedDict[str, ScenarioView]" = field(default_factory=OrderedDict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _notices: list[str] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        data, details = self.data, self.data.whole.details
        self.version = details.version
        self.markers = {name[len(MARKER_PREFIX):]: str(value) for name, value in details.metadata
                        if name.startswith(MARKER_PREFIX)}
        self.extensions = frozenset(name[len(EXTENSION_PREFIX):] for name, _ in details.metadata
                                    if name.startswith(EXTENSION_PREFIX))
        self.classes = {name: ClassItem(name, c.dimensions, c.active_by_default, c.description)
                        for name, c in data.classes.items() if c.installed}
        self.entities = {}
        for cls, item in self.classes.items():
            names, texts = details.entity_names.get(cls, {}), details.entity_descriptions.get(cls, {})
            self.entities[cls] = {
                byname: EntityItem(cls, byname, names.get(byname, byname[0]), byname if item.dimensions else (),
                                   texts.get(byname), position)
                for position, byname in enumerate(data.whole.entities.get(cls, ()))}
        self.definitions = {key: DefinitionItem(d, details.group_of.get(key))
                            for key, d in data.definitions.items() if d.installed}
        self._by_name = {cls: {e.name: e for e in ents.values()} for cls, ents in self.entities.items()}
        self._tables = {}
        for (cls, parameter), table in sorted(data.tables.items(), key=lambda t: t[0]):
            self._tables.setdefault(cls, []).append((parameter, table))

    @property
    def scenarios(self) -> Mapping[str, Sequence[str]]:
        """The alternatives of each scenario, lowest rank first."""
        return self.data.whole.scenarios

    @property
    def behaviour_notices(self) -> list[str]:
        """One text per behaviour-change marker of the database, made on first use (the registry of the changes
        is in :mod:`flextool.engine`, which only a database with markers imports)."""
        if self._notices is None:
            self._notices = _behaviour_notices(self.markers) if self.markers else []
        return self._notices

    @functools.cached_property
    def changed_defaults(self) -> dict[tuple[str, str | None], DefaultDifference]:
        """``{(class, parameter or None for the class's activity): difference}``: the defaults that are not FlexTool's,
        so that a run of this database stops."""
        from flextool.update_flextool.shipped_defaults import input_differences

        found = input_differences(self.data.definitions.values(), self.data.classes.values())
        return {(d.entity_class, d.parameter): d for d in found}

    @functools.cached_property
    def overwritten_defaults(self) -> tuple[str, ...]:
        """The :attr:`changed_defaults` that an old Spine library probably changed (W-0490)."""
        from flextool.update_flextool.value_list_history import overwritten_defaults

        return overwritten_defaults(self.path, list(self.changed_defaults.values()))

    def scenario_names(self) -> list[str]:
        return list(self.scenarios)

    def entity(self, entity_class: str, byname: Byname) -> EntityItem | None:
        return self.entities.get(entity_class, {}).get(tuple(byname))

    def entity_by_name(self, entity_class: str, name: str) -> EntityItem | None:
        return self._by_name.get(entity_class, {}).get(name)

    def definition(self, entity_class: str, parameter: str) -> DefinitionItem | None:
        return self.definitions.get((entity_class, parameter))

    def class_parameters(self, entity_class: str) -> list[str]:
        return [p for (c, p) in self.definitions if c == entity_class]

    def values_for(self, entity_class: str, byname: Byname, parameter: str) -> list[ValueItem]:
        """The value of every alternative that sets it (provenance)."""
        table, entity = self.data.tables.get((entity_class, parameter)), self.entity(entity_class, byname)
        if table is None or entity is None:
            return []
        return [_item(table, row) for row in _rows_of_entity(table, entity.position)]

    def parameters_of(self, entity_class: str, byname: Byname) -> tuple[str, ...]:
        """The parameters with a value in some alternative for this entity, by name."""
        entity = self.entity(entity_class, byname)
        if entity is None:
            return ()
        return tuple(parameter for parameter, table in self._tables.get(entity_class, ())
                     if _rows_of_entity(table, entity.position))

    def stored_parameters(self, entity_class: str, byname: Byname) -> list[str]:
        """The parameters with a value in some alternative for this entity."""
        return list(self.parameters_of(entity_class, byname))

    def relationships_of(self, entity_class: str, name: str) -> list[EntityItem]:
        """The multi-dimensional entities that name the *entity_class* entity *name* as one of their elements."""
        with self._lock:
            if self._related is None:
                related: dict[tuple[str, str], list[EntityItem]] = {}
                for cls, ents in self.entities.items():
                    item = self.classes.get(cls)
                    if item is None or len(item.dimensions) < 2:
                        continue
                    for e in ents.values():
                        for dim_class, element in zip(item.dimensions, e.elements):
                            related.setdefault((dim_class, element), []).append(e)
                self._related = related
            return list(self._related.get((entity_class, name), []))

    def elements_of(self, entity: EntityItem) -> list[tuple[str, Byname]]:
        """``(class, byname)`` of the elements of a multi-dimensional entity."""
        dimensions = self.classes[entity.entity_class].dimensions
        return [(cls, self._by_name[cls][name].byname) for cls, name in zip(dimensions, entity.elements)]

    def view(self, scenario: str) -> "ScenarioView":
        """The scenario's view, from the LRU of :data:`VIEW_LRU_SIZE` views."""
        with self._lock:
            view = self._views.get(scenario)
            if view is not None:
                self._views.move_to_end(scenario)
                return view
            view = ScenarioView(self, scenario)
            self._views[scenario] = view
            while len(self._views) > VIEW_LRU_SIZE:
                self._views.popitem(last=False)
            return view


def _rows_of_entity(table: ValueTable, position: int) -> range:
    """The rows of one entity in a table, which is in the order of the entities."""
    wanted = table.entity.dtype.type(position)                # (of the array's type: numpy converts the array else)
    return range(int(np.searchsorted(table.entity, wanted)), int(np.searchsorted(table.entity, wanted, side="right")))


def _item(table: ValueTable, row: int) -> ValueItem:
    return ValueItem(table.alternative_names[table.alternative[row]], table, row)


class ScenarioView:
    """The input data as one scenario sees it."""

    def __init__(self, db: InputDB, scenario: str) -> None:
        self.db = db
        self.scenario = scenario
        self.ranked: list[str] = list(db.scenarios[scenario])           # lowest rank first; the last wins
        self.rank: dict[str, int] = {alt: i for i, alt in enumerate(self.ranked)}
        # What the entities' alternatives say, then who is active: by (class, byname).
        said = [((cls, byname), alt, active) for cls, of_class in db.data.whole.details.activity.items()
                for byname, by_alt in of_class.items() for alt, active in by_alt.items()]
        self._said = stated_activity(said, self.rank)
        elements = {(cls, e.byname): db.elements_of(e) for cls, item in db.classes.items() if item.dimensions
                    for e in db.entities[cls].values()}
        self._active = active_entities({name: c.active_by_default for name, c in db.classes.items()},
                                       {(cls, byname): cls for cls, ents in db.entities.items() for byname in ents},
                                       elements, said, self.rank)

    # -- values --------------------------------------------------------------------------------------------

    def value(self, entity_class: str, byname: Byname, parameter: str) -> ValueItem | None:
        """The value the scenario uses, or ``None`` when none of its alternatives sets one."""
        return next(iter(winners(self.db.values_for(entity_class, byname, parameter), self.rank)), None)

    def overridden(self, entity_class: str, byname: Byname, parameter: str) -> list[ValueItem]:
        """The scenario's other alternatives that set this value, highest rank first (the winner excluded)."""
        stored = [v for v in self.db.values_for(entity_class, byname, parameter) if v.alternative in self.rank]
        return sorted(stored, key=lambda v: self.rank[v.alternative], reverse=True)[1:]

    def outside(self, entity_class: str, byname: Byname, parameter: str) -> list[str]:
        """The alternatives outside the scenario that set this value."""
        return sorted(v.alternative for v in self.db.values_for(entity_class, byname, parameter)
                      if v.alternative not in self.rank)

    def winners(self) -> dict[ValueKey, ValueItem]:
        """Every value that the scenario uses, also of the entities that are not active in it."""
        out = {}
        for (cls, parameter), table in self.db.data.tables.items():
            for item in winners((_item(table, row) for row in range(table.height)), self.rank):
                out[cls, table.entity_names[item.entity], parameter] = item
        return out

    # -- activity ------------------------------------------------------------------------------------------

    def _why_not(self, entity_class: str, byname: Byname) -> str | None:
        """Why the entity's own activity is off; ``None`` when it is on."""
        alt, active = self._said.get((entity_class, byname), (None, False))
        if alt is not None:
            return None if active else f"it is set inactive in alternative '{alt}'"
        cls = self.db.classes.get(entity_class)
        if cls is None or cls.active_by_default:
            return None
        return (f"no alternative of the scenario makes it active, and {entity_class} entities are inactive unless an "
                "alternative makes them active")

    def active(self, entity_class: str, byname: Byname) -> tuple[bool, str | None]:
        """``(active, reason when not)`` of an entity in this scenario: its own activity, and every element of a
        multi-dimensional entity active too."""
        byname = tuple(byname)
        if (entity_class, byname) in self._active:
            return True, None
        reason = self._why_not(entity_class, byname)
        entity = self.db.entity(entity_class, byname)
        if reason is None and entity is not None:
            for (dim_class, element), name in zip(self.db.elements_of(entity), entity.elements):
                if self._why_not(dim_class, element) is not None:
                    return False, f"its {dim_class} '{name}' is not active in the scenario"
        return reason is None, reason


# ---------------------------------------------------------------------------------------------------------
# Loading


def version_status(version: int | float | str | None) -> str:
    """``current`` · ``needs_migration`` · ``newer`` against ``FLEXTOOL_DB_VERSION``; ``unreadable`` when the
    version is not a number."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    if not isinstance(version, (int, float)) or isinstance(version, bool):
        return "unreadable"
    if version < FLEXTOOL_DB_VERSION:
        return "needs_migration"
    if version > FLEXTOOL_DB_VERSION:
        return "newer"
    return "current"


def _behaviour_notices(markers: dict[str, str]) -> list[str]:
    from flextool.engine._behaviour_changes import BEHAVIOUR_CHANGES, version_phrase

    out: list[str] = []
    for change_id in sorted(markers):
        change = BEHAVIOUR_CHANGES.get(change_id)
        if change is None:
            out.append(f"The database carries the behaviour-change marker {MARKER_PREFIX}{change_id}, which this "
                       "FlexTool does not know.")
        else:
            out.append(f"Behaviour changed in {version_phrase(change)}: {change.summary} {change.silence}")
    return out


def _is_locked(exc: BaseException) -> bool:
    seen: BaseException | None = exc
    while seen is not None:
        if "database is locked" in str(seen):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def load_uncached(path: Path) -> InputDB:
    """Read *path* into an :class:`InputDB` (no cache); raises :class:`ToolError`."""
    from spinedb_api.exception import SpineDBAPIError

    from flextool.input_data import load_input

    key, name = source_key(path), Path(path).name
    if key.size == 0:
        raise ToolError("not_flextool", name=name)
    refusal: ToolError | None = None              # (raised outside, without the loader's error as its context)
    try:
        data = load_input(Path(path), alternatives="all", lock_timeout=SQLITE_TIMEOUT_S)
    except InputVersionError as exc:
        refusal = _version_refusal(exc, name)
    except Exception as exc:  # noqa: BLE001 — SQLAlchemy errors of a damaged or locked file
        if _is_locked(exc):
            refusal = ToolError("busy")
        elif "not a database" in str(exc) or isinstance(exc, SpineDBAPIError) and "revision" in str(exc):
            refusal = ToolError("not_flextool", name=name)
        else:
            refusal = ToolError("unreadable", name=name, reason=_first_line(exc))
    if refusal is not None:
        raise refusal
    return InputDB(Path(path), key, data)


def _version_refusal(exc: InputVersionError, name: str) -> ToolError:
    """The loader's refusal in the assistant's words (its own name the path of the file)."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    if exc.state in ("older", "newer"):
        return ToolError("needs_migration" if exc.state == "older" else "newer_database", db=exc.found,
                         tool=FLEXTOOL_DB_VERSION)
    if exc.state == "schema":
        return ToolError("old_spine_format")
    if exc.state == "no_version":
        return ToolError("not_flextool", name=name)
    return ToolError("unreadable", name=name, reason=_first_line(exc))


_cache: "OrderedDict[SourceKey, InputDB]" = OrderedDict()
_cache_lock = threading.Lock()
_load_locks: dict[str, threading.Lock] = {}


def load(path: Path) -> InputDB:
    """The :class:`InputDB` of *path*, from the cache while the file is unchanged."""
    try:
        key = source_key(path)
    except FileNotFoundError:
        raise ToolError("source_missing", source=Path(path).name, path=Path(path).name) from None
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
        file_lock = _load_locks.setdefault(key.path, threading.Lock())
    with file_lock:
        with _cache_lock:
            hit = _cache.get(key)
            if hit is not None:
                return hit
        db = load_uncached(path)
        with _cache_lock:
            for old in [k for k in _cache if k.path == db.key.path]:
                del _cache[old]
            _cache[db.key] = db
            while len(_cache) > LRU_SIZE:
                _cache.popitem(last=False)
        return db


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
