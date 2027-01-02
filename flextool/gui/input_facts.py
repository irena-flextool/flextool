"""What the FlexTool window knows of an input database: the one place in the window that reads one.

Each fact is read through :func:`flextool.input_data.load_input`, with options that limit the read to it, when it is
first asked for, and kept while the file has the same modification time and size (``source_kinds.file_state``).  So a fact is read once for each
state of a file, whoever asks, and from any thread (:func:`kept_fact`).  Only small things are kept: names, and the
numbers of the network graph, never the loaded input.

A read that fails is not kept, but for one that took too long, and its error goes to the caller: ``FlexToolConfigError`` for a database that a run would
refuse too (:func:`other_version` says whether it is at another version), :class:`DatabaseBusy` for one that another
program has locked or that FlexTool itself is reading elsewhere, else what the database library raises for a file that is no Spine database.

The probes of the data version and of the frozen marker of a Spine database are not here: they read with sqlite3, before
an upgrade too.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

from flextool.scenario_solves import SolveInfo, read_scenario_solves
from flextool._errors import InputInUseError, InputTooSlowError, InputVersionError
from flextool.input_data import InputData, UnreadValue, load_input
from flextool.source_kinds import file_state

if TYPE_CHECKING:
    from flextool.update_flextool.shipped_defaults import DefaultDifference

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: Seconds to wait for a file that another program has locked: the reads may be on the window's thread.
LOCK_TIMEOUT_S = 1.0
#: Seconds the sqlite3 probes of a refresh wait for such a file.  A locked source is read again by itself a moment later
#: (``InputSourceManager.read_again``), so this only has to outlast the commit of a small change.
PROBE_WAIT_S = 0.25
#: Seconds that the read of a nodal-db file may take (a file in good order takes far less than one),
#: and seconds for which one that took longer is not tried again, as each try would hold the window up.
READ_LIMIT_S = 15.0
TOO_SLOW_KEPT_S = 120.0

#: The node parameters that hold a node's location (either name of each pair).  FlexTool does not define them.
LATITUDE = ("latitude", "lat")
LONGITUDE = ("longitude", "lon")


class DatabaseBusy(Exception):
    """The database file is locked by another program; *by_flextool*: it is a nodal-db file that another thread of this program is
    reading (the AI assistant, say), which ends by itself."""

    def __init__(self, path: Path, *, by_flextool: bool = False) -> None:
        super().__init__(f"FlexTool is still reading {path.name} for something else. Try again in a moment." if by_flextool
                         else f"{path.name} is being written by another program. Try again in a moment.")
        self.by_flextool = by_flextool


class Network(NamedTuple):
    """The network of a database.  Without a node that has a location nothing but the names of the *nodes* is read."""

    nodes: tuple[str, ...]
    #: ``{node: (latitude, longitude)}`` of the nodes that have both.
    located: dict[str, tuple[float, float]]
    units: tuple[str, ...] = ()
    #: ``(unit, node)`` pairs.
    unit_inputs: tuple[tuple[str, str], ...] = ()
    unit_outputs: tuple[tuple[str, str], ...] = ()
    #: ``(connection, node, node)``.
    connections: tuple[tuple[str, str, str], ...] = ()


class PlotNames(NamedTuple):
    """The names of a database that the plot settings list, of all alternatives."""

    #: ``{class of the plot settings: names}``, the names sorted.  A ``nodeGroup`` is a group with nodes.
    entities: dict[str, tuple[str, ...]]
    #: The flow groups that are a band of the dispatch plots (``flow_aggregator`` in any alternative).
    dispatch_flow_groups: frozenset[str]


class _Names(NamedTuple):
    """What a database has beside entities and values."""

    version: int
    scenarios: tuple[str, ...]
    alternatives: tuple[str, ...]
    #: Which of the location parameters it defines.
    locations: frozenset[str]
    changed_defaults: tuple[DefaultDifference, ...]


#: The classes of the plot settings that are classes of the database too.
_PLOT_CLASSES = ("flowGroup", "unit", "connection", "node", "storage")
#: The values of ``flowGroup.flow_aggregator`` that make the flow group a band of the dispatch plots.
_DISPATCH_AGGREGATORS = ("dispatch_plots_only", "both")


@dataclass
class _Kept:
    """The facts of one state (:func:`~flextool.source_kinds.file_state`) of a file."""

    lock: threading.RLock = field(default_factory=threading.RLock)
    state: tuple[int, ...] | None = None
    facts: dict[Hashable, Any] = field(default_factory=dict)
    #: The error of a read that took too long, and when it was raised.
    too_slow: tuple[InputTooSlowError, float] | None = None


_kept: dict[Path, _Kept] = {}
_kept_lock = threading.Lock()


def kept_fact(path: Path, name: Hashable, read: Callable[[Path], T]) -> T:
    """The fact *name* of the database file *path*: as kept for the file's present state, else from *read* (which gets
    the resolved path).  *read* should load with :data:`LOCK_TIMEOUT_S` and return something small.  An error of *read*
    is raised, and the next call reads again."""
    path = Path(path).resolve()
    with _kept_lock:
        kept = _kept.setdefault(path, _Kept())
    with kept.lock:
        state = file_state(path)  # (before the read: a file that changes meanwhile is read again next time)
        if kept.state != state:
            kept.state, kept.facts, kept.too_slow = state, {}, None
        if name not in kept.facts:
            if kept.too_slow is not None and time.monotonic() - kept.too_slow[1] < TOO_SLOW_KEPT_S:
                raise kept.too_slow[0]
            try:
                kept.facts[name] = read(path)
            except InputTooSlowError as exc:
                kept.too_slow = exc, time.monotonic()
                raise
            except Exception as exc:
                from flextool.update_flextool.frozen import is_locked

                if is_locked(exc):
                    raise DatabaseBusy(path, by_flextool=isinstance(exc, InputInUseError) and exc.by_flextool) from exc
                raise
        return kept.facts[name]


# -- the facts -----------------------------------------------------------------------------------------------


def scenarios(path: Path) -> tuple[str, ...]:
    """The names of the scenarios, in the order of the database."""
    return _names(path).scenarios


def alternatives(path: Path) -> tuple[str, ...]:
    """The names of the alternatives, in the order of the database."""
    return _names(path).alternatives


def changed_defaults(path: Path) -> list[DefaultDifference]:
    """The defaults of the database that are not FlexTool's, so that a run of it stops; none for a database at another
    version (a run then says so)."""
    try:
        return list(_names(path).changed_defaults)
    except InputVersionError as exc:
        if exc.state in ("older", "newer", "schema"):
            return []
        raise


def refused_defaults(path: Path) -> str:
    """What a run of a nodal-db file whose defaults are not FlexTool's stops with; ``""`` for one that runs."""
    from flextool.update_flextool.shipped_defaults import differences_message

    found = _names(path).changed_defaults
    return differences_message(list(found)) if found else ""


def scenario_solves(path: Path, scenario: str) -> tuple[SolveInfo, ...]:
    """The solves that *scenario* runs, in their order.  As a run, this refuses a database whose shipped defaults were
    changed."""
    return kept_fact(path, ("solves", scenario),
                     lambda p: tuple(read_scenario_solves(p, scenario, lock_timeout=LOCK_TIMEOUT_S)))


def network(path: Path) -> Network:
    """The nodes with their locations, the units and the connections, of all alternatives."""
    return kept_fact(path, "network", _read_network)


def plot_names(path: Path) -> PlotNames | None:
    """The names for the colors of the plots.  ``None``, never an error, for a database that cannot be read: colors are
    not worth stopping for.  The log says why, except for a file that is missing (a workbook not converted yet)."""
    if not Path(path).is_file():
        return None
    try:
        return kept_fact(path, "plot names", _read_plot_names)
    except Exception as exc:  # whatever is wrong with the file, the window goes on
        logger.warning("The names in %s are not read for the plot colors: %s", path, exc)
        return None


def data_version(path: Path) -> int:
    """The FlexTool data version, of a database that a run can read."""
    return _names(path).version


def locked(path: Path, wait: float) -> bool:
    """Whether another program still has the input database *path* locked after *wait* seconds (not kept)."""
    from flextool.source_kinds import is_nodal_file
    from flextool.update_flextool.frozen import lock_wait, locked_ro

    if is_nodal_file(path):
        from flextool.input_data.nodal import in_use

        return in_use(path, wait)
    with lock_wait(wait):
        return locked_ro(path)


def being_read(path: Path) -> bool:
    """Whether another thread of this program is reading the nodal-db file *path* now: a read of it would wait."""
    from flextool.input_data.nodal import being_read

    return being_read(path)


def other_version(path: Path) -> tuple[str, int] | None:
    """``("old", version)`` for a database older than this FlexTool or with an older Spine schema, ``("newer",
    version)`` for a newer one, ``None`` for one at this version and one whose version cannot be read (sqlite3
    probes; not kept)."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.frozen import read_db_version_ro, schema_outdated_ro

    version = read_db_version_ro(path)
    if version is None:
        return None
    if version > FLEXTOOL_DB_VERSION:
        return "newer", version
    if version < FLEXTOOL_DB_VERSION or schema_outdated_ro(path):
        return "old", version
    return None


def _names(path: Path) -> _Names:
    """One read without entities and values."""

    def read(p: Path) -> _Names:
        from flextool.update_flextool.shipped_defaults import input_differences

        data = load_input(p, alternatives="all", parameters="names", classes=[], lock_timeout=LOCK_TIMEOUT_S,
                          time_limit=READ_LIMIT_S)
        return _Names(data.whole.details.version, tuple(data.whole.scenarios), tuple(data.alternatives),
                      frozenset(name for name in LATITUDE + LONGITUDE if ("node", name) in data.definitions),
                      tuple(input_differences(data)))

    return kept_fact(path, "names", read)


def _read_network(path: Path) -> Network:
    defined = _names(path).locations

    def load(parameters: Any, classes: list[str]) -> InputData:
        return load_input(path, alternatives="all", parameters=parameters, classes=classes,
                          lock_timeout=LOCK_TIMEOUT_S, time_limit=READ_LIMIT_S)

    data = load([("node", name) for name in LATITUDE + LONGITUDE if name in defined], ["node"])
    nodes = tuple(name for (name,) in data.entities("node"))
    latitudes = _numbers(data, [name for name in LATITUDE if name in defined])
    longitudes = _numbers(data, [name for name in LONGITUDE if name in defined])
    located = {name: (latitudes[name], longitudes[name]) for name in nodes
               if name in latitudes and name in longitudes}
    if not located:
        return Network(nodes, {})
    data = load("names", ["unit", "unit__inputNode", "unit__outputNode", "connection__node__node"])
    return Network(nodes, located, tuple(name for (name,) in data.entities("unit")),
                   tuple(data.entities("unit__inputNode")), tuple(data.entities("unit__outputNode")),
                   tuple(data.entities("connection__node__node")))


def _read_plot_names(path: Path) -> PlotNames:
    data = load_input(path, alternatives="all", parameters=[("flowGroup", "flow_aggregator")],
                      classes=[*_PLOT_CLASSES, "group__node"], lock_timeout=LOCK_TIMEOUT_S, time_limit=READ_LIMIT_S)
    entities = {cls: tuple(sorted(name for (name,) in data.entities(cls))) for cls in _PLOT_CLASSES}
    entities["nodeGroup"] = tuple(sorted({group for group, _ in data.entities("group__node")}))
    return PlotNames(entities, frozenset(
        stored.entity[0] for stored in data.values("flowGroup", "flow_aggregator")
        if isinstance(stored.value, str) and stored.value in _DISPATCH_AGGREGATORS))


def _numbers(data: InputData, parameters: list[str]) -> dict[str, float]:
    found: dict[str, float] = {}
    for parameter in parameters:
        for stored in data.values("node", parameter):
            (node,), value = stored.entity, stored.value
            if isinstance(value, UnreadValue):
                value.refuse()
            if value is not None:
                try:
                    found[node] = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"the {parameter} of node '{node}' is no number") from None
    return found
