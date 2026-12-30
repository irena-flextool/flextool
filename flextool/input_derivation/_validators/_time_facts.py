"""The periods and time steps of a scenario and of the whole database: the solves that run and their periods,
the scenario's periods and timelines, the stochastic branch periods and the parameters with a period axis.  The checks
get them as one object, :class:`TimeFacts`, made from the run's :class:`~flextool.input_data.InputData`.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

from flextool.input_data import ArrayValue, KeyList, MapValue, UnreadValue

if TYPE_CHECKING:
    from flextool.engine.input._timeline_rules import TimeStructure
    from flextool.input_data import InputData, SharedRows, ValueTable

    #: The values of a parameter: those of the scenario, or of every alternative.
    Tables = Callable[[str, str], ValueTable | SharedRows | None]


# ---- reading ----------------------------------------------------------------------------------------------------


def rows(table: ValueTable | SharedRows | None) -> Iterator[tuple[tuple[str, ...], str | None, Any]]:
    """``(entity, alternative, value)`` of each value that is no null, a map as a view.  A map or an array that the
    loader keeps unread is read as far as its stored form goes (:func:`_as_far_as_read`)."""
    for row, kind in enumerate(() if table is None else table.types):
        if kind is not None:
            at, value = table.alternative[row], table.held(row)
            yield (table.entity_names[table.entity[row]], None if at < 0 else table.alternative_names[at],
                   _as_far_as_read(value, kind) if isinstance(value, UnreadValue) else value)


def _as_far_as_read(value: UnreadValue, kind: str) -> MapValue | ArrayValue | UnreadValue:
    """What can be read of an unread map or array (it holds something that no parameter takes, or belongs to another
    scenario and does not decode): its keys and texts as they are stored, a date-time or duration as its text, its
    numbers; ``None`` for the rest."""
    def read(node: Any, kind: str | None) -> Any:
        if kind == "array":
            return ArrayValue("i", "str", [str(entry) for entry in node["data"]])
        data = node["data"]
        if kind != "map":
            return data if kind in ("date_time", "duration") else None
        entries = list(data.items() if isinstance(data, dict) else data)
        return MapValue(node.get("index_name") or "x", node.get("index_type", "str"), [str(key) for key, _ in entries], [
            read(under, under.get("type")) if isinstance(under, dict) else float(under) if isinstance(under, int) else under
            for _, under in entries])

    try:
        return read(json.loads(value.stored), kind) or value
    except (ValueError, KeyError, TypeError, AttributeError):
        return value


def level_keys(keys: KeyList, level: int) -> list[str]:
    """The distinct keys of one level of a map, of all its branches, as texts in the map's order."""
    column = keys.keys.get_column(f"k{level}")
    return [str(key) for key in column.drop_nulls().unique(maintain_order=True).to_list()]


def _maps(table) -> Iterator[tuple[str, MapValue]]:
    return ((entity[0], value) for entity, _, value in rows(table) if isinstance(value, MapValue))


def _arrays(table) -> Iterator[tuple[str, list[str]]]:
    return ((entity[0], [str(v) for v in value.values]) for entity, _, value in rows(table)
            if isinstance(value, ArrayValue))


def _keys(value: MapValue) -> list[str]:
    return [str(key) for key in value.indexes]


def _keys_all_levels(value: MapValue) -> set[str]:
    """Every key of a (nested) map; not its values."""
    return set(_keys(value)).union(*(_keys_all_levels(sub) for sub in value.values if isinstance(sub, MapValue)))


def _leaves(value) -> list[str]:
    """The values of a text, an array or a map of any depth (a 2-D period map: its periods, not the solves it makes)."""
    if isinstance(value, (MapValue, ArrayValue)):
        return [leaf for item in value.values for leaf in _leaves(item)]
    return [str(value)]


def _says_something(value) -> bool:
    """Whether a value is more than nulls and empty maps (``_db_reader.without_nulls``)."""
    if isinstance(value, (MapValue, ArrayValue)):
        return any(map(_says_something, value.values))
    return value is not None


# ---- the solves -------------------------------------------------------------------------------------------------


def time_structure(data: InputData) -> TimeStructure:
    """The :class:`~flextool.engine.input._timeline_rules.TimeStructure` of the scenario.  A null or empty value and a
    null entry of a map are no value."""
    from flextool.engine.input._timeline_rules import TimeStructure

    def arrays(cls: str, name: str) -> dict[str, list[str]]:
        """``{entity: [value, ...]}`` of a 1-D array parameter; other shapes (2-D maps) are left out."""
        return {entity: values for entity, values in _arrays(data.values(cls, name)) if values}

    def names(cls: str) -> list[str]:
        return [entity[0] for entity in data.entities(cls)]

    def given(cls: str, name: str) -> frozenset[str]:
        return frozenset(entity[0] for entity, _, value in rows(data.values(cls, name)) if _says_something(value))

    return TimeStructure(
        period_timeset={solve: [(str(period), str(timeset)) for period, timeset in zip(value.indexes, value.values)
                                if _says_something(timeset)]
                        for solve, value in _maps(data.values("solve", "period_timeset")) if _says_something(value)},
        model_solves=list(arrays("model", "solves").items()),
        models=names("model"),
        solves=names("solve"),
        timesets=names("timeset"),
        timesets_with_duration=given("timeset", "timeset_duration"),
        n_timelines=len(given("timeline", "timestep_duration")),
        invest_periods=arrays("solve", "invest_periods"),
        realized_periods=arrays("solve", "realized_periods"),
        periods_available=arrays("model", "periods_available"),
        contained_solves=frozenset(s for solves in arrays("solve", "contains_solves").values() for s in solves),
    )


def _used_solves(structure) -> list[str]:
    """The solves of the scenario that run: the solves of ``model.solves`` and ``solve.contains_solves``, else
    Rule 4's choice (``_timeline_rules.rule5_model_solves``), else every solve.  ``structure`` is the scenario's
    ``_timeline_rules.TimeStructure``."""
    from flextool.engine.input._timeline_rules import rule5_model_solves

    solves = list(dict.fromkeys([s for _model, listed in structure.model_solves for s in listed]
                                + sorted(structure.contained_solves)))
    if not solves:
        solves = rule5_model_solves(structure)[1] or list(structure.solves)
    return solves


def _used_solve_periods(structure: TimeStructure) -> set[str]:
    """The periods of the solves that run (:func:`_used_solves`): each one's ``period_timeset`` as the engine
    resolves it (``_timeline_rules.solve_period_timesets``, the Rule 1 / 2 / 5b default included) plus its
    ``realized_periods`` and ``invest_periods``.  A solve defined in the alternatives that no model runs brings
    no period (unlike :func:`_solve_periods`)."""
    from flextool.engine.input._timeline_rules import solve_period_timesets

    periods: set[str] = set()
    for solve in _used_solves(structure):
        periods.update(period for period, _timeset in solve_period_timesets(solve, structure) or [])
        periods.update(structure.realized_periods.get(solve, []))
        periods.update(structure.invest_periods.get(solve, []))
    return periods


@dataclass(frozen=True)
class SolveFacts:
    """What the solves of the scenario that are solved do (:func:`solve_facts`)."""

    #: ``{solve: its periods}`` of those that decide investments and retirements.
    invest_periods: dict[str, frozenset[str]]
    #: The ``reduce_system_detail_method`` parts that every one of them leaves out.
    left_out: frozenset[str]

    @property
    def invests(self) -> bool:
        """Whether one of them decides investments and retirements."""
        return bool(self.invest_periods)


def solve_facts(data: InputData, structure: TimeStructure) -> SolveFacts:
    """The facts of the solves that are solved: ``model.solves`` (else the choice of :func:`_used_solves`) and the
    solves they contain at any depth, a market design by its stages.

    A solve invests when it has ``invest_periods`` and does not roll: a rolling solve builds no investment and no
    capacity margin (``_recursive_solve._warn_if_rolling_carries_invest``)."""
    from flextool.engine.input._market_config import MARKET_DESIGN
    from flextool.engine.input._timeline_rules import rule5_model_solves
    from flextool.engine.preprocess._reduce_detail import system_parts

    def listed(parameter: str) -> dict[str, list[str]]:
        """``{solve: names}`` of a parameter given as one text, an array or a map (its outer keys)."""
        return {entity[0]: _keys(value) if isinstance(value, MapValue) else _leaves(value)
                for entity, _, value in rows(data.values("solve", parameter))}

    def methods(parameter: str) -> dict[str, str]:
        """``{solve: method}``, the default where the solve has none."""
        default = data.definition("solve", parameter).default
        out = {} if default is None else {entity[0]: str(default) for entity in data.entities("solve")}
        return out | {entity[0]: str(value) for entity, _, value in rows(data.values("solve", parameter))}

    modes = methods("solve_mode")
    contained, stages = listed("contains_solves"), listed("market_stages")
    todo = ([s for _model, solves in structure.model_solves for s in solves]
            or rule5_model_solves(structure)[1] or list(structure.solves))
    seen: list[str] = []
    while todo:
        solve = todo.pop(0)
        if solve not in seen:
            seen.append(solve)
            todo += contained.get(solve, [])
            if modes.get(solve) == MARKET_DESIGN:
                todo += stages.get(solve, [])
    solved = [s for s in seen if modes.get(s) != MARKET_DESIGN]
    reduced = methods("reduce_system_detail_method")
    parts = [system_parts(reduced[s]) if s in reduced else frozenset() for s in solved]
    investing = {s for s in solved if modes.get(s) != "rolling_window"}
    invest_periods = {entity[0]: frozenset(_leaves(value))
                      for entity, _, value in rows(data.values("solve", "invest_periods")) if entity[0] in investing}
    return SolveFacts({solve: periods for solve, periods in invest_periods.items() if periods},
                      frozenset.intersection(*parts) if parts else frozenset())


# ---- the periods and time steps ---------------------------------------------------------------------------------


_SOLVE_PERIOD_PARAMS = ("realized_periods", "invest_periods", "realized_invest_periods", "plans_to_lower_solve_periods")


def _solve_periods(tables: Tables) -> set[str]:
    """The period names of the solves: the keys at every level of ``solve.period_timeset`` and of the map forms of the
    period lists of a solve, and the entries of their 1-D arrays (never map values: a nested investment's map gives a
    map per period)."""
    periods: set[str] = set()
    for _, value in _maps(tables("solve", "period_timeset")):
        periods |= _keys_all_levels(value)
    for par in _SOLVE_PERIOD_PARAMS:
        for _, value in _maps(tables("solve", par)):
            periods |= _keys_all_levels(value)
        for _, names in _arrays(tables("solve", par)):
            periods.update(names)
    return periods


def _defined_periods(tables: Tables) -> set[str]:
    """Every period name of these values, the stochastic branch periods (:func:`_branch_periods`) not included:
    those of :func:`_solve_periods`, the keys of ``solve.years_represented``, the first-level keys of
    ``solve.stochastic_branches`` (the branch-anchor periods) and ``model.periods_available`` (periods kept in the data
    that no solve names)."""
    periods = _solve_periods(tables)
    for cls, par in (("solve", "years_represented"), ("solve", "stochastic_branches"), ("model", "periods_available")):
        for _, value in _maps(tables(cls, par)):
            periods.update(_keys(value))
    for _, names in _arrays(tables("model", "periods_available")):
        periods.update(names)
    return periods


def _branch_periods(tables: Tables) -> set[str]:
    """The stochastic branch periods, named as the engine names them (``period + "_" + branch``,
    ``spinedb_backend._axis_enums._collect_stochastic_branch_period_tokens``): each level-1 (period) x level-2
    (branch) key pair of ``solve.stochastic_branches``, and each period of the declaring solve x each of its
    branch names (the continuation after the branching period).  The periods of a solve are its
    ``period_timeset`` keys, else (Rule 5) its ``invest_periods`` + ``realized_periods``, else every
    ``model.periods_available``.  A branch period's own value in a period map wins over its anchor's
    (``_param_shapes._broadcast._with_branch_periods``), so these names are period keys too."""
    branches: dict[str, set[str]] = {}
    out: set[str] = set()
    for solve, value in _maps(tables("solve", "stochastic_branches")):
        names = branches.setdefault(solve, set())
        for period, sub in zip(value.indexes, value.values):
            if isinstance(sub, MapValue):
                out.update(f"{period}_{branch}" for branch in sub.indexes)
                names.update(_keys(sub))
    if not branches:
        return out
    of_timesets: dict[str, set[str]] = {}
    for solve, value in _maps(tables("solve", "period_timeset")):
        of_timesets.setdefault(solve, set()).update(_keys(value))
    listed: dict[str, set[str]] = {}
    for par in ("invest_periods", "realized_periods"):
        for solve, periods in _arrays(tables("solve", par)):
            listed.setdefault(solve, set()).update(periods)
    available = {period for _, periods in _arrays(tables("model", "periods_available")) for period in periods}
    for solve, names in branches.items():
        periods = of_timesets.get(solve) or listed.get(solve) or available
        out.update(f"{period}_{branch}" for period in periods for branch in names)
    return out


class TimeFacts:
    """The time facts of the run's input *data*, each worked out at its first use.  Those named ``database_...`` are of
    every alternative, so of every scenario (``data.whole``)."""

    def __init__(self, data: InputData) -> None:
        self._data = data
        self._scenario: Tables = data.values
        self._database: Tables = lambda cls, par: data.whole.values.get((cls, par))

    @cached_property
    def structure(self) -> TimeStructure:
        return time_structure(self._data)

    @cached_property
    def used_solves(self) -> list[str]:
        """The solves that run (:func:`_used_solves`)."""
        return _used_solves(self.structure)

    @cached_property
    def used_solve_periods(self) -> set[str]:
        """The periods of the solves that run (:func:`_used_solve_periods`)."""
        return _used_solve_periods(self.structure)

    @cached_property
    def solves(self) -> SolveFacts:
        return solve_facts(self._data, self.structure)

    @cached_property
    def solve_periods(self) -> set[str]:
        """The period names of the solves in the scenario, whether they run or not."""
        return _solve_periods(self._scenario)

    @cached_property
    def branch_periods(self) -> set[str]:
        return _branch_periods(self._scenario)

    @cached_property
    def defined_periods(self) -> set[str]:
        """Every period name of the scenario but the branch periods."""
        return _defined_periods(self._scenario)

    @cached_property
    def period_names(self) -> set[str]:
        """Every period name of the scenario, the branch periods included."""
        return self.defined_periods | self.branch_periods

    @cached_property
    def timelines(self) -> dict[str, list[str]]:
        """``{timeline: its steps}`` in timeline order."""
        return {name: _keys(value) for name, value in _maps(self._scenario("timeline", "timestep_duration"))}

    @cached_property
    def timesteps(self) -> set[str]:
        """The steps of all the scenario's timelines."""
        return set().union(*self.timelines.values())

    @cached_property
    def database_branch_periods(self) -> set[str]:
        return _branch_periods(self._database)

    @cached_property
    def database_periods(self) -> set[str]:
        """Every period name, the branch periods included."""
        return _defined_periods(self._database) | self.database_branch_periods

    @cached_property
    def database_timelines(self) -> list[tuple[str, str, frozenset[str]]]:
        """``(timeline, alternative, steps)`` of every ``timestep_duration``."""
        return [(entity[0], alternative, frozenset(_keys(value))) for entity, alternative, value
                in rows(self._database("timeline", "timestep_duration")) if isinstance(value, MapValue)]

    @cached_property
    def database_timesteps(self) -> set[str]:
        return set().union(*(steps for _, _, steps in self.database_timelines))


@functools.lru_cache(maxsize=1)
def _period_axis_params() -> dict[tuple[str, str], bool]:
    """``{(class, parameter): takes a time map}`` of the parameters with a period axis: the table
    ``_param_shapes.PERIOD_AXIS_PARAMS``, plus the node / node__profile names the storage view gives those
    storage / storage__profile parameters (``NODE_PARAMETERS``, ``PROFILE_FEES``; their projected rows are checked as
    the storage's own).  Maps keyed by something else (``constraint_flow_coeff`` by constraint, ``delay`` by hours)
    are not in the table."""
    from flextool.engine.input._param_shapes import PERIOD_AXIS_PARAMS
    from flextool.engine.input._storage_view import NODE_PARAMETERS, PROFILE_CLASS, PROFILE_FEES

    out = dict(PERIOD_AXIS_PARAMS)
    storage_class, node_class = PROFILE_CLASS
    for (cls, par), takes_time in list(out.items()):
        if cls == "storage" and par in NODE_PARAMETERS:
            out.setdefault(("node", NODE_PARAMETERS[par]), takes_time)
        elif cls == storage_class and par in PROFILE_FEES:
            out.setdefault((node_class, par), takes_time)
    return out
