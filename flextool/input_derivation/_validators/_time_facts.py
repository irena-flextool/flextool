"""The periods and time steps of a scenario and of the whole database: the solves that run and their periods,
the scenario's periods and timelines, the stochastic branch periods, :class:`DatabaseTimeFacts` and the
parameters with a period axis.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import functools
from collections.abc import Iterable
from dataclasses import dataclass

import spinedb_api as api

from flextool.input_derivation._validators._common import (
    _effective_values,
    _parsed_then_evict,
    _pv_rows,
    _RowsView,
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


def _used_solve_periods(src) -> set[str]:
    """The periods of the solves that run (:func:`_used_solves`): each one's ``period_timeset`` as the engine
    resolves it (``_timeline_rules.solve_period_timesets``, the Rule 1 / 2 / 5b default included) plus its
    ``realized_periods`` and ``invest_periods``.  A solve defined in the alternatives that no model runs brings
    no period (unlike :func:`_scenario_periods`)."""
    from flextool.engine.input._timeline_rules import solve_period_timesets
    from flextool.spinedb_backend import time_structure_from_backend

    structure = time_structure_from_backend(_RowsView(src))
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


def solve_facts(src) -> SolveFacts:
    """The facts of the solves that are solved: ``model.solves`` (else the choice of :func:`_used_solves`) and the
    solves they contain at any depth, a market design by its stages.

    A solve invests when it has ``invest_periods`` and does not roll: a rolling solve builds no investment and no
    capacity margin (``_recursive_solve._warn_if_rolling_carries_invest``)."""
    from flextool.engine.input._market_config import MARKET_DESIGN
    from flextool.engine.input._timeline_rules import rule5_model_solves
    from flextool.spinedb_backend import time_structure_from_backend
    from flextool.engine.preprocess._reduce_detail import system_parts

    def listed(parameter: str) -> dict[str, list[str]]:
        """``{solve: names}`` of a parameter given as one text, an array or a map (its outer keys)."""
        out: dict[str, list[str]] = {}
        for pv in _pv_rows(src, "solve", parameter):
            if pv["type"] is not None:
                value = _parsed_then_evict(pv)
                items = value.indexes if isinstance(value, api.Map) else getattr(value, "values", [value])
                out[pv["entity_byname"][0]] = [str(item) for item in items]
        return out

    structure = time_structure_from_backend(_RowsView(src))
    modes = {solve: mode for solve, (mode, _default) in _effective_values(src, "solve", "solve_mode").items()}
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
    reduced = _effective_values(src, "solve", "reduce_system_detail_method")
    parts = [system_parts(reduced[s][0]) if s in reduced else frozenset() for s in solved]
    investing = {s for s in solved if modes.get(s) != "rolling_window"}
    invest_periods = {pv["entity_byname"][0]: frozenset(_leaves(_parsed_then_evict(pv)))
                      for pv in _pv_rows(src, "solve", "invest_periods")
                      if pv["type"] is not None and pv["entity_byname"][0] in investing}
    return SolveFacts({solve: periods for solve, periods in invest_periods.items() if periods},
                      frozenset.intersection(*parts) if parts else frozenset())


def _leaves(value) -> list[str]:
    """The values of a text, an array or a map of any depth (a 2-D period map: its periods, not the solves it makes)."""
    if hasattr(value, "values"):
        return [leaf for item in value.values for leaf in _leaves(item)]
    return [str(value)]


def _map_keys_all_levels(value, out: set[str]) -> None:
    """Add every index key of a (nested) Map to ``out``; Map values that are not Maps are not collected."""
    if not isinstance(value, api.Map):
        return
    for key, sub in zip(value.indexes, value.values):
        out.add(str(key))
        _map_keys_all_levels(sub, out)


_SOLVE_PERIOD_PARAMS = ("realized_periods", "invest_periods", "realized_invest_periods", "plans_to_lower_solve_periods")


def _period_and_timestep_names(src) -> tuple[set[str], set[str]]:
    """``(periods, timesteps)`` of the scenario: see ``validate_node_inflow_not_period``."""
    periods, timelines = _scenario_time_vocab(src)
    timesteps: set[str] = set()
    for steps in timelines.values():
        timesteps.update(steps)
    return periods, timesteps


def _scenario_periods(src) -> set[str]:
    """The period names of the scenario: see ``validate_node_inflow_not_period``."""
    periods: set[str] = set()
    for pv in _pv_rows(src, "solve", "period_timeset"):
        if pv["type"] == "map":
            _map_keys_all_levels(_parsed_then_evict(pv), periods)
    for par in _SOLVE_PERIOD_PARAMS:
        for pv in _pv_rows(src, "solve", par):
            if pv["type"] == "array":
                periods.update(str(v) for v in _parsed_then_evict(pv).values)
            elif pv["type"] == "map":
                _map_keys_all_levels(_parsed_then_evict(pv), periods)
    return periods


def _scenario_time_vocab(src) -> tuple[set[str], dict[str, list[str]]]:
    """``(periods, {timeline: [step, ...]})`` of the scenario: the period names of
    ``validate_node_inflow_not_period`` and the steps of every ``timeline.timestep_duration``, in timeline order
    (keys stringified as ``str(key)``, the timeline reader's form)."""
    periods = _scenario_periods(src)
    timelines: dict[str, list[str]] = {}
    for pv in _pv_rows(src, "timeline", "timestep_duration"):
        if pv["type"] == "map":
            timelines[pv["entity_byname"][0]] = [str(k) for k in _parsed_then_evict(pv).indexes]
    return periods, timelines




@dataclass(frozen=True)
class DatabaseTimeFacts:
    """The period and time-step names of the **whole** database (every alternative, so every scenario), read by
    ``input_derivation.run`` from the mapping it already fetched, before the scenario filter (no second open).

    ``periods``: :func:`_period_universe` of the whole database, its stochastic branch periods included;
    ``branch_periods``: those branch periods (``p2035_high``; left out of the "did you mean" suggestions);
    ``timesteps``: every key of every ``timeline.timestep_duration``; ``timelines``: ``(timeline, alternative,
    steps)`` per ``timestep_duration`` value (for :class:`_DatabaseTimeVocab`)."""

    periods: frozenset[str]
    timesteps: frozenset[str]
    timelines: tuple[tuple[str, str, frozenset[str]], ...]
    branch_periods: frozenset[str] = frozenset()


def _branch_periods(src) -> set[str]:
    """The stochastic branch periods of ``src``, named as the engine names them (``period + "_" + branch``,
    ``spinedb_backend._axis_enums._collect_stochastic_branch_period_tokens``): each level-1 (period) x level-2
    (branch) key pair of ``solve.stochastic_branches``, and each period of the declaring solve x each of its
    branch names (the continuation after the branching period).  The periods of a solve are its
    ``period_timeset`` keys, else (Rule 5) its ``invest_periods`` + ``realized_periods``, else every
    ``model.periods_available``.  A branch period's own value in a period map wins over its anchor's
    (``_param_shapes._broadcast._with_branch_periods``), so these names are period keys too."""
    branches: dict[str, set[str]] = {}
    out: set[str] = set()
    for pv in _pv_rows(src, "solve", "stochastic_branches"):
        if pv["type"] != "map":
            continue
        names = branches.setdefault(pv["entity_byname"][0], set())
        value = _parsed_then_evict(pv)
        for period, sub in zip(value.indexes, value.values):
            if isinstance(sub, api.Map):
                for branch in sub.indexes:
                    out.add(f"{period}_{branch}")
                    names.add(str(branch))
    if not branches:
        return out
    timeset_periods: dict[str, set[str]] = {}
    for pv in _pv_rows(src, "solve", "period_timeset"):
        if pv["type"] == "map" and pv["entity_byname"][0] in branches:
            timeset_periods.setdefault(pv["entity_byname"][0], set()).update(
                str(k) for k in _parsed_then_evict(pv).indexes)
    listed: dict[str, set[str]] = {}
    for par in ("invest_periods", "realized_periods"):
        for pv in _pv_rows(src, "solve", par):
            if pv["type"] == "array" and pv["entity_byname"][0] in branches:
                listed.setdefault(pv["entity_byname"][0], set()).update(
                    str(v) for v in _parsed_then_evict(pv).values)
    available: set[str] = set()
    for pv in _pv_rows(src, "model", "periods_available"):
        if pv["type"] == "array":
            available.update(str(v) for v in _parsed_then_evict(pv).values)
    for solve, names in branches.items():
        periods = timeset_periods.get(solve) or listed.get(solve) or available
        out.update(f"{period}_{branch}" for period in periods for branch in names)
    return out


def _period_universe(src, scenario_periods: set[str] | None = None) -> set[str]:
    """Every period name ``src`` defines, the stochastic branch periods (:func:`_branch_periods`) not included:
    the periods of :func:`_scenario_periods` (``solve.period_timeset`` keys, the solve period arrays / maps;
    ``scenario_periods`` when the caller has them already), the keys of ``solve.years_represented``, the
    first-level keys of ``solve.stochastic_branches`` (the branch-anchor periods) and ``model.periods_available``
    (periods kept in the data that no solve names)."""
    periods = set(scenario_periods) if scenario_periods is not None else _scenario_periods(src)
    for par in ("years_represented", "stochastic_branches"):
        for pv in _pv_rows(src, "solve", par):
            if pv["type"] == "map":
                periods.update(str(k) for k in _parsed_then_evict(pv).indexes)
    for pv in _pv_rows(src, "model", "periods_available"):
        if pv["type"] == "array":
            periods.update(str(v) for v in _parsed_then_evict(pv).values)
        elif pv["type"] == "map":
            periods.update(str(k) for k in _parsed_then_evict(pv).indexes)
    return periods


class _RowsOf:
    """The parameter values of a few ``(class, parameter)`` keys of a DatabaseMapping, gathered in one pass (one
    ``find_parameter_values`` per key would scan the whole value table each time); :func:`_pv_rows` reads it."""

    def __init__(self, db, keys: Iterable[tuple[str, str]]) -> None:
        wanted = {}
        for cls, par in keys:
            for item in db.find_parameter_definitions(entity_class_name=cls, name=par):
                wanted[item["id"]] = (cls, par)
        self._rows: dict[tuple[str, str], list] = {key: [] for key in wanted.values()}
        if wanted:
            for pv in db.find_parameter_values():
                key = wanted.get(pv["parameter_definition_id"])
                if key is not None:
                    self._rows[key].append(pv)

    def parameter_value_items(self, entity_class: str, parameter: str) -> list:
        return self._rows.get((entity_class, parameter), [])


def database_time_facts(db) -> DatabaseTimeFacts:
    """:class:`DatabaseTimeFacts` of ``db`` (an unfiltered DatabaseMapping whose values are fetched)."""
    db = _RowsOf(db, [("timeline", "timestep_duration"), ("model", "periods_available")]
                 + [("solve", par) for par in ("period_timeset", "years_represented", "stochastic_branches",
                                               *_SOLVE_PERIOD_PARAMS)])
    timesteps: set[str] = set()
    timelines: list[tuple[str, str, frozenset[str]]] = []
    for pv in _pv_rows(db, "timeline", "timestep_duration"):
        if pv["type"] != "map":     # (a Spine time series is read as a map: spinedb_backend._time_series_maps)
            continue
        steps = frozenset(str(k) for k in _parsed_then_evict(pv).indexes)
        timesteps |= steps
        timelines.append((pv["entity_byname"][0], pv["alternative_name"], steps))
    branch = frozenset(_branch_periods(db))
    return DatabaseTimeFacts(frozenset(_period_universe(db)) | branch, frozenset(timesteps), tuple(timelines),
                             branch)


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
