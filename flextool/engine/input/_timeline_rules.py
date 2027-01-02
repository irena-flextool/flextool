"""Time-structure fallback rules shared by the CSV path and the DB-side readers.

``TimelineConfig.create_assumptive_parts`` (``_timeline.py``) fills in the parts of the time structure a model
leaves out. The other readers of a solve's period → timeset mapping (``_per_solve_sets``, ``_derived``, the axis
vocabulary of ``spinedb_backend._axis_enums``, the input derivation) apply the same rules through
:func:`solve_period_timesets`.  Each side reads its own input into a :class:`TimeStructure`: the frames of the
engine's reader (``_per_solve_sets.time_structure_from_source``) or the run's input (:func:`time_structure`):

* **Rule 1** -- no timeset and exactly one timeline: the timeset :data:`SYNTHETIC_TIMESET` exists.
* **Rule 2** -- no ``timeset_duration`` anywhere and exactly one timeline: every timeset has a block (the
  whole timeline), so every timeset is available to Rule 5b.
* **Rule 4** -- no ``model.solves``: the sole solve entity (``SolveConfig`` auto-wire), else, with one model
  entity, the one solve the solve parameters name.
* **Rule 5a** -- a solve with no realized or invest periods uses its model's ``periods_available``.
* **Rule 5b** -- a solve of the model (Rule 4's list, first model only) without ``period_timeset``, when exactly
  one timeset has a block: that timeset for each of the solve's periods, the invest and the realized ones, in the
  order of time (:func:`periods_without_map`).

Contained (nested) solves and synthetic roll / nested sub-solve names are not covered by Rule 5b, so they get
``None`` unless they author a ``period_timeset``; their callers keep their own fallback.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from flextool.period_order import PERIOD_ARRAYS, solve_order
from flextool.input_data import ArrayValue, InputData, MapValue

__all__ = [
    "SYNTHETIC_TIMESET",
    "TimeStructure",
    "rule5_model_solves",
    "periods_without_map",
    "solve_period_timesets",
    "solves_that_run",
    "time_structure",
]

#: Rule 1: the timeset FlexTool creates when the model has no timeset and exactly one timeline. It covers the
#: whole timeline (Rule 2) and every period of the solve (Rule 5b).
SYNTHETIC_TIMESET = "full_timeline"


@dataclass(frozen=True)
class TimeStructure:
    """The parts of a scenario's time structure the fallback rules read (plain names, database order)."""

    #: ``solve.period_timeset`` per solve: ``[(period, timeset), ...]`` in authored order.
    period_timeset: dict[str, list[tuple[str, str]]]
    #: ``model.solves`` per model, in model order.
    model_solves: list[tuple[str, list[str]]]
    #: Entity names of ``model``, ``solve`` and ``timeset``.
    models: list[str]
    solves: list[str]
    timesets: list[str]
    #: Timesets with an authored ``timeset_duration``.
    timesets_with_duration: frozenset[str]
    #: Number of timelines with an authored ``timestep_duration``.
    n_timelines: int
    #: ``solve.invest_periods`` / ``solve.realized_periods`` and the other two period arrays per solve (1-D arrays only).
    invest_periods: dict[str, list[str]] = field(default_factory=dict)
    realized_periods: dict[str, list[str]] = field(default_factory=dict)
    realized_invest_periods: dict[str, list[str]] = field(default_factory=dict)
    plans_to_lower_solve_periods: dict[str, list[str]] = field(default_factory=dict)
    #: The periods of ``solve.years_represented`` per solve, in authored order.
    years_represented: dict[str, list[str]] = field(default_factory=dict)
    #: ``model.periods_available`` per model.
    periods_available: dict[str, list[str]] = field(default_factory=dict)
    #: Solves named by some ``solve.contains_solves``.
    contained_solves: frozenset[str] = frozenset()


def _says_something(value: Any) -> bool:
    """Whether a value is more than nulls and empty maps."""
    if isinstance(value, (MapValue, ArrayValue)):
        return any(map(_says_something, value.values))
    return value is not None


def time_structure(data: InputData) -> TimeStructure:
    """The :class:`TimeStructure` of the scenario.  A null or empty value and a null entry of a map are no value."""

    def given(cls: str, name: str) -> dict[str, Any]:
        """``{entity: value}`` of the values that say something."""
        return {stored.entity[0]: stored.value for stored in data.values(cls, name) if _says_something(stored.value)}

    def arrays(cls: str, name: str) -> dict[str, list[str]]:
        """``{entity: [value, ...]}`` of a 1-D array parameter; other shapes (2-D maps) are left out."""
        return {entity: [str(entry) for entry in value.values] for entity, value in given(cls, name).items()
                if isinstance(value, ArrayValue)}

    def names(cls: str) -> list[str]:
        return [byname[0] for byname in data.entities(cls)]

    return TimeStructure(
        period_timeset={solve: [(str(period), str(timeset)) for period, timeset in zip(value.indexes, value.values, strict=True)
                                if _says_something(timeset)]
                        for solve, value in given("solve", "period_timeset").items() if isinstance(value, MapValue)},
        model_solves=list(arrays("model", "solves").items()),
        models=names("model"),
        solves=names("solve"),
        timesets=names("timeset"),
        timesets_with_duration=frozenset(given("timeset", "timeset_duration")),
        n_timelines=len(given("timeline", "timestep_duration")),
        invest_periods=arrays("solve", "invest_periods"),
        realized_periods=arrays("solve", "realized_periods"),
        realized_invest_periods=arrays("solve", "realized_invest_periods"),
        plans_to_lower_solve_periods=arrays("solve", "plans_to_lower_solve_periods"),
        years_represented={solve: [str(period) for period in value.indexes]
                           for solve, value in given("solve", "years_represented").items() if isinstance(value, MapValue)},
        periods_available=arrays("model", "periods_available"),
        contained_solves=frozenset(s for solves in arrays("solve", "contains_solves").values() for s in solves),
    )


def solves_that_run(data: InputData, structure: TimeStructure) -> list[str]:
    """The solves of the run as the database has them: ``model.solves`` (else Rule 4's choice, else every solve), the solves
    that they contain at any depth, and the stages of a market design, in the order in which they are found."""
    from flextool.engine.input._market_config import MARKET_DESIGN

    def names(value: Any) -> list[str]:
        """The solves of a text, an array or a map (its keys)."""
        if isinstance(value, MapValue):
            return [str(key) for key in value.indexes]
        return [str(entry) for entry in (value.values if isinstance(value, ArrayValue) else [value]) if entry is not None]

    def listed(parameter: str) -> dict[str, list[str]]:
        return {stored.entity[0]: names(stored.value) for stored in data.values("solve", parameter)}

    contained, stages, modes = listed("contains_solves"), listed("market_stages"), listed("solve_mode")
    todo = ([s for _model, solves in structure.model_solves for s in solves]
            or rule5_model_solves(structure)[1] or list(structure.solves))
    seen: list[str] = []
    while todo:
        solve = todo.pop(0)
        if solve not in seen:
            seen.append(solve)
            todo += contained.get(solve, [])
            if modes.get(solve) == [MARKET_DESIGN]:
                todo += stages.get(solve, [])
    return seen


def periods_without_map(solve: str, arrays: Mapping[str, Sequence[str]], available: Sequence[str], years: Sequence[str]) -> list[str]:
    """Rule 5b: the periods of a solve without ``period_timeset``, its invest and its realized ones, in the order of time
    (:func:`~flextool.period_order.solve_order` of its *arrays*, the model's *available* periods and its *years*)."""
    return solve_order(f"solve '{solve}'", [*arrays["invest_periods"], *arrays["realized_periods"]], arrays, available, years,
                       mapped=False)


def rule5_model_solves(ts: TimeStructure) -> tuple[str | None, list[str]]:
    """``(model, solves)`` whose solves Rule 5b covers: the first model's ``model.solves``, or Rule 4's choice
    (``SolveConfig``'s single-solve auto-wire under the model name ``"flextool"``, else the sole model with the
    one solve that ``period_timeset`` of a contained solve or the period parameters name). ``(None, [])`` where
    the CSV path raises instead."""
    if ts.model_solves:
        return ts.model_solves[0]
    if len(ts.solves) == 1:
        return "flextool", [ts.solves[0]]
    if len(ts.models) != 1:
        return None, []
    named = [s for s in ts.solves if s in ts.contained_solves and s in ts.period_timeset]
    named += [s for s in ts.solves if s in ts.realized_periods or s in ts.invest_periods]
    named = list(dict.fromkeys(named))
    return (ts.models[0], named) if len(named) == 1 else (None, [])


def solve_period_timesets(solve: str, ts: TimeStructure) -> list[tuple[str, str]] | None:
    """``[(period, timeset), ...]`` of *solve*: its authored ``period_timeset``, else the Rule 1 / 2 / 4 / 5a /
    5b default (see the module docstring), else ``None``."""
    authored = ts.period_timeset.get(solve)
    if authored:
        return list(authored)
    model, solves = rule5_model_solves(ts)
    if solve not in solves:
        return None
    candidates = list(ts.timesets)
    if not candidates and ts.n_timelines == 1:
        candidates = [SYNTHETIC_TIMESET]
    if ts.timesets_with_duration:
        with_block = [c for c in candidates if c in ts.timesets_with_duration]
    else:
        with_block = candidates if ts.n_timelines == 1 else []
    if len(with_block) != 1:
        return None
    available = ts.periods_available.get(model, [])
    periods = (periods_without_map(solve, {name: getattr(ts, name).get(solve, []) for name in PERIOD_ARRAYS}, available,
                                   ts.years_represented.get(solve, []))
               or list(dict.fromkeys(available)))
    if not periods:
        return None
    return [(d, with_block[0]) for d in periods]
