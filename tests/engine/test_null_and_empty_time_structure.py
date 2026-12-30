"""Null and empty values of the model, solve, timeset and timeline parameters.

``docs/excel_interface.md``: ``(null)`` clears the value of a lower alternative of the scenario and ``(empty)`` is an
empty array or map.  Both are no value here (``solve.fixes`` apart, whose empty map fixes nothing), and a null entry of
a map is no entry: the run is that of the same model without the value or the entry.  Where the model needs the value,
the run stops with a message that names the entity and the parameter.

Every case is ``tests/fixtures/tests.json`` with the chain init, west, coal: ``y2020_2day_dispatch`` dispatches p2020
with the timeset ``2day`` (t0001, 48 steps) on the timeline ``y2020`` (t0001 .. t0072).  The rows of a test's *low*
stand in an alternative below the one that clears them.
"""
from __future__ import annotations

import logging

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import b64, b64_map
from tests.engine._unit_db import PLANT, PLANT_CHAIN, make_db, run

SOLVE = "y2020_2day_dispatch"
P = "p2020"
NULL = b64(None)
EMPTY_MAP = b64_map({}, None)
EMPTY_ARRAY = b64([])
STEPS = [f"t{i:04d}" for i in range(1, 49)]


def _map(rows: dict, index_name: str = "period") -> list:
    """A packed map of any depth: a dict inside *rows* is a map inside the map."""
    def level(values: dict) -> dict:
        return {"type": "map", "index_type": "str",
                "data": [[k, level(v) if isinstance(v, dict) else v] for k, v in values.items()]}
    return b64({**level(rows), "index_name": index_name}, "map")


def _solve(parameter: str, value: list) -> list:
    return ["solve", SOLVE, parameter, value]


def _timeset(parameter: str, value: list) -> list:
    return ["timeset", "2day", parameter, value]


def _db(tmp_path_factory, values: list, low: list = (), change=None) -> tuple[str, str]:
    """``(url, scenario)`` of the chain with the *low* rows in an alternative and *values* in one above it."""
    def mutate(data: dict) -> None:
        if change is not None:
            change(data)
        data["alternatives"].append(["low", ""])
        data["parameter_values"] += [[*row, "low"] for row in low]
    return make_db(tmp_path_factory, alt="top", values=values, base_chain=[*PLANT_CHAIN, "low"], mutate=mutate)


def _cost_and_steps(tmp_path_factory, values: list, low: list = (), change=None) -> tuple[float, int]:
    (step,) = run(tmp_path_factory, *_db(tmp_path_factory, values, low, change)).values()
    return step.solution.obj, step.flex_data.dt.height


def _solve_config(url: str, scenario: str):
    from flextool.engine.input._solve_config import SolveConfig

    return SolveConfig.load_from_db_url(url, scenario, logger=logging.getLogger(__name__))


@pytest.fixture(scope="module")
def plain(tmp_path_factory) -> tuple[float, int]:
    """``(cost, time steps)`` of the chain as it is: one year of p2020."""
    return _cost_and_steps(tmp_path_factory, [])


# ---------------------------------------------------------------------------
# A higher alternative clears the value
# ---------------------------------------------------------------------------

#: Values that change the model or are read in the run: three years, half weights, a two-day representative period, a
#: forecast tree, investment.  (The unit's own investment data stay: without ``invest_periods`` they do nothing.)
_ARRAYS = ("realized_periods", "invest_periods", "realized_invest_periods", "plans_to_lower_solve_periods")
_LOW_ARRAYS = [_solve(p, b64([P])) for p in _ARRAYS] + [
    ["unit", PLANT, "invest_method", b64("invest_no_limit")], ["unit", PLANT, "invest_cost", b64(1.0)],
    ["unit", PLANT, "lifetime_technical", b64(20.0)], ["unit", PLANT, "discount_rate", b64(0.05)]]
_LOW_MAPS = [
    _solve("years_represented", b64_map({P: 3.0})),
    _solve("stochastic_branches", _map({P: {"realized": {"t0001": {"yes": 1.0}}}})),
    _solve("solver_arguments", b64_map({"mip_rel_gap": 0.5}, "solver_argument")),
    _timeset("timeset_weights", b64_map({s: 1.0 + (s < "t0025") for s in STEPS}, "time")),
]


def test_the_lower_values_change_the_model(tmp_path_factory, plain) -> None:
    """The values that the next tests clear are not idle: three years cost three times as much, and cheap capacity
    lowers the cost."""
    cost, _steps = plain
    assert _cost_and_steps(tmp_path_factory, [], low=_LOW_MAPS[:1])[0] == pytest.approx(3 * cost, rel=1e-6)
    assert _cost_and_steps(tmp_path_factory, [], low=_LOW_ARRAYS)[0] < 0.9 * cost


@pytest.mark.parametrize("cleared", [pytest.param(NULL, marks=pytest.mark.release_only), EMPTY_MAP], ids=["null", "empty"])
def test_cleared_maps_are_no_value(tmp_path_factory, plain, cleared) -> None:
    top = [[*row[:3], cleared] for row in _LOW_MAPS]
    assert _cost_and_steps(tmp_path_factory, top, low=_LOW_MAPS) == pytest.approx(plain, rel=1e-9)


@pytest.mark.parametrize("cleared", [NULL, EMPTY_ARRAY, pytest.param(EMPTY_MAP, marks=pytest.mark.release_only)], ids=["null", "empty_array", "empty_map"])
def test_cleared_period_lists_are_no_value(tmp_path_factory, plain, cleared) -> None:
    """The four period parameters (an array, or a 2-D map, so an empty map too): the solve dispatches the periods of its
    ``period_timeset`` and does not invest."""
    top = [_solve(p, cleared) for p in _ARRAYS]
    assert _cost_and_steps(tmp_path_factory, top, low=_LOW_ARRAYS) == pytest.approx(plain, rel=1e-9)


@pytest.mark.parametrize("cleared", [NULL, pytest.param(EMPTY_MAP, marks=pytest.mark.release_only)], ids=["null", "empty"])
def test_cleared_representative_period_weights_are_no_value(tmp_path_factory, cleared) -> None:
    """The first day alone, once with weights that let it stand for both days and then cleared: the day by itself."""
    day = _timeset("timeset_duration", b64_map({"t0001": 24.0}, None))
    weights = _timeset("representative_period_weights", _map({"t0001": {"t0001": 1.0}, "t0025": {"t0001": 1.0}}, "time"))
    alone = _cost_and_steps(tmp_path_factory, [], low=[day])
    assert alone[1] == 24
    assert _cost_and_steps(tmp_path_factory, [[*weights[:3], cleared]], low=[day, weights]) == pytest.approx(alone, rel=1e-9)


@pytest.mark.parametrize("cleared", [NULL, pytest.param(EMPTY_MAP, marks=pytest.mark.release_only)], ids=["null", "empty"])
def test_cleared_timeset_duration_leaves_the_other_timeset(tmp_path_factory, plain, cleared) -> None:
    """Two timesets, ``period_timeset`` and the ``timeset_duration`` of one of them cleared: the solve takes the only
    timeset with a duration (``docs/reference/entities_and_time.md``, the assumptions of a model without all parts)."""
    def two_timesets(data: dict) -> None:
        for section in ("entities", "parameter_values", "entity_alternatives"):
            data[section] = [r for r in data[section] if r[0] != "timeset" or r[1] in ("2day", ["2day"], "5weeks", ["5weeks"])]

    top = [_solve("period_timeset", cleared), ["timeset", "5weeks", "timeset_duration", cleared]]
    low = [["timeset", "5weeks", "timeset_duration", b64_map({"t0001": 72.0}, None)]]
    assert _cost_and_steps(tmp_path_factory, top, low, two_timesets) == pytest.approx(plain, rel=1e-9)


@pytest.mark.parametrize("cleared", [NULL, EMPTY_ARRAY], ids=["null", "empty"])
def test_cleared_model_solves_is_no_value(tmp_path_factory, cleared) -> None:
    """A model with one solve and no ``model.solves`` runs that solve."""
    def one_solve(data: dict) -> None:
        for section in ("entities", "parameter_values", "entity_alternatives"):
            data[section] = [r for r in data[section] if r[0] != "solve" or r[1] in (SOLVE, [SOLVE])]

    config = _solve_config(*_db(tmp_path_factory, [["model", "flexTool", "solves", cleared]], change=one_solve))
    assert config.solves_in_run() == [SOLVE]


# ---------------------------------------------------------------------------
# Null and empty entries inside a map
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("null_first", [True, pytest.param(False, marks=pytest.mark.release_only)], ids=["first", "last"])
def test_null_entries_are_no_entries(tmp_path_factory, null_first) -> None:
    """Null entries before or after the others: two years of p2020 in the first 24 steps, of which t0024 has no weight
    of its own, as with the same maps without them."""
    def rows(given: dict, null: dict) -> dict:
        return {**null, **given} if null_first else {**given, **null}

    weights = {s: 0.5 for s in STEPS[:23]}

    def values(with_nulls: bool) -> list:
        def entries(given: dict, *keys: str) -> dict:
            return rows(given, dict.fromkeys(keys)) if with_nulls else given
        return [
            _solve("years_represented", b64_map(entries({P: 2.0}, "p2019"))),
            _solve("period_timeset", b64_map(entries({P: "2day"}, "p2019"))),
            _solve("solver_arguments", b64_map(entries({"presolve": "on"}, "mip_rel_gap"), "solver_argument")),
            _timeset("timeset_duration", b64_map(entries({"t0001": 24.0}, "t0049"), None)),
            _timeset("timeset_weights", b64_map(entries(weights, "t0024"), "time")),
        ]

    case = _cost_and_steps(tmp_path_factory, values(True))
    assert case[1] == 24
    assert case == pytest.approx(_cost_and_steps(tmp_path_factory, values(False)), rel=1e-9)


def test_null_and_empty_entries_of_nested_maps_are_no_entries(tmp_path_factory) -> None:
    """``representative_period_weights`` and ``stochastic_branches`` with null leaves and an empty inner map."""
    day = _timeset("timeset_duration", b64_map({"t0001": 24.0}, None))

    def values(null_leaf: dict, empty_day: dict, null_branch: dict) -> list:
        return [day,
                _timeset("representative_period_weights", _map(
                    {**empty_day, "t0001": {"t0001": 1.0}, "t0025": {**null_leaf, "t0001": 1.0}}, "time")),
                _solve("stochastic_branches", _map({P: {**null_branch, "realized": {"t0001": {"yes": 1.0}}}}))]

    case = _cost_and_steps(tmp_path_factory, values({"t0025": None}, {"t0049": {}}, {"high": {"t0001": {"no": None}}}))
    assert case == pytest.approx(_cost_and_steps(tmp_path_factory, values({}, {}, {})), rel=1e-9)


def test_empty_row_of_a_two_dimensional_period_map_makes_no_solve(tmp_path_factory) -> None:
    rows = {"a": {P: P}, "none": {}, "b": {"p2025": "p2025"}}
    config = _solve_config(*_db(tmp_path_factory, [
        _solve("realized_periods", _map(rows, "solve")),
        _solve("period_timeset", b64_map({P: "2day", "p2025": "2day"}))]))
    assert config.solves_in_run() == [f"{SOLVE}_a", f"{SOLVE}_b"]


def test_fixes_empty_fixes_nothing_and_a_null_entry_is_no_entry(tmp_path_factory) -> None:
    """``solve.fixes``: an empty map is a value (the stage fixes nothing); without a value the stage fixes everything."""
    def fixes(value: list) -> dict:
        low = [_solve("fixes", b64_map({"online": "all"}, "decision_type"))]
        return _solve_config(*_db(tmp_path_factory, [_solve("fixes", value)], low)).fixes

    assert fixes(EMPTY_MAP) == {SOLVE: {}}
    assert fixes(NULL) == {}
    assert fixes(b64_map({"online": None, "storage": "all"}, "decision_type")) == {SOLVE: {"storage": "all"}}


# ---------------------------------------------------------------------------
# A value the model needs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cleared", [pytest.param(NULL, marks=pytest.mark.release_only), EMPTY_MAP], ids=["null", "empty"])
@pytest.mark.parametrize("entity_class, entity, parameter", [
    ("solve", SOLVE, "period_timeset"),
    ("timeset", "2day", "timeset_duration"),
    ("timeline", "y2020", "timestep_duration"),
])
def test_a_needed_value_that_is_cleared_is_named(tmp_path_factory, entity_class, entity, parameter, cleared) -> None:
    url, scenario = _db(tmp_path_factory, [[entity_class, entity, parameter, cleared]])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scenario)
    assert entity in str(err.value) and parameter in str(err.value)


def test_a_solve_without_any_periods_is_named(tmp_path_factory) -> None:
    top = [_solve("period_timeset", EMPTY_MAP), _solve("realized_periods", NULL),
           ["model", "flexTool", "periods_available", EMPTY_ARRAY]]
    url, scenario = _db(tmp_path_factory, top, low=[["model", "flexTool", "periods_available", b64([P])]])
    with pytest.raises(FlexToolConfigError, match=SOLVE) as err:
        run(tmp_path_factory, url, scenario)
    assert "does not have any periods defined" in str(err.value) and "periods_available" in str(err.value)


def test_a_time_step_without_a_length_is_named(tmp_path_factory) -> None:
    """A null step length is not left out as other null entries are: the timeline would lose the step."""
    hours = {f"t{i:04d}": 1.0 for i in range(1, 73)} | {"t0010": None}
    url, scenario = _db(tmp_path_factory, [["timeline", "y2020", "timestep_duration", b64_map(hours, "time")]])
    with pytest.raises(FlexToolConfigError, match=r"timeline 'y2020': timestep_duration .* t0010\."):
        run(tmp_path_factory, url, scenario)


def test_a_null_entry_of_an_array_is_named(tmp_path_factory) -> None:
    """spinedb-api reads it as the text ``None``, so the run would look for a solve of that name."""
    url, scenario = _db(tmp_path_factory, [_solve("contains_solves", b64([None]))])
    with pytest.raises(FlexToolConfigError, match=rf"solve '{SOLVE}', parameter 'contains_solves'.*null entry"):
        run(tmp_path_factory, url, scenario)
