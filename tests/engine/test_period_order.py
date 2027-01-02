"""The period arrays of a solve set the order of its periods (``flextool/period_order.py``, ``engine/input/_period_order.py``): over ``period_timeset`` and
``years_represented`` (warning W-0561), in the solves of a 2-D period map, and without a map.  Expected values are by hand."""
from __future__ import annotations

import logging

import pytest
import spinedb_api as api

from flextool.engine.input._period_order import with_ordered_periods
from flextool.engine.input._solve_config import SolveConfig
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._timeline import TimelineConfig
from flextool.input_data import load_input
from flextool.period_order import solve_order
from tests._support.coded_warnings import capture_coded
from tests.engine.test_roll_lengths_of_a_shared_period import STORAGE
from tests.engine.test_rolling_timeset_weights import _map, _run

P20, P25, P30 = "p2020", "p2025", "p2030"
#: CUR for a CUR/MWh in one of the 8 steps of a period, which stand for a year.
STEP = 8760.0 / 8

#: 1 MW of demand.  Coal costs 10 in p2020 and 200 in p2025, other power 100.  An empty storage takes 1 MWh.
MODEL = {
    "entities": [("storage", "S"), ("storage__node", ("S", "e"))],
    "values": [("node", "e", "inflow", -1.0), ("commodity", "fuel", "price_method", "price"),
               ("commodity", "fuel", "price", _map({P20: 10.0, P25: 200.0}, "period")),
               *(("storage", "S", k, v) for k, v in {**STORAGE, "storage_state_start": 0.0}.items())]}


def _solve(listed: list | None, years: list | None = None, **arrays) -> dict:
    """The parameters of a solve with the periods *listed* in its map; an array is a list, a 2-D map a dict of lists."""
    def value(given):
        if isinstance(given, dict):
            return _map({row: _map(dict.fromkeys(periods, 1.0), "period") for row, periods in given.items()}, "solve")
        return api.Array(given)

    return {"period_timeset": listed and _map(dict.fromkeys(listed, "ts"), "period"),
            "years_represented": years and _map(dict.fromkeys(years, 1.0), "period"),
            "realized_periods": None, **{name: value(given) for name, given in arrays.items()}}


def _given(solves: dict) -> dict:
    return {name: {k: v for k, v in solve.items() if v is not None} for name, solve in solves.items()}


def _load(tmp_path_factory, solves: dict, values: list = ()):
    """``(input as read, input in order, its configuration, the warnings)``."""
    nulls = [("solve", s, k, None) for s, solve in solves.items() for k, v in solve.items() if v is None]
    url = _run(tmp_path_factory, first=2.0, solves=_given(solves), top=list(solves), values=[*values, *nulls], just_db=True)
    data = load_input(url, "s")
    with capture_coded() as warned:
        ordered = with_ordered_periods(data, warn=True)
    config = SolveConfig.load(ordered, logging.getLogger(__name__))
    TimelineConfig.load(ordered).create_assumptive_parts(config)
    return data, ordered, config, [call for call in warned.calls if call.code in ("W-0561", "W-0562")]


def _periods(config: SolveConfig, solve: str) -> list[str]:
    return [period for period, _timeset in config.timesets_used_by_solves[solve]]


def _years(config: SolveConfig, solve: str) -> list[str]:
    return [row[0] for row in config.solve_period_years_represented[solve]]


@pytest.mark.solver
@pytest.mark.parametrize("listed, warnings", [([P20, P25], []), ([P25, P20], ["W-0561"])], ids=["ordered", "turned"])
def test_a_storage_carries_cheap_energy_to_the_later_period(tmp_path_factory, listed, warnings):
    """In p2020 coal gives the 8 MWh and 1 for the storage, 90; p2025 buys 7 MWh at 100.  (With p2025 first the storage is empty
    there: 800 + 80.)"""
    with capture_coded() as warned:
        (step,) = _run(tmp_path_factory, first=2.0, solve=_given({"s": _solve(listed, [P20, P25], realized_periods=[P20, P25])})["s"],
                       **MODEL).values()
    assert step.obj == pytest.approx((90 + 700) * STEP, rel=1e-6)
    assert [call.code for call in warned.calls if call.code.startswith("W-056")] == warnings


def test_maps_in_the_order_of_the_arrays_stay_as_they_are(tmp_path_factory):
    data, ordered, _config, warned = _load(tmp_path_factory, {"s1": _solve([P20, P25], [P20, P25], realized_periods=[P20],
                                                                           invest_periods=[P20, P25])})
    assert ordered is data and warned == []


def _shown(warned) -> list[tuple]:
    return [(call.code, *(call.fmt[name] for name in ("parameter", "used", "given"))) for call in warned]


def test_both_maps_take_the_order_of_the_arrays(tmp_path_factory):
    _data, _ordered, config, warned = _load(tmp_path_factory, {
        "s1": _solve([P25, P20], [P25, P20, P30], realized_periods=[P20, P25], invest_periods=[P20])})
    assert (_periods(config, "s1"), _years(config, "s1")) == ([P20, P25], [P20, P25, P30])      # (the solve does not have p2030)
    assert _shown(warned) == [("W-0561", "period_timeset", "p2020, p2025", "p2025, p2020"),
                              ("W-0561", "years_represented", "p2020, p2025", "p2025, p2020")]


def test_a_warning_says_what_to_do_with_an_input_from_a_3x_workbook(coded_log):
    """The import of 4.8.4 and 4.9.0 put the map in the order of time, but not the arrays."""
    from flextool import run_warnings

    run_warnings.warn_grouped("W-0561", solve="s", parameter="period_timeset", used="p10, p2", given="p2, p10")
    assert ("solve 's' runs its periods as p10, p2; its period_timeset has p2, p10 (from a 3.x workbook: import again) [W-0561]"
            in coded_log())


#: The arrays have p2020 before p2025, the map has them the other way round, and p2030 is only in the map (look-ahead).
LOOK_AHEAD = {"realized_periods": [P20, P25]}


@pytest.mark.parametrize("listed", [[P30, P25, P20], [P25, P30, P20], [P25, P20, P30]])
@pytest.mark.parametrize("told_by", ["years_represented", "periods_available", "invest_periods"])
def test_a_period_takes_its_place_from_what_is_right(tmp_path_factory, listed, told_by):
    """A map that the arrays contradict does not tell where p2030 is; only the map gets the warning."""
    right = [P20, P25, P30]
    solve = _solve(listed, right if told_by == "years_represented" else None, **LOOK_AHEAD,
                   **({"invest_periods": right} if told_by == "invest_periods" else {}))
    values = [("model", "flextool", "periods_available", api.Array(right))] if told_by == "periods_available" else []
    _data, _ordered, config, warned = _load(tmp_path_factory, {"s1": solve}, values)
    assert _periods(config, "s1") == right
    assert _shown(warned) == [("W-0561", "period_timeset", ", ".join(right), ", ".join(listed))]


@pytest.mark.parametrize("years, available", [(None, None), ([P25, P30, P20], [P30, P25, P20]), ([P20, P25], [P20, P25])])
def test_a_period_that_only_a_contradicted_map_has_is_an_error(tmp_path_factory, years, available):
    """The other two do not tell either: not given, against the arrays, or without one of the periods."""
    values = [("model", "flextool", "periods_available", api.Array(available))] if available else []
    with pytest.raises(FlexToolConfigError) as error:
        _load(tmp_path_factory, {"s1": _solve([P30, P25, P20], years, **LOOK_AHEAD)}, values)
    assert str(error.value) == (
        "solve 's1': realized_periods has period 'p2020' before 'p2025', but period_timeset has 'p2025' before 'p2020', so the order of "
        "period_timeset cannot be used, and period p2030 has no place in the order of time. Put the periods of period_timeset in the order of "
        "time, or list all periods of the solve in that order in periods_available of the model (or in one of the period arrays of the solve: "
        "invest_periods, realized_periods, realized_invest_periods, plans_to_lower_solve_periods).")


@pytest.mark.parametrize("arrays, named", [
    ({"realized_periods": ["a", "b"]}, "periods c, d have"),
    ({"realized_periods": ["a", "b"], "invest_periods": ["c", "d"]}, "periods d, c, b, a have"),
    ({"realized_periods": ["a", "b", "c"], "invest_periods": ["c"]}, "period d has"),
    ({"realized_periods": ["a", "c", "d"], "invest_periods": ["b", "c"]}, "periods b, a have"),
])
def test_the_error_names_the_periods_without_a_place(arrays, named):
    with pytest.raises(FlexToolConfigError, match=f"and {named} no place"):
        solve_order("solve 's'", ["d", "c", "b", "a"] if named != "periods c, d have" else ["b", "a", "c", "d"], arrays)


@pytest.mark.parametrize("arrays", [{"realized_periods": [P25]}, {"realized_periods": [P30, P20], "invest_periods": [P25]}])
def test_a_map_that_the_arrays_do_not_contradict_stays(tmp_path_factory, arrays):
    """periods_available has the order p2020, p2025, p2030, but may keep the periods of other models: it has no say here."""
    solves = {"s1": _solve([P30, P25, P20], [P30, P25, P20], **{"realized_periods": None, **arrays})}
    data, ordered, _config, warned = _load(tmp_path_factory, solves, [("model", "flextool", "periods_available", api.Array([P20, P25, P30]))])
    assert ordered is data and warned == []


@pytest.mark.parametrize("name", ["realized_periods", "invest_periods", "period_timeset", "years_represented"])
def test_periods_given_as_numbers_are_an_error(tmp_path_factory, name):
    """Numbers in an array matched no period: the solve ran, and its results were empty.  In the map they stopped the run with an internal
    error."""
    maps = {key: _map({2025.0: value, 2030.0: value}, "period") for key, value in (("period_timeset", "ts"), ("years_represented", 1.0))}
    solve = {**_solve(["2025", "2030"], ["2025", "2030"], realized_periods=["2025", "2030"]),
             name: maps.get(name, api.Array([2025.0, 2030.0]))}
    with pytest.raises(FlexToolConfigError) as error:
        _load(tmp_path_factory, {"s1": solve})
    assert str(error.value) == (
        f"solve 's1': {name} has its periods as numbers (2025.0, 2030.0). The names of periods are texts, and no number is equal to one: "
        "give the periods as texts, for example '2025'.")


def test_arrays_that_contradict_each_other_are_an_error(tmp_path_factory):
    with pytest.raises(FlexToolConfigError, match=(
            "solve 's1': invest_periods has period 'p2025' before 'p2020', but realized_periods has 'p2020' before 'p2025'")):
        _load(tmp_path_factory, {"s1": _solve([P20, P25], realized_periods=[P20, P25], invest_periods=[P25, P20])})


def test_three_arrays_that_contradict_each_other_in_a_circle_are_an_error():
    arrays = {"invest_periods": ["a", "b"], "realized_periods": ["b", "c"], "realized_invest_periods": ["c", "a"]}
    with pytest.raises(FlexToolConfigError) as error:
        solve_order("solve 's'", ["a", "b", "c"], arrays)
    for step in ("invest_periods has 'a' before 'b'", "realized_periods has 'b' before 'c'", "realized_invest_periods has 'c' before 'a'"):
        assert step in str(error.value)


def test_each_row_of_a_2d_map_orders_its_own_solve(tmp_path_factory):
    """Row a invests in p2025 and realizes p2020: the map decides.  Row b has an array with both of its periods, against the map."""
    _data, _ordered, config, warned = _load(tmp_path_factory, {"s1": _solve(
        [P20, P30, P25], [P20, P30, P25], invest_periods={"a": [P25], "b": [P25, P30]}, realized_periods={"a": [P20], "b": [P25, P30]})})
    assert config.model_solve["flextool"] == ["s1_a", "s1_b"]
    assert (_periods(config, "s1_a"), _periods(config, "s1_b")) == ([P20, P25], [P25, P30])
    assert _years(config, "s1_b") == [P25, P30]
    assert {call.code for call in warned} == {"W-0561"} and len(warned) == 2


def test_without_maps_the_arrays_set_the_order_together(tmp_path_factory):
    """invest_periods comes first in the list of periods, but p2025 follows p2020 in realized_periods."""
    _data, _ordered, config, warned = _load(tmp_path_factory, {"s1": _solve(None, invest_periods=[P25], realized_periods=[P20, P25])},
                                            [("timeset", "ts_up", "timeset_duration", None)])
    assert (_periods(config, "s1"), _years(config, "s1"), warned) == ([P20, P25], [P20, P25], [])


def test_without_a_map_right_years_tell_the_order(tmp_path_factory):
    """No array has both periods.  The years are right, so they stay as they are."""
    data, ordered, config, warned = _load(tmp_path_factory, {"s1": _solve(None, [P20, P30], invest_periods=[P30], realized_periods=[P20])},
                                          [("timeset", "ts_up", "timeset_duration", None)])
    assert ordered is data and (_periods(config, "s1"), _years(config, "s1"), warned) == ([P20, P30], [P20, P30], [])


def test_years_without_a_map_follow_the_order_of_the_solve(tmp_path_factory):
    """One year each, in the order p2020, p2025, p2030; realized_periods has no p2025."""
    _data, _ordered, config, _warned = _load(tmp_path_factory, {
        "s1": _solve([P20, P25, P30], realized_periods=[P20, P30], invest_periods=[P20, P25, P30])})
    assert _years(config, "s1") == [P20, P25, P30]


def test_two_solves_that_contradict_each_other_give_one_warning(tmp_path_factory):
    solves = {"s1": _solve([P20, P25], realized_periods=[P20, P25]), "s2": _solve([P25, P20], realized_periods=[P25, P20]),
              "s3": _solve([P25, P20], realized_periods=[P25, P20])}
    _data, _ordered, config, warned = _load(tmp_path_factory, solves)
    assert _periods(config, "s2") == [P25, P20]
    assert [(call.code, call.fmt) for call in warned] == [("W-0562", {"first": "s1", "second": "s2", "one": P20, "two": P25})]


def test_a_solve_that_does_not_run_is_not_checked(tmp_path_factory):
    solves = {"s1": _solve([P20], realized_periods=[P20]), "other": _solve([P20, P25], realized_periods=[P20, P25], invest_periods=[P25, P20])}
    url = _run(tmp_path_factory, first=2.0, solves=_given(solves), top=["s1"], just_db=True)
    data = load_input(url, "s")
    assert with_ordered_periods(data, warn=True) is data
