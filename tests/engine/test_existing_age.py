"""The age of existing capacity (``age_at_model_start``, or ``model.start_year − build_year``) in a solved model.

Built from ``tests/fixtures/tests.json`` (alternatives init, west, wind, coal), with units of their own side by side, on the
periods p2020, p2025, p2030 representing 5, 5 and 10 years (run years 0, 5, 10; seams {0, 5, 10, 20}; the helpers
of ``test_end_of_life_method``), and from ``stoch_two_period.json`` (thermal 200 MW existing; p2035 and p2040
given 5 and 10 years: seams {0, 5, 15}).  The existing cohort starts to operate at ``y_on = 0 − age`` and ends its
life at ``Y = y_on + lifetime_technical``, rounded by ``end_of_life_method``; it is in service while
``y[d] < y_eol``.  Expected values, by hand:

* reinvest_choice, lifetime_technical 12, age 3: Y = −3 + 12 = 9 → closest / next 10 (in service in p2020 and
  p2025), previous 5 (p2020);
* build_year 2017 with model.start_year 2020 is age 2020 − 2017 = 3: the same LP as age 3; age 0 and build_year
  = start_year are the same LP as no age (next_seam: Y = 12 → 20, every period);
* previous_seam, Y = 9 → 5: the existing capacity is in service in p2020 only in a single solve, in each solve of the chain
  (p2020 | p2025, p2030), in every roll;
* thermal, lifetime 12, age 3 under closest_seam on the seams {0, 5, 15}: Y = 9, 9 − 5 = 4 < 15 − 9 = 6 → 5:
  200 MW in p2035 (y 0) and 0 in p2040 (y 5), its branch periods alike (without the age Y = 12 → 15: 200 in both);
* no_reinvestment, lifetime_technical 8, age 3: investment closes at the end of the first life counted from the
  model start without the age (y ≥ 0 + 8): open in p2020, p2025, closed in p2030, the same as with no age and
  under every end_of_life_method; the existing capacity itself ends at −3 + 8 = 5 (next_seam);
* age 13, lifetime 12: Y = −1, before the model start → the existing capacity is 0 in every period, a warning names
  coal_plant once over a two-solve chain; age 0, lifetime 3 under previous_seam: Y = 3 rounds to the model start 0,
  the same warning.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.params._run_calendar import RUN_EXISTING_COHORT_KEY
from tests.engine._lp_rows import assert_same_part
from tests.engine._unit_db import b64, make_db, run
from tests.engine.test_end_of_life_method import CHAIN, PERIODS, PLANT, _map, _offer, _run, _unit, capacity, solve_values

pytestmark = pytest.mark.solver

STOCH_JSON = Path(__file__).resolve().parents[1] / "fixtures" / "stoch_two_period.json"
THERMAL = "thermal"
START_YEAR = ["model", "flexTool", "start_year", b64(2020.0, "float")]


def _old(name: str, mw: float, life: float, method: str | None = None, **more) -> tuple[list, list]:
    """A unit *name* with *mw* MW of existing capacity, built before the model start or at it."""
    return _unit(name, existing=mw, lifetime_technical=life, end_of_life_method=method, **more)


@pytest.fixture(scope="module")
def ages(tmp_path_factory):
    """One solve of units with ages of their own; the ``window_*`` units may invest in every period."""
    units = [_old("aged_closest", 110.0, 12.0, "closest_seam", age_at_model_start=3.0),
             _old("aged_next", 120.0, 12.0, "next_seam", age_at_model_start=3.0),
             _old("aged_previous", 130.0, 12.0, "previous_seam", age_at_model_start=3.0),
             _old("new_unset", 140.0, 12.0, "next_seam"), _old("new_age0", 140.0, 12.0, "next_seam", age_at_model_start=0.0)]
    units += [_offer(f"window_{name}", 8.0, method, existing=150.0, lifetime_method="no_reinvestment", age_at_model_start=age)
              for name, method, age in (("next", "next_seam", 3.0), ("previous", "previous_seam", 3.0),
                                        ("closest", "closest_seam", 3.0), ("age0", None, None))]
    (step,), _ = _run(tmp_path_factory, "ages", solve_values(invest=PERIODS), units)
    return step


@pytest.mark.parametrize("method, want", [("closest", [110.0, 110.0, 0.0]), ("next", [120.0, 120.0, 0.0]),
                                          ("previous", [130.0, 0.0, 0.0])])
def test_aged_existing_capacity_by_end_of_life_method(ages, method, want) -> None:
    assert capacity(ages, f"aged_{method}") == dict(zip(PERIODS, want))
    run_cohort = ages.flex_data_provider.get(RUN_EXISTING_COHORT_KEY)
    row = run_cohort.filter((pl.col("kind") == "existing") & (pl.col("e").cast(pl.Utf8) == f"aged_{method}"))
    assert row.select("age", "y_on", "y_end", "y_first_life_end").rows() == [(3.0, -3.0, 9.0, 12.0)]


def test_age_0_is_new_at_the_model_start(ages) -> None:
    assert_same_part(ages, "new_unset", "new_age0")
    assert capacity(ages, "new_age0") == dict(zip(PERIODS, [140.0, 140.0, 140.0]))


@pytest.mark.parametrize("variant", ["next", "previous", "closest", "age0"])
def test_no_reinvestment_window_does_not_age(ages, variant) -> None:
    """no_reinvestment: the investment window is the first life from the model start, without the age."""
    unit = f"window_{variant}"
    offered = {str(d) for e, d in ages.flex_data.ed_invest_set.select("e", "d").iter_rows() if str(e) == unit}
    assert offered == {"p2020", "p2025"}
    if variant == "next":
        assert capacity(ages, unit) == dict(zip(PERIODS, [150.0, 0.0, 0.0]))


def test_build_year_is_the_age_at_the_model_start(tmp_path_factory) -> None:
    """model.start_year 2020: built in 2017 is an age of 3, built in 2020 is new."""
    units = [_old("early_age", 130.0, 12.0, "previous_seam", age_at_model_start=3.0),
             _old("early_year", 130.0, 12.0, "previous_seam", build_year=2017.0),
             _old("late_age", 140.0, 12.0, "next_seam"), _old("late_year", 140.0, 12.0, "next_seam", build_year=2020.0)]
    (step,), _ = _run(tmp_path_factory, "built", [*solve_values(), START_YEAR], units)
    for pair, want in (("early", [130.0, 0.0, 0.0]), ("late", [140.0, 140.0, 140.0])):
        assert_same_part(step, f"{pair}_age", f"{pair}_year")
        assert capacity(step, f"{pair}_year") == dict(zip(PERIODS, want))


# ---------------------------------------------------------------------------
# The aged existing cohort ends in the same period in every solve of a run


def _assert_every_solve(steps: list, unit: str, want: dict[str, float]) -> None:
    held = set()
    for step in steps:
        got = capacity(step, unit)
        assert got and got == {d: want[d] for d in got}, (unit, step.solve_name)
        held |= set(got)
    assert held == set(PERIODS)


def test_chain_ends_the_aged_cohort_in_the_same_period(tmp_path_factory) -> None:
    """The chain life_a (p2020) | life_b (p2025, p2030).  Two units end before the model starts: they have no capacity in
    any period, and one warning in the whole run names them (age 13, life 12: Y = −1; life 3, previous_seam: 3 → 0)."""
    units = [_old("aged", 130.0, 12.0, "previous_seam", age_at_model_start=3.0),
             _old("gone_by_age", 140.0, 12.0, age_at_model_start=13.0), _old("gone_by_rounding", 150.0, 3.0, "previous_seam")]
    steps, log = _run(tmp_path_factory, "age_chain", solve_values("life_a", ["p2020"], [5.0])
                      + solve_values("life_b", ["p2025", "p2030"], [5.0, 10.0]), units)
    assert [step.solve_name for step in steps] == ["life_a", "life_b"]
    _assert_every_solve(steps, "aged", dict(zip(PERIODS, [130.0, 0.0, 0.0])))
    for unit in ("gone_by_age", "gone_by_rounding"):
        _assert_every_solve(steps, unit, dict.fromkeys(PERIODS, 0.0))
    assert len(log.lines("W-0521")) == 1 and sorted(log.names("W-0521")) == ["gone_by_age", "gone_by_rounding"]
    assert log.detail("W-0521", "gone_by_age") == (
        "unit: the end of life (lifetime_technical 12 years and age_at_model_start 13 years) is at year -1 of the run, "
        "before the model start")
    assert log.detail("W-0521", "gone_by_rounding") == (
        "unit: the end of life (lifetime_technical 3 years) is at year 3 of the run, which end_of_life_method "
        "previous_seam rounds to the model start")


def test_rolling_ends_the_aged_cohort_in_the_same_period(tmp_path_factory) -> None:
    solves = solve_values("life_roll", mode="rolling_window") + [
        ["solve", "life_roll", "rolling_solve_horizon", b64(36.0, "float")],
        ["solve", "life_roll", "rolling_solve_jump", b64(24.0, "float")]]
    steps, _ = _run(tmp_path_factory, "age_roll", solves,
                    [_old("aged", 130.0, 12.0, "previous_seam", age_at_model_start=3.0)])
    assert len(steps) > len(PERIODS)
    _assert_every_solve(steps, "aged", dict(zip(PERIODS, [130.0, 0.0, 0.0])))


def test_stochastic_fan_ends_the_aged_cohort_by_the_period_year(tmp_path_factory) -> None:
    values = [["solve", "stoch_2p", "years_represented", _map({"p2035": 5.0, "p2040": 10.0})],
              ["unit", THERMAL, "lifetime_method", b64("reinvest_choice", "str")],
              ["unit", THERMAL, "lifetime_technical", b64(12.0, "float")],
              ["unit", THERMAL, "end_of_life_method", b64("closest_seam", "str")],
              ["unit", THERMAL, "age_at_model_start", b64(3.0, "float")]]
    url, scen = make_db(tmp_path_factory, alt="age_stoch", values=values, base_chain=["init", "base", "stoch"],
                        fixture_json=STOCH_JSON)
    steps = run(tmp_path_factory, url, scen)
    for name, step in steps.items():
        pyd = step.flex_data_provider.get("solve_data/p_years_d")
        years = {str(d): float(y) for d, y in pyd.select(pyd.columns[0], pyd.columns[-1]).iter_rows()}
        got = capacity(step, THERMAL)
        assert len(got) > 2, (name, got)
        for d, v in got.items():
            assert v == (200.0 if years[d] < 5.0 else 0.0), (name, d, years[d], v)


def test_build_year_after_the_model_start_stops_the_run(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        _run(tmp_path_factory, "built_late", [*solve_values(), START_YEAR], [_old("late", 100.0, 12.0, build_year=2021.0)])
    assert ("unit 'late' build_year 2021 is after model.start_year 2020: capacity built after the model start "
            "is an investment") in str(err.value)


def test_a_map_age_is_refused(tmp_path_factory) -> None:
    """``age_at_model_start`` is a constant: a period map is refused by the parameter-shape check."""
    from flextool.engine import SpineDbReader
    from flextool.engine.input._param_shapes import resolve_param_shape
    url, scen = make_db(tmp_path_factory, alt="age_map", base_chain=CHAIN,
                        values=[["unit", PLANT, "age_at_model_start", _map({"p2020": 3.0})]])
    reader = SpineDbReader(url, scen)
    with pytest.raises(FlexToolConfigError):
        resolve_param_shape(reader, "unit", "age_at_model_start")
