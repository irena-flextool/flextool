"""``lifetime_technical``, ``payback_time``, ``invest_cost``, ``net_salvage_value``, ``discount_rate`` and the life extension
of an entity, given as constants, as ``period`` maps and as maps with the unnamed ``x`` index: maps of equal values are
the constants, and in maps whose periods differ each period has its own value, whatever the index is called.

Fixtures (built from JSON); a case gives all its parameters in the same form at once:

* single: ``tests.json``, the four periods p2020 … p2035 (run years 0, 5, 10, 15) in one solve (``SINGLE``);
  coal_plant has 500 MW existing.
* rolling: ``tests.json`` ``dispatch_fullYear_roll`` with a 48 h horizon and a 36 h jump (8 rolls over
  p2020 … p2035) and coal_plant's 500 MW existing, no investment: the end of life in every roll.
* stochastic: ``stoch_two_period_invest.json`` ``recourse`` (periods p2035, p2040, a fan of branches), entity peaker:
  the branch periods inherit their anchor's value.
* _extension: ``lifetime_method = reinvest_choice``, ``invest_retire_no_limit`` and a life extension: the technical
  lifetime sets the end of life of the existing capacity, the years in service of an investment and the window of the
  retirement annuity, and the payback time their annuity factors.  An extension of a cohort reaching its end of life reads
  ``life_extension_cost`` and ``life_extension_years`` at the period it starts in (a roll has no extension option: it
  places no retirement reach).
* _automatic: ``lifetime_method = reinvest_automatic``: the plant is replaced at its end of life, every replacement at the
  values of the period it comes online in.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._lp_rows import lp_by_name
from tests.engine._unit_db import COAL_ROLL_CHAIN, PLANT, RunCache, b64, utf8
from tests.engine.test_chain_costs import _no_battery_invest
from tests.engine.test_constraint_constant_period_map import ROLL_LONG_JUMP
from tests.engine.test_user_constraint_capacity_terms import SINGLE, STOCH_CHAIN, STOCH_JSON

PERIODS = ["p2020", "p2025", "p2030", "p2035"]
STOCH_PERIODS = ["p2035", "p2040"]
PEAKER = "peaker"

_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _map(values: dict[str, float], index_name: str) -> list:
    return b64({"index_type": "str", "index_name": index_name, "data": [[k, v] for k, v in values.items()]}, "map")


# The constant of each parameter.  The payback time is not the technical lifetime (20 against 10 years on 5-year periods,
# 0.5 against 1 on the one-year periods of the fan), so the price of an investment depends on both.
SINGLE_BASE = {"lifetime_technical": 10.0, "payback_time": 20.0, "discount_rate": 0.05, "invest_cost": 400.0,
               "net_salvage_value": 50.0}
STOCH_BASE = {"lifetime_technical": 1.0, "payback_time": 0.5, "discount_rate": 0.05, "invest_cost": 1.0,
              "net_salvage_value": 0.1}
ROLL_BASE = {"lifetime_technical": 10.0, "payback_time": 20.0}
# A life extension: each extension reads the values of the period it starts in (the cohort's end of life).
EXTENSION = {"life_extension_cost": 150.0, "life_extension_years": 10.0}


def _methods(entity: str, lifetime_method: str, invest_method: str | None = None) -> list:
    rows = [["unit", entity, "lifetime_method", b64(lifetime_method, "str")]]
    return rows + ([] if invest_method is None else [["unit", entity, "invest_method", b64(invest_method, "str")]])


CASES = {
    # case: (entity, base values, extra fixed values, chain, periods, fixture json)
    "single_extension": (PLANT, {**SINGLE_BASE, **EXTENSION},
                         _methods(PLANT, "reinvest_choice", "invest_retire_no_limit"), _no_battery_invest(SINGLE),
                         PERIODS, None),
    "rolling_extension": (PLANT, {**ROLL_BASE, **EXTENSION}, ROLL_LONG_JUMP + _methods(PLANT, "reinvest_choice"),
                          COAL_ROLL_CHAIN, PERIODS, None),
    "stochastic_extension": (PEAKER, {**STOCH_BASE, "life_extension_cost": 0.5, "life_extension_years": 1.0},
                             _methods(PEAKER, "reinvest_choice", "invest_retire_no_limit"), STOCH_CHAIN,
                             STOCH_PERIODS, STOCH_JSON),
    # reinvest_automatic: each replacement reads the values of the period it comes online in.
    "single_automatic": (PLANT, SINGLE_BASE, _methods(PLANT, "reinvest_automatic", "invest_no_limit"),
                         _no_battery_invest(SINGLE), PERIODS, None),
    "rolling_automatic": (PLANT, ROLL_BASE, ROLL_LONG_JUMP + _methods(PLANT, "reinvest_automatic"), COAL_ROLL_CHAIN,
                          PERIODS, None),
    "stochastic_automatic": (PEAKER, STOCH_BASE, _methods(PEAKER, "reinvest_automatic"), STOCH_CHAIN, STOCH_PERIODS,
                             STOCH_JSON),
}


#: In a map whose periods differ each value is the constant times the factor of its period (first, second, ...).
FACTORS = (1.3, 1.2, 1.1, 0.9)


def _steps(tmp_path_factory, case: str, shape: str, *, per_period: bool = False) -> dict:
    """The run of ``case`` with every parameter of its base a constant (``shape`` "constant") or a map with the index
    ``shape``, which gives every period the constant or, with ``per_period``, a value of its own (``FACTORS``)."""
    entity, base, extra, chain, periods, fixture = CASES[case]

    def given(value: float) -> list:
        if shape == "constant":
            return b64(value, "float")
        return _map({d: value * factor if per_period else value for d, factor in zip(periods, FACTORS)}, shape)

    kwargs = {} if fixture is None else {"fixture_json": fixture}
    steps, _, _ = _RUNS.get(tmp_path_factory, alt=f"life_{case}_{shape}_{per_period}",
                            values=list(extra) + [["unit", entity, name, given(v)] for name, v in base.items()],
                            base_chain=chain, **kwargs)
    return steps


def _assert_same_lps(case: str, steps: dict, reference: dict) -> None:
    assert list(steps) == list(reference) and reference
    if case.startswith("rolling"):
        assert len(reference) == 8
    for name in reference:
        assert lp_by_name(steps[name].flex_data) == lp_by_name(reference[name].flex_data), name


@pytest.mark.solver
@pytest.mark.parametrize("case", list(CASES))
def test_maps_of_equal_values_are_the_constants(tmp_path_factory, case) -> None:
    """``period`` maps with the constant's value in every period, for every parameter of the case at once, build the
    LP of the constants in every solve, roll and branch: rows, coefficients, bounds and objective coefficients."""
    _assert_same_lps(case, _steps(tmp_path_factory, case, "period"), _steps(tmp_path_factory, case, "constant"))


@pytest.mark.solver
@pytest.mark.parametrize("case", list(CASES))
def test_maps_without_an_index_name_are_period_maps(tmp_path_factory, case) -> None:
    """Maps with the unnamed ``x`` index whose periods differ build the LP of the same ``period`` maps (before: an ``x``
    map was read as its last value), and not that of the constants, except where the lifetime reaches no row: a roll
    invests nothing, and with reinvest_automatic the 500 MW are replaced at their end of life, so every roll has them."""
    unnamed = _steps(tmp_path_factory, case, "x", per_period=True)
    _assert_same_lps(case, unnamed, _steps(tmp_path_factory, case, "period", per_period=True))
    constant = _steps(tmp_path_factory, case, "constant")
    differs = any(lp_by_name(unnamed[name].flex_data) != lp_by_name(constant[name].flex_data) for name in constant)
    assert differs == (case != "rolling_automatic")


# The price of an investment by hand (docs/reference/units.md "Discount calculations" and "Retirements"), per kW and year
# of service, with the annuity-due factor ä(n, i) = (1 − (1 + i)^−n) · (1 + i) / i:
#   the loan I / ä(P, r) of payback_time P, its present value at the social rate ρ spread over the lifetime L:
#     I · ä(P, ρ) / (ä(P, r) · ä(L, ρ));
#   less the level credit of the salvage value at the end of life, S · (1 + r)^−L / ä(L, r), S of the period the life ends in
#     (after the last period: of the last period);
#   plus the fixed cost (100, alternative coal_invest), which falls in the middle of the year (discount_offset_operations
#     0.5) and the payments above at its start: 100 / (1 + ρ)^0.5.
# ρ = 0.04 (alternative invest_solveSequence_5weeks).  The objective coefficient of v_invest_p[coal_plant,d] is this price
# times the unit size and the discounted years of service.  p2030 and p2035 start at years 10 and 15 of a 20-year horizon,
# so with L = 10 as with 11 (p2030) and 9 (p2035) years their plants serve to the horizon: the coefficient with the
# varying values over the one with the constants is the ratio of the two prices.
SOCIAL_RATE = 0.04
FIXED_COST = 100.0


def _annuity_due(n: float, i: float) -> float:
    return (1.0 - (1.0 + i) ** -n) * (1.0 + i) / i


def _yearly_price(cost: float, rate: float, payback: float, life: float, salvage: float) -> float:
    loan = cost * _annuity_due(payback, SOCIAL_RATE) / (_annuity_due(payback, rate) * _annuity_due(life, SOCIAL_RATE))
    credit = salvage * (1.0 + rate) ** -life / _annuity_due(life, rate)
    return loan - credit + FIXED_COST / (1.0 + SOCIAL_RATE) ** 0.5


@pytest.mark.solver
@pytest.mark.parametrize("shape", ["period", "x"])
def test_an_investment_pays_the_price_of_its_own_period(tmp_path_factory, shape) -> None:
    """``single_extension`` with values that differ per period: the objective coefficient of the investments of p2030 and
    p2035 against the one with constants, by hand (above):
    p2030: 440 CUR/kW at 5.5 % over 22 years, a life of 11 years, salvage 45 (the last period's);
    p2035: 360 CUR/kW at 4.5 % over 18 years, a life of 9 years, salvage 45."""
    def coefficient(steps: dict, period: str) -> float:
        (step,) = steps.values()
        return lp_by_name(step.flex_data)[1][f"v_invest_p[{PLANT},{period}]"][2]

    constant = _steps(tmp_path_factory, "single_extension", "constant")
    varying = _steps(tmp_path_factory, "single_extension", shape, per_period=True)
    reference = _yearly_price(400.0, 0.05, 20.0, 10.0, 50.0)
    for period, price in (("p2030", _yearly_price(440.0, 0.055, 22.0, 11.0, 45.0)),
                          ("p2035", _yearly_price(360.0, 0.045, 18.0, 9.0, 45.0))):
        assert coefficient(varying, period) / coefficient(constant, period) == pytest.approx(price / reference, rel=1e-9)


def _all_existing(step, entity: str = PLANT) -> dict[str, float]:
    frame = utf8(step.flex_data.p_entity_all_existing.frame).filter(pl.col("e") == entity)
    return dict(zip(frame["d"].to_list(), frame["value"].to_list()))


NO_INVEST = [["unit", PLANT, "invest_method", b64("not_allowed", "str")],
             ["unit", PLANT, "lifetime_method", b64("reinvest_choice", "str")]]


@pytest.mark.solver
def test_unnamed_lifetime_map_reads_each_period(tmp_path_factory) -> None:
    """A lifetime map with the unnamed ``x`` index {10, 10, 10, 40} is read like the same ``period`` map: the end
    of life of the existing 500 MW is yr[p2020] + lifetime[p2020] = 0 + 10 = 10, so the capacity is 500 MW in
    p2020 and p2025 (yr 0, 5 < 10) and 0 in p2030 and p2035 (yr 10, 15 ≥ 10).  (Before: the ``x`` map was read
    as its last value, 40, and the capacity never retired.)"""
    lifetimes = dict(zip(PERIODS, (10.0, 10.0, 10.0, 40.0)))
    runs = {}
    for shape in ("period", "x"):
        steps, _, _ = _RUNS.get(tmp_path_factory, alt=f"life_eol_{shape}",
                                values=NO_INVEST + [["unit", PLANT, "lifetime_technical", _map(lifetimes, shape)]],
                                base_chain=_no_battery_invest(SINGLE))
        runs[shape] = list(steps.values())[-1]
    want = {"p2020": 500.0, "p2025": 500.0, "p2030": 0.0, "p2035": 0.0}
    for shape, step in runs.items():
        got = _all_existing(step)
        assert {"p2020", "p2025"} <= set(got), shape
        assert {d: got.get(d, 0.0) for d in want} == want, shape
    assert lp_by_name(runs["x"].flex_data) == lp_by_name(runs["period"].flex_data)


@pytest.mark.solver
@pytest.mark.parametrize("parameter, start_value", [("life_extension_cost", 999.0), ("life_extension_years", 3.0)])
def test_extension_map_is_read_at_the_extension_start(tmp_path_factory, parameter, start_value) -> None:
    """Every extension of ``single_extension`` starts at p2030 or p2035 (the end of life of the existing cohort and of
    the p2020 / p2025 investments, lifetime 10): a map whose value differs at the run start (p2020, p2025:
    ``start_value``) and equals the constant from p2030 on builds the constant's LP."""
    entity, base, extra, chain, periods, _ = CASES["single_extension"]
    constant = _steps(tmp_path_factory, "single_extension", "constant")
    shaped = {d: (start_value if d in ("p2020", "p2025") else base[parameter]) for d in periods}
    values = list(extra) + [["unit", entity, name, _map(shaped, "period") if name == parameter else b64(v, "float")]
                            for name, v in base.items()]
    steps, _, _ = _RUNS.get(tmp_path_factory, alt=f"life_ext_start_{parameter}", values=values, base_chain=chain)
    assert list(steps) == list(constant) and constant
    step = list(steps.values())[-1]
    assert step.flex_data.cd_extend is not None and step.flex_data.cd_extend.height > 0
    for name in constant:
        assert lp_by_name(steps[name].flex_data) == lp_by_name(constant[name].flex_data), name
