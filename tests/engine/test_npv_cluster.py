"""Annuities and discount factors of :mod:`flextool.engine.preprocess.params._npv` / ``_discount``, by hand.

A social discount rate of 2 %, four periods of five years each (``wind_battery_invest_lifetime_renew_inflation_2pct``):
the operating discount factor of each period, and the discounted annuities of a wind plant and a battery.
``test_db_direct_inflation_2pct.py`` checks the same values on the FlexData of a finished run.
"""
from __future__ import annotations

import math
import polars as pl
import pytest

from flextool.engine.preprocess.params import _discount as discount
from flextool.engine.preprocess.params import _npv as npv
from flextool.engine.preprocess.params._derived._scope import _read_active_solve
from flextool.engine.preprocess.params._derived._periods import _solve_periods, _period_in_use_set
from flextool.engine.preprocess.params._derived._periods import _periodAll_from_source
from flextool.engine.preprocess.params._existing import INVEST_NOT_ALLOWED
from tests._support.load import ScenarioRun, clone_provider


def _lazy_inputs(run: ScenarioRun):
    """``(reader, provider, folder)`` for calling the lazy NPV helpers on the run's last step.

    ``provider`` is a clone of the step's post-solve provider (the frames the cascade solved with);
    ``folder`` is the run's empty load folder, so no helper can fall back to disk.
    """
    return run.reader(), clone_provider(run.last.provider), run.load_folder


# ---------------------------------------------------------------------------
# Spot test — hand-derived inflation 2pct on work_inflation_check
# ---------------------------------------------------------------------------


# ``work_inflation_check`` is built from
# ``wind_battery_invest_lifetime_renew_inflation_2pct`` via
# ``scenario_run``.
SCENARIO_INFLATION = "wind_battery_invest_lifetime_renew_inflation_2pct"

R = 0.02
PERIODS_INFL = ["p2020", "p2025", "p2030", "p2035"]
PDY_INFL = {"p2020": 0.0, "p2025": 5.0, "p2030": 10.0, "p2035": 15.0}
OFFSET_OPS = 0.5
OFFSET_INV = 0.0


def _years_for(d: str) -> range:
    base = PDY_INFL[d]
    return range(int(base), int(base) + 5)


def _ops_factor(d: str) -> float:
    return sum((1.0 + R) ** -(y + OFFSET_OPS) for y in _years_for(d))


def _inv_factor(d: str) -> float:
    return sum((1.0 + R) ** -(y + OFFSET_INV) for y in _years_for(d))


def _annuity(invest_cost_eur_per_kw: float,
                   discount_rate: float,
                   lifetime_years: float) -> float:
    """The yearly payment of a loan of invest_cost taken when the capacity comes online, paid at OFFSET_INV years
    into each service year: the year-end annuity sized by (1 + r)^(OFFSET_INV − 1), so the loan is worth
    invest_cost at the discount_rate (at OFFSET_INV 0 the year-end annuity divided by 1 + r)."""
    r, n = discount_rate, lifetime_years
    return invest_cost_eur_per_kw * 1000.0 * r / (1.0 - (1.0 / (1.0 + r)) ** n) * (1.0 + r) ** (OFFSET_INV - 1.0)


ANN_WIND = _annuity(1000.0, 0.04, 5.0)
ANN_BATT = _annuity(200.0, 0.05, 10.0)


def _annual_disc_reinvest_automatic(annuity: float, d: str) -> float:
    pdy_d = PDY_INFL[d]
    return annuity * sum(_inv_factor(d_all)
                              for d_all in PERIODS_INFL
                              if PDY_INFL[d_all] >= pdy_d)


def _val(param, *idx_keys: str) -> float:
    df = param.frame
    keys = [c for c in df.columns if c != "value"]
    assert len(idx_keys) == len(keys)
    expr = pl.col(keys[0]) == idx_keys[0]
    for c, v in zip(keys[1:], idx_keys[1:]):
        expr = expr & (pl.col(c) == v)
    sub = df.filter(expr)
    assert sub.height == 1
    return float(sub["value"][0])


def _approx(actual: float, expected: float, *, abs_tol: float = 1e-9) -> bool:
    """1e-9 absolute, or 1e-12 relative (floating-point rounding of a 1e6-scale annuity)."""
    return math.isclose(actual, expected, abs_tol=abs_tol, rel_tol=1e-12)


def test_npv_lazy_p_inflation_op_2pct(scenario_run):
    """``p_inflation_op[d]`` from the lazy helper must match the
    hand-derived 2 % oracle to 1e-9 absolute.
    """
    reader, provider, work = _lazy_inputs(scenario_run(SCENARIO_INFLATION))
    active_solve = _read_active_solve(work, provider=provider)
    period_in_use = _period_in_use_set(reader, active_solve, work,
                                          provider=provider)
    period_universe = _periodAll_from_source(
        reader, active_solve, workdir=work, provider=provider)
    p_infl = discount.p_inflation_op_from_source(
        reader, active_solve, period_in_use, period_universe)
    assert p_infl is not None
    for d in PERIODS_INFL:
        actual = _val(p_infl, d)
        expected = _ops_factor(d)
        assert _approx(actual, expected), (
            f"p_inflation_op[{d}]: actual={actual!r}, expected={expected!r}"
        )


def test_npv_lazy_ed_entity_annual_discounted_2pct(scenario_run):
    """Lazy ``ed_entity_annual_discounted`` for wind+battery (both
    ``reinvest_automatic`` lifetime_method) must match the hand-derived
    annuity × inv_factor sum to 1e-9 absolute (or 1e-12 relative).
    """
    reader, provider, work = _lazy_inputs(scenario_run(SCENARIO_INFLATION))
    active_solve = _read_active_solve(work, provider=provider)
    period_in_use = _period_in_use_set(reader, active_solve, work,
                                          provider=provider)
    period_universe = _periodAll_from_source(
        reader, active_solve, workdir=work, provider=provider)
    period_invest = _solve_periods(reader, active_solve, "invest_periods") or []
    ed = npv.ed_entity_annual_discounted_from_source(
        reader, active_solve,
        period_invest, period_in_use, period_universe)
    assert ed is not None
    for d in PERIODS_INFL:
        for ent, ann in (("wind_plant", ANN_WIND), ("battery", ANN_BATT)):
            actual = _val(ed, ent, d)
            expected = _annual_disc_reinvest_automatic(ann, d)
            assert _approx(actual, expected), (
                f"ed[{ent}, {d}]: actual={actual!r}, expected={expected!r}"
            )


# ---------------------------------------------------------------------------
# discount_rate 0 is 0 %, a missing rate is the 5 % default (both annuity paths)
# ---------------------------------------------------------------------------
#
# invest_cost 1000 CUR/kW, lifetime_technical 20 a (no payback_time: the annuity is over 20 a), the default
# discount_offset_investment 0 (each payment at the start of its year, so sized by (1 + r)^(0 − 1)).  Hand values:
#   r = 0          → 1000·1000/20                          = 50 000 CUR/MW/a (straight line);
#   r missing/0.05 → 1e6·0.05/(1 − 1.05^−20) / 1.05        = 80 242.58719 / 1.05 = 76 421.51161 CUR/MW/a.

ANN_R0 = 50_000.0
ANN_R5 = 76_421.51161


def _lazy_annuity(disc: float | None, life: float | None, cost: float = 1000.0) -> float:
    from flextool.engine.input._inmemory_reader import InMemoryReader

    def frame(v):
        return pl.DataFrame({"name": ["u"], "value": [v]})

    params = {("unit", "invest_cost"): frame(cost),
              ("unit", "invest_method"): pl.DataFrame({"name": ["u"], "value": ["invest_no_limit"]})}
    if disc is not None:
        params[("unit", "discount_rate")] = frame(disc)
    if life is not None:
        params[("unit", "lifetime_technical")] = frame(life)
    src = InMemoryReader({"unit": pl.DataFrame({"name": ["u"]})}, params,
                         defaults={("unit", "discount_rate"): 0.05})
    ed = pl.LazyFrame({"e": ["u"], "d": ["p2020"]})
    out = npv._per_method_annuity_lf(src, ed, "invest_cost", INVEST_NOT_ALLOWED).collect()
    return float(out["ann"][0])


@pytest.mark.parametrize("path", [_lazy_annuity], ids=["lazy"])
@pytest.mark.parametrize("disc, expected", [(0.0, ANN_R0), (None, ANN_R5), (0.05, ANN_R5)],
                         ids=["zero", "missing", "explicit_5pct"])
def test_annuity_discount_rate(path, disc, expected) -> None:
    assert math.isclose(path(disc, 20.0), expected, rel_tol=1e-9), (path.__name__, disc)


@pytest.mark.parametrize("path", [_lazy_annuity], ids=["lazy"])
def test_annuity_without_lifetime_is_an_error(path) -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError,
                       match="payback_time is missing or not above 0 where invest_cost is not 0: 'u' in period p2020"):
        path(0.05, None)
    assert path(0.05, None, cost=0.0) == 0.0


def test_annuity_factor_small_rate_is_the_straight_line() -> None:
    from flextool.engine.preprocess._annuity import annuity_factor

    def factor(r: float) -> float:
        return pl.select(annuity_factor(pl.lit(r), pl.lit(20.0), 0.0)).item()

    assert factor(0.0) == 1 / 20
    assert math.isclose(factor(1e-12), 1 / 20, rel_tol=1e-9)
