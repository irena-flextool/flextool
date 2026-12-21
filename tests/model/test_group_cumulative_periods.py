"""A group's ``cumulative_max_capacity`` period map needs values in the investment periods only.

groups.md: "A period map must give a value for every investment period of the solve (a missing period is an error);
a later period without a value has no limit."  The model builds ``maxInvestGroup_entity_cumulative`` in the periods
where a member's capacity carries a decision of the solve and the map has a value; a later period where an
investment is still in service but the map has no value has no row.  Before, the run stopped there.

Vehicle (``tests/fixtures/tests.json`` plus one override alternative): solve ``y2020_2035_5week`` (p2020..p2035)
with ``invest_periods`` cut to p2020, so an investment of p2020 is in service (``reinvest_automatic``) in the three
later periods.  Group ``wind_coal`` = {coal_plant (500 MW existing), wind_plant (1000 MW existing,
``invest_no_limit``)}: 1500 MW existing in every period.  Without a group limit the model invests in wind in p2020
(over 100 MW); coal_plant does not invest.  Rolling solves build no investment, so they have no such rows; nested
sub-solves take the same builder (``_eq_group_invest_cumulative``), and each of their periods with an investment
is an investment period of some sub-solve, so they cannot reach a later period without a value.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import RunCache, b64, build, cstr_over, unitsize, utf8

pytestmark = pytest.mark.solver

CHAIN = ["init", "west", "coal", "coal_invest", "wind", "wind_invest", "5weeks", "invest_solveSequence_5weeks",
         "invest_allYears_5weeks", "co2_limit"]
SOLVE = "y2020_2035_5week"
GROUP = "wind_coal"
EXISTING = 1500.0  # coal_plant 500 + wind_plant 1000 [MW]
ONE_INVEST_PERIOD = [["solve", SOLVE, "invest_periods",
                      b64({"value_type": "str", "index_name": "period", "data": ["p2020"]}, "array")]]
CUMULATIVE = ONE_INVEST_PERIOD + [["group", GROUP, "invest_method", b64("cumulative_limits", "str")]]

_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def pmap(values: dict) -> list:
    return b64({"type": "map", "index_type": "str", "index_name": "period",
                "data": [[k, float(v)] for k, v in values.items()]}, "map")


def _step(tmp_path_factory, alt: str, values: list):
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=CHAIN)
    assert list(steps) == [SOLVE]
    return steps[SOLVE]


def _invested_mw(step) -> dict[str, float]:
    """MW invested per (unit, period), v_invest_p × unitsize, nonzero only."""
    frame = utf8(step.solution.value("v_invest_p"))
    return {(p, d): v * unitsize(step, p) for p, d, v in frame.select("p", "d", "value").iter_rows()
            if abs(v) > 1e-9}


def _rows(step) -> set[tuple[str, str]]:
    over = cstr_over(build(step.flex_data), "maxInvestGroup_entity_cumulative")
    return set() if over is None else {(g, d) for g, d in over.select("g", "d").iter_rows()}


def test_control_invests_more_than_the_limits(tmp_path_factory) -> None:
    """Without the group limit the model invests over 100 MW, all in wind_plant in p2020: the limits below bind."""
    invested = _invested_mw(_step(tmp_path_factory, "grp_cum_ctl", ONE_INVEST_PERIOD))
    assert set(invested) == {("wind_plant", "p2020")}
    assert invested["wind_plant", "p2020"] > 100.0 + 1.0


def test_value_in_the_investment_period_only(tmp_path_factory) -> None:
    """{p2020: 1600}: the run goes through, one row in p2020: 1500 + invested ≤ 1600 ⇒ 100 MW invested.  The
    investment is in service in p2025..p2035, which have no value and no row."""
    step = _step(tmp_path_factory, "grp_cum_inv_only",
                 CUMULATIVE + [["group", GROUP, "cumulative_max_capacity", pmap({"p2020": 1600})]])
    assert _rows(step) == {(GROUP, "p2020")}
    assert sum(_invested_mw(step).values()) == pytest.approx(1600.0 - EXISTING, abs=1e-6)


def test_a_later_period_with_a_value_still_limits(tmp_path_factory) -> None:
    """{p2020: 1600, p2030: 1550}: rows in p2020 and p2030 (the investment of p2020 is in service there), none in
    p2025 or p2035; the p2030 row binds: invested ≤ 1550 − 1500 = 50 MW."""
    step = _step(tmp_path_factory, "grp_cum_later",
                 CUMULATIVE + [["group", GROUP, "cumulative_max_capacity", pmap({"p2020": 1600, "p2030": 1550})]])
    assert _rows(step) == {(GROUP, "p2020"), (GROUP, "p2030")}
    assert sum(_invested_mw(step).values()) == pytest.approx(1550.0 - EXISTING, abs=1e-6)


def test_a_missing_investment_period_is_an_error(tmp_path_factory) -> None:
    """{p2025: 1600}: the investment period p2020 has no value, which stops the run and names it."""
    with pytest.raises(FlexToolConfigError, match=r"wind_coal.*cumulative_max_capacity.*investment period\(s\) p2020"):
        _step(tmp_path_factory, "grp_cum_missing",
              CUMULATIVE + [["group", GROUP, "cumulative_max_capacity", pmap({"p2025": 1600})]])


def test_minimum_in_the_investment_period_only(tmp_path_factory) -> None:
    """cumulative_min_capacity {p2020: 1700} (no maximum): one row in p2020: 1500 + invested ≥ 1700 ⇒ at least
    200 MW; the control invests more than that, so the floor need not bind — only the row domain is checked."""
    step = _step(tmp_path_factory, "grp_cum_min_inv_only",
                 CUMULATIVE + [["group", GROUP, "cumulative_min_capacity", pmap({"p2020": 1700})]])
    over = cstr_over(build(step.flex_data), "minInvestGroup_entity_cumulative")
    assert {(g, d) for g, d in over.select("g", "d").iter_rows()} == {(GROUP, "p2020")}
    assert sum(_invested_mw(step).values()) >= 1700.0 - EXISTING - 1e-6
