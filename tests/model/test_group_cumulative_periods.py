"""``cumulative_max_capacity`` / ``cumulative_min_capacity`` of a group and an entity apply in the investment
periods only; a period map needs values there only.

groups.md: "A period map must give a value for every investment period of the solve (a missing period is an error).
Applies in the investment periods of the solve only: a value for a later period is not used."  The same for units,
connections and storages.  The model builds ``{max,min}InvestGroup_entity_cumulative`` in the investment periods
where a member's capacity carries a decision of the solve; a later period where an investment or a retirement is
still in service has no row, with or without a value.  The entity rows ``{max,min}Cumulative_capacity_{p,n}`` sit
in the entity's investment periods.

Vehicle (``tests/fixtures/tests.json`` plus one override alternative): solve ``y2020_2035_5week`` (p2020..p2035)
with ``invest_periods`` cut to p2020, so an investment of p2020 is in service (``reinvest_automatic``) in the three
later periods.  Group ``wind_coal`` = {coal_plant (500 MW existing), wind_plant (1000 MW existing,
``invest_no_limit``)}: 1500 MW existing in every period.  Without a group limit the model invests in wind in p2020
(over 100 MW); coal_plant does not invest.  Rolling solves build no investment, so they have no such rows; nested
sub-solves take the same builder (``_eq_group_invest_cumulative``) with their own investment periods
(``tests/model/test_group_retire_domains.py`` has the nested case).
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


def test_a_later_period_value_is_not_used(tmp_path_factory) -> None:
    """{p2020: 1600, p2030: 1550}: one row, in p2020; the p2030 value limits nothing (p2030 is no investment period,
    though the investment of p2020 is in service there): 1500 + invested ≤ 1600 ⇒ 100 MW invested, not 50."""
    step = _step(tmp_path_factory, "grp_cum_later",
                 CUMULATIVE + [["group", GROUP, "cumulative_max_capacity", pmap({"p2020": 1600, "p2030": 1550})]])
    assert _rows(step) == {(GROUP, "p2020")}
    assert sum(_invested_mw(step).values()) == pytest.approx(1600.0 - EXISTING, abs=1e-6)


def test_a_missing_investment_period_is_an_error(tmp_path_factory) -> None:
    """{p2025: 1600}: the investment period p2020 has no value, which stops the run and names it."""
    with pytest.raises(FlexToolConfigError, match=r"wind_coal.*cumulative_max_capacity.*investment period\(s\) p2020"):
        _step(tmp_path_factory, "grp_cum_missing",
              CUMULATIVE + [["group", GROUP, "cumulative_max_capacity", pmap({"p2025": 1600})]])


def test_minimum_in_the_investment_period_only(tmp_path_factory) -> None:
    """cumulative_min_capacity {p2020: 1700} (maximum inf, no limit): one row in p2020: 1500 + invested ≥ 1700 ⇒ at least
    200 MW; the control invests more than that, so the floor need not bind — only the row domain is checked."""
    step = _step(tmp_path_factory, "grp_cum_min_inv_only",
                 CUMULATIVE + [["group", GROUP, "cumulative_max_capacity", b64(float("inf"), "float")],
                               ["group", GROUP, "cumulative_min_capacity", pmap({"p2020": 1700})]])
    assert _rows(step) == set()  # no maximum row
    over = cstr_over(build(step.flex_data), "minInvestGroup_entity_cumulative")
    assert {(g, d) for g, d in over.select("g", "d").iter_rows()} == {(GROUP, "p2020")}
    assert sum(_invested_mw(step).values()) >= 1700.0 - EXISTING - 1e-6


# ---------------------------------------------------------------------------
# A group whose member can only retire: its rows sit in the investment periods (the retirement decisions are made
# there), not in the later periods where the retirement still counts.

RETIRE_GROUP = [["group", "firm", None], ["group__unit", ["firm", "coal_plant"], None]]
RETIRING_COAL = ONE_INVEST_PERIOD + [
    ["unit", "coal_plant", "invest_method", b64("retire_period", "str")],
    ["unit", "coal_plant", "retire_max_period", b64(500.0, "float")],
    ["unit", "coal_plant", "fixed_cost", b64(1000.0, "float")],
    ["unit", "coal_plant", "net_salvage_value", b64(500.0, "float")],
]
COAL_EXISTING = 500.0  # coal_plant, no unit_size: v_divest_p counts units of 500 MW


def _retired_mw(step) -> float:
    try:
        frame = utf8(step.solution.value("v_divest_p"))
    except KeyError:
        return 0.0
    return sum(v for p, v in frame.select("p", "value").iter_rows() if p == "coal_plant") * COAL_EXISTING


def test_retire_only_group_limits_in_the_investment_period_only(tmp_path_factory) -> None:
    """Group ``firm`` = {coal_plant} (retire_period only), cumulative_min_capacity {p2020: 450, p2030: 500}.  The
    control (no group) retires more than 50 MW in p2020.  One row, in p2020: 500 − retired ≥ 450 ⇒ 50 MW retired;
    the p2030 value (which would forbid any retirement) is not used, though the retirement still counts there."""
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="grp_cum_ret_ctl", values=RETIRING_COAL, base_chain=CHAIN)
    assert _retired_mw(steps[SOLVE]) > 50.0 + 1.0
    values = RETIRING_COAL + [["group", "firm", "invest_method", b64("cumulative_limits", "str")],
                              ["group", "firm", "cumulative_max_capacity", b64(float("inf"), "float")],
                              ["group", "firm", "cumulative_min_capacity", pmap({"p2020": 450, "p2030": 500})]]
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="grp_cum_ret", values=values, base_chain=CHAIN,
                                  entities=RETIRE_GROUP)
    step = steps[SOLVE]
    over = cstr_over(build(step.flex_data), "minInvestGroup_entity_cumulative")
    assert {(g, d) for g, d in over.select("g", "d").iter_rows()} == {("firm", "p2020")}
    assert _retired_mw(step) == pytest.approx(COAL_EXISTING - 450.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Entity rows: the same rule


def test_entity_later_period_value_is_not_used(tmp_path_factory) -> None:
    """wind_plant (1000 MW existing) with ``cumulative_limits`` and cumulative_max_capacity {p2020: 1200,
    p2030: 1050}: one row, in p2020: 1000 + invested ≤ 1200 ⇒ 200 MW invested (the control invests over 100 MW more
    than that); the p2030 value is not used."""
    values = ONE_INVEST_PERIOD + [["unit", "wind_plant", "invest_method", b64("cumulative_limits", "str")],
                                  ["unit", "wind_plant", "cumulative_max_capacity",
                                   pmap({"p2020": 1200, "p2030": 1050})]]
    step = _step(tmp_path_factory, "ent_cum_later", values)
    over = cstr_over(build(step.flex_data), "maxCumulative_capacity_p")
    assert {(p, d) for p, d in over.select("p", "d").iter_rows()} == {("wind_plant", "p2020")}
    assert _invested_mw(step) == {("wind_plant", "p2020"): pytest.approx(200.0, abs=1e-6)}
