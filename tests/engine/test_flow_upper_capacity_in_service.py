"""``p_flow_upper`` — the structural flow bound — is the capacity in service on every solve kind (D16).

``p_flow_upper[p, source, sink, d, t]`` is the most the arc can carry, in units of unitsize: the capacity count
``p_entity_max_units[p, d]`` (existing + the investment limit) in a solve that can invest, else the capacity in
service ``p_entity_all_existing[p, d] / unitsize[p]`` (the existing cohort plus the investments earlier solves
realized).  It sizes the ``exclusive_mip`` big-M (``maxFlow_exact_forward`` / ``_reverse``) and the dynamic / n-1
reserve shortfall scale.  Before, a roll or a nested sub-solve took it from the per-solve emit, which added the whole
investment limit (``max_flow_for_unconstrained_variables`` = 1e6 MW for ``invest_no_limit``) also when the sub-solve
could not invest.

Fixture: ``tests.json`` lossless_2way — ll (200 MW existing, unitsize 200, efficiency 1) between lw and le, the
2-step timeset ``lossless2step``; ll made ``exclusive_mip`` with ``invest_no_limit`` (invest_cost 1).
"""
from __future__ import annotations

import pytest

from tests.engine._lp_rows import coef, row_bounds, row_terms
from tests.engine._unit_db import axis_vocabulary, b64, build, make_db, run, utf8

pytestmark = pytest.mark.solver

LL = ["Base", "lossless_2way"]
SOLVE = "lossless_2way_solve"
UPPER = "ll_invest"
UNITSIZE = 200.0
P_UNC = 1_000_000.0   # max_flow_for_unconstrained_variables default
REL = "reserve__upDown__connection__node"


def _s(x) -> list:
    return b64(x, "str")


def _f(x) -> list:
    return b64(float(x), "float")


def _arr(values: list[str]) -> list:
    return b64({"type": "array", "value_type": "str", "data": values}, "array")


def _time_map(t1: float, t2: float) -> list:
    return b64({"index_type": "str", "index_name": "time", "data": [["t0001", t1], ["t0002", t2]]}, "map")


#: ll exclusive_mip with investment parameters (no limit).
EXACT_INVESTABLE = [
    ["connection", "ll", "transfer_method", _s("exclusive_mip")],
    ["connection", "ll", "invest_method", _s("invest_no_limit")],
    ["connection", "ll", "invest_cost", _f(1.0)],
    ["connection", "ll", "lifetime_technical", _f(20.0)],
    ["node", "lw", "penalty_up", _f(1000.0)], ["node", "lw", "penalty_down", _f(1000.0)],
    ["node", "le", "penalty_up", _f(1000.0)], ["node", "le", "penalty_down", _f(1000.0)],
]
ROLLING = [
    ["solve", SOLVE, "solve_mode", _s("rolling_window")],
    ["solve", SOLVE, "rolling_solve_horizon", _f(1.0)],
    ["solve", SOLVE, "rolling_solve_jump", _f(1.0)],
]


def _steps(tpf, alt: str, values: list, entities: list | None = None) -> dict:
    url, scen = make_db(tpf, alt=alt, values=values, base_chain=LL, entities=entities)
    return run(tpf, url, scen)


def _ll_upper(step) -> dict[tuple[str, str, str, str], float]:
    """``{(source, sink, d, t): p_flow_upper}`` of ll in *step*."""
    return {(s, k, d, t): v for p, s, k, d, t, v in
            utf8(step.flex_data.p_flow_upper.frame.select("p", "source", "sink", "d", "t", "value")).rows()
            if p == "ll"}


def _exact_big_m(step) -> list[float]:
    """The big-M of every exact row of ll: the v_exact_forward coefficient of maxFlow_exact_forward (−Ū) and of
    maxFlow_exact_reverse (+Ū, RHS Ū)."""
    pb = build(step.flex_data)
    out = []
    for row, terms in row_terms(pb, "maxFlow_exact_forward", "ll,").items():
        out.append(-coef(terms, "v_exact_forward[ll,"))
    rev = row_terms(pb, "maxFlow_exact_reverse", "ll,")
    bounds = row_bounds(pb, "maxFlow_exact_reverse", "ll,")
    for row, terms in rev.items():
        assert bounds[row][1] == pytest.approx(coef(terms, "v_exact_forward[ll,")), row
        out.append(coef(terms, "v_exact_forward[ll,"))
    assert out, "no exact rows for ll"
    return out


def test_roll_without_investment_takes_existing_capacity(tmp_path_factory) -> None:
    """(a) A rolling solve that cannot invest (no invest_periods), ll with invest_no_limit: in every roll
    p_flow_upper of both ll arcs = existing / unitsize = 200 / 200 = 1, the exact big-M = 1.
    Before: (200 + 1e6) / 200 = 5001 (the emit added the whole no-limit investment)."""
    steps = list(_steps(tmp_path_factory, "fu_roll", EXACT_INVESTABLE + ROLLING).values())
    assert len(steps) == 2, [s.solve_name for s in steps]
    for step in steps:
        assert step.solve_name.startswith(f"{SOLVE}_roll_"), step.solve_name
        upper = _ll_upper(step)
        assert {(s, k) for s, k, _d, _t in upper} == {("lw", "le"), ("le", "lw")}
        assert all(v == pytest.approx(1.0) for v in upper.values()), upper
        assert all(m == pytest.approx(1.0) for m in _exact_big_m(step))


# Nested: the upper solve invests, its rolling lower solve dispatches.  lw has +300 MW at t0001 and −300 MW at
# t0002 (le the opposite), so ll must carry 300 MW each step: with 200 MW existing and unserved energy at 1000 /MWh
# against invest_cost 1 /kW the upper solve invests 300 − 200 = 100 MW = 0.5 unit.  The lower rolls cannot invest:
# p_flow_upper = (200 + 100) / 200 = 1.5.  An n-1 up reserve at lw with ll failing (large_failure_ratio 1) sizes its
# shortfall by the flow into lw that ll can carry: 1.5 · 200 · 1 = 300 MW.
NESTED = [
    ["model", "flexTool", "solves", _arr([UPPER])],
    ["solve", UPPER, "solve_mode", _s("single_solve")],
    ["solve", UPPER, "period_timeset", b64({"index_type": "str", "index_name": "period",
                                            "data": [["p2020", "lossless2step"]]}, "map")],
    ["solve", UPPER, "invest_periods", _arr(["p2020"])],
    ["solve", UPPER, "realized_invest_periods", _arr(["p2020"])],
    ["solve", UPPER, "contains_solves", _arr([SOLVE])],
    ["node", "lw", "inflow", _time_map(300.0, -300.0)],
    ["node", "le", "inflow", _time_map(-300.0, 300.0)],
]


def _n_1(group: str, node: str) -> tuple[list, list]:
    grp = ["n1u", "up", group]
    rel = ["n1u", "up", "ll", node]
    ents = [["group", group, None], ["group__node", [group, node], None], ["upDown", "up", None],
            ["reserve", "n1u", None], ["reserve__upDown__group", grp, None], [REL, rel, None]]
    vals = [["reserve__upDown__group", grp, "reserve_method", _s("large_failure_only")],
            ["reserve__upDown__group", grp, "penalty_reserve", _f(1000.0)],
            [REL, rel, "max_share", _f(1.0)], [REL, rel, "reliability", _f(1.0)],
            [REL, rel, "large_failure_ratio", _f(1.0)]]
    return ents, vals


def test_nested_roll_takes_the_handed_down_investment(tmp_path_factory) -> None:
    """(b) The upper solve invests 100 MW in ll; every roll of its nested dispatch solve has p_flow_upper of ll =
    (existing + invested) / unitsize = (200 + 100) / 200 = 1.5, which is also the big-M of its exact rows, and the
    n-1 shortfall scale at lw is 1.5 · 200 = 300 MW.  Before: 5001 and 1 000 200 MW."""
    from flextool.engine.model._reserve import reserve_shortfall_scale

    ents, vals = _n_1("gw", "lw")
    steps = _steps(tmp_path_factory, "fu_nested", EXACT_INVESTABLE + ROLLING + NESTED + vals,
                   entities=[["solve", UPPER, None]] + ents)
    by_name = list(steps.values())
    upper, rolls = by_name[0], by_name[1:]
    assert upper.solve_name == UPPER, [s.solve_name for s in by_name]
    assert len(rolls) == 2 and all(s.solve_name.startswith(SOLVE) and "_roll_" in s.solve_name for s in rolls), \
        [s.solve_name for s in by_name]
    invested = sum(x for e, d, x in utf8(upper.solution.value("v_invest_p")).rows() if e == "ll") * UNITSIZE
    assert invested == pytest.approx(100.0, abs=1e-6)
    expected = (UNITSIZE + invested) / UNITSIZE
    assert expected == pytest.approx(1.5)
    for step in rolls:
        upper_ll = _ll_upper(step)
        assert upper_ll and all(v == pytest.approx(expected) for v in upper_ll.values()), upper_ll
        assert all(m == pytest.approx(expected) for m in _exact_big_m(step))
        with axis_vocabulary(step.flex_data):
            scale = reserve_shortfall_scale(step.flex_data)
        values = utf8(scale.frame).filter(utf8(scale.frame)["r"] == "n1u")["value"].to_list()
        assert values and all(v == pytest.approx(300.0) for v in values), values


def test_sub_solve_that_invests_keeps_its_investment_limit(tmp_path_factory) -> None:
    """(c) A sub-solve with its own v_invest (a 2-D invest_periods map makes ``<solve>_p2020``, a solve name the
    database does not hold): p_flow_upper of ll = (existing + the no-limit investment) / unitsize =
    (200 + 1e6) / 200 = 5001, the big-M that lets the invested capacity flow."""
    def nested_map(inner: list[str]) -> list:
        return b64({"index_type": "str", "data": [["p2020", {"type": "map", "index_type": "str",
                                                                "data": [[p, "yes"] for p in inner]}]]}, "map")

    values = EXACT_INVESTABLE + [
        ["solve", SOLVE, "invest_periods", nested_map(["p2020"])],
        ["solve", SOLVE, "realized_invest_periods", nested_map(["p2020"])],
    ]
    steps = list(_steps(tmp_path_factory, "fu_sub_invest", values).values())
    assert [s.solve_name for s in steps] == [f"{SOLVE}_p2020"]
    step = steps[0]
    assert step.flex_data.period_invest is not None and step.flex_data.period_invest.height > 0
    expected = (UNITSIZE + P_UNC) / UNITSIZE
    upper = _ll_upper(step)
    assert upper and all(v == pytest.approx(expected) for v in upper.values()), upper
    assert all(m == pytest.approx(expected) for m in _exact_big_m(step))


def test_solve_investing_in_two_periods_counts_both_decisions(tmp_path_factory) -> None:
    """(d) One solve invests in p2020 and p2025 (ll ``invest_period``, ``invest_max_period`` 100 MW, lifetime 20
    years, so the p2020 decision is still in service in p2025): p_flow_upper of ll in p2025 = existing + both
    decisions' limits = (200 + 100 + 100) / 200 = 2, in p2020 = (200 + 100) / 200 = 1.5.  Before: 1.5 in p2025
    (only the decision of that period), below the 400 MW maxFlow allows."""
    two = b64({"index_type": "str", "index_name": "period",
               "data": [["p2020", "lossless2step"], ["p2025", "lossless2step"]]}, "map")
    values = [v for v in EXACT_INVESTABLE if v[2] != "invest_method"] + [
        ["connection", "ll", "invest_method", _s("invest_period")],
        ["connection", "ll", "invest_max_period", _f(100.0)],
        ["solve", SOLVE, "period_timeset", two],
        ["solve", SOLVE, "realized_periods", _arr(["p2020", "p2025"])],
        ["solve", SOLVE, "invest_periods", _arr(["p2020", "p2025"])],
        ["solve", SOLVE, "realized_invest_periods", _arr(["p2020", "p2025"])],
    ]
    steps = list(_steps(tmp_path_factory, "fu_two_periods", values).values())
    assert [s.solve_name for s in steps] == [SOLVE]
    by_period: dict[str, set[float]] = {}
    for (_s_, _k, d, _t), v in _ll_upper(steps[0]).items():
        by_period.setdefault(d, set()).add(round(v, 9))
    assert by_period == {"p2020": {1.5}, "p2025": {2.0}}
