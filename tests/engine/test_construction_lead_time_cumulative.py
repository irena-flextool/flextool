"""``cumulative_limits`` with a construction lead time: where capacity comes online in a period in which the solve cannot invest, the maximum
holds for the new capacity only::

    invested[d] - retired[d] <= max(cumulative_max_capacity[d] - existing[d], 0)

and there is no minimum.  In the periods in which the solve can invest, both limits hold for all that stands.

Each unit and connection is the only way to a node of its own, where 1000 MW are asked for in every period at a penalty far above the cost of
capacity, so each decision is the largest that the limits allow.  Each MWh of storage pays 0.01 CUR instead of costing it, for the same reason.  A
unit is 100 MW (MWh), the periods are five years apart, and the lead time is five years: what is decided in p2020 comes online in p2025, and what
is decided in p2025 in p2030.  What is built stays.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import FIXTURES
from tests.engine._unit_db import RunCache, b64, cstr_over, build, utf8
from tests.model import test_whole_units as whole_units
from tests.model._n_1_db import SOLVE, by_index, names

pytestmark = pytest.mark.solver

_RUNS = RunCache()
PERIODS = ("p2020", "p2025", "p2030", "p2035")
#: In service in p2020 only.
ENDS = {"existing": 1.0, "age_at_model_start": 35.0}
WHOLE = {"capacity_integrality_method": "integer"}

#: ``{case: (the maximum in MW in p2020, p2025, p2030; other parameters; MW decided in p2020, in p2025)}``.
CASES: dict[str, tuple[tuple[float, ...], dict, float, float]] = {
    # Nothing was built before: the maximum of p2020 held the decision.
    "rises": ((0.0, 100.0, 150.0), {}, 100.0, 50.0),
    # 100 MW exist in p2020 and end before p2025, so all 250 MW are new.  Before, 100 MW.
    "replaces": ((100.0, 250.0, 250.0), ENDS, 250.0, 0.0),
    "falls": ((300.0, 0.0, 200.0), {}, 0.0, 200.0),
    # 100 MW that stay leave room for 150 MW.
    "stays": ((100.0, 250.0, 250.0), {"existing": 1.0}, 150.0, 0.0),
    # No maximum in p2025, one of 0 in p2020: the load is served.
    "no_limit": ((0.0, float("inf"), float("inf")), {}, 1000.0, 0.0),
}
#: Ten years from p2020 and five from p2025: both decisions come online in p2030, where 100 MW may stand.
TOGETHER = ((0.0, 0.0, 100.0), {"construction_lead_time": by_index("period", {"p2020": 10.0, "p2025": 5.0, "p2030": 5.0})})
#: MW of the decision of p2020 in whole units.
IN_WHOLE_UNITS = {"replaces": 200.0, "stays": 100.0}


def _capacity(cls: str, name: str, most: dict[str, float], load: float = 1000.0, **more) -> tuple[list, list]:
    """A unit, connection or storage with ``cumulative_max_capacity`` *most* by period, and the node that it alone feeds (or is at)."""
    size, cost = ("unit_size_energy", "invest_cost_energy") if cls == "storage" else ("virtual_unitsize", "invest_cost")
    own = {size: 100.0, cost: -0.01 if cls == "storage" else 0.01, "discount_rate": 0.0, "lifetime_technical": 40.0,
           "lifetime_method": "reinvest_choice", "construction_lead_time": 5.0, "invest_method": "cumulative_limits",
           "cumulative_max_capacity": by_index("period", most), **more}
    if cls == "storage":
        if "existing" in own:
            own["number_of_existing_storages"] = own.pop("existing")
        ents = [["node", name, None], ["storage", name, None], ["storage__node", [name, name], None]]
        vals = [["node", name, "node_type", b64("balance")], ["storage", name, "storage_method", b64("node_is_the_storage")]]
    else:
        node = f"N_{name}"
        ents = [["node", node, None], [cls, name, None], *(
            [["unit__inputNode", [name, "S"], None], ["unit__outputNode", [name, node], None]] if cls == "unit" else
            [["connection__node__node", [name, "S", node], None]])]
        vals = [["node", node, "node_type", b64("balance")], ["node", node, "penalty_up", b64(1e4)], ["node", node, "inflow", b64(-load)],
                *([["unit", name, "conversion_method", b64("none")]] if cls == "unit" else [])]
    return ents, vals + [[cls, name, k, v if isinstance(v, list) else b64(v)] for k, v in own.items()]


def _run(tmp_path_factory, alt: str, capacities: list[tuple[list, list]], solves: dict[str, tuple], **fixture) -> list:
    """The solved steps.  *solves*: ``{solve: (its periods, its investment periods, the periods it realizes)}``, one after the other."""
    ents: list = [["node", "S", None], ["unit", "gS", None], ["unit__outputNode", ["gS", "S"], None]]
    vals: list = [["node", "S", "node_type", b64("balance")], ["unit", "gS", "existing", b64(1e6)], ["unit", "gS", "conversion_method", b64("none")]]
    if not fixture:
        ents += [["solve", solve, None] for solve in solves if solve != SOLVE]
        vals += [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")],
                 ["model", "flexTool", "solves", names(list(solves))]]
    for solve, (periods, decides, realizes) in solves.items():
        vals.append(["solve", solve, "invest_periods", names(list(decides))])
        if not fixture:
            vals += [["solve", solve, "realized_invest_periods", names([d for d in decides if d in realizes])],
                     ["solve", solve, "realized_periods", names(list(realizes))], ["solve", solve, "solve_mode", b64("single_solve")],
                     ["solve", solve, "period_timeset", by_index("period", dict.fromkeys(periods, "2day"))],
                     ["solve", solve, "years_represented", by_index("period", dict.fromkeys(periods, 5.0))]]
    for own_ents, own_vals in capacities:
        ents, vals = ents + own_ents, vals + own_vals
    return list(_RUNS.get(tmp_path_factory, alt=alt, **{"base_chain": ["init"], **fixture}, entities=ents, values=vals)[0].values())


def _single(decides: tuple[str, ...]) -> dict[str, tuple]:
    return {SOLVE: (PERIODS[:3], decides, PERIODS[:3])}


def _mw(step, *variables: str) -> dict[tuple[str, str], float]:
    """``{(name, period of the decision): MW}``, what is not 0."""
    out = {}
    for variable in variables:
        if variable in step.solution._vars:
            frame = utf8(step.solution.value(variable))
            periods = next(c for c in ("d", "d_divest") if c in frame.columns)
            for row in frame.iter_rows(named=True):
                if abs(row["value"]) > 1e-6:
                    key = (row.get("p", row.get("n")), row[periods])
                    out[key] = out.get(key, 0.0) + 100.0 * row["value"]
    return out


def _built(step) -> dict[tuple[str, str], float]:
    return _mw(step, "v_invest_p", "v_invest_n")


def _retired(step) -> dict[tuple[str, str], float]:
    return _mw(step, "v_divest_p", "v_divest_n", "v_divest_built_p", "v_divest_built_n")


def _decided(tmp_path_factory, decides: tuple[str, ...]) -> dict[tuple[str, str], float]:
    """What the solve builds less what it retires (a storage, which is paid to be built, replaces what exists) in each of :data:`CASES`, :data:`TOGETHER` and :data:`IN_WHOLE_UNITS`."""
    capacities = []
    for case, (most, more, *_of) in {**CASES, "together": TOGETHER}.items():
        by_period = dict(zip(PERIODS, most))
        capacities += [_capacity(cls, f"{cls}_{case}", by_period, **more) for cls in ("unit", "connection")]
        if case in ("rises", "replaces", "stays"):
            capacities.append(_capacity("storage", f"storage_{case}", by_period, **more))
        if case in IN_WHOLE_UNITS:
            capacities.append(_capacity("connection", f"whole_{case}", by_period, **more, **WHOLE))
    (step,) = _run(tmp_path_factory, f"lead_{len(decides)}", capacities, _single(decides))
    built, retired = _built(step), _retired(step)
    return {key: built.get(key, 0.0) - retired.get(key, 0.0) for key in {**built, **retired}}


def test_the_maximum_of_the_period_in_which_it_comes_online(tmp_path_factory) -> None:
    mw = _decided(tmp_path_factory, PERIODS[:2])
    for cls in ("unit", "connection"):
        for case, (_most, _more, first, second) in CASES.items():
            assert (mw.get((f"{cls}_{case}", "p2020"), 0.0), mw.get((f"{cls}_{case}", "p2025"), 0.0)) == pytest.approx(
                (first, second), abs=1e-3), (cls, case)
        assert sum(mw.get((f"{cls}_together", d), 0.0) for d in PERIODS[:2]) == pytest.approx(100.0, abs=1e-3)


def test_a_solve_that_cannot_invest_in_the_period_in_which_it_comes_online(tmp_path_factory) -> None:
    """Invest period p2020 only: the same decisions, as the maximum of p2025 holds for what is new there (100 + 150 MW in *stays*)."""
    mw = _decided(tmp_path_factory, PERIODS[:1])
    for cls, cases in (("unit", CASES), ("connection", CASES), ("storage", ("rises", "replaces", "stays"))):
        assert {case: mw.get((f"{cls}_{case}", "p2020"), 0.0) for case in cases} == pytest.approx(
            {case: CASES[case][2] for case in cases}, abs=1e-3), cls
    assert {case: mw[f"whole_{case}", "p2020"] for case in IN_WHOLE_UNITS} == pytest.approx(IN_WHOLE_UNITS, abs=1e-3)


@pytest.mark.parametrize("cls", ["unit", "connection", "storage"])
def test_existing_capacity_above_the_maximum_stays(tmp_path_factory, cls) -> None:
    """300 MW exist, and 100 may stand from p2025 on, where the solve cannot invest.  Nothing comes on top and nothing is retired: a retirement could
    only be decided in p2020, where 300 are allowed.  The storage is paid to be built, so it replaces all 300 MWh."""
    (step,) = _run(tmp_path_factory, f"exceeds_{cls}", [_capacity(cls, "old", dict(zip(PERIODS, (300.0, 100.0, 100.0))), existing=3.0)],
                   _single(PERIODS[:1]))
    assert _built(step) == _retired(step) == pytest.approx({("old", "p2020"): 300.0} if cls == "storage" else {}, abs=1e-3)


@pytest.mark.parametrize("cls", ["unit", "connection"])
def test_a_replacement_of_all_that_exists(tmp_path_factory, cls) -> None:
    """300 MW exist until p2030, and at most 300, 100, 300 and 300 may stand.  Of x MW replaced in p2020 the new ones come in p2025, where
    they keep the capacity at 300, and stand in p2030 and p2035: x MW less are served in p2020 and x more in each of the last two
    periods.  So x is 300, above the maximum of p2025."""
    (step,) = _run(tmp_path_factory, f"replaced_{cls}", [_capacity(cls, "old", dict(zip(PERIODS, (300.0, 100.0, 300.0, 300.0))),
                                                                   existing=3.0, age_at_model_start=30.0)], {SOLVE: (PERIODS, PERIODS[:1], PERIODS)})
    assert _built(step) == _retired(step) == pytest.approx({("old", "p2020"): 300.0}, abs=1e-3)


def test_no_minimum_where_the_solve_cannot_invest(tmp_path_factory) -> None:
    """Whole units of 100 MW and limits of 130 and 150 in p2025: no number of units meets both, but only the maximum holds.  A map of the minimum
    needs no value for p2025."""
    most = dict(zip(PERIODS, (0.0, 150.0, 150.0)))
    (step,) = _run(tmp_path_factory, "minimum", [
        _capacity("connection", "both", most, cumulative_min_capacity=by_index("period", dict(zip(PERIODS, (0.0, 130.0, 0.0)))), **WHOLE),
        _capacity("unit", "no_load", most, load=0.0, cumulative_min_capacity=by_index("period", {"p2020": 0.0}))], _single(PERIODS[:1]))
    assert _built(step) == pytest.approx({("both", "p2020"): 100.0}, abs=1e-3)


def test_a_maximum_without_a_value_for_that_period_is_an_input_error(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match=r"cumulative_max_capacity.*p2025.*start to operate \(construction lead time\)"):
        _run(tmp_path_factory, "lead_none", [_capacity("unit", "u", {"p2020": 0.0, "p2030": 150.0})], _single(PERIODS[:1]))


#: A decides in p2020, B in p2025 and C in p2030.
CHAIN = {"A": (PERIODS, PERIODS[:1], PERIODS[:1]), "B": (PERIODS[1:], PERIODS[1:2], PERIODS[1:2]), "C": (PERIODS[2:], PERIODS[2:3], PERIODS[2:])}


@pytest.mark.parametrize("lead_time, most, retired", [
    # A builds 100 MW for p2030.  They are in construction when B decides for p2035, where 50 may stand: B builds nothing (it had no solution).
    (10.0, (100.0, 100.0, 100.0, 50.0), {}),
    # A builds 100 MW for p2025, where they may stand; 50 have to go in p2030, and C decides that (B retired them in p2025).
    (5.0, (100.0, 100.0, 50.0, 50.0), {("link", "p2030"): 50.0})])
def test_a_chain_with_a_maximum_below_what_was_decided(tmp_path_factory, lead_time, most, retired) -> None:
    a, b, c = _run(tmp_path_factory, f"chain_{lead_time:g}", [
        _capacity("connection", "link", dict(zip(PERIODS, most)), construction_lead_time=lead_time)], CHAIN)
    assert _built(a) == pytest.approx({("link", "p2020"): 100.0}, abs=1e-3)
    assert _built(b) == {} and _retired(b) == {}
    assert _retired(c) == pytest.approx(retired, abs=1e-3)


#: Two periods of one year each with the forecasts *high* and *low*, from p2040 on or from p2035 on.
FORECASTS = {"from_p2040": ["init", "base", "stoch", "rp"], "from_p2035": ["init", "base", "stoch", "ws", "na_window"]}


@pytest.mark.parametrize("forecasts, decides, most, more, built, retired", [
    # 300 MW exist: 200 of them go in p2040, and none in p2035.
    ("from_p2040", 2, (300.0, 100.0), {"existing": 3.0}, {}, {"p2040_high": 200.0, "p2040_low": 200.0}),
    ("from_p2035", 2, (300.0, 100.0), {"existing": 3.0}, {}, {"p2040_high": 200.0, "p2040_low": 200.0}),
    # No load: the minimum of p2040 is met in each forecast.
    ("from_p2035", 2, (100.0, 100.0), {"load": 0.0, "cumulative_min_capacity": by_index("period", {"p2035": 0.0, "p2040": 50.0})},
     {"p2035_high": 50.0, "p2035_low": 50.0}, {}),
    # Decisions in p2035 only: 150 MW beside the 100 that stay.
    ("from_p2035", 1, (100.0, 250.0), {"existing": 1.0}, {"p2035_high": 150.0, "p2035_low": 150.0}, {})])
def test_each_forecast_has_its_own_row(tmp_path_factory, forecasts, decides, most, more, built, retired) -> None:
    periods = ("p2035", "p2040")
    (*_, step) = _run(
        tmp_path_factory, f"fan_{forecasts}_{decides}_{most[0]:g}", [_capacity("unit", "u", dict(zip(periods, most)), **{
            "construction_lead_time": 1.0, "lifetime_technical": 5.0, **more})],
        {"stoch_2p_hedge": (periods, periods[:decides], periods)}, base_chain=FORECASTS[forecasts],
        fixture_json=FIXTURES / "stoch_two_period_hedge.json")
    for of, by_hand in ((_built(step), built), (_retired(step), retired)):
        assert {d: mw for (name, d), mw in of.items() if name == "u"} == pytest.approx(by_hand, abs=1e-3)
    rows = cstr_over(build(step.flex_data), "maxCumulative_capacity_p").filter(pl.col("p").cast(pl.Utf8) == "u")
    labels = {"p2035"} if forecasts == "from_p2040" else set()
    assert set(utf8(rows)["d"]) == labels | {f"{d}_{b}" for d in periods if d not in labels for b in ("high", "low")}


@pytest.mark.parametrize("decides", [("p2020", "p2025"), ("p2020",)])
@pytest.mark.parametrize("integer", [True, False])
def test_the_cost_of_a_link(tmp_path_factory, integer, decides) -> None:
    """The model of ``test_whole_units``, CUR per hour: 130 MW at B in both periods, 20 CUR/MWh at A and 50 at B, a link in units of 50 MW at 1000
    each.  At most 0 MW in p2020 and 100 in p2025.  Without a link 130 · 50 = 6500 in each period, **13000**; with two units in
    p2025 100 · 20 + 30 · 50 + 2 · 1000 = 5500 there, **12000**."""
    link = {"invest_method": "cumulative_limits", "construction_lead_time": 5.0,
            "cumulative_max_capacity": by_index("period", {"p2020": 0.0, "p2025": 100.0})}
    ents, vals = whole_units._model(link, 130.0, loads={"p2020": 130.0, "p2025": 130.0}, integer=integer)
    vals = [v for v in vals if v[2] not in ("invest_periods", "realized_invest_periods")] + [
        ["solve", SOLVE, name, names(list(decides))] for name in ("invest_periods", "realized_invest_periods")]
    (step,) = _RUNS.get(tmp_path_factory, alt=f"link_{integer}_{len(decides)}", base_chain=["init"], entities=ents, values=vals)[0].values()
    assert whole_units._decided(step)["p2020"] == pytest.approx(2.0, abs=1e-6)
    assert whole_units._per_hour(step) == pytest.approx(12000.0, rel=1e-7)
