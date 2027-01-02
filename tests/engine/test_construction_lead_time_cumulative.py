"""``cumulative_limits`` with a construction lead time: the limits hold for what stands in the period in which an investment comes online, also
where the solve may not invest in that period.

Each unit and connection is the only way to a node of its own, where 1000 MW are asked for in every period at a penalty far above the cost of
capacity, so each decision is the largest that the limits allow.  A storage has a minimum equal to the maximum instead.  A unit is 100 MW
(MWh), the periods are five years apart, and the lead time is five years: what is decided in p2020 comes online in p2025, and what is decided in
p2025 in p2030.  What is built stays.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import RunCache, b64, utf8
from tests.model import test_whole_units as whole_units
from tests.model._n_1_db import SOLVE, by_index, names

pytestmark = pytest.mark.solver

_RUNS = RunCache()
PERIODS = ("p2020", "p2025", "p2030")
#: In service in p2020 only.
ENDS = {"existing": 1.0, "age_at_model_start": 35.0}
WHOLE = {"capacity_integrality_method": "integer"}

#: ``{case: (the maximum in MW in p2020, p2025, p2030; other parameters; MW decided in p2020, in p2025)}``.
CASES: dict[str, tuple[tuple[float, float, float], dict, float, float]] = {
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


def _model(decides: tuple[str, ...], without_value: tuple[str, ...] = ()) -> tuple[list, list]:
    ents: list = [["node", "S", None], ["unit", "gS", None], ["unit__outputNode", ["gS", "S"], None]]
    vals: list = [["node", "S", "node_type", b64("balance")], ["unit", "gS", "existing", b64(1e6)], ["unit", "gS", "conversion_method", b64("none")],
                  ["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")],
                  ["model", "flexTool", "solves", names([SOLVE])],
                  ["solve", SOLVE, "invest_periods", names(list(decides))], ["solve", SOLVE, "realized_invest_periods", names(list(decides))],
                  ["solve", SOLVE, "realized_periods", names(list(PERIODS))], ["solve", SOLVE, "solve_mode", b64("single_solve")],
                  ["solve", SOLVE, "period_timeset", by_index("period", dict.fromkeys(PERIODS, "2day"))],
                  ["solve", SOLVE, "years_represented", by_index("period", dict.fromkeys(PERIODS, 5.0))]]

    def capacity(cls: str, name: str, most: tuple, more: dict, size: str, cost: str) -> None:
        own = {size: 100.0, cost: 0.01, "discount_rate": 0.0, "lifetime_technical": 40.0, "lifetime_method": "reinvest_choice",
               "construction_lead_time": 5.0, "invest_method": "cumulative_limits",
               "cumulative_max_capacity": by_index("period", {d: mw for d, mw in zip(PERIODS, most) if d not in without_value}), **more}
        vals.extend([cls, name, parameter, value if isinstance(value, list) else b64(value)] for parameter, value in own.items())

    for case, (most, more, *_mw) in {**CASES, "together": TOGETHER}.items():
        kinds = [("unit", f"u_{case}", more), ("connection", f"c_{case}", more)]
        for cls, name, parameters in kinds + ([("connection", f"whole_{case}", {**more, **WHOLE})] if case == "replaces" else []):
            node = f"N_{name}"
            ents += [["node", node, None], [cls, name, None], *(
                [["unit__inputNode", [name, "S"], None], ["unit__outputNode", [name, node], None]] if cls == "unit" else
                [["connection__node__node", [name, "S", node], None]])]
            vals += [["node", node, "node_type", b64("balance")], ["node", node, "penalty_up", b64(1e4)], ["node", node, "inflow", b64(-1000.0)]]
            if cls == "unit":
                vals.append(["unit", name, "conversion_method", b64("none")])
            capacity(cls, name, most, parameters, "virtual_unitsize", "invest_cost")
    for case in ("rises", "replaces"):
        most, more, *_mw = CASES[case]
        name = f"s_{case}"
        ents += [["node", name, None], ["storage", name, None], ["storage__node", [name, name], None]]
        vals += [["node", name, "node_type", b64("balance")], ["storage", name, "storage_method", b64("node_is_the_storage")]]
        capacity("storage", name, most, {"number_of_existing_storages" if k == "existing" else k: v for k, v in more.items()} | {
            "cumulative_min_capacity": by_index("period", {d: most[1] if d == "p2025" else 0.0 for d in PERIODS})},
            "unit_size_energy", "invest_cost_energy")
    return ents, vals


def _decided(tmp_path_factory, decides: tuple[str, ...]) -> dict[tuple[str, str], float]:
    """``{(name, period of the decision): MW}``."""
    ents, vals = _model(decides)
    (step,) = _RUNS.get(tmp_path_factory, alt=f"lead_{len(decides)}", base_chain=["init"], entities=ents, values=vals)[0].values()
    return {(e, d): 100.0 * value for variable, key in (("v_invest_p", "p"), ("v_invest_n", "n"))
            for e, d, value in utf8(step.solution.value(variable)).select(key, "d", "value").iter_rows()}


def test_the_maximum_of_the_period_in_which_it_comes_online(tmp_path_factory) -> None:
    mw = _decided(tmp_path_factory, PERIODS[:2])
    for kind in ("u", "c"):
        for case, (_most, _more, first, second) in CASES.items():
            assert (mw[f"{kind}_{case}", "p2020"], mw[f"{kind}_{case}", "p2025"]) == pytest.approx((first, second), abs=1e-3), (kind, case)
        assert mw[f"{kind}_together", "p2020"] + mw[f"{kind}_together", "p2025"] == pytest.approx(100.0, abs=1e-3)
    assert mw["whole_replaces", "p2020"] == pytest.approx(200.0, abs=1e-3)
    assert (mw["s_rises", "p2020"], mw["s_replaces", "p2020"]) == pytest.approx((100.0, 250.0), abs=1e-3)


def test_a_solve_that_cannot_invest_in_the_period_in_which_it_comes_online(tmp_path_factory) -> None:
    """Invest period p2020 only: the same decisions, as the maximum and the minimum hold for what stands in p2025 (100 + 150 MW in *stays*)."""
    mw = _decided(tmp_path_factory, PERIODS[:1])
    for kind in ("u", "c"):
        assert {case: mw[f"{kind}_{case}", "p2020"] for case in CASES} == pytest.approx({case: of[2] for case, of in CASES.items()}, abs=1e-3)
    assert (mw["s_rises", "p2020"], mw["s_replaces", "p2020"]) == pytest.approx((100.0, 250.0), abs=1e-3)


def test_a_maximum_without_a_value_for_that_period_is_an_input_error(tmp_path_factory) -> None:
    ents, vals = _model(PERIODS[:1], without_value=("p2025",))
    with pytest.raises(FlexToolConfigError, match=r"cumulative_max_capacity.*p2025.*start to operate \(construction lead time\)"):
        _RUNS.get(tmp_path_factory, alt="lead_none", base_chain=["init"], entities=ents, values=vals)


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
