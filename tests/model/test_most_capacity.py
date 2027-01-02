"""The most capacity that a connection can have in a period (``p_flow_upper``, ``_line_capacity.most_capacity``) against the most that the model builds.

Each connection is the only way to a node of its own, whose load is far above any capacity in one period and 0 in the others, and capacity costs
next to nothing against load that is not served.  So the solve has the plan with the most capacity in that period: the largest of all plans that the
limits, retirement, rebuilding, ends of life, extensions and lead times allow, whatever the bound says (the rows of a plain connection do not read it).
One connection for each case and period.  A unit is 100 MW; the solve decides in p2020 and p2025 and sees p2030 and p2035, five years each.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.preprocess.flex_data._line_capacity import most_capacity
from tests.engine._unit_db import RunCache, b64, utf8
from tests.model._n_1_db import SOLVE, by_index, names

pytestmark = pytest.mark.solver

_RUNS = RunCache()
PERIODS = ("p2020", "p2025", "p2030", "p2035")
DECIDES = PERIODS[:2]
ENDS = {"lifetime_method": "reinvest_choice", "lifetime_technical": 40.0}
#: The existing capacity is in service in p2020 only, or in p2020 and p2025; what is built stays.
ENDS_AT_ONCE, ENDS_LATER = {**ENDS, "age_at_model_start": 35.0}, {**ENDS, "age_at_model_start": 30.0}
SHORT = {"lifetime_method": "reinvest_choice", "lifetime_technical": 5.0}
EXTENDED = {"life_extension_years": 5.0, "life_extension_cost": 0.01}


def _cumulative(*units: float, least=()) -> dict:
    limits = {"cumulative_max_capacity": units, **({"cumulative_min_capacity": least} if least else {})}
    return {"invest_method": "cumulative_limits",
            **{name: by_index("period", {d: 100.0 * n for d, n in zip(DECIDES, of)}) for name, of in limits.items()}}


TOTAL = {"invest_method": "invest_total", "invest_max_total": 200.0}
RETIRE_TOTAL = {**TOTAL, "invest_method": "invest_retire_total", "retire_max_total": 100.0}
PERIOD = {"invest_method": "invest_period", "invest_max_period": by_index("period", dict(zip(PERIODS, (100.0, 200.0, 50.0, 50.0))))}
RETIRE_PERIOD = {**PERIOD, "invest_method": "invest_retire_period", "retire_max_period": 100.0}
BOTH = {**PERIOD, "invest_method": "invest_period_total", "invest_max_total": 250.0}
#: ``{case: (parameters, whether the bound is the most that is built, not only at least that)}``.
CASES: dict[str, tuple[dict, bool]] = {
    # The maximum holds what stands, so what is retired is built again.
    "cum": ({**_cumulative(2, 2), "existing": 1.0}, True),
    "cum_ends_at_once": ({**_cumulative(2, 2), "existing": 1.0, **ENDS_AT_ONCE}, True),
    "cum_ends_later": ({**_cumulative(2, 2), "existing": 1.0, **ENDS_LATER}, True),
    "cum_rises": ({**_cumulative(1, 3), "existing": 1.0, **ENDS_LATER}, True),
    "cum_falls": ({**_cumulative(3, 1), "existing": 2.0, **ENDS_LATER}, False),
    "cum_all_exists": ({**_cumulative(2, 2), "existing": 2.0, **ENDS_LATER}, True),
    "cum_new": (_cumulative(1, 3), True),
    "cum_short": ({**_cumulative(2, 3), "existing": 1.0, **SHORT}, True),
    "cum_extended": ({**_cumulative(2, 2), "existing": 1.0, **ENDS_LATER, **EXTENDED}, False),
    "cum_short_extended": ({**_cumulative(2, 3), "existing": 1.0, **SHORT, **EXTENDED}, False),
    "cum_later": ({**_cumulative(2, 2), "existing": 1.0, **ENDS_LATER, "construction_lead_time": 5.0}, False),
    "cum_later_rises": ({**_cumulative(1, 3), "construction_lead_time": 5.0}, False),
    "cum_later_falls": ({**_cumulative(3, 1), "existing": 2.0, **ENDS_LATER, "construction_lead_time": 5.0}, False),
    # Three units in p2025, of which one may have been decided then, for p2030.
    "cum_later_given": ({**_cumulative(1, 3), "construction_lead_time": 5.0,
                         "cumulative_max_capacity": by_index("period", dict(zip(PERIODS, (100.0, 300.0, 100.0, 100.0))))}, False),
    "cum_more_exists": ({**_cumulative(2, 2), "existing": by_index("period", dict(zip(PERIODS, (1.0, 1.0, 2.0, 0.0))))}, False),
    "cum_least": ({**_cumulative(3, 3, least=(1, 2)), "existing": 1.0, **ENDS_AT_ONCE}, True),
    "cum_automatic": ({**_cumulative(2, 2), "existing": 1.0, "lifetime_method": "reinvest_automatic", "lifetime_technical": 5.0}, True),
    "cum_closed": ({**_cumulative(2, 2), "existing": 1.0, **ENDS_AT_ONCE, "lifetime_method": "no_reinvestment"}, False),
    # The other methods bound what is built.
    "total": ({**TOTAL, "existing": 1.0, **ENDS_LATER}, True),
    "total_retire": ({**RETIRE_TOTAL, "existing": 1.0, **ENDS_AT_ONCE}, True),
    "total_short_extended": ({**RETIRE_TOTAL, "existing": 1.0, **SHORT, **EXTENDED}, False),
    "period": ({**PERIOD, "existing": 1.0, **ENDS_LATER}, True),
    "period_short": ({**PERIOD, "existing": 1.0, **SHORT}, True),
    "period_retire": ({**RETIRE_PERIOD, "existing": 1.0, **ENDS_AT_ONCE}, True),
    "period_later": ({**PERIOD, "existing": 1.0, **ENDS_LATER, "construction_lead_time": 5.0}, True),
    "period_total": ({**BOTH, "existing": 1.0, **ENDS_LATER}, False),
    "retire": ({"invest_method": "retire_no_limit", "existing": 2.0, **ENDS_LATER}, True),
    "retire_extended": ({"invest_method": "retire_no_limit", "existing": 2.0, **ENDS_AT_ONCE, **EXTENDED}, True),
    "exists_extended": ({"invest_method": "not_allowed", "existing": 2.0, **ENDS_AT_ONCE, **EXTENDED}, True),
}


def _model(solves: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]], cases=tuple(CASES), periods=PERIODS) -> tuple[list, list]:
    """The *cases* with their load in the *periods*.  *solves*: ``{name: (periods, periods with decisions, realized periods)}``."""
    ents: list = [["node", "S", None], ["unit", "gS", None], ["unit__outputNode", ["gS", "S"], None],
                  *(["profile", f"in_{d}", None] for d in PERIODS)]
    vals: list = [["node", "S", "node_type", b64("balance")], ["unit", "gS", "existing", b64(1e6)], ["unit", "gS", "conversion_method", b64("none")],
                  ["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")],
                  ["model", "flexTool", "solves", names(list(solves))],
                  *(["profile", f"in_{d}", "profile", by_index("period", {x: float(x == d) for x in PERIODS})] for d in PERIODS)]
    for solve, (sees, decides, realizes) in solves.items():
        ents += [["solve", solve, None]] if solve != SOLVE else []
        vals += [["solve", solve, "invest_periods", names(list(decides))],
                 ["solve", solve, "realized_invest_periods", names([d for d in decides if d in realizes])],
                 ["solve", solve, "realized_periods", names(list(realizes))], ["solve", solve, "solve_mode", b64("single_solve")],
                 ["solve", solve, "period_timeset", by_index("period", dict.fromkeys(sees, "2day"))],
                 ["solve", solve, "years_represented", by_index("period", dict.fromkeys(sees, 5.0))]]
    for case in cases:
        values = CASES[case][0]
        for d in periods:
            line = f"{case}__{d}"
            node, load = f"N{line}", f"L{line}"
            ents += [["node", node, None], ["connection", line, None], ["connection__node__node", [line, "S", node], None], ["unit", load, None],
                     ["unit__inputNode", [load, node], None], ["unit__node__profile", [load, node, f"in_{d}"], None]]
            vals += [["node", node, "node_type", b64("balance")], ["node", node, "penalty_up", b64(1e4)], ["node", node, "penalty_down", b64(1e4)],
                     ["unit", load, "existing", b64(5000.0)], ["unit", load, "conversion_method", b64("none")],
                     ["unit__node__profile", [load, node, f"in_{d}"], "profile_method", b64("fixed")]]
            own = {"virtual_unitsize": 100.0, "invest_cost": 0.01, "discount_rate": 0.0, "lifetime_technical": 40.0, **values}
            vals += [["connection", line, name, value if isinstance(value, list) else b64(value)] for name, value in own.items()]
    return ents, vals


def _flows(step) -> pl.DataFrame:
    """``(p, d, mw)`` of the connections in the first step."""
    return (utf8(step.solution.value("v_flow")).filter((pl.col("t") == "t0001") & pl.col("sink").str.starts_with("N"))
            .select("p", "d", mw=pl.col("value") * 100.0))


ONE_SOLVE = {SOLVE: (PERIODS, DECIDES, PERIODS)}


@pytest.mark.parametrize("solves", [
    pytest.param(ONE_SOLVE, marks=pytest.mark.release_only),
    {"first": (PERIODS, DECIDES, PERIODS[:1]), "then": (PERIODS[1:], DECIDES[1:], PERIODS[1:])},
], ids=["one_solve", "two_solves"])
def test_no_plan_has_more_and_the_best_has_as_much(tmp_path_factory, solves) -> None:
    ents, vals = _model(solves)
    steps = _RUNS.get(tmp_path_factory, alt="most", base_chain=["init"], entities=ents, values=vals)[0]
    wrong, wide, checked = [], [], 0
    for solve, step in steps.items():
        data = step.flex_data
        lines = utf8(data.p_unitsize.frame.select("p")).filter(pl.col("p").str.contains("__p20"))
        bound = {(p, d): mw for p, d, mw in most_capacity(data, lines).iter_rows()}
        for p, d, mw in _flows(step).iter_rows():
            case, loaded = p.split("__")
            if loaded != d:
                continue
            checked += 1
            if bound[p, d] < mw - 1e-3:
                wrong.append((solve, p, d, mw, bound[p, d]))
            elif bound[p, d] > mw + 1e-3:
                wide.append((solve, p, d, mw, bound[p, d]))
    assert checked == len(CASES) * sum(len(sees) for sees, _decides, _realizes in solves.values())
    assert not wrong, wrong
    if len(steps) == 1:
        assert not [w for w in wide if CASES[w[1].split("__")[0]][1]], wide


#: Two units that end with p2025, a maximum of two: both are retired and built again, and stand in p2030.
REBUILT = "cum_all_exists__p2030"


def _in_2030(tmp_path_factory, alt: str, entities: list, values: list) -> float:
    ents, vals = _model(ONE_SOLVE, ("cum_all_exists",), ("p2030",))
    step = next(iter(_RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=ents + entities, values=vals + values)[0].values()))
    return _flows(step).filter((pl.col("p") == REBUILT) & (pl.col("d") == "p2030"))["mw"].item()


def test_a_connection_with_one_direction_at_a_time_carries_what_is_built_again(tmp_path_factory) -> None:
    """``maxFlow_exact_forward`` holds the flow below the most capacity times the direction."""
    exact = [["connection", REBUILT, "transfer_method", b64("exclusive_mip")]]
    assert _in_2030(tmp_path_factory, "most_exact", [], exact) == pytest.approx(200.0, abs=1e-3)


def test_a_reserve_shortfall_covers_the_flow_of_what_is_built_again(tmp_path_factory) -> None:
    """The reserve that half of the flow asks for has no provider: a shortfall of 100 MW at 1 CUR/MW."""
    group = ["dyn", "up", "electricity"]
    flow = ["dyn", "up", REBUILT, f"N{REBUILT}"]
    ents = [["reserve", "dyn", None], ["reserve__upDown__group", group, None], ["reserve__upDown__connection__node", flow, None],
            ["group__node", ["electricity", f"N{REBUILT}"], None]]
    vals = [["reserve__upDown__group", group, "reserve_method", b64("dynamic_only")], ["reserve__upDown__group", group, "penalty_reserve", b64(1.0)],
            ["reserve__upDown__connection__node", flow, "increase_reserve_ratio", b64(0.5)],
            ["reserve__upDown__connection__node", flow, "max_share", b64(0.0)]]
    assert _in_2030(tmp_path_factory, "most_reserve", ents, vals) == pytest.approx(200.0, abs=1e-3)
