"""A stochastic-time ``commodity.price``.

``docs/how_to/stochastics.md`` and ``docs/reference/commodities.md``: ``price`` takes the three-level map
``branch → analysis_time → time`` of the other stochastic-time parameters.  When a node of the commodity
(``commodity__node``) is in a group with ``include_stochastics``, every forecast reads its own branch's price;
otherwise every forecast reads the price of the branch marked ``realized: yes``.  The cost terms are unchanged
(``OBJ commodity_cost_eff``)::

    Σ v_flow[p,s,k,d,t]·unitsize·slope[p] · commodity_price[c,d,t] · w_op[d,t],  w_op ∝ branch weight of d

Model (built here from a packed JSON spec): balance node ``elec`` (demand 100 MW, penalty 10 000 EUR/MWh), unit
``gen`` (efficiency 0.5, 200 MW) buying from the commodity node ``fuel_node`` of commodity ``fuel``; one period
``p1`` on 1 h steps t01..t04; a single solve with the forecasts ``high`` (weight 1) and ``low`` (weight 3) and the
realized branch ``real`` (realized: yes), all made at t01, ``dispatch_realization_method`` ``within_solve``.  The fuel
price map: high 40, low 20, real 30 EUR/MWh at every step.

Hand derivation: the forecast weights normalise to w_high = 1/4, w_low = 3/4.  With ``k`` the objective coefficient
of gen's output flow in the same model without forecasts and with price 1 (slope 2, step weight and scaling
included), the coefficient on a forecast period is price_b · w_b · k, and on ``p1`` of the realization dispatch
(``st__realized_dispatch``, its own build, weight 1) it is 30 k:

    grouped    high 40 · 1/4 · k = 10 k     low 20 · 3/4 · k = 15 k     realized 30 k
    ungrouped  high 30 · 1/4 · k = 7.5 k    low 30 · 3/4 · k = 22.5 k   realized 30 k   (all read the realized 30)
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import b64
from tests.engine import _solve_copy_models as scm
from tests.engine._lp_rows import lp_snapshot
from tests.engine._unit_db import utf8

STEPS = ("t01", "t02", "t03", "t04")
PRICE = {"high": 40.0, "low": 20.0, "real": 30.0}
WEIGHT = {"high": 0.25, "low": 0.75}


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _branch_map(prices: dict[str, float]) -> list:
    """The stochastic-time value ``branch → analysis_time t01 → time`` (labelled)."""
    return b64(scm.pmap([(b, scm.nested([("t01", scm.nested([(t, v) for t in STEPS], index_name="time"))],
                                             index_name="analysis_time"))
                              for b, v in prices.items()], index_name="branch"), "map")


def _spec(*, stochastic: bool = True, grouped: bool = True, realized: bool = True,
          prices: "dict[str, float] | None" = None, as_cost: bool = False, plain_price: float = 1.0) -> dict:
    """*stochastic*: ``stochastic_branches`` and the branch map *prices* (default :data:`PRICE`) as the fuel price,
    or, with *as_cost*, as gen's ``other_operational_cost`` on its fuel input (and no fuel price); without
    *stochastic*, the plain fuel price *plain_price*.  *grouped*: ``fuel_node`` is in group ``sg`` with
    ``include_stochastics``.  *realized*: the branch ``real`` is marked realized: yes (else it is left out)."""
    from flextool.update_flextool.fixture_schema import schema_sections

    pmap, nested = scm.pmap, scm.nested
    prices = dict(PRICE if prices is None else prices)
    if not realized:
        prices.pop("real", None)
    spec = schema_sections("packed")
    spec["alternatives"] = [["init", ""]]
    spec["scenarios"] = [["base", False, ""]]
    spec["scenario_alternatives"] = [["base", "init", None]]
    spec["entities"] = [["model", "flextool", None], ["node", "elec", None], ["node", "fuel_node", None],
                        ["commodity", "fuel", None], ["timeline", "tl", None], ["timeset", "ts", None],
                        ["unit", "gen", None], ["group", "sg", None], ["solve", "st", None],
                        ["commodity__node", ["fuel", "fuel_node"], None],
                        ["unit__inputNode", ["gen", "fuel_node"], None],
                        ["unit__outputNode", ["gen", "elec"], None]]
    if grouped:
        # The oracle's cost is on gen's arc, so gen is the member that makes it per forecast.
        spec["entities"].append(["group__unit", ["sg", "gen"], None] if as_cost
                                else ["group__node", ["sg", "fuel_node"], None])
    spec["entity_alternatives"] = [["node", ["elec"], "init", True], ["node", ["fuel_node"], "init", True],
                                   ["unit", ["gen"], "init", True]]
    pv = [
        ["model", "flextool", "solves", b64(["st"]), "init"],
        ["timeline", "tl", "timestep_duration", b64(pmap([(t, 1.0) for t in STEPS], index_name="time"), "map"),
         "init"],
        ["timeset", "ts", "timeline", b64("tl", "str"), "init"],
        ["timeset", "ts", "timeset_duration", b64(pmap([("t01", 4.0)], index_name="time"), "map"), "init"],
        ["node", "elec", "node_type", b64("balance", "str"), "init"],
        ["node", "elec", "penalty_up", b64(10000.0, "float"), "init"],
        ["node", "elec", "penalty_down", b64(10000.0, "float"), "init"],
        ["node", "elec", "inflow", b64(-100.0, "float"), "init"],
        ["node", "fuel_node", "node_type", b64("commodity", "str"), "init"],
        ["unit", "gen", "efficiency", b64(0.5, "float"), "init"],
        ["unit", "gen", "existing", b64(200.0, "float"), "init"],
        ["group", "sg", "include_stochastics", b64("yes", "str"), "init"],
        ["solve", "st", "solve_mode", b64("single_solve", "str"), "init"],
        ["solve", "st", "period_timeset", b64(pmap([("p1", "ts")], index_name="period"), "map"), "init"],
        ["solve", "st", "realized_periods", b64(["p1"]), "init"],
        ["solve", "st", "years_represented", b64(pmap([("p1", 1.0)], index_name="period"), "map"), "init"],
    ]
    if stochastic:
        rows = [(b, w, "no") for b, w in (("high", 1.0), ("low", 3.0))]
        if realized:
            rows.append(("real", 0.0, "yes"))
        fan = pmap([("p1", nested([(b, nested([("t01", nested([(yes, w)]))])) for b, w, yes in rows]))])
        pv += [["solve", "st", "stochastic_branches", b64(fan, "map"), "init"],
               ["solve", "st", "dispatch_realization_method", b64("within_solve", "str"), "init"]]
        if as_cost:
            pv.append(["unit__inputNode", ["gen", "fuel_node"], "other_operational_cost", _branch_map(prices),
                       "init"])
        else:
            pv.append(["commodity", "fuel", "price", _branch_map(prices), "init"])
    else:
        pv.append(["commodity", "fuel", "price", b64(plain_price, "float"), "init"])
    spec["parameter_values"] = pv
    return spec


_RUNS: dict = {}


def _run(tmp_path_factory, key: str, **kw):
    if key not in _RUNS:
        _RUNS[key] = scm.run_spec(_spec(**kw), tmp_path_factory.mktemp(key))
    return _RUNS[key]


def _prices(steps) -> dict[tuple[str, str], float]:
    """``{(d, t): fuel price}`` of every build: the forecast periods of the stochastic solve ``st`` and the
    realized period ``p1`` of its realization dispatch ``st__realized_dispatch``."""
    out: dict[tuple[str, str], float] = {}
    for step in steps.values():
        f = utf8(step.flex_data.p_commodity_price.frame.lazy().collect())
        f = f.filter(f["c"] == "fuel")
        for d, t, v in f.select("d", "t", "value").iter_rows():
            assert out.setdefault((d, t), float(v)) == float(v), (d, t)
    return out


def _flow_column(mps, period: str, t: str) -> str:
    """The column of gen's flow on *period* / *t* in *mps* (the objective names it once per (d, t))."""
    cols = [c for c in lp_snapshot().parse_mps(mps).obj
            if c.startswith("v_flow") and "gen" in c and f"{period}," in c and c.rstrip("]").endswith(t)]
    assert len(cols) == 1, (period, t, cols)
    return cols[0]


def _k(tmp_path_factory) -> float:
    """The objective coefficient of gen's flow at t01 without forecasts and with fuel price 1."""
    built, _ = _run(tmp_path_factory, "det_unit", stochastic=False, plain_price=1.0)
    (_solve, mps, _off), = built
    return scm.objective_coefficient(mps, _flow_column(mps, "p1", "t01"))


def _coefficients(built) -> dict[str, float]:
    """gen's flow coefficient at t01 on each forecast period of ``st`` and on ``p1`` of its realization dispatch."""
    mps = dict((solve, path) for solve, path, _off in built)
    out = {b: scm.objective_coefficient(mps["st"], _flow_column(mps["st"], f"p1_{b}", "t01")) for b in WEIGHT}
    real = mps["st__realized_dispatch"]
    out["real"] = scm.objective_coefficient(real, _flow_column(real, "p1", "t01"))
    return out


def test_grouped_commodity_reads_each_forecast(tmp_path_factory) -> None:
    """``fuel_node`` in an include_stochastics group: the forecasts pay 40 and 20, the realized period 30; the
    objective coefficients are 10 k and 15 k (module docstring)."""
    built, steps = _run(tmp_path_factory, "grouped")
    prices = _prices(steps)
    for t in STEPS:
        assert prices[("p1_high", t)] == 40.0
        assert prices[("p1_low", t)] == 20.0
        assert prices[("p1", t)] == 30.0
    k = _k(tmp_path_factory)
    coef = _coefficients(built)
    assert coef["high"] == pytest.approx(10.0 * k, rel=1e-9)
    assert coef["low"] == pytest.approx(15.0 * k, rel=1e-9)
    assert coef["real"] == pytest.approx(30.0 * k, rel=1e-9)


def test_grouped_commodity_equals_the_same_cost_on_the_input(tmp_path_factory) -> None:
    """The same branch map as gen's ``other_operational_cost`` on its fuel input (an existing stochastic-time cost,
    priced on the same input energy) gives the same LP."""
    case, _ = _run(tmp_path_factory, "grouped")
    oracle, _ = _run(tmp_path_factory, "grouped_as_cost", as_cost=True)
    assert not scm.lp_differences(case, oracle)


def test_ungrouped_commodity_reads_the_realized_branch(tmp_path_factory) -> None:
    """No node of the commodity in such a group: every forecast pays the realized 30 (coefficients 7.5 k and
    22.5 k)."""
    built, steps = _run(tmp_path_factory, "ungrouped", grouped=False)
    prices = _prices(steps)
    assert {v for (d, _t), v in prices.items() if d in ("p1", "p1_high", "p1_low")} == {30.0}
    k = _k(tmp_path_factory)
    coef = _coefficients(built)
    assert coef["high"] == pytest.approx(7.5 * k, rel=1e-9)
    assert coef["low"] == pytest.approx(22.5 * k, rel=1e-9)
    assert coef["real"] == pytest.approx(30.0 * k, rel=1e-9)


def test_ungrouped_commodity_without_realized_branch_raises(tmp_path_factory) -> None:
    """Forecasts only and no node in a group: there is no realized price to read."""
    with pytest.raises(FlexToolConfigError, match=r"commodity 'fuel', parameter 'price'.*realized: yes"):
        scm.run_spec(_spec(grouped=False, realized=False), tmp_path_factory.mktemp("no_real"))


def test_forecast_left_out_raises(tmp_path_factory) -> None:
    """Forecasts only, a price for ``high`` but not for ``low``: FlexTool never fills a forecast with a default.
    (With a realized branch, a forecast without values reads the realized series instead: stochastics.md.)"""
    with pytest.raises(FlexToolConfigError, match=r"commodity 'fuel', parameter 'price'.*missing \['low'\]"):
        scm.run_spec(_spec(realized=False, prices={"high": 40.0}), tmp_path_factory.mktemp("partial"))
