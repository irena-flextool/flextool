"""``reduce_unit_detail_method`` *online* / *online_ramps* with a ``min_load_efficiency`` unit and a ``piecewise_linear``
unit in one solve: each burns fuel at its own full-load efficiency (docs/reference/entities_and_time.md, *Online
variables*; ``preprocess._reduce_detail``, "Full-load efficiency").

The model (``tests/model/_piecewise_oracle_db.py``): one-hour steps, one period, gas at 20 CUR/MWh, two units of
100 MW with linear start-ups.  Both also have an output to ``heat`` (``conversion_flow_coeff`` 0.2, no heat demand), so
their fuel is a flow of its own.

* ``A``: ``min_load_efficiency``, ``efficiency`` 0.5, ``efficiency_at_min_load`` 0.4, ``min_load`` 0.5; node ``ea`` takes
  100 MW in t01 and 50 MW in t02.  Its curve is slope 3/2 plus section 1/2 per MW online (0.5 × (1/0.4 − 1/0.5) / 0.5
  = 1/2; 1/0.5 − 1/2 = 3/2).  At full-load efficiency the fuel is output / 0.5: 200 and 100 MW.  With the section lost it
  would be 150 and 75 MW.
* ``B``: ``piecewise_linear``, curve (0.25, 0.25), (0.5, 0.4), (1, 0.5); output coefficient 2 to node ``eb``, which takes 50
  and 25 MW.  Fuel per MW of capacity at load share 0.25, 0.5 and 1: 1, 5/4 and 2, so the lines are 1·x + 3/4 and
  3/2·x + 1/2.  One MW at full output gives a weighted output of 2 and burns max(2 + 3/4, 3 + 1/2) = 7/2, i.e. 7/4 per
  weighted MW: 7/4 × 2 × 50 = 175 and 7/4 × 2 × 25 = 87.5 MW.

Two steps stand for the year, 4380 h each: a MW of fuel in one step costs 4380 × 20 = 87,600 CUR.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import utf8
from tests.model._piecewise_oracle_db import (
    array, balance_node, commodity_node, curve, make_oracle_db, merge, scalar, text, time_settings, unit,
)

pytestmark = pytest.mark.solver

RTOL = 1e-9
COST_PER_MW = 87600.0
DEMAND = {"ea": (100.0, 50.0), "eb": (50.0, 25.0)}
FUEL = {"A": [200.0, 100.0], "B": [175.0, 87.5]}


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch) -> None:
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _run(tmp_path_factory, name: str, level: str, *, capacity: dict, n_steps: int = 2, extra: tuple = ([], []),
         extra_solve: list | None = None, rolling: tuple[float, float] | None = None) -> list:
    """The solved steps of the model at *level*; *capacity*: the capacity parameters of A and B."""
    from flextool.engine import run_chain_from_db

    names = [f"t{i:02d}" for i in range(1, n_steps + 1)]
    common = {"virtual_unitsize": scalar(100.0), "startup_method": text("linear"), **capacity}
    ents, vals = merge(
        time_settings(n_steps, ["p2030"], rolling=rolling, extra_solve=[
            ["solve", "s1", "reduce_unit_detail_method", text(level)], *(extra_solve or [])]),
        commodity_node("gas", "gas_node", 20.0),
        *(balance_node(n, {t: -mw[i % 2] for i, t in enumerate(names)}) for n, mw in DEMAND.items()),
        balance_node("heat", 0.0),
        unit("A", ["gas_node"], ["ea", "heat"], {
            **common, "conversion_method": text("min_load_efficiency"), "efficiency": scalar(0.5),
            "efficiency_at_min_load": scalar(0.4), "min_load": scalar(0.5)}),
        unit("B", ["gas_node"], ["eb", "heat"], {
            **common, "conversion_method": text("piecewise_linear"), "min_load": scalar(0.25),
            "piecewise_linear_efficiency": curve([(0.25, 0.25), (0.5, 0.4), (1.0, 0.5)])}),
        extra)
    vals += [["unit__outputNode", ["A", "heat"], "conversion_flow_coeff", scalar(0.2)],
             ["unit__outputNode", ["B", "eb"], "conversion_flow_coeff", scalar(2.0)],
             ["unit__outputNode", ["B", "heat"], "conversion_flow_coeff", scalar(0.2)]]
    url, scenario = make_oracle_db(tmp_path_factory, name, ents, vals)
    steps = list(run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(f"{name}_work"),
                                   keep_solutions=True).values())
    assert all(s.solution is not None for s in steps)
    return steps


def _mw(step, source: str, sink: str) -> list[float]:
    """The flow source -> sink per step, in MW (every unit has ``virtual_unitsize`` 100)."""
    flow = utf8(step.solution.value("v_flow")).filter((pl.col("source") == source) & (pl.col("sink") == sink))
    return (flow.sort("d", "t")["value"] * 100.0).to_list()


def _check_flows(step) -> None:
    """Both units serve their demand and burn the fuel of the hand values."""
    for u, node in (("A", "ea"), ("B", "eb")):
        assert _mw(step, u, node) == pytest.approx(list(DEMAND[node]), rel=RTOL), u
        assert _mw(step, "gas_node", u) == pytest.approx(FUEL[u], rel=RTOL), u


@pytest.mark.parametrize("level", ["online", "online_ramps"])
def test_each_unit_burns_at_its_full_load_efficiency(tmp_path_factory, level) -> None:
    """The fuel is 200 + 100 + 175 + 87.5 = 562.5 MW, the only cost: 562.5 × 87,600."""
    step, = _run(tmp_path_factory, level, level, capacity={"existing": scalar(1.0)})
    _check_flows(step)
    assert float(step.solution.obj) == pytest.approx(562.5 * COST_PER_MW, rel=RTOL)


def test_every_roll_burns_at_the_full_load_efficiency(tmp_path_factory) -> None:
    """A rolling solve over the two steps twice (horizon = jump = 2 h): the hand values in both rolls."""
    steps = _run(tmp_path_factory, "rolling", "online", capacity={"existing": scalar(1.0)}, n_steps=4,
                 rolling=(2.0, 2.0))
    assert len(steps) == 2
    for step in steps:
        _check_flows(step)


def test_investment_compares_the_full_load_efficiencies(tmp_path_factory) -> None:
    """An investment solve chooses between A and ``C`` (``constant_efficiency`` 4/7, 7/4 MW of gas per MW) for ``ea``.
    Nothing exists; all costs are for one year (lifetime 1, discount rate 0): A and B 5 CUR/kW, C 15 CUR/kW.

    Per MW that runs in both steps A costs 2 × 2 × 87,600 + 5,000 = 355,400 and C 2 × 7/4 × 87,600 + 15,000 = 321,600;
    per MW that runs in t01 only A costs 175,200 + 5,000 = 180,200 and C 153,300 + 15,000 = 168,300.  So C serves all of
    ``ea``: 100 MW, and A is not built.  (At 3/2 MW of gas per MW, the section lost, A would cost 267,800 and 136,400 and
    be built instead.)  B serves ``eb``: 50 MW.

    Objective: fuel (7/4 × 150 + 262.5) × 87,600 = 45,990,000, investment 100 MW × 15,000 + 50 MW × 5,000 = 1,750,000."""
    def built(cost: float) -> dict:
        return {"existing": scalar(0.0), "invest_method": text("invest_no_limit"), "lifetime_technical": scalar(1.0),
                "lifetime_method": text("reinvest_automatic"), "discount_rate": scalar(0.0), "invest_cost": scalar(cost)}

    step, = _run(
        tmp_path_factory, "invest", "online", capacity=built(5.0),
        extra=unit("C", ["gas_node"], ["ea"], {
            **built(15.0), "virtual_unitsize": scalar(100.0), "conversion_method": text("constant_efficiency"),
            "efficiency": scalar(4.0 / 7.0)}),
        extra_solve=[["solve", "s1", p, array(["p2030"], "period")] for p in ("invest_periods", "realized_invest_periods")])
    invested = utf8(step.solution.value("v_invest_p")).sort("p")
    assert dict(zip(invested["p"], invested["value"] * 100.0)) == pytest.approx({"A": 0.0, "B": 50.0, "C": 100.0},
                                                                             rel=RTOL, abs=1e-7)
    assert _mw(step, "gas_node", "ea") == pytest.approx([100.0, 50.0], rel=RTOL)
    assert _mw(step, "gas_node", "B") == pytest.approx(FUEL["B"], rel=RTOL)
    assert float(step.solution.obj) == pytest.approx(45_990_000.0 + 1_750_000.0, rel=RTOL)
