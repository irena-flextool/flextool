"""A commodity at two nodes, and several commodities at one node: the results price every flow with every commodity of its
node, as the objective does.

Four systems side by side on ``tests.json`` init / west / coal, 48 h that stand for a year, every hour alike.  A plant's
efficiency is 0.5 except coal_plant's 0.4.  By hand, per hour:

1. *A commodity at two nodes.*  ``coal`` (20 CUR/MWh) at ``coal_market`` and at ``harbour``.  west needs 600 MW: ``plant_b``
   (400 MW, from harbour) is the cheaper one and burns 800 MW, 16 000 CUR; ``coal_plant`` 200 MW burns 500 MW, 10 000 CUR.
2. *Two commodities at one node.*  ``pit`` has ``fuel`` (10 CUR/MWh, 0.3 t/MWh) and ``levy`` (3 CUR/MWh, 0.1 t/MWh).
   ``plant_pit`` gives 100 MW from 200 MW: 200 · (10 + 3) = 2600 CUR.  ``seller`` brings its 50 MW to pit: 50 · 13 = 650 CUR
   of sales.  CO2 costs 5 CUR/t in pit's group: the plant's 200 · 0.4 = 80 t are 400 CUR, the seller's 50 · 0.4 = 20 t a credit
   of 100.
3. *Two ladders and a price at one node.*  ``port`` has ``gas`` (4 CUR/MWh for the first 438 000 MWh of the year, then 8),
   ``toll`` (a ladder of one tier, 1 CUR/MWh) and ``tax`` (2 CUR/MWh).  ``plant_port`` gives 50 MW from 100 MW, 876 000 MWh a
   year, half of it at each price of gas: 100 · (6 + 1 + 2) = 900 CUR.
4. *A ladder at two nodes.*  ``oil`` (a ladder of one tier, 7 CUR/MWh) at ``dock_1`` and ``dock_2``; ``plant_dock_1`` gives 10 MW
   from 20, ``plant_dock_2`` 30 MW from 60: 140 and 420 CUR.

Before, writing the results of 1 and of 2 stopped with a length mismatch: a table took one column per commodity, or one per
flow.
"""
from __future__ import annotations

import ast

import pandas as pd
import pytest

from tests.db_utils import b64
from tests.engine._unit_db import PLANT_CHAIN, RunCache, write_run_outputs

pytestmark = pytest.mark.solver

_RUNS = RunCache()
YEAR = 8760.0


def _ladder(*tiers: tuple[float, float]) -> list:
    """A price ladder per year: ``(price, MWh)`` of each tier."""
    return b64({"index_type": "str", "index_name": "period", "data": [["p2020", {
        "type": "map", "index_type": "str", "index_name": "tier", "data": [
            [str(i), {"type": "map", "index_type": "str", "data": [["price", price], ["quantity", mwh]]}]
            for i, (price, mwh) in enumerate(tiers, 1)]}]]}, "map")


_NO_END = float("inf")
#: commodity -> (its nodes, its values).
COMMODITIES = {
    "coal": (["harbour"], {}),
    "fuel": (["pit"], {"price": 10.0, "co2_content": 0.3}), "levy": (["pit"], {"price": 3.0, "co2_content": 0.1}),
    "gas": (["port"], {"price_method": "price_ladder_annual", "price_ladder_annual": _ladder((4.0, 438_000.0), (8.0, _NO_END))}),
    "toll": (["port"], {"price_method": "price_ladder_annual", "price_ladder_annual": _ladder((1.0, _NO_END))}),
    "tax": (["port"], {"price": 2.0}),
    "oil": (["dock_1", "dock_2"], {"price_method": "price_ladder_annual", "price_ladder_annual": _ladder((7.0, _NO_END))}),
}
#: plant -> (the node it takes from, the node it gives to, MW).
PLANTS = {"plant_b": ("harbour", "west", 400.0), "plant_pit": ("pit", "town_pit", 100.0), "plant_port": ("port", "town_port", 50.0),
          "plant_dock_1": ("dock_1", "town_dock_1", 10.0), "plant_dock_2": ("dock_2", "town_dock_2", 30.0)}
#: CUR per hour of each unit, by cost line.
COSTS = {
    "coal_plant": {"commodity_cost": 10_000.0}, "plant_b": {"commodity_cost": 16_000.0},
    "plant_pit": {"commodity_cost": 2_600.0, "co2": 400.0}, "seller": {"commodity_sales": -650.0, "co2": -100.0},
    "plant_port": {"commodity_cost": 900.0},
    "plant_dock_1": {"commodity_cost": 140.0}, "plant_dock_2": {"commodity_cost": 420.0},
}
LINES = ("commodity_cost", "commodity_sales", "co2")


@pytest.fixture(scope="module")
def solved(tmp_path_factory) -> tuple:
    """``(the step, the folder of its parquet results)``."""
    entities = [["unit", "seller", None], ["unit__outputNode", ["seller", "pit"], None], ["group", "pit_co2", None],
                ["group__node", ["pit_co2", "pit"], None]]
    values = [["node", "west", "inflow", b64(-600.0)], ["unit", "seller", "existing", b64(50.0)],
              ["unit", "seller", "conversion_method", b64("none")], ["group", "pit_co2", "co2_method", b64("price")],
              ["group", "pit_co2", "co2_price", b64(5.0)]]
    for commodity, (nodes, params) in COMMODITIES.items():
        entities += [["commodity", commodity, None]] if commodity != "coal" else []
        values += [["commodity", commodity, name, v if isinstance(v, list) else b64(v)] for name, v in params.items()]
        entities += [["commodity__node", [commodity, node], None] for node in nodes]
    for source in dict.fromkeys(source for source, _sink, _mw in PLANTS.values()):
        entities.append(["node", source, None])
        values.append(["node", source, "node_type", b64("commodity")])
    for plant, (source, sink, mw) in PLANTS.items():
        entities += [["unit", plant, None], ["unit__inputNode", [plant, source], None], ["unit__outputNode", [plant, sink], None]]
        values += [["unit", plant, "existing", b64(mw)], ["unit", plant, "efficiency", b64(0.5)]]
        if sink != "west":
            entities.append(["node", sink, None])
            values += [["node", sink, "node_type", b64("balance")], ["node", sink, "inflow", b64(-mw)]]
    steps, folder, scenario = _RUNS.get(tmp_path_factory, alt="commodity_nodes", base_chain=PLANT_CHAIN, results=True,
                                        entities=entities, values=values)
    (step,) = steps.values()
    return step, write_run_outputs(steps, folder, scenario, tmp_path_factory.mktemp("commodity_nodes_out"))


def _table(results, name: str) -> dict[str, dict]:
    """``{row: {column: value}}`` of a result table whose columns are named by the scenario and more: a row by its unit, step or
    period, a column by the rest of its name."""
    table = pd.read_parquet(results / f"{name}.parquet")
    key = next(k for k in ("unit", "time", "period") if k in table.columns)
    columns = {c: ast.literal_eval(c)[1:] for c in table.columns if c.startswith("(")}
    return {row[key]: {name[0] if len(name) == 1 else name: row[c] for c, name in columns.items()} for _i, row in table.iterrows()}


def test_every_step_costs_what_the_objective_has(solved) -> None:
    step, results = solved
    total = {line: sum(costs.get(line, 0.0) for costs in COSTS.values()) for line in LINES}
    assert total == {"commodity_cost": 30_060.0, "commodity_sales": -650.0, "co2": 300.0}
    steps = _table(results, "costs_dt_p")
    assert len(steps) == 48
    for t, lines in steps.items():
        assert {line: value for line, value in lines.items() if line in LINES or value} == pytest.approx(total, rel=1e-9), t
    assert step.solution.obj == pytest.approx(29_710.0 * YEAR, rel=1e-9)


def test_the_cost_of_each_unit(solved) -> None:
    """M CUR a year: the units' costs add up to the objective too."""
    units = _table(solved[1], "cost_unit_annualized_d_ec")
    assert {unit: {line: value for line, value in lines.items() if value} for unit, lines in units.items()} == {
        unit: pytest.approx({line: cur * YEAR / 1e6 for line, cur in costs.items()}, rel=1e-9) for unit, costs in COSTS.items()}


def test_the_emissions_of_each_commodity(solved) -> None:
    """Tonnes a year.  coal has 0.34 t/MWh in the fixture and is in no group: it emits and costs nothing."""
    (year,) = _table(solved[1], "process_co2_d_eee").values()
    assert year == pytest.approx({key: tonnes * YEAR for key, tonnes in {
        ("unit", "coal_plant", "coal", "coal_market"): 500.0 * 0.34, ("unit", "plant_b", "coal", "harbour"): 800.0 * 0.34,
        ("unit", "plant_pit", "fuel", "pit"): 60.0, ("unit", "plant_pit", "levy", "pit"): 20.0,
        ("unit", "seller", "fuel", "pit"): -15.0, ("unit", "seller", "levy", "pit"): -5.0}.items()}, rel=1e-9)
