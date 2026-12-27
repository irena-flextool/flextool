"""A commodity at two nodes: the results price what is taken at either.

``tests.json`` init / west / coal and a second node ``harbour`` of the commodity ``coal`` (20 CUR/MWh).  west needs 600 MW in
each of the 48 h: ``coal_plant`` (500 MW, efficiency 0.4, from ``coal_market``) and ``plant_b`` (400 MW, efficiency 0.5, from
``harbour``, so cheaper).  By hand: plant_b 400 MW burns 800 MW, 16 000 CUR per hour; coal_plant 200 MW burns 500 MW, 10 000
CUR.  Before, writing the results stopped with a length mismatch: the price table took one column per commodity.
"""
from __future__ import annotations

import pandas as pd
import pytest

from tests.db_utils import b64
from tests.engine._unit_db import PLANT_CHAIN, RunCache, write_run_outputs

pytestmark = pytest.mark.solver

_RUNS = RunCache()


def test_the_costs_of_a_commodity_at_two_nodes(tmp_path_factory) -> None:
    steps, folder, scenario = _RUNS.get(
        tmp_path_factory, alt="two_nodes", base_chain=PLANT_CHAIN, results=True,
        entities=[["node", "harbour", None], ["commodity__node", ["coal", "harbour"], None], ["unit", "plant_b", None],
                  ["unit__inputNode", ["plant_b", "harbour"], None], ["unit__outputNode", ["plant_b", "west"], None]],
        values=[["node", "harbour", "node_type", b64("commodity")], ["node", "west", "inflow", b64(-600.0)],
                ["unit", "plant_b", "existing", b64(400.0)], ["unit", "plant_b", "efficiency", b64(0.5)]])
    out = write_run_outputs(steps, folder, scenario, tmp_path_factory.mktemp("two_nodes_out"))
    costs = pd.read_parquet(out / "costs_dt_p.parquet")
    (column,) = [c for c in costs.columns if "commodity_cost" in str(c)]
    assert costs[column].to_list() == pytest.approx([26_000.0] * 48, rel=1e-9)
    (step,) = steps.values()
    assert step.solution.obj == pytest.approx(26_000.0 * 8760.0, rel=1e-9)
