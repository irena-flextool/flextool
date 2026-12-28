"""A scenario the engine cannot build for want of a balance node stops at load with a message that says what is
missing, as a configuration error (the run entry prints it without a traceback).

Hand-derived from ``tests/fixtures/tests.json``:
- every ``node`` entity made inactive in the scenario's last alternative: the scenario has no node at all, so the
  message is the one for an empty model: "This scenario has no nodes; add a node with an inflow (see the tutorial,
  Step 1)." (the tutorial's Step 1 adds the first node and its inflow).
- a scenario of only the ``init`` alternative plus one new node ``only_commodity`` with ``node_type = commodity``:
  there is a node, but none has a balance, so the message names ``node_type`` and the alternative ranking.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import BASE_FIXTURE_JSON, PLANT_CHAIN, b64, inactive, make_db

pytestmark = pytest.mark.solver


def _run(tmp_path_factory, url: str, scen: str) -> None:
    from flextool.engine import run_chain_from_db

    run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp(f"{scen}_w"))


def test_a_scenario_without_nodes_is_told_to_add_one(tmp_path_factory):
    nodes = [e[1] for e in json.loads(Path(BASE_FIXTURE_JSON).read_text(encoding="utf-8"))["entities"]
             if e[0] == "node"]
    url, scen = make_db(tmp_path_factory, alt="no_nodes", base_chain=PLANT_CHAIN,
                        values=[inactive("node", n) for n in nodes])
    with pytest.raises(FlexToolConfigError) as err:
        _run(tmp_path_factory, url, scen)
    assert str(err.value) == "This scenario has no nodes; add a node with an inflow (see the tutorial, Step 1)."


def test_a_scenario_whose_nodes_are_all_commodity_names_node_type(tmp_path_factory):
    url, scen = make_db(tmp_path_factory, alt="no_balance_node", base_chain=["init"],
                        entities=[["node", "only_commodity", None]],
                        values=[["node", "only_commodity", "node_type", b64("commodity", "str")]])
    with pytest.raises(FlexToolConfigError) as err:
        _run(tmp_path_factory, url, scen)
    assert str(err.value).startswith("No node has an energy balance: every node resolved to node_type = 'commodity'")
