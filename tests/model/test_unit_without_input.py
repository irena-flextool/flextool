"""A unit without an input and with several outputs: wind or solar whose power goes to more than one node.  Nothing is converted, so its outputs
are limited by its capacity only.

Hand values, per hour.  W (50 MW, no cost) feeds A (demand 40) and B (30); gA at A costs 20 CUR/MWh and gB at B 50.  W replaces gB first: 30 MW at
B and the other 20 MW at A, gA gives 20.  A unit with an input beside it (C burns coal at 1 CUR/MWh for a demand of 10 at Z) changes nothing."""
from __future__ import annotations

import pytest

from tests.engine._unit_db import RunCache
from tests.model._split_units import Model, flows

pytestmark = pytest.mark.solver

_RUNS = RunCache()


def _model(**wind) -> Model:
    model = Model({"A": 40.0, "B": 30.0}).unit("W", 50.0, {"A": {}, "B": {}}, **wind)
    return model.unit("gA", 100.0, {"A": {"other_operational_cost": 20.0}}).unit("gB", 100.0, {"B": {"other_operational_cost": 50.0}})


def _assert_runs(step) -> None:
    assert flows(step, "W") == {"A": pytest.approx([20.0] * 2), "B": pytest.approx([30.0] * 2)}
    assert flows(step, "gA") == {"A": pytest.approx([20.0] * 2)}
    assert flows(step, "gB") == {"B": pytest.approx([0.0] * 2)}


def test_no_unit_has_an_input(tmp_path_factory):
    _assert_runs(_model().solve(_RUNS, tmp_path_factory, "alone"))


def test_beside_a_unit_with_an_input(tmp_path_factory):
    model = _model().fuel("coal", 1.0).add("node", "heat", node_type="balance", penalty_up=10000.0, penalty_down=10000.0)
    model.add("node", "Z", node_type="balance", penalty_up=10000.0, penalty_down=10000.0, inflow=-10.0)
    model.unit("C", 100.0, {"Z": {}, "heat": {}}, {"coal": {}}, efficiency=0.5)
    step = model.solve(_RUNS, tmp_path_factory, "beside")
    _assert_runs(step)
    # The unit with an input still burns what it needs: 10 MW at an efficiency of 0.5.
    assert flows(step, "C") == {"Z": pytest.approx([10.0] * 2), "heat": pytest.approx([0.0] * 2), "coal": pytest.approx([20.0] * 2)}


def test_with_online_variables(tmp_path_factory):
    step = _model(startup_method="linear", startup_cost=0.0, min_load=0.5).solve(_RUNS, tmp_path_factory, "online")
    _assert_runs(step)
