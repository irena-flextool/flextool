"""A solve can retire everything that exists, whatever ``cumulative_max_capacity`` says about what may remain.

Hand values, CUR per hour, in the model of ``test_whole_units``: gA at A costs 20 CUR/MWh, gB at B 50, the load is at B, a link A-B in units
of 50 MW.  The objective has the fixed cost of what is retired as a saving, so it is the cost less the fixed cost of all that existed.

**Link**, load 130, a unit costs 1000 per hour in service:

* *integer*, 3 units (150 MW), at most 90 MW: 2 must go: 50 · 20 + 80 · 50 + 1000 = **6000** (all 3: 6500).
* *linear*, 2.6 units (130 MW), at most 25 MW: 105 MW must go: 25 · 20 + 105 · 50 + 500 = **6250**.

**A plant and a storage** of 400 MW and 400 MWh, at most 100: 300 must go.

**Built, then retired**: 3 units, load 230 then 130, at most 200 MW, then 50: one is built (a unit saves 1500), then 3 of the 4 go.
**Extension**: 3 units end with the first period, at most 90 MW: 2 go at once, 5000; the last is kept for 1 CUR/MW per hour,
5000 + 50.  **Two solves**: 4 units, load 230, at most 150 MW, then 50: 1 goes, then 2.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import RunCache, b64, unitsize, utf8
from tests.model._n_1_db import SOLVE, by_index, dc_model
from tests.model.test_whole_units import ENDS, _decided, _model, _per_hour

pytestmark = pytest.mark.solver

_RUNS = RunCache()
#: Building costs a little, so that nothing is retired only to be built again.
KEEP = {"invest_method": "cumulative_limits", "invest_cost": 1.0}


def _solve(tmp_path_factory, alt: str, model: tuple[list, list]) -> dict:
    return _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=model[0], values=model[1])[0]


def _single(tmp_path_factory, alt: str, model: tuple[list, list]):
    (step,) = _solve(tmp_path_factory, alt, model).values()
    return step


@pytest.mark.parametrize("integer, existing, most, retired, cost", [
    (True, 3.0, 90.0, 2.0, 6000.0), (False, 2.6, 25.0, 2.1, 6250.0),
], ids=["integer", "linear"])
def test_a_link_above_its_maximum(tmp_path_factory, integer, existing, most, retired, cost) -> None:
    link = {**KEEP, "existing": existing, "cumulative_max_capacity": most}
    step = _single(tmp_path_factory, "rb_link", _model(link, 130.0, integer=integer))
    assert _decided(step, "v_divest_p") == {"p2020": pytest.approx(retired, abs=1e-6)}
    assert _decided(step) == {"p2020": pytest.approx(0.0, abs=1e-6)}
    assert _per_hour(step) + 1000.0 * existing == pytest.approx(cost, rel=1e-7)


def test_a_plant_above_its_maximum(tmp_path_factory) -> None:
    """gA keeps 100 of its 400 MW: 100 · 20 + 30 · 50 = 3500."""
    ents, vals = dc_model({"link": ("A", "B", {"existing": 1000.0})}, 130.0, method="regular")
    vals += [["unit", "gA", name, b64(value)] for name, value in {
        **KEEP, "cumulative_max_capacity": 100.0, "lifetime_technical": 40.0, "discount_rate": 0.0}.items()]
    vals += [["solve", SOLVE, name, b64({"value_type": "str", "data": ["p2020"]}, "array")]
             for name in ("invest_periods", "realized_invest_periods")]
    step = _single(tmp_path_factory, "rb_plant", (ents, vals))
    gone = utf8(step.solution.value("v_divest_p")).filter(pl.col("p") == "gA")["value"].sum() * unitsize(step, "gA")
    assert gone == pytest.approx(300.0, abs=1e-5)
    flow = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "gA")["value"].max() * unitsize(step, "gA")
    assert flow == pytest.approx(100.0)


def test_a_storage_above_its_maximum(tmp_path_factory) -> None:
    ents, vals = dc_model({"link": ("A", "B", {"existing": 1000.0})}, 130.0, method="regular")
    ents += [["storage", "tank", None], ["storage__node", ["tank", "B"], None]]
    vals += [["storage", "tank", name, b64(value)] for name, value in {
        "invest_method": "cumulative_limits", "invest_cost_energy": 1.0, "storage_method": "round_trip_combined_limit",
        "unit_size_energy": 100.0, "unit_size_flow": 1.0,
        "number_of_existing_storages": 4.0, "cumulative_max_capacity": 100.0, "lifetime_technical": 40.0, "discount_rate": 0.0}.items()]
    vals += [["solve", SOLVE, name, b64({"value_type": "str", "data": ["p2020"]}, "array")]
             for name in ("invest_periods", "realized_invest_periods")]
    step = _single(tmp_path_factory, "rb_tank", (ents, vals))
    size = dict(utf8(step.flex_data.p_state_unitsize.frame).rows())["tank|state"]
    gone = utf8(step.solution.value("v_divest_n")).filter(pl.col("n") == "tank|state")["value"].sum() * size
    assert gone == pytest.approx(300.0, abs=1e-5)


@pytest.mark.parametrize("integer", [True, False], ids=["integer", "linear"])
def test_what_is_built_can_go_beside_what_exists(tmp_path_factory, integer) -> None:
    link = {**KEEP, "existing": 3.0, "cumulative_max_capacity": by_index("period", {"p2020": 200.0, "p2025": 50.0})}
    step = _single(tmp_path_factory, "rb_built", _model(link, 0.0, loads={"p2020": 230.0, "p2025": 130.0}, integer=integer))
    assert _decided(step) == {"p2020": pytest.approx(1.0, abs=1e-6), "p2025": pytest.approx(0.0, abs=1e-6)}
    gone = [_decided(step, family) for family in ("v_divest_p", "v_divest_built_p")]
    assert [sum(g[d] for g in gone) for d in ("p2020", "p2025")] == [pytest.approx(0.0, abs=1e-6), pytest.approx(3.0, abs=1e-6)]


def test_retired_before_the_rest_is_extended(tmp_path_factory) -> None:
    """1 CUR/MW per hour over 5 years is 43.8 CUR/kW; a new one costs 10."""
    link = {**KEEP, **ENDS, "existing": 3.0, "cumulative_max_capacity": 90.0, "invest_cost": 438.0, "life_extension_cost": 43.8,
            "life_extension_years": 5.0}
    step = _single(tmp_path_factory, "rb_ext", _model(link, 0.0, x=0.0, loads={"p2020": 130.0, "p2025": 130.0}))
    assert _decided(step, "v_divest_p") == {"p2020": 2.0}
    assert _decided(step, "v_extend_p") == {"p2025": 1.0}
    assert 2.0 * _per_hour(step, 2) == pytest.approx(5000.0 + 5050.0, rel=1e-7)


def test_the_next_solve_can_retire_what_is_left(tmp_path_factory) -> None:
    link = {**KEEP, "existing": 4.0, "cumulative_max_capacity": by_index("period", {"p2020": 150.0, "p2025": 50.0})}
    steps = _solve(tmp_path_factory, "rb_chain", _model(link, 0.0, loads={"p2020": 230.0, "p2025": 230.0}, solves=("s1", "s2")))
    assert _decided(steps["s1"], "v_divest_p") == {"p2020": 1.0}
    assert _decided(steps["s2"], "v_divest_p") == {"p2025": 2.0}
