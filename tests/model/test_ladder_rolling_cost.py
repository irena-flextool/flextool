"""The ladder commodity cost in the results counts what each roll realized of a period, not the last roll's purchase.

The model of ``tests/model/test_co2_cap_fees._spec`` without the CO2 group: 1 h steps t01-t04 in one period p1 of 4 h,
1 year, demand 1 MW; ``coal_u`` (efficiency 1) buys coal at ``coal_n`` on an annual price ladder: tier ``1`` 10 CUR/MWh
up to 2190 MWh a year (1 MWh in the 4 h of p1), tier ``2`` 20 CUR/MWh without limit; ``clean`` costs 40 CUR/MWh, so
coal runs in every hour.  Every hour weighs 8760 / 4 = 2190.

* Single solve: tier 1 1 MWh, tier 2 3 MWh: 10 + 60 = 70 per 4 h, ``commodity_cost`` 70 · 2190 = 0.1533 M CUR.
* Rolling (jump 1, horizon 2: rolls t01-t02, t02-t03, t03-t04, t04).  A roll may buy from tier 1 up to
  1 MWh · f − the tier 1 MWh realized before it, f = (realized hours + its hours) / 4; it realizes its purchase in
  proportion to the hours it realizes (1 of its 2 h, the last roll 1 of 1):
  R0 f 2/4: tier 1 0.5, tier 2 1.5, realized 0.25 / 0.75.  R1 f 3/4, 0.75 − 0.25 = 0.5: the same, realized 0.25 /
  0.75 (0.5 / 1.5 so far).  R2 f 1, 1 − 0.5 = 0.5: realized 0.25 / 0.75.  R3 f 1, 1 − 0.75 = 0.25: tier 1 0.25, tier 2
  0.75, all realized.  The run bought tier 1 1 MWh and tier 2 3 MWh, the single solve's 0.1533 M CUR.  (Before:
  the last roll's purchase only, 0.25 · 10 + 0.75 · 20 = 17.5, 0.038325 M CUR.)
* Nested: ``up`` (single, all of p1, realizes nothing) contains the rolling ``st``: ``up``'s purchase of the whole
  period is a plan, not realized; the result is the rolling one, 0.1533 M CUR.

The per-entity split (``coal_u`` is the only buyer) equals the system line.

A roll realizes the part of its purchase that its realized steps draw (realized energy / the roll's purchase, every
tier in that proportion).  With uneven demand (``inflow`` per hour):

* 0, 0, 0, 2 MWh.  Single: tier 1 1, tier 2 1: 30 per 4 h, 0.0657 M.  Rolling: R0, R1 buy nothing.  R2 (t03-t04,
  f 1, tier 1 cap 1) buys tier 1 1, tier 2 1; t03 draws nothing: realizes 0.  R3 (t04, cap 1 − 0) buys tier 1 1,
  tier 2 1, all realized: 30, the single solve's 0.0657 M.  (By hours: R2 realized 0.5 / 0.5, R3 cap 0.5 → 0.5 /
  1.5: 3 MWh for 2, 50 per 4 h, 0.1095 M.)  Nested: the rolling one.
* 2, 0, 0, 0 MWh.  Single: 30, 0.0657 M.  Rolling: R0 (f 2/4, cap 0.5) buys tier 1 0.5, tier 2 1.5 and t01 draws all
  of it: 35 per 4 h, 0.07665 M; R1 (cap 0.75 − 0.5) and the later rolls draw nothing.  (By hours: 0.25 / 0.75, 1 MWh
  for 2, 17.5.)  The realized dispatch is the single solve's, the cost is not: the rolling tier cap is paced by the
  hours reached (R0 may use half of tier 1), as the ladder documents.  Nested: the rolling one.

A commodity may have both ladders (one per alternative, or both in one); ``price_method`` selects.  Beside the annual one
above, a cumulative ladder at a tenth of its prices: tier 1 1 CUR/MWh up to 2190 MWh in all (1 MWh of the 4 h, 1 year),
tier 2 2 CUR/MWh.  The single solve's cost is 70 · 2190 with the annual ladder and (1 + 3 · 2) · 2190 = 7 · 2190 =
0.01533 M CUR with the cumulative one.
"""
from __future__ import annotations

import math

import polars as pl
import pytest

from tests.engine import _solve_copy_models as scm
from tests.model.test_co2_cap_fees import _annual_line, _spec

pack, pmap, array = scm.pack, scm.pmap, scm.array
pytestmark = pytest.mark.solver

EXPECTED = 70.0 * 2190.0 / 1e6


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch) -> None:
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _tier(price: float, quantity: float) -> dict:
    return {"type": "map", "index_type": "str", "data": [["price", price], ["quantity", quantity]]}


def _ladder_spec(*, rolling: bool = False, nested: bool = False, demand: tuple | None = None) -> dict:
    """The model above; *demand*: the MWh of each hour t01-t04 (1 each without)."""
    spec = _spec(caps=[("co2_max_period", pack(1.0, "float"))], rolling=rolling, nested=nested)
    spec["entities"] = [e for e in spec["entities"] if not e[0].startswith("group")]
    values = [v for v in spec["parameter_values"] if v[0] != "group"
              and not (v[0] == "commodity" and v[2] in ("price", "co2_content"))]
    ladder = {"index_type": "str", "index_name": "period", "data": [["p1", {
        "type": "map", "index_type": "str", "index_name": "tier",
        "data": [["1", _tier(10.0, 2190.0)], ["2", _tier(20.0, math.inf)]]}]]}
    if demand is not None:
        values = [v for v in values if not (v[0] == "node" and v[2] == "inflow")]
        values.append(["node", "elec", "inflow",
                       pack(pmap([(t, -q) for t, q in zip(scm.STEPS, demand)], index_name="time"), "map"), "init"])
    values += [["commodity", "coal", "price_method", pack("price_ladder_annual", "str"), "init"],
               ["commodity", "coal", "price_ladder_annual", pack(ladder, "map"), "init"]]
    if nested:
        # up plans for st: no CO2 plan to hand down without the group.
        values = [v for v in values if not (v[0] == "solve" and v[2] == "plans_to_lower_solve_periods")]
    spec["parameter_values"] = values
    return spec


def _results(spec: dict, tmp_path):
    from tests.engine._unit_db import write_run_outputs

    steps = scm.run_spec(spec, tmp_path)[1]
    out = tmp_path / "out"
    out.mkdir()
    return steps, write_run_outputs(steps, tmp_path / "w", "base", out)


def _unit_commodity_cost(pq) -> list[float]:
    frame = pl.read_parquet(pq / "cost_unit_annualized_d_ec.parquet").filter(pl.col("unit") == "coal_u")
    (col,) = [c for c in frame.columns if "'commodity_cost'" in c]
    return frame[col].to_list()


@pytest.mark.parametrize("shape", ["single", "rolling", "nested"])
def test_ladder_commodity_cost_counts_every_roll(tmp_path, shape):
    steps, pq = _results(_ladder_spec(rolling=shape == "rolling", nested=shape == "nested"), tmp_path)
    assert len(steps) == {"single": 1, "rolling": 4, "nested": 5}[shape]
    assert _annual_line(pq, "commodity_cost") == pytest.approx([EXPECTED], rel=1e-9)
    assert _unit_commodity_cost(pq) == pytest.approx([EXPECTED], rel=1e-9)


UNEVEN = {
    ((0.0, 0.0, 0.0, 2.0), "single"): 30.0, ((0.0, 0.0, 0.0, 2.0), "rolling"): 30.0,
    ((0.0, 0.0, 0.0, 2.0), "nested"): 30.0,
    ((2.0, 0.0, 0.0, 0.0), "single"): 30.0, ((2.0, 0.0, 0.0, 0.0), "rolling"): 35.0,
    ((2.0, 0.0, 0.0, 0.0), "nested"): 35.0,
}


@pytest.mark.parametrize("demand, shape", list(UNEVEN))
def test_ladder_purchase_realized_by_energy(tmp_path, demand, shape):
    """A roll's realized ladder purchase is the part its realized steps draw (module docstring)."""
    _steps, pq = _results(_ladder_spec(rolling=shape == "rolling", nested=shape == "nested", demand=demand), tmp_path)
    expected = UNEVEN[demand, shape] * 2190.0 / 1e6
    assert _annual_line(pq, "commodity_cost") == pytest.approx([expected], rel=1e-9)
    assert _unit_commodity_cost(pq) == pytest.approx([expected], rel=1e-9)


@pytest.mark.parametrize("method, per_4h", [("price_ladder_annual", 70.0), ("price_ladder_cumulative", 7.0)])
def test_the_cost_is_that_of_the_ladder_that_price_method_selects(tmp_path, method, per_4h):
    """The commodity has both ladders (module docstring)."""
    spec = _ladder_spec()
    cumulative = pmap([("1", _tier(1.0, 2190.0)), ("2", _tier(2.0, math.inf))], index_name="tier")
    spec["parameter_values"] = [v for v in spec["parameter_values"] if v[2] != "price_method"] + [
        ["commodity", "coal", "price_method", pack(method, "str"), "init"],
        ["commodity", "coal", "price_ladder_cumulative", pack(cumulative, "map"), "init"]]
    _steps, pq = _results(spec, tmp_path)
    expected = per_4h * 2190.0 / 1e6
    assert _annual_line(pq, "commodity_cost") == pytest.approx([expected], rel=1e-9)
    assert _unit_commodity_cost(pq) == pytest.approx([expected], rel=1e-9)
