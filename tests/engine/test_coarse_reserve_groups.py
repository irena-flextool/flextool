"""Coarse units that hold reserve for two groups, one with the *large_failure* method beside its time series.

The rows of a group with n-1 rows count its reserve once, as the group's total ``v_reserve_total``; the rows of a group
without them sum the units' reserve.  With coarse units (one reserve per coarse step) and at least 100 (unit, hour) pairs,
the sum stood in the rows of both groups: the first group counted its reserve twice.

Hand-built model on ``tests.json`` (2 days of 1-h steps; ``test_coarse_online_reserves``): coal_market feeds the units g1, g2
and g3 of 20 MW each (efficiency 1) at node hd, which is coarse (one step per day), so 3 · 48 = 144 pairs.  hd takes 45 MW on
day 1 and nothing on day 2.  The groups ``series`` and ``failure`` both hold hd and ask for upward reserve r_up of all three
units: ``series`` 10 MW by time series, ``failure`` 30 MW by time series and 1 % of the flow of g1 by large failure.  Not serving hd costs
10 000 per MWh, a missing MW of reserve 1000 per hour.
By hand, day 1: the units use 45 of their 60 MW, so they hold 15 MW.  ``series`` has its 10 MW; ``failure`` lacks
30 − 15 = 15 MW in every hour.  (Counted twice, 15 + 15 = 30 MW would leave nothing short.)  Day 2: the units are
free, 60 MW can be held and nothing is short.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._lp_rows import row_terms
from tests.engine._unit_db import b64, build, make_db, run, utf8

pytestmark = pytest.mark.solver

UNITS = ("g1", "g2", "g3")
HOURS = [f"t{h:04d}" for h in range(1, 49)]
METHODS = {"series": ("timeseries_only", 10.0), "failure": ("timeseries_and_large_failure", 30.0)}


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    demand = b64({"index_type": "str", "index_name": "time", "data": [[t, -45.0 if t <= "t0024" else 0.0] for t in HOURS]}, "map")
    entities = [["node", "hd", None], ["group", "daily", None], ["group__node", ["daily", "hd"], None],
                ["upDown", "up", None], ["reserve", "r_up", None]]
    values = [["group", "daily", "new_stepduration", b64(24.0)], ["node", "hd", "node_type", b64("balance")],
              ["node", "hd", "inflow", demand], ["node", "hd", "penalty_up", b64(10000.0)],
              ["node", "hd", "penalty_down", b64(1000.0)]]
    for u in UNITS:
        link = ["r_up", "up", u, "hd"]
        entities += [["unit", u, None], ["unit__inputNode", [u, "coal_market"], None], ["unit__outputNode", [u, "hd"], None],
                     ["reserve__upDown__unit__node", link, None]]
        values += [["unit", u, "conversion_method", b64("constant_efficiency")], ["unit", u, "efficiency", b64(1.0)],
                   ["unit", u, "existing", b64(20.0)], ["reserve__upDown__unit__node", link, "max_share", b64(1.0)],
                   ["reserve__upDown__unit__node", link, "reliability", b64(1.0)]]
    values.append(["reserve__upDown__unit__node", ["r_up", "up", "g1", "hd"], "large_failure_ratio", b64(0.01)])
    for group, (method, reservation) in METHODS.items():
        key = ["r_up", "up", group]
        entities += [["group", group, None], ["group__node", [group, "hd"], None], ["reserve__upDown__group", key, None]]
        values += [["reserve__upDown__group", key, "reserve_method", b64(method)],
                   ["reserve__upDown__group", key, "reservation", b64(reservation)],
                   ["reserve__upDown__group", key, "penalty_reserve", b64(1000.0)]]
    url, scenario = make_db(tmp_path_factory, alt="coarse_two_groups_n1", values=values, base_chain=["init", "coal"],
                            entities=entities)
    return list(run(tmp_path_factory, url, scenario).values())[-1]


def test_the_reserve_of_a_group_with_large_failure_counts_once(step) -> None:
    from flextool.engine.model._reserve import reserve_shortfall_scale

    keys = ["r", "ud", "g", "d", "t"]
    scale = utf8(reserve_shortfall_scale(step.flex_data).frame).rename({"value": "scale"})
    short = (utf8(step.solution.value("vq_reserve")).join(scale, on=[c for c in keys if c in scale.columns], how="inner")
             .with_columns(mw=pl.col("value") * pl.col("scale")).sort("g", "t"))
    got = {g: short.filter(pl.col("g") == g)["mw"].to_list() for g in METHODS}
    assert got["series"] == pytest.approx([0.0] * 48, abs=1e-6)
    assert got["failure"] == pytest.approx([15.0] * 24 + [0.0] * 24, abs=1e-6)


def test_each_group_has_its_own_reserve_term(step) -> None:
    rows = row_terms(build(step.flex_data), "reserveBalance_timeseries_eq")
    families = {g: {c.split("[")[0] for name, terms in rows.items() if f",{g}," in name for c in terms} for g in METHODS}
    assert families == {"series": {"v_reserve", "vq_reserve"}, "failure": {"v_reserve_total", "vq_reserve"}}
