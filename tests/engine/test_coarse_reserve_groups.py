"""Coarse units that hold reserve for two groups, one with the *large_failure* method beside its time series.

The rows of a group with n-1 rows count its reserve once, as the group's total ``v_reserve_total``; the rows of a group
without them sum the units' reserve.  With coarse units (one reserve per coarse step) and at least 100 reserve variables (one per
unit, reserve, direction and hour), the sum stood in the rows of both groups: the first group counted its reserve twice.

Hand-built models on ``tests.json`` (2 days of 1-h steps; ``test_coarse_online_reserves``): coal_market feeds the units
(efficiency 1) at node hd, which is coarse (one step per day).  hd takes 45 MW on day 1 and nothing on day 2.  The group
``failure`` holds hd and asks for 30 MW of upward reserve by time series and for 1 % of the flow of g1 by large
failure.  Not serving a node costs 10 000 per MWh, a missing MW of reserve 1000 per hour.
By hand, day 1: the units at hd have 60 MW and use 45, so they hold 15 MW and ``failure`` lacks 30 − 15 = 15 MW in every
hour.  (Counted twice, 15 + 15 = 30 MW would leave nothing short.)  Day 2: the units are free, 60 MW can be held and nothing
is short.  The other group:

* ``one_direction``: ``series`` at hd, 10 MW by time series: it has them.  Three units of 20 MW: 3 · 48 = 144 variables.
* ``up_and_down``: the same with two units of 30 MW, which also hold 1 MW of downward reserve for the group ``down``: 2 · 48 = 96
  upward and as many downward variables.  On day 1 the units can be lowered by 45 MW; on day 2 they stand still, so ``down``
  lacks its 1 MW.
* ``no_failing_unit``: ``series`` has *large_failure* in its method too, but it holds the hourly node hh, whose one unit g4 (20 MW) has
  no large_failure_ratio: it has no n-1 row.  It asks for 12 MW; hh takes 12 MW in the first 12 hours, which leaves
  8 MW of reserve, 4 MW short, and 4 MW after that, which leaves 16 MW.  4 · 48 = 192 variables.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._lp_rows import row_terms
from tests.engine._unit_db import b64, build, make_db, run, time_map, utf8

pytestmark = pytest.mark.solver

HD_THREE = {"g1": (20.0, "hd"), "g2": (20.0, "hd"), "g3": (20.0, "hd")}
#: units {name: (MW, node)}; groups {name: (direction, method, MW, nodes)}; the MW short per group in the 48 hours
MODELS = {
    "one_direction": (HD_THREE, {"series": ("up", "timeseries_only", 10.0, "hd")}, {"series": [0.0] * 48}),
    "up_and_down": ({"g1": (30.0, "hd"), "g2": (30.0, "hd")},
                    {"series": ("up", "timeseries_only", 10.0, "hd"), "down": ("down", "timeseries_only", 1.0, "hd")},
                    {"series": [0.0] * 48, "down": [0.0] * 24 + [1.0] * 24}),
    "no_failing_unit": ({**HD_THREE, "g4": (20.0, "hh")}, {"series": ("up", "timeseries_and_large_failure", 12.0, "hh")},
                        {"series": [4.0] * 12 + [0.0] * 36}),
}
FAILURE = ("up", "timeseries_and_large_failure", 30.0, "hd")
DEMAND = {"hd": time_map({f"t{h:04d}": -45.0 for h in range(1, 25)}, 0.0),
          "hh": time_map({f"t{h:04d}": -12.0 for h in range(1, 13)}, -4.0)}


@pytest.fixture(scope="module", params=list(MODELS))
def model(request, tmp_path_factory):
    """``(solved step, MW short per group and hour by hand)`` of a model."""
    units, others, short = MODELS[request.param]
    groups = {**others, "failure": FAILURE}
    entities = [["group", "daily", None], ["group__node", ["daily", "hd"], None], ["reserve", "primary", None]]
    entities += [["upDown", ud, None] for ud in sorted({g[0] for g in groups.values()})]
    values = [["group", "daily", "new_stepduration", b64(24.0)]]
    for node in sorted({n for _mw, n in units.values()}):
        entities.append(["node", node, None])
        values += [["node", node, "node_type", b64("balance")], ["node", node, "inflow", DEMAND[node]],
                   ["node", node, "penalty_up", b64(10000.0)], ["node", node, "penalty_down", b64(1000.0)]]
    for unit, (mw, node) in units.items():
        entities += [["unit", unit, None], ["unit__inputNode", [unit, "coal_market"], None],
                     ["unit__outputNode", [unit, node], None]]
        values += [["unit", unit, "conversion_method", b64("constant_efficiency")], ["unit", unit, "efficiency", b64(1.0)],
                   ["unit", unit, "existing", b64(mw)]]
        for ud in sorted({g[0] for g in groups.values()}):
            link = ["primary", ud, unit, node]
            entities.append(["reserve__upDown__unit__node", link, None])
            values += [["reserve__upDown__unit__node", link, "max_share", b64(1.0)],
                       ["reserve__upDown__unit__node", link, "reliability", b64(1.0)]]
    values.append(["reserve__upDown__unit__node", ["primary", "up", "g1", "hd"], "large_failure_ratio", b64(0.01)])
    for group, (ud, method, reservation, node) in groups.items():
        key = ["primary", ud, group]
        entities += [["group", group, None], ["group__node", [group, node], None], ["reserve__upDown__group", key, None]]
        values += [["reserve__upDown__group", key, "reserve_method", b64(method)],
                   ["reserve__upDown__group", key, "reservation", b64(reservation)],
                   ["reserve__upDown__group", key, "penalty_reserve", b64(1000.0)]]
    url, scenario = make_db(tmp_path_factory, alt=f"coarse_groups_{request.param}", values=values,
                            base_chain=["init", "coal"], entities=entities)
    return list(run(tmp_path_factory, url, scenario).values())[-1], {**short, "failure": [15.0] * 24 + [0.0] * 24}


def test_the_reserve_of_a_group_with_large_failure_counts_once(model) -> None:
    from flextool.engine.model._reserve import reserve_shortfall_scale

    step, expected = model
    keys = ["r", "ud", "g", "d", "t"]
    scale = utf8(reserve_shortfall_scale(step.flex_data).frame).rename({"value": "scale"})
    short = (utf8(step.solution.value("vq_reserve")).join(scale, on=[c for c in keys if c in scale.columns], how="inner")
             .with_columns(mw=pl.col("value") * pl.col("scale")).sort("g", "t"))
    got = {g: short.filter(pl.col("g") == g)["mw"].to_list() for g in expected}
    assert got == {g: pytest.approx(mw, abs=1e-6) for g, mw in expected.items()}


def test_each_group_has_its_own_reserve_term(model) -> None:
    step, expected = model
    rows = row_terms(build(step.flex_data), "reserveBalance_timeseries_eq")
    families = {g: {c.split("[")[0] for name, terms in rows.items() if f",{g}," in name for c in terms} for g in expected}
    assert families == {g: {"v_reserve_total" if g == "failure" else "v_reserve", "vq_reserve"} for g in expected}
