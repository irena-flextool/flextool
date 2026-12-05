"""A unit profile sits on the unit's arcs that touch the profile's node (item 1003).

``coal_plant`` (``tests.json``) is a direct unit, coal_market -> west, with one flow ``v_flow[coal_plant,
coal_market, west]`` measured at its output.  A ``fixed`` ``unit__node__profile`` on its input node acts on that
flow, as if authored on the output node (``reference/units.md``, "A unit with one input and one output").  Before,
the database projection put the input-side row on the arc ``(coal_plant, coal_market, coal_plant)``, which a direct
unit does not have: the profile row had no flow and the solve stopped with "Error: 1".  An indirect unit keeps its
input-side row on ``(unit, node, unit)``.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import b64, make_db, run, utf8

pytestmark = pytest.mark.solver

_CHAIN = ["init", "west", "coal"]


def _profile(unit: str, node: str, value: float = 0.6) -> tuple[list, list]:
    ents = [["profile", "flat", None], ["unit__node__profile", [unit, node, "flat"], None]]
    vals = [["profile", "flat", "profile", b64(value, "float")],
            ["unit__node__profile", [unit, node, "flat"], "profile_method", b64("fixed", "str")]]
    return ents, vals


def _solve(tmp_path_factory, alt: str, unit: str, node: str, extra_ents=(), extra_vals=()):
    ents, vals = _profile(unit, node)
    url, scen = make_db(tmp_path_factory, alt=alt, values=vals + list(extra_vals), base_chain=_CHAIN,
                        entities=ents + list(extra_ents))
    return list(run(tmp_path_factory, url, scen).values())[-1]


def _flows(step, unit: str) -> dict[tuple[str, str], tuple[float, float]]:
    fl = utf8(step.solution.value("v_flow")).filter(pl.col("p") == unit)
    return {(s, k): (lo, hi) for _p, s, k, lo, hi in
            fl.group_by("p", "source", "sink").agg(pl.col("value").min(), pl.col("value").max().alias("hi")).rows()}


def test_input_side_profile_of_a_direct_unit_acts_on_its_flow(tmp_path_factory) -> None:
    """Fixed profile 0.6 on coal_plant's input node: its one flow is 0.6 units in every step, the same as with the
    profile on its output node, and the profile row is on the direct arc."""
    step = _solve(tmp_path_factory, "pa_in", "coal_plant", "coal_market")
    fixed = utf8(step.flex_data.process_profile_fixed).select("p", "source", "sink").rows()
    assert fixed == [("coal_plant", "coal_market", "west")]
    assert _flows(step, "coal_plant") == {("coal_market", "west"): (pytest.approx(0.6), pytest.approx(0.6))}
    out = _solve(tmp_path_factory, "pa_out", "coal_plant", "west")
    assert step.solution.obj == pytest.approx(out.solution.obj, rel=1e-9)


def test_input_side_profile_of_an_indirect_unit_stays_on_its_input_arc(tmp_path_factory) -> None:
    """coal_plant with west as a second input (two inputs: indirect, flows (coal_plant, coal_market, coal_plant),
    (coal_plant, west, coal_plant) and (coal_plant, coal_plant, west)): a fixed profile 0.6 on its input
    coal_market is on the input arc, whose flow is 0.6 units in every step."""
    step = _solve(tmp_path_factory, "pa_ind", "coal_plant", "coal_market",
                  extra_ents=[["unit__inputNode", ["coal_plant", "west"], None]])
    fixed = utf8(step.flex_data.process_profile_fixed).select("p", "source", "sink").rows()
    assert fixed == [("coal_plant", "coal_market", "coal_plant")]
    lo, hi = _flows(step, "coal_plant")[("coal_market", "coal_plant")]
    assert lo == pytest.approx(0.6) and hi == pytest.approx(0.6)


def test_output_profile_of_a_direct_unit_is_on_its_direct_arc(tmp_path_factory) -> None:
    """The shape of the user report: a direct unit (coal_plant: coal_market -> west, ``existing`` 100 MW, efficiency
    0.5) with a fixed output profile 0.6.  The row is on the direct arc (coal_plant, coal_market, west), never on
    (coal_plant, coal_plant, west), and the unit gives 0.6 × 100 = 60 MW to west from 60 / 0.5 = 120 MW of fuel in
    every step (the input is the flow times the slope 1 / 0.5 = 2)."""
    step = _solve(tmp_path_factory, "pa_user", "coal_plant", "west",
                  extra_vals=[["unit", "coal_plant", "existing", b64(100.0, "float")],
                              ["unit", "coal_plant", "efficiency", b64(0.5, "float")]])
    fd = step.flex_data
    assert utf8(fd.process_profile_fixed).select("p", "source", "sink").rows() == [("coal_plant", "coal_market", "west")]
    unitsize = utf8(fd.p_unitsize.frame).filter(pl.col("p") == "coal_plant")["value"][0]
    lo, hi = _flows(step, "coal_plant")[("coal_market", "west")]
    assert lo * unitsize == pytest.approx(60.0) and hi * unitsize == pytest.approx(60.0)
    slope = utf8(fd.p_slope.frame).filter(pl.col("p") == "coal_plant")["value"]
    assert slope.min() == pytest.approx(2.0) and slope.max() == pytest.approx(2.0)
    assert hi * unitsize * slope.max() == pytest.approx(120.0)
