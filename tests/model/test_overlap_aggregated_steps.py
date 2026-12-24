"""Two solves that realize the same hours of a period with differently aggregated steps count those hours once.

The model of ``tests/model/test_co2_cap_fees._spec``: 1 h steps t01-t04 in one period p1 of 4 h, 1 year, demand 1 MW,
``coal_u`` burns coal (10 CUR/MWh, 1 t/MWh), ``clean`` costs 40 CUR/MWh.  ``co2g`` has ``co2_max_period`` 2190 t/a
(1 t over the 4 h) with ``fee_above_co2_max_period`` 20: coal with the fee (30) is cheaper than clean (40), so coal
runs in every hour and every tonne above the allowance pays 20.

The chain ``s1`` → ``s2``: ``s1`` realizes all of p1 in hourly steps; ``s2`` realizes t03-t04 as one 2 h step
(``new_stepduration`` 2, step name t03).  The later solve keeps the hours both realize, so s1 realizes t01-t02 and
s2 t03-t04: p1 is split between them and is 4 h long (item 1071).  By step name only t03 was s2's, so s1 kept t04
as well: p1 was 5 h long and t04 counted twice in the running totals (item 1072).

By hand (every hour weighs 8760 / 4 = 2190, the objective / 2190 is the cost of the 4 h in CUR):

* ``s1``: sees all 4 h, allowed 1 t; coal 4 t, 3 t over: 4 · 10 + 3 · 20 = 100.  It realizes t01-t02: 2 t, 2 h.
* ``s2``: the realized hours 2 + its own 2 reach the period (f = 4 / 4), allowed 1 − 2 = −1 t; coal 2 t in its 2 h
  step, 3 t over the allowance: 2 · 10 + 3 · 20 = 80 (clean: 2 · 40 + the realized 1 t over, 20 = 100).
* Carried to s2: 2 t of CO2 (represented 2 · 2190 = 4380).  Settled: 4 t against 1 t, 3 t over, 60 CUR.
* Results over the 4 h: commodity 4 MWh · 10 · 2190 = 0.0876 M CUR, CO2 fee 60 · 2190 = 0.1314 M CUR.

The rolling variant: ``s1`` rolls (jump 1 h, horizon 2 h, rolls t01-t02, t02-t03, t03-t04, t04), realizing t01, t02,
t03, t04 in turn; s2 takes t03-t04, so the rolls at t03 and t04 realize nothing of p1 and the running total s2 reads is
the 2 t of t01-t02, as above.

A later solve that covers a part of an earlier solve's step is refused before anything solves.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess import _provider_keys as K
from tests._support.provider import record_totals
from tests.engine import _solve_copy_models as scm
from tests.model.test_co2_cap_fees import FACTOR, _annual_line, _coal, _costs, _report, _spec, scalar

pack, pmap, array = scm.pack, scm.pmap, scm.array
pytestmark = pytest.mark.solver

CAPS = [("co2_max_period", scalar(2190.0)), ("fee_above_co2_max_period", scalar(20.0))]


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch) -> None:
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _chain(spec: dict, *, s1_rolling: bool = False, s2_start: str = "t03", s2_hours: float = 2.0,
           s1_step: "float | None" = None) -> dict:
    """*spec* as the chain ``s1`` (all of p1, hourly; *s1_rolling*: jump 1, horizon 2) then ``s2`` (p1 from
    *s2_start* for *s2_hours*, one step of that length)."""
    spec["entities"] = [e for e in spec["entities"] if e[0] != "solve"] + [
        ["solve", "s1", None], ["solve", "s2", None], ["timeset", "ts_b", None]]
    values = [v for v in spec["parameter_values"] if v[0] != "solve" and not (v[0] == "model" and v[2] == "solves")]
    values += [["timeset", "ts_b", "timeline", pack("tl", "str"), "init"],
               ["timeset", "ts_b", "timeset_duration", pack(pmap([(s2_start, s2_hours)], index_name="time"), "map"),
                "init"]]
    for solve, timeset in (("s1", "ts"), ("s2", "ts_b")):
        rolling = solve == "s1" and s1_rolling
        values += [["solve", solve, par, val, "init"] for par, val in (
            ("solve_mode", pack("rolling_window" if rolling else "single_solve", "str")),
            ("period_timeset", pack(pmap([("p1", timeset)], index_name="period"), "map")),
            ("realized_periods", array(["p1"])),
            ("years_represented", pack(pmap([("p1", 1.0)], index_name="period"), "map")),
            *((("rolling_solve_jump", scalar(1.0)), ("rolling_solve_horizon", scalar(2.0))) if rolling else ()),
            *((("new_stepduration", scalar(s2_hours)),) if solve == "s2" else ()),
            *((("new_stepduration", scalar(s1_step)),) if solve == "s1" and s1_step is not None else ()))]
    values.append(["model", "flextool", "solves", array(["s1", "s2"]), "init"])
    spec["parameter_values"] = values
    return spec


def _realized(step) -> list[str]:
    frame = step.flex_data.realized_dispatch
    return sorted(frame[frame.columns[1]].cast(pl.Utf8).to_list())


def test_later_coarse_step_takes_the_hours_it_covers(tmp_path, monkeypatch):
    from tests.engine._unit_db import write_run_outputs

    totals = record_totals(monkeypatch)
    steps = scm.run_spec(_chain(_spec(caps=CAPS)), tmp_path)[1]
    assert list(steps) == ["s1", "s2"]
    s1, s2 = steps.values()
    assert _realized(s1) == ["t01", "t02"]
    assert _realized(s2) == ["t03"]
    assert _costs(steps.values()) == pytest.approx([100.0, 80.0], rel=1e-9)
    assert _coal(s2) == pytest.approx([1.0], abs=1e-9)   # one 2 h step at 1 MW
    carried = totals["s1"][K.HANDOFF_CUMULATIVE_CO2].select("period", "value", "represented").rows()
    assert carried == [("p1", pytest.approx(2.0, abs=1e-9), pytest.approx(2.0 * FACTOR, rel=1e-9))]
    settled = _report(tmp_path).filter(pl.col("family") == "CO2 period cap")
    assert settled["deviation"].to_list() == pytest.approx([3.0], abs=1e-9)
    assert settled["cost"].to_list() == pytest.approx([60.0], abs=1e-7)
    out = tmp_path / "out"
    out.mkdir()
    pq = write_run_outputs(steps, tmp_path / "w", "base", out)
    assert _annual_line(pq, "commodity_cost") == pytest.approx([0.0876], rel=1e-9)
    assert _annual_line(pq, "CO2 fee") == pytest.approx([0.1314], rel=1e-9)


def test_rolling_earlier_solve_loses_the_rolls_the_later_covers(tmp_path, monkeypatch):
    totals = record_totals(monkeypatch)
    steps = scm.run_spec(_chain(_spec(caps=CAPS), s1_rolling=True), tmp_path)[1]
    names = list(steps)
    assert names[-1] == "s2" and len(names) == 5
    realized = {name: _realized(step) for name, step in steps.items() if step.flex_data.realized_dispatch is not None
                and step.flex_data.realized_dispatch.height}
    assert realized == {names[0]: ["t01"], names[1]: ["t02"], "s2": ["t03"]}
    carried = totals[names[3]][K.HANDOFF_CUMULATIVE_CO2].select("period", "value").rows()
    assert carried == [("p1", pytest.approx(2.0, abs=1e-9))]
    assert _costs([steps["s2"]]) == pytest.approx([80.0], rel=1e-9)


def test_a_later_solve_that_covers_part_of_a_step_is_refused(tmp_path):
    """s1 in 2 h steps (t01, t03), s2 realizes t02 alone (1 h): s2 covers half of s1's t01."""
    spec = _chain(_spec(caps=CAPS), s2_start="t02", s2_hours=1.0, s1_step=2.0)
    with pytest.raises(FlexToolConfigError, match=r"step 't01' \(2(\.0)? h\) of period 'p1' in solve 's1' is "
                                                  r"realized in part by 's2'"):
        scm.run_spec(spec, tmp_path)


def test_nested_lower_coarse_solve_takes_the_upper_hours(tmp_path, monkeypatch):
    """``s1`` (hourly, all of p1) contains ``s2`` (all of p1 in 2 h steps t01, t03); both realize p1.  The lower
    solve runs after the upper one and keeps the 4 h; by step name s1 kept t02 and t04.  CO2 by hand as above: s1
    plans coal in every hour; s2 sees nothing realized before it, allowed 1 t, coal 4 t: 4 · 10 + 3 · 20 = 100.  The
    running total after the run: 4 t, all from s2."""
    spec = _chain(_spec(caps=CAPS), s2_start="t01", s2_hours=4.0)
    values = [v for v in spec["parameter_values"] if not (v[0] == "solve" and v[1] == "s2" and v[2] in (
        "new_stepduration", "period_timeset"))]
    values += [["solve", "s2", "new_stepduration", scalar(2.0), "init"],
               ["solve", "s2", "period_timeset", pack(pmap([("p1", "ts_b")], index_name="period"), "map"), "init"],
               ["solve", "s1", "contains_solves", array(["s2"]), "init"]]
    values = [v for v in values if not (v[0] == "model" and v[2] == "solves")]
    values.append(["model", "flextool", "solves", array(["s1"]), "init"])
    spec["parameter_values"] = values
    totals = record_totals(monkeypatch)
    steps = scm.run_spec(spec, tmp_path)[1]
    realized = {name: _realized(step) for name, step in steps.items() if step.flex_data.realized_dispatch is not None
                and step.flex_data.realized_dispatch.height}
    assert realized == {"s2_p1": ["t01", "t03"]}   # the nested solve renamed for its period
    assert _costs([steps["s2_p1"]]) == pytest.approx([100.0], rel=1e-9)
    total = totals["s2_p1"][K.HANDOFF_CUMULATIVE_CO2].select("period", "value").rows()
    assert total == [("p1", pytest.approx(4.0, abs=1e-9))]
