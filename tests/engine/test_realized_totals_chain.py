"""The running totals a realization roll reads include what earlier solves of the run realized.

Fixture: ``stochastics.json`` ``rolling_demo`` + ``within_solve`` (three 72 h periods of one hourly timeline,
forecasts high / low / actual made every 24 h), with two solves: ``day0`` dispatches ``period1`` deterministically
on the realized forecast (``actual``), then ``rolling_dispatch`` rolls over ``period2`` and ``period3`` (horizon
48 h, jump 24 h) with ``within_solve``.  ``coal_units`` has a 1 h ``delay``, so ``rolling_dispatch`` gets no
realization rolls (W-0594) but an engine-added realization solve: each roll k is the stochastic solve
``rolling_dispatch_roll_k`` and its realization roll ``rolling_dispatch__realized_dispatch_roll_k``, which solves the
24 h jump only.  A flow group ``gas_out`` holds ``gas_peaker``'s output to ``elec`` with ``max_cumulative_flow``
L = 1e4 MW; a CO2 group ``co2_limit`` holds ``gas_supply`` (gas co2_content 0.2 t/MWh, co2_max_period 1e9 t).

Before: a realization roll took its running totals from its own previous roll, so the first one read none, although
``day0`` had realized ``period1``: its flow-group and CO2 limits did not count ``day0``.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._lp_rows import row_bounds
from tests.engine._unit_db import FLEXTOOL_ROOT, RunCache, b64, build, utf8

FIXTURE = FLEXTOOL_ROOT / "tests" / "fixtures" / "stochastics.json"
LIMIT = 1.0e4
_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _period_map(values: dict) -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [[k, v] for k, v in values.items()]}, "map")


def _array(items: list) -> list:
    return b64({"value_type": "str", "data": items}, "array")


def _day0_branches() -> dict:
    """``day0``'s forecasts of ``period1``: those of ``rolling_dispatch`` (made at t0001, t0025, t0049)."""
    def forecast(realized: str, weight: float) -> dict:
        return {"type": "map", "index_type": "str", "index_name": "analysis_time", "data": [
            [a, {"type": "map", "index_type": "str", "index_name": "realized", "data": [[realized, weight]]}]
            for a in ("t0001", "t0025", "t0049")]}
    return {"index_type": "str", "index_name": "period", "data": [["period1", {
        "type": "map", "index_type": "str",
        "data": [["high", forecast("no", 0.5)], ["low", forecast("no", 0.5)], ["actual", forecast("yes", 0.0)]]}]]}


ENTITIES = [["solve", "day0", None], ["flowGroup", "gas_out", None],
            ["flowGroup__unit__node", ["gas_out", "gas_peaker", "elec"], None],
            ["group", "co2_limit", None], ["group__node", ["co2_limit", "gas_supply"], None]]
VALUES = [["model", "flextool", "solves", _array(["day0", "rolling_dispatch"])],
          ["solve", "day0", "solve_mode", b64("single_solve", "str")],
          ["solve", "day0", "period_timeset", _period_map({"period1": "roll_ts_period1"})],
          ["solve", "day0", "realized_periods", _array(["period1"])],
          ["solve", "day0", "years_represented", _period_map({"period1": 1.0})],
          ["solve", "day0", "stochastic_branches", b64(_day0_branches(), "map")],
          ["solve", "day0", "dispatch_realization_method", b64("deterministic", "str")],
          ["solve", "rolling_dispatch", "period_timeset",
           _period_map({"period2": "roll_ts_period2", "period3": "roll_ts_period3"})],
          ["solve", "rolling_dispatch", "realized_periods", _array(["period2", "period3"])],
          ["unit", "coal_units", "delay", b64(1.0, "float")],
          ["flowGroup", "gas_out", "max_cumulative_flow", b64(LIMIT, "float")],
          ["commodity", "gas", "co2_content", b64(0.2, "float")],
          ["group", "co2_limit", "co2_method", b64("period", "str")],
          ["group", "co2_limit", "co2_max_period", _period_map({p: 1.0e9 for p in ("period1", "period2", "period3")})]]


def _steps(tmp_path_factory) -> dict:
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="totals_chain", values=VALUES, entities=ENTITIES,
                                  base_chain=["rolling_demo", "within_solve"], fixture_json=FIXTURE)
    return steps


def _day0_output(step) -> float:
    """MWh ``gas_peaker`` delivered to ``elec`` in ``day0``'s realized steps: Σ_t v_flow · unitsize (1 h steps,
    timestep_weight 1) — the net flow into ``gas_out``."""
    fd = step.flex_data
    flow = (utf8(step.solution.value("v_flow"))
            .filter((pl.col("p") == "gas_peaker") & (pl.col("sink") == "elec"))
            .join(utf8(fd.realized_dispatch).rename({"period": "d", "step": "t"}), on=["d", "t"])
            .join(utf8(fd.p_unitsize.frame).rename({"value": "us"}), on="p"))
    assert flow.height == 72
    return float((flow["value"] * flow["us"]).sum())


def _day0_tonnes(step) -> float:
    """CO2 of the gas ``gas_peaker`` burnt in ``day0``'s realized steps (gas co2_content 0.2 t/MWh, 1 h steps): its
    fuel is v_flow · unitsize · slope plus the min_load_efficiency section fuel v_online · section · unitsize
    (docs: the fuel of a min_load_efficiency unit), times step_duration."""
    fd = step.flex_data
    us = float(utf8(fd.p_unitsize.frame).filter(pl.col("p") == "gas_peaker")["value"][0])
    realized = utf8(fd.realized_dispatch).rename({"period": "d", "step": "t"})
    sd = utf8(fd.p_step_duration.frame).select("d", "t", sd="value")
    flow = (utf8(step.solution.value("v_flow")).filter((pl.col("p") == "gas_peaker") & (pl.col("source") == "gas_supply"))
            .join(realized, on=["d", "t"])
            .join(utf8(fd.p_slope.frame).filter(pl.col("p") == "gas_peaker").select("d", "t", slope="value"),
                  on=["d", "t"])
            .join(sd, on=["d", "t"]))
    assert flow.height == 72
    fuel = float((flow["value"] * us * flow["slope"] * flow["sd"]).sum())
    online = (utf8(step.solution.value("v_online_linear")).filter(pl.col("p") == "gas_peaker")
              .join(realized, on=["d", "t"])
              .join(utf8(fd.p_section.frame).filter(pl.col("p") == "gas_peaker").select("d", "t", section="value"),
                    on=["d", "t"])
              .join(sd, on=["d", "t"]))
    fuel += float((online["value"] * online["section"] * us * online["sd"]).sum())
    return 0.2 * fuel


def test_first_realization_roll_reads_the_earlier_solves_totals(tmp_path_factory) -> None:
    """The first realization roll reads ``day0``'s ``period1`` history, as its stochastic roll does:
    flow = Σ v_flow·unitsize of ``day0`` (R0), hours = 72 (72 one-hour steps), weight = years_represented /
    period_share = 1 / (72 / 8760) = 121.67; and ``day0``'s CO2 tonnes of ``period1`` (:func:`_day0_tonnes`)."""
    steps = _steps(tmp_path_factory)
    r0 = _day0_output(steps["day0"])
    assert r0 > 0.0
    stoch, real = steps["rolling_dispatch_roll_0"].flex_data, steps["rolling_dispatch__realized_dispatch_roll_0"].flex_data
    for fd in (stoch, real):
        assert fd.flowgroup_realized is not None
        rows = {str(r[1]): r[2:] for r in fd.flowgroup_realized.select("g", "d", "flow", "hours", "weight").rows()}
        assert set(rows) == {"period1"}
        flow, hours, weight = rows["period1"]
        assert flow == pytest.approx(r0, rel=1e-12)
        assert hours == 72.0
        assert weight == pytest.approx(8760.0 / 72.0, rel=1e-12)
        assert fd.p_co2_cum_realized_tonnes is not None
    t0 = _day0_tonnes(steps["day0"])
    assert t0 > 0.0
    for fd in (stoch, real):
        rows = utf8(fd.p_co2_cum_realized_tonnes.frame).rows()
        assert [r[:2] for r in rows] == [("co2_limit", "period1")]
        assert rows[0][2] == pytest.approx(t0, rel=1e-12)


def test_first_realization_roll_limit_counts_the_earlier_solve(tmp_path_factory) -> None:
    """``maxCumulative_flow_solve`` of the first realization roll: L · 24 + L · 72 − R0 (it solves its 24 h jump only;
    every period 72 h with years_represented 1, so every period's weight is r_max and the carry is L·H − R)."""
    steps = _steps(tmp_path_factory)
    r0 = _day0_output(steps["day0"])
    fd = steps["rolling_dispatch__realized_dispatch_roll_0"].flex_data
    rows = {**row_bounds(build(fd), "maxCumulative_flow_solve", "gas_out"),
            **row_bounds(build(fd), "maxCumulative_flow_solve_path", "gas_out,")}
    assert rows, "no maxCumulative_flow_solve row"
    for name, (_lb, ub) in rows.items():
        assert ub == pytest.approx(LIMIT * 24.0 + LIMIT * 72.0 - r0, rel=1e-12), name

