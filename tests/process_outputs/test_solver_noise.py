"""Derived results are exactly 0 within the floors of their operands (``process_outputs._solver_noise``).

The values read from the solution are already snapped (``tests/engine/test_solution_noise.py``).  A difference
``r = Σ c_i · x_i`` of real values is 0 where ``|r| ≤ Σ |c_i| · floor_i``; a parameter operand has floor 0.  The
floors come from the per-family thresholds the solve wrote (``v.noise_floor`` per step, ``v.noise_floor_d`` per
investment period).  Hand cases: threshold of v_flow 4e-7 (tolerance 1e-7, user_bound_scale −3, column factor 2),
unit size 1000 → the floor of a flow 4e-4 MW.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest

from flextool.process_outputs._solver_noise import (
    capacity_floor,
    period_thresholds,
    snap_within,
    snap_within_expr,
    step_thresholds,
)
from tests._support.result_frames import frame, given, labels, table

INDEX = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])


def test_snap_within_scalars_arrays_and_polars() -> None:
    """Net flow 5.0000003 − 5 = 3e-7 with operand floors 2e-7 + 2e-7 = 4e-7 → 0; 5.000001 − 5 = 1e-6 kept; an empty
    cell stays empty; −0.0 becomes 0.0."""
    assert snap_within(5.0000003 - 5.0, 2e-7 + 2e-7)[()] == 0.0
    assert snap_within(5.000001 - 5.0, 4e-7)[()] == pytest.approx(1e-6)
    out = snap_within(np.array([3e-7, 1e-6, np.nan, -0.0]), np.array([4e-7, 4e-7, 4e-7, 0.0]))
    assert out[0] == 0.0 and out[1] == pytest.approx(1e-6) and np.isnan(out[2])
    assert str(float(out[3])) == "0.0"
    polars = pl.DataFrame({"x": [3e-7, 1e-6, None], "f": [4e-7, None, 4e-7]})
    got = polars.select(snap_within_expr(pl.col("x"), pl.col("f")).alias("x"))["x"].to_list()
    assert got[0] == 0.0 and got[1] == pytest.approx(1e-6) and got[2] is None


def _v(step: dict[str, list[float]] | None = None, period: dict[str, list[float]] | None = None):
    """``v`` with the noise thresholds of each family per step of INDEX and per period p1, p2."""
    out = SimpleNamespace()
    out.noise_floor = (pd.DataFrame(step, index=INDEX).rename_axis(columns="variable") if step
                       else pd.DataFrame(index=INDEX))
    out.noise_floor_d = (pd.DataFrame(period, index=pd.Index(["p1", "p2"], name="period"))
                         .rename_axis(columns="variable") if period else pd.DataFrame())
    return out


def test_thresholds_follow_the_realizing_solve_of_each_step() -> None:
    """Two rolls with user_bound_scale −3 and −2: v_flow 4e-7 at t1, 2e-7 at t2; a family without a row is 0."""
    v = given(_v({"v_flow": [4e-7, 2e-7]}, {"v_invest_p": [1e-7, 3e-7]}))
    steps = frame(step_thresholds(v, labels(INDEX), ["v_flow", "v_state"]))
    assert steps["v_flow"].tolist() == [4e-7, 2e-7]
    assert steps["v_state"].tolist() == [0.0, 0.0]
    periods = labels(pd.Index(["p2", "p3"], name="period"))
    assert frame(period_thresholds(v, periods, ["v_invest_p"]))["v_invest_p"].tolist() == [3e-7, 0.0]


def test_capacity_floor_sums_the_decisions_in_service() -> None:
    """Unit u (unit size 100, invested in p1 and p2) has invest thresholds 1e-7 / 3e-7 and divest 0: floor 1e-5 MW
    in p1, (1e-7 + 3e-7) · 100 = 4e-5 MW in p2.  Unit k (no decision) has floor 0."""
    v = _v(period={"v_invest_p": [1e-7, 3e-7]})
    periods = pd.Index(["p1", "p2"], name="period")
    none = pd.DataFrame(index=periods, columns=pd.Index([], name="entity"))
    v.invest = pd.DataFrame({"u": [1.0, 2.0]}, index=periods).rename_axis("entity", axis=1)
    v.divest = v.divest_built = v.extend = none
    capacity = pd.DataFrame({"u": [100.0, 300.0], "k": [50.0, 50.0]}, index=periods).rename_axis("process", axis=1)
    sizes = pd.Series({"u": 100.0, "k": 10.0}).rename_axis("entity")
    floor = frame(capacity_floor(given(v), table(capacity), table(sizes), nodes=labels(pd.Index([], name="node"))))
    assert floor["u"].tolist() == pytest.approx([1e-5, 4e-5])
    assert floor["k"].tolist() == [0.0, 0.0]


def _curtailment(potential, output, flow_floor):
    """unit_curtailment_outputNode_dt_ee of a VRE unit PV at node elec over the two 1-h steps of INDEX."""
    from flextool.process_outputs.out_flows import unit_VRE_curtailment_and_potential
    from tests._support.result_frames import output_frames

    s = SimpleNamespace(process_VRE=pd.Index(["PV"], name="process"),
                        process_sink=pd.MultiIndex.from_tuples([("PV", "elec")], names=["process", "sink"]),
                        dt_realize_dispatch=INDEX)
    columns = pd.MultiIndex.from_tuples([("PV", "PV", "elec")], names=["process", "source", "sink"])
    flow = pd.DataFrame({columns[0]: output}, index=INDEX).set_axis(columns, axis=1)
    floor = pd.DataFrame({columns[0]: flow_floor}, index=INDEX).set_axis(columns, axis=1)
    pot_cols = pd.MultiIndex.from_tuples([("PV", "elec")], names=["process", "node"])
    pot = pd.DataFrame({pot_cols[0]: potential}, index=INDEX).set_axis(pot_cols, axis=1)
    r = SimpleNamespace(flow_dt=flow, flow_floor_dt=floor, potentialVREgen_dt=pot,
                        potentialVREgen_floor_dt=pot * 0.0,
                        entity_all_capacity=pd.DataFrame({"PV": [14571.0]}, index=pd.Index(["p1"], name="period")))
    par = SimpleNamespace(timestep_weight=pd.Series(1.0, index=INDEX), step_duration=pd.Series(1.0, index=INDEX),
                          complete_period_share_of_year=pd.Series({"p1": 2.0 / 8760.0}).rename_axis("period"))
    return output_frames(unit_VRE_curtailment_and_potential, par, s, None, r)


def test_a_real_small_curtailment_of_a_large_plant_is_kept() -> None:
    """Potential 14 571 MW (a fixed capacity: floor 0), flow floor 4e-4 MW.  t1: output 14 570.99 → curtailment
    0.01 MW > 4e-4, kept (the old rule hid ≤ 1e-6 · 14 571 = 0.015 MW).  t2: output 14 571 − 3e-4 → 3e-4 ≤ 4e-4 →
    0, and its share 0."""
    tables = _curtailment([14571.0, 14571.0], [14570.99, 14571.0 - 3e-4], [4e-4, 4e-4])
    curtail = tables["unit_curtailment_outputNode_dt_ee"][("PV", "elec")].tolist()
    assert curtail[0] == pytest.approx(0.01) and curtail[1] == 0.0
    assert tables["unit_curtailment_share_outputNode_dt_ee"][("PV", "elec")].tolist()[1] == 0.0
