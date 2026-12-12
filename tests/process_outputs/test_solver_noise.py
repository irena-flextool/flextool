"""Results computed as a difference of two model quantities are exactly zero within solver precision.

Rule (``flextool/process_outputs/_solver_noise.py``): ``a − b`` is 0 where ``|a − b| ≤ 1e-6 · max(|a|, |b|)``.
Cases by hand: 14571 − 14570.9999999 = 1e-7 ≤ 1.4571e-2 → 0; 10000 − 9999 = 1 > 1e-2 → 1; 1e-3 − 0.5e-3 = 5e-4 >
1e-9 → kept (relative, so small quantities keep real differences); the negative mirror of the first → 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flextool.process_outputs._solver_noise import clip_flow_residuals, snap_difference


def test_scalar_cases() -> None:
    assert snap_difference(14571.0, 14570.9999999) == 0.0
    assert snap_difference(10000.0, 9999.0) == 1.0
    assert snap_difference(1e-3, 0.5e-3) == pytest.approx(5e-4)
    assert snap_difference(14570.9999999, 14571.0) == 0.0
    assert snap_difference(-10000.0, -9999.0) == -1.0
    assert snap_difference(0.0, 0.0) == 0.0


def test_frames_align_and_keep_empty_cells() -> None:
    a = pd.DataFrame({"PV": [14571.0, 10000.0, np.nan], "Wind": [87.975, 0.0, 5.0]})
    b = pd.DataFrame({"PV": [14570.9999999, 9999.0, 1.0], "Wind": [87.9749989, 0.0, 6.0]})
    out = snap_difference(a, b)
    assert out["PV"].iloc[0] == 0.0 and out["PV"].iloc[1] == 1.0 and np.isnan(out["PV"].iloc[2])
    # 87.975 − 87.9749989 = 1.1e-6 ≤ 8.8e-5 → 0; 5 − 6 = −1 kept.
    assert out["Wind"].tolist() == [0.0, 0.0, -1.0]


def test_flows_read_from_the_solution_keep_the_absolute_rule() -> None:
    df = pd.DataFrame({"f": [5e-10, 2e-9, -5e-10]})
    assert clip_flow_residuals(df)["f"].tolist() == [0.0, 2e-9, 0.0]


def test_curtailment_within_solver_precision_is_zero_and_its_share_follows() -> None:
    """Unit PV at node elec, two 1-h steps: potential [14571, 100], output [14570.9999999, 60].  Curtailment
    [0, 40] (the 1e-7 MW at t1 is within 1e-6 · 14571), share [0, 0.4]; the period sum 40 MWh × 8760 / 2 h, its
    share 40 / 14671."""
    from types import SimpleNamespace

    from flextool.process_outputs.out_flows import unit_VRE_curtailment_and_potential

    index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    s = SimpleNamespace(process_VRE=pd.Index(["PV"], name="process"),
                        process_sink=pd.MultiIndex.from_tuples([("PV", "elec")], names=["process", "sink"]),
                        dt_realize_dispatch=index)
    flow = pd.DataFrame({("PV", "PV", "elec"): [14570.9999999, 60.0]}, index=index)
    flow.columns.names = ["process", "source", "sink"]
    potential = pd.DataFrame({("PV", "elec"): [14571.0, 100.0]}, index=index)
    potential.columns.names = ["process", "node"]
    r = SimpleNamespace(flow_dt=flow, potentialVREgen_dt=potential,
                        entity_all_capacity=pd.DataFrame({"PV": [14571.0]}, index=pd.Index(["p1"], name="period")))
    par = SimpleNamespace(timestep_weight=pd.Series(1.0, index=index), step_duration=pd.Series(1.0, index=index),
                          complete_period_share_of_year=pd.Series({"p1": 2.0 / 8760.0}))
    tables = {name: df for df, name in unit_VRE_curtailment_and_potential(par, s, None, r, False)}
    assert tables["unit_curtailment_outputNode_dt_ee"][("PV", "elec")].tolist() == [0.0, 40.0]
    assert tables["unit_curtailment_share_outputNode_dt_ee"][("PV", "elec")].tolist() == [0.0, 0.4]
    assert float(tables["unit_curtailment_outputNode_d_ee"][("PV", "elec")].iloc[0]) == pytest.approx(40.0 * 4380)
    assert float(tables["unit_curtailment_share_outputNode_d_ee"][("PV", "elec")].iloc[0]) == pytest.approx(
        40.0 / 14671.0)


def _curtailment(potential, output, capacity):
    """unit_curtailment_outputNode_dt_ee of one Wind unit at node elec over 1-h steps."""
    from types import SimpleNamespace

    from flextool.process_outputs.out_flows import unit_VRE_curtailment_and_potential

    index = pd.MultiIndex.from_tuples([("p1", f"t{i + 1}") for i in range(len(potential))], names=["period", "time"])
    s = SimpleNamespace(process_VRE=pd.Index(["Wind"], name="process"),
                        process_sink=pd.MultiIndex.from_tuples([("Wind", "elec")], names=["process", "sink"]),
                        dt_realize_dispatch=index)
    flow = pd.DataFrame({("Wind", "Wind", "elec"): output}, index=index)
    flow.columns.names = ["process", "source", "sink"]
    pot = pd.DataFrame({("Wind", "elec"): potential}, index=index)
    pot.columns.names = ["process", "node"]
    capacity = pd.DataFrame({"Wind": [capacity]}, index=pd.Index(["p1"], name="period"))
    r = SimpleNamespace(flow_dt=flow, potentialVREgen_dt=pot, entity_all_capacity=capacity)
    par = SimpleNamespace(timestep_weight=pd.Series(1.0, index=index), step_duration=pd.Series(1.0, index=index),
                          complete_period_share_of_year=pd.Series({"p1": len(potential) / 8760.0}))
    tables = {name: df for df, name in unit_VRE_curtailment_and_potential(par, s, None, r, False)}
    return tables["unit_curtailment_outputNode_dt_ee"][("Wind", "elec")].tolist()


def test_the_capacity_sets_the_size_of_the_noise() -> None:
    """A 1000 MW Wind unit with a 0.05 MW potential: a residual of 1.1e-6 MW ≤ 1e-6 · 1000 is 0 (it was kept by
    the operands alone, 1.1e-6 > 5e-8); a real curtailment of 0.01 MW > 1e-3 is kept."""
    assert _curtailment([0.05, 0.05], [0.05 - 1.1e-6, 0.04], 1000.0) == pytest.approx([0.0, 0.01])
    assert _curtailment([0.05, 0.05], [0.05 - 1.1e-6, 0.04], 1000.0)[0] == 0.0
    assert snap_difference(0.05, 0.05 - 1.1e-6)[()] != 0.0


# --- Slacks read from the solution: 0 where |slack| ≤ 1e-6 · the size of the constraint they relax ---------------


def _slack_case(q_up, inflow, *, ncs=1.0, flow=None, q_reserve=None, reserve_scale=None):
    """par / s / v / r of one balanced node ``n`` over 1-h steps of period p1 (in memory, no DB): ``q_up`` the
    vq_state_up values, ``inflow`` the node's inflow (MWh per step), ``flow`` a unit u's flow into n (MW)."""
    from types import SimpleNamespace

    steps = len(q_up)
    index = pd.MultiIndex.from_tuples([("p1", f"t{i + 1}") for i in range(steps)], names=["period", "time"])
    nodes = pd.Index(["n"], name="node")
    fcols = pd.MultiIndex.from_tuples([("u", "u", "n")], names=["process", "source", "sink"])
    empty_t = pd.DataFrame(index=index)
    rcols = pd.MultiIndex.from_tuples([("primary", "up", "g")], names=["reserve", "updown", "node_group"])
    par = SimpleNamespace(
        node_capacity_for_scaling=pd.DataFrame({"n": [ncs]}, index=pd.Index(["p1"], name="period")),
        node_inflow=pd.DataFrame({"n": inflow}, index=index, dtype=float),
        step_duration=pd.Series(1.0, index=index),
        reserve_upDown_group_shortfall_scale=(
            pd.DataFrame([[reserve_scale]] * steps, index=index, columns=rcols) if reserve_scale is not None
            else pd.DataFrame(index=index)),
        group_inertia_limit=pd.DataFrame(index=index),
        group_capacity_for_scaling=pd.DataFrame(index=pd.Index(["p1"], name="period")),
    )
    s = SimpleNamespace(groupNonSync=pd.Index([], name="group"), groupCapacityMargin=pd.Index([], name="group"),
                        group_node=pd.MultiIndex.from_tuples([("g", "n")], names=["group", "node"]))
    v = SimpleNamespace(
        q_state_up=pd.DataFrame({"n": q_up}, index=index, dtype=float).rename_axis(columns=nodes.name),
        q_state_down=pd.DataFrame({"n": [0.0] * steps}, index=index).rename_axis(columns=nodes.name),
        q_reserve=(pd.DataFrame([[x] for x in q_reserve], index=index, columns=rcols) if q_reserve is not None
                   else empty_t),
        q_inertia=empty_t, q_non_synchronous=empty_t,
        q_capacity_margin=pd.DataFrame(index=pd.Index(["p1"], name="period")),
    )
    r = SimpleNamespace(flow_dt=pd.DataFrame({fcols[0]: flow if flow is not None else [0.0] * steps},
                                             index=index).set_axis(fcols, axis=1))
    return par, s, v, r


def test_loss_of_load_within_solver_precision_of_the_demand_is_zero() -> None:
    """Demand 10000 MW (inflow −10000 MWh in a 1-h step): 8e-9 ≤ 1e-6 · 10000 = 1e-2 → 0; 0.5 > 1e-2 → kept."""
    from flextool.process_outputs.calc_slacks import snap_slack_variables

    par, s, v, r = _slack_case([8e-9, 0.5], [-10000.0, -10000.0])
    snap_slack_variables(par, s, v, r)
    assert v.q_state_up["n"].tolist() == [0.0, 0.5]


def test_the_flows_into_the_node_set_the_size_when_the_demand_is_small() -> None:
    """No inflow, node capacity for scaling 1e-3, 3000 MW flowing in: 2e-3 ≤ 1e-6 · 3000 = 3e-3 → 0; 0.5 kept."""
    from flextool.process_outputs.calc_slacks import snap_slack_variables

    par, s, v, r = _slack_case([2e-3 / 1e-3, 0.5 / 1e-3], [0.0, 0.0], ncs=1e-3, flow=[3000.0, 3000.0])
    snap_slack_variables(par, s, v, r)
    assert v.q_state_up["n"].tolist() == pytest.approx([0.0, 500.0])
    assert v.q_state_up["n"].iloc[0] == 0.0


def test_a_slack_without_a_scale_keeps_the_absolute_clip() -> None:
    """Demand 0, no flows, node capacity for scaling 1e-6 (scale 1e-6 MW, relative bound 1e-12): 8e-9 MW is
    kept, 5e-10 MW < 1e-9 is 0 (vq = MW / 1e-6)."""
    from flextool.process_outputs.calc_slacks import snap_slack_variables

    par, s, v, r = _slack_case([8e-9 / 1e-6, 5e-10 / 1e-6], [0.0, 0.0], ncs=1e-6)
    snap_slack_variables(par, s, v, r)
    assert v.q_state_up["n"].tolist() == pytest.approx([8e-3, 0.0])
    assert v.q_state_up["n"].iloc[1] == 0.0


def test_reserve_shortfall_within_solver_precision_of_the_requirement_is_zero() -> None:
    """Reserve requirement (shortfall scale) 300 MW: vq 3e-10 · 300 = 9e-8 MW ≤ 3e-4 → 0; vq 0.01 → 3 MW kept."""
    from flextool.process_outputs.calc_slacks import snap_slack_variables

    par, s, v, r = _slack_case([0.0, 0.0], [-1.0, -1.0], q_reserve=[3e-10, 0.01], reserve_scale=300.0)
    snap_slack_variables(par, s, v, r)
    assert v.q_reserve.iloc[:, 0].tolist() == [0.0, 0.01]


def test_snap_slack_rule() -> None:
    """The helper alone: scale 10000, 8e-9 → 0 and 0.5 kept; no scale (NaN), 8e-9 kept, 5e-10 → 0."""
    import polars as pl

    from flextool.process_outputs._solver_noise import snap_slack, snap_slack_expr

    slack = pd.DataFrame({"a": [8e-9, 0.5], "b": [8e-9, 5e-10]})
    scale = pd.DataFrame({"a": [10000.0, 10000.0], "b": [np.nan, np.nan]})
    out = snap_slack(slack, scale)
    assert out["a"].tolist() == [0.0, 0.5] and out["b"].tolist() == [8e-9, 0.0]
    frame = pl.DataFrame({"x": [8e-9, 0.5, 8e-9, 5e-10], "s": [1e4, 1e4, None, None]})
    assert frame.select(snap_slack_expr(pl.col("x"), pl.col("s")).alias("x"))["x"].to_list() == [0.0, 0.5, 8e-9, 0.0]


def test_storage_plan_shortfall_within_solver_precision_of_the_target_is_zero() -> None:
    """Storage node s, target 5000 MWh: shortfall 2e-7 ≤ 1e-6 · 5000 = 5e-3 → 0; a real shortfall 40 is kept."""
    from types import SimpleNamespace

    from flextool.process_outputs import out_storage

    index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    cols = pd.MultiIndex.from_tuples([("s", "target"), ("s", "level"), ("s", "shortfall")],
                                     names=["node", "parameter"])
    plan = pd.DataFrame([[5000.0, 5000.0, 2e-7], [5000.0, 4960.0, 40.0]], index=index, columns=cols)
    v = SimpleNamespace(storage_plan=plan)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(out_storage, "by_storage", lambda columns, s: columns)
        mp.setattr(out_storage, "to_storage_unit", lambda frame, s: frame)
        (table, name), = out_storage.storage_plan(None, None, v, None, False)
    assert name == "storage_plan_dt_ep"
    assert table[("s", "shortfall")].tolist() == [0.0, 40.0]
    assert table[("s", "level")].tolist() == [5000.0, 4960.0]
