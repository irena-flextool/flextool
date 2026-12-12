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
