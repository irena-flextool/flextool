"""Node-group VRE / curtailment / slack shares (item 198).

One group ``g`` with demand node ``n`` and wind unit ``w``, step duration 1 h.
Inflow 100, 50; wind potential 90, 70; wind flow 80, 30 (curtailed 10, 40).
The expected values are worked out by hand from these numbers:

- step: curtailed / potential = 10/90, 40/70;
- period, weight 1: curtailed / potential = 50/160 = 0.3125,
  curtailed / inflow = 50/150, VRE / inflow = 110/150;
- period, weights (3, 1): curtailed / potential = (30+40)/(270+70) = 70/340,
  curtailed / inflow = 70/350, VRE / inflow = (240+30)/350 = 270/350.
"""
import types

import pandas as pd
import pytest

from flextool.process_outputs import out_group
from tests._support.result_frames import on_frames

nodeGroup_indicators, nodeGroup_VRE_share = on_frames(out_group.nodeGroup_indicators), on_frames(out_group.nodeGroup_VRE_share)


def _case(steps, inflow, potential, flow, weight, *, extra_node=None, periods=None, shares=None, years=None):
    """In-memory par / s / v / r for one group (no DB).

    ``extra_node`` = (node, flows) adds a member node without inflow that
    receives wind from a second unit ``w2``.  ``periods`` (one per step,
    default all ``d1``), ``shares`` / ``years`` ({period: value}) give
    several periods with their share of a year and years represented.
    """
    periods = periods or ["d1"] * len(steps)
    dt = pd.MultiIndex.from_tuples(list(zip(periods, steps)), names=["period", "time"])
    period_index = pd.Index(list(dict.fromkeys(periods)), name="period")
    shares = shares or {d: 1.0 for d in period_index}
    years = years or {d: 1.0 for d in period_index}
    group_node = [("g", "n")]
    inflow_method = [("n", "use_original")]
    vre = [("w", "n")]
    flow_cols = [("w", "w", "n")]
    flow_data = {("w", "w", "n"): flow}
    if extra_node is not None:
        node, extra_flow = extra_node
        group_node.append(("g", node))
        inflow_method.append((node, "no_inflow"))
        vre.append(("w2", node))
        flow_cols.append(("w2", "w2", node))
        flow_data[("w2", "w2", node)] = extra_flow
    fcols = pd.MultiIndex.from_tuples(flow_cols, names=["process", "source", "sink"])
    s = types.SimpleNamespace(
        group_node=pd.MultiIndex.from_tuples(group_node, names=["group", "node"]),
        node__inflow_method=pd.MultiIndex.from_tuples(inflow_method, names=["node", "method"]),
        nodeGroupIndicators=pd.Index(["g"], name="group"),
        dt_realize_dispatch=dt,
        process_VRE=pd.MultiIndex.from_tuples(vre, names=["process", "node"]),
        process_source_sink_alwaysProcess=fcols,
        node_balance=pd.Index(["n"], name="node"),
        node_balance_period=pd.Index([], name="node"),
    )
    par = types.SimpleNamespace(
        node_inflow=pd.DataFrame({"n": [-x for x in inflow]}, index=dt, dtype=float).rename_axis("node", axis=1),
        timestep_weight=pd.Series(weight, index=dt, dtype=float),
        complete_period_share_of_year=pd.Series([shares[d] for d in period_index], index=period_index),
        years_represented_d=pd.Series([years[d] for d in period_index], index=period_index),
        step_duration=pd.Series(1.0, index=dt),
    )
    r = types.SimpleNamespace(
        flow_dt=pd.DataFrame({c: flow_data[c] for c in flow_cols}, index=dt, dtype=float).set_axis(fcols, axis=1),
        potentialVREgen_dt=pd.DataFrame(
            [[x] for x in potential], index=dt, dtype=float,
            columns=pd.MultiIndex.from_tuples([("w", "n")], names=["process", "node"]),
        ),
        entity_all_capacity=pd.DataFrame({"w": max(potential), "w2": max(potential)}, index=period_index),
    )
    # Hand values carry no solver noise: the floors are 0 (process_outputs._solver_noise).
    r.flow_floor_dt = r.flow_dt * 0.0
    r.potentialVREgen_floor_dt = r.potentialVREgen_dt * 0.0
    v = types.SimpleNamespace(q_state_up=pd.DataFrame(index=dt), q_state_down=pd.DataFrame(index=dt))
    return par, s, v, r


def _run(par, s, v, r):
    ind = {k: df for df, k in nodeGroup_indicators(par, s, v, r, False)}
    vre = {k: df for df, k in nodeGroup_VRE_share(par, s, v, r, False)}
    return ind["nodeGroup_gdt_p"], ind["nodeGroup_gd_p"].loc[("g", "d1")], vre


def test_unit_weights():
    dt, d, vre = _run(*_case(["t1", "t2"], [100, 50], [90, 70], [80, 30], [1, 1]))
    assert dt["6. Curtailed VRE of potential VRE"].tolist() == pytest.approx([10 / 90, 40 / 70])
    assert d["6. Curtailed VRE of potential VRE"] == pytest.approx(0.3125)
    assert d["4. Curtailed VRE of demand"] == pytest.approx(50 / 150)
    assert d["2. VRE share of demand"] == pytest.approx(110 / 150)
    assert vre["nodeGroup_VRE_share_d_g"].loc["d1", "g"] == pytest.approx(110 / 150)


def test_timestep_weights():
    _, d, vre = _run(*_case(["t1", "t2"], [100, 50], [90, 70], [80, 30], [3, 1]))
    assert d["6. Curtailed VRE of potential VRE"] == pytest.approx(70 / 340)
    assert d["4. Curtailed VRE of demand"] == pytest.approx(70 / 350)
    assert d["2. VRE share of demand"] == pytest.approx(270 / 350)
    assert d["5. Annualized inflow"] == pytest.approx(350)
    assert vre["nodeGroup_VRE_share_d_g"].loc["d1", "g"] == pytest.approx(270 / 350)


def test_step_with_zero_inflow_keeps_its_vre():
    # t3: inflow 0, potential 20, flow 20 → VRE 130 of inflow 150
    dt, d, vre = _run(*_case(["t1", "t2", "t3"], [100, 50, 0], [90, 70, 20], [80, 30, 20], [1, 1, 1]))
    assert d["2. VRE share of demand"] == pytest.approx(130 / 150)
    assert d["6. Curtailed VRE of potential VRE"] == pytest.approx(50 / 180)
    assert vre["nodeGroup_VRE_share_d_g"].loc["d1", "g"] == pytest.approx(130 / 150)
    # The step share is 0 at a step without inflow, never ±inf
    assert vre["nodeGroup_VRE_share_dt_g"].loc[("d1", "t3"), "g"] == 0.0
    assert dt.loc[("g", "d1", "t3"), "8. VRE share of demand"] == 0.0


def test_vre_into_member_node_without_inflow_counts_in_both_tables():
    # w2 feeds the no-inflow member node h: 5, 10 → VRE (80+5)+(30+10) = 125 of 150
    dt, d, vre = _run(*_case(["t1", "t2"], [100, 50], [90, 70], [80, 30], [1, 1], extra_node=("h", [5, 10])))
    assert d["2. VRE share of demand"] == pytest.approx(125 / 150)
    assert vre["nodeGroup_VRE_share_d_g"].loc["d1", "g"] == pytest.approx(125 / 150)
    # w2 has no profile (no potential), so its flow does not offset the curtailment of w:
    # curtailed (90-80)+(70-30) = 50 of potential 160, and 50 of inflow 150
    assert dt["4. Curtailed VRE"].tolist() == pytest.approx([10, 40])
    assert d["6. Curtailed VRE of potential VRE"] == pytest.approx(50 / 160)
    assert d["4. Curtailed VRE of demand"] == pytest.approx(50 / 150)


def test_realized_step_without_weight_raises():
    par, s, v, r = _case(["t1", "t2"], [100, 50], [90, 70], [80, 30], [1, 1])
    par.timestep_weight = par.timestep_weight.iloc[:1]
    with pytest.raises(ValueError, match=r"\(d1, t2\)"):
        nodeGroup_indicators(par, s, v, r, False)
    with pytest.raises(ValueError, match=r"\(d1, t2\)"):
        nodeGroup_VRE_share(par, s, v, r, False)


def test_horizon_shares_are_energy_ratios():
    """Two periods: d1 (t1, t2) is half a year and represents 2 years, d2 (t3) a quarter of a year and 3 years.
    Inflow 100, 50 | 40; VRE flow 80, 30 | 40; potential 90, 70 | 60; weights 1.  Horizon energies
    Σ_d years·sum_d/share_d: inflow 2·150/0.5 + 3·40/0.25 = 600 + 480 = 1080; VRE 2·110/0.5 + 3·40/0.25 =
    440 + 480 = 920; curtailed 2·50/0.5 + 3·20/0.25 = 200 + 240 = 440; potential 2·160/0.5 + 3·60/0.25 =
    640 + 720 = 1360.  (The mean of the period VRE shares 110/150 and 40/40 weighted by years would be
    (2·0.7333 + 3·1)/5 = 0.8933, not 920/1080 = 0.8519.)"""
    case = _case(["t1", "t2", "t3"], [100, 50, 40], [90, 70, 60], [80, 30, 40], [1, 1, 1],
                 periods=["d1", "d1", "d2"], shares={"d1": 0.5, "d2": 0.25}, years={"d1": 2.0, "d2": 3.0})
    ind = {k: df for df, k in nodeGroup_indicators(*case, False)}
    vre = {k: df for df, k in nodeGroup_VRE_share(*case, False)}
    g = ind["nodeGroup_g_p"].loc["g"]
    assert g["2. VRE share of demand"] == pytest.approx(920 / 1080)
    assert g["4. Curtailed VRE of demand"] == pytest.approx(440 / 1080)
    assert g["6. Curtailed VRE of potential VRE"] == pytest.approx(440 / 1360)
    assert g["5. Inflow (horizon total)"] == pytest.approx(1080)
    assert vre["nodeGroup_VRE_share_g"].loc["total", "g"] == pytest.approx(920 / 1080)


def test_loss_of_load_counts_only_the_group_nodes():
    """Node ``m`` is balanced but outside group g: its loss of load 7, 9 is not g's.  g's node ``n`` has 2, 0 →
    '1. Loss of load' 2, 0 MWh (1-h steps); excess load: m 1, 1 outside, n 0, 3 → 0, 3."""
    par, s, v, r = _case(["t1", "t2"], [100, 50], [90, 70], [80, 30], [1, 1])
    s.node_balance = pd.Index(["n", "m"], name="node")
    dt = par.node_inflow.index
    v.q_state_up = pd.DataFrame({"n": [2.0, 0.0], "m": [7.0, 9.0]}, index=dt).rename_axis("node", axis=1)
    v.q_state_down = pd.DataFrame({"n": [0.0, 3.0], "m": [1.0, 1.0]}, index=dt).rename_axis("node", axis=1)
    ind, _, _ = _run(par, s, v, r)
    assert ind["1. Loss of load"].tolist() == [2.0, 0.0]
    assert ind["3. Excess load"].tolist() == [0.0, 3.0]
