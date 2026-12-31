"""Results of the ``calc_*`` modules that no kept run has values in, each number worked out by hand in its test.

The steps are (p10, t1), (p10, t2), (p5, t1), of 2, 1 and 1 hours and with the weights 1, 3 and 1; p10 has 0.5 of a year, p5 0.25."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import polars as pl
import pytest

from flextool.process_outputs.calc_capacity_flows import compute_capacity_and_flows
from flextool.process_outputs.calc_connections import compute_connection_flows
from flextool.process_outputs.calc_costs import compute_costs
from flextool.process_outputs.calc_group_flows import compute_group_flows
from flextool.process_outputs.calc_piecewise import piecewise_excess
from flextool.process_outputs.calc_storage_vre import compute_storage_and_vre
from tests._support.result_frames import calculated, given

STEPS = pd.MultiIndex.from_tuples([("p10", "t1"), ("p10", "t2"), ("p5", "t1")], names=["period", "time"])
PERIODS = pd.Index(["p10", "p5"], name="period")
ARC = ("process", "source", "sink")
END = ("process", "node")


def labels(rows: list, *levels: str) -> pd.Index:
    if len(levels) == 1:
        return pd.Index(rows, name=levels[0], dtype=object)
    return pd.MultiIndex.from_tuples(rows, names=levels) if rows else pd.MultiIndex.from_arrays([[]] * len(levels), names=levels)


def table(columns: dict, *levels: str, rows=STEPS) -> pd.DataFrame:
    """``{column label: its values}`` on the steps."""
    return pd.DataFrame(dict(enumerate(columns.values())), index=rows, dtype=float).set_axis(labels(list(columns), *levels), axis=1)


def period_table(columns: dict, *levels: str) -> pd.DataFrame:
    return table(columns, *levels, rows=PERIODS)


def cells(result: pd.DataFrame) -> dict:
    """``{column label: its values}``, None for an empty cell."""
    return {column: [None if pd.isna(x) else float(x) for x in result.iloc[:, i]] for i, column in enumerate(result.columns)}


def near(expected: dict) -> dict:
    return {column: [x if x is None else pytest.approx(x, abs=1e-12) for x in values] for column, values in expected.items()}


# ── the flows of a dispatch group ────────────────────────────────────────────────────────────────────────────────────────────────


def _dispatch_group() -> tuple:
    """Group g holds the nodes n and m, group h none.  The aggregator ag lists the units a, b, d and e at n; b and e have a negative unit size.
    Unit c is wholly inside g.  a takes start-up input from n on top of its flow; d and f take theirs from m, where they have no flow."""
    flows = {("a", "n", "a"): [5, 6, 7], ("a", "a", "out"): [1, 1, 1], ("b", "n", "b"): [2, 0, 1], ("d", "d", "n"): [4, 4, 4], ("e", "e", "n"): [1, 0, 2],
             ("c", "n", "c"): [3, 3, 3], ("c", "c", "m"): [2.5, 3, 3], ("w", "w", "m"): [8, 9, 10]}
    flow = table(flows, *ARC)
    floor = flow * 0.0
    floor[("d", "d", "n")] = [0.0, 0.0, 2.0]
    floor[("b", "n", "b")] = [0.0, 0.0, 1.0]
    draw = table({("a", "n"): [0.5, 0, 0], ("d", "m"): [0, 0, 3], ("f", "m"): [1, 0, 0], ("f", "far"): [9, 9, 9]}, *END)
    units = ["a", "b", "c", "d", "e", "f", "w"]
    of_unit = {"a": ["n"], "b": ["n"], "d": ["n"], "e": ["n"]}
    none = labels([], "group", "process", "node", "connection")
    s = SimpleNamespace(
        dt_realize_dispatch=STEPS, node=labels(["n", "m", "far", "out"], "node"), process_unit=labels(units, "process"),
        process_source=labels([(p, a) for p, a, b in flows if b == p], "process", "source"),
        process_sink=labels([(p, b) for p, a, b in flows if a == p], "process", "sink"),
        nodeGroupDispatch=labels(["g", "h"], "group"), flowAggregator=labels(["ag", "ag2"], "group"),
        group_node=labels([("g", "n"), ("g", "m"), ("other", "far")], "group", "node"),
        group_process_node=labels([("ag", p, n) for p, nodes in of_unit.items() for n in nodes], "group", "process", "node"),
        nodeGroupDispatch__process_fully_inside=labels([("g", "c"), ("g", "l_in")], "group", "process"),
        nodeGroupDispatch__processGroup__process__unit__to_node=labels(
            [("g", "ag", "d", "d", "n"), ("g", "ag", "e", "e", "n")], "group", "group_aggregate", "process", "unit", "node"),
        nodeGroupDispatch__processGroup__process__node__to_unit=labels(
            [("g", "ag", "a", "n", "a"), ("g", "ag", "b", "n", "b")], "group", "group_aggregate", "process", "node", "unit"),
        nodeGroupDispatch__process__unit__to_node_Not_in_aggregate=labels([("g", "w", "w", "m")], "group", "process", "unit", "node"),
        nodeGroupDispatch__process__node__to_unit_Not_in_aggregate=labels([], "group", "process", "node", "unit"),
        nodeGroupDispatch__process__connection__to_node_Not_in_aggregate=labels([("g", "k", "k", "m")], "group", "process", "connection", "node"),
        nodeGroupDispatch__process__node__to_connection_Not_in_aggregate=none,
        nodeGroupDispatch__processGroup__process__connection__to_node=labels(
            [("g", "ag2", "l", "l", "n"), ("g", "ag2", "l", "l", "m")], "group", "group_aggregate", "process", "connection", "node"),
        nodeGroupDispatch__processGroup__process__node__to_connection=labels(
            [("g", "ag2", "l", "n", "l")], "group", "group_aggregate", "process", "node", "connection"),
        node__inflow_method=labels([("m", "no_inflow"), ("n", "use_original")], "node", "method"),
        node_self_discharge=labels(["n"], "node"), node_balance=labels(["n", "far"], "node"), node_balance_period=labels(["m"], "node"))
    par = SimpleNamespace(entity_unitsize=pd.Series({p: -1.0 if p in "be" else 1.0 for p in units}).rename_axis("entity"),
                          node_inflow=table({"n": [-1, -2, -3], "m": [-10, -10, -10], "far": [-7, -7, -7]}, "node"))
    r = SimpleNamespace(
        flow_dt=flow, flow_floor_dt=floor, startup_draw_dt=draw, startup_draw_floor_dt=draw * 0.0,
        from_conn=table({("l", "n"): [1, 2, 3], ("k", "m"): [6, 6, 6], ("l", "m"): [1, 1, 1]}, *END), to_conn=table({("l", "n"): [0, 1, 0]}, *END),
        connection_losses_dt=table({"l": [1, 1, 1], "l_in": [-0.1, 0, -0.2]}, "process"),
        self_discharge_loss_dt=table({"n": [0.1, 0.2, 0.3], "m": [5, 5, 5]}, "node"),
        upward_node_slack_dt=table({"n": [0, 1, 0], "m": [2, 0, 0], "far": [9, 9, 9]}, "node"), downward_node_slack_dt=table({"far": [9, 9, 9]}, "node"))
    return par, s, SimpleNamespace(), r


def test_unit_aggregates_of_a_group() -> None:
    """Into the units of ag: a 5.5, 6, 7 (its start-up in t1) and the start-up of d 0, 0, 3 (it goes where d goes), less what e gives with its
    negative size 1, 0, 2: 4.5, 6, 8.  Out of them: d 4, 4, 4 less b 2, 0, 1 = 2, 4, 3; the last is within the floors 2 + 1, so 0."""
    r = calculated(compute_group_flows, *_dispatch_group())
    assert cells(r.nodeGroupDispatch__group_aggregate_Group_to_unit__dt) == near({("g", "ag"): [4.5, 6, 8]})
    assert cells(r.nodeGroupDispatch__group_aggregate_Unit_to_group__dt) == near({("g", "ag"): [2, 4, 0]})


def test_units_of_a_group_outside_the_aggregates() -> None:
    """f is in no aggregator: its start-up input from m is its own flow; that from far is not in the group.  The loss of c, in the group with both
    ends: 3 in at n less 2.5, 3, 3 out at m."""
    r = calculated(compute_group_flows, *_dispatch_group())
    to_unit = r.nodeGroupDispatch__node_to_unit_not_in_aggregate__dt.reorder_levels(["group", "process", "node"], axis=1)
    assert cells(to_unit) == near({("g", "f", "m"): [1, 0, 0]})
    from_unit = r.nodeGroupDispatch__unit_to_node_not_in_aggregate__dt.reorder_levels(["group", "process", "node"], axis=1)
    assert cells(from_unit) == near({("g", "w", "m"): [8, 9, 10]})
    losses = r.nodeGroupDispatch_Internal_unit_losses__dt.reorder_levels(["group", "process", "node"], axis=1)
    assert cells(losses) == near({("g", "c", "m"): [-2.5, -3, -3], ("g", "c", "n"): [3, 3, 3]})


def test_connections_of_a_group() -> None:
    """ag2 has the connection l: 1 + 1, 2 + 1, 3 + 1 in from it, 0, 1, 0 out to it; k is in no aggregator; l_in is inside the group."""
    r = calculated(compute_group_flows, *_dispatch_group())
    assert cells(r.nodeGroupDispatch__from_connection_aggregate__dt) == near({("g", "ag2"): [2, 3, 4]})
    assert cells(r.nodeGroupDispatch__to_connection_aggregate__dt) == near({("g", "ag2"): [0, 1, 0]})
    into = r.nodeGroupDispatch__from_connection_not_in_aggregate__dt.reorder_levels(["group", "process", "node"], axis=1)
    assert cells(into) == near({("g", "k", "m"): [6, 6, 6]})
    assert r.nodeGroupDispatch__to_connection_not_in_aggregate__dt.shape[1] == 0
    losses = r.nodeGroupDispatch_Internal_connection_losses__dt.reorder_levels(["group", "process"], axis=1)
    assert cells(losses) == near({("g", "l_in"): [-0.1, 0, -0.2]})


def test_nodes_of_a_group() -> None:
    """The inflow of n (m has the method no_inflow), the storage loss of n (m has no self-discharge), the slacks of n and m; 0 for the group h without
    nodes and for a slack that no node of the group has."""
    r = calculated(compute_group_flows, *_dispatch_group())
    assert cells(r.group_node_inflow_dt) == near({"g": [-1, -2, -3], "h": [0, 0, 0]})
    assert cells(r.group_node_state_losses__dt) == near({"g": [0.1, 0.2, 0.3], "h": [0, 0, 0]})
    assert cells(r.group_node_up_slack__dt) == near({"g": [2, 1, 0], "h": [0, 0, 0]})
    assert cells(r.group_node_down_slack__dt) == near({"g": [0, 0, 0], "h": [0, 0, 0]})


# ── flows and capacities ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def _parameters(**more) -> SimpleNamespace:
    return SimpleNamespace(step_duration=pd.Series([2.0, 1.0, 1.0], index=STEPS), timestep_weight=pd.Series([1.0, 3.0, 1.0], index=STEPS),
                           complete_period_share_of_year=pd.Series([0.5, 0.25], index=PERIODS), **more)


def _flow_case() -> tuple:
    """The unit b (size 10) burns x: 2 of input per output and 0.1 per unit online; it takes 4 MWh of h per start-up.  The connection l (size
    100) has one signed flow from m to n."""
    par = _parameters(entity_unitsize=pd.Series({"b": 10.0, "l": 100.0}).rename_axis("entity"),
                      process_slope=table({"b": [2, 2, 2], "l": [1, 1, 1]}, "process"), process_section=table({"b": [0.1, 0.1, 0.1]}, "process"),
                      process_node_startup_energy=period_table({("b", "h"): [4, 8]}, "process", "node"),
                      entity_all_capacity=pd.DataFrame({"b": [1.0, 30.0], "l": [100.0, 100.0]}, index=pd.MultiIndex.from_product([["so"], PERIODS], names=["solve", "period"])))
    methods = [("b", "one_way", "x", "n", "x", "b"), ("b", "one_way", "x", "n", "b", "n"), ("l", "method_2way_1var_off", "m", "n", "m", "n")]
    s = SimpleNamespace(
        d_realized_period=PERIODS, dt_realize_dispatch=STEPS, node=labels(["x", "h", "m", "n"], "node"), node_balance=labels(["n"], "node"), node_balance_period=labels([], "node"),
        process_method_sources_sinks=labels(methods, "process", "method", "orig_source", "orig_sink", "always_source", "always_sink"),
        method_1var_per_way=labels(["one_way"], "method"), process_method=labels([("b", "one_way"), ("l", "method_2way_1var_off")], "process", "method"),
        process__ct_method=labels([("b", "min_load_efficiency")], "process", "method"),
        ramp_link=labels([("p10", "t2", "p10", "t1"), ("p5", "t1", "p10", "t2")], "period", "time", "period_previous", "time_previous"),
        process_source=labels([("b", "x"), ("l", "m")], "process", "source"), process_sink=labels([("b", "n"), ("l", "n")], "process", "sink"))
    none = table({}, "process")
    of_solve = pd.MultiIndex.from_tuples([("so", *step) for step in STEPS], names=["solve", *STEPS.names])
    v = SimpleNamespace(
        flow=table({("b", "x", "n"): [1, 2, 3], ("l", "m", "n"): [0.5, 0, 0.2]}, *ARC),
        flow_back=table({("l", "m", "n"): [0, 0.4, 0.19]}, *ARC, rows=of_solve),
        online_linear=table({"b": [1, 1, 2]}, "process"), online_integer=none, startup_linear=table({"b": [1, 0, 1]}, "process"), startup_integer=none,
        invest=period_table({"b": [0, 3]}, "entity"), divest=period_table({}, "entity"),
        divest_built=period_table({}, "entity"), extend=period_table({}, "entity"),
        noise_floor=table({"v_flow": [0, 0, 0.005], "v_flow_back": [0, 0, 0.005], "v_online_linear": [0, 0, 0], "v_startup_linear": [0.1, 0, 0]}, "variable"),
        noise_floor_d=period_table({"v_invest_p": [0.2, 0.1]}, "variable"))
    return par, s, v, SimpleNamespace()


def test_flows_of_a_direct_unit_and_of_a_signed_connection() -> None:
    """b gives 10, 20, 30 MW and takes 2 x that + 0.1 x 1, 1, 2 units x 10 MW = 21, 41, 62.  l: 50; -40; 20 - 19 = 1, which is within the floors
    0.5 + 0.5 of its two variables: 0.  The change from t1 to t2: of the output 20 - 10, of l -40 - 50."""
    r = calculated(compute_capacity_and_flows, *_flow_case())
    assert cells(r.flow_dt) == near({("b", "x", "b"): [21, 41, 62], ("b", "b", "n"): [10, 20, 30], ("l", "m", "n"): [50, -40, 0]})
    assert cells(r.flow_floor_dt) == near({("b", "x", "b"): [0, 0, 0.1], ("b", "b", "n"): [0, 0, 0.05], ("l", "m", "n"): [0, 0, 1]})
    assert cells(r.ramp_dt) == near({("b", "x", "b"): [None, 20, 21], ("b", "b", "n"): [None, 10, 10], ("l", "m", "n"): [None, -90, 40]})


def test_floors_of_a_unit_with_a_negative_unit_size() -> None:
    """The same unit b with the size -10 MW: its flows and start-up input change their sign, the floors are the same positive numbers.  A change of
    its output from -10 to -10.04 MW is within the floors 0.005 x 10 at both steps: 0."""
    par, s, v, r = _flow_case()
    par.entity_unitsize = pd.Series({"b": -10.0, "l": 100.0}).rename_axis("entity")
    v.noise_floor["v_online_linear"] = [0, 0, 0.5]
    v.noise_floor["v_flow"] = [0.005, 0.005, 0.005]
    v.flow[("b", "x", "n")] = [1, 1.004, 3]
    r = calculated(compute_capacity_and_flows, par, s, v, r)
    # The input: 2 x the floor of the output, and in p5 0.1 x 0.5 units online x 10 MW.
    assert cells(r.flow_dt[[("b", "b", "n")]]) == near({("b", "b", "n"): [-10, -10.04, -30]})
    assert cells(r.flow_floor_dt[[("b", "x", "b"), ("b", "b", "n")]]) == near({("b", "x", "b"): [0.1, 0.1, 0.6], ("b", "b", "n"): [0.05, 0.05, 0.05]})
    assert cells(r.ramp_dt[[("b", "b", "n")]]) == near({("b", "b", "n"): [None, 0, -19.96]})
    assert cells(r.startup_draw_dt) == near({("b", "h"): [-20, 0, -80]}) and cells(r.startup_draw_floor_dt) == near({("b", "h"): [2, 0, 0]})
    assert cells(r.capacity_floor_d) == near({"b": [2, 3], "l": [0, 0]})


def test_start_up_input_as_power() -> None:
    """One start-up x 4 MWh x 10 in the 2 hours of t1: 20 MW; x 8 MWh x 10 in the one hour of p5: 80 MW.  The floor: 0.1 start-ups x 4 x 10 / 2."""
    r = calculated(compute_capacity_and_flows, *_flow_case())
    assert cells(r.startup_draw_dt) == near({("b", "h"): [20, 0, 80]})
    assert cells(r.startup_draw_floor_dt) == near({("b", "h"): [2, 0, 0]})


def test_capacity_within_the_noise_of_the_investment_is_0() -> None:
    """The investment decisions of b count to 0.2 units x 10 MW in p10, 0.2 + 0.1 in p5: its 1 MW in p10 is 0.  l has no decision."""
    r = calculated(compute_capacity_and_flows, *_flow_case())
    assert cells(r.capacity_floor_d) == near({"b": [2, 3], "l": [0, 0]})
    assert cells(r.entity_all_capacity) == near({"b": [0, 30], "l": [100, 100]})


# ── storages and potentials ──────────────────────────────────────────────────────────────────────────────────────────────────────


def _storage_case() -> tuple:
    """One storage node per binding method, of the unit sizes 1 to 4, each with the state 10, 13, 11; u gets sun with two upper limits."""
    nodes = {"forward": "bind_forward_only", "solve": "bind_within_solve", "period": "bind_within_period", "block": "bind_within_timeblock"}
    par = _parameters(entity_unitsize=pd.Series({"forward": 1.0, "solve": 2.0, "period": 3.0, "block": 4.0, "u": 1.0}).rename_axis("entity"),
                      node_state_start=table({"solve": [8.0]}, "node", rows=STEPS[2:]), node_inflow=table({"period": [-1, -2, -3]}, "node"),
                      node_self_discharge_loss=table({}, "node"), process_availability=table({"other": [0, 0, 0]}, "process"),
                      profile=table({"sun": [0.5, 0.8, 0], "plan": [0.6, 0.4, 0.1], "floor": [9, 9, 9]}, "profile"))
    s = SimpleNamespace(
        node=labels([*nodes, "sea"], "node"), node_state=labels([*nodes, "no_state"], "node"), dt_realize_dispatch=STEPS,
        node__storage_binding_method=labels(list(nodes.items()), "node", "method"),
        node__storage_nested_method=labels([("sea", "fix_usage"), ("block", "fix_nothing")], "node", "method"),
        dtt=labels([("p10", "t1", "x"), ("p10", "t2", "t1"), ("p5", "t1", "x")], "period", "time", "t_previous"),
        # t1 of p10 follows the last step of p5, t1 of p5 a step that no solve realizes.
        dtttdt=labels([("p10", "t1", "x", "t2", "p5", "t1"), ("p10", "t2", "t1", "t1", "p10", "t1"), ("p5", "t1", "x", "t1", "p10", "t9")],
                      "period", "time", "t_previous", "t_previous_within_timeset", "d_previous", "t_previous_within_solve"),
        dtt_within_period=labels([("so", "p10", "t1", "t2"), ("so", "p10", "t2", "t1")], "solve", "period", "time", "t_previous_within_period"),
        dtt_within_solve=labels([], "solve", "period", "time", "d_previous", "t_previous_within_solve"),
        period__time_first=labels([("p10", "t1"), ("p5", "t1")], "period", "time"), period_first_of_solve=labels(["p10"], "period"),
        process_VRE=labels([("u", "n")], "process", "node"), process_sink=labels([("u", "n")], "process", "sink"),
        process__node__profile__profile_method=labels(
            [("u", "n", "sun", "upper_limit"), ("u", "n", "plan", "upper_limit"), ("u", "n", "floor", "lower_limit")], "process", "node", "profile", "profile_method"))
    v = SimpleNamespace(state=table(dict.fromkeys(nodes, [10, 13, 11]), "node"), self_discharge=table({"block": [1, None, 3]}, "node"))
    flow = table({("w", "sea", "w"): [5, 1, 2], ("w2", "sea", "w2"): [1, 1, None], ("v", "v", "sea"): [2, 2, 1.5]}, *ARC)
    r = SimpleNamespace(flow_dt=flow, flow_floor_dt=table({c: [0, 0, 0.3] for c in flow.columns}, *ARC), entity_all_capacity=period_table({"u": [100, 200]}, "process"),
                        capacity_floor_d=period_table({"u": [1, 2]}, "process"))
    return par, s, v, r


def test_state_change_of_each_binding_method() -> None:
    """The state less the state before, x the unit size.  forward: 0 at the first step of the solve, 3; not known in p5 (no start level).  solve: t1 of p10
    follows p5: 10 - 11 = -1, 3, and 11 less the start level 8 / 2 = 7, x 2.  period: t1 follows t2 of the period, 10 - 13 = -3, 3; the only step
    of p5 follows itself: 0.  block: the same steps by the timeset.  A storage without a state variable: 0.  An unknown step leaves its period empty."""
    r = calculated(compute_storage_and_vre, *_storage_case())
    assert cells(r.node_state_change_dt) == near(
        {"forward": [0, 3, None], "solve": [-2, 6, 14], "period": [-9, 9, 0], "block": [-12, 12, 0], "no_state": [0, 0, 0]})
    assert cells(r.node_state_change_d) == near({"forward": [3, None], "solve": [4, 14], "period": [0, 0], "block": [0, 0], "no_state": [0, 0]})


def test_potential_is_the_smallest_of_the_upper_limits() -> None:
    """min(0.5, 0.6), min(0.8, 0.4) of 100 MW, min(0, 0.1) of 200; its floor the largest of the profiles x 1, 1, 2 MW.  u has no availability of its own: 1."""
    r = calculated(compute_storage_and_vre, *_storage_case())
    assert cells(r.potentialVREgen_dt) == near({("u", "n"): [50, 40, 0]})
    assert cells(r.potentialVREgen_floor_dt) == near({("u", "n"): [0.6, 0.8, 0.2]})


def test_use_of_a_storage_and_its_self_discharge() -> None:
    """Out of sea 5 + 1 less 2 into it for 2 hours: 8 MWh; 1 + 1 - 2 = 0; 2 - 1.5 = 0.5 MW, within the floors of its three flows 0.9: 0.  The loss of block as
    power: 1 MWh / 2 h, none known: 0, 3."""
    r = calculated(compute_storage_and_vre, *_storage_case())
    assert cells(r.storage_usage_dt) == near({"sea": [8, 0, 0]})
    assert cells(r.self_discharge_loss_dt) == near({"block": [0.5, 0, 3]})


# ── costs ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────


def _cost_case() -> tuple:
    """a burns fuel from the node gas; b and c take coal from the node mine, whose price is a ladder, and d gives to it; e gives to gas; the
    connection l has one signed flow from gas.  A step counts 2 x 1, 1 x 3 and 1 x 1 weighted hours."""
    flows = {("a", "gas", "a"): [4, 2, 1], ("a", "a", "n"): [2, 1, 1], ("b", "mine", "b"): [3, 1, 2], ("c", "mine", "c"): [1, 1, 0],
             ("d", "d", "mine"): [0, 1, 0], ("e", "e", "gas"): [0, 1, 0], ("l", "gas", "far"): [1, -1, 0]}
    processes = ["a", "b", "c", "d", "e", "l"]
    lines = labels([("p10", "investment", "p10"), ("p10", "salvage end of life", "p5"), ("p5", "investment", "p5"), ("fan", "investment", "fan")],
                   "period_decision", "line", "period_report")
    one = lambda index, value: pd.DataFrame({"a": value}, index=index).rename_axis("entity", axis=1)     # noqa: E731
    par = _parameters(
        entity_unitsize=pd.Series({"a": 10.0, **dict.fromkeys(["b", "c", "d", "e", "l", "x"], 1.0)}).rename_axis("entity"),
        commodity_price=table({"fuel": [10, 20, 30], "unused": [1, 1, 1]}, "commodity"), commodity_unitsize=pd.Series({"coal": 2.0}).rename_axis("commodity"),
        ladder_price=period_table({("coal", 1): [5, 6], ("coal", 2): [10, None]}, "commodity", "tier"),
        commodity_co2_content=pd.Series({"fuel": 0.5}).rename_axis("commodity"), group_co2_price=table({"priced": [40, 50, 60]}, "group"),
        process_source_sink_varCost=table({("a", "a", "n"): [3, 3, None], ("gone", "x", "y"): [9, 9, 9]}, *ARC),
        process_startup_cost=period_table({"a": [100, 50]}, "process"), process_ramp_cost=period_table({("a", "a", "n"): [2, 4], ("b", "mine", "b"): [1, 1]}, *ARC),
        inflation_factor_operations_yearly=pd.Series([2.0, 3.0], index=PERIODS),
        entity_user_existing=period_table({"a": [30, 40]}, "entity"), entity_fixed_cost=period_table({"a": [2, 1]}, "entity"),
        entity_invest_lines=one(lines, [5.0, -1.0, 7.0, 3.0]), entity_divest_lines=one(labels([("p10", "retirement", "p5")], *lines.names), [4.0]),
        entity_existing_lines=one(labels([("p10", "investment pre-existing", "p10")], "period", *lines.names[1:]), [0.1]))
    s = SimpleNamespace(
        dt_realize_dispatch=STEPS, process=labels(processes, "process"), process_connection=labels(["l"], "process"), process_online=labels(["a", "z"], "process"),
        process_method=labels([("l", "method_2way_1var_off"), ("a", "one_way")], "process", "method"),
        commodity_node=labels([("fuel", "gas"), ("coal", "mine"), ("no_price", "gas")], "commodity", "node"), commodity_with_ladder=labels(["coal"], "commodity"),
        process__commodity__node_co2=labels([("a", "fuel", "gas"), ("l", "fuel", "gas")], "process", "commodity", "node"),
        process__commodity__node_co2_removal=labels([("e", "fuel", "gas")], "process", "commodity", "node"),
        group_node=labels([("priced", "gas"), ("capped", "gas"), ("capped", "n"), ("neither", "gas")], "group", "node"),
        group_co2_price=labels(["priced"], "group"), group_co2_limit=labels(["capped"], "group"),
        d_realized_period=PERIODS, d_realize_invest=PERIODS, fan_label_period=labels(["fan"], "period"),
        edd_invest_commission=labels([("a", "p5", "p9")], "entity", "period_invest", "period"))
    none = period_table({}, "entity")
    v = SimpleNamespace(
        trade=period_table({("coal", "mine", 1): [100, 10], ("coal", "mine", 2): [5, 0]}, "commodity", "node", "tier"),
        startup_linear=table({"a": [1, 0, 1]}, "process"), startup_integer=table({"a": [1, 0, None]}, "process"),
        shutdown_linear=table({"a": [0, 1, 0]}, "process"), shutdown_integer=table({}, "process"),
        ramp_up=table({("a", "a", "n"): [0, 1, 1]}, *ARC), ramp_down=table({("a", "a", "n"): [0.5, 0, 0]}, *ARC),
        invest=period_table({"a": [2, 1], "x": [None, None]}, "entity"), invest_fan=pd.DataFrame({"a": [0.5]}, index=pd.Index(["fan"], name="period")).rename_axis("entity", axis=1),
        divest=period_table({"a": [1, 0]}, "entity"), divest_fan=none.iloc[:0], extended=none, divested_built=none, extend_lines=period_table({}, "entity", "line", "period_report"),
        divest_built_lines=period_table({("a", "retirement", "p5"): [6, 0]}, "entity", "line", "period_report"),
        cohort_capacity=pl.DataFrame({"e": ["a", "a"], "label": ["p10", "p5"], "weight": [1.0, 0.5], "built": [True, False], "capacity": [20.0, 8.0], "retired": [5.0, 2.0]}))
    flow = table(flows, *ARC)
    r = SimpleNamespace(
        flow_dt=flow, flow_floor_dt=flow * 0.0, startup_draw_dt=table({("a", "gas"): [1, 0, 0]}, *END), startup_draw_floor_dt=table({("a", "gas"): [0, 0, 0]}, *END),
        costPenalty_node_state_upDown_dt=table({("n", "up"): [4, 0, 0], ("n", "down"): [3, 0, 0]}, "node", "upDown"), costPenalty_inertia_dt=table({}, "group"),
        costPenalty_non_synchronous_dt=table({"g": [0, 1, 0]}, "group"), costPenalty_reserve_upDown_dt=table({("r", "up", "g"): [None, None, 2]}, "reserve", "updown", "node_group"),
        costPenalty_n_1_overload_dt=table({}, "process"), costPenalty_capacity_margin_d=pd.Series([11.0, 5.0], index=PERIODS))
    return par, s, v, r


def test_commodity_costs_and_their_processes() -> None:
    """fuel: a 4 + 1 (its start-up) and l 1 MW at 10 x 2: 100 and 20; a 2 MW at 20 x 3 = 120; 1 MW at 30.  Sold at t2: e 1 and l 1 (its flow back) at 60.
    coal: (100 x 5 + 5 x 10) x 2 = 1100 in p10, 10 x 2 x 6 = 120 in p5; t1 has 2 of the 5 weighted hours of p10.  In p10 b draws 3 x 2 + 1 x 3 = 9 MWh, c 5
    and d gives 3: 900, 500 and -300 of the 1100."""
    r = calculated(compute_costs, *_cost_case())
    assert cells(r.cost_commodity_dt) == near({"coal": [440, 660, 120], "fuel": [120, 120, 30]})
    assert cells(r.cost_commodity_process_dt) == near(
        {"a": [100, 120, 30], "b": [360, 540, 120], "c": [200, 300, 0], "d": [-120, -180, 0], "l": [20, 0, 0]})
    sold = {column: values for column, values in cells(r.sales_commodity_dt).items() if any(values)}
    assert sold == near({"fuel": [0, 120, 0]})
    assert cells(r.sales_commodity_process_dt) == near({"e": [0, 60, 0], "l": [0, 60, 0]})


def test_co2_and_its_costs() -> None:
    """a: 5, 2, 1 MW x 2, 1, 1 h x 0.5 = 5, 1, 0.5 t; l 1 t; e takes 0.5 t out at t2.  A year: a (5 + 1 x 3) / 0.5 = 16 and 0.5 / 0.25 = 2, l 2, e -3.  Every
    group with gas has them all; only the priced one costs: 40, 50 x 3, 60 per t."""
    r = calculated(compute_costs, *_cost_case())
    assert cells(r.process_emissions_co2_d) == near({("connection", "l", "fuel", "gas"): [2, 0], ("unit", "a", "fuel", "gas"): [16, 2], ("unit", "e", "fuel", "gas"): [-3, 0]})
    assert r.emissions_co2_d.to_dict() == pytest.approx({"p10": 15, "p5": 2})
    assert cells(r.group_co2_d) == near({"capped": [15, 2], "neither": [15, 2], "priced": [15, 2]})
    assert cells(r.cost_process_co2_dt) == near({"a": [200, 150, 30], "e": [0, -75, 0], "l": [40, 0, 0]})
    assert r.cost_co2_dt.to_list() == pytest.approx([240, 75, 30])


def test_operating_costs() -> None:
    """a: 2 MW x 3 x 2 h, 1 x 3 x 3, none known: 0.  2 and 1 start-ups x 10 MW x 100 and 50.  Its changes 0.5, 1, 1 x 10 MW x 2, 2 x 3, 4.  Together
    560 + 12 + 2000 + 10 + 240 = 2822; 780 - 120 + 9 + 60 + 75 = 804; 150 + 500 + 40 + 30 = 720; a year of p10 3626 x 2 / 0.5, of p5 720 x 3 / 0.25."""
    r = calculated(compute_costs, *_cost_case())
    assert cells(r.cost_process_other_operational_cost_dt) == near({"a": [12, 9, 0], **{p: [0, 0, 0] for p in "bcdel"}})
    assert cells(r.cost_startup_dt) == near({"a": [2000, 0, 500], "z": [0, 0, 0]})
    assert cells(r.cost_ramp_dt) == near({"a": [10, 60, 40], "b": [0, 0, 0]})
    assert cells(r.process_startup_dt) == near({"a": [2, 0, 1]}) and cells(r.process_shutdown_dt) == near({"a": [0, 1, 0]})
    assert r.costOper_d.to_dict() == pytest.approx({"p10": 14504, "p5": 8640})
    # the slacks 7 + 1 and 2, as the operation, and the capacity margin 11 and 5 of the period
    assert r.costPenalty_d.to_dict() == pytest.approx({"p10": 43, "p5": 29})
    assert r.costOper_and_penalty_d.to_dict() == pytest.approx({"p10": 14547, "p5": 8669})
    assert len(r.costFee_d) == 0


def test_connection_flows_and_a_run_without_a_realized_step() -> None:
    """l gives 5, 0 and 8 MW to far and takes 6, 0 and 8 from n: 1, 0 and 0 MW are lost.  Weighted 2, 3 and 1 h: 10 and 8 MWh, losses -2 and 0 (what comes out less what goes in).  Without a
    realized step the tables per step keep the connection, those per period have no column."""
    flow = table({("l", "n", "l"): [6, 0, 8], ("l", "l", "far"): [5, 0, 8]}, *ARC)
    s = SimpleNamespace(process_connection=labels(["l"], "process"), process_method=labels([("l", "one_way")], "process", "method"),
                        process_source=labels([("l", "n")], "process", "source"), process_sink=labels([("l", "far")], "process", "sink"),
                        connection_dc_power_flow=labels([], "connection"), process_source_sink=labels([("l", "n", "far")], *ARC))
    v = SimpleNamespace(angle=table({}, "node"))
    r = calculated(compute_connection_flows, _parameters(), s, v, SimpleNamespace(flow_dt=flow, flow_floor_dt=flow * 0.0))
    assert cells(r.connection_d) == near({"l": [10, 8]}) and cells(r.connection_losses_d) == near({"l": [-2, 0]})
    r = calculated(compute_connection_flows, _parameters(), s, v, SimpleNamespace(flow_dt=flow[:0], flow_floor_dt=flow[:0]))
    assert list(r.connection_dt.columns) == ["l"] and r.connection_d.shape == (0, 0) and r.connection_losses_d.shape == (0, 0)


def test_a_solve_whose_prices_are_all_0_costs_nothing() -> None:
    """p5 is a solve of its own: the price tables have no row of it, as each price in it is 0.  Its start-up, its ramp, a's output and its fuel cost nothing;
    left are the coal 120 and the CO2 30, a year of them 150 x 3 / 0.25.  p10 costs what it did."""
    par, s, v, r = _cost_case()
    par.process_source_sink_varCost, par.commodity_price = par.process_source_sink_varCost[:2], par.commodity_price[:2]
    par.process_startup_cost, par.process_ramp_cost = par.process_startup_cost[:1], par.process_ramp_cost[:1]
    r = calculated(compute_costs, par, s, v, r)
    assert cells(r.cost_process_other_operational_cost_dt)["a"] == near({"a": [12, 9, 0]})["a"]
    assert cells(r.cost_startup_dt)["a"] == [2000, 0, None] and cells(r.cost_ramp_dt)["a"] == [10, 60, 0]
    assert cells(r.cost_commodity_dt)["fuel"] == [120, 120, 0]
    assert r.costOper_d.to_dict() == pytest.approx({"p10": 14504, "p5": 1800})


def test_investment_and_fixed_costs_by_line() -> None:
    """2 x 10 MW decided in p10: 5 and -1 per MW; 0.5 x 10 MW at the label of the fan: 3; the investment of p5 starts in p9, which is not realized: nothing.
    Retired 1 x 10 MW at 4, and 6 of a cohort.  30 MW of existing capacity at 0.1, and its fixed cost 30 x 2 x 2, 40 x 1 x 3.  In service in p10 20 + 5 MW built,
    5 retired, at 2 x 2; in p5 2 of a plant that was not built by the run, at 1 x 3 x 0.5."""
    r = calculated(compute_costs, *_cost_case())
    lines = {(period, entity, line): value for period, entity, line, value in r.cost_lines[["period", "entity", "line", "value"]].itertuples(index=False)}
    assert {key: value for key, value in lines.items() if value} == pytest.approx({
        ("p10", "a", "investment"): 100, ("p5", "a", "salvage end of life"): -20, ("fan", "a", "investment"): 15, ("p5", "a", "retirement"): 46,
        ("p10", "a", "investment pre-existing"): 3})
    by_cause = r.costLinesByCause_d
    assert (by_cause.loc["p10", "investment"], by_cause.loc["p5", "retirement"], by_cause.loc["fan", "investment"], by_cause.loc["p10", "retirement"]) == (100, 46, 15, 0)
    assert r.costLines_d.loc["p5"].sum() == pytest.approx(26)
    assert cells(r.cost_entity_fixed_pre_existing) == near({"a": [120, 120]})
    assert cells(r.cost_entity_fixed_invested) == near({"a": [100, 0], "x": [0, 0]})
    assert cells(r.cost_entity_fixed_divested) == near({"a": [-20, -3]})
    assert cells(r.invest_with_fan) == near({"a": [2, 1, 0.5], "x": [None, None, None]})


# ── input above the curve of a piecewise_linear unit ─────────────────────────────────────────────────────────────────────────────


def test_excess_input_of_a_piecewise_unit() -> None:
    """b: 2 MW x 2 h = 4 MWh at t1 of p10 and 4 MW x 1 h at t2: the first of the two is named, 8 MWh in all; in p5 0.0009 of 100 MW is within 1e-5 of the input.
    a: 1 MW in p5 only, where its input is not known.  c is nowhere above its curve.  A step that no solve realizes does not count."""
    planned = STEPS.append(pd.MultiIndex.from_tuples([("p7", "t1")], names=STEPS.names))
    par = _parameters(process_piecewise_excess_dt=table({"c": [0, -1, None, 9], "b": [2, 4, 0.0009, 9], "a": [None, 0, 1, 9]}, "process", rows=planned),
                      process_piecewise_input_dt=table({"b": [10, 10, 100, 9], "a": [1, 1, None, 9], "c": [1, 1, 1, 9]}, "process", rows=planned))
    found = piecewise_excess(given(par), given(SimpleNamespace(dt_realize_dispatch=STEPS)))
    assert [(e.unit, e.steps, e.largest, e.at, e.total) for e in found] == [("a", 1, 1.0, ("p5", "t1"), 1.0), ("b", 2, 4.0, ("p10", "t1"), 8.0)]
