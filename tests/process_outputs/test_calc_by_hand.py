"""Results of the ``calc_*`` modules that no kept run has values in, each number worked out by hand in its test.

The steps are (p10, t1), (p10, t2), (p5, t1), of 2, 1 and 1 hours and with the weights 1, 3 and 1; p10 has 0.5 of a year, p5 0.25."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from flextool.process_outputs.calc_group_flows import compute_group_flows
from tests._support.result_frames import calculated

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
