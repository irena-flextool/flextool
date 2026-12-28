"""Output tables that no fixture run fills, or whose rows and columns do not fit together, worked out by hand.

The run has the steps (p10, t1), (p10, t2), (p5, t1) of 2, 1 and 1 h with the weights 1, 3 and 1, and the periods p10, p5 and p7 that are
0.5, 0.25 and 0.1 of a year; no step of p7 is realized.  So the year of a power x is (2·x1 + 3·x2) / 0.5 in p10 and x3 / 0.25 in p5, that
of an amount per step (x1 + 3·x2) / 0.5 and x3 / 0.25, and p7 is an empty row.
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from flextool.process_outputs.out_flows import unit_inputNode, unit_startup_energy
from flextool.process_outputs.out_group import nodeGroup_flows
from flextool.process_outputs.out_node import node_additional_results, node_summary
from flextool.process_outputs.out_storage import storage_flow, storage_slack
from tests._support.result_frames import output_frames

STEPS = pd.MultiIndex.from_tuples([("p10", "t1"), ("p10", "t2"), ("p5", "t1")], names=["period", "time"])
PERIODS = pd.Index(["p10", "p5", "p7"], name="period")
EMPTY = None


def dt(columns: dict, *levels: str, rows=STEPS) -> pd.DataFrame:
    """A table on the steps: ``{column label: its values}``."""
    labels = (pd.MultiIndex.from_tuples(list(columns), names=levels) if len(levels) > 1 else pd.Index(list(columns), name=levels[0], dtype=object))
    return pd.DataFrame(dict(enumerate(columns.values())), index=rows, dtype=float).set_axis(labels, axis=1)


def members(rows: list, *levels: str) -> pd.Index:
    if len(levels) == 1:
        return pd.Index(rows, name=levels[0], dtype=object)
    return pd.MultiIndex.from_tuples(rows, names=levels)


def parameters(**more) -> SimpleNamespace:
    return SimpleNamespace(step_duration=pd.Series([2.0, 1.0, 1.0], index=STEPS), timestep_weight=pd.Series([1.0, 3.0, 1.0], index=STEPS),
                           complete_period_share_of_year=pd.Series([0.5, 0.25, 0.1], index=PERIODS), **more)


def values(table: pd.DataFrame, column, rows=None) -> list:
    """The cells of *column* on *rows* (all), None for an empty one."""
    cells = table[column] if rows is None else table[column].loc[rows]
    return [None if pd.isna(x) else float(x) for x in cells]


def by_period(table: pd.DataFrame, column) -> dict:
    return dict(zip(table.index, values(table, column), strict=True))


def approx(expected: dict) -> dict:
    return {k: x if x is None else pytest.approx(x) for k, x in expected.items()}


def _built_in(**more) -> SimpleNamespace:
    """The sets of built-in storages S and T at node elec, with a signed-flow connection each: S's runs from its state node to elec, T's
    from elec to its state node.  One unit of S is 2 MWh."""
    return SimpleNamespace(
        dt_realize_dispatch=STEPS,
        storage_state_node=members([("S", "S|state"), ("T", "T|state")], "storage", "node"),
        storage_flow=members([("S", "S|flow"), ("T", "T|flow")], "storage", "process"),
        storage_conversion={"S": 2.0},
        process_source=members([("S|flow", "S|state"), ("T|flow", "elec")], "process", "source"),
        process_sink=members([("S|flow", "elec"), ("T|flow", "T|state")], "process", "sink"),
        process_method=members([("S|flow", "method_2way_1var_off"), ("T|flow", "method_2way_1var_off")], "process", "method"), **more)


def test_slack_of_a_built_in_storage() -> None:
    """The up slack of S 8, 0, 4 MW is 4, 0, 2 of its units a hour: p10 2·4 / 0.5 = 16 and p5 2 / 0.25 = 8 a year.  Noise below 0 is 0
    (T: -1e-12).  Without a down slack variable (penalty_method off) there is no such table, and elec's own slack is not the storages'."""
    v = SimpleNamespace(q_state_up=dt({"elec": [9.0] * 3, "S|state": [8.0, 0.0, 4.0], "T|state": [-1e-12, 0.0, 1.0]}, "node"),
                        q_state_down=dt({"elec": [0.0] * 3}, "node"))
    tables = output_frames(storage_slack, parameters(), _built_in(), v, None)
    assert list(tables) == ["storage_slack_up_dt_e", "storage_slack_up_d_e"]
    step, period = tables.values()
    assert list(step.columns) == ["S", "T"] and step.columns.name == "storage"
    assert values(step, "S") == [4.0, 0.0, 2.0] and values(step, "T") == [0.0, 0.0, 1.0]
    assert by_period(period, "S") == approx({"p10": 16.0, "p5": 8.0, "p7": EMPTY})
    assert by_period(period, "T") == approx({"p10": 0.0, "p5": 4.0, "p7": EMPTY})


def test_flows_of_a_built_in_storage_with_a_signed_flow() -> None:
    """S|flow 6, -4, 0 from the state node to elec: 6 MW discharged in t1, 4 MW = 2 units an hour charged in t2.  T|flow 6, -4, 0 from elec
    to the state node is the other way round.  No losses; S loses 1 MW = 0.5 units to its self discharge in t1.
    Years: S discharge 2·6 / 0.5 = 24, charge 3·2 / 0.5 = 12, at elec -3·4 / 0.5 = -24; self discharge 2·0.5 / 0.5 = 2."""
    flow = dt({(p, a, b): [6.0, -4.0, 0.0] for p, a, b in (("S|flow", "S|state", "S|flow"), ("T|flow", "elec", "T|flow"))}, "process", "source", "sink")
    r = SimpleNamespace(flow_dt=flow, flow_floor_dt=flow * 0.0, self_discharge_loss_dt=dt({"S|state": [1.0, 0.0, 0.0]}, "node"))
    tables = output_frames(storage_flow, parameters(), _built_in(), None, r)
    step, period = tables["storage_flow_dt_ep"], tables["storage_flow_d_ep"]
    names = ["charge", "discharge", "charge_loss", "discharge_loss", "self_discharge"]
    assert list(step.columns) == [(s, p) for s in "ST" for p in names] and step.columns.names == ["storage", "parameter"]
    assert values(step, ("S", "charge")) == [0.0, 2.0, 0.0] and values(step, ("S", "discharge")) == [6.0, 0.0, 0.0]
    assert values(step, ("T", "charge")) == [6.0, 0.0, 0.0] and values(step, ("T", "discharge")) == [0.0, 4.0, 0.0]
    assert values(step, ("S", "self_discharge")) == [0.5, 0.0, 0.0] and values(step, ("T", "self_discharge")) == [0.0] * 3
    assert (step[[(s, f"{way}_loss") for s in "ST" for way in ("charge", "discharge")]] == 0.0).all(axis=None)
    assert values(period, ("S", "charge")) == [12.0, 0.0, EMPTY] and values(period, ("S", "discharge")) == [24.0, 0.0, EMPTY]
    assert values(period, ("S", "self_discharge")) == [2.0, 0.0, EMPTY]
    net, both = tables["storage_node_flow_dt_ee"], tables["storage_node_flow_d_eep"]
    assert values(net, ("S", "elec")) == [6.0, -4.0, 0.0] and values(net, ("T", "elec")) == [-6.0, 4.0, 0.0]
    assert list(both.columns) == [(s, "elec", way) for s in "ST" for way in ("discharge", "charge")]
    assert values(both, ("S", "elec", "charge")) == [-24.0, 0.0, EMPTY]


def _unit_with_start_ups() -> tuple[SimpleNamespace, SimpleNamespace]:
    """Unit u takes 10, 20, 30 MW from coal and gives 5, 10, 15 MW to elec; its start-ups take 1, 0, 0 MW more from coal
    (startup_and_input) and 5, 0, 0 MW from oil (startup_only: no flow)."""
    arcs = {("u", "coal", "u"): [10.0, 20.0, 30.0], ("u", "u", "elec"): [5.0, 10.0, 15.0]}
    s = SimpleNamespace(
        dt_realize_dispatch=STEPS, process_unit=members(["u"], "process"), process_connection=members([], "process"),
        process_source=members([("u", "coal")], "process", "source"), process_sink=members([("u", "elec")], "process", "sink"),
        process_source_sink=members([("u", "coal", "elec")], "process", "source", "sink"),
        node=members(["oil", "elec", "coal"], "node"), node_balance=members(["elec", "coal"], "node"), node_balance_period=members(["oil"], "node"),
        node_state=members([], "node"), node_self_discharge=members([], "node"))
    r = SimpleNamespace(flow_dt=dt(arcs, "process", "source", "sink"), self_discharge_loss_dt=dt({}, "node"),
                        startup_draw_dt=dt({("u", "coal"): [1.0, 0.0, 0.0], ("u", "oil"): [5.0, 0.0, 0.0]}, "process", "node"))
    return s, r


def test_start_up_input_of_a_unit() -> None:
    """The input is the flow and the start-up draw, negative: coal -11, -20, -30, oil -5, 0, 0; a year of coal
    -(2·11 + 3·20) / 0.5 = -164 and -30 / 0.25 = -120.  The start-up energy counts the hours of the step: 2 and 10 MWh in t1, which
    are 4 and 20 MWh a year."""
    s, r = _unit_with_start_ups()
    tables = output_frames(unit_inputNode, parameters(), s, None, r)
    step, period = tables["unit_inputNode_dt_ee"], tables["unit_inputNode_d_ee"]
    assert list(step.columns) == [("u", "coal"), ("u", "oil")] and step.columns.names == ["unit", "node"]
    assert values(step, ("u", "coal")) == [-11.0, -20.0, -30.0] and values(step, ("u", "oil")) == [-5.0, 0.0, 0.0]
    assert by_period(period, ("u", "coal")) == approx({"p10": -164.0, "p5": -120.0, "p7": EMPTY})
    tables = output_frames(unit_startup_energy, parameters(), s, None, r)
    step, period = tables["unit_startup_energy_dt_ee"], tables["unit_startup_energy_d_ee"]
    assert values(step, ("u", "coal")) == [2.0, 0.0, 0.0] and values(step, ("u", "oil")) == [10.0, 0.0, 0.0]
    assert by_period(period, ("u", "coal")) == approx({"p10": 4.0, "p5": 0.0, "p7": EMPTY})
    assert by_period(period, ("u", "oil")) == approx({"p10": 20.0, "p5": 0.0, "p7": EMPTY})


def test_node_balance_with_start_ups_and_rows_that_do_not_fit() -> None:
    """What a node lacks is 0.  To units: coal -11, -20, -30 and oil (only a start-up draw) -5, 0, 0.  The slack has a planned step (p9, t1)
    that no solve realizes and none for (p5, t1): the balance has no row for the first and 0 in the second.  elec's inflow -10 MWh a step
    is -5, -10, -10 MW."""
    s, r = _unit_with_start_ups()
    planned = pd.MultiIndex.from_tuples([("p10", "t1"), ("p10", "t2"), ("p9", "t1")], names=["period", "time"])
    v = SimpleNamespace(q_state_up=dt({"elec": [1.0, 2.0, 7.0]}, "node", rows=planned), q_state_down=dt({"coal": [3.0, -1e-12, 7.0]}, "node", rows=planned),
                        dual_node_balance=dt({"elec": [30.0, 40.0, 50.0]}, "node"), dual_node_balance_period=pd.DataFrame(index=PERIODS))
    par = parameters(node_inflow=dt({"elec": [-10.0] * 3}, "node"))
    tables = output_frames(node_summary, par, s, v, r)
    step, period = tables["node_dt_ep"], tables["node_d_ep"]
    categories = ["From units", "From connections", "Loss of load", "To units", "To connections", "Self discharge", "Excess load", "Inflow"]
    assert list(step.columns) == [(n, c) for n in ("coal", "elec", "oil") for c in categories]
    assert list(step.index) == list(STEPS)
    assert values(step, ("coal", "To units")) == [-11.0, -20.0, -30.0] and values(step, ("oil", "To units")) == [-5.0, 0.0, 0.0]
    assert values(step, ("elec", "From units")) == [5.0, 10.0, 15.0] and values(step, ("elec", "Inflow")) == [-5.0, -10.0, -10.0]
    assert values(step, ("elec", "Loss of load")) == [1.0, 2.0, 0.0] and values(step, ("coal", "Excess load")) == [-3.0, 0.0, 0.0]
    assert values(step, ("oil", "Inflow")) == [0.0] * 3
    assert by_period(period, ("elec", "Inflow")) == approx({"p10": -80.0, "p5": -40.0, "p7": EMPTY})
    # In debug every node, in the order of the run.
    assert list(output_frames(node_summary, par, s, v, r, debug=True)["node_dt_ep"].columns.get_level_values("node").unique()) == ["oil", "elec", "coal"]
    # The slack table keeps the planned step; it has no duration, weight or share: nothing for the year.
    tables = output_frames(node_additional_results, par, s, v, r)
    assert list(tables) == ["node_prices_dt_e", "node_slack_up_dt_e", "node_slack_up_d_e", "node_slack_down_dt_e", "node_slack_down_d_e"]
    assert list(tables["node_slack_up_dt_e"].index) == list(planned)
    assert by_period(tables["node_slack_up_d_e"], "elec") == approx({"p10": 16.0, "p5": 0.0, "p7": EMPTY, "p9": EMPTY})
    assert values(tables["node_slack_down_dt_e"], "coal") == [3.0, 0.0, 7.0]


def _group_flows(**tables) -> SimpleNamespace:
    """The results of ``calc_group_flows`` for the group g: *tables*, the others without a column."""
    names = {"group_node_up_slack__dt": ["group"], "group_node_down_slack__dt": ["group"], "group_node_inflow_dt": ["group"],
             "group_node_state_losses__dt": ["group"], "nodeGroupDispatch__group_aggregate_Unit_to_group__dt": ["group", "group_aggregate"],
             "nodeGroupDispatch__group_aggregate_Group_to_unit__dt": ["group", "group_aggregate"],
             "nodeGroupDispatch__from_connection_aggregate__dt": ["group", "group_aggregate"],
             "nodeGroupDispatch__to_connection_aggregate__dt": ["group", "group_aggregate"],
             "nodeGroupDispatch__unit_to_node_not_in_aggregate__dt": ["process", "node", "group"],
             "nodeGroupDispatch__node_to_unit_not_in_aggregate__dt": ["process", "node", "group"],
             "nodeGroupDispatch__from_connection_not_in_aggregate__dt": ["process", "node", "group"],
             "nodeGroupDispatch__to_connection_not_in_aggregate__dt": ["process", "node", "group"],
             "nodeGroupDispatch_Internal_connection_losses__dt": ["group", "process"],
             "nodeGroupDispatch_Internal_unit_losses__dt": ["group", "process", "node"]}
    return SimpleNamespace(**{name: dt(tables.get(name, {}), *levels) for name, levels in names.items()})


def test_group_flows_to_and_from_units() -> None:
    """MW times the hours of the step: unit u gives 5, 10, 15 MW = 10, 10, 15 MWh; the aggregate A takes 1, 1, 1 MW from the group (-2, -1, -1),
    unit w 2, 0, 0 MW (-4, 0, 0); inside the group two units lose 1 and 2 MW (3 MW: 6, 3, 3).  The inflow is MWh already.  A flow of 0 has
    no column.  Years of an amount per step: u (10 + 3·10) / 0.5 = 80 and 15 / 0.25 = 60."""
    r = _group_flows(
        nodeGroupDispatch__unit_to_node_not_in_aggregate__dt={("u", "elec", "g"): [5.0, 10.0, 15.0], ("idle", "elec", "g"): [0.0] * 3},
        nodeGroupDispatch__group_aggregate_Group_to_unit__dt={("g", "A"): [1.0] * 3},
        nodeGroupDispatch__node_to_unit_not_in_aggregate__dt={("w", "elec", "g"): [2.0, 0.0, 0.0]},
        nodeGroupDispatch_Internal_unit_losses__dt={("g", "x", "elec"): [1.0] * 3, ("g", "y", "elec"): [2.0] * 3},
        group_node_inflow_dt={"g": [-7.0, -8.0, -9.0]}, group_node_state_losses__dt={"g": [0.0] * 3})
    s = SimpleNamespace(dt_realize_dispatch=STEPS, nodeGroupDispatch=members(["g"], "group"), storage_flow=members([], "storage", "process"))
    tables = output_frames(nodeGroup_flows, parameters(), s, None, r)
    step, period = tables["nodeGroup_flows_dt_gpe"], tables["nodeGroup_flows_d_gpe"]
    assert {c: values(step, c) for c in step.columns} == {
        ("g", "from_unit", "u"): [10.0, 10.0, 15.0], ("g", "to_unitGroup", "A"): [-2.0, -1.0, -1.0], ("g", "to_unit", "w"): [-4.0, 0.0, 0.0],
        ("g", "inflow", "g"): [-7.0, -8.0, -9.0], ("g", "internal_losses", "units"): [6.0, 3.0, 3.0]}
    assert list(step.columns)[0] == ("g", "from_unit", "u") and step.columns.names == ["group", "type", "item"]
    assert by_period(period, ("g", "from_unit", "u")) == approx({"p10": 80.0, "p5": 60.0, "p7": EMPTY})


def test_group_flows_of_a_unit_with_two_nodes_in_the_group() -> None:
    """A CHP unit that feeds two nodes of the group (elec 5, 10, 15 MW and heat 1, 1, 1 MW) is one participant: 12, 11, 16 MWh."""
    r = _group_flows(nodeGroupDispatch__unit_to_node_not_in_aggregate__dt={("chp", "elec", "g"): [5.0, 10.0, 15.0], ("chp", "heat", "g"): [1.0] * 3})
    s = SimpleNamespace(dt_realize_dispatch=STEPS, nodeGroupDispatch=members(["g"], "group"), storage_flow=members([], "storage", "process"))
    step = output_frames(nodeGroup_flows, parameters(), s, None, r)["nodeGroup_flows_dt_gpe"]
    assert {c: values(step, c) for c in step.columns} == {("g", "from_unit", "chp"): [12.0, 11.0, 16.0]}
