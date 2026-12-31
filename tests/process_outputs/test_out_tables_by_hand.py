"""Output tables that no fixture run fills, or whose rows and columns do not fit together, worked out by hand.

The run has the steps (p10, t1), (p10, t2), (p5, t1) of 2, 1 and 1 h with the weights 1, 3 and 1, and the periods p10, p5 and p7 that are
0.5, 0.25 and 0.1 of a year; no step of p7 is realized.  So the year of a power x is (2·x1 + 3·x2) / 0.5 in p10 and x3 / 0.25 in p5, that
of an amount per step (x1 + 3·x2) / 0.5 and x3 / 0.25, and p7 is an empty row.
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import polars as pl
import pytest

from flextool.process_outputs.out_ancillary import connection_cf, co2_duals, co2_plan, inertia_results, reserves
from flextool.process_outputs.out_capacity import storage_capacity, unit_capacity
from flextool.process_outputs.out_costs import CO2, cost_breakdown_by_entity, cost_summaries, generic
from flextool.process_outputs.out_fees import co2_fees, constraint_fees, flowgroup_fees, profile_fees
from flextool.process_outputs.out_flows import (
    unit_cf_inputNode, unit_cf_outputNode, unit_inputNode, unit_online_and_startup, unit_outputNode, unit_startup_energy,
    unit_VRE_curtailment_and_potential)
from flextool.process_outputs.out_group import nodeGroup_flows
from flextool.process_outputs.out_market import market_results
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
        dt_realize_dispatch=STEPS, process_unit=members([], "process"), process_connection=members(["S|flow", "T|flow"], "process"),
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


def test_the_capacity_factor_of_an_input_counts_its_start_ups() -> None:
    """As the annual input: 164 and 120 MWh of coal a year, of 10 MW in p10 and 20 MW in p5.  Oil is taken at start-ups only: no capacity factor."""
    s, r = _unit_with_start_ups()
    r.entity_all_capacity = pd.DataFrame({"u": [10.0, 20.0, 0.0]}, index=PERIODS).rename_axis("process", axis=1)
    factor = output_frames(unit_cf_inputNode, parameters(), s, None, r)["unit_inputs_cf_d_ee"]
    assert list(factor.columns) == [("u", "coal")] and factor.columns.names == ["unit", "source"]
    assert by_period(factor, ("u", "coal")) == approx({"p10": 164 / 87_600, "p5": 120 / 175_200, "p7": EMPTY})
    a_year = output_frames(unit_inputNode, parameters(), s, None, r)["unit_inputNode_d_ee"][("u", "coal")]
    assert [factor.loc[d, ("u", "coal")] for d in ("p10", "p5")] == [-a_year["p10"] / (10.0 * 8760.0), -a_year["p5"] / (20.0 * 8760.0)]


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


# ---------------------------------------------------------------------------
# costs and fees

def _fee_row(family: str, level: str, entity: str, period: str, time: "str | None", deviation: float, cost: float, *, side="above", tier="1", reserve=None) -> dict:
    return dict(family=family, level=level, entity=entity, side=side, tier=tier, period=period, time=time, deviation=deviation, cost=cost, reserve=reserve)


def _fees(*rows: dict) -> pl.DataFrame:
    text = dict.fromkeys(("family", "level", "entity", "side", "tier", "period", "time"), pl.String)
    return pl.DataFrame(list(rows), schema={**text, **dict.fromkeys(("deviation", "cost", "reserve"), pl.Float64)})


def _no_costs(*names: str, level="process") -> dict:
    return {name: dt({}, level) for name in names}


def _cost_case() -> tuple:
    """Costs in M CUR.  Discount factors of the operation 2, 4, 10 and of the investments 1, 0.5, 1 in p10, p5, p7; investments are realized
    in p10 only."""
    m = 1e6
    par = parameters(inflation_factor_operations_yearly=pd.Series([2.0, 4.0, 10.0], index=PERIODS),
                     inflation_factor_investment_yearly=pd.Series([1.0, 0.5, 1.0], index=PERIODS))
    s = SimpleNamespace(dt_realize_dispatch=STEPS, d_realize_invest=PERIODS[:1], d_realized_period=PERIODS[:2], process_unit=members(["u", "w", "x"], "process"),
                        process_connection=members(["S|flow"], "process"), node_state=members(["S|state"], "node"),
                        storage_flow=members([("S", "S|flow")], "storage", "process"), storage_state_node=members([("S", "S|state")], "storage", "node"))
    slack = pl.DataFrame({"kind": ["flow", "flow"], "period": ["p10"] * 2, "time": ["t1"] * 2, "process": ["w", "u"], "cost": [0.2 * m, 0.3 * m]})
    v = SimpleNamespace(market_fix_slack=slack, priced_limits=_fees(
        _fee_row("user constraint", "step", "c", "p10", "t2", 1.0, 1.0 * m), _fee_row("user constraint", "period", "c", "p10", None, 1.0, 3.0 * m),
        _fee_row("cumulative flow", "settled", "f", "p5", None, 1.0, 2.0 * m)))
    from flextool.engine.preprocess.params._cost_lines import TABLE_LINES
    lines = pd.DataFrame(0.0, index=PERIODS[:2], columns=pd.Index(TABLE_LINES, name="category"))
    lines.loc["p10", "investment"], lines.loc["p5", "salvage"] = 4 * m, -1 * m
    fixed = pd.DataFrame({"u": [1 * m, 1 * m, 5 * m]}, index=PERIODS).rename_axis("entity", axis=1)
    invested = pd.DataFrame({"u": [2 * m]}, index=PERIODS[:1]).rename_axis("entity", axis=1)
    none = pd.DataFrame(index=PERIODS[:0], columns=pd.Index([], name="entity"), dtype=float)
    margin = pd.DataFrame({"g": [0.0, 1 * m]}, index=PERIODS[:2])
    up = dt({("elec", "up"): [0.0, 0.0, 2 * m]}, "node", "upDown")
    r = SimpleNamespace(
        cost_commodity_dt=dt({"coal": [1 * m, 2 * m, 3 * m]}, "commodity"), sales_commodity_dt=dt({"elec": [0.0, 0.0, 1 * m]}, "commodity"),
        cost_co2_dt=pd.Series([1 * m, 0.0, 0.0], index=STEPS), cost_process_other_operational_cost_dt=dt({"u": [0.0, 1 * m, 0.0], "S|flow": [0.0, 0.0, 1 * m]}, "process"),
        **_no_costs("cost_startup_dt", "cost_ramp_dt", "costPenalty_n_1_overload_dt"), **_no_costs("costPenalty_inertia_dt", "costPenalty_non_synchronous_dt", level="group"),
        costPenalty_node_state_upDown_dt=up, costPenalty_reserve_upDown_dt=dt({("r", "up", "g"): [1 * m, 0.0, 0.0], ("q", "up", "g"): [1 * m, 0.0, 0.0]}, "reserve", "updown", "node_group"),
        costLines_d=lines, costFixedPreExisting_d=fixed.sum(axis=1), costFixedInvested_d=invested.sum(axis=1), costFixedDivested_d=none.sum(axis=1),
        costPenalty_capacity_margin_d=margin.sum(axis=1), costPenalty_capacity_margin_dg=margin,
        cost_commodity_process_dt=dt({"u": [1 * m, 2 * m, 3 * m]}, "process"), sales_commodity_process_dt=dt({"u": [0.0, 0.0, 1 * m]}, "process"),
        cost_process_co2_dt=dt({"u": [1 * m, 0.0, 0.0]}, "process"),
        cost_entity_fixed_pre_existing=fixed, cost_entity_fixed_invested=invested, cost_entity_fixed_divested=none,
        cost_lines=pd.DataFrame([("p10", "u", "investment", 4 * m), ("p5", "x", "salvage end of life", -0.4 * m), ("p5", "x", "salvage economic", -0.6 * m),
                                 ("p10", "S|state", "investment", 1 * m), ("p10", "S|flow", "investment", 2 * m)], columns=["period", "entity", "line", "value"]))
    return par, s, v, r


def test_cost_tables_of_a_run() -> None:
    """Operation: a year is the sum of the steps over the share, 0.5 or 0.25 (fuel 3 / 0.5 = 6 and 3 / 0.25 = 12), discounted times 2 or 4.  What is in no
    step of p7 is empty as an annual cost and 0 in the discounted ones.  Lines and fixed costs are discounted already; a year of them is
    without their factor (salvage -1 / 0.5 = -2, the fixed cost of p7 5 / 10).  The fix slack has a cost line, and so have the fees: 1 in a
    step (a year 2), 3 a year of a period row (discounted 6), 2 over the quarter of p5 (a year 8, discounted 32)."""
    par, s, v, r = _cost_case()
    tables = output_frames(cost_summaries, par, s, v, r)
    step, annual, discounted, total = tables.values()
    assert list(tables) == ["costs_dt_p", "annualized_costs_d_p", "costs_discounted_d_p", "costs_discounted_p_"]
    operation = ["commodity_cost", "commodity_sales", "co2", "other operational", "starts", "ramps", "upward slack penalty", "downward slack penalty",
                 "inertia slack penalty", "non-synchronous slack penalty", "upward reserve slack penalty", "downward reserve slack penalty",
                 "flow fix slack penalty", "user constraint fee"]
    decided = ["investment", "replacement", "extension", "retirement", "salvage", "fixed cost pre-existing", "fixed cost invested",
               "fixed cost reduction of divestments", "capacity margin penalty", "user constraint period fee", "cumulative flow fee"]
    assert list(step.columns) == operation and list(annual.columns) == decided + operation == list(discounted.columns)
    assert values(step, "commodity_sales") == [0.0, 0.0, -1e6] and values(step, "flow fix slack penalty") == [0.5e6, 0.0, 0.0]
    assert values(step, "upward reserve slack penalty") == [2e6, 0.0, 0.0] and values(step, "downward slack penalty") == [0.0] * 3
    expected = {  # category: (annual, discounted) of p10, p5, p7
        "commodity_cost": ([6, 12, EMPTY], [12, 48, 0]), "commodity_sales": ([0, -4, EMPTY], [0, -16, 0]), "co2": ([2, 0, EMPTY], [4, 0, 0]),
        "other operational": ([2, 4, EMPTY], [4, 16, 0]), "upward slack penalty": ([0, 8, EMPTY], [0, 32, 0]), "user constraint fee": ([2, 0, EMPTY], [4, 0, 0]),
        "investment": ([4, 0, 0], [4, 0, 0]), "salvage": ([0, -2, 0], [0, -1, 0]), "fixed cost pre-existing": ([0.5, 0.25, 0.5], [1, 1, 5]),
        "fixed cost invested": ([1, 0, 0], [2, 0, 0]), "fixed cost reduction of divestments": ([0] * 3, [0] * 3), "capacity margin penalty": ([0, 0.25, 0], [0, 1, 0]),
        "user constraint period fee": ([3, 0, 0], [6, 0, 0]), "cumulative flow fee": ([0, 8, 0], [0, 32, 0])}
    for category, (a_year, over_the_run) in expected.items():
        assert values(annual, category, list(PERIODS)) == [x if x is None else pytest.approx(x) for x in a_year], category
        assert values(discounted, category, list(PERIODS)) == pytest.approx(over_the_run), category
        assert total[category] == pytest.approx(sum(over_the_run)), category
    assert total.index.name == "category"


def test_cost_tables_by_entity() -> None:
    """The same costs by entity.  Unit x has only a salvage in p5 (its two causes one line), so it has a row for p5 only; w has a fix slack.  The storage has
    the line of its state node and of its internal connection (1 + 2) and the connection's operating cost."""
    par, s, v, r = _cost_case()
    tables = output_frames(cost_breakdown_by_entity, par, s, v, r)
    assert list(tables) == [f"cost_{kind}_{flavour}_d_ec" for kind in ("unit", "node", "storage", "group") for flavour in ("annualized", "discounted")]
    unit, units = tables["cost_unit_annualized_d_ec"], tables["cost_unit_discounted_d_ec"]
    assert unit.index.names == ["period", "unit"] and unit.columns.name == "category"
    assert set(unit.index) == {(d, u) for d in PERIODS for u in ("u", "w")} | {("p5", "x")}
    assert list(unit.columns) == ["commodity_cost", "commodity_sales", "co2", "other operational", "flow fix slack penalty", "investment", "replacement", "extension",
                                  "retirement", "salvage", "fixed cost pre-existing", "fixed cost invested"]
    assert unit.loc[("p5", "u")].to_dict() == approx({**dict.fromkeys(unit.columns, 0.0), "commodity_cost": 12.0, "commodity_sales": -4.0, "fixed cost pre-existing": 0.25})
    assert unit.loc[("p10", "w"), "flow fix slack penalty"] == pytest.approx(0.4) and units.loc[("p10", "w"), "flow fix slack penalty"] == pytest.approx(0.8)
    assert unit.loc[("p5", "x"), "salvage"] == pytest.approx(-2.0) and units.loc[("p5", "x"), "salvage"] == pytest.approx(-1.0)
    assert unit.loc[("p7", "u")].to_dict() == approx({**dict.fromkeys(unit.columns, 0.0), "fixed cost pre-existing": 0.5})
    storage = tables["cost_storage_annualized_d_ec"]
    assert list(storage.columns)[:2] == ["other operational", "investment"] and storage.loc[("p10", "S"), "investment"] == pytest.approx(3.0)
    assert storage.loc[("p5", "S"), "other operational"] == pytest.approx(4.0) and set(storage.index) == {(d, "S") for d in PERIODS}
    assert tables["cost_node_discounted_d_ec"].loc[("p5", "elec")].to_dict() == approx({"upward slack penalty": 32.0})
    group = tables["cost_group_annualized_d_ec"]
    assert group.loc[("p10", "g")].to_dict() == approx({"upward reserve slack penalty": 4.0, "capacity margin penalty": 0.0})
    assert group.loc[("p5", "g")].to_dict() == approx({"upward reserve slack penalty": 0.0, "capacity margin penalty": 0.25})


def test_discount_factors_of_a_debug_run() -> None:
    annuity = pd.DataFrame({"u": [7.0]}, index=pd.MultiIndex.from_tuples([("s", "p10")], names=["solve", "period"])).rename_axis("entity", axis=1)
    par = SimpleNamespace(inflation_factor_operations_yearly=pd.Series([2.0, 4.0, 10.0], index=PERIODS),
                          inflation_factor_investment_yearly=pd.Series([1.0, 0.5], index=PERIODS[:2]), entity_annuity=annuity)
    assert output_frames(generic, par, None, None, None) == {}
    tables = output_frames(generic, par, None, None, None, debug=True)
    factors = tables["discountFactors_d_p"]
    assert list(factors.columns) == ["operations discount factor", "investments discount factor"] and factors.columns.name == "param"
    assert by_period(factors, "operations discount factor") == {"p10": 2.0, "p5": 4.0, "p7": 10.0}
    assert by_period(factors, "investments discount factor") == {"p10": 1.0, "p5": 0.5, "p7": EMPTY}
    assert tables["entity_annuity_d_p"].loc[("s", "p10"), "u"] == 7.0


def test_fees_of_a_constraint_with_step_and_period_rows() -> None:
    """Constraint c deviates by 1 in (p10, t1) and by 2 in (p10, t2) at 10 a unit; its deviation of a year is (2·1·1 + 1·2·3) / 0.5 = 16, its cost
    (10 + 20) / 0.5 = 60.  k has a period row, a year already.  p5 has no fee: empty."""
    v = SimpleNamespace(priced_limits=_fees(
        _fee_row("user constraint", "step", "c", "p10", "t2", 2.0, 20.0), _fee_row("user constraint", "step", "c", "p10", "t1", 1.0, 10.0),
        _fee_row("user constraint", "step", "c", "p99", "t1", 9.0, 90.0), _fee_row("user constraint", "period", "k", "p10", None, 3.0, 33.0, side="below")))
    s = SimpleNamespace(dt_realize_dispatch=STEPS)
    tables = output_frames(constraint_fees, parameters(), s, v, None)
    step, year = tables["constraint_fee_dt_cstp"], tables["constraint_fee_d_cstp"]
    assert step.columns.names == ["constraint", "side", "tier", "quantity"] and list(step.index) == list(STEPS)
    assert values(step, ("c", "above", "1", "deviation")) == [1.0, 2.0, EMPTY] and values(step, ("c", "above", "1", "cost")) == [10.0, 20.0, EMPTY]
    assert list(year.columns) == [("c", "above", "1", "deviation"), ("c", "above", "1", "cost"), ("k", "below", "1", "deviation"), ("k", "below", "1", "cost")]
    assert values(year, ("c", "above", "1", "deviation"), ["p10", "p5"]) == [pytest.approx(16.0), EMPTY]
    assert values(year, ("c", "above", "1", "cost"), ["p10"]) == [pytest.approx(60.0)]
    assert values(year, ("k", "below", "1", "cost"), ["p10", "p5"]) == [33.0, EMPTY]


def test_fees_of_a_flow_group_and_of_a_co2_cap() -> None:
    """The instant row 4 MW in (p5, t1): 4 / 0.25 = 16 MWh a year; the settled flow 5 MWh in p10: 10 a year.  CO2: an annual cap's 5 t in p10 over 0.5 are 10,
    a cumulative one's 6 t over 3 years represented are 2."""
    v = SimpleNamespace(priced_limits=_fees(
        _fee_row("instant flow", "step", "f", "p5", "t1", 4.0, 40.0), _fee_row("cumulative flow", "settled", "f", "p10", None, 5.0, 50.0),
        _fee_row("annual CO2 cap", "settled", "g", "p10", None, 5.0, 500.0), _fee_row("cumulative CO2 cap", "settled", "g", "p5", None, 6.0, 600.0)))
    s, par = SimpleNamespace(dt_realize_dispatch=STEPS), parameters(years_represented_d=pd.Series([1.0, 3.0, 1.0], index=PERIODS))
    year = output_frames(flowgroup_fees, par, s, v, None)["flowGroup_fee_d_glstp"]
    assert year.columns.names == ["flowGroup", "limit", "side", "tier", "quantity"]
    assert values(year, ("f", "instant", "above", "1", "deviation"), ["p10", "p5"]) == [EMPTY, 16.0]
    assert values(year, ("f", "cumulative", "above", "1", "cost"), ["p10", "p5"]) == [100.0, EMPTY]
    co2 = output_frames(co2_fees, par, s, v, None)["group_fee_d_glstp"]
    assert list(co2.columns) == [("g", limit, "above", "1", q) for limit in ("annual", "cumulative") for q in ("deviation", "cost")]
    assert values(co2, ("g", "annual", "above", "1", "deviation"), ["p10", "p5"]) == [10.0, EMPTY]
    assert values(co2, ("g", "cumulative", "above", "1", "cost"), ["p10", "p5"]) == [EMPTY, 200.0]


def test_fees_of_profiles_with_and_without_reserve() -> None:
    """The fee of u counts its reserve: 1 of the 4 MW beyond the profile, a quarter of the cost; a step without a deviation has the reserve itself (0) as its
    cost.  w's fee counts none: no columns for it.  A year of 4 MW in (p10, t1) is 4·2 / 0.5 = 16."""
    u, w = "u\x1felec\x1fwind", "w\x1felec\x1fwind"
    v = SimpleNamespace(priced_limits=_fees(
        _fee_row("profile", "step", u, "p10", "t1", 4.0, 40.0, reserve=1.0), _fee_row("profile", "step", u, "p10", "t2", 0.0, 0.0, reserve=0.0),
        _fee_row("profile", "step", w, "p10", "t1", 2.0, 20.0)))
    tables = output_frames(profile_fees, parameters(), SimpleNamespace(dt_realize_dispatch=STEPS), v, None)
    step, year = tables["profile_fee_dt_eefstp"], tables["profile_fee_d_eefstp"]
    of_u, of_w = ("u", "elec", "wind", "above", "1"), ("w", "elec", "wind", "above", "1")
    assert list(step.columns) == [(*of_u, q) for q in ("deviation", "cost", "reserve_deviation", "reserve_cost")] + [(*of_w, q) for q in ("deviation", "cost")]
    assert values(step, (*of_u, "reserve_cost")) == [10.0, 0.0, EMPTY] and values(step, (*of_w, "cost")) == [20.0, EMPTY, EMPTY]
    assert values(year, (*of_u, "deviation"), ["p10", "p5"]) == [16.0, EMPTY] and values(year, (*of_u, "reserve_deviation"), ["p10"]) == [4.0]
    assert values(year, (*of_u, "reserve_cost"), ["p10"]) == [20.0]


# ---------------------------------------------------------------------------
# CO2, reserves, inertia, markets, capacities

def test_co2_of_scenario_paths() -> None:
    """1, 2 and 4 Mt a year in p10, p5 and p7 which stand for 2, 1 and 1 years.  p10 is on both paths, p5 on *low*, p7 on *high*: 4 and 6 Mt.
    Paths with the same realized periods are one: the total 8."""
    r = SimpleNamespace(emissions_co2_d=pd.Series([1e6, 2e6, 4e6], index=PERIODS), group_co2_d=pd.DataFrame({"g": [1.0, 2.0, 4.0]}, index=PERIODS).rename_axis("group", axis=1),
                        process_emissions_co2_d=pd.DataFrame([[1.0], [None], [4.0]], index=PERIODS, dtype=float,
                                                             columns=pd.MultiIndex.from_tuples([("unit", "u", "coal", "n")], names=["type", "process", "commodity", "node"])))
    par = SimpleNamespace(years_represented_d=pd.Series([2.0, 1.0, 1.0], index=PERIODS))
    paths = [("p10", "low"), ("p5", "low"), ("p10", "high"), ("p7", "high")]
    s = SimpleNamespace(d_leaf=members(paths, "period", "leaf"), d_realized_period=PERIODS)
    tables = output_frames(CO2, par, s, None, r)
    total = tables["CO2__"]
    assert total.columns.name == "path" and total.index.name == "param_CO2" and total.loc["CO2 [Mt]"].to_dict() == {"low": 4.0, "high": 6.0}
    assert by_period(tables["CO2_d"], "model_wide") == {"p10": 1e6, "p5": 2e6, "p7": 4e6} and tables["CO2_d"].columns.name == "scope"
    assert by_period(tables["process_co2_d_eee"], ("unit", "u", "coal", "n")) == {"p10": 1.0, "p5": 0.0, "p7": 4.0}
    s.d_realized_period = PERIODS[:1]
    total = output_frames(CO2, par, s, None, r)["CO2__"]
    assert total.columns.name == "scope" and total.loc["CO2 [Mt]"].to_dict() == {"model_wide": 8.0}


def test_prices_of_co2_caps() -> None:
    """The annual price is -dual over the solve's own factor (-(-20) / 2 = 10); the cumulative one -dual on the realized periods."""
    v = SimpleNamespace(dual_co2_max_annual=pd.DataFrame({"g": [-20.0, 0.0]}, index=PERIODS[:2]).rename_axis("group", axis=1),
                        dual_co2_max_cumulative=pd.DataFrame({"g": [-3.0, -4.0]}, index=PERIODS[1:]).rename_axis("group", axis=1))
    par, s = SimpleNamespace(inflation_factor_operations_solve=pd.Series([2.0, 4.0, 1.0], index=PERIODS)), SimpleNamespace(d_realized_period=PERIODS[:2])
    tables = output_frames(co2_duals, par, s, v, None)
    assert by_period(tables["co2_price_annual_d_g"], "g") == {"p10": 10.0, "p5": 0.0}
    assert by_period(tables["co2_price_cumulative_d_g"], "g") == {"p10": EMPTY, "p5": 3.0}


def test_co2_plan_of_an_upper_solve() -> None:
    """Rows and groups in the order of the report, the parameters in their own; one that no group has (*limit_cumulative*) has no column."""
    rows = [("up", "p10", "t2", "h", "planned", 5.0), ("up", "p10", "t2", "g", "planned", 7.0), ("up", "p10", "t1", "h", "planned", 3.0),
            ("roll", "p10", "t1", "h", "limit", 4.0), ("roll", "p10", "t1", "h", "realised", 2.0), ("roll", "p10", "t1", "h", "limit_cumulative", None)]
    report = pl.DataFrame(rows, schema=["solve", "period", "time", "group", "parameter", "value"], orient="row")
    table = output_frames(co2_plan, None, None, SimpleNamespace(co2_plan_report=report), None)["group_co2_plan_dt_gp"]
    assert list(table.index) == [("up", "p10", "t2"), ("up", "p10", "t1"), ("roll", "p10", "t1")]
    assert list(table.columns) == [("h", "planned"), ("h", "realised"), ("h", "limit"), ("g", "planned")]
    assert values(table, ("h", "planned")) == [5.0, 3.0, EMPTY] and values(table, ("g", "planned")) == [7.0, EMPTY, EMPTY]


def test_reserves_of_a_built_in_storage_with_two_processes() -> None:
    """The charging and the discharging unit of S are one provider: 1 + 2; a step where only one has a value counts it, one without any is empty."""
    held = dt({("in", "r", "up", "elec"): [1.0, None, None], ("u", "r", "up", "elec"): [9.0] * 3, ("out", "r", "up", "elec"): [2.0, 5.0, None]},
              "process", "reserve", "updown", "node")
    s = SimpleNamespace(storage_flow=members([("S", "in"), ("S", "out")], "storage", "process"), process_unit=members(["in", "u", "out"], "process"),
                        process_connection=members([], "process"))
    r = SimpleNamespace(reserves_dt=held, reserves_d=held.iloc[:2].droplevel("time").iloc[:1])
    v = SimpleNamespace(dual_reserve_balance=dt({}, "reserve"))
    table = output_frames(reserves, None, s, v, r)["process_reserve_upDown_node_dt_eppe"]
    assert table.columns.names == ["process", "reserve", "updown", "node"]
    assert values(table, ("S", "r", "up", "elec")) == [3.0, 5.0, EMPTY] and values(table, ("u", "r", "up", "elec")) == [9.0] * 3
    assert list(table.columns) == [("S", "r", "up", "elec"), ("u", "r", "up", "elec")]


def test_inertia_of_online_units_and_of_flows() -> None:
    """Unit g is online: 2 units of 100 MW x 5 s at elec = 1000 MWs; motor m has no online variable: its input flow 10, 20, 30 MW x 3 s.  The constants of the
    other row (for flows 9 s of g, for units online 7 s of m) count for neither.  Group b has no unit:
    no column for its inertia, and an empty largest flow; the largest into elec is g's 40, 50, 60 MW."""
    arcs = [("g", "g", "elec"), ("g", "coal", "g"), ("m", "elec", "m"), ("m", "m", "work")]
    s = SimpleNamespace(
        dt_realize_dispatch=STEPS, process_source_sink_alwaysProcess=members(arcs, "process", "source", "sink"), process_online=members(["g"], "process"),
        process_source=members([("g", "coal"), ("m", "elec")], "process", "source"), process_sink=members([("g", "elec"), ("m", "work")], "process", "sink"),
        groupInertia=members(["b", "a"], "group"), group_node=members([("a", "elec"), ("b", "coal_yard"), ("a", "coal")], "group", "node"))
    rows = pd.Index(["inertia_constant", "inertia_constant_online"], name="param")
    par = SimpleNamespace(
        entity_unitsize=pd.Series({"g": 100.0, "m": 1.0}).rename_axis("entity"),
        process_source=pd.DataFrame([[0.0, 3.0], [0.0, 7.0]], index=rows, columns=s.process_source),
        process_sink=pd.DataFrame([[9.0, 0.0], [5.0, 0.0]], index=rows, columns=s.process_sink))
    flows = {arcs[0]: [40.0, 50.0, 60.0], arcs[1]: [100.0] * 3, arcs[2]: [10.0, 20.0, 30.0], arcs[3]: [1.0] * 3}
    r = SimpleNamespace(process_online_dt=dt({"g": [2.0, 2.0, 0.0]}, "process"), flow_dt=dt(flows, "process", "source", "sink"))
    tables = output_frames(inertia_results, par, s, None, r)
    by_unit = tables["nodeGroup_unit_node_inertia_dt_gee"]
    assert {c: values(by_unit, c) for c in by_unit.columns} == {("a", "m", "elec"): [30.0, 60.0, 90.0], ("a", "g", "elec"): [1000.0, 1000.0, 0.0]}
    assert list(by_unit.columns)[0] == ("a", "m", "elec")            # the inertia at sources first
    whole, largest = tables["nodeGroup_inertia_dt_g"], tables["nodeGroup_inertia_largest_flow_dt_g"]
    assert list(whole.columns) == ["a"] and values(whole, "a") == [1030.0, 1060.0, 90.0]
    assert list(largest.columns) == ["b", "a"] and values(largest, "a") == [40.0, 50.0, 60.0] and values(largest, "b") == [EMPTY] * 3


def test_market_tables_keep_the_order_of_the_report() -> None:
    schedule = pl.DataFrame([("id", "flow", "u", "u", "elec", "p10", "t2", 5.0), ("da", "flow", "u", "u", "elec", "p10", "t1", 4.0), ("da", "flow", "a", "a", "elec", "p10", "t1", None),
                             ("da", "online", "u", None, None, "p10", "t1", 1.0)],
                            schema=["stage", "kind", "process", "source", "sink", "period", "time", "value"], orient="row").with_columns(
        reserve=pl.lit(None, pl.String), upDown=pl.lit(None, pl.String), node=pl.lit(None, pl.String))
    tables = output_frames(market_results, None, None, SimpleNamespace(market={"schedule": schedule, "imbalance": None, "prices": None}), None)
    assert list(tables) == ["market_online_dt_e", "market_flow_dt_eee"]
    flow = tables["market_flow_dt_eee"]
    assert flow.index.names == ["solve", "period", "time"] and list(flow.index) == [("id", "p10", "t2"), ("da", "p10", "t1")]
    assert values(flow, ("u", "u", "elec")) == [5.0, 4.0] and values(flow, ("a", "a", "elec")) == [EMPTY, EMPTY]
    assert tables["market_online_dt_e"].columns.name == "process"


def _capacity_case(**sets) -> tuple:
    """u (10 MW a unit) invests 2 units in p10 and 1 in p5, and in a fan 1 more (its branches weighted) at p5; it retires 0.5 units in p5, and 1 unit
    of its built capacity there.  k has 7 MW and no decision."""
    def per(rows: int, **cells) -> pd.DataFrame:
        return pd.DataFrame(cells, index=PERIODS[:rows], dtype=float).rename_axis("entity", axis=1)

    par = SimpleNamespace(entity_unitsize=pd.Series({"u": 10.0, "k": 1.0, "S|state": 5.0}).rename_axis("entity"),
                          entity_pre_existing=per(2, u=[30.0, 30.0], k=[7.0, 7.0], **{"S|state": [8.0, 8.0]}))
    v = SimpleNamespace(invest=per(2, u=[2.0, 1.0]), invest_fan=per(2, u=[0.0, 1.0]), divest=per(2, u=[0.0, 0.5]), divest_fan=per(0), divest_built=per(2, u=[0.0, 1.0]))
    r = SimpleNamespace(entity_all_capacity=per(2, u=[50.0, 55.0], k=[7.0, 7.0], **{"S|state": [8.0, 8.0]}).rename_axis("process", axis=1))
    none = members([], "entity", "period_invest", "period")
    s = SimpleNamespace(**{**dict(
        process_unit=members(["u", "k"], "process"), node=members(["S|state"], "node"), node_state=members(["S|state"], "node"),
        storage_state_node=members([("S", "S|state")], "storage", "node"), storage_conversion={"S": 2.0}, d_realize_dispatch_or_invest=PERIODS[:2],
        ed_invest=members([("u", "p10"), ("u", "p5"), ("u", "p7")], "entity", "period"), ed_divest=members([("u", "p5")], "entity", "period"),
        edd_invest_commission=none, edd_invest_in_construction=none), **sets})
    r.invest_with_fan, r.divest_with_fan = per(2, u=[2.0, 2.0]), v.divest       # with the fan, as calc_costs gives them
    return par, s, v, r


def test_capacity_of_a_run_that_realizes_no_period() -> None:
    """Forecasts only: no period, no decision.  The table has the existing and the total capacity of the solve's periods; its first level is ``entity``."""
    par, s, v, r = _capacity_case(d_realize_dispatch_or_invest=PERIODS[:0], ed_invest=members([], "entity", "period"), ed_divest=members([], "entity", "period"))
    v.divest_built = v.divest_built.iloc[:0]
    table = output_frames(unit_capacity, par, s, v, r)["unit_capacity_ed_p"]
    assert list(table.index) == [("u", "p10"), ("u", "p5"), ("k", "p10"), ("k", "p5")] and table.index.names == ["entity", "period"]
    assert values(table, "existing") == [30.0, 30.0, 7.0, 7.0] and values(table, "total") == [50.0, 55.0, 7.0, 7.0]
    assert all(values(table, column) == [EMPTY] * 4 for column in ("invested", "in_construction", "divested"))
    stored = output_frames(storage_capacity, par, s, v, r)["storage_capacity_ed_p"]
    assert list(stored.index) == [("S", "p10"), ("S", "p5")] and stored.index.names == ["storage", "period"]


def test_capacity_table() -> None:
    table = output_frames(unit_capacity, *_capacity_case())["unit_capacity_ed_p"]
    assert list(table.index) == [("u", "p10"), ("u", "p5"), ("k", "p10"), ("k", "p5")] and table.index.names == ["unit", "period"]
    assert list(table.columns) == ["existing", "invested", "in_construction", "divested", "total"] and table.columns.name == "parameter"
    assert values(table, "existing") == [30.0, 30.0, 7.0, 7.0] and values(table, "total") == [50.0, 55.0, 7.0, 7.0]
    assert values(table, "invested") == [20.0, 20.0, EMPTY, EMPTY] and values(table, "in_construction") == [EMPTY] * 4
    # p5: 0.5 units of the existing and 1 of the built capacity; p10 has the 0 of the built capacity only
    assert values(table, "divested") == [0.0, 15.0, EMPTY, EMPTY]


def test_capacity_table_with_a_construction_time() -> None:
    """The decision of p10 (20 MW) comes online in p5 and is in construction in p10; that of p5 (20 MW with the fan) only after the run."""
    decided = dict(edd_invest_commission=members([("u", "p10", "p5"), ("u", "p5", "p9")], "entity", "period_invest", "period"),
                   edd_invest_in_construction=members([("u", "p10", "p10"), ("u", "p5", "p5")], "entity", "period_invest", "period"))
    table = output_frames(unit_capacity, *_capacity_case(**decided))["unit_capacity_ed_p"]
    assert values(table, "invested") == [EMPTY, 20.0, EMPTY, EMPTY] and values(table, "in_construction") == [20.0, 20.0, EMPTY, EMPTY]


def test_storage_capacity_in_its_own_unit() -> None:
    table = output_frames(storage_capacity, *_capacity_case())["storage_capacity_ed_p"]
    assert list(table.index) == [("S", "p10"), ("S", "p5")] and table.index.names == ["storage", "period"]
    assert values(table, "existing") == [4.0, 4.0] and values(table, "total") == [4.0, 4.0] and values(table, "invested") == [EMPTY, EMPTY]


def test_inertia_at_both_sides_of_a_process_at_one_node() -> None:
    """Process r takes 10 MW from elec (3 s) and gives 20 MW to it (5 s): 30 + 100 = 130 MWs, as in the inertia constraint of the model.  Unit o has online
    variables, 2 units of 10 MW, and 1 s and 4 s at elec: 2 x 10 x 5 = 100 MWs; and 2 s at the node work of the same group: 40."""
    arcs = [("r", "elec", "r"), ("r", "r", "elec"), ("o", "elec", "o"), ("o", "o", "elec"), ("o", "o", "work")]
    at_source, at_sink = members([("r", "elec"), ("o", "elec")], "process", "source"), members([("r", "elec"), ("o", "elec"), ("o", "work")], "process", "sink")
    s = SimpleNamespace(
        dt_realize_dispatch=STEPS, process_source_sink_alwaysProcess=members(arcs, "process", "source", "sink"),
        process_online=members(["o"], "process"), process_sink=at_sink,
        groupInertia=members(["a"], "group"), group_node=members([("a", "elec"), ("a", "work")], "group", "node"))
    rows = pd.Index(["inertia_constant", "inertia_constant_online"], name="param")       # equal without a split of the flows
    par = SimpleNamespace(entity_unitsize=pd.Series({"r": 1.0, "o": 10.0}).rename_axis("entity"),
                          process_source=pd.DataFrame([[3.0, 1.0]] * 2, index=rows, columns=at_source), process_sink=pd.DataFrame([[5.0, 4.0, 2.0]] * 2, index=rows, columns=at_sink))
    flows = {arc: [10.0] * 3 for arc in arcs} | {("r", "r", "elec"): [20.0] * 3}
    r = SimpleNamespace(process_online_dt=dt({"o": [2.0] * 3}, "process"), flow_dt=dt(flows, "process", "source", "sink"))
    tables = output_frames(inertia_results, par, s, None, r)
    by_unit = tables["nodeGroup_unit_node_inertia_dt_gee"]
    assert {c: values(by_unit, c) for c in by_unit.columns} == {
        ("a", "r", "elec"): [130.0] * 3, ("a", "o", "elec"): [100.0] * 3, ("a", "o", "work"): [40.0] * 3}
    assert values(tables["nodeGroup_inertia_dt_g"], "a") == [270.0] * 3


def test_yearly_averages_count_the_weights_of_the_steps() -> None:
    """Online 2, 1 units in p10 (2 h and 1 h, weights 1 and 3): (2·2 + 3·1·1) / (0.5 · 8760), as the hours of a year that the steps stand
    for.  The start-ups: (1 + 3·1) / 0.5 = 8."""
    s = SimpleNamespace(process_unit=members(["u", "w"], "process"), process_online=members(["u"], "process"))
    r = SimpleNamespace(process_online_dt=dt({"u": [2.0, 1.0, 0.0]}, "process"), process_startup_dt=dt({"u": [1.0, 1.0, 0.0]}, "process"))
    tables = output_frames(unit_online_and_startup, parameters(), s, None, r)
    assert list(tables["unit_online_dt_e"].columns) == ["u"]
    assert by_period(tables["unit_online_average_d_e"], "u") == approx({"p10": 7.0 / 4380.0, "p5": 0.0, "p7": EMPTY})
    assert by_period(tables["unit_startup_d_e"], "u") == approx({"p10": 8.0, "p5": 0.0, "p7": EMPTY})


def test_capacity_factors_of_a_unit_are_its_energy_of_a_year() -> None:
    """u (10 MW in p10, 20 in p5, none in p7) gives 5 MW for 2 h and 7 MW for 1 h of weight 3 in p10: (10 + 21) / 0.5 = 62 MWh a year, over 10 x
    8760; in p5 13 / 0.25 = 52 over 20 x 8760.  It takes twice that from two nodes, 3 and 1 parts, and nothing from a node without a flow.  z has no
    capacity.  Exactly the reported energy of the year over the capacity, to the last digit."""
    s = SimpleNamespace(process_unit=members(["u", "z"], "process"), process_source_sink=members([], "process", "source", "sink"),
                        process_sink=members([("u", "n"), ("z", "n"), ("c", "n")], "process", "sink"),
                        process_source=members([("u", "gas"), ("u", "oil"), ("u", "idle")], "process", "source"))
    flow = dt({("u", "u", "n"): [5, 7, 13], ("z", "z", "n"): [0, 0, 0], ("u", "gas", "u"): [7.5, 10.5, 19.5], ("u", "oil", "u"): [2.5, 3.5, 6.5],
               ("c", "m", "n"): [1, 1, 1]}, "process", "source", "sink")
    capacity = pd.DataFrame({"u": [10.0, 20.0, 0.0], "z": [0.0, 0.0, 0.0], "c": [1.0, 1.0, 1.0]}, index=PERIODS).rename_axis("process", axis=1)
    par, r = parameters(), SimpleNamespace(flow_dt=flow, entity_all_capacity=capacity)
    out = output_frames(unit_cf_outputNode, par, s, None, r)["unit_outputs_cf_d_ee"]
    taken = output_frames(unit_cf_inputNode, par, s, None, r)["unit_inputs_cf_d_ee"]
    assert list(out.columns) == [("u", "n"), ("z", "n")] and list(taken.columns) == [("u", "gas"), ("u", "oil"), ("u", "idle")]
    assert by_period(out, ("u", "n")) == approx({"p10": 62 / 87_600, "p5": 52 / 175_200, "p7": EMPTY})
    assert values(out, ("z", "n")) == [EMPTY] * 3
    assert by_period(taken, ("u", "gas")) == approx({"p10": 93 / 87_600, "p5": 78 / 175_200, "p7": EMPTY})
    assert by_period(taken, ("u", "oil")) == approx({"p10": 31 / 87_600, "p5": 26 / 175_200, "p7": EMPTY})
    assert by_period(taken, ("u", "idle")) == approx({"p10": 0.0, "p5": 0.0, "p7": EMPTY})
    a_year = output_frames(unit_outputNode, par, s, None, r)["unit_outputNode_d_ee"][("u", "n")]
    assert [out.loc[d, ("u", "n")] for d in ("p10", "p5")] == [a_year["p10"] / (10.0 * 8760.0), a_year["p5"] / (20.0 * 8760.0)]


def _look_ahead() -> tuple[pd.MultiIndex, SimpleNamespace]:
    """The steps of a single solve and its parameters: it realizes :data:`STEPS` and sees a step of 4 h in p7 ahead of them."""
    steps = STEPS.append(pd.MultiIndex.from_tuples([("p7", "t1")], names=STEPS.names))
    par = parameters()
    par.step_duration, par.timestep_weight = pd.Series([2.0, 1.0, 1.0, 4.0], index=steps), pd.Series([1.0, 3.0, 1.0, 1.0], index=steps)
    return steps, par


def test_curtailment_of_a_solve_that_looks_ahead() -> None:
    """The potential has the look-ahead step, the flow does not.  Curtailed: 10 - 8, 20 - 20, 30 - 25 MW at the realized steps, 2 x 2 / 0.5 = 8 and
    5 / 0.25 = 20 MWh a year; the potential (10 x 2 + 20 x 3) / 0.5 = 160 and 30 / 0.25 = 120 MWh.  Nothing in p7."""
    steps, par = _look_ahead()
    s = SimpleNamespace(process_VRE=members(["pv"], "process"), process_sink=members([("pv", "n")], "process", "sink"))
    potential = dt({("pv", "n"): [10, 20, 30, 40]}, "process", "node", rows=steps)
    flow = dt({("pv", "pv", "n"): [8, 20, 25]}, "process", "source", "sink")
    r = SimpleNamespace(flow_dt=flow, flow_floor_dt=flow * 0.0, potentialVREgen_dt=potential, potentialVREgen_floor_dt=potential * 0.0)
    tables = output_frames(unit_VRE_curtailment_and_potential, par, s, None, r)
    pv = ("pv", "n")
    for name, expected in (("unit_curtailment_outputNode_dt_ee", [2, 0, 5]), ("unit_VRE_potential_outputNode_dt_ee", [10, 20, 30]),
                           ("unit_curtailment_share_outputNode_dt_ee", [0.2, 0, 5 / 30])):
        assert list(tables[name].index) == list(STEPS) and values(tables[name], pv) == pytest.approx(expected), name
    for name, expected in (("unit_curtailment_outputNode_d_ee", {"p10": 8, "p5": 20, "p7": 0}),
                           ("unit_VRE_potential_outputNode_d_ee", {"p10": 160, "p5": 120, "p7": 0}),
                           ("unit_curtailment_share_outputNode_d_ee", {"p10": 0.05, "p5": 1 / 6, "p7": 0})):
        assert by_period(tables[name], pv) == approx(expected), name


def test_capacity_factor_of_a_connection_in_a_solve_that_looks_ahead() -> None:
    """|10| x 2 h + |-20| x 1 h x 3 (its weight) = 80 MWh of 100 MW in 0.5 of a year, 30 MWh in 0.25; 0 in the look-ahead period p7, as for the units."""
    _, par = _look_ahead()
    r = SimpleNamespace(connection_dt=dt({"c": [10, -20, 30]}, "process"),
                        entity_all_capacity=pd.DataFrame({"c": [100.0, 100.0, 100.0]}, index=PERIODS).rename_axis("process", axis=1))
    factor = output_frames(connection_cf, par, None, None, r)["connection_cf_d_e"]
    assert by_period(factor, "c") == approx({"p10": 80 / 100 / 4380, "p5": 30 / 100 / 2190, "p7": 0})
