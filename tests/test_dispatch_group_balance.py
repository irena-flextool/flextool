"""The dispatch stack meets the demand line at every step.

A nodeGroup dispatch draws the flows across the group's boundary; what happens inside the group must be in it too,
or the stacked area and the demand line part.  Fixture (the numbers of the review's hand balance at one step of
``coal_wind_ev`` with group {west, ev_battery}, plus a second step with excess load and EV demand):

group g = {west, ev_battery}; ev_battery is a storage node (``node_is_the_storage``); ev_charger takes from west and
delivers to ev_battery (efficiency 0.9) — a unit wholly inside the group.

====================  =========  =========
step                  t1         t2
====================  =========  =========
wind_plant -> west    553.667    405
coal_plant -> west    0          100
ev_charger <- west    -46.667    -10        (unit_inputNode, stored negative)
ev_charger -> ev_b.   42.0       9.0        (= input x 0.9)
inflow west           -507       -490
inflow ev_battery     0          -20
slack down west       0          5          (west: 405 + 100 - 10 - 490 - 5 = 0)
====================  =========  =========

Hand derivation of the stack:
- internal_losses = charger output - charger input = 42.0 - 46.667 = -4.667 (t1); 9 - 10 = -1 (t2)
- ev_battery takes in 42.0 + 0 = 42 (t1, ``ev_battery charge`` = -42); 9 - 20 = -11 (t2, gives 11:
  ``ev_battery discharge`` = 11)
- ExcessLoad = -5 at t2
- stack t1: 553.667 + 0 - 4.667 - 42 = 507 = demand (507 + 0)
- stack t2: 405 + 100 - 1 + 11 - 5 = 510 = demand (490 + 20)
Node ev_battery alone: charger 42 / 9, charge -42 / discharge 11: stack 0 / 20 = demand 0 / 20.
Node west alone: 553.667 - 46.667 = 507; 405 + 100 - 10 - 5 = 490 = demand.
"""
import pandas as pd
import polars as pl
import pytest

from flextool.result_table import ResultTable
from flextool.scenario_comparison.data_models import DispatchMappings, TimeSeriesResults
from flextool.scenario_comparison import dispatch_data
from tests._support.result_frames import frame, members, table

SCEN = "s"
GROUP = "g"
STEPS = pd.MultiIndex.from_tuples([("p", "t1"), ("p", "t2")], names=["period", "time"])


def prepare_dispatch_data(*args, **kwargs) -> tuple:
    """The flows (a DataFrame) and the demand (a Series) of ``dispatch_data.prepare_dispatch_data``."""
    return tuple(None if made is None else frame(made) for made in dispatch_data.prepare_dispatch_data(*args, **kwargs))


def prepare_node_dispatch_data(*args, **kwargs) -> tuple:
    """The flows (a DataFrame) and the demand (a Series) of ``dispatch_data.prepare_node_dispatch_data``."""
    return tuple(None if made is None else frame(made) for made in dispatch_data.prepare_node_dispatch_data(*args, **kwargs))


def _frame(columns: dict[tuple, list[float]], names: list[str]) -> ResultTable:
    cols = pd.MultiIndex.from_tuples([(SCEN, *k) for k in columns], names=["scenario", *names])
    return table(pd.DataFrame(list(zip(*columns.values())), index=STEPS, columns=cols))


def _results() -> TimeSeriesResults:
    res = TimeSeriesResults()
    res.unit_outputNode_dt_ee = _frame({
        ("wind_plant", "west"): [553.667, 405.0],
        ("coal_plant", "west"): [0.0, 100.0],
        ("ev_charger", "ev_battery"): [42.0, 9.0],
    }, ["unit", "node"])
    res.unit_inputNode_dt_ee = _frame({("ev_charger", "west"): [-46.667, -10.0]}, ["unit", "node"])
    res.node_inflow__dt = _frame({("west",): [-507.0, -490.0], ("ev_battery",): [0.0, -20.0]}, ["node"])
    res.node_slack_up_dt_e = _frame({("west",): [0.0, 0.0], ("ev_battery",): [0.0, 0.0]}, ["node"])
    res.node_slack_down_dt_e = _frame({("west",): [0.0, 5.0], ("ev_battery",): [0.0, 0.0]}, ["node"])
    res.storage_state_dt_e = _frame({("ev_battery",): [276.096, 265.0]}, ["storage"])
    return res


def _rows(rows: list[dict]) -> pl.DataFrame:
    return members(pd.DataFrame([{**r, "scenario": SCEN} for r in rows]))


def _mappings() -> DispatchMappings:
    m = DispatchMappings()
    m.dispatch_groups = _rows([{"group": GROUP}])
    m.group_node = _rows([{"group": GROUP, "node": "west"}, {"group": GROUP, "node": "ev_battery"}])
    m.not_in_aggregate_unit_to_node = _rows([
        {"group": GROUP, "process": "wind_plant", "unit": "wind_plant", "node": "west"},
        {"group": GROUP, "process": "coal_plant", "unit": "coal_plant", "node": "west"},
    ])
    m.process_fully_inside = _rows([{"group": GROUP, "process": "ev_charger"}])
    return m


def _stack(df: pd.DataFrame) -> list[float]:
    return df.drop(columns=[c for c in ("Curtailed",) if c in df.columns]).sum(axis=1).tolist()


def test_group_stack_meets_demand_with_inside_unit_storage_node_and_excess_load():
    df, demand = prepare_dispatch_data(_results(), _mappings(), SCEN, GROUP)
    assert df["internal_losses"].tolist() == pytest.approx([-4.667, -1.0])
    assert df["ev_battery charge"].tolist() == pytest.approx([-42.0, 0.0])
    assert df["ev_battery discharge"].tolist() == pytest.approx([0.0, 11.0])
    assert df["ExcessLoad"].tolist() == pytest.approx([0.0, -5.0])
    assert demand.tolist() == pytest.approx([507.0, 510.0])
    assert _stack(df) == pytest.approx([507.0, 510.0])


def test_node_stacks_meet_demand():
    res = _results()
    battery, battery_demand = prepare_node_dispatch_data(res, SCEN, "ev_battery")
    assert battery["ev_battery charge"].tolist() == pytest.approx([-42.0, 0.0])
    assert battery["ev_battery discharge"].tolist() == pytest.approx([0.0, 11.0])
    assert battery_demand.tolist() == pytest.approx([0.0, 20.0])
    assert _stack(battery) == pytest.approx([0.0, 20.0])
    west, west_demand = prepare_node_dispatch_data(res, SCEN, "west")
    assert west["ExcessLoad"].tolist() == pytest.approx([0.0, -5.0])
    assert west_demand.tolist() == pytest.approx([507.0, 490.0])
    assert _stack(west) == pytest.approx([507.0, 490.0])


def test_a_built_in_storage_is_not_taken_as_a_storage_node():
    """A built-in storage named like its node: its flows are drawn from storage_node_flow_dt_ee, and the node gets no
    second storage column (its balance holds without one)."""
    res = TimeSeriesResults()
    res.unit_outputNode_dt_ee = _frame({("pv", "n"): [10.0, 0.0]}, ["unit", "node"])
    res.storage_node_flow_dt_ee = _frame({("n", "n"): [-4.0, 6.0]}, ["storage", "node"])
    res.storage_state_dt_e = _frame({("n",): [4.0, -2.0]}, ["storage"])
    res.node_inflow__dt = _frame({("n",): [-6.0, -6.0]}, ["node"])
    df, demand = prepare_node_dispatch_data(res, SCEN, "n")
    assert sorted(df.columns) == ["n charge", "n discharge", "pv"]
    assert demand.tolist() == pytest.approx([6.0, 6.0])
    assert _stack(df) == pytest.approx([6.0, 6.0])


@pytest.mark.parametrize("banded, bands", [
    ({"link": "link", "link (storage)": "link"}, {"links import": [8.0, 1.0]}),
    ({"link": "link"}, {"links import": [3.0, 5.0], "link discharge": [5.0, 0.0], "link charge": [0.0, -4.0]}),
    ({"link (storage)": "link"}, {"links import": [5.0, 0.0], "links export": [0.0, -4.0], "link import": [3.0, 5.0]})])
def test_a_storage_and_a_connection_of_one_name_in_a_flow_group(banded, bands):
    """The connection link brings 3 and 5 MW to node west, the storage link gives 5 and takes 4: the band *links* has the flows of its members, and the
    other is drawn by itself.  The storage's own name stands in the level ``connection``."""
    res = TimeSeriesResults()
    res.connection_leftward_dt_eee = _frame({("link", "west"): [3.0, 5.0]}, ["process", "node"])
    res.storage_node_flow_dt_ee = _frame({("link", "west"): [5.0, -4.0]}, ["storage", "node"])
    res.node_inflow__dt = _frame({("west",): [-8.0, -1.0]}, ["node"])
    m = DispatchMappings()
    m.dispatch_groups = _rows([{"group": GROUP}])
    m.group_node = _rows([{"group": GROUP, "node": "west"}])
    m.processGroup_Connection = _rows([{"group": GROUP, "group_aggregate": "links"}])
    m.processGroup_connection_to_node_members = _rows(
        [{"group": GROUP, "group_aggregate": "links", "process": name, "connection": own, "node": "west"} for name, own in banded.items()])
    if "link" not in banded:
        m.not_in_aggregate_connection_to_node = _rows([{"group": GROUP, "process": "link", "connection": "link", "node": "west"}])
    df, _ = prepare_dispatch_data(res, m, SCEN, GROUP)
    assert {name: values.tolist() for name, values in df.items()} == bands


def test_a_storage_whose_own_name_ends_as_a_storage_in_a_flow_group():
    """No unit or connection is called "Battery", so the storage "Battery (storage)" has its own name in every table."""
    name = "Battery (storage)"
    res = TimeSeriesResults()
    res.storage_node_flow_dt_ee = _frame({(name, "west"): [5.0, -4.0]}, ["storage", "node"])
    res.node_inflow__dt = _frame({("west",): [-5.0, 4.0]}, ["node"])
    m = DispatchMappings()
    m.dispatch_groups = _rows([{"group": GROUP}])
    m.group_node = _rows([{"group": GROUP, "node": "west"}])
    m.processGroup_Connection = _rows([{"group": GROUP, "group_aggregate": "links"}])
    m.processGroup_connection_to_node_members = _rows([{"group": GROUP, "group_aggregate": "links", "process": name, "connection": name, "node": "west"}])
    df, _ = prepare_dispatch_data(res, m, SCEN, GROUP)
    assert {column: values.tolist() for column, values in df.items()} == {"links import": [5.0, 0.0], "links export": [0.0, -4.0]}


def test_an_error_in_the_data_raises():
    """A dispatch-preparation error is an error, not an empty plot: the group-node table without its node
    column."""
    m = _mappings()
    m.group_node = _rows([{"group": GROUP, "member": "west"}])
    with pytest.raises(KeyError):
        prepare_dispatch_data(_results(), m, SCEN, GROUP)
