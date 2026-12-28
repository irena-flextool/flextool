"""Storage results in the ``storage_*`` tables, keyed by the storage's name (data version 85).

Hand-built model (on ``tests/fixtures/tests.json``, alternative ``init``; never a checked-in ``.sqlite``): one period
p2020, timeset ``2day`` cut to four 1-h steps t0001..t0004.  Node ``elec`` with demand 10 MW in every step; node
``bat`` holds storage ``bat_store`` (``node_is_the_storage``, a name other than its node's): ``unit_size_energy``
100 MWh, one existing unit, ``storage_state_start`` 0.5 (fix_start), ``fixed_cost_energy`` 2 CUR/kWh/a; unit ``dis``
bat -> elec, 1000 MW, efficiency 1, the only supply of ``elec``.

Hand values: the storage starts at 0.5 × 100 = 50 MWh and gives 10 MWh a step, so its state is 40, 30, 20, 10 MWh;
its energy capacity is 1 × 100 = 100 MWh existing and in total; its fixed cost is 100 MWh × 1000 kWh/MWh × 2
CUR/kWh/a = 200 000 CUR/a = 0.2 M CUR/a (the annualized table, line ``fixed cost pre-existing``).
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from tests.db_utils import storage_rows
from tests._support.result_frames import frames, given, table, tables
from tests.engine._unit_db import RunCache, b64, time_map, write_run_outputs

STEPS = ["t0001", "t0002", "t0003", "t0004"]
_RUNS = RunCache()
_OUT: dict[str, object] = {}


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _OUT.clear()


_STORE = storage_rows("bat", storage="bat_store", unit_size_energy=100.0, number_of_existing_storages=1.0,
                      storage_start_end_method="fix_start", storage_state_start=0.5, fixed_cost_energy=2.0,
                      pack=b64, described=True)
ENTITIES = [["node", "elec", None], ["node", "bat", None], *_STORE[0], ["unit", "dis", None],
            ["unit__inputNode", ["dis", "bat"], None], ["unit__outputNode", ["dis", "elec"], None]]
VALUES = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 4.0]]}, "map")],
          ["node", "elec", "node_type", b64("balance", "str")],
          ["node", "elec", "inflow", time_map({t: -10.0 for t in STEPS}, -10.0)],
          *_STORE[1],
          ["unit", "dis", "existing", b64(1000.0, "float")], ["unit", "dis", "efficiency", b64(1.0, "float")]]


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    """``(parquet folder, results.sqlite url)`` of the run, written once."""
    if not _OUT:
        steps, wf, scen = _RUNS.get(tmp_path_factory, alt="store_names", values=VALUES, base_chain=["init"],
                                    entities=ENTITIES, results=True)
        out = tmp_path_factory.mktemp("store_names_out")
        url = "sqlite:///" + (out / "results.sqlite").as_posix()
        _OUT["parquet"] = write_run_outputs(steps, wf, scen, out, write_methods=("parquet", "spinedb"),
                                            results_db_url=url)
        _OUT["url"] = url
    return _OUT["parquet"], _OUT["url"]


def _table(folder, name: str) -> pd.DataFrame:
    from tests._support.result_frames import read_lean_parquet

    df = read_lean_parquet(folder / f"{name}.parquet")
    return df.droplevel(0, axis=1) if df.columns.nlevels > 1 else df


@pytest.mark.solver
def test_storage_tables_are_keyed_by_the_storage(outputs) -> None:
    folder, _url = outputs
    state = _table(folder, "storage_state_dt_e")
    assert list(state.columns) == ["bat_store"]
    assert [float(state["bat_store"].xs(t, level="time").iloc[0]) for t in STEPS] == pytest.approx(
        [40.0, 30.0, 20.0, 10.0], abs=1e-6)
    capacity = _table(folder, "storage_capacity_ed_p")
    assert capacity.index.get_level_values("storage").unique().tolist() == ["bat_store"]
    row = capacity.xs("bat_store", level="storage").iloc[0]
    assert (row["existing"], row["total"]) == pytest.approx((100.0, 100.0))
    costs = _table(folder, "cost_storage_annualized_d_ec")
    assert costs.index.get_level_values("storage").unique().tolist() == ["bat_store"]
    assert float(costs.xs("bat_store", level="storage")["fixed cost pre-existing"].iloc[0]) == pytest.approx(0.2)
    # The node tables keep the node balance only: no storage table under the node's name, slack costs only.
    assert not (folder / "node_state_dt_e.parquet").exists() and not (folder / "node_capacity_ed_p.parquet").exists()
    # Both balance nodes (bat holds the storage) have a row; the battery covers the 40 MWh of demand from its 50 MWh,
    # so neither slack is used and both penalties are 0.
    node_costs = _table(folder, "cost_node_annualized_d_ec")
    assert sorted(node_costs.columns) == ["downward slack penalty", "upward slack penalty"]
    assert sorted(node_costs.index.tolist()) == [("p2020", "bat"), ("p2020", "elec")]
    assert (node_costs.to_numpy() == 0.0).all()


@pytest.mark.solver
def test_results_database_has_the_storage_class(outputs) -> None:
    from spinedb_api import from_database

    from flextool.update_flextool.db_handle import open_database_mapping

    _folder, url = outputs
    with open_database_mapping(url) as db:
        state = db.find_parameter_values(entity_class_name="storage", parameter_definition_name="state_t")
        assert [v["entity_byname"] for v in state] == [("bat_store",)]
        assert _leaves(from_database(state[0]["value"], state[0]["type"])) == pytest.approx(
            [40.0, 30.0, 20.0, 10.0], abs=1e-6)
        assert db.find_parameter_values(entity_class_name="storage", parameter_definition_name="capacity")
        assert not db.find_parameter_values(entity_class_name="node", parameter_definition_name="state_t")


def _leaves(value) -> list[float]:
    """The numbers of a (nested) Spine map, in order."""
    from spinedb_api import Map

    if isinstance(value, Map):
        return [x for v in value.values for x in _leaves(v)]
    return [float(value)]


def _internal_sets():
    """A made-up built-in storage ``S`` with its internal entities: its state node ``S|state`` and its connection
    ``S|flow`` (reserved names, ``|`` is not allowed in user names).  The hiding goes by name in every entity level,
    so the tables below also put ``S|flow`` in unit levels."""
    return SimpleNamespace(
        storage_state_node=pd.MultiIndex.from_tuples([("S", "S|state")], names=["storage", "node"]),
        storage_internal=pd.Index(["S|state", "S|flow"], name="entity"))


def test_internal_entities_are_hidden_and_reported_under_the_storage() -> None:
    """The internal entities of a built-in storage are in no table but the ``storage_*`` ones: hidden from plain
    and multi-level columns, from row levels, from Series and from the index-valued membership sets; the state
    reports under the storage."""
    from flextool.process_outputs.out_storage import by_storage, hide_internal_entities

    s = given(_internal_sets())
    dt = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    node_table = pd.DataFrame([[1.0, 2.0]] * 2, index=dt, columns=pd.Index(["n1", "S|state"], name="node"))
    flows = pd.DataFrame([[1.0, 2.0, 3.0]] * 2, index=dt, columns=pd.MultiIndex.from_tuples(
        [("u1", "n1"), ("S|flow", "n1"), ("u1", "S|state")], names=["unit", "node"]))
    capacity = pd.DataFrame([[10.0], [20.0]], columns=pd.Index(["total"], name="parameter"),
                            index=pd.MultiIndex.from_tuples([("c1", "p1"), ("S|flow", "p1")],
                                                            names=["connection", "period"]))
    series = pd.Series([1.0, 2.0], index=pd.Index(["n1", "S|state"], name="node"))
    group_node = pd.MultiIndex.from_tuples([("g", "n1"), ("g", "S|state")], names=["group", "node"])
    dispatch = pd.MultiIndex.from_tuples([("g", "u1", "u1", "n1"), ("g", "S|flow", "S|flow", "n1")],
                                         names=["group", "process", "unit", "node"])
    dc_connections = pd.Index(["c1", "S|flow"], name="connection")
    state = by_storage(table(pd.DataFrame([[5.0]] * 2, index=dt, columns=pd.Index(["S|state"], name="node"))), s)
    results = {"node_prices_dt_e": node_table, "unit_outputNode_dt_ee": flows, "connection_capacity_ed_p": capacity,
               "node_inflow__dt": series, "group_node": group_node,
               "nodeGroupDispatch__process__unit__to_node_Not_in_aggregate": dispatch,
               "connection_dc_power_flow": dc_connections, "storage_state_dt_e": state}
    results = tables(results)
    hide_internal_entities(results, s)
    results = frames(results)
    assert list(results["node_prices_dt_e"].columns) == ["n1"]
    assert list(results["unit_outputNode_dt_ee"].columns) == [("u1", "n1")]
    assert list(results["connection_capacity_ed_p"].index) == [("c1", "p1")]
    assert list(results["node_inflow__dt"].index) == ["n1"]
    assert list(results["group_node"]) == [("g", "n1")]
    assert results["group_node"].names == ["group", "node"]
    assert list(results["nodeGroupDispatch__process__unit__to_node_Not_in_aggregate"]) == [("g", "u1", "u1", "n1")]
    assert list(results["connection_dc_power_flow"]) == ["c1"]
    assert list(results["storage_state_dt_e"].columns) == ["S"]
    assert results["storage_state_dt_e"].columns.name == "storage"


def test_the_debug_annuity_table_keeps_the_engine_names() -> None:
    """``entity_annuity_d_p`` (debug only) keeps the engine vocabulary, internal entities included; so does a
    ``storage_*`` table with an internal entity in another level."""
    from flextool.process_outputs.out_storage import hide_internal_entities

    s = given(_internal_sets())
    rows = pd.MultiIndex.from_tuples([("solve1", "p1")], names=["solve", "period"])
    annuity = pd.DataFrame([[1.0, 2.0]], index=rows, columns=pd.Index(["u1", "S|flow"], name="entity"))
    flow = pd.DataFrame([[3.0]], index=rows, columns=pd.MultiIndex.from_tuples([("S", "S|flow")],
                                                                                names=["storage", "unit"]))
    results = {"entity_annuity_d_p": annuity, "storage_flow_dt_ep": flow}
    results = tables(results)
    hide_internal_entities(results, s)
    results = frames(results)
    assert list(results["entity_annuity_d_p"].columns) == ["u1", "S|flow"]
    assert list(results["storage_flow_dt_ep"].columns) == [("S", "S|flow")]

