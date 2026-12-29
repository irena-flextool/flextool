"""Reserve results of a built-in storage: the storage's reserve is in the process reserve tables under the
storage's name and in ``results.sqlite`` (``storage__reserve__upDown``).

Model: ``tests/model/test_storage_reserves.py``'s R1 (elec -50 met by cheap; S half full; reservation 20; max_share 1),
over two steps.  In the first step its connection holds 20.  Reliability 1, so the counted reserve is the same.  The
period average is the steps' mean (1-h steps of equal weight).
"""
from __future__ import annotations

import json
import shutil

import pytest

from tests.model.test_round_trip_storage import R1_SIZES, _base, _round_trip
from tests.model.test_storage_reserves import STORAGE, UNIT, _group, _join, _provider
from tests.process_outputs.test_round_trip_tables import _OUT, _outputs, _table

pytestmark = pytest.mark.solver

CASES = {
    "round_trip": (lambda: _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                                       other_operational_cost=1.0, storage_method="round_trip_simultaneous_allowed"),
                   20.0),
}
INTERNAL = ("S|flow", "S|state")
BASE = dict(steps=2, inflow=[-50.0, -50.0], cheap_avail=[1.0, 1.0], peak=False)


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _OUT.clear()


def _folder(tmp_path_factory, method: str):
    storage, reservation = CASES[method]
    group = _join(_group(reservation=reservation), _provider(STORAGE, "S", max_share=1.0))
    return _outputs(tmp_path_factory, f"rs_tables_{method}", _base(**BASE), storage(), *group)


@pytest.mark.parametrize("method", list(CASES))
@pytest.mark.parametrize("table, level", [("process_reserve_upDown_node_dt_eppe", "process"),
                                          ("process_reserve_average_d_eppe", "process"),
                                          ("nodeGroup_reserve_provider_dt_eegee", "process")])
def test_storage_reserve_under_the_storage_name(tmp_path_factory, method, table, level) -> None:
    folder = _folder(tmp_path_factory, method)
    frame = _table(folder, table)
    processes = list(frame.columns.get_level_values(level))
    assert processes == ["S"], processes
    assert not any(name in INTERNAL for name in processes)
    steps = _table(folder, "process_reserve_upDown_node_dt_eppe").iloc[:, 0]
    if table == "process_reserve_average_d_eppe":
        assert float(frame.iloc[0, 0]) == pytest.approx(float(steps.mean()), abs=1e-6)
    else:
        assert float(frame.iloc[0, 0]) == pytest.approx(CASES[method][1], abs=1e-6)


@pytest.mark.parametrize("method", list(CASES))
def test_storage_reserve_in_the_results_database(tmp_path_factory, method) -> None:
    from flextool.update_flextool.db_handle import open_database_mapping

    _folder(tmp_path_factory, method)
    with open_database_mapping(_OUT[f"rs_tables_{method}_url"]) as db:
        rows = {(pv["entity_class_name"], tuple(pv["entity_byname"])): pv["parsed_value"]
                for name in ("reservation_t", "reservation_average")
                for cls in ("storage__reserve__upDown", "unit__reserve__upDown__node",
                            "connection__reserve__upDown__node")
                for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name)}
    assert {key for key in rows} == {("storage__reserve__upDown", ("S", "rs", "up"))}


def test_a_storage_and_a_unit_of_one_name_keep_their_reserves_apart(tmp_path_factory) -> None:
    """The storage is called ``cheap`` as the unit.  The requirement 42.5 takes all that both have: 0.02 x 1000 MW of the unit and the 22.5 MW of the
    storage's flow.  Each has its own column, and its own class in the results database, also in one that is written again from the parquet files."""
    from flextool.process_outputs.write_outputs import write_outputs
    from flextool.update_flextool.db_handle import open_database_mapping
    from tests.engine._unit_db import FLEXTOOL_ROOT

    def as_cheap(part):
        return json.loads(json.dumps(part).replace('"S"', '"cheap"'))

    storage, _ = CASES["round_trip"]
    group = _join(_group(reservation=42.5), _provider(UNIT, "cheap", max_share=0.02), _provider(STORAGE, "S", max_share=1.0))
    folder = _outputs(tmp_path_factory, "rs_one_name", _base(**BASE), as_cheap(storage()), *as_cheap(group))
    held = {"cheap": pytest.approx([20.0, 20.0], abs=1e-6), "cheap (storage)": pytest.approx([22.5, 22.5], abs=1e-6)}
    for name in ("process_reserve_upDown_node_dt_eppe", "nodeGroup_reserve_provider_dt_eegee"):
        table = _table(folder, name)
        assert dict(zip(table.columns.get_level_values("process"), table.to_numpy().T.tolist(), strict=True)) == held, name
    average = _table(folder, "process_reserve_average_d_eppe")
    assert average[("cheap (storage)", "rs", "up", "elec")].tolist() == pytest.approx([22.5], abs=1e-6)

    again = tmp_path_factory.mktemp("rs_one_name_again")
    shutil.copytree(folder, again / "output_parquet" / folder.name)
    url = "sqlite:///" + (again / "results.sqlite").as_posix()
    write_outputs(scenario_name=folder.name, output_location=str(again), subdir=folder.name, write_methods=["spinedb"], results_db_url=url,
                  output_config_path=str(FLEXTOOL_ROOT / "flextool" / "schemas" / "default_plots.yaml"),
                  fallback_output_location=str(again), read_parquet_dir=True)
    for database in (_OUT["rs_one_name_url"], url):
        with open_database_mapping(database) as db:
            found = {(value["entity_class_name"], tuple(value["entity_byname"])): value["parsed_value"]
                     for value in db.find_parameter_values(parameter_definition_name="reservation_average")}
        assert {key: next(iter(of_solve.values)).values for key, of_solve in found.items()} == {
            ("unit__reserve__upDown__node", ("cheap", "rs", "up", "elec")): pytest.approx([20.0], abs=1e-6),
            ("storage__reserve__upDown", ("cheap", "rs", "up")): pytest.approx([22.5], abs=1e-6)}


@pytest.mark.parametrize("units, storages, names", [
    (["cheap"], ["cheap"], {"cheap": "cheap (storage)"}),
    ([], ["Battery (storage)"], {"Battery (storage)": "Battery (storage)"}),
    (["Battery"], ["Battery (storage)"], {"Battery (storage)": "Battery (storage)"}),
    (["cheap"], ["cheap", "cheap (storage)"], {"cheap": "cheap (storage) (storage)", "cheap (storage)": "cheap (storage)"}),
    (["cheap", "cheap (storage)"], ["cheap"], {"cheap": "cheap (storage) (storage)"}),
    (["cheap", "cheap (storage)"], ["cheap", "cheap (storage)"],
     {"cheap": "cheap (storage) (storage)", "cheap (storage)": "cheap (storage) (storage) (storage)"})])
def test_every_provider_has_a_name_of_its_own(units, storages, names) -> None:
    """The k-th storage holds k MW and the k-th unit 10 k.  Each has one column, and the results database has it under its real name and class, with the sets of
    the run and with those of a replay.  The members of a flow group have the name of the tables in ``process`` and the storage's own in ``connection``."""
    from types import SimpleNamespace

    import polars as pl

    from flextool.process_outputs import write_spinedb as db
    from flextool.process_outputs.out_storage import hide_internal_entities, processes_by_storage
    from flextool.process_outputs.spinedb_replay import build_replay_s
    from flextool.result_table import ResultTable

    flows = [f"{name}|flow" for name in storages]
    rows = pl.DataFrame({"period": ["p1"], "time": ["t1"]})
    held = ResultTable.of_matrix(rows, pl.DataFrame({"process": [*flows, *units], "reserve": "r", "updown": "up", "node": "n"}),
                                 [[k + 1.0] for k in range(len(flows))] + [[10.0 * (k + 1)] for k in range(len(units))])
    text = {"schema": {"process": pl.String}}
    s = SimpleNamespace(
        process_unit=pl.DataFrame({"process": units}, **text), process_connection=pl.DataFrame({"process": flows}, **text),
        storage_flow=pl.DataFrame({"storage": storages, "process": flows}), storage_internal=pl.DataFrame({"entity": flows}),
        process_source=pl.DataFrame(schema={"process": pl.String, "source": pl.String}), process_sink=pl.DataFrame(schema={"process": pl.String, "sink": pl.String}),
        solve_period_time=rows.with_columns(solve=pl.lit("so")).select("solve", "period", "time"), solve_period=pl.DataFrame({"solve": ["so"], "period": ["p1"]}),
        solve_invest_period=pl.DataFrame(schema={"solve": pl.String, "period": pl.String}))
    table = processes_by_storage(held, s)
    assert dict(zip(table.columns["process"], table.values.row(0), strict=True)) == {
        **{names[storage]: k + 1.0 for k, storage in enumerate(storages)}, **{unit: 10.0 * (k + 1) for k, unit in enumerate(units)}}

    name = "process_reserve_upDown_node_dt_eppe"
    results = {name: table, "storage_flow_dt_ep": ResultTable.of_matrix(rows, pl.DataFrame({"storage": storages, "parameter": "charge"}), [[0.0]] * len(storages)),
               "unit_outputNode_dt_ee": ResultTable.of_matrix(rows, pl.DataFrame({"unit": units, "node": "n"}, schema={"unit": pl.String, "node": pl.String}),
                                                              [[0.0]] * len(units)),
               "node_prices_dt_e": ResultTable.of_matrix(s.solve_period_time, pl.DataFrame({"node": ["n"]}), [[0.0]])}
    for sets in (s, build_replay_s(results)):
        found = db.table_to_spine_maps(table, db.SPINEDB_OUTPUT_SPEC[name], db._Sets.of(sets), "so", table_name=name)
        assert {(kind, byname[0]): value.values[0].values[0].values[0] for kind, byname, value in found} == {
            **{("storage__reserve__upDown", storage): k + 1.0 for k, storage in enumerate(storages)},
            **{("unit__reserve__upDown__node", unit): 10.0 * (k + 1) for k, unit in enumerate(units)}}

    key = "nodeGroupDispatch__processGroup__process__connection__to_node"
    sets = {key: ResultTable.set_of(pl.DataFrame({"group": "g", "process": flows, "connection": flows, "node": "n"}))}
    hide_internal_entities(sets, s)
    assert sets[key].rows.select("process", "connection").rows() == [(names[storage], storage) for storage in storages]
