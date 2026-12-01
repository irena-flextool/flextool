"""Reserve results of a built-in storage (ST-5c, D59): the storage's reserve is in the process reserve tables under the
storage's name (a ``separate`` storage's two units summed) and in ``results.sqlite`` (``storage__reserve__upDown__node``).

Model: ``tests/model/test_storage_reserves.py``'s R1 (elec -50 met by cheap; S half full; reservation 30 for separate,
20 for round_trip; max_share 1), over two steps (the outputs of a one-step run with a storage fail in
``calc_storage_vre``, a separate problem).  In the first step, separate: the discharging unit holds 15 and the charging
unit 15 (its whole draw), so S holds 30.  Round_trip: its connection holds 20.  Reliability 1, so the counted reserve is
the same.  The period average is the steps' mean (1-h steps of equal weight).
"""
from __future__ import annotations

import pytest

from tests.model.test_round_trip_storage import R1_SIZES, _base, _round_trip
from tests.model.test_separate_storage import SIZES, _separate
from tests.model.test_storage_reserves import STORAGE, _group, _join, _provider
from tests.process_outputs.test_round_trip_tables import _OUT, _RUNS, _outputs, _table

pytestmark = pytest.mark.solver

CASES = {
    "separate": (lambda: _separate(**SIZES, charge_discharge_method="simultaneous_allowed", storage_state_start=0.5,
                                   other_operational_cost=1.0), 30.0),
    "round_trip": (lambda: _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5,
                                       other_operational_cost=1.0, charge_discharge_method="simultaneous_allowed"),
                   20.0),
}
INTERNAL = ("S|charge", "S|discharge", "S|flow", "S|state")
BASE = dict(steps=2, inflow=[-50.0, -50.0], cheap_avail=[1.0, 1.0], peak=False)


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()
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
                for cls in ("storage__reserve__upDown__node", "unit__reserve__upDown__node",
                            "connection__reserve__upDown__node")
                for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name)}
    assert {key for key in rows} == {("storage__reserve__upDown__node", ("S", "rs", "up", "elec"))}
