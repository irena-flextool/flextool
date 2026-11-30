"""Results of a built-in ``separate`` storage (ST-4b): its flow, flow-capacity and cost tables, under the storage's
name, and its flows in the node and group tables; its internal units appear in no table.

Model (``tests/model/test_separate_storage.py``'s builders, on ``tests/fixtures/tests.json`` alternative ``init``):
node ``elec``, unit ``cheap`` (10 CUR/MWh, available in t1 only), unit ``peak`` (100 CUR/MWh); storage ``S`` on
``elec``: E 100 MWh, C 20 MW (into the storage), D 15 MW (into elec), ``charge_efficiency`` 0.8,
``discharge_efficiency`` 0.75, one existing unit, empty at the start.

H1 (two 1-h steps, elec [0, -80]) with ``fixed_cost_energy`` 2 CUR/kWh/a, ``fixed_cost_charge`` and
``fixed_cost_discharge`` 1 CUR/kW/a and ``other_operational_cost`` 2 CUR/MWh on the discharge (the flows stay H1's);
group ``g`` (``print_dispatch`` yes) holds ``elec``:
- t1: charge 20 into the storage, drawing 20 / 0.8 = 25 from elec (charge loss 5); t2: 15 into elec, drawing
  15 / 0.75 = 20 from the storage (discharge loss 5).  No self discharge.
- flow capacity: part charge 20 MW, part discharge 15 MW (existing and total).
- node elec: From storages [0, 15], To storages [-25, 0]; no unit flows of S.
- group g: from_storage S [0, 15] MWh, to_storage S [-25, 0] MWh.
- costs (annualized, M CUR/a): fixed cost pre-existing = (100 MWh × 2 + 20 MW × 1 + 15 MW × 1) × 1000 / 1e6 =
  0.235, one row for S; the other operational costs are 25 × 10 + 65 × 100 + 15 × 2 = 6780 CUR.
"""
from __future__ import annotations

import pytest

from tests.engine._unit_db import b64
from tests.model.test_separate_storage import H1_BASE, SIZES, _separate
from tests.model.test_round_trip_storage import _base
from tests.process_outputs.test_round_trip_tables import _OUT, _RUNS, _outputs, _steps, _table


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()
    _OUT.clear()


def _h1(tmp_path_factory):
    group = [["group", "g", None], ["group__node", ["g", "elec"], None]]
    return _outputs(tmp_path_factory, "sep_h1", _base(**H1_BASE),
                    _separate(**SIZES, fixed_cost_energy=2.0, fixed_cost_charge=1.0, fixed_cost_discharge=1.0,
                              other_operational_cost=2.0),
                    group, [["group", "g", "print_dispatch", b64("yes", "str")]])


@pytest.mark.solver
def test_storage_flow_tables(tmp_path_factory) -> None:
    folder = _h1(tmp_path_factory)
    flows = _table(folder, "storage_flow_dt_ep")
    assert sorted(set(flows.columns.get_level_values("storage"))) == ["S"]
    expected = {"charge": [20.0, 0.0], "discharge": [0.0, 15.0], "charge_loss": [5.0, 0.0],
                "discharge_loss": [0.0, 5.0], "self_discharge": [0.0, 0.0]}
    for parameter, values in expected.items():
        assert _steps(flows[("S", parameter)]) == pytest.approx(values, abs=1e-6), parameter
    capacity = _table(folder, "storage_flow_capacity_ed_p")
    assert capacity.index.names[:2] == ["storage", "part"]
    for part, size in (("charge", 20.0), ("discharge", 15.0)):
        row = capacity.xs(("S", part), level=("storage", "part")).iloc[0]
        assert (row["existing"], row["total"]) == pytest.approx((size, size)), part


@pytest.mark.solver
def test_node_and_group_tables_show_the_storage(tmp_path_factory) -> None:
    folder = _h1(tmp_path_factory)
    node = _table(folder, "node_dt_ep")
    assert _steps(node[("elec", "From storages")]) == pytest.approx([0.0, 15.0], abs=1e-6)
    assert _steps(node[("elec", "To storages")]) == pytest.approx([-25.0, 0.0], abs=1e-6)
    # The units' own flows at elec are cheap's and peak's only.
    assert _steps(node[("elec", "From units")]) == pytest.approx([25.0, 65.0], abs=1e-6)
    assert _steps(node[("elec", "To units")]) == pytest.approx([0.0, 0.0], abs=1e-9)
    group = _table(folder, "nodeGroup_flows_dt_gpe")
    assert _steps(group[("g", "from_storage", "S")]) == pytest.approx([0.0, 15.0], abs=1e-6)
    assert _steps(group[("g", "to_storage", "S")]) == pytest.approx([-25.0, 0.0], abs=1e-6)


@pytest.mark.solver
def test_storage_costs_include_both_units(tmp_path_factory) -> None:
    folder = _h1(tmp_path_factory)
    costs = _table(folder, "cost_storage_annualized_d_ec")
    assert costs.index.get_level_values("storage").unique().tolist() == ["S"]
    row = costs.xs("S", level="storage").iloc[0]
    assert float(row["fixed cost pre-existing"]) == pytest.approx(0.235, rel=1e-9)
    assert float(row["other operational"]) > 0.0
    total = _table(folder, "costs_dt_p")
    column = [c for c in total.columns if (c[-1] if isinstance(c, tuple) else c) == "other operational"]
    assert float(total[column].to_numpy().sum()) == pytest.approx(25.0 * 10.0 + 65.0 * 100.0 + 30.0, rel=1e-9)


@pytest.mark.solver
def test_no_internal_entity_in_any_table(tmp_path_factory) -> None:
    from flextool.lean_parquet import read_lean_parquet

    folder = _h1(tmp_path_factory)
    for path in sorted(folder.glob("*.parquet")):
        df = read_lean_parquet(path)
        labels = {str(x) for axis in (df.index, df.columns) for level in range(axis.nlevels)
                  for x in axis.get_level_values(level)}
        assert not {x for x in labels if x.startswith("S|")}, path.name


@pytest.mark.solver
def test_results_database_has_the_storage_flows(tmp_path_factory) -> None:
    from flextool.update_flextool.db_handle import open_database_mapping

    _h1(tmp_path_factory)
    with open_database_mapping(_OUT["sep_h1_url"]) as db:
        for name in ("flow_t", "flow_capacity"):
            values = db.find_parameter_values(entity_class_name="storage", parameter_definition_name=name)
            assert [v["entity_byname"] for v in values] == [("S",)], name
        names = {e["name"] for cls in ("node", "unit") for e in db.find_entities(entity_class_name=cls)}
        assert not {n for n in names if n.startswith("S|")}
