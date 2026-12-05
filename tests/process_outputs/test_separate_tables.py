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
  0.235, one row for S; its other operational cost is the discharge's 15 × 2 = 30 CUR in the 2 h of the run, so
  30 × 8760 / 2 / 1e6 = 0.1314 M CUR/a; the other operational costs of the run are 25 × 10 + 65 × 100 + 30 = 6780 CUR.
- the results database: S's ``flow_capacity`` categories are ``<part>__<column>``.

H3 / H4 (``test_separate_storage.py``): the flow-capacity table carries the invested and divested parts:
- H3 "charge on its own" (no existing; the charge invested on its own, the discharge tied to the energy): charge
  invested 40 / 3 = 13.33 MW, discharge invested 160 / 3 = 53.33 MW.
- H4 "separate" (one existing unit of 100 / 100 / 100, each part retired on its own): charge divested 260 / 3 = 86.67,
  discharge divested 90; totals 40 / 3 and 10.
"""
from __future__ import annotations

import pandas as pd
import pytest

from tests.engine._unit_db import b64
from tests.model.test_round_trip_storage import R3_BASE, _base
from tests.model.test_separate_storage import H1_BASE, H3_CASES, H4_CASES, H4_FIXED, SIZES, _separate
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
    assert float(row["other operational"]) == pytest.approx(30.0 * 8760.0 / 2.0 / 1e6, rel=1e-9)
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
    from spinedb_api import from_database

    from flextool.update_flextool.db_handle import open_database_mapping

    _h1(tmp_path_factory)
    with open_database_mapping(_OUT["sep_h1_url"]) as db:
        for name in ("flow_t", "flow_capacity"):
            values = db.find_parameter_values(entity_class_name="storage", parameter_definition_name=name)
            assert [v["entity_byname"] for v in values] == [("S",)], name
        capacity = from_database(values[0]["value"], values[0]["type"])
        assert sorted(capacity.indexes) == ["charge__existing", "charge__total", "discharge__existing",
                                            "discharge__total"]
        names = {e["name"] for cls in ("node", "unit") for e in db.find_entities(entity_class_name=cls)}
        assert not {n for n in names if n.startswith("S|")}


def _capacity_rows(folder) -> dict[str, pd.Series]:
    capacity = _table(folder, "storage_flow_capacity_ed_p")
    return {part: capacity.xs(("S", part), level=("storage", "part")).iloc[0] for part in ("charge", "discharge")}


@pytest.mark.solver
def test_flow_capacity_of_parts_invested_on_their_own_and_tied(tmp_path_factory) -> None:
    # lifetime_method reinvest_automatic: the default before data version 86, which these cases were written for.
    folder = _outputs(tmp_path_factory, "sep_h3_charge_on_its_own", _base(**R3_BASE),
                      _separate(unit_size_energy=100.0, invest_method="invest_no_limit", lifetime_technical=20.0,
                                lifetime_method="reinvest_automatic",
                                charge_discharge_method="simultaneous_allowed", **H3_CASES["charge_on_its_own"][0]))
    rows = _capacity_rows(folder)
    for part, size in (("charge", 40.0 / 3.0), ("discharge", 160.0 / 3.0)):
        assert (float(rows[part]["invested"]), float(rows[part]["total"])) == pytest.approx((size, size),
                                                                                            rel=1e-6), part


@pytest.mark.solver
def test_flow_capacity_of_parts_retired_on_their_own(tmp_path_factory) -> None:
    folder = _outputs(tmp_path_factory, "sep_h4_separate", _base(**R3_BASE),
                      _separate(unit_size_energy=100.0, unit_size_charge=100.0, unit_size_discharge=100.0,
                                number_of_existing_storages=1.0, invest_method="retire_no_limit",
                                lifetime_technical=20.0,
                                lifetime_method="reinvest_automatic",
                                charge_discharge_method="simultaneous_allowed", **H4_FIXED,
                                **H4_CASES["separate"][0]))
    rows = _capacity_rows(folder)
    for part, divested, total in (("charge", 260.0 / 3.0, 40.0 / 3.0), ("discharge", 90.0, 10.0)):
        assert (float(rows[part]["existing"]), float(rows[part]["divested"]), float(rows[part]["total"])) == \
            pytest.approx((100.0, divested, total), rel=1e-6), part
