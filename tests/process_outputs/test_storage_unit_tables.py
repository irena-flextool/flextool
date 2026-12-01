"""Results of a built-in storage in its own unit of measure (ST-4c, D57): each quantity in the unit where it is
measured, labelled so.

Model: ``tests/model/test_storage_unit_conversion.py``'s U1 / U2 (``elec`` in MWh; ``S`` a hydrogen tank in kg,
``unit_conversion`` c = 1/30 MWh/kg; two 1-h steps, cheap in t1, elec [0, -1]; E 10 kg, empty at the start).

U1 ``separate`` (C 1 kg/h, D 1/60 MW, eta_c 0.7, eta_d 0.5): t1 charge 1 kg drawing c / 0.7 MWh; t2 discharge 1/60 MWh
taking 1 kg.
- charge [1, 0] kg/h (storage), discharge [0, 1/60] MW (node);
- charge_loss = drawn - charge * c = [c / 0.7 - c, 0] = [0.0142857, 0] MW (node, where it is drawn);
- discharge_loss = taken - discharge / c = [0, 1 - 0.5] = [0, 0.5] kg/h (storage, where it is taken);
- state [1, 0] kg; flow capacity: charge 1 kg/h, discharge 1/60 MW; storage capacity 10 kg.

U2 ``round_trip`` (F 1 kg/h, rte 0.81, so 0.9 each way): the engine's state node is in MWh (1/30 MWh stored); the
results are divided back by c:
- charge [1, 0] kg/h, discharge [0, 0.03] MW; charge_loss [c / 0.9 - c, 0] = [0.0037037, 0] MW;
  discharge_loss [0, 1 - 0.03 / c] = [0, 0.1] kg/h;
- state [1, 0] kg; flow capacity (part flow) 1 kg/h; storage capacity 10 kg.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from flextool.lean_parquet import read_lean_parquet_column_meta, read_lean_parquet_row_units
from tests.model.test_round_trip_storage import _base
from tests.model.test_storage_unit_conversion import C, C4, KG, U1, U1_BASE, U2, _storage
from tests.process_outputs.test_round_trip_tables import _OUT, _RUNS, _outputs, _steps, _table


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()
    _OUT.clear()


def _u1(tmp_path_factory):
    return _outputs(tmp_path_factory, "unit_u1", _base(**U1_BASE), _storage("separate", **U1, **KG))


def _u2(tmp_path_factory):
    return _outputs(tmp_path_factory, "unit_u2", _base(**U1_BASE), _storage("round_trip", **U2, **KG))


def _units(folder, table: str) -> dict[str, str]:
    return {k: v["unit"] for k, v in read_lean_parquet_column_meta(folder / f"{table}.parquet").items()
            if v["semantics"] != "dimension"}


U1_FLOWS = {"charge": [1.0, 0.0], "discharge": [0.0, 1.0 / 60.0], "charge_loss": [C / 0.7 - C, 0.0],
            "discharge_loss": [0.0, 0.5], "self_discharge": [0.0, 0.0]}
U2_FLOWS = {"charge": [1.0, 0.0], "discharge": [0.0, 0.03], "charge_loss": [C / 0.9 - C, 0.0],
            "discharge_loss": [0.0, 0.1], "self_discharge": [0.0, 0.0]}
FLOW_UNITS = {"charge": "kg/h", "discharge": "MW", "charge_loss": "MW", "discharge_loss": "kg/h",
              "self_discharge": "kg/h"}


@pytest.mark.solver
@pytest.mark.parametrize("case", ["u1", "u2"])
def test_storage_flows_in_the_unit_where_measured(tmp_path_factory, case) -> None:
    folder = (_u1 if case == "u1" else _u2)(tmp_path_factory)
    flows = _table(folder, "storage_flow_dt_ep")
    for parameter, values in (U1_FLOWS if case == "u1" else U2_FLOWS).items():
        assert _steps(flows[("S", parameter)]) == pytest.approx(values, abs=1e-9), parameter
    units = _units(folder, "storage_flow_dt_ep")
    for parameter, unit in FLOW_UNITS.items():
        assert units[str(("S", parameter))] == unit, parameter
    annual = _units(folder, "storage_flow_d_ep")
    assert (annual[str(("S", "charge"))], annual[str(("S", "discharge"))]) == ("kg/a", "MWh/a")


@pytest.mark.solver
@pytest.mark.parametrize("case", ["u1", "u2"])
def test_storage_state_and_capacity_in_the_storage_unit(tmp_path_factory, case) -> None:
    folder = (_u1 if case == "u1" else _u2)(tmp_path_factory)
    state = _table(folder, "storage_state_dt_e")
    assert _steps(state["S"]) == pytest.approx([1.0, 0.0], abs=1e-9)
    assert _units(folder, "storage_state_dt_e")[str("S")] == "kg"
    capacity = _table(folder, "storage_capacity_ed_p")
    assert float(capacity.xs("S", level="storage").iloc[0]["total"]) == pytest.approx(10.0)
    assert read_lean_parquet_row_units(folder / "storage_capacity_ed_p.parquet")["S"]["total"] == "kg"


@pytest.mark.solver
def test_flow_capacity_by_part_in_the_unit_where_measured(tmp_path_factory) -> None:
    u1, u2 = _u1(tmp_path_factory), _u2(tmp_path_factory)
    cap1 = _table(u1, "storage_flow_capacity_ed_p")
    assert float(cap1.xs(("S", "charge"), level=("storage", "part")).iloc[0]["total"]) == pytest.approx(1.0)
    assert float(cap1.xs(("S", "discharge"), level=("storage", "part")).iloc[0]["total"]) == pytest.approx(1 / 60)
    rows = read_lean_parquet_row_units(u1 / "storage_flow_capacity_ed_p.parquet")
    assert (rows["S / charge"]["total"], rows["S / discharge"]["total"]) == ("kg/h", "MW")
    cap2 = _table(u2, "storage_flow_capacity_ed_p")
    assert float(cap2.xs(("S", "flow"), level=("storage", "part")).iloc[0]["total"]) == pytest.approx(1.0)
    assert read_lean_parquet_row_units(u2 / "storage_flow_capacity_ed_p.parquet")["S / flow"]["total"] == "kg/h"


@pytest.mark.solver
def test_node_balance_stays_in_the_node_unit(tmp_path_factory) -> None:
    """elec's From / To storages are the draws and deliveries at elec, in MWh (U1: [-c / 0.7, 0] and [0, 1/60])."""
    node = _table(_u1(tmp_path_factory), "node_dt_ep")
    assert _steps(node[("elec", "To storages")]) == pytest.approx([-C / 0.7, 0.0], abs=1e-9)
    assert _steps(node[("elec", "From storages")]) == pytest.approx([0.0, 1.0 / 60.0], abs=1e-9)


def test_storage_unit_rule() -> None:
    """A storage takes its own unit, else its node's; a quantity measured at the node takes the node's (D57)."""
    from flextool import units_of_measure as uom
    from flextool.process_outputs._output_meta import UnitContext, entity_label

    ctx = UnitContext(node_units={"water": "m3"}, storage_nodes={"S": ("elec",), "T": ("water",)},
                      storage_units={"S": "kg"})
    kind = uom.UnitSourceKind.STORAGE
    assert entity_label("{R}", kind, "S", ctx) == "kg/h"
    assert entity_label("{R}", kind, uom.side_key("S", "charge"), ctx) == "kg/h"
    assert entity_label("{R}", kind, uom.side_key("S", "discharge"), ctx) == "MW"
    assert entity_label("{R}", kind, uom.side_key("S", "charge_loss"), ctx) == "MW"
    assert entity_label("{A}", kind, "T", ctx) == "m3"
    assert not UnitContext(storage_units={"S": "kg"}).is_default
    assert UnitContext.from_json(ctx.to_json()) == ctx


@pytest.mark.solver
def test_results_database_has_the_storage_unit(tmp_path_factory) -> None:
    from flextool.update_flextool.db_handle import open_database_mapping

    _u1(tmp_path_factory)
    with open_database_mapping(_OUT["unit_u1_url"]) as db:
        values = db.find_parameter_values(entity_class_name="storage", parameter_definition_name="unit_of_measure")
        assert [(v["entity_byname"], v["parsed_value"]) for v in values] == [(("S",), "kg")]


# ── Every divided-back result (D60): a round_trip storage in kg against its twin in MWh ─────────────────────────
#
# tests/model/test_storage_unit_conversion.py's twin (R3's load; c = 0.25 MWh/kg; amounts x c and prices / c by hand),
# with the investment limit binding (100 kg = 25 MWh of the 44.4 MWh the load would take) so that the investment
# dual is not 0, and a spilled inflow (0.4 kg/h = 0.1 MW on the down slack).  The retirement pair: one existing
# storage of 400 kg = 100 MWh that may retire, paying a fixed cost, needs 44.4 MWh and retires the rest.
# Each amount of the kg run is the MWh run's / 0.25; the investment dual (per unit of capacity) x 0.25.

def _kg_mwh(cut: dict, kg: dict, mwh: dict):
    from tests.model.test_storage_unit_conversion import TWIN_KG, TWIN_MWH

    return ({**TWIN_KG, **cut, **kg}, {**TWIN_MWH, **cut, **mwh})


INVEST_PAIR = _kg_mwh(dict(invest_cost_flow=None, invest_max_total=None, invest_method="invest_period"),
                      dict(invest_max_period=100.0, inflow=160.0), dict(invest_max_period=25.0, inflow=40.0))
RETIRE_PAIR = _kg_mwh(
    dict(invest_cost_energy=None, invest_cost_flow=None, invest_max_total=None, inflow=None, penalty_down=None,
         other_operational_cost=None, invest_method="retire_no_limit", number_of_existing_storages=1.0),
    dict(fixed_cost_energy=0.4), dict(fixed_cost_energy=1.6))
AMOUNT_TABLES = {"storage_capacity_ed_p": ("existing", "invested", "divested", "total"),
                 "storage_cohort_capacity_ed_p": ("capacity",), "storage_slack_down_dt_e": None,
                 "storage_slack_down_d_e": None, "storage_state_dt_e": None, "storage_flow_capacity_ed_p": None,
                 "storage_retirement_ed_p": None}


def _pair(tmp_path_factory, name: str, pair):
    from tests.model.test_round_trip_storage import R3_BASE

    return [_outputs(tmp_path_factory, f"{name}_{unit}", _base(**R3_BASE), _storage("round_trip", **storage))
            for unit, storage in zip(("kg", "mwh"), pair)]


def _numbers(folder, table: str, columns):
    path = folder / f"{table}.parquet"
    if not path.exists():
        return None
    frame = _table(folder, table)
    frame = frame[list(columns)] if columns else frame
    return frame.astype(float).fillna(0.0)


@pytest.mark.solver
@pytest.mark.parametrize("name, pair, nonzero", [
    ("div_invest", INVEST_PAIR, {"storage_capacity_ed_p": "invested", "storage_slack_down_dt_e": None,
                                 "storage_cohort_capacity_ed_p": "capacity"}),
    ("div_retire", RETIRE_PAIR, {"storage_capacity_ed_p": "divested", "storage_retirement_ed_p": None}),
])
def test_results_divided_back_to_the_storage_unit(tmp_path_factory, name, pair, nonzero) -> None:
    kg, mwh = _pair(tmp_path_factory, name, pair)
    for table, columns in AMOUNT_TABLES.items():
        a, b = _numbers(kg, table, columns), _numbers(mwh, table, columns)
        assert (a is None) == (b is None), table
        if a is None:
            continue
        assert a.shape == b.shape, table
        assert a.to_numpy() == pytest.approx(b.to_numpy() / C4, abs=1e-6), table
        if table in nonzero:
            col = nonzero[table]
            assert abs((a[col] if col else a).to_numpy()).max() > 1.0, table
    for table in nonzero:
        assert (kg / f"{table}.parquet").exists(), table


def test_investment_dual_per_storage_unit(monkeypatch) -> None:
    """The investment dual of a round_trip storage's state node (per MWh of the node's unit) is reported per kg:
    times c = 0.25 (2 CUR per MWh of capacity is 0.5 CUR per kg); a separate storage's state is in kg already."""
    import pandas as pd

    from flextool.process_outputs import out_ancillary

    period = pd.Index(["p2020"], name="period")
    monkeypatch.setattr(out_ancillary, "_synthesize_invest_dual", lambda v, par, s: pd.DataFrame(
        {"R|state": [2.0], "P|state": [2.0]}, index=period).rename_axis("entity", axis=1))
    s = SimpleNamespace(
        process_unit=["P|charge", "P|discharge"], process_connection=["R|flow"], node_state=["R|state", "P|state"],
        storage_state_node=pd.MultiIndex.from_tuples([("R", "R|state"), ("P", "P|state")], names=["storage", "node"]),
        storage_flow=pd.MultiIndex.from_tuples([("R", "R|flow"), ("P", "P|charge"), ("P", "P|discharge")],
                                               names=["storage", "process"]),
        process_sink=pd.MultiIndex.from_tuples([("R|flow", "R|state"), ("P|charge", "P|state"), ("P|discharge", "e")]),
        storage_conversion={"R": C4, "P": C4})
    tables = dict((name, frame) for frame, name in out_ancillary.investment_duals(None, s, None, None, False))
    duals = tables["dual_invest_effective_storage_d_e"]
    assert float(duals["R"].iloc[0]) == pytest.approx(2.0 * C4)
    assert float(duals["P"].iloc[0]) == pytest.approx(2.0)


def test_investment_dual_of_a_tied_storage_counts_its_flow(monkeypatch) -> None:
    """A tied storage invests one flow unit (22.5 MW) with each energy unit (100 MWh): its value per MWh is the
    state node's plus the connection's per MW times 22.5 / 100.  State -1 and flow -4 per unit of capacity:
    -1 + (-4) * 0.225 = -1.9 per MWh.  An untied part (the separate storage's charging unit) adds nothing."""
    import pandas as pd

    from flextool.process_outputs import out_ancillary

    period = pd.Index(["p2020"], name="period")
    values = {"R|state": [-1.0], "R|flow": [-4.0], "P|state": [-1.0], "P|charge": [-4.0]}
    s = SimpleNamespace(
        process_unit=["P|charge"], process_connection=["R|flow"], node_state=["R|state", "P|state"],
        storage_state_node=pd.MultiIndex.from_tuples([("R", "R|state"), ("P", "P|state")], names=["storage", "node"]),
        storage_flow=pd.MultiIndex.from_tuples([("R", "R|flow"), ("P", "P|charge")], names=["storage", "process"]),
        process_sink=pd.MultiIndex.from_tuples([("R|flow", "R|state"), ("P|charge", "P|state")]),
        storage_tie=pd.MultiIndex.from_tuples([("R|flow", "R|state")], names=["process", "node"]),
        storage_conversion={})
    par = SimpleNamespace(entity_unitsize=pd.Series({"R|state": 100.0, "R|flow": 22.5, "P|state": 100.0,
                                                      "P|charge": 22.5}))
    monkeypatch.setattr(out_ancillary, "_synthesize_invest_dual", lambda v, par, s: pd.DataFrame(
        values, index=period).rename_axis("entity", axis=1))
    tables = dict((name, frame) for frame, name in out_ancillary.investment_duals(par, s, None, None, False))
    duals = tables["dual_invest_effective_storage_d_e"]
    assert float(duals["R"].iloc[0]) == pytest.approx(-1.9)
    assert float(duals["P"].iloc[0]) == pytest.approx(-1.0)
