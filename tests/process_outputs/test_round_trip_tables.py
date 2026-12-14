"""Results of a built-in ``round_trip`` storage (ST-3b): its flow, flow-capacity, slack and cost tables, under the
storage's name, and its flows in the node and group tables; its internal entities appear in no table.

Models (``tests/model/test_round_trip_storage.py``'s builders, on ``tests/fixtures/tests.json`` alternative
``init``): node ``elec``, unit ``cheap`` (10 CUR/MWh, available in t1 only), unit ``peak`` (100 CUR/MWh); storage
``S`` on ``elec``, ``efficiency`` 0.81 (0.9 each way), E 100 MWh, F 22.5 MW, one existing unit, empty
at the start.

R1 (two 1-h steps, elec [0, -80]) with ``fixed_cost_energy`` 2 CUR/kWh/a, ``fixed_cost_flow`` 1 CUR/kW/a and
``other_operational_cost`` 2 CUR/MWh on the discharge (the flows stay R1's: the discharge is worth 100 at the peak);
group ``g`` (``print_dispatch`` yes) holds ``elec``:
- t1: charge 22.5 into the storage, drawing 22.5 / 0.9 = 25 from elec (charge loss 2.5); t2: the storage gives
  20.25 at elec, drawing 22.5 (discharge loss 2.25).  No self discharge.
- flow capacity: 1 × 22.5 = 22.5 MW existing and in total.
- node elec: From storages [0, 20.25], To storages [-25, 0]; no connection flows.
- group g: from_storage S [0, 20.25] MWh, to_storage S [-25, 0] MWh.
- costs (annualized, M CUR/a): fixed cost pre-existing = (100 MWh × 2 + 22.5 MW × 1) × 1000 / 1e6 = 0.2225, one
  row for S (energy and flow); other operational > 0, the 40.5 CUR of the discharge.
R5 (``discharge_only``, F 5, full, inflow +10 per step, ``penalty_down`` 1): it spills 10 − 5 / 0.9 = 4.444 per step:
``storage_slack_down_dt_e[S]`` = 4.444, 4.444.
"""
from __future__ import annotations

import pandas as pd
import pytest

from tests.engine._unit_db import RunCache, b64, write_run_outputs
from tests.model.test_round_trip_storage import R1_BASE, R1_SIZES, _base, _round_trip, _tmap

_RUNS = RunCache()
_OUT: dict[str, object] = {}
STEPS = ["t0001", "t0002"]


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()
    _OUT.clear()


def _outputs(tmp_path_factory, name: str, base, part, extra_entities=(), extra_values=()):
    if name not in _OUT:
        steps, wf, scen = _RUNS.get(tmp_path_factory, alt=name, values=base[1] + part[1] + list(extra_values),
                                    base_chain=["init"], entities=base[0] + part[0] + list(extra_entities))
        out = tmp_path_factory.mktemp(f"{name}_out")
        url = "sqlite:///" + (out / "results.sqlite").as_posix()
        _OUT[name] = write_run_outputs(steps, wf, scen, out, write_methods=("parquet", "spinedb"),
                                       results_db_url=url)
        _OUT[f"{name}_url"] = url
    return _OUT[name]


def _r1(tmp_path_factory):
    group = [["group", "g", None], ["group__node", ["g", "elec"], None]]
    return _outputs(tmp_path_factory, "rt_r1", _base(**R1_BASE),
                    _round_trip(number_of_existing_storages=1.0, **R1_SIZES, fixed_cost_energy=2.0,
                                fixed_cost_flow=1.0, other_operational_cost=2.0),
                    group, [["group", "g", "print_dispatch", b64("yes", "str")]])


def _table(folder, name: str) -> pd.DataFrame:
    from flextool.lean_parquet import read_lean_parquet

    df = read_lean_parquet(folder / f"{name}.parquet")
    return df.droplevel(0, axis=1) if df.columns.nlevels > 1 and df.columns.names[0] == "scenario" else df


def _steps(series: pd.Series) -> list[float]:
    return [float(series.xs(t, level="time").iloc[0]) for t in STEPS]


@pytest.mark.solver
def test_storage_flow_tables(tmp_path_factory) -> None:
    folder = _r1(tmp_path_factory)
    flows = _table(folder, "storage_flow_dt_ep")
    assert sorted(set(flows.columns.get_level_values("storage"))) == ["S"]
    expected = {"charge": [22.5, 0.0], "discharge": [0.0, 20.25], "charge_loss": [2.5, 0.0],
                "discharge_loss": [0.0, 2.25], "self_discharge": [0.0, 0.0]}
    for parameter, values in expected.items():
        assert _steps(flows[("S", parameter)]) == pytest.approx(values, abs=1e-6), parameter
    period = _table(folder, "storage_flow_d_ep")
    ratio = float(period[("S", "charge")].iloc[0]) / float(period[("S", "discharge")].iloc[0])
    assert ratio == pytest.approx(22.5 / 20.25, rel=1e-9)
    capacity = _table(folder, "storage_flow_capacity_ed_p")
    row = capacity.xs("S", level="storage").iloc[0]
    assert (row["existing"], row["total"]) == pytest.approx((22.5, 22.5))


@pytest.mark.solver
def test_node_and_group_tables_show_the_storage(tmp_path_factory) -> None:
    folder = _r1(tmp_path_factory)
    node = _table(folder, "node_dt_ep")
    assert _steps(node[("elec", "From storages")]) == pytest.approx([0.0, 20.25], abs=1e-6)
    assert _steps(node[("elec", "To storages")]) == pytest.approx([-25.0, 0.0], abs=1e-6)
    assert _steps(node[("elec", "From connections")]) == pytest.approx([0.0, 0.0], abs=1e-9)
    assert _steps(node[("elec", "To connections")]) == pytest.approx([0.0, 0.0], abs=1e-9)
    group = _table(folder, "nodeGroup_flows_dt_gpe")
    assert _steps(group[("g", "from_storage", "S")]) == pytest.approx([0.0, 20.25], abs=1e-6)
    assert _steps(group[("g", "to_storage", "S")]) == pytest.approx([-25.0, 0.0], abs=1e-6)


@pytest.mark.solver
def test_storage_flows_at_the_node(tmp_path_factory) -> None:
    """S's flows at elec (as the node balance's From / To storages): t1 the charging draw −25 (22.5 / 0.9, before
    the charge loss), t2 the discharge 20.25 (after the discharge loss) — per step the net flow
    (storage_node_flow_dt_ee), per period the two apart × 4380 (two 1-h steps scaled to 8760 h)."""
    folder = _r1(tmp_path_factory)
    at_node = _table(folder, "storage_node_flow_dt_ee")
    assert list(at_node.columns) == [("S", "elec")]
    assert _steps(at_node[("S", "elec")]) == pytest.approx([-25.0, 20.25], abs=1e-6)
    period = _table(folder, "storage_node_flow_d_eep")
    assert float(period[("S", "elec", "charge")].iloc[0]) == pytest.approx(-25.0 * 4380, rel=1e-9)
    assert float(period[("S", "elec", "discharge")].iloc[0]) == pytest.approx(20.25 * 4380, rel=1e-9)


@pytest.mark.solver
def test_storage_flows_are_plotted(tmp_path_factory) -> None:
    """The storages' flows at their node are plotted as the unit flows are: the storages stacked in a subplot per
    node, discharge up and charge down (S: −25 at t1, 20.25 at t2), no losses; per period bars of the storage's
    charge and discharge; the flow capacity a bar of S (1 × 22.5 MW existing and in total)."""
    from flextool.plot_outputs.plan import load_plot_plan

    plans = _r1(tmp_path_factory) / "plot_plans"
    stack = load_plot_plan(plans, "storage_node_flow_dt_ee", "default")
    assert stack is not None and stack.chart_type == "stack"
    assert [title for title, _ in stack.effective_plot_specs] == ["elec"]
    df = stack.processed_df
    assert [c[0] if isinstance(c, tuple) else c for c in df.columns] == ["S"]
    assert df.iloc[:, 0].tolist() == pytest.approx([-25.0, 20.25], abs=1e-6)
    bars = load_plot_plan(plans, "storage_node_flow_d_eep", "default")
    assert bars is not None and bars.chart_type == "bar"
    values = {str(k): float(v) for k, v in bars.processed_df.stack(
        list(range(bars.processed_df.columns.nlevels)), future_stack=True).items() if v == v and v != 0}
    assert sorted(values.values()) == pytest.approx(sorted([-25.0 * 4380, 20.25 * 4380]), rel=1e-9)
    assert not any("loss" in k for k in values)
    capacity = load_plot_plan(plans, "storage_flow_capacity_ed_p", "default")
    assert capacity is not None and capacity.chart_type == "bar"
    row = capacity.processed_df.loc["S"]
    by_column = {key[0] if isinstance(key, tuple) else key: float(v) for key, v in row.items()}
    assert by_column == pytest.approx({"existing": 22.5, "total": 22.5})


@pytest.mark.solver
def test_storage_costs_include_the_flow_part(tmp_path_factory) -> None:
    folder = _r1(tmp_path_factory)
    costs = _table(folder, "cost_storage_annualized_d_ec")
    assert costs.index.get_level_values("storage").unique().tolist() == ["S"]
    row = costs.xs("S", level="storage").iloc[0]
    assert float(row["fixed cost pre-existing"]) == pytest.approx(0.2225, rel=1e-9)
    assert float(row["other operational"]) > 0.0
    total = _table(folder, "costs_dt_p")
    column = [c for c in total.columns if (c[-1] if isinstance(c, tuple) else c) == "other operational"]
    assert float(total[column].to_numpy().sum()) == pytest.approx(25.0 * 10.0 + 59.75 * 100.0 + 40.5, rel=1e-9)


@pytest.mark.solver
def test_no_internal_entity_in_any_table(tmp_path_factory) -> None:
    from flextool.lean_parquet import read_lean_parquet

    folder = _r1(tmp_path_factory)
    for path in sorted(folder.glob("*.parquet")):
        df = read_lean_parquet(path)
        labels = {str(x) for axis in (df.index, df.columns) for level in range(axis.nlevels)
                  for x in axis.get_level_values(level)}
        assert not {x for x in labels if "|" in x and x.startswith("S|")}, path.name


@pytest.mark.solver
def test_storage_slack_tables(tmp_path_factory) -> None:
    folder = _outputs(tmp_path_factory, "rt_r5", _base(2, [-20.0, -20.0]),
                      _round_trip(unit_size_energy=100.0, unit_size_flow=5.0, number_of_existing_storages=1.0,
                                  storage_state_start=1.0, storage_method="discharge_only",
                                  inflow=_tmap([10.0, 10.0]), penalty_down=1.0))
    down = _table(folder, "storage_slack_down_dt_e")
    assert list(down.columns) == ["S"]
    assert _steps(down["S"]) == pytest.approx([10.0 - 5.0 / 0.9] * 2, abs=1e-6)
    assert float(_table(folder, "storage_slack_down_d_e")["S"].iloc[0]) > 0.0
    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(_OUT["rt_r5_url"]) as db:
        values = db.find_parameter_values(entity_class_name="storage", parameter_definition_name="slack_down_t")
        assert [v["entity_byname"] for v in values] == [("S",)]


@pytest.mark.solver
def test_results_database_has_the_storage_flows(tmp_path_factory) -> None:
    from spinedb_api import from_database

    from flextool.update_flextool.db_handle import open_database_mapping

    _r1(tmp_path_factory)
    with open_database_mapping(_OUT["rt_r1_url"]) as db:
        for name in ("flow_t", "flow_capacity"):
            values = db.find_parameter_values(entity_class_name="storage", parameter_definition_name=name)
            assert [v["entity_byname"] for v in values] == [("S",)], name
        capacity = from_database(values[0]["value"], values[0]["type"])
        assert sorted(capacity.indexes) == ["existing", "total"]
        names = {e["name"] for cls in ("node", "connection") for e in db.find_entities(entity_class_name=cls)}
        assert not {n for n in names if n.startswith("S|")}


@pytest.mark.solver
def test_signed_flow_storage_tables(tmp_path_factory) -> None:
    """R1 with efficiency 1, simultaneous_allowed, no variable cost (one signed flow): t1 charge 22.5
    drawn from elec, t2 discharge 22.5 into elec, no losses; group g shows them as to_storage / from_storage."""
    group = [["group", "g", None], ["group__node", ["g", "elec"], None]]
    folder = _outputs(tmp_path_factory, "rt_signed", _base(**R1_BASE),
                      _round_trip(number_of_existing_storages=1.0, **R1_SIZES, efficiency=1.0,
                                  storage_method="round_trip_simultaneous_allowed"),
                      group, [["group", "g", "print_dispatch", b64("yes", "str")]])
    flows = _table(folder, "storage_flow_dt_ep")
    expected = {"charge": [22.5, 0.0], "discharge": [0.0, 22.5], "charge_loss": [0.0, 0.0],
                "discharge_loss": [0.0, 0.0]}
    for parameter, values in expected.items():
        assert _steps(flows[("S", parameter)]) == pytest.approx(values, abs=1e-6), parameter
    node = _table(folder, "node_dt_ep")
    assert _steps(node[("elec", "From storages")]) == pytest.approx([0.0, 22.5], abs=1e-6)
    assert _steps(node[("elec", "To storages")]) == pytest.approx([-22.5, 0.0], abs=1e-6)
    group_flows = _table(folder, "nodeGroup_flows_dt_gpe")
    assert _steps(group_flows[("g", "from_storage", "S")]) == pytest.approx([0.0, 22.5], abs=1e-6)
    assert _steps(group_flows[("g", "to_storage", "S")]) == pytest.approx([-22.5, 0.0], abs=1e-6)


@pytest.mark.solver
def test_one_step_run(tmp_path_factory) -> None:
    """A run of one step writes the storage results (the state of a one-step solve is one row): S starts at 50 MWh
    and covers elec's 10 MWh (cheaper than ``cheap`` at 10 CUR/MWh), drawing 10 / 0.9 = 11.111 from its state, which
    ends at 50 − 11.111 = 38.889 MWh."""
    folder = _outputs(tmp_path_factory, "rt_one_step", _base(steps=1, inflow=[-10.0], cheap_avail=[1.0], peak=False),
                      _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5))
    assert float(_table(folder, "storage_state_dt_e")["S"].iloc[0]) == pytest.approx(350.0 / 9.0, abs=1e-6)
    flows = _table(folder, "storage_flow_dt_ep")
    assert float(flows[("S", "discharge")].iloc[0]) == pytest.approx(10.0, abs=1e-6)
    assert float(flows[("S", "discharge_loss")].iloc[0]) == pytest.approx(10.0 / 9.0, abs=1e-6)


@pytest.mark.solver
def test_replay_of_a_one_step_run_writes_the_solved_tables(tmp_path_factory) -> None:
    """Re-plotting a one-step run from its parquet files writes every CSV as the solve wrote it.  The replay used to
    squeeze each one-column table: a one-row set table (``nodeGroupIndicators``: group ``electricity`` of
    ``tests.json`` ``init`` has ``print_indicators``) came back with rows and columns swapped.  A set is written as
    its members, without a row number (as the Excel sheets), so the file is ``group`` / ``electricity``."""
    import shutil

    from flextool.process_outputs.write_outputs import write_outputs
    from tests.engine._unit_db import FLEXTOOL_ROOT

    base = _base(steps=1, inflow=[-10.0], cheap_avail=[1.0], peak=False)
    part = _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5)
    steps, wf, scen = _RUNS.get(tmp_path_factory, alt="rt_one_step", values=base[1] + part[1], base_chain=["init"],
                                entities=base[0] + part[0])
    solved = tmp_path_factory.mktemp("rt_one_step_csv")
    parquet = write_run_outputs(steps, wf, scen, solved, write_methods=("parquet", "csv"))
    solved_csv = next(solved.rglob("output_csv")) / scen
    replay = tmp_path_factory.mktemp("rt_one_step_replay")
    shutil.copytree(parquet, replay / "output_parquet" / scen)
    write_outputs(scenario_name=scen, output_location=str(replay), subdir=scen,
                  output_config_path=str(FLEXTOOL_ROOT / "flextool" / "schemas" / "default_plots.yaml"),
                  write_methods=["csv"], fallback_output_location=str(replay), read_parquet_dir=True)
    replay_csv = replay / "output_csv" / scen
    assert (replay_csv / "nodeGroupIndicators.csv").read_text(encoding="utf-8").splitlines() == [
        "group", "electricity"]
    # Every set table is the same file as the solve's.  (The other tables differ by design: a replay has no solve
    # column, which comes from the solve's sets.)
    from flextool.lean_parquet import read_lean_parquet

    sets = [p.stem + ".csv" for p in sorted(parquet.glob("*.parquet"))
            if read_lean_parquet(p).columns.nlevels == 1 and list(read_lean_parquet(p).columns.names) == [None]
            and (solved_csv / (p.stem + ".csv")).exists()]
    assert "nodeGroupIndicators.csv" in sets and "nodeGroupDispatch.csv" in sets
    differ = [name for name in sets
              if (replay_csv / name).read_text(encoding="utf-8") != (solved_csv / name).read_text(encoding="utf-8")]
    assert differ == []
    state = (replay_csv / "storage_state__dt.csv").read_text(encoding="utf-8").splitlines()
    assert float(state[-1].split(",")[-1]) == pytest.approx(350.0 / 9.0, abs=1e-6)


def test_replay_reads_one_row_tables_in_their_solved_shape(tmp_path) -> None:
    """A one-row Series comes back a Series (not a scalar), a one-row set an Index (not a Series of its cells)."""
    from flextool.lean_parquet import write_lean_parquet
    from flextool.process_outputs.write_outputs import _replay_table

    series = pd.Series([3.5], index=pd.Index(["p2020"], name="period"))
    write_lean_parquet(pd.concat({"scen": series}, axis=1, names=["scenario"]), str(tmp_path / "s.parquet"))
    groups = pd.Index(["electricity"], name="group").to_frame(index=False)
    groups.insert(0, "scenario", "scen")
    write_lean_parquet(groups, str(tmp_path / "g.parquet"))
    back = _replay_table(str(tmp_path / "s.parquet"))
    assert isinstance(back, pd.Series) and back.to_dict() == {"p2020": 3.5}
    back_groups = _replay_table(str(tmp_path / "g.parquet"))
    assert isinstance(back_groups, pd.Index) and list(back_groups) == ["electricity"] and back_groups.name == "group"


def _r1_flow_group(tmp_path_factory):
    """R1 with S in flow group ``fg`` (``flow_aggregator`` dispatch_plots_only, ``flowGroup__storage``)."""
    group = [["group", "g", None], ["group__node", ["g", "elec"], None], ["flowGroup", "fg", None],
             ["flowGroup__storage", ["fg", "S"], None]]
    return _outputs(tmp_path_factory, "rt_r1_fg", _base(**R1_BASE),
                    _round_trip(number_of_existing_storages=1.0, **R1_SIZES, fixed_cost_energy=2.0,
                                fixed_cost_flow=1.0, other_operational_cost=2.0),
                    group, [["group", "g", "print_dispatch", b64("yes", "str")],
                            ["flowGroup", "fg", "flow_aggregator", b64("dispatch_plots_only", "str")]])


@pytest.mark.solver
def test_a_flow_group_replaces_the_storage_in_the_group_dispatch(tmp_path_factory) -> None:
    """The flow group's band holds S's net flow at elec (the discharge 20.25 in t2 less the draw 25 in t1, MWh);
    S has no columns of its own in the group's flows.  Without the flow group S stays (test above)."""
    group = _table(_r1_flow_group(tmp_path_factory), "nodeGroup_flows_dt_gpe")
    assert not [c for c in group.columns if "S" in c]
    assert _steps(group[("g", "from_connectionGroup", "fg")]) == pytest.approx([0.0, 20.25], abs=1e-6)
    assert _steps(group[("g", "to_connectionGroup", "fg")]) == pytest.approx([-25.0, 0.0], abs=1e-6)
    # The membership set names the storage (not its internal connection).
    from flextool.lean_parquet import read_lean_parquet

    members = read_lean_parquet(_r1_flow_group(tmp_path_factory) / "group_process_node.parquet")
    assert [tuple(r) for r in members[["group", "process", "node"]].itertuples(index=False)] == [("fg", "S", "elec")]


def _viewer_dispatch(folder) -> pd.DataFrame:
    """The Result viewer's dispatch of group g (``prepare_dispatch_data`` on the parquet outputs), MW per step."""
    from pathlib import Path

    from flextool.scenario_comparison.dispatch_data import load_dispatch_bundle, prepare_dispatch_data

    folder = Path(folder)
    mappings, results = load_dispatch_bundle(folder.parent, folder.name)
    df, _inflow = prepare_dispatch_data(results, mappings, folder.name, "g")
    return df


@pytest.mark.solver
def test_viewer_dispatch_shows_the_storage(tmp_path_factory) -> None:
    """R1 in the Result viewer: S's discharge into elec [0, 20.25] and its draw from elec [-25, 0] (1-h steps, so
    MW = MWh) under readable names; with cheap [25, 0] and peak [0, 59.75] the stack is the demand [0, 80]."""
    df = _viewer_dispatch(_r1(tmp_path_factory))
    assert sorted(df.columns) == ["S charge", "S discharge", "cheap", "peak"]
    assert df["S discharge"].tolist() == pytest.approx([0.0, 20.25], abs=1e-6)
    assert df["S charge"].tolist() == pytest.approx([-25.0, 0.0], abs=1e-6)
    assert df.sum(axis=1).tolist() == pytest.approx([0.0, 80.0], abs=1e-6)


@pytest.mark.solver
def test_viewer_dispatch_shows_the_flow_group_band(tmp_path_factory) -> None:
    """R1 with S in flow group fg (dispatch_plots_only): the band holds S's flows as fg import / export; S has no
    columns of its own."""
    df = _viewer_dispatch(_r1_flow_group(tmp_path_factory))
    assert sorted(df.columns) == ["cheap", "fg export", "fg import", "peak"]
    assert df["fg import"].tolist() == pytest.approx([0.0, 20.25], abs=1e-6)
    assert df["fg export"].tolist() == pytest.approx([-25.0, 0.0], abs=1e-6)
