"""Sums of flows that run both ways, from solved models: what cancels is 0, and a small real value stays whatever the scaling of the solve and
the unit size of the connection."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest

from tests._support.result_frames import frame, read_lean_parquet
from tests.engine._unit_db import b64, make_db

pytestmark = pytest.mark.solver

REPO = Path(__file__).resolve().parents[2]


def _hours(values: list[float]) -> list:
    return b64({"index_type": "str", "index_name": "time", "data": [[f"t{i:04d}", x] for i, x in enumerate(values, 1)]}, "map")


def _case() -> tuple[list, list]:
    """Node a feeds b by the connection large (2 of 1000 MW) and c by small (2 of 0.001 MW), without losses.  In four hours b takes 1000 MW, gives
    1000, takes 0.1 and 0; c takes 0.002, gives 0.002, takes 0.001 and 0."""
    entities = [["node", n, None] for n in "abc"] + [["unit", "G", None], ["unit__outputNode", ["G", "a"], None]]
    values = [["unit", "G", "existing", b64(5000.0)], ["unit", "G", "conversion_method", b64("none")],
              ["unit__outputNode", ["G", "a"], "other_operational_cost", b64(10.0)]]
    inflows = {"a": [-2000.0] * 4, "b": [-1000.0, 1000.0, -0.1, 0.0], "c": [-0.002, 0.002, -0.001, 0.0]}
    for node, inflow in inflows.items():
        values += [["node", node, "node_type", b64("balance")], ["node", node, "inflow", _hours(inflow)]]
    for name, node, size in (("large", "b", 1000.0), ("small", "c", 0.001)):
        entities += [["connection", name, None], ["connection__node__node", [name, "a", node], None]]
        values += [["connection", name, "existing", b64(2.0)], ["connection", name, "virtual_unitsize", b64(size)],
                   ["connection", name, "transfer_method", b64("no_losses_no_variable_cost")]]
    return entities, values


@pytest.mark.parametrize("scaling", ["off", "full"])
def test_a_small_net_flow_stays_with_every_scaling(tmp_path_factory, monkeypatch, scaling: str) -> None:
    """Over the four hours large carries 1000 - 1000 + 0.1 MWh, small 0.002 - 0.002 + 0.001; a year has 2190 times four hours: 219 and 2.19 MWh.
    Summed by step over both connections: 1000.002, -1000.002, 0.101 and 0 MW."""
    from flextool.engine import run_chain_from_db
    from flextool.process_outputs.process_results import post_process_results
    from flextool.process_outputs.roll_store import StoredRolls
    from flextool.process_outputs.write_outputs import _read_outputs

    monkeypatch.setenv("FLEXTOOL_SCALING", scaling)
    entities, values = _case()
    timeset = ["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 4.0]]}, "map")]
    url, scenario = make_db(tmp_path_factory, alt=f"net_{scaling}", values=[timeset, *values], base_chain=["init"], entities=entities)
    work = tmp_path_factory.mktemp(f"net_{scaling}_w")
    with contextlib.redirect_stdout(io.StringIO()):
        steps = run_chain_from_db(url, scenario, work_folder=work, keep_solutions=True)
        last = next(reversed(steps.values()))
        given = _read_outputs(StoredRolls(work / "output_raw"), flex_data=last.flex_data, solution=last.solution, solve_name=last.solve_name,
                              flex_data_provider=last.flex_data_provider)
        r = post_process_results(*given)[3]
    net = frame(r.connection_to_right_node__d).droplevel("node", axis=1)
    assert net.iloc[0].to_dict() == pytest.approx({"large": 219.0, "small": 2.19}, rel=1e-4)
    by_step = r.connection_dt.sum_columns([]).values["c0"].to_list()
    assert by_step == pytest.approx([1000.002, -1000.002, 0.101, 0.0], abs=1e-6)


def test_a_shifted_demand_has_no_net_flow(tmp_path: Path) -> None:
    """Scenario dr_shift_holding of the demand response how-to: the demand that the connection shift_link takes away comes back within the period.
    Its 48 terms leave 2.8e-14 MWh, 5.2e-12 a year: 0, so there is no plot of it."""
    from flextool.engine import run_chain_from_db
    from flextool.process_outputs.write_outputs import write_outputs
    from flextool.update_flextool.initialize_database import initialize_database

    database, scenario = tmp_path / "in.sqlite", "dr_shift_holding"
    with contextlib.redirect_stdout(io.StringIO()):
        initialize_database(str(REPO / "flextool/schemas/canonical_databases/howto_demand_response.json"), str(database))
        steps = run_chain_from_db(f"sqlite:///{database.as_posix()}", scenario, work_folder=tmp_path / "work", keep_solutions=True)
        last = next(reversed(steps.values()))
        write_outputs(scenario, output_location=str(tmp_path), subdir=scenario, output_config_path=str(REPO / "flextool/schemas/default_plots.yaml"),
                      write_methods=["parquet"], raw_output_dir=str(tmp_path / "work" / "output_raw"), solution=last.solution, solve_name=last.solve_name,
                      flex_data=last.flex_data, flex_data_provider=last.flex_data_provider)
    results = tmp_path / "output_parquet" / scenario
    flows = read_lean_parquet(results / "connection_dt_eee.parquet")
    assert flows.abs().to_numpy().sum() > 100
    for table in ("connection_d_eee", "connection_leftward_d_eee", "connection_rightward_d_eee"):
        assert (read_lean_parquet(results / f"{table}.parquet").to_numpy() == 0.0).all(), table
        assert not list((results / "plot_plans").glob(f"{table}__*")), table
