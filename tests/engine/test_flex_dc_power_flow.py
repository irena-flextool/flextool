"""DC power-flow lines beside HVDC links, on PGLib's IEEE case 14.

The fixture ``tests/fixtures/case14_dc_power_flow.json`` is generated from the MATPOWER file
``pglib_opf_case14_ieee.m``.  ``tests/test_dc_power_flow.py`` compares the objective and the angles with the reference
solution.
"""
import pytest
from flextool.update_flextool.db_handle import open_database_mapping

pytestmark = pytest.mark.solver


# ---------------------------------------------------------------------------
# DC power-flow lines vs is_DC (HVDC) connections
# ---------------------------------------------------------------------------

CASE14_JSON = __import__("pathlib").Path(__file__).resolve().parents[1] / "fixtures" / "case14_dc_power_flow.json"
DC_LINES_MARKER = "flextool_behaviour_change:dc_power_flow_lines_beside_dc_links"


def _add_marker(url: str) -> None:
    """Mark the database as upgraded from before the change, so its notice can print."""

    with open_database_mapping(url) as db:
        db.add_item("metadata", name=DC_LINES_MARKER, value="77")
        db.commit_session("behaviour-change marker")


def _run_one(tmp_path_factory, url: str, scenario: str):
    from flextool.engine import run_chain_from_db

    steps = run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(f"{scenario}_w"),
                              keep_solutions=True)
    assert len(steps) == 1, list(steps)
    step = next(iter(steps.values()))
    assert step.solution is not None
    return step


def _names(df, col):
    return sorted(str(x) for x in df.get_column(col).to_list())


def test_is_dc_connection_inside_dc_power_flow_group_keeps_the_group_lines(tmp_path_factory, coded_log):
    """An is_DC connection inside a dc_power_flow_n_0 group is not a DC power-flow line; the group's
    other lines and its reference_node stay as they are.

    Hand derivation: case14 has 20 lines in group ac_network with reference_node bus_1.  Marking line_12_13 is_DC
    takes it out of the lines (derive_dc_power_flow skips is_DC connections), so the lines are the base 20 minus
    line_12_13, the reference node stays bus_1, and dc_flow_eq has 19 rows per (d,t) instead of 20.  Before, the
    is_DC connections replaced the lines (only line_12_13) and the reference node moved to bus_12.
    """
    from tests.engine._unit_db import b64, build, cstr_over, make_db

    url0, scen0 = make_db(tmp_path_factory, alt="ac_only", values=[], base_chain=["base"],
                          fixture_json=CASE14_JSON)
    url1, scen1 = make_db(tmp_path_factory, alt="hvdc_12_13", base_chain=["base"], fixture_json=CASE14_JSON,
                          values=[["connection", "line_12_13", "is_DC", b64("yes", "str")]])
    _add_marker(url0)
    _add_marker(url1)

    base = _run_one(tmp_path_factory, url0, scen0).flex_data
    assert "dc_power_flow_n_0 groups" not in coded_log()
    hvdc = _run_one(tmp_path_factory, url1, scen1).flex_data
    out = coded_log()

    base_lines = _names(base.connection_dc_power_flow, "p")
    assert len(base_lines) == 20 and "line_12_13" in base_lines
    assert _names(hvdc.connection_dc_power_flow, "p") == [p for p in base_lines if p != "line_12_13"]
    assert _names(hvdc.node_reference_angle, "n") == ["bus_1"]
    n_dt = hvdc.dt.height
    assert cstr_over(build(base), "dc_flow_eq").height == 20 * n_dt
    assert cstr_over(build(hvdc), "dc_flow_eq").height == 19 * n_dt

    notices = [ln for ln in out.splitlines() if "dc_power_flow_n_0 groups" in ln]
    assert len(notices) == 1, notices
    assert "Affected groups: ac_network." in notices[0]


def test_hvdc_link_with_startup_method_outside_dc_power_flow(tmp_path_factory, capsys):
    """An is_DC connection with a startup_method in a model without DC power flow builds and solves.

    Before, every is_DC connection was taken for a DC power-flow line, so its startup_method raised the
    DC power-flow line error.
    """
    from tests.engine._unit_db import b64, make_db

    url, scen = make_db(tmp_path_factory, alt="hvdc_online", base_chain=["init", "west", "coal", "wind", "network"],
                        values=[["connection", "west_north", "is_DC", b64("yes", "str")],
                                ["connection", "west_north", "startup_method", b64("linear", "str")]])
    _add_marker(url)
    fd = _run_one(tmp_path_factory, url, scen).flex_data
    assert fd.connection_dc_power_flow is None
    assert fd.process_online_linear is not None
    assert "west_north" in _names(fd.process_online_linear, "p")
    assert "dc_power_flow_n_0 groups" not in capsys.readouterr().out


def test_the_dump_holds_the_dc_power_flow_sets(tmp_path_factory):
    """The dump of a DC power-flow run holds its DC power-flow sets, with the column names of the run's own tables
    (``process`` in ``connection_dc_power_flow.csv``, which derive_dc_power_flow writes)."""
    from flextool.engine.model import _dc_power_flow
    from tests._support.provider import provider_from_csv_dirs
    from tests.engine._unit_db import make_db

    url, scen = make_db(tmp_path_factory, alt="dump_case14", values=[], base_chain=["base"],
                        fixture_json=CASE14_JSON)
    fd = _run_one(tmp_path_factory, url, scen).flex_data
    dump = fd.dump_csvs(tmp_path_factory.mktemp("case14_dump") / "dump")
    provider = provider_from_csv_dirs(dump / "input", dump / "solve_data")
    dumped = _dc_power_flow.load_data(dump / "input", provider=provider)
    for field, col in (("node_dc_power_flow", "n"), ("connection_dc_power_flow", "p")):
        assert _names(dumped[field], col) == _names(getattr(fd, field), col), field
    # The network of each period: its lines and reference node.
    [period] = _names(fd.dt.select("d").unique(), "d")
    assert provider.get("solve_data/node_reference_angle").rows() == [("bus_1", period)]
    in_network = provider.get("solve_data/dc_line_period")
    assert in_network.columns == ["process", "period"] and in_network.height == 20
    assert len(_names(fd.connection_dc_power_flow, "p")) == 20
