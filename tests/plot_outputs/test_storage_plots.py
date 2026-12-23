"""The storage plots: the Storages group of the result viewer, "Cost by storage" in Costs,
W-0407 for a plot-settings file that names a removed node storage table, and the storage colour class.

Expected values come from the spec (``specs/release_4.8.0/st2/spec.md``) and the shipped files, not from the
output of the code: the Storages group is number 10, shown after Nodes (7) and before Unit/Conn details (8) and
Extras (9); it holds the state and marginal investment value of the storages; the Nodes group no longer holds them.
The storage capacity is in Capacities (4) after the connection capacity, followed by a built-in storage's flow
capacity; its flows are in Flows (2) after the connection flows.
"""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402

from flextool import run_warnings  # noqa: E402
from flextool._resources import package_data_path  # noqa: E402

_DEFAULT_PLOTS = package_data_path("schemas/default_plots.yaml")
_STORAGE_KEYS = {"storage_state_dt_e", "dual_invest_effective_storage_d_e", "storage_state_rp_dt_e",
                 "storage_plan_dt_ep", "storage_flow_dt_ep"}


@pytest.fixture
def records(caplog):
    """The ``flextool.warnings`` messages (INFO and up) of the test, in a fresh run."""
    caplog.set_level(logging.INFO, logger=run_warnings.LOGGER_NAME)
    run_warnings.start_run()
    yield lambda: [r.getMessage() for r in caplog.records if r.name == run_warnings.LOGGER_NAME]
    run_warnings.start_run()


def _entries() -> dict:
    return yaml.safe_load(_DEFAULT_PLOTS.read_text(encoding="utf-8"))["plots"]


# ---------------------------------------------------------------------------------------------------------
# The result viewer's tree


def test_the_storages_group_is_ten_and_shown_after_nodes() -> None:
    from flextool.gui.plot_config_reader import parse_plot_config

    groups = parse_plot_config(_DEFAULT_PLOTS).groups
    assert [g.number for g in groups] == ["0", "1", "2", "3", "4", "5", "6", "7", "10", "8", "9"]
    storages = groups[8]
    assert storages.name == "Storages"
    assert [e.full_name for e in storages.entries] == [
        "Storage state", "Storage marginal investment value",
        "Storage level of representative periods", "Storage plan of an upper solve", "Storage flows and losses"]
    keys = {v.result_key for e in storages.entries for v in e.variants}
    assert keys == _STORAGE_KEYS
    # No other group holds these.
    for group in groups:
        if group.number != "10":
            assert not {v.result_key for e in group.entries for v in e.variants} & _STORAGE_KEYS, group.name


def test_the_storage_flows_are_with_the_flows_and_the_capacities_with_the_capacities() -> None:
    from flextool.gui.plot_config_reader import parse_plot_config

    by_name = {g.name: g for g in parse_plot_config(_DEFAULT_PLOTS).groups}
    flows = [(e.full_name, {v.result_key for v in e.variants}) for e in by_name["Flows"].entries]
    assert [name for name, _ in flows][2:4] == ["Flows connection", "Storage flows"]
    assert flows[3][1] == {"storage_node_flow_dt_ee", "storage_node_flow_d_eep"}
    capacities = [(e.full_name, {v.result_key for v in e.variants}) for e in by_name["Capacities"].entries]
    assert [name for name, _ in capacities][:4] == ["Capacity units", "Capacity connections", "Storage capacity",
                                                    "Storage flow capacity"]
    assert capacities[2][1] == {"storage_capacity_ed_p"} and capacities[3][1] == {"storage_flow_capacity_ed_p"}


def test_cost_by_storage_is_in_costs_after_cost_by_node() -> None:
    from flextool.gui.plot_config_reader import parse_plot_config

    costs = next(g for g in parse_plot_config(_DEFAULT_PLOTS).groups if g.name == "Costs")
    names = [e.full_name for e in costs.entries]
    assert names[names.index("Cost by node") + 1] == "Cost by storage"
    entry = _entries()["Cost by storage"]
    assert set(entry) == {"group", "order", "cost_storage_annualized_d_ec", "cost_storage_discounted_d_ec"}
    assert entry["cost_storage_discounted_d_ec"]["default"]["plot_name"] == "Cost by storage discounted"


def test_the_storage_plots_colour_by_the_storage_class() -> None:
    """The plots whose legend lists storages read the ``storage`` colours of the plot settings; the capacity plot
    is coloured by the capacity categories, as the unit and connection capacity plots are."""
    entries = _entries()
    for entry, key in (("Storage state", "storage_state_dt_e"),
                       ("Storage marginal investment value", "dual_invest_effective_storage_d_e")):
        for setting in entries[entry][key].values():
            assert setting["color_entity_class"] == "storage", (entry, setting)
    for entry, key in (("Storage capacity", "storage_capacity_ed_p"),
                       ("Storage flow capacity", "storage_flow_capacity_ed_p")):
        for setting in entries[entry][key].values():
            assert setting["color_category"] == "capacity", entry
    settings = yaml.safe_load(package_data_path("schemas/default_plot_settings.yaml").read_text(encoding="utf-8"))
    assert "storage" in settings["entities"]
    # The flows at the node are coloured by storage, as the unit flows by unit; the debug plot of the flows and
    # losses by flow, every flow of storage_flow__dt having a colour.
    for key in ("storage_node_flow_dt_ee", "storage_node_flow_d_eep"):
        for setting in entries["Storage flows"][key].values():
            assert setting["color_entity_class"] == "storage"
    for setting in entries["Storage flows and losses"]["storage_flow_dt_ep"].values():
        assert setting["color_category"] == "storage_flows"
    assert set(settings["categories"]["storage_flows"]) == {"charge", "discharge", "charge_loss", "discharge_loss",
                                                            "self_discharge"}


def test_the_colour_seeding_reads_the_storages(tmp_path) -> None:
    from spinedb_api import DatabaseMapping

    from flextool.scenario_comparison.input_entity_colors import RELEVANT_ENTITY_CLASSES, fetch_entities_by_class

    assert "storage" in RELEVANT_ENTITY_CLASSES
    url = "sqlite:///" + (tmp_path / "in.sqlite").as_posix()
    db = DatabaseMapping(url, create=True)
    try:
        for cls in ("node", "storage"):
            db.add_entity_class(name=cls)
        db.add_entity(entity_class_name="node", name="bat")
        db.add_entity(entity_class_name="storage", name="bat_store")
        db.commit_session("storage colours")
    finally:
        db.close()
    assert fetch_entities_by_class(url) == {"node": ["bat"], "storage": ["bat_store"]}


# ---------------------------------------------------------------------------------------------------------
# W-0407


def _user_plots() -> dict:
    """A user's plot settings from before 4.8.0: the node state plot and the unit capacity plot."""
    return {
        "My storage state": {"group": 7, "order": 0, "node_state_dt_e": {
            "default": {"map_dimensions_for_plots": ["t_e", "t_l"]}}},
        "My unit capacity": {"group": 4, "order": 0, "unit_capacity_ed_p": {
            "default": {"plot_name": "Unit capacity", "map_dimensions_for_plots": ["d_e", "s_b"]}}},
    }


def test_a_removed_table_gets_one_w0407_naming_its_new_table(records) -> None:
    from flextool.plot_outputs.config import flatten_new_format

    flat = flatten_new_format(_user_plots())
    flatten_new_format(_user_plots())
    assert set(flat) == {"node_state_dt_e", "unit_capacity_ed_p"}   # the config itself is not rewritten
    lines = [m for m in records() if "W-0407" in m]
    assert len(lines) == 1, records()
    assert "node_state_dt_e" in lines[0] and "storage_state_dt_e" in lines[0]


def test_a_removed_table_gets_only_w0407_and_the_other_plots_are_drawn(records, tmp_path) -> None:
    from flextool.plot_outputs.orchestrator import plot_dict_of_dataframes

    capacity = pd.DataFrame([[100.0, 50.0]], index=pd.Index(["p2020"], name="period"),
                            columns=pd.Index(["coal", "wind"], name="unit"))
    plot_dict_of_dataframes({"unit_capacity_ed_p": capacity}, str(tmp_path), _user_plots(),
                            active_settings=["default"])
    messages = records()
    assert len(messages) == 1 and "W-0407" in messages[0], messages
    assert list(tmp_path.glob("*.png"))


def test_plots_of_results_the_run_did_not_write_are_left_out_with_a_debug_line_only(records, caplog,
                                                                                   tmp_path) -> None:
    """A plot of a table the run did not write is normal (an output switched off, a feature the model does not
    have): no Note or warning line, only the debug log names it."""
    from flextool.plot_outputs.orchestrator import plot_dict_of_dataframes

    caplog.set_level(logging.DEBUG, logger="flextool.plot_outputs.orchestrator")
    plots = {"My unit capacity": _user_plots()["My unit capacity"]}
    plot_dict_of_dataframes({}, str(tmp_path), plots, active_settings=["default"])
    assert records() == []
    debug = [r.getMessage() for r in caplog.records if r.name == "flextool.plot_outputs.orchestrator"]
    assert any("unit_capacity_ed_p" in m and "not plotted" in m for m in debug), debug


def test_the_shipped_plot_settings_name_no_removed_table() -> None:
    from flextool.plot_outputs.config import REMOVED_RESULT_TABLES

    named = {key for entry in _entries().values() if isinstance(entry, dict) for key in entry}
    assert not named & set(REMOVED_RESULT_TABLES)
    assert REMOVED_RESULT_TABLES == {
        "node_state_dt_e": "storage_state_dt_e",
        "node_storage_usage_dt_e": "storage_usage_dt_e",
        "node_capacity_ed_p": "storage_capacity_ed_p",
        "node_cohort_capacity_ed_p": "storage_cohort_capacity_ed_p",
        "node_retirement_ed_p": "storage_retirement_ed_p",
        "dual_invest_effective_node_d_e": "dual_invest_effective_storage_d_e",
    }


def _user_plots_file(tmp_path):
    """The user's plot settings of :func:`_user_plots` as a file (the node state plot with a comparison rule)."""
    plots = _user_plots()
    plots["My storage state"]["node_state_dt_e"]["default"]["scenario_rule"] = "l"
    path = tmp_path / "my_plots.yaml"
    path.write_text(yaml.safe_dump({"plots": plots}), encoding="utf-8")
    return path


def test_the_result_viewer_reads_its_plot_settings_through_the_w0407_check(records, tmp_path) -> None:
    """The viewer's config loader (single and comparison modes share it) passes the user's file through
    flatten_new_format: loading any of its plots gives the W-0407 of the removed table."""
    from types import SimpleNamespace

    from flextool.gui.result_viewer import ResultViewer

    viewer = SimpleNamespace()
    config = ResultViewer._load_plot_config_from(viewer, _user_plots_file(tmp_path), "unit_capacity_ed_p", "default")
    assert config is not None and config.plot_name == "Unit capacity"
    lines = [m for m in records() if "W-0407" in m]
    assert len(lines) == 1 and "node_state_dt_e" in lines[0] and "storage_state_dt_e" in lines[0]


def test_the_scenario_comparison_reads_its_plot_settings_through_the_w0407_check(records, tmp_path) -> None:
    """The comparison run (the CLI and GUI comparison path) flattens the user's file with the W-0407 check."""
    from flextool.lean_parquet import write_lean_parquet
    from flextool.scenario_comparison.db_reader import build_scenario_folders_from_dir
    from flextool.scenario_comparison.orchestrator import run

    base = tmp_path / "output_parquet"
    for scenario, coal in (("A", 100.0), ("B", 120.0)):
        (base / scenario).mkdir(parents=True)
        capacity = pd.DataFrame([[coal]], index=pd.Index(["p2020"], name="period"),
                                columns=pd.Index(["coal"], name="unit"))
        write_lean_parquet(pd.concat({scenario: capacity}, axis=1, names=["scenario"]),
                           base / scenario / "unit_capacity_ed_p.parquet")
    folders = build_scenario_folders_from_dir(base, ["A", "B"])
    run(db_url=None, parquet_subdir="", plot_dir=str(tmp_path / "plots"),
        output_config_path=str(_user_plots_file(tmp_path)), active_configs=["default"], plot_rows=[0, 167],
        write_to_xlsx=False, write_dispatch_xlsx=False, dispatch_plots=False, scenario_folders=folders)
    lines = [m for m in records() if "W-0407" in m]
    assert len(lines) == 1 and "node_state_dt_e" in lines[0] and "storage_state_dt_e" in lines[0]
