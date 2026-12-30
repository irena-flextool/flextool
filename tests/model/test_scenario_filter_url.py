"""A database URL that carries a scenario filter (Spine Toolbox) and ``--scenario-name``: one run.

Some input checks compare a scenario with the whole database: a map may hold periods that only another scenario has, a
coefficient may name a constraint that the scenario leaves out, and a message names the alternative that holds a value.
They read the database before its scenario filter, so also before the one in the URL: the checks say the same with
either.
"""
from __future__ import annotations

from urllib.parse import quote

import pytest
from spinedb_api.spine_db_server import closing_spine_db_server

from flextool._resources import package_data_path
from flextool.engine.input._solve_state import FlexToolConfigError
from tests._support.coded_warnings import capture_coded
from tests.db_utils import b64, b64_map
from tests.engine._unit_db import PLANT, PLANT_CHAIN, make_db, run

#: The scenarios of the shipped examples whose data names a period or a constraint of other scenarios only.
EXAMPLES = (
    "5weeks_invest_fullYear_dispatch_coal_wind", "all", "coal_chp_extraction", "coal_co2_limit", "coal_ladder_annual",
    "network_coal_wind_capacity_margin", "network_coal_wind_reserve_co2_capacity_margin",
    "network_wind_coal_battery_fullYear_invest", "test_a_lot_but_not_multi_year", "y2020_2029_1x10y", "y2020_2029_2x5y")


def _filtered(url: str, scenario: str) -> str:
    return f"{url}?spinedbfilter={quote(f'cfg:scenario:{scenario}')}"


def _checks(url: str, scenario: str, folder) -> tuple[dict, list]:
    """The frames and the coded warnings of the run's input derivation, all input checks included."""
    from flextool import input_derivation
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()
    with capture_coded() as got:
        input_derivation.run(url, provider, scenario_name=scenario, work_folder=folder)
    return {key: provider.get(key) for key in provider.keys()}, [(c.code, c.names, c.details) for c in got.calls]


@pytest.fixture(scope="module")
def examples_url(tmp_path_factory) -> str:
    from flextool.update_flextool.initialize_database import initialize_database

    path = tmp_path_factory.mktemp("shipped") / "db.sqlite"
    initialize_database(str(package_data_path("schemas/canonical_databases/templates_examples.json")), str(path))
    return f"sqlite:///{path}"


def test_a_shipped_example_passes_behind_a_spine_db_server(examples_url, tmp_path) -> None:
    """The address that Spine Toolbox gives: the scenario filter stands in the URL behind it."""
    with closing_spine_db_server(_filtered(examples_url, "coal_chp_extraction")) as server:
        assert _checks(server, "coal_chp_extraction", tmp_path)[0]


@pytest.mark.parametrize("scenario", EXAMPLES)
def test_a_shipped_example_passes_with_the_filter_in_the_url(examples_url, tmp_path, scenario) -> None:
    frames, warnings = _checks(examples_url, scenario, tmp_path)
    filtered_frames, filtered_warnings = _checks(_filtered(examples_url, scenario), scenario, tmp_path)
    assert filtered_warnings == warnings
    assert sorted(filtered_frames) == sorted(frames) and frames
    assert [key for key, frame in frames.items() if not frame.equals(filtered_frames[key])] == []


#: Rows on top of init, west, coal, and the fault that the checks name in them.
_MISTYPED = {
    "period": (["unit", PLANT, "existing", b64_map({"p2020": 500.0, "y2025": 400.0})], "map key 'y2025' is not a period"),
    "constraint": (["unit__outputNode", [PLANT, "west"], "constraint_flow_coeff", b64_map({"no_such": 1.0}, "constraint")],
                   "key 'no_such' is no constraint"),
}


@pytest.mark.parametrize("case", _MISTYPED)
def test_a_mistyped_key_stops_the_run_with_either_url(tmp_path_factory, case) -> None:
    row, fault = _MISTYPED[case]
    url, scenario = make_db(tmp_path_factory, alt=f"mistyped_{case}", values=[row], base_chain=PLANT_CHAIN)
    for address in (url, _filtered(url, scenario)):
        with pytest.raises(FlexToolConfigError, match=fault):
            _checks(address, scenario, tmp_path_factory.mktemp("w"))


def _with_another_alternative(data: dict) -> None:
    """A storage of the node ``west`` that only the alternative ``other`` activates, and a profile of the coal plant whose
    value is only there; the scenario does not have ``other``."""
    data["alternatives"].append(["other", ""])
    data["entities"] += [["storage", "tank", None], ["storage__node", ["tank", "west"], None]]
    data["entity_alternatives"].append(["storage", ["tank"], "other", True])


def test_a_storage_that_the_scenario_leaves_out_is_warned_of_with_either_url(tmp_path_factory) -> None:
    url, scenario = make_db(tmp_path_factory, alt="tank", values=[["storage", "tank", "unit_size_energy", b64(5.0)]],
                            base_chain=PLANT_CHAIN, mutate=_with_another_alternative)
    for address in (url, _filtered(url, scenario)):
        _, warnings = _checks(address, scenario, tmp_path_factory.mktemp("w"))
        assert ("W-0318", ["tank"], {"tank": "node west is active"}) in warnings


def test_a_profile_without_a_value_names_the_alternative_that_has_one(tmp_path_factory) -> None:
    def mutate(data: dict) -> None:
        data["alternatives"].append(["other", ""])
        data["entities"] += [["profile", "sun", None], ["unit__node__profile", [PLANT, "west", "sun"], None]]
        data["parameter_values"].append(["profile", "sun", "profile", b64(0.5), "other"])

    url, scenario = make_db(tmp_path_factory, alt="sun", values=[], base_chain=PLANT_CHAIN, mutate=mutate)
    for address in (url, _filtered(url, scenario)):
        with pytest.raises(FlexToolConfigError, match="sun") as err:
            _checks(address, scenario, tmp_path_factory.mktemp("w"))
        assert "'other'" in str(err.value) and "in any alternative" not in str(err.value)


def test_the_whole_run_gives_the_same_cost_with_either_url(tmp_path_factory, examples_url) -> None:
    scenario = "coal_chp_extraction"
    plain, filtered = (sum(step.solution.obj for step in run(tmp_path_factory, url, scenario).values())
                       for url in (examples_url, _filtered(examples_url, scenario)))
    assert plain > 0 and filtered == pytest.approx(plain, rel=1e-9)
