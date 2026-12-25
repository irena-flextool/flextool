"""Input that matches nothing, or cannot be read as written, stops the run with a message (it was a warning).

Databases: ``tests/fixtures/tests.json`` + one override alternative, run through ``input_derivation.run`` as a run
calls it (the URL route: the whole database's periods and timelines are read).  Fixture facts used: chain ``coal`` =
init, west, coal (period p2020, timeline y2020 = t0001..t0072, commodity ``coal``); chain ``battery_round_trip``
has the built-in storage ``battery_built_in``.  No timeline of tests.json has a step ``t9999`` (the longest,
the full year, ends at t8760), but the key has the form of a time step.  Messages are the expected text, written by
hand from the checks' wording.

* A DC power-flow group whose ``reference_node`` is not one of its members (was W-0402: the node was ignored).
* A price ladder that cannot be read: ``price_ladder_annual`` as a map tier → number (one level; was W-0400: the
  ladder was skipped and the commodity was free).  In a run the value-type check stops it first.
* A period map of a built-in storage keyed by a time-step-like key that no timeline has (was W-0311: the value was
  not used).
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import PLANT_CHAIN, b64, make_db

BUILT_IN_CHAIN = ["init", "west", "wind", "battery_round_trip"]


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _error(tmp_path_factory, alt: str, values: list, chain: list[str], entities: list | None = None) -> str:
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.input_derivation import run as input_derivation_run

    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=chain, entities=entities)
    with pytest.raises(FlexToolConfigError) as err:
        input_derivation_run(url, FlexDataProvider(), scenario_name=scen,
                             work_folder=tmp_path_factory.mktemp(f"{alt}_derive"))
    return str(err.value)


def test_a_dc_reference_node_outside_its_group_stops_the_run(tmp_path_factory) -> None:
    """Group ``dc`` {west, east} with the line ``w_e`` (reactance 0.1) and ``reference_node`` coal_market, a node of
    the database that is not in the group."""
    entities = [["node", "east", None], ["connection", "w_e", None],
                ["connection__node__node", ["w_e", "west", "east"], None],
                ["group", "dc", None], ["group__node", ["dc", "west"], None], ["group__node", ["dc", "east"], None]]
    values = [["connection", "w_e", "existing", b64(100.0, "float")],
              ["connection", "w_e", "reactance", b64(0.1, "float")],
              ["group", "dc", "transfer_method", b64("dc_power_flow_with_angles", "str")],
              ["group", "dc", "reference_node", b64("coal_market", "str")]]
    msg = _error(tmp_path_factory, "dc_ref_outside", values, PLANT_CHAIN, entities)
    assert msg == ("The reference_node of a dc_power_flow_with_angles group must be one of its member nodes: group "
                   "'dc' has reference_node 'coal_market'.  Choose a member node (group__node) of the group, or leave "
                   "reference_node out (FlexTool then picks one).")


def test_an_unreadable_price_ladder_stops_the_run(tmp_path_factory) -> None:
    """A one-level ladder: the run's value-type check stops it first; the ladder derivation, read on its own (as a
    caller without the type check would), stops too instead of skipping the ladder."""
    import logging

    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.input_derivation._commodity_ladder import derive_commodity_ladder_annual
    from flextool.spinedb_backend import SpineDBBackend

    ladder = b64({"index_type": "str", "index_name": "tier", "data": [["1", 30.0], ["2", 60.0]]}, "map")
    values = [["commodity", "coal", "price_method", b64("price_ladder_annual", "str")],
              ["commodity", "coal", "price_ladder_annual", ladder]]
    msg = _error(tmp_path_factory, "ladder_one_level", values, PLANT_CHAIN)
    assert ("commodity 'coal', parameter 'price_ladder_annual' (alternative 'ladder_one_level'): a map with 1 index "
            "level; price_ladder_annual takes a map with 2 or 3 index levels.") in msg, msg
    url, scen = make_db(tmp_path_factory, alt="ladder_one_level_direct", values=values, base_chain=PLANT_CHAIN)
    with SpineDBBackend(url, scen) as backend, pytest.raises(FlexToolConfigError) as err:
        derive_commodity_ladder_annual(backend, FlexDataProvider(), logging.getLogger("ladder"))
    assert str(err.value) == (
        "The price ladder of commodity 'coal' cannot be read: price_ladder_annual is a 1-level map.  Give the ladder "
        "as a map tier → {price, quantity} (price_ladder_annual also as period → tier → {price, quantity}).")


def test_a_period_map_keyed_by_a_time_step_of_no_timeline_stops_the_run(tmp_path_factory) -> None:
    value = b64({"index_type": "str", "data": [["t9999", 0.9]]}, "map")
    msg = _error(tmp_path_factory, "storage_key_t9999", [["storage", "battery_built_in", "availability", value]],
                 BUILT_IN_CHAIN)
    # The time-series check of the storage's node reports the same value in the same stage.
    assert ("Period maps that the model cannot read:\n  storage 'battery_built_in', parameter 'availability' "
            "(alternative 'storage_key_t9999'): map keys 't9999' are neither periods nor time steps of any timeline "
            "in the database, so the value matches nothing. Key the map by period (p2020: ..., p2030: ...), or "
            "remove the value.") in msg, msg
