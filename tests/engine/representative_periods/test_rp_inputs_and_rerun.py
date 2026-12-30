"""The representative-period preprocessor's database reads and writes, on ``tests.json`` plus one override
alternative (scenario ``5weeks_invest_fullYear_dispatch_coal_wind``'s chain: an investment solve on five weeks,
then a full-year dispatch).

* which solves get the representative timeset, and what a rerun into the same alternative leaves;
* a region's demand level ``D_r`` counts demand (negative constant inflow), not supply;
* a stochastic profile is skipped by name, not a crash;
* a unit ``existing`` given per period is read.
"""

from __future__ import annotations

import pytest
import spinedb_api as api

from flextool.representative_periods.force_include import _mean_availability
from flextool.representative_periods.netload_inputs import read_netload_inputs
from flextool.representative_periods.preprocess import (
    _read_region_maps,
    _read_time_series,
    preprocess_representative_periods,
)
from flextool.update_flextool.db_handle import open_database_mapping
from tests.engine._unit_db import b64, make_db

CHAIN = ["init", "west", "coal", "coal_invest", "wind", "wind_invest", "fullYear", "5weeks", "5weeks_only_invest"]
INVEST = "invest_1year_5weeks"
DISPATCH = "y2020_fullYear_dispatch"


def _filtered(mapping, scenario: str):
    """*mapping* filtered to *scenario*, its values fetched."""
    api.filters.scenario_filter.scenario_filter_from_dict(
        mapping, api.filters.scenario_filter.scenario_filter_config(scenario))
    mapping.fetch_all("parameter_value")
    return mapping


def _repointed(url: str, alternative: str) -> dict[str, list[str]]:
    """``{solve: [its period_timeset values]}`` of the solves *alternative* repoints."""
    out: dict[str, list[str]] = {}
    with open_database_mapping(url) as db:
        for pv in db.get_parameter_value_items(entity_class_name="solve", alternative_name=alternative):
            if pv["parameter_definition_name"] == "period_timeset":
                out[pv["entity_byname"][0]] = list(api.from_database(pv["value"], pv["type"]).values)
    return out


def test_preprocess_repoints_only_the_investment_solves_by_default(tmp_path_factory):
    """Without ``solves`` only the solve with ``invest_periods`` goes on the representative timeset; the full-year
    dispatch keeps its own (``fullYear``)."""
    url, scenario = make_db(tmp_path_factory, alt="rp_default_solves", values=[], base_chain=CHAIN)
    name = preprocess_representative_periods(url, scenario, n_rp=3, period_length=24, alternative_name="rp_alt")
    assert _repointed(url, "rp_alt") == {INVEST: [name]}


def test_a_rerun_into_the_alternative_keeps_only_its_own_solves(tmp_path_factory):
    """A first run repoints the investment and the dispatch solve, a second into the same alternative only the
    investment solve: the dispatch's repoint of the first run is gone."""
    url, scenario = make_db(tmp_path_factory, alt="rp_rerun", values=[], base_chain=CHAIN)
    first = preprocess_representative_periods(url, scenario, n_rp=3, period_length=24, alternative_name="rp_alt",
                                              solves=[INVEST, DISPATCH])
    assert _repointed(url, "rp_alt") == {INVEST: [first], DISPATCH: [first]}
    second = preprocess_representative_periods(url, scenario, n_rp=2, period_length=48, alternative_name="rp_alt",
                                               solves=[INVEST])
    assert _repointed(url, "rp_alt") == {INVEST: [second]}


def test_region_demand_counts_demand_not_supply(tmp_path_factory):
    """``west`` takes a constant inflow of -50 (demand) and a new node ``hydro`` +30 (supply), both in region
    ``electricity``: D_r = 50, not |−50| + |30| = 80."""
    values = [["node", "west", "inflow", b64(-50.0, "float")], ["node", "hydro", "inflow", b64(30.0, "float")]]
    entities = [["node", "hydro", None], ["group__node", ["electricity", "hydro"], None]]
    url, scenario = make_db(tmp_path_factory, alt="rp_region_demand", values=values, base_chain=CHAIN,
                            entities=entities)
    with open_database_mapping(url) as db:
        _profiles, _inflows, scalars = _read_time_series(_filtered(db, scenario))
        _rp, region_demand, _rn = _read_region_maps(db, ["electricity"], scalars)
    assert scalars["west"] == -50.0 and scalars["hydro"] == 30.0
    assert region_demand == {"electricity": 50.0}


def _stochastic(value: float) -> list:
    """A two-branch stochastic profile (branch → time → value) over the full year."""
    times = [[f"t{i:04d}", value] for i in range(1, 8761)]
    branch = {"type": "map", "index_type": "str", "index_name": "time", "data": times}
    return b64({"index_type": "str", "index_name": "branch", "data": [["realized", branch], ["dry", branch]]},
               "map")


def test_a_stochastic_profile_is_skipped_by_name(tmp_path_factory, capsys):
    """A profile with a value per forecast branch is not a series of the timeline: both readers leave it out and
    say so, the preprocessor does not crash."""
    values = [["profile", "wind_profile", "profile", _stochastic(0.3)]]
    url, scenario = make_db(tmp_path_factory, alt="rp_stochastic", values=values, base_chain=CHAIN)
    with open_database_mapping(url) as db:
        profiles, _inflows, _scalars = _read_time_series(_filtered(db, scenario))
        netload = read_netload_inputs(db)
    assert "wind_profile" not in profiles
    assert "wind_profile" not in netload.profiles
    out = capsys.readouterr().out
    assert "Skipping the profile of 'wind_profile': it is stochastic" in out
    # The whole run goes through (the clustering then uses the inflows).
    preprocess_representative_periods(url, scenario, n_rp=3, period_length=24, alternative_name="rp_alt")


def test_a_period_map_existing_reads_its_first_period(tmp_path_factory, capsys):
    """``wind_plant`` existing = {p2020: 100, p2025: 250} MW: the net-load signal takes 100 MW (the first period)
    and says so; before, the map read as 0 MW without a word."""
    existing = b64({"index_type": "str", "index_name": "period", "data": [["p2020", 100.0], ["p2025", 250.0]]},
                   "map")
    url, scenario = make_db(tmp_path_factory, alt="rp_existing_map", values=[["unit", "wind_plant", "existing",
                                                                                existing]], base_chain=CHAIN)
    with open_database_mapping(url) as db:
        netload = read_netload_inputs(_filtered(db, scenario))
    assert netload.vre["wind_plant"].existing_cap == pytest.approx(100.0)
    assert "wind_plant: existing is given per period; the net load uses its first period p2020 (100" in \
        capsys.readouterr().out


def test_the_profile_of_a_split_unit_counts_in_each_region_by_its_share(tmp_path_factory):
    """wind is at *west* and, by its ``fixed_flow_share`` 0.7 and 0.3, at *far*, which alone has the profile: it counts 0.7 in the region of west, 0.3
    in that of far and 1 where both are.  In a region it is averaged with the other profiles by these weights: 0.3 of a profile 1 beside one of 0: 0.3 / 1.3."""
    entities = [["node", "far", None], ["unit__outputNode", ["wind_plant", "far"], None], ["unit__node__profile", ["wind_plant", "far", "wind_profile"], None],
                *([kind, name, None] for region, nodes in (("g_west", ["west"]), ("g_far", ["far"]), ("g_both", ["west", "far"]))
                  for kind, name in (("group", region), *(("group__node", [region, n]) for n in nodes)))]
    values = [["unit__outputNode", ["wind_plant", n], "fixed_flow_share", b64(share)] for n, share in (("west", 0.7), ("far", 0.3))]
    url, scenario = make_db(tmp_path_factory, alt="rp_split", values=values, base_chain=CHAIN, entities=entities)
    with open_database_mapping(url) as db:
        found, _demand, _nodes = _read_region_maps(_filtered(db, scenario), ["g_west", "g_far", "g_both"], {})
    assert {region: weights.get("wind_profile") for region, weights in found.items()} == {"g_west": 0.7, "g_far": 0.3, "g_both": 1.0}
    keys = ["t1", "t2"]
    series = {"a": [("t1", 1.0), ("t2", 0.0)], "b": [("t1", 0.0), ("t2", 0.0)]}
    assert list(_mean_availability(series, keys, {"a": 0.3, "b": 1.0})) == pytest.approx([0.3 / 1.3, 0.0])
