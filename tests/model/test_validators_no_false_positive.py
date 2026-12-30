"""The input checks of #104 / #213 / #170, items 46 / 65 and audit bug 8 raise nothing on the shipped data.

Every scenario of ``tests/fixtures/tests.json``, of ``h2_trade_parity.json`` (representative periods), of
``stoch_two_period.json`` and ``stochastics.json`` (stochastic branch periods), of the three
``lh2_three_region*.json`` (a tests.json schema with its own topology, periods y2030 / y2040) and of each canonical JSON
(``flextool/schemas/canonical_databases``) is read as ``input_derivation.run`` reads it (the profile alternatives from the whole database, then the scenario
filter) and goes through ``validate_profile_links``, ``validate_basic_sanity``,
``validate_zero_conversion_coeff``, ``validate_period_keys`` (with the whole database's periods) and
``validate_timeline_timestep_duration`` (no solve), then ``warn_node_connections`` (#276), ``validate_names``,
``validate_connection_nodes`` and ``validate_constraint_keys`` (with the whole database's constraints).  ``case14_dc_power_flow.json``
and ``null_override_clears_map.json`` are read too (they hold nodes the #276 check names).  None may raise, and none
may warn except as listed in ``EXPECTED``: every zero ``conversion_flow_coeff`` of these files is tied by a user
constraint, and the maps keyed by constraint names (``constraint_flow_coeff``) are not period maps.  The expected
warnings: the deliberate negative ``existing`` of the anti_energy_plant example (scenario test_a_lot of
``tests.json`` and of the ``templates_examples.json`` generated from it); the demand node ``west`` without units in
the five scenarios that test the inflow alone; ``ARG_HBI`` of h2_trade_parity's no-carrier-storage scenario; the
bare nodes of null_override_clears_map (they hold the parameter under test); case14's fuel nodes commodity_gen1/2
(node_type balance, only drained by the generators).
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest
import spinedb_api as api

from flextool._resources import package_data_path
from tests._support.coded_warnings import capture_coded
from tests.db_utils import new_db
from flextool.update_flextool.db_handle import open_database_mapping

FLEXTOOL_ROOT = Path(__file__).resolve().parents[2]
CANONICAL = sorted(Path(str(package_data_path("schemas/canonical_databases"))).glob("*.json"))
# h2_trade_parity: representative periods; stoch_two_period / stochastics: stochastic branch periods.
SOURCES = [FLEXTOOL_ROOT / "tests" / "fixtures" / name
           for name in ("tests.json", "h2_trade_parity.json", "stoch_two_period.json", "stochastics.json",
                        "case14_dc_power_flow.json", "null_override_clears_map.json", "lh2_three_region.json",
                        "lh2_three_region_rp_invest.json", "lh2_three_region_trade_invest.json")] + CANONICAL


# The coded warnings of a scenario as ``<code> <name>: <details>`` lines (tests/_support/coded_warnings.py).
_ANTI_ENERGY = "W-0223 anti_energy_plant: existing = -50 (alternative 'anti_energy_plant')\n"


def _empty_with_inflow(node: str, alt: str) -> str:
    return f"W-0300 {node}: inflow in alternative '{alt}'\n"


def _empty(*nodes: str) -> str:
    return "".join(f"W-0301 {n}: \n" for n in nodes)


def _only_drained(*nodes: str) -> str:
    return "".join(f"W-0302 {n}: node_type balance\n" for n in nodes)


_WEST = {s: _empty_with_inflow("west", "west")
         for s in ("base", "base_weighted", "capacity_margin", "fullYear", "scale_to_peak_flow")}
# {source stem: {scenario: the coded warnings}}: the warnings the shipped data is meant to raise.
EXPECTED = {
    "tests": {"test_a_lot": _ANTI_ENERGY, **_WEST},
    "templates_examples": {"test_a_lot": _ANTI_ENERGY, **_WEST},
    "h2_trade_parity": {"scenario_test_6h_no_carrier_storage": _empty_with_inflow("ARG_HBI", "shared")},
    "null_override_clears_map": {"nulled_mixed": _empty("node_cleared", "node_keep", "node_partial"),
                                 "nulled_only": _empty("node_cleared"),
                                 "with_map": _empty("node_cleared", "node_keep", "node_partial")},
    "case14_dc_power_flow": {"dc_opf_test": _only_drained("commodity_gen1", "commodity_gen2")},
}


def _build(json_path: Path, work: Path) -> str:
    from flextool.update_flextool.db_migration import migrate_database
    from flextool.update_flextool.initialize_database import initialize_database

    sqlite = (work / f"{json_path.stem}.sqlite").resolve()
    if json_path.parent.name == "canonical_databases":
        initialize_database(str(json_path), str(sqlite))
        url = f"sqlite:///{sqlite}"
        migrate_database(url)
        return url
    return new_db(sqlite, json_path)


#: The subquery makers the scenario filter overrides (``spinedb_api.filters.scenario_filter``); restoring them is how
#: spinedb_api's own database server clears a filter.
_FILTERED_SUBQUERIES = ("entity_element", "entity", "entity_group", "entity_location", "entity_alternative",
                        "parameter_value", "alternative", "scenario", "scenario_alternative")


def _clear_scenario_filter(db) -> None:
    """Undo ``scenario_filter_from_dict``: the original subqueries back (each restore empties that table's items
    and those that refer to them, so the next scenario reads its own) and no filter config."""
    for name in _FILTERED_SUBQUERIES:
        getattr(db, f"restore_{name}_sq_maker")()
    db.get_filter_configs().clear()


def _check_scenarios(url: str) -> dict[str, str]:
    """``{scenario: its coded warnings}`` for every scenario of the database at *url*, through one mapping: the
    whole-database facts are read once, then each scenario is filtered in turn and read as ``input_derivation.run``
    reads it."""
    from flextool.input_data import load_input
    from flextool.input_derivation import _validators as v
    from flextool.input_derivation._validators._constraint_keys import constraint_keyed_parameters
    from flextool.spinedb_backend import SpineDBBackend
    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping

    texts = {}
    with open_database_mapping(url) as db:
        scenarios = sorted(s["name"] for s in db.find_scenarios())
        db.fetch_all("entity")
        db.fetch_all("parameter_value")
        whole = v.database_time_facts(db)
        for scenario in scenarios:
            data = load_input(url, scenario, parameters=constraint_keyed_parameters())
            api.filters.scenario_filter.scenario_filter_from_dict(
                db, api.filters.scenario_filter.scenario_filter_config(scenario))
            try:
                view = StorageViewMapping(db)  # the storages as input_derivation.run reads them
                backend = SpineDBBackend.__new__(SpineDBBackend)
                backend._db = view
                backend._api = api
                backend._scenario_name = scenario
                with capture_coded() as got:
                    v.validate_profile_links(view, data.whole.profile_alternatives)
                    v.validate_basic_sanity(backend)
                    v.validate_zero_conversion_coeff(view)
                    v.validate_timeline_timestep_duration(view)
                    v.validate_period_keys(backend, whole)
                    v.warn_node_connections(view)
                    v.validate_names(data)
                    v.validate_connection_nodes(db)
                    v.validate_constraint_keys(data)
            finally:
                _clear_scenario_filter(db)
            texts[scenario] = "".join(f"{call.code} {name}: {call.details.get(name, '')}\n"
                                      for call in got.calls for name in call.names)
    return texts


@pytest.mark.parametrize("source", SOURCES, ids=lambda p: p.stem)
def test_shipped_scenarios_pass_the_input_checks(tmp_path_factory, source: Path) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        url = _build(source, tmp_path_factory.mktemp(source.stem))
    texts = _check_scenarios(url)
    assert texts, source
    messages = {scenario: text for scenario, text in texts.items() if text}
    assert messages == EXPECTED.get(source.stem, {}), messages
