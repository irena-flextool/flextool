"""The engine's own defaults are those of the shipped schema.

A run needs a database with FlexTool's defaults (``_database_checks.check_defaults``), but the readers do not all take them
from it: some have the value in Python.  Two ties:

* the named constants, against ``schemas/spinedb_schema.json``;
* a whole model: a scenario whose entities rely on the defaults has the LP of the same scenario with each default
  written out as a value.  This sees the numbers written inline too, and a reader that drops a default when another
  entity of the class has a value.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from spinedb_api import from_database, to_database

from flextool.engine import run_chain_from_db
from flextool.engine.input import _lifetime_roles
from flextool.engine.preprocess import _annuity
from flextool.engine.preprocess.emit import _mid_sets
from flextool.engine.preprocess.params import _discount
from flextool.engine.preprocess.params._direct import PENALTY_RESERVE_DEFAULT
from flextool.representative_periods import netload_inputs
from flextool.units_of_measure import DEFAULT_A
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration.common import add_floor_alternative
from flextool.update_flextool.extensions import shipped_definition_default, shipped_definitions
from flextool.update_flextool.fixture_schema import unpack_value
from tests.db_utils import FIXTURES, new_db
from tests.engine._lp_rows import assert_same_lp
from tests.engine._unit_db import b64, make_db
from tests.model._n_1_db import SOLVE
from tests.model.test_n_1_injection import _replaced_by

ENTITIES = ("unit", "connection", "storage")


@pytest.mark.parametrize(("constant", "classes", "parameter"), [
    (_lifetime_roles.LIFETIME_METHOD_DEFAULT, ENTITIES, "lifetime_method"),
    (_lifetime_roles.END_OF_LIFE_METHOD_DEFAULT, ENTITIES, "end_of_life_method"),
    (_annuity.DEFAULT_DISCOUNT_RATE, ENTITIES, "discount_rate"),
    (_mid_sets.DEFAULT_NODE_TYPE, ("node",), "node_type"),
    (_mid_sets._CT_METHOD_REGULAR, ("connection",), "transfer_method"),
    (_mid_sets._CT_METHOD_CONSTANT, ("unit",), "conversion_method"),
    (_mid_sets._INFLOW_METHOD_DEFAULT, ("node",), "inflow_method"),
    (_mid_sets._PENALTY_METHOD_DEFAULT, ("node",), "penalty_method"),
    (_mid_sets._STORAGE_BINDING_METHOD_DEFAULT, ("storage",), "storage_binding_method"),
    (_discount._INFL_OFFSET_INV_DEFAULT, ("model",), "discount_offset_investment"),
    (_discount._INFL_OFFSET_OPS_DEFAULT, ("model",), "discount_offset_operations"),
    (PENALTY_RESERVE_DEFAULT, ("reserve__upDown__group",), "penalty_reserve"),
    (DEFAULT_A, ("node",), "unit_of_measure"),
    (netload_inputs._PROFILE_METHOD_DEFAULT, ("unit__node__profile",), "profile_method"),
], ids=lambda v: v if isinstance(v, str) else None)
def test_a_constant_is_the_shipped_default(constant, classes, parameter) -> None:
    assert {cls: shipped_definition_default(cls, parameter) for cls in classes} == dict.fromkeys(classes, constant)


#: Input errors when written out, although they are the default: the entity's method has no use for them (a storage that
#: is its node; a solve without ``stochastic_branches``).
REFUSED = {("solve", "invest_solve_branching_method"), *(("storage", name) for name in (
    "efficiency", "is_non_synchronous", "other_operational_cost_method", "penalty_down", "penalty_up"))}
DEFAULTS = {key: shipped_definition_default(*key) for key in shipped_definitions()
            if key != ("model", "version") and shipped_definition_default(*key) is not None}
#: Dropped whatever the value: no reserve link or group of the fixture relies on these defaults.
DROPPED = ("max_share", "reliability", "penalty_reserve")


def _lps(tmp_path: Path, fixture: str, scenario: str, written: bool) -> list:
    """The steps of *scenario* without the values that equal a default and those of :data:`DROPPED`, so that their
    entities rely on it; *written*: with each default as a value of every entity, in an alternative below all others."""
    data = json.loads((FIXTURES / fixture).read_text(encoding="utf-8"))
    data["parameter_values"] = [row for row in data["parameter_values"] if (row[0], row[2]) not in DEFAULTS
                                or row[2] not in DROPPED and from_database(*unpack_value(row[3])) != DEFAULTS[(row[0], row[2])]]
    url = new_db(tmp_path / f"{written}.sqlite", data)
    if written:
        with open_database_mapping(url) as db:
            add_floor_alternative(db, "defaults", "FlexTool's defaults written out")
            for (cls, parameter), default in DEFAULTS.items():
                if (cls, parameter) in REFUSED:
                    continue
                value, kind = to_database(default)
                for entity in db.find_entities(entity_class_name=cls):
                    db.add_parameter_value(entity_class_name=cls, entity_byname=entity["entity_byname"],
                                           parameter_definition_name=parameter, alternative_name="defaults",
                                           value=value, type=kind)
            db.commit_session("defaults written out")
    return list(run_chain_from_db(url, scenario, work_folder=tmp_path / f"work_{written}", keep_solutions=True).values())


#: Reserves, CO2 and a capacity margin; a built-in storage with investments elsewhere in the class.
EACH_TIME = ("network_coal_wind_reserve_co2_capacity_margin", "wind_battery_round_trip")
#: User constraints, lifetimes, ramps, demand response, ladders, inertia, retirement, rolls; all in one; forecasts.
AT_NIGHT = [("tests.json", name) for name in (
    "coal_chp_extraction", "wind_battery_invest_lifetime_choice", "coal_ramp_limit", "dr_shift_demand",
    "coal_ladder_cumulative", "coal_wind_inertia", "coal_retire", "fullYear_roll", "network_all_tech",
    "test_a_lot_but_not_multi_year")] + [("stochastics.json", "2_day_stochastic_dispatch"),
                                         ("case14_dc_power_flow.json", "dc_opf_test")]


@pytest.mark.solver
@pytest.mark.parametrize(("fixture", "scenario"), [
    *(("tests.json", name) for name in EACH_TIME),
    *(pytest.param(*case, marks=pytest.mark.nightly_heavy) for case in AT_NIGHT)])
def test_the_engine_reads_the_shipped_defaults(tmp_path, fixture, scenario) -> None:
    for relying, written in zip(_lps(tmp_path, fixture, scenario, False), _lps(tmp_path, fixture, scenario, True),
                                strict=True):
        assert_same_lp(relying, written)


#: Of N-1 security, whole units and how much fails.
N_1_AND_FAILURES = [("group", "n_1_monitored_lines"), ("group", "n_1_outage_method"), ("group", "penalty_n_1_overload"),
                    ("solve", "n_1_solve_method"), ("solve", "reduce_network_detail_method"), ("connection", "capacity_integrality_method"),
                    ("connection", "large_failure_method"), ("connection", "post_outage_rating_ratio"), ("storage", "large_failure_method"),
                    ("unit", "large_failure_method")]


@pytest.mark.solver
def test_a_network_with_n_1_security_reads_the_shipped_defaults(tmp_path_factory) -> None:
    """The town of ``test_n_1_injection`` with a failing storage in the place of U, a storage that is its node, and a group without N-1 security
    whose connection is no AC line: every default written out is the same LP."""
    model = _replaced_by("storage", listed=True).node("W", reserve=False).add("storage", "pond", storage_method="node_is_the_storage", unit_size_energy=10.0,
                                                                                      number_of_existing_storages=1.0)
    model.add("storage__node", ["pond", "W"]).node("V", reserve=False).link("pipe", "W", "V", existing=10.0)
    model.add("group", "others").add("group__connection", ["others", "pipe"])
    entities, values = model.rows()
    names = {cls: sorted({e[1] for e in entities if e[0] == cls}) for cls in ("group", "connection", "storage", "unit")} | {"solve": [SOLVE]}
    given = {(v[0], str(v[1]), v[2]) for v in values}
    written = [[cls, name, parameter, b64(DEFAULTS[cls, parameter])] for cls, parameter in N_1_AND_FAILURES for name in names[cls]
               if (cls, name, parameter) not in given]
    relying, with_all = (_step(tmp_path_factory, alt, entities, rows) for alt, rows in (("rely", values), ("written", values + written)))
    assert relying.flex_data.n_1_injection is not None
    assert_same_lp(relying, with_all)


def _step(tmp_path_factory, alt: str, entities: list, values: list):
    url, scenario = make_db(tmp_path_factory, alt=alt, entities=entities, values=values, base_chain=["init"])
    [step] = run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(alt), keep_solutions=True).values()
    return step
