"""Putting back an empty method parameter default changes no result (what the upgrade to data version 90 says).

A run uses FlexTool's method defaults when none is stored.  Each case builds one fixture twice: the database as
shipped, and the same database with its method parameter defaults emptied (``NULL``, as an old Spine library or an
example of FlexTool 3.23 to 4.1.1 left them).  Both are solved and every
solve's objective, column names and column values must be equal (twin == case; one process, so exactly equal).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from spinedb_api import from_database

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.fixture_schema import unpack_value
from flextool.update_flextool.shipped_defaults import default_differences, shipped_method_defaults
from tests.db_utils import new_db
from tests.engine._lp_rows import assert_same_lp
from tests.update_flextool._value_list_cases import clear_defaults

#: The nightly tier.  On a pull request test_v90_shipped_defaults puts the empty defaults back; here a model is solved
#: with them.
pytestmark = pytest.mark.nightly_heavy

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
#: The defaults that a run does not take as FlexTool's when they are empty, and what it takes instead.  The upgrade to
#: data version 90 writes that on the entities, or names them (``constraint.sense``): ``test_v90_shipped_defaults``.
NOT_NEUTRAL = {
    "unit__node__profile.profile_method": "no limit",
    "storage.storage_method": "node_is_the_storage",
    "constraint.sense": "not enforced",
}
#: The two profile classes whose default version 90 changes were *none* until then, which an empty one still is.
CHANGED = {"connection__profile.profile_method", "storage__profile.profile_method"}
#: Scenarios of ``tests.json`` that rely on the defaults once the values equal to them are gone: user constraints, a
#: built-in storage, profiles, reserves, CO2, investments with lifetimes, ramps, demand response, ladders, retirement.
RELYING = ("coal_chp_extraction", "wind_battery_round_trip", "network_coal_wind_reserve_co2_capacity_margin",
           "wind_battery_invest_lifetime_choice", "coal_ramp_limit", "dr_shift_demand", "coal_ladder_cumulative",
           "coal_wind_inertia", "coal_retire", "fullYear_roll")
ALL = sorted({".".join(k) for k in shipped_method_defaults()} - set(NOT_NEUTRAL) - CHANGED)


def _build(tmp_path: Path, fixture: str, stem: str, emptied) -> str:
    path = tmp_path / f"{stem}.sqlite"
    url = new_db(path, FIXTURES / fixture)
    if emptied:
        clear_defaults(path, emptied, None)
        with open_database_mapping(url) as db:
            assert [f"{d.entity_class}.{d.parameter}" for d in default_differences(db)] == sorted(emptied)
    return url


def _run(tmp_path_factory, url: str, scenario: str) -> dict:
    from flextool.engine import run_chain_from_db

    steps = run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp("work"), keep_solutions=True)
    assert steps and all(s.solution is not None for s in steps.values())
    return steps


def _assert_same_results(shipped: dict, emptied: dict) -> None:
    assert list(shipped) == list(emptied)
    for name, a in shipped.items():
        b = emptied[name]
        assert a.solution.obj == b.solution.obj, name
        assert a.solution.col_names == b.solution.col_names, name
        assert np.array_equal(a.solution.col_value, b.solution.col_value), name


@pytest.mark.solver
@pytest.mark.parametrize(("fixture", "scenario", "emptied"), [
    # groups invest_stochastic (node town) and rolling_stochastic have no include_stochastics in this scenario;
    # the storage nodes rely on the storage method defaults; every method parameter default emptied
    ("stochastics.json", "2_day_stochastic_dispatch", ALL),
    # DC power flow: nodes commodity_gen1/2 have no node_type of their own, so with node.node_type emptied the
    # engine takes them as balance nodes (FlexTool's default), as the shipped default does
    ("case14_dc_power_flow.json", "dc_opf_test", ALL),
], ids=["stochastic", "dc_power_flow"])
def test_emptied_method_parameter_defaults_give_the_shipped_results(tmp_path, tmp_path_factory, fixture, scenario,
                                                                    emptied) -> None:
    shipped = _run(tmp_path_factory, _build(tmp_path, fixture, "shipped", ()), scenario)
    emptied_run = _run(tmp_path_factory, _build(tmp_path, fixture, "emptied", emptied), scenario)
    _assert_same_results(shipped, emptied_run)
    if fixture.startswith("case14"):
        last = next(reversed(list(emptied_run.values())))
        assert {"commodity_gen1", "commodity_gen2"} <= set(last.flex_data.nodeBalance["n"].cast(str).to_list())


# -- a model whose entities rely on the defaults ---------------------------------------------------------------------

def _on_the_defaults(data: dict) -> None:
    """The packed fixture *data* without the values that equal FlexTool's default: their entities rely on it."""
    shipped = shipped_method_defaults()
    data["parameter_values"] = [
        row for row in data["parameter_values"]
        if (row[0], row[2]) not in shipped or from_database(*unpack_value(row[3])) != shipped[(row[0], row[2])]]


def _lps(tmp_path_factory, scenario: str, emptied) -> list:
    """The steps of *scenario* of ``tests.json`` :func:`_on_the_defaults`, with the defaults *emptied*."""
    data = json.loads((FIXTURES / "tests.json").read_text(encoding="utf-8"))
    _on_the_defaults(data)
    path = tmp_path_factory.mktemp("relying") / "db.sqlite"
    url = new_db(path, data)
    clear_defaults(path, emptied, None)
    return list(_run(tmp_path_factory, url, scenario).values())


@pytest.mark.solver
@pytest.mark.parametrize("scenario", RELYING)
def test_a_model_on_the_defaults_is_the_same_without_them(tmp_path_factory, scenario) -> None:
    for with_defaults, without in zip(_lps(tmp_path_factory, scenario, ()), _lps(tmp_path_factory, scenario, ALL),
                                      strict=True):
        assert_same_lp(with_defaults, without)


@pytest.mark.solver
@pytest.mark.parametrize("name", list(NOT_NEUTRAL))
def test_the_defaults_that_are_not_neutral(tmp_path_factory, name) -> None:
    """Each alone changes the model (or stops it) in some scenario of :data:`RELYING`: the check above would see it."""
    def changes(scenario: str) -> bool:
        try:
            for a, b in zip(_lps(tmp_path_factory, scenario, ()), _lps(tmp_path_factory, scenario, [name]),
                            strict=True):
                assert_same_lp(a, b)
        except (AssertionError, FlexToolConfigError):
            return True
        return False

    assert any(changes(scenario) for scenario in RELYING)
