"""Profile links without profile data (#104).

``unit__node__profile.profile_method`` defaults to ``upper_limit`` and a profile without a value is 0, so a link to
a profile that has no value in the scenario held the flow at 0 without a word (``coal`` with such a link on
``coal_plant`` solved to the coal-off objective).  ``validate_profile_links`` (``input_derivation.run``, before the
parameter read) now stops the run; ``lower_limit`` / ``none`` stay allowed, and a ``storage__profile`` /
``connection__profile`` link without a ``profile_method`` (default ``none``: not applied) gets a warning.

Databases: ``tests/fixtures/tests.json`` + one override alternative on ``init, west, coal`` (base objective
1 144 037 750, pinned in the existing suite).  ``wind_profile`` has its value only in alternative ``wind``, which
this chain does not include.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import PLANT_CHAIN, b64, make_db, run
from flextool.update_flextool.db_handle import open_database_mapping

COAL_OBJECTIVE = 1_144_037_750.0


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _db(tmp_path_factory, alt: str, values: list, entities: list) -> tuple[str, str]:
    return make_db(tmp_path_factory, alt=alt, values=values, base_chain=PLANT_CHAIN, entities=entities)


def _validate(url: str, scenario: str) -> None:
    """The check as ``input_derivation.run`` calls it: on the storage view of the scenario, the profile
    alternatives from the whole database."""
    from flextool.input_derivation._validators import validate_profile_links, value_alternatives
    from flextool.spinedb_backend import SpineDBBackend
    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping

    with open_database_mapping(url) as whole:
        alternatives = value_alternatives(whole, "profile", "profile")
    with SpineDBBackend(url, scenario) as backend:
        validate_profile_links(StorageViewMapping(backend._db), alternatives)


GHOST = [["profile", "ghost", None], ["unit__node__profile", ["coal_plant", "west", "ghost"], None]]


def test_link_to_a_profile_without_data_stops_the_run(tmp_path_factory) -> None:
    url, scen = _db(tmp_path_factory, "b104_ghost", [], GHOST)
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    assert str(err.value) == (
        "Profile links without profile data:\n  unit__node__profile (coal_plant, west, ghost): profile 'ghost' has "
        "no value in any alternative, so it holds the flow at 0 (profile_method is upper_limit (the default)). "
        "Give the profile a value in an alternative of the scenario, set profile_method lower_limit or none, or "
        "remove the link.")


def test_error_names_the_alternative_that_holds_the_profile(tmp_path_factory) -> None:
    url, scen = _db(tmp_path_factory, "b104_wind", [],
                    [["unit__node__profile", ["coal_plant", "west", "wind_profile"], None]])
    with pytest.raises(FlexToolConfigError) as err:
        _validate(url, scen)
    msg = str(err.value)
    assert ("unit__node__profile (coal_plant, west, wind_profile): profile 'wind_profile' has no value in this "
            "scenario: its value is only in alternative 'wind', which the scenario does not include, so it holds "
            "the flow at 0") in msg, msg
    assert "Add alternative 'wind' to the scenario" in msg, msg


def test_fixed_method_without_data_is_an_error(tmp_path_factory) -> None:
    url, scen = _db(tmp_path_factory, "b104_fixed", [
        ["unit__node__profile", ["coal_plant", "west", "ghost"], "profile_method", b64("fixed", "str")]], GHOST)
    with pytest.raises(FlexToolConfigError) as err:
        _validate(url, scen)
    assert "holds the flow at 0 (profile_method is fixed)" in str(err.value), str(err.value)


def test_lower_limit_without_data_runs_unchanged(tmp_path_factory) -> None:
    """A floor of 0 does nothing: the coal objective is the base one."""
    with capture_coded() as got:
        steps = run(tmp_path_factory, *_db(tmp_path_factory, "b104_lower", [
            ["unit__node__profile", ["coal_plant", "west", "ghost"], "profile_method", b64("lower_limit", "str")]],
            GHOST))
    assert list(steps.values())[-1].solution.obj == pytest.approx(COAL_OBJECTIVE, rel=1e-9)
    assert "W-0306" not in got.codes()


#: A storage ``store`` on node ``west`` (data version 85): its entities and values in the override alternative.
STORE = [["storage", "store", None], ["storage__node", ["store", "west"], None]]
STORE_VALUES = [["storage", "store", "storage_method", b64("node_is_the_storage", "str")],
                ["storage", "store", "unit_size_energy", b64(10.0, "float")]]


def test_storage_profile_without_method_warns(tmp_path_factory) -> None:
    """The link is named as entered, ``storage__profile (store, ghost)``, not as the storage view's internal
    ``node__profile (west, ghost)``."""
    with capture_coded() as got:
        _validate(*_db(tmp_path_factory, "b104_node", STORE_VALUES,
                       [["profile", "ghost", None], *STORE, ["storage__profile", ["store", "ghost"], None]]))
    assert got.names("W-0306", cls="storage__profile") == ["store, ghost"]
    assert got.names("W-0306", cls="node__profile") == []


def test_storage_profile_upper_limit_without_data_names_the_storage(tmp_path_factory) -> None:
    url, scen = _db(tmp_path_factory, "b104_store_upper", [
        *STORE_VALUES, ["storage__profile", ["store", "ghost"], "profile_method", b64("upper_limit", "str")]],
        [["profile", "ghost", None], *STORE, ["storage__profile", ["store", "ghost"], None]])
    with pytest.raises(FlexToolConfigError) as err:
        _validate(url, scen)
    assert str(err.value).startswith("Profile links without profile data:\n  storage__profile (store, ghost): "
                                     "profile 'ghost' has no value in any alternative, so it holds the storage "
                                     "state at 0 (profile_method is upper_limit)."), str(err.value)


def test_explicit_none_and_profiles_with_data_are_silent(tmp_path_factory) -> None:
    with capture_coded() as got:
        _validate(*_db(tmp_path_factory, "b104_quiet", [
            *STORE_VALUES, ["storage__profile", ["store", "ghost"], "profile_method", b64("none", "str")],
            ["profile", "ghost", "profile", b64(0.5, "float")]],
            [["profile", "ghost", None], *STORE, ["storage__profile", ["store", "ghost"], None],
             ["unit__node__profile", ["coal_plant", "west", "ghost"], None]]))
    assert got.codes() == []


# A built-in storage's profile links are named as entered, whatever internal part the view puts them on (D16).
BUILT_IN_SIZES = {"round_trip": {"unit_size_flow": 1.0},
                  "separate": {"unit_size_charge": 1.0, "unit_size_discharge": 1.0}}


def _built_in(method: str, target: str, profile_method: str | None) -> tuple[list, list]:
    from tests.engine._unit_db import b64_auto

    raw = {"storage_method": method, "unit_size_energy": 10.0, **BUILT_IN_SIZES[method]}
    values = [["storage", "S", k, b64_auto(v)] for k, v in raw.items()]
    values.append(["storage__profile", ["S", "ghost"], "profile_target", b64_auto(target)])
    if profile_method is not None:
        values.append(["storage__profile", ["S", "ghost"], "profile_method", b64_auto(profile_method)])
    entities = [["profile", "ghost", None], ["storage", "S", None], ["storage__node", ["S", "west"], None],
                ["storage__profile", ["S", "ghost"], None]]
    return entities, values


@pytest.mark.parametrize("method", ["round_trip", "separate"])
@pytest.mark.parametrize("target", ["state", "charge", "discharge"])
def test_built_in_storage_profile_without_method_warns_as_entered(tmp_path_factory, method, target) -> None:
    entities, values = _built_in(method, target, None)
    with capture_coded() as got:
        _validate(*_db(tmp_path_factory, f"b104_bi_{method}_{target}", values, entities))
    assert got.names("W-0306") == ["S, ghost"]
    assert got.names("W-0306", cls="storage__profile") == ["S, ghost"]


@pytest.mark.parametrize("method", ["round_trip", "separate"])
@pytest.mark.parametrize("target", ["state", "charge", "discharge"])
def test_built_in_storage_profile_without_data_names_the_storage(tmp_path_factory, method, target) -> None:
    entities, values = _built_in(method, target, "upper_limit")
    url, scen = _db(tmp_path_factory, f"b104_bi_up_{method}_{target}", values, entities)
    with pytest.raises(FlexToolConfigError) as err:
        _validate(url, scen)
    held = "the storage state" if target == "state" else "the flow"
    assert str(err.value) == (
        "Profile links without profile data:\n  storage__profile (S, ghost): profile 'ghost' has no value in any "
        f"alternative, so it holds {held} at 0 (profile_method is upper_limit). Give the profile a value in an "
        "alternative of the scenario, set profile_method lower_limit or none, or remove the link.")
