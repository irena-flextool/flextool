"""Profile links without profile data (#104).

``profile_method`` defaults to ``upper_limit`` and a profile without a value is 0, so a link to
a profile that has no value in the scenario held the flow at 0 without a word (``coal`` with such a link on
``coal_plant`` solved to the coal-off objective).  ``validate_profile_links`` (``input_derivation.run``, before the
parameter read) now stops the run; ``lower_limit`` / ``none`` stay allowed.

The links that must be refused stand in one database (:data:`WITHOUT_DATA`), each on a unit or a storage of its own, and
the error has exactly their lines.

Databases: ``tests/fixtures/tests.json`` + one override alternative on ``init, west, coal`` (base objective
1 144 037 750, pinned in the existing suite).  ``wind_profile`` has its value only in alternative ``wind``, which
this chain does not include.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.update_flextool.db_handle import open_database_mapping
from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import PLANT_CHAIN, b64, make_db, run

COAL_OBJECTIVE = 1_144_037_750.0
HEAD = "Profile links without profile data:\n  "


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


def _line(link: str, held: str, method: str, profile: str = "ghost") -> str:
    return (f"{link}: profile '{profile}' has no value in any alternative, so it holds {held} at 0 (profile_method is "
            f"{method}). Give the profile a value in an alternative of the scenario, set profile_method lower_limit or none, "
            "or remove the link.")


def _storage(name: str, method: str, target: str | None) -> tuple[list, list]:
    """A storage on node west with a link to the profile ghost, acting on *target* (a built-in storage) or the state."""
    link = ["storage__profile", [name, "ghost"]]
    values = {"storage_method": method, "unit_size_energy": 10.0, **({"unit_size_flow": 1.0} if target else {})}
    return ([["storage", name, None], ["storage__node", [name, "west"], None], [*link, None]],
            [*(["storage", name, k, b64(v)] for k, v in values.items()),
             *([[*link, "profile_target", b64(target)]] if target else [])])


def _links_without_data() -> dict[str, tuple[list, list, str]]:
    """case -> ``(entities, values, the line of the error)``.  A link is named as entered, ``storage__profile (store,
    ghost)``, not as the internal ``node__profile (west, ghost)`` or the internal part that the storage view puts it on; a
    link on the default is on *upper_limit*."""
    out = {}
    for own, text in (("upper_limit", "upper_limit"), (None, "upper_limit (the default)"), ("fixed", "fixed")):
        unit = f"unit_{own}"
        link = ["unit__node__profile", [unit, "west", "ghost"]]
        out[unit] = ([["unit", unit, None], ["unit__outputNode", [unit, "west"], None], [*link, None]],
                     [[*link, "profile_method", b64(own)]] if own else [],
                     _line(f"unit__node__profile ({unit}, west, ghost)", "the flow", text))
        for method, target in (("node_is_the_storage", None), *(
                (m, t) for m in ("round_trip_combined_limit", "round_trip_exclusive_mip") for t in ("state", "charge", "discharge"))):
            name = f"{method}_{target}_{own}"
            entities, values = _storage(name, method, target)
            if own:
                values.append(["storage__profile", [name, "ghost"], "profile_method", b64(own)])
            held = "the storage state" if target in (None, "state") else "the flow"
            out[name] = (entities, values, _line(f"storage__profile ({name}, ghost)", held, text))
    return out


WITHOUT_DATA = _links_without_data()


@pytest.fixture(scope="module")
def refused(tmp_path_factory) -> list[str]:
    """The lines of the error of :data:`WITHOUT_DATA`.  Each storage on a node of its own."""
    rows, values = [["profile", "ghost", None]], []
    for case, (entities, own, _expected) in WITHOUT_DATA.items():
        node = f"at_{case}"
        rows += [[cls, [e[0], node] if cls == "storage__node" else e, *rest] for cls, e, *rest in entities]
        values += own
        if entities[0][0] == "storage":
            rows.append(["node", node, None])
            values.append(["node", node, "node_type", b64("balance")])
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*_db(tmp_path_factory, "without_data", values, rows))
    message = str(err.value)
    assert message.startswith(HEAD)
    return message.removeprefix(HEAD).split("\n  ")


@pytest.mark.parametrize("case", list(WITHOUT_DATA))
def test_a_link_to_a_profile_without_data_is_named_as_entered(refused, case) -> None:
    assert [line for line in refused if f"({case}, " in line] == [WITHOUT_DATA[case][2]]


def test_only_these_links_are_refused(refused) -> None:
    assert sorted(refused) == sorted(line for _entities, _values, line in WITHOUT_DATA.values())


def test_link_to_a_profile_without_data_stops_the_run(tmp_path_factory) -> None:
    url, scen = _db(tmp_path_factory, "b104_ghost", [], GHOST)
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    assert str(err.value) == HEAD + _line("unit__node__profile (coal_plant, west, ghost)", "the flow", "upper_limit (the default)")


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


def test_lower_limit_without_data_runs_unchanged(tmp_path_factory) -> None:
    """A floor of 0 does nothing: the coal objective is the base one."""
    steps = run(tmp_path_factory, *_db(tmp_path_factory, "b104_lower", [
        ["unit__node__profile", ["coal_plant", "west", "ghost"], "profile_method", b64("lower_limit", "str")]], GHOST))
    assert list(steps.values())[-1].solution.obj == pytest.approx(COAL_OBJECTIVE, rel=1e-9)


#: A storage ``store`` on node ``west`` (data version 85): its entities and values in the override alternative.
STORE = [["storage", "store", None], ["storage__node", ["store", "west"], None]]
STORE_VALUES = [["storage", "store", "storage_method", b64("node_is_the_storage", "str")],
                ["storage", "store", "unit_size_energy", b64(10.0, "float")]]


def test_explicit_none_and_profiles_with_data_are_silent(tmp_path_factory) -> None:
    with capture_coded() as got:
        _validate(*_db(tmp_path_factory, "b104_quiet", [
            *STORE_VALUES, ["storage__profile", ["store", "ghost"], "profile_method", b64("none", "str")],
            ["profile", "ghost", "profile", b64(0.5, "float")]],
            [["profile", "ghost", None], *STORE, ["storage__profile", ["store", "ghost"], None],
             ["unit__node__profile", ["coal_plant", "west", "ghost"], None]]))
    assert got.codes() == []
