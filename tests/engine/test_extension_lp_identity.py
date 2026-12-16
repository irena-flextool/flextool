"""A database without an extension builds the same LP as the full database.

Design: ``specs/extensions/design.md`` §1, §7, §11.  The full database is ``tests/fixtures/tests.json`` (built and
migrated by the session ``test_db_url``); each twin is a copy from which every item the shipped schema tags with the
removed extensions is taken out — their classes (with entities and values), definitions, value-list entries (and the
lists they empty) and parameter groups — and whose installed list names only the other extensions:

- without user constraints: the ``constraint`` class, every ``constraint_*_coeff``, ``senses`` and
  ``constraint_period_methods``;
- without reserves: ``reserve``, ``upDown`` and the four ``reserve__upDown__*`` classes, the non-synchronous
  limits, ``reserve_methods``;
- without transfer physics: ``is_DC``, ``reactance``, ``base_MVA``, ``reference_node``, the group's
  ``transfer_method`` with ``transfer_methods_group``, ``candidate_precapacity_to_avoid_big_m``;
- core only: all of them.

Each scenario below has no value of the removed extensions, so its twin is the full database with those parameters
unset: every built LP must be byte-identical (the engine reads a missing class or definition from the shipped
schema).

On the full database, the scenarios that use an extension still build it: ``coal_chp`` has the user constraint
``coal_chp_fix`` (``process_constraint_equal`` rows), ``network_coal_wind_reserve`` the upward reserve of its group
(``reserveBalance_timeseries_eq`` rows) and the case-14 ``dc_opf_test`` its DC power flow (``dc_flow_eq`` rows and one
``dc_reference_angle_eq``).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.extensions import (
    METADATA_PREFIX,
    extension_names,
    read_installed,
    uninstalled_items,
    write_installed,
)
from tests.engine import _solve_copy_models as scm

UC, RES, TP = "user_constraints", "reserves", "transfer_physics"

#: ``(removed extensions, scenario of tests.json with no value of them)``: an investment chain with retirements over
#: four periods (no extension), a network dispatch with reserves (no user constraint, no DC power flow) and a CHP
#: with a user constraint (no reserve).
CASES = (
    ((UC,), "multi_year"),
    ((UC,), "network_coal_wind_reserve"),
    ((RES,), "multi_year"),
    ((RES,), "coal_chp"),
    ((TP,), "network_coal_wind_reserve"),
    ((UC, RES, TP), "multi_year"),
)


def _copy(url: str, path: Path) -> str:
    shutil.copy2(url.removeprefix("sqlite:///"), path)
    return f"sqlite:///{path.resolve().as_posix()}"


def _without(url: str, removed: tuple[str, ...]) -> None:
    """Remove the schema items of the extensions *removed* and their installed-list entries from the database at
    *url* and record the others as installed."""
    keep = set(extension_names()) - set(removed)
    items = uninstalled_items(keep)
    with open_database_mapping(url) as db:
        definitions = [d["id"] for d in db.get_items("parameter_definition")
                       if (d["entity_class_name"], d["name"]) in items.definitions
                       and d["entity_class_name"] not in items.classes]
        db.remove_items("parameter_definition", *definitions)
        db.remove_items("entity_class", *[c["id"] for c in db.get_items("entity_class")
                                          if c["name"] in items.classes])
        entries = [v for v in db.get_items("list_value")
                   if (v["parameter_value_list_name"], v["parsed_value"]) in items.value_list_entries]
        db.remove_items("list_value", *[v["id"] for v in entries])
        emptied = {v["parameter_value_list_name"] for v in entries}
        left = {v["parameter_value_list_name"] for v in db.get_items("list_value")}
        db.remove_items("parameter_value_list", *[lst["id"] for lst in db.get_items("parameter_value_list")
                                                  if lst["name"] in emptied - left])
        db.remove_items("parameter_group", *[g["id"] for g in db.get_items("parameter_group")
                                             if g["name"] in items.parameter_groups])
        db.remove_items("metadata", *[md["id"] for md in db.get_items("metadata")
                                      if md["name"] in {METADATA_PREFIX + name for name in removed}])
        write_installed(db, keep)
        db.commit_session(f"Removed the extensions {', '.join(removed)}")


def _schema_of(url: str) -> tuple[set, set, set]:
    with open_database_mapping(url) as db:
        return ({c["name"] for c in db.get_items("entity_class")},
                {(d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition")},
                {(v["parameter_value_list_name"], v["parsed_value"]) for v in db.get_items("list_value")})


@pytest.fixture(scope="module")
def twins(test_db_url: str, tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, ...], str]:
    folder = tmp_path_factory.mktemp("ext_twin")
    out = {}
    for n, removed in enumerate(sorted({removed for removed, _ in CASES})):
        out[removed] = _copy(test_db_url, folder / f"twin_{n}.sqlite")
        _without(out[removed], removed)
    return out


@pytest.fixture(scope="module")
def full_builds(test_db_url: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, list]:
    """The LPs of each scenario of :data:`CASES` built from the full database, once."""
    folder = tmp_path_factory.mktemp("ext_full")
    full = _copy(test_db_url, folder / "full.sqlite")
    return {scenario: scm.run_capturing(full, scenario, folder / scenario)[0]
            for scenario in sorted({scenario for _, scenario in CASES})}


def test_twins_lack_the_extensions(twins) -> None:
    classes, definitions, entries = _schema_of(twins[(UC,)])
    assert "constraint" not in classes
    assert ("unit", "constraint_capacity_coeff") not in definitions
    assert ("unit", "constraint_retired_capacity_coeff") not in definitions
    assert ("storage", "constraint_state_coeff") not in definitions
    assert ("unit__outputNode", "constraint_flow_coeff") not in definitions
    assert not {e for e in entries if e[0] in ("senses", "constraint_period_methods")}
    assert {"reserve", "upDown"} <= classes and ("connection", "reactance") in definitions
    classes, definitions, entries = _schema_of(twins[(RES,)])
    assert not {"reserve", "upDown", "reserve__upDown__group", "reserve__upDown__unit__node",
                "reserve__upDown__connection__node", "reserve__upDown__storage"} & classes
    assert not {("group", "non_synchronous_limit"), ("unit__outputNode", "is_non_synchronous"),
                ("storage", "is_non_synchronous")} & definitions
    assert not {e for e in entries if e[0] == "reserve_methods"}
    classes, definitions, entries = _schema_of(twins[(TP,)])
    assert not {("connection", "is_DC"), ("connection", "reactance"), ("group", "base_MVA"),
                ("group", "transfer_method"), ("group", "reference_node")} & definitions
    assert ("connection", "transfer_method") in definitions
    assert not {e for e in entries if e[0] == "transfer_methods_group"}
    classes, definitions, _ = _schema_of(twins[(UC, RES, TP)])
    assert not {"constraint", "reserve"} & classes and ("group", "reactance") not in definitions
    assert ("unit", "efficiency") in definitions        # core stays
    for removed, url in twins.items():
        with open_database_mapping(url) as db:
            assert not set(removed) & read_installed(db)


@pytest.mark.parametrize("removed, scenario", CASES, ids=[f"{'+'.join(r)}-{s}" for r, s in CASES])
def test_lp_byte_identical_without_the_extension(removed: tuple[str, ...], scenario: str, twins, full_builds,
                                                 tmp_path: Path) -> None:
    built_full = full_builds[scenario]
    built_twin, _ = scm.run_capturing(twins[removed], scenario, tmp_path / "twin")
    assert [s for s, _, _ in built_full] == [s for s, _, _ in built_twin]
    assert built_full
    for (solve, mps_full, off_full), (_, mps_twin, off_twin) in zip(built_full, built_twin):
        assert mps_full.read_bytes() == mps_twin.read_bytes(), solve
        assert off_full == off_twin, solve


def test_user_constraint_runs_on_the_full_database(full_builds) -> None:
    rows = scm.lp_snapshot().parse_mps(full_builds["coal_chp"][0][1]).rows
    assert any(r.startswith("process_constraint_equal[coal_chp_fix,") for r in rows)


def test_reserves_run_on_the_full_database(full_builds) -> None:
    rows = scm.lp_snapshot().parse_mps(full_builds["network_coal_wind_reserve"][0][1]).rows
    assert any(r.startswith("reserveBalance_timeseries_eq") for r in rows)


def test_dc_power_flow_runs_on_the_full_database(case14_db_url: str, tmp_path: Path) -> None:
    full = _copy(case14_db_url, tmp_path / "case14.sqlite")
    with open_database_mapping(full) as db:
        assert TP in read_installed(db)
    built, _ = scm.run_capturing(full, "dc_opf_test", tmp_path / "run")
    rows = scm.lp_snapshot().parse_mps(built[0][1]).rows
    assert any(r.startswith("dc_flow_eq") for r in rows)
    assert sum(r.startswith("dc_reference_angle_eq") for r in rows) == 1
