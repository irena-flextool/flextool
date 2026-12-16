"""A database without the user-constraints extension builds the same LP as the full database.

Design: ``specs/extensions/design.md`` §1, §7.  The full database is ``tests/fixtures/tests.json`` (built and
migrated by the session ``test_db_url``); its twin is a copy from which every item the shipped schema tags
``user_constraints`` is removed — the ``constraint`` class (with its entities and values), every
``constraint_*_coeff`` definition, the entries of ``constraint_period_methods`` and ``senses`` and then those empty
lists, and the ``constraint`` parameter group — and whose installed list names every other extension.  The
scenarios below have no user constraint, so the twin is the full database with the extension's parameters unset:
every built LP must be byte-identical (the engine reads the missing class and definitions from the shipped
schema).

``coal_chp`` uses the user constraint ``coal_chp_fix`` (an ``equal`` constraint on the CHP's flows): on the full
database its LP has the ``process_constraint_equal[coal_chp_fix, ...]`` rows.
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

#: Scenarios of tests.json without user constraints: an investment chain with retirements over four periods, and a
#: network dispatch with reserves.
SCENARIOS = ("multi_year", "network_coal_wind_reserve")


def _copy(url: str, path: Path) -> str:
    shutil.copy2(url.removeprefix("sqlite:///"), path)
    return f"sqlite:///{path.resolve().as_posix()}"


def _without(url: str, extension: str) -> None:
    """Remove the schema items of *extension* and its installed-list entry from the database at *url* and record the
    others as installed."""
    keep = set(extension_names()) - {extension}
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
                                      if md["name"] == METADATA_PREFIX + extension])
        write_installed(db, keep)
        db.commit_session(f"Removed the {extension} extension")


def _schema_of(url: str) -> tuple[set, set, set]:
    with open_database_mapping(url) as db:
        return ({c["name"] for c in db.get_items("entity_class")},
                {(d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition")},
                {(v["parameter_value_list_name"], v["parsed_value"]) for v in db.get_items("list_value")})


@pytest.fixture(scope="module")
def twin_url(test_db_url: str, tmp_path_factory: pytest.TempPathFactory) -> str:
    url = _copy(test_db_url, tmp_path_factory.mktemp("ext_twin") / "no_user_constraints.sqlite")
    _without(url, "user_constraints")
    return url


def test_twin_lacks_the_extension(twin_url: str) -> None:
    classes, definitions, entries = _schema_of(twin_url)
    assert "constraint" not in classes
    assert ("unit", "constraint_capacity_coeff") not in definitions
    assert ("unit", "constraint_retired_capacity_coeff") not in definitions
    assert ("storage", "constraint_state_coeff") not in definitions
    assert ("unit__outputNode", "constraint_flow_coeff") not in definitions
    assert not {e for e in entries if e[0] in ("senses", "constraint_period_methods")}
    assert ("unit", "efficiency") in definitions        # core stays
    with open_database_mapping(twin_url) as db:
        assert "user_constraints" not in read_installed(db)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_lp_byte_identical_without_user_constraints(scenario: str, test_db_url: str, twin_url: str,
                                                    tmp_path: Path) -> None:
    full = _copy(test_db_url, tmp_path / "full.sqlite")
    built_full, _ = scm.run_capturing(full, scenario, tmp_path / "full")
    built_twin, _ = scm.run_capturing(twin_url, scenario, tmp_path / "twin")
    assert [s for s, _, _ in built_full] == [s for s, _, _ in built_twin]
    assert built_full
    for (solve, mps_full, off_full), (_, mps_twin, off_twin) in zip(built_full, built_twin):
        assert mps_full.read_bytes() == mps_twin.read_bytes(), solve
        assert off_full == off_twin, solve


def test_user_constraint_runs_on_the_full_database(test_db_url: str, tmp_path: Path) -> None:
    full = _copy(test_db_url, tmp_path / "full.sqlite")
    built, _ = scm.run_capturing(full, "coal_chp", tmp_path / "run")
    rows = scm.lp_snapshot().parse_mps(built[0][1]).rows
    assert any(r.startswith("process_constraint_equal[coal_chp_fix,") for r in rows)
