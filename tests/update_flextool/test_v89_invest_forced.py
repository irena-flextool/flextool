"""Data version 89 (FlexTool 4.8.1): ``storage.invest_forced`` removed, its values moved to ``invest_min_period`` and
``invest_max_period``.

One database at 88 (alternatives A, B; scenarios S = [A, B] and SA = [A], lowest rank first):

* storage s1 invest_forced 5 [A]                                        → min 5, max 5 in A
* storage s2 invest_forced {p1: 3, p2: 4} [A], invest_max_period 10 [A] → min the map, max 10 kept; the notice names s2
* storage s3 invest_forced 7 [B], invest_min_period 1 [A]               → min 7 and max 7 in B; min 1 in A stays
  (A ranks below B in S, so S reads 7 and 7: nothing to report)
* storage s4 invest_max_period 2 [A], no invest_forced                  → unchanged
* storage s5 invest_forced 5 [A], invest_max_period 3 [B]               → nothing moved: S would read min 5 (A) and
  max 3 (B), a contradiction; before, S read max 3 and no min (invest_forced was read by nothing).  The notice names
  s5 [A], S and B; max 3 in B stays

After the step no ``invest_forced`` definition is left; a second run changes nothing.

The step also replaces the shipped descriptions of ``connection.reactance`` and ``group.reference_node`` with the
texts of :data:`V89_TEXTS`; ``group.transfer_method``, whose description the database's user edited, keeps the edit.
"""
from __future__ import annotations

import contextlib
import io
import shutil
from pathlib import Path

import pytest
from spinedb_api import Map, to_database

from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.v89 import V89_TEXTS, _migrate_v89_schema_batch

_MAP = Map(["p1", "p2"], [3.0, 4.0], index_name="period")
#: ``(storage, parameter, alternative, value)`` of the v88 database.
_VALUES = (
    ("s1", "invest_forced", "A", 5.0),
    ("s2", "invest_forced", "A", _MAP),
    ("s2", "invest_max_period", "A", 10.0),
    ("s3", "invest_forced", "B", 7.0),
    ("s3", "invest_min_period", "A", 1.0),
    ("s4", "invest_max_period", "A", 2.0),
    ("s5", "invest_forced", "A", 5.0),
    ("s5", "invest_max_period", "B", 3.0),
)
#: ``{scenario: [alternative, ...]}`` lowest rank first.
_SCENARIOS = {"S": ["A", "B"], "SA": ["A"]}
#: The description a user wrote for ``group.transfer_method`` before the upgrade.
_EDITED = "My own note on the transfer method."


@pytest.fixture(scope="module")
def v88_url(tmp_path_factory) -> str:
    """The bundled v25 template migrated to 88 with the values above."""
    from flextool._resources import package_data_path
    from flextool.update_flextool.initialize_database import initialize_database

    path = tmp_path_factory.mktemp("v89") / "v88.sqlite"
    with contextlib.redirect_stdout(io.StringIO()):
        initialize_database(str(package_data_path("schemas/pre_v26/flextool_template_v25.json")), str(path))
        migrate_database(f"sqlite:///{path}", up_to=88)
    url = f"sqlite:///{path.as_posix()}"
    with open_database_mapping(url) as db:
        for alt in ("A", "B"):
            db.add_item("alternative", name=alt)
        for scenario, alts in _SCENARIOS.items():
            db.add_item("scenario", name=scenario)
            for rank, alt in enumerate(alts, start=1):
                db.add_item("scenario_alternative", scenario_name=scenario, alternative_name=alt, rank=rank)
        for storage in sorted({s for s, *_ in _VALUES}):
            db.add_item("entity", entity_class_name="storage", name=storage)
        for storage, name, alt, value in _VALUES:
            raw, typ = to_database(value)
            db.add_item("parameter_value", entity_class_name="storage", entity_byname=(storage,),
                        parameter_definition_name=name, alternative_name=alt, value=raw, type=typ)
        for (cls, name), (old, _new) in V89_TEXTS.items():
            assert db.get_item("parameter_definition", entity_class_name=cls, name=name)["description"] == old
        pdef = db.get_item("parameter_definition", entity_class_name="group", name="transfer_method")
        db.update_item("parameter_definition", id=pdef["id"], description=_EDITED)
        db.commit_session("v88 test data")
    return url


@pytest.fixture(scope="module")
def migrated(v88_url, tmp_path_factory) -> tuple[str, str]:
    """``(url, printed)`` of a copy of the v88 database migrated to the current version."""
    path = tmp_path_factory.mktemp("v89_migrated") / "v89.sqlite"
    shutil.copy(Path(v88_url.removeprefix("sqlite:///")), path)
    url = f"sqlite:///{path.as_posix()}"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        migrate_database(url)
    return url, out.getvalue()


def _values(db) -> dict:
    return {(pv["entity_byname"][0], pv["parameter_definition_name"], pv["alternative_name"]): pv["parsed_value"]
            for pv in db.get_items("parameter_value", entity_class_name="storage")}


def test_invest_forced_moves_to_the_period_limits(migrated) -> None:
    url, _printed = migrated
    with open_database_mapping(url) as db:
        assert _values(db) == {
            ("s1", "invest_min_period", "A"): 5.0,
            ("s1", "invest_max_period", "A"): 5.0,
            ("s2", "invest_min_period", "A"): _MAP,
            ("s2", "invest_max_period", "A"): 10.0,
            ("s3", "invest_min_period", "A"): 1.0,
            ("s3", "invest_min_period", "B"): 7.0,
            ("s3", "invest_max_period", "B"): 7.0,
            ("s4", "invest_max_period", "A"): 2.0,
            ("s5", "invest_max_period", "B"): 3.0,
        }
        assert not db.get_item("parameter_definition", entity_class_name="storage", name="invest_forced")
        version = db.get_item("parameter_definition", entity_class_name="model", name="version")
        assert version["parsed_value"] == FLEXTOOL_DB_VERSION


def test_notice_names_each_moved_storage_and_the_kept_limit(migrated) -> None:
    _url, printed = migrated
    assert ("v89: storage invest_forced is removed (no part of the model read it); its value is now "
            "invest_min_period and invest_max_period (they apply with an invest_method that has period limits), "
            "except where the same alternative already had a value there, which is kept:\n"
            "  storage s1 [A]\n"
            "  storage s2 [A]: its invest_max_period kept\n"
            "  storage s3 [B]\n") in printed
    assert ("v89: storage invest_forced is removed; these values are not moved to invest_min_period and "
            "invest_max_period, because a higher alternative sets one of the two in these scenarios (the moved "
            "value would pair with that limit); set the limits yourself where the value should apply:\n"
            "  storage s5 [A]: scenario S takes invest_max_period from B\n") in printed


def test_step_is_idempotent(migrated) -> None:
    url, _printed = migrated
    with open_database_mapping(url) as db:
        before = _values(db)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            _migrate_v89_schema_batch(db)
        assert _values(db) == before
    assert "v89" not in out.getvalue()


def test_dc_power_flow_descriptions_state_the_checks(migrated) -> None:
    url, _printed = migrated
    with open_database_mapping(url) as db:
        def text(cls: str, name: str) -> str:
            return db.get_item("parameter_definition", entity_class_name=cls, name=name)["description"]

        assert text("connection", "reactance").endswith(
            "- An AC line (modelled with the DC power flow) needs a value **above 0**: no value, 0 or a negative value is an input error.\n"
            "- Constant.")
        assert "Each **connected network** of AC lines has one reference node." in text(
            "group", "reference_node")
        assert text("group", "transfer_method") == _EDITED
