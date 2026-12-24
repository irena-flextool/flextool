"""Data version 88 (FlexTool 4.8.0): the market stages, in the extensions complex solves and reserves.

Step 88, after it marks every extension installed, adds the ``solve_mode`` member ``market_design``, the ``solve`` definitions ``market_stages``,
``decision_offset``, ``lead_time``, ``fixing_duration`` and ``fixes`` (no default, no value) and the ``solve_mode``
description naming ``market_design`` (only where it is the text step 87 writes).  A database without complex
solves gets none of it.  Spec: ``specs/market_simulation/m1a/spec.md``.
"""
from __future__ import annotations

import contextlib
import io
import shutil
import sqlite3
from pathlib import Path

from flextool._resources import package_data_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration import runner
from flextool.update_flextool.db_migration.head import schema_differs_ro
from flextool.update_flextool.db_migration.v88 import SOLVE_MODE_TEXT
from flextool.update_flextool.initialize_database import initialize_database

NEW = {"market_stages", "decision_offset", "lead_time", "fixing_duration", "fixes"}
#: The ``solve_mode`` description step 87 writes (the core text).
OLD_TEXT = ("[choice] Whether the solve is one problem or a sequence of rolling windows.\n"
            "- `single_solve` (default): the solve is **one** problem.\n"
            "- `rolling_window`: the solve is a sequence of **rolls**, set by the `rolling_...` parameters.")


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _market_items(path: Path) -> tuple[set[str], set[str], str]:
    """``(new solve definitions present, solve_mode members, solve_mode description)``."""
    con = sqlite3.connect(path)
    try:
        defs = {r[0] for r in con.execute(
            "SELECT d.name FROM parameter_definition d JOIN entity_class c ON c.id = d.entity_class_id "
            "WHERE c.name = 'solve'")}
        members = {r[0].decode() if isinstance(r[0], bytes) else r[0] for r in con.execute(
            "SELECT v.value FROM list_value v JOIN parameter_value_list l ON l.id = v.parameter_value_list_id "
            "WHERE l.name = 'solve_mode'")}
        text = con.execute(
            "SELECT d.description FROM parameter_definition d JOIN entity_class c ON c.id = d.entity_class_id "
            "WHERE c.name = 'solve' AND d.name = 'solve_mode'").fetchone()[0]
    finally:
        con.close()
    return defs & NEW, {m.strip('"') for m in members}, text


def test_a_full_database_gets_the_market_items(v86_schema_db_url, tmp_path) -> None:
    path = tmp_path / "db.sqlite"
    shutil.copy(Path(v86_schema_db_url.removeprefix("sqlite:///")), path)
    _quiet(migrate_database, str(path), up_to=87, keep_copy=False)
    defs, members, text = _market_items(path)
    assert defs == set() and "market_design" not in members and text == OLD_TEXT
    _quiet(migrate_database, str(path), keep_copy=False)
    defs, members, text = _market_items(path)
    assert defs == NEW
    assert members == {"single_solve", "rolling_window", "market_design"}
    assert text == SOLVE_MODE_TEXT
    assert schema_differs_ro(path) is False


def test_an_edited_solve_mode_description_is_kept(v86_schema_db_url, tmp_path) -> None:
    path = tmp_path / "db.sqlite"
    shutil.copy(Path(v86_schema_db_url.removeprefix("sqlite:///")), path)
    _quiet(migrate_database, str(path), up_to=87, keep_copy=False)
    with open_database_mapping(f"sqlite:///{path}") as db:
        pdef = db.get_item("parameter_definition", entity_class_name="solve", name="solve_mode")
        db.update_parameter_definition(id=pdef["id"], description="my own text")
        db.commit_session("edit")
    _quiet(migrate_database, str(path), keep_copy=False)
    assert _market_items(path)[2] == "my own text"


def test_a_core_only_database_gets_nothing_from_the_market_part(tmp_path) -> None:
    """The market part of step 88 (everything after the extensions are marked installed) leaves a core-only
    database at the current version core-only: every item of it is in complex solves or reserves.  Step 88 itself
    never runs on a database at 88 or later; this is its guard for later steps."""
    from flextool.update_flextool.db_migration.common import _commit_step
    from flextool.update_flextool.db_migration.v88 import _v88_market_stages

    path = tmp_path / "core.sqlite"
    _quiet(initialize_database, str(package_data_path("schemas/spinedb_schema.json")), str(path), extensions=())
    assert runner._current_version_ro(path, None) == FLEXTOOL_DB_VERSION  # a new database is at the current version
    before = _market_items(path)
    assert before == (set(), {"single_solve", "rolling_window"}, OLD_TEXT)
    with open_database_mapping(f"sqlite:///{path}") as db:
        _quiet(_v88_market_stages, db)
        _commit_step(db, "market part")
    assert _market_items(path) == before
    _quiet(migrate_database, str(path), keep_copy=False)
    assert _market_items(path) == before
    assert schema_differs_ro(path) is False


def _release_items(path: Path) -> tuple[set[str], object]:
    """``(members of realization_release_methods, default of reserve.realization_release_method)``."""
    from spinedb_api import from_database

    with open_database_mapping(f"sqlite:///{path}") as db:
        members = {lv["parsed_value"] for lv in db.find_list_values(parameter_value_list_name="realization_release_methods")}
        pdef = db.get_item("parameter_definition", entity_class_name="reserve", name="realization_release_method")
        default = from_database(pdef["default_value"], pdef["default_type"]) if pdef else None
    return members, default


def test_a_database_with_reserves_gets_the_reserve_release(v86_schema_db_url, tmp_path) -> None:
    """Step 88's part in the extension reserves: the list keep / release and the definition, default keep."""
    path = tmp_path / "db.sqlite"
    shutil.copy(Path(v86_schema_db_url.removeprefix("sqlite:///")), path)
    _quiet(migrate_database, str(path), up_to=87, keep_copy=False)
    assert _release_items(path) == (set(), None)
    _quiet(migrate_database, str(path), keep_copy=False)
    assert _release_items(path) == ({"keep", "release"}, "keep")
