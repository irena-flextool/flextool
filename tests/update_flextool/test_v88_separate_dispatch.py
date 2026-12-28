"""Data version 88: a ``separate_dispatch`` solve becomes a two-stage market design and the ``startup_methods``
members ``linear_fix_in_uc`` / ``integer_fix_in_uc`` their plain counterparts (``specs/market_simulation/m5/spec.md``,
defaults 1–8).

A database at 87 (the v86 schema migrated to 87) gets, before step 88:

* solve ``rt`` rolling (jump 24, horizon 48) with ``dispatch_realization_method`` ``deterministic`` in ``base`` and
  ``separate_dispatch`` in ``sd``; a solve ``rt_uc`` already exists, so the uc stage is ``rt_uc_2``;
* solve ``one`` single with ``separate_dispatch`` in ``base``, periods p1, p2, p3 and realized_periods [p2] (its
  realization dispatched p2 only, so the realization stage gets the period_timeset of p2 alone);
* solve ``inv`` with ``invest_periods`` and ``separate_dispatch`` in ``base`` (ignored there before: within_solve);
* solve ``bare`` with ``separate_dispatch`` in ``base`` and no ``solve_mode`` (a single solve, the default): its
  stages get ``solve_mode`` ``single_solve`` in ``base`` (a stage without one rolls);
* solve ``rr`` ``rolling_window`` with ``invest_periods`` (a rolling solve builds no investment, so separate_dispatch
  acted there), ``rolling_duration`` 72 and ``separate_dispatch`` in ``base``: a market design whose stages copy
  neither ``rolling_duration`` (the design keeps it: it ends the design's clock) nor ``invest_periods`` (a stage
  decides no investments, as the rolls did not);
* unit ``coal`` ``integer_fix_in_uc`` in ``a`` and ``integer`` in ``b``; unit ``gas`` ``integer``; connection
  ``line`` ``linear_fix_in_uc`` in ``base``; a group ``fix_in_uc`` already exists, so the new one is
  ``fix_in_uc_2``.

Expected by the rules alone (spec defaults 1–4, 7).
"""
from __future__ import annotations

import contextlib
import io
import shutil
from pathlib import Path

import pytest
from spinedb_api import Array, Map, from_database, to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.v88_separate_dispatch import (
    DISPATCH_TEXT,
    UNIT_STARTUP_TEXT,
)
from flextool.update_flextool.db_migration.v91 import V91_TEXTS
from flextool.update_flextool.extensions import resolve_description


def _quiet(fn, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn(*args, **kwargs)
    return out.getvalue()


def _value(db, cls: str, name: str, parameter: str, alternative: str, parsed) -> None:
    val, typ = to_database(parsed)
    db.add_parameter_value(entity_class_name=cls, entity_byname=(name,) if isinstance(name, str) else name,
                           parameter_definition_name=parameter, alternative_name=alternative, value=val, type=typ)


@pytest.fixture(scope="module")
def migrated(v86_schema_db_url, tmp_path_factory) -> tuple[Path, str]:
    path = tmp_path_factory.mktemp("v88_sd") / "db.sqlite"
    shutil.copy(Path(v86_schema_db_url.removeprefix("sqlite:///")), path)
    _quiet(migrate_database, str(path), up_to=87, keep_copy=False)
    with open_database_mapping(f"sqlite:///{path}") as db:
        for alt in ("base", "sd", "a", "b"):
            if not db.get_item("alternative", name=alt):
                db.add_alternative(name=alt)
        for solve in ("rt", "rt_uc", "one", "inv", "bare", "rr"):
            db.add_entity(entity_class_name="solve", name=solve)
        for cls, name in (("unit", "coal"), ("unit", "gas"), ("node", "n1"), ("node", "n2"),
                          ("connection", "line"), ("group", "fix_in_uc")):
            db.add_entity(entity_class_name=cls, name=name)
        _value(db, "solve", "rt", "solve_mode", "base", "rolling_window")
        _value(db, "solve", "rt", "rolling_solve_jump", "base", 24.0)
        _value(db, "solve", "rt", "rolling_solve_horizon", "base", 48.0)
        _value(db, "solve", "rt", "dispatch_realization_method", "base", "deterministic")
        _value(db, "solve", "rt", "dispatch_realization_method", "sd", "separate_dispatch")
        _value(db, "solve", "rt", "period_timeset", "base", Map(["p1"], ["ts"], index_name="period"))
        _value(db, "solve", "one", "solve_mode", "base", "single_solve")
        _value(db, "solve", "one", "dispatch_realization_method", "base", "separate_dispatch")
        _value(db, "solve", "one", "period_timeset", "base",
               Map(["p1", "p2", "p3"], ["ts", "ts", "ts"], index_name="period"))
        _value(db, "solve", "one", "realized_periods", "base", Array(["p2"]))
        _value(db, "solve", "inv", "invest_periods", "base", Array(["p1"]))
        _value(db, "solve", "inv", "dispatch_realization_method", "base", "separate_dispatch")
        _value(db, "solve", "bare", "dispatch_realization_method", "base", "separate_dispatch")
        _value(db, "solve", "bare", "period_timeset", "base", Map(["p1"], ["ts"], index_name="period"))
        _value(db, "solve", "rr", "solve_mode", "base", "rolling_window")
        _value(db, "solve", "rr", "invest_periods", "base", Array(["p1"]))
        _value(db, "solve", "rr", "rolling_duration", "base", 72.0)
        _value(db, "solve", "rr", "dispatch_realization_method", "base", "separate_dispatch")
        _value(db, "unit", "coal", "startup_method", "a", "integer_fix_in_uc")
        _value(db, "unit", "coal", "startup_method", "b", "integer")
        _value(db, "unit", "gas", "startup_method", "base", "integer")
        _value(db, "connection", "line", "startup_method", "base", "linear_fix_in_uc")
        db.commit_session("v87 data")
    log = _quiet(migrate_database, str(path), keep_copy=False)
    return path, log


def _values(db, cls: str, name: str) -> dict:
    """``{(parameter, alternative): parsed value}`` of entity *name* of *cls* (Arrays and Maps as lists / dicts)."""
    out = {}
    for pv in db.find_parameter_values(entity_class_name=cls, entity_byname=(name,)):
        value = pv["parsed_value"]
        if isinstance(value, Array):
            value = list(value.values)
        elif isinstance(value, Map):
            value = dict(zip(value.indexes, value.values))
        out[(pv["parameter_definition_name"], pv["alternative_name"])] = value
    return out


def test_the_rolling_solve_is_a_design_in_its_separate_dispatch_alternative(migrated) -> None:
    path, _log = migrated
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert _values(db, "solve", "rt") == {
            ("solve_mode", "base"): "rolling_window", ("solve_mode", "sd"): "market_design",
            ("market_stages", "sd"): ["rt_uc_2", "rt_dispatch"],
            ("rolling_solve_jump", "base"): 24.0, ("rolling_solve_horizon", "base"): 48.0,
            ("dispatch_realization_method", "base"): "deterministic", ("period_timeset", "base"): {"p1": "ts"}}
        copied = {("solve_mode", "base"): "rolling_window", ("rolling_solve_jump", "base"): 24.0,
                  ("rolling_solve_horizon", "base"): 48.0, ("dispatch_realization_method", "base"): "deterministic",
                  ("dispatch_realization_method", "sd"): "within_solve", ("period_timeset", "base"): {"p1": "ts"}}
        assert _values(db, "solve", "rt_uc_2") == {**copied, ("fixes", "sd"): {"online": "fix_in_uc_2"}}
        assert _values(db, "solve", "rt_dispatch") == copied
        assert _values(db, "solve", "rt_uc") == {}


def test_a_single_solve_gets_single_stages(migrated) -> None:
    path, _log = migrated
    with open_database_mapping(f"sqlite:///{path}") as db:
        periods = {("period_timeset", "base"): {"p1": "ts", "p2": "ts", "p3": "ts"},
                   ("realized_periods", "base"): ["p2"]}
        assert _values(db, "solve", "one") == {("solve_mode", "base"): "market_design",
                                               ("market_stages", "base"): ["one_uc", "one_dispatch"], **periods}
        stage = {("solve_mode", "base"): "single_solve", ("dispatch_realization_method", "base"): "within_solve",
                 **periods}
        assert _values(db, "solve", "one_uc") == {**stage, ("fixes", "base"): {"online": "fix_in_uc_2"}}
        assert _values(db, "solve", "one_dispatch") == {**stage, ("period_timeset", "base"): {"p2": "ts"}}


def test_an_investment_solve_gets_within_solve(migrated) -> None:
    path, log = migrated
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert _values(db, "solve", "inv") == {("invest_periods", "base"): ["p1"],
                                               ("dispatch_realization_method", "base"): "within_solve"}
        assert not db.get_item("entity", entity_class_name="solve", name="inv_uc")
    assert "now have within_solve (the same model): inv" in log


def test_a_solve_without_solve_mode_gets_single_solve_stages(migrated) -> None:
    path, _log = migrated
    with open_database_mapping(f"sqlite:///{path}") as db:
        stage = {("solve_mode", "base"): "single_solve", ("dispatch_realization_method", "base"): "within_solve",
                 ("period_timeset", "base"): {"p1": "ts"}}
        assert _values(db, "solve", "bare_uc") == {**stage, ("fixes", "base"): {"online": "fix_in_uc_2"}}
        assert _values(db, "solve", "bare_dispatch") == stage


def test_a_rolling_solve_with_invest_periods_and_rolling_duration_is_a_design(migrated) -> None:
    path, log = migrated
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert _values(db, "solve", "rr") == {
            ("solve_mode", "base"): "market_design", ("market_stages", "base"): ["rr_uc", "rr_dispatch"],
            ("invest_periods", "base"): ["p1"], ("rolling_duration", "base"): 72.0}
        stage = {("solve_mode", "base"): "rolling_window", ("dispatch_realization_method", "base"): "within_solve"}
        assert _values(db, "solve", "rr_uc") == {**stage, ("fixes", "base"): {"online": "fix_in_uc_2"}}
        assert _values(db, "solve", "rr_dispatch") == stage
    assert "inv" in log and ", rr" not in log.split("now have within_solve (the same model):", 1)[1].splitlines()[0]


def test_the_group_follows_the_startup_method_per_alternative(migrated) -> None:
    path, _log = migrated
    with open_database_mapping(f"sqlite:///{path}") as db:
        members = {(e["entity_class_name"], e["entity_byname"]) for cls in ("group__unit", "group__connection")
                   for e in db.get_items("entity", entity_class_name=cls)}
        assert members == {("group__unit", ("fix_in_uc_2", "coal")), ("group__connection", ("fix_in_uc_2", "line"))}
        active = {(ea["entity_byname"], ea["alternative_name"]): ea["active"]
                  for cls in ("group__unit", "group__connection")
                  for ea in db.get_items("entity_alternative", entity_class_name=cls)}
        assert active == {(("fix_in_uc_2", "coal"), "a"): True, (("fix_in_uc_2", "coal"), "b"): False,
                          (("fix_in_uc_2", "line"), "base"): True}


def test_the_startup_methods_are_plain_and_the_members_gone(migrated) -> None:
    path, _log = migrated
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert _values(db, "unit", "coal") == {("startup_method", "a"): "integer", ("startup_method", "b"): "integer"}
        assert _values(db, "unit", "gas") == {("startup_method", "base"): "integer"}
        assert _values(db, "connection", "line") == {("startup_method", "base"): "linear"}
        lists = {}
        for lv in db.get_items("list_value"):
            lists.setdefault(lv["parameter_value_list_name"], []).append(lv["parsed_value"])
        assert lists["startup_methods"] == ["no_startup", "linear", "integer"]
        assert lists["dispatch_realization_methods"] == ["within_solve", "deterministic"]
        installed = None
        from flextool.update_flextool.extensions import read_installed
        installed = read_installed(db)
        for cls, name, text in (("unit", "startup_method", UNIT_STARTUP_TEXT),
                                ("connection", "startup_method", V91_TEXTS[("connection", "startup_method")][1]),
                                ("solve", "dispatch_realization_method", DISPATCH_TEXT)):
            pdef = db.get_item("parameter_definition", entity_class_name=cls, name=name)
            assert pdef["description"] == resolve_description(text, installed)
            if pdef["default_value"] is not None:
                assert "fix_in_uc" not in str(from_database(pdef["default_value"], pdef["default_type"]))


def test_a_database_without_separate_dispatch_or_fix_in_uc_keeps_its_data(v86_schema_db_url, tmp_path) -> None:
    """Only the members and descriptions change: no solve, group or value is added."""
    path = tmp_path / "db.sqlite"
    shutil.copy(Path(v86_schema_db_url.removeprefix("sqlite:///")), path)
    _quiet(migrate_database, str(path), up_to=87, keep_copy=False)
    with open_database_mapping(f"sqlite:///{path}") as db:
        db.add_entity(entity_class_name="solve", name="s")
        db.add_entity(entity_class_name="unit", name="u")
        _value(db, "solve", "s", "dispatch_realization_method", "base", "within_solve")
        _value(db, "unit", "u", "startup_method", "base", "integer")
        db.commit_session("v87 data")
    _quiet(migrate_database, str(path), keep_copy=False)
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert {e["name"] for e in db.get_items("entity", entity_class_name="solve")} == {"s"}
        assert not db.get_items("entity", entity_class_name="group")
        assert _values(db, "solve", "s") == {("dispatch_realization_method", "base"): "within_solve"}
        assert _values(db, "unit", "u") == {("startup_method", "base"): "integer"}


def test_fix_in_uc_without_stochastic_branches_is_rewritten_without_a_notice(v86_schema_db_url, tmp_path) -> None:
    """A deterministic database (no stochastic_branches, no separate_dispatch) with a ``linear_fix_in_uc`` unit: the
    value becomes ``linear`` and nothing is printed about realization solves (it has none: the same model)."""
    path = tmp_path / "db.sqlite"
    shutil.copy(Path(v86_schema_db_url.removeprefix("sqlite:///")), path)
    _quiet(migrate_database, str(path), up_to=87, keep_copy=False)
    with open_database_mapping(f"sqlite:///{path}") as db:
        db.add_entity(entity_class_name="unit", name="u")
        _value(db, "unit", "u", "startup_method", "base", "linear_fix_in_uc")
        db.commit_session("v87 data")
    log = _quiet(migrate_database, str(path), keep_copy=False)
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert _values(db, "unit", "u") == {("startup_method", "base"): "linear"}
        assert not db.get_items("entity", entity_class_name="group")
    assert "startup_method members" not in log and "realization solve" not in log
