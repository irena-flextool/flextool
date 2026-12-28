"""Data version 87 removes ``is_enabled`` (constraint and the three reserve link classes),
``unit__inputNode.is_non_synchronous``, ``group.share_loss_of_load`` with its value list ``load_share_type`` and
``solve.timeline_hole_multiplier`` (FlexTool read it but applied it nowhere).  It adds the compliance fees of a
constraint and more types to ``commodity.price``: their definitions are compared with the shipped ones in
``test_migrate_from_oldest_template.py``.

``is_enabled`` values become ``entity_alternative`` rows of the same entity and alternative (yes → active, no →
inactive).  A row already there that disagrees: inactive wins (before, an entity was in the model only when both
switches let it).  The four classes stay active by default, so an entity without a row is in the model.

A database at 86 with, in alternatives B and A:

* reserve link L (r/up/u/n): ``is_enabled`` no in B, yes in A → (L, B, inactive), (L, A, active);
* reserve link M (r/up/u2/n): no in A, with an active row in A already → (M, A, inactive);
* connection reserve link K (r/up/c/n): no in A → (K, A, inactive);
* storage reserve link T (r/up/s/n): no in A → (T, A, inactive);
* constraint C: no in A → (C, A, inactive);
* constraint D: yes in A, with an inactive row in A already → (D, A, inactive) kept;
* constraint E: no value → no row;
* constraint F: no in B and a null in A → (F, B, inactive), (F, A, active): the null hides the no and reads the default
  yes (FlexTool 4.7.3 has F in the model in s = [B, A]);
* constraint H: a null in A alone → no row (it hides nothing);
* constraint I: no and an inactive row in B, a null in A → (I, B, inactive) only: I was out of the model for its own row
  too (FlexTool 4.7.3), so the null does not bring it in;
* ``unit__inputNode`` (u, n0): ``is_non_synchronous`` yes and ``inertia_constant`` 2 in A → only the inertia value
  is left;
* group G: ``share_loss_of_load`` inflow_weighted and ``penalty_inertia`` 3000 in A → only the penalty is left, and
  the migration names G, A and inflow_weighted (the value had no effect; sharing by demand is now automatic);
* solve S: ``timeline_hole_multiplier`` 2 and ``solve_mode`` in A → only the mode is left;
* constraint C: ``sense`` less_than and ``constant`` 5 in A → these two, and no fee.

After the migration: exactly those rows, no ``is_enabled`` or input-side ``is_non_synchronous`` definition, and the
four classes active by default.  The step run again changes nothing.  The shipped schema has none of the removed
definitions.

A second database has, besides, constraint X whose two switches disagree in different alternatives and a description
the user wrote (``commodity.price``), which the step keeps.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil

import pytest
from spinedb_api import to_database

from flextool._resources import package_data_path
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.v87 import (_migrate_v87_schema_batch, v87_enabled,
                                                       v87_switch_conflicts)
from tests.update_flextool._rerun import copy_db, snapshot

_UNIT_RES = "reserve__upDown__unit__node"
_CONN_RES = "reserve__upDown__connection__node"
_STOR_RES = "reserve__upDown__storage"
_GATED = ("constraint", _UNIT_RES, _CONN_RES, _STOR_RES)
#: The definitions the step removes.
_REMOVED = {(cls, "is_enabled") for cls in _GATED} | {
    ("unit__inputNode", "is_non_synchronous"), ("group", "share_loss_of_load"), ("solve", "timeline_hole_multiplier")}


def _value(db, cls: str, byname: tuple, name: str, alt: str, value) -> None:
    raw, typ = to_database(value)
    db.add_item("parameter_value", entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                alternative_name=alt, value=raw, type=typ)


def _build(path, edited: bool) -> None:
    with open_database_mapping(f"sqlite:///{path}") as db:
        db.add_item("alternative", name="A")
        db.add_item("alternative", name="B")
        db.add_item("scenario", name="s")
        db.add_item("scenario_alternative", scenario_name="s", alternative_name="B", rank=1)
        db.add_item("scenario_alternative", scenario_name="s", alternative_name="A", rank=2)
        if edited:
            price = db.get_item("parameter_definition", entity_class_name="commodity", name="price")
            assert tuple(price["parameter_type_list"]) == ("float", "1d_map")
            db.update_parameter_definition(id=price["id"], description="Our fuel price.")
            db.add_item("entity", entity_class_name="constraint", name="X")
            db.add_item("entity_alternative", entity_class_name="constraint", entity_byname=("X",),
                        alternative_name="B", active=False)
            _value(db, "constraint", ("X",), "is_enabled", "A", "yes")
        for cls, name in (("reserve", "r"), ("upDown", "up"), ("unit", "u"), ("unit", "u2"), ("node", "n"),
                          ("node", "n0"), ("connection", "c"), ("storage", "s"), ("constraint", "C"),
                          ("constraint", "D"), ("constraint", "E"), ("constraint", "F"), ("constraint", "H"),
                          ("constraint", "I"), ("group", "G"), ("solve", "S")):
            if not db.get_item("entity", entity_class_name=cls, name=name):
                db.add_item("entity", entity_class_name=cls, name=name)
        for cls, byname in ((_UNIT_RES, ("r", "up", "u", "n")), (_UNIT_RES, ("r", "up", "u2", "n")),
                            (_CONN_RES, ("r", "up", "c", "n")), (_STOR_RES, ("r", "up", "s")),
                            ("unit__inputNode", ("u", "n0"))):
            db.add_item("entity", entity_class_name=cls, entity_byname=byname)
        _value(db, _UNIT_RES, ("r", "up", "u", "n"), "is_enabled", "B", "no")
        _value(db, _UNIT_RES, ("r", "up", "u", "n"), "is_enabled", "A", "yes")
        _value(db, _UNIT_RES, ("r", "up", "u2", "n"), "is_enabled", "A", "no")
        db.add_item("entity_alternative", entity_class_name=_UNIT_RES, entity_byname=("r", "up", "u2", "n"),
                    alternative_name="A", active=True)
        _value(db, _CONN_RES, ("r", "up", "c", "n"), "is_enabled", "A", "no")
        _value(db, _STOR_RES, ("r", "up", "s"), "is_enabled", "A", "no")
        _value(db, "constraint", ("C",), "is_enabled", "A", "no")
        _value(db, "constraint", ("F",), "is_enabled", "B", "no")
        _value(db, "constraint", ("F",), "is_enabled", "A", None)
        _value(db, "constraint", ("H",), "is_enabled", "A", None)
        _value(db, "constraint", ("I",), "is_enabled", "B", "no")
        _value(db, "constraint", ("I",), "is_enabled", "A", None)
        db.add_item("entity_alternative", entity_class_name="constraint", entity_byname=("I",),
                    alternative_name="B", active=False)
        _value(db, "constraint", ("D",), "is_enabled", "A", "yes")
        db.add_item("entity_alternative", entity_class_name="constraint", entity_byname=("D",),
                    alternative_name="A", active=False)
        _value(db, "unit__inputNode", ("u", "n0"), "is_non_synchronous", "A", "yes")
        _value(db, "unit__inputNode", ("u", "n0"), "inertia_constant", "A", 2.0)
        _value(db, "group", ("G",), "share_loss_of_load", "A", "inflow_weighted")
        _value(db, "group", ("G",), "penalty_inertia", "A", 3000.0)
        _value(db, "solve", ("S",), "timeline_hole_multiplier", "A", 2.0)
        _value(db, "solve", ("S",), "solve_mode", "A", "single_solve")
        _value(db, "constraint", ("C",), "sense", "A", "less_than")
        _value(db, "constraint", ("C",), "constant", "A", 5.0)
        db.commit_session("v86 test data")


def _migrated(v86_schema_db_url, folder, edited: bool) -> tuple[str, str]:
    """``(URL of the migrated database, what the migration printed)``."""
    path = folder / "v86.sqlite"
    shutil.copy(v86_schema_db_url.removeprefix("sqlite:///"), path)
    with open_database_mapping(f"sqlite:///{path}") as db:
        for cls, name in _REMOVED:
            assert db.get_item("parameter_definition", entity_class_name=cls, name=name)
    _build(path, edited)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        migrate_database(f"sqlite:///{path}")
    return f"sqlite:///{path}", printed.getvalue()


@pytest.fixture(scope="module")
def migrated(v86_schema_db_url, tmp_path_factory) -> tuple[str, str]:
    return _migrated(v86_schema_db_url, tmp_path_factory.mktemp("v87"), edited=False)


@pytest.fixture(scope="module")
def edited(v86_schema_db_url, tmp_path_factory) -> tuple[str, str]:
    return _migrated(v86_schema_db_url, tmp_path_factory.mktemp("v87_edited"), edited=True)


def _parameters(url: str, cls: str) -> set[str]:
    """The names of the parameters of *cls* that hold a value."""
    with open_database_mapping(url) as db:
        return {pv["parameter_definition_name"] for pv in db.get_items("parameter_value")
                if pv["entity_class_name"] == cls}


def test_is_enabled_values_become_entity_alternatives(migrated) -> None:
    url, _ = migrated
    with open_database_mapping(url) as db:
        rows = {(ea["entity_class_name"], tuple(ea["entity_byname"]), ea["alternative_name"]): ea["active"]
                for ea in db.get_items("entity_alternative") if ea["entity_class_name"] in _GATED}
        definitions = {(d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition")}
        by_default = {cls: db.get_item("entity_class", name=cls)["active_by_default"] for cls in _GATED}
    assert rows == {
        (_UNIT_RES, ("r", "up", "u", "n"), "B"): False,
        (_UNIT_RES, ("r", "up", "u", "n"), "A"): True,
        (_UNIT_RES, ("r", "up", "u2", "n"), "A"): False,
        (_CONN_RES, ("r", "up", "c", "n"), "A"): False,
        (_STOR_RES, ("r", "up", "s"), "A"): False,
        ("constraint", ("C",), "A"): False,
        ("constraint", ("D",), "A"): False,
        ("constraint", ("F",), "B"): False,
        ("constraint", ("F",), "A"): True,
        ("constraint", ("I",), "B"): False,
    }
    assert not _REMOVED & definitions
    assert by_default == {cls: True for cls in _GATED}


def test_a_null_switches_on_only_where_the_entity_was_on() -> None:
    """is_enabled no in lo and a null in hi, with the entity's own alternatives.  FlexTool 4.7.3 has the entity in the
    model where its own alternatives have it on:

    * inactive in lo or in mid, X = [lo, mid, hi]: out, so no row for hi;
    * inactive in lo, active in mid: in, and mid's row keeps it in without one for hi;
    * inactive in mid, X and S = [lo, hi]: in only in S; the row S needs in hi brings it into X as well, which the
      step reports."""
    values, x, s = {"lo": "no", "hi": None}, {"X": ["lo", "mid", "hi"]}, {"S": ["lo", "hi"]}
    for rows in ({"lo": False}, {"mid": False}, {"lo": False, "mid": True}):
        enabled = v87_enabled(values, rows, True, x)
        assert enabled == {"lo": False}, rows
        assert v87_switch_conflicts(values, enabled, rows, True, x) == [], rows
    enabled = v87_enabled(values, {"mid": False}, True, {**x, **s})
    assert enabled == {"lo": False, "hi": True}
    assert v87_switch_conflicts(values, enabled, {"mid": False}, True, {**x, **s}) == [("hi", "mid", ["X"])]


def _switch_warning(printed: str) -> list[str]:
    """The warning's heading and its entity lines (indented)."""
    lines = printed.splitlines()
    start = [i for i, line in enumerate(lines) if line.startswith("v87: WARNING: is_enabled")]
    if not start:
        return []
    out = [lines[start[0]]]
    for line in lines[start[0] + 1:]:
        if not line.startswith("  "):
            break
        out.append(line)
    return out


def test_switches_disagreeing_in_different_alternatives_warn(edited) -> None:
    """Constraint X: inactive in B by entity alternative, is_enabled yes in A; scenario s = [B, A] (A wins).
    Before, X was off in s (B's entity alternative AND is_enabled yes); after, A's new active row wins: on.  The
    migration completes (A gets X's active row) and prints one warning naming X, both alternatives and s.  The other
    entities of the fixture (no switch disagreement in different alternatives, or one in the same alternative) are
    not named."""
    url, printed = edited
    with open_database_mapping(url) as db:
        rows = {ea["alternative_name"]: ea["active"] for ea in db.find_entity_alternatives(
            entity_class_name="constraint") if ea["entity_byname"] == ("X",)}
    assert rows == {"B": False, "A": True}
    warning = _switch_warning(printed)
    assert len(warning) == 2, printed
    assert warning[1] == ("  constraint X: is_enabled yes in alternative A, inactive in alternative B; on/off changes "
                          "in scenario(s) s")


def test_no_disagreement_prints_no_warning(migrated) -> None:
    assert _switch_warning(migrated[1]) == [], migrated[1]


def test_input_is_non_synchronous_is_removed(migrated) -> None:
    url, _ = migrated
    with open_database_mapping(url) as db:
        assert db.get_item("parameter_definition", entity_class_name="unit__outputNode", name="is_non_synchronous")
    assert _parameters(url, "unit__inputNode") == {"inertia_constant"}


def test_share_loss_of_load_is_removed(migrated) -> None:
    url, printed = migrated
    with open_database_mapping(url) as db:
        assert not db.get_item("parameter_value_list", name="load_share_type")
    assert _parameters(url, "group") == {"penalty_inertia"}
    notice = [line for line in printed.splitlines() if line.startswith("v87: group.share_loss_of_load")]
    assert len(notice) == 1 and "G [A] inflow_weighted" in notice[0], printed


def test_a_solve_keeps_its_other_values_and_a_constraint_gets_no_fee(migrated) -> None:
    assert _parameters(migrated[0], "solve") == {"solve_mode"}
    assert _parameters(migrated[0], "constraint") == {"sense", "constant"}


def test_edited_description_is_kept(edited) -> None:
    with open_database_mapping(edited[0]) as db:
        price = db.get_item("parameter_definition", entity_class_name="commodity", name="price")
        assert price["description"] == "Our fuel price."
        assert tuple(price["parameter_type_list"]) == ("float", "1d_map", "3d_map")


def test_rerun_changes_nothing(migrated, tmp_path) -> None:
    copy = copy_db(migrated[0].removeprefix("sqlite:///"), tmp_path / "rerun.sqlite")
    before = snapshot(copy)
    with contextlib.redirect_stdout(io.StringIO()), open_database_mapping(f"sqlite:///{copy}") as db:
        _migrate_v87_schema_batch(db)
    assert snapshot(copy) == before


def test_the_schema_has_no_removed_definition() -> None:
    schema = json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8"))
    assert not _REMOVED & {(r[0], r[1]) for r in schema["parameter_definitions"]}
    assert not _REMOVED & {(r[0], r[1]) for r in schema["parameter_types"]}
