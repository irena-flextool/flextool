"""``flextool-reset-defaults``: changed defaults go back to FlexTool's, and every scenario reads what it read.

Databases: the shipped schema with a small model.  Shipped defaults used here: ``unit.efficiency`` 1, ``node.node_type``
*balance*; ``unit`` is not active by default.  Scenarios, lowest rank first: S1 = [x], S2 = [x, hi]; with S3 = [lo, x] no
alternative is the lowest of all three.  The expected values and texts are derived by hand.
"""
from __future__ import annotations

import os
import random
import re
import shutil
import sqlite3
from contextlib import nullcontext
from pathlib import Path

import pytest
from spinedb_api import Array, Map, to_database
from spinedb_api.filters.scenario_filter import scenario_filter_config, scenario_filter_from_dict

from flextool._child_python import quoted_for
from flextool.cli.cmd_reset_defaults import main
from flextool.engine import run_chain_from_db
from flextool.input_data import _database_checks
from flextool.input_data._database_checks import check_defaults
from flextool.engine.input._storage_view import BUILT_IN_PARAMETERS
from flextool.update_flextool import FLEXTOOL_DB_VERSION, database_copy, reset_defaults
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration.v90 import SENSE, V90_CHANGED_DEFAULTS, V90_METHOD_DEFAULTS
from flextool.update_flextool.db_migration.v91 import V91_METHOD_DEFAULTS
from flextool.update_flextool.frozen import freeze, sha256_of
from flextool.update_flextool.reset_defaults import reset_database
from flextool.update_flextool.shipped_defaults import default_differences
from flextool.update_flextool.shipped_schema import shipped_schema
from tests.db_utils import FIXTURES, new_db, stored_values
from tests.engine._lp_rows import assert_same_lp
from tests.update_flextool._foreign_list import NOT_FLEXTOOLS, WHAT_WORKS, foreign_list_db
from tests.update_flextool._rerun import restamp_file, url_of
from tests.update_flextool._value_list_cases import make_hit

EFFICIENCY = ("unit", "efficiency")
TWO = {"S1": ["x"], "S2": ["x", "hi"]}
THREE = {**TWO, "S3": ["lo", "x"]}
BACKUP, REPORT = "model.sqlite.before_defaults_reset.bak", "model.sqlite.defaults_reset.txt"


def _put(db, cls: str, byname: tuple, name: str, alternative: str, value) -> None:
    raw, kind = to_database(value)
    db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                           alternative_name=alternative, value=raw, type=kind)


def _set_defaults(db, defaults: dict) -> None:
    """``{(class, parameter): default}``; ``(class, None)``: the class's ``active_by_default``."""
    for (cls, name), value in defaults.items():
        if name is None:
            db.update_entity_class(id=db.get_item("entity_class", name=cls)["id"], active_by_default=value)
            continue
        raw, kind = to_database(value) if value is not None else (None, None)
        pdef = db.get_item("parameter_definition", entity_class_name=cls, name=name)
        db.update_parameter_definition(id=pdef["id"], default_value=raw, default_type=kind)


def _scenarios(db, scenarios: dict) -> None:
    for name in dict.fromkeys(a for alternatives in scenarios.values() for a in alternatives):
        db.add_update_item("alternative", name=name)
    for scenario, alternatives in scenarios.items():
        db.add_scenario(name=scenario)
        for rank, name in enumerate(alternatives, start=1):
            db.add_scenario_alternative(scenario_name=scenario, alternative_name=name, rank=rank)


def _model(schema_db_url: str, tmp_path: Path, defaults: dict, scenarios: dict, entities: dict, values=()) -> Path:
    """*entities* ``{(class, *byname): {alternative: active}}``, *values* ``(class, byname, parameter, alternative,
    value)``."""
    path = tmp_path / "model.sqlite"
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), path)
    with open_database_mapping(url_of(path)) as db:
        _set_defaults(db, defaults)
        _scenarios(db, scenarios)
        for (cls, *byname), active in entities.items():
            db.add_entity(entity_class_name=cls, entity_byname=tuple(byname))
            for alternative, on in active.items():
                db.add_update_item("alternative", name=alternative)
                db.add_entity_alternative(entity_class_name=cls, entity_byname=tuple(byname),
                                          alternative_name=alternative, active=on)
        for cls, byname, name, alternative, value in values:
            db.add_update_item("alternative", name=alternative)
            _put(db, cls, byname, name, alternative, value)
        db.commit_session("a model")
    return path


def _files(path: Path) -> dict[str, str]:
    """The files beside *path* and their contents (the lock file of the migrations stays by design)."""
    return {p.name: sha256_of(p) for p in path.parent.iterdir() if p.is_file() and not p.name.endswith(".migrate.lock")}


def _rows(path: Path) -> dict[str, list]:
    with sqlite3.connect(path) as con:
        tables = [t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        out = {t: sorted(map(repr, con.execute(f'SELECT * FROM "{t}"'))) for t in tables}
    con.close()
    return out


def _passes(path: Path) -> None:
    with open_database_mapping(url_of(path)) as db:
        check_defaults(db)


# ── the whole command ───────────────────────────────────────────────────────────────────────────────────────────


def _case_1(schema_db_url, tmp_path) -> Path:
    active = {"init": True}
    return _model(schema_db_url, tmp_path, {EFFICIENCY: 0.9, ("node", "node_type"): None}, {"S": ["init"]},
                  {("unit", "coal_plant"): active, ("unit", "wind_plant"): active, ("node", "west"): active})


CONSOLE = """2 defaults of model.sqlite set back to FlexTool's.
2 values written, in alternative init.  Results can change: see the report.
Report: model.sqlite.defaults_reset.txt
Backup: model.sqlite.before_defaults_reset.bak
"""
TEXT = """FlexTool: defaults reset, 2026-12-27
Database: model.sqlite
Backup:   model.sqlite.before_defaults_reset.bak

Results can change (1)
Earlier FlexTool versions used a changed default for some parameters, for others only while no entity had a value of
its own, and for others never.  Which applies is not known for each parameter.  Now every entity that is named under
"written" has the value.
If a run stops with an input error that names one of these values, remove the value or complete the input as the
message says.

  unit.efficiency: 0.9 (FlexTool: 1)
    written on 2 entities, in alternative init: coal_plant, wind_plant

Results do not change (1)

  node.node_type: empty (FlexTool: balance)
    set back; nothing written
"""


def test_the_command(schema_db_url, tmp_path, monkeypatch, capsys) -> None:
    path = _case_1(schema_db_url, tmp_path)
    before = _rows(path)
    monkeypatch.chdir(tmp_path)

    class Day(reset_defaults.datetime.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 27)

    monkeypatch.setattr(reset_defaults.datetime, "date", Day)
    assert main(["model.sqlite"]) == 0
    monkeypatch.undo()
    out, err = capsys.readouterr()
    assert out == CONSOLE and err == ""
    assert (tmp_path / REPORT).read_text(encoding="utf-8") == TEXT
    assert _rows(tmp_path / BACKUP) == before
    assert stored_values(url_of(path)) == {("unit", (unit,), "efficiency", "init"): 0.9 for unit in ("coal_plant", "wind_plant")}
    assert set(_files(path)) == {"model.sqlite", BACKUP, REPORT}
    _passes(path)
    assert len(_rows(path)["commit"]) == len(before["commit"]) + 1


def test_a_second_run_and_a_second_change(schema_db_url, tmp_path, capsys) -> None:
    path = _case_1(schema_db_url, tmp_path)
    assert main([str(path)]) == 0
    first = _files(path)
    capsys.readouterr()
    assert main([str(path)]) == 0
    assert capsys.readouterr().out == "model.sqlite has FlexTool's defaults: nothing to reset.\n"
    assert _files(path) == first

    with open_database_mapping(url_of(path)) as db:
        _set_defaults(db, {("unit", "efficiency"): 0.8})
        db.commit_session("changed again")
    assert main([str(path)]) == 0
    # Each unit has its own 0.9 now.
    assert "Nothing written on entities.  Results do not change." in capsys.readouterr().out
    after = _files(path)
    assert {name: after[name] for name in (BACKUP, REPORT)} == {name: first[name] for name in (BACKUP, REPORT)}
    assert set(after) - set(first) == {"model.sqlite.before_defaults_reset-1.bak", "model.sqlite.defaults_reset-1.txt"}


# ── where the values go ─────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("rows", "in_two", "in_three"), [
    ({}, {"x": 0.9}, {"former_defaults": 0.9}),
    ({"hi": 0.5}, {"x": 0.9, "hi": 0.5}, {"former_defaults": 0.9, "hi": 0.5}),
    ({"x": 0.5}, {"x": 0.5}, {"x": 0.5}),
    ({"lo": 0.5}, {"x": 0.9, "lo": 0.5}, {"former_defaults": 0.9, "lo": 0.5}),
    ({"x": 0.5, "hi": None}, {"x": 0.5, "hi": 0.9}, {"x": 0.5, "hi": 0.9}),
], ids=["none", "above", "own", "below", "cancelled"])
@pytest.mark.parametrize("three", [False, True])
def test_places(schema_db_url, tmp_path, rows, in_two, in_three, three) -> None:
    path = _model(schema_db_url, tmp_path, {EFFICIENCY: 0.9}, THREE if three else TWO, {("unit", "u"): {"x": True}},
                  [("unit", ("u",), "efficiency", a, v) for a, v in rows.items()])
    outcome = reset_database(path)
    expected = in_three if three else in_two
    assert {a: v for (_c, _e, _p, a), v in stored_values(url_of(path)).items()} == expected
    made = "former_defaults" in expected
    assert outcome.staged.new_alternative == ("former_defaults" if made else None)
    assert ("New alternative: former_defaults." in outcome.report.read_text(encoding="utf-8")) == made
    with open_database_mapping(url_of(path)) as db:
        holding = {r["scenario_name"] for r in db.find_scenario_alternatives(alternative_name="former_defaults")}
    assert holding == (set(THREE) if made else set())


def test_a_taken_name_and_no_scenarios(schema_db_url, tmp_path) -> None:
    path = _model(schema_db_url, tmp_path, {EFFICIENCY: 0.9}, {"S1": ["former_defaults", "x"], "S2": ["x"]},
                  {("unit", "u"): {"x": True}})
    assert reset_database(path).staged.new_alternative == "former_defaults_2"
    _passes(path)
    (tmp_path / "other").mkdir()
    path = _model(schema_db_url, tmp_path / "other", {EFFICIENCY: 0.9, ("unit", None): True}, {}, {("unit", "u"): {}})
    assert reset_database(path).staged.new_alternative is None
    (key, value), = stored_values(url_of(path)).items()
    assert key[:3] == ("unit", ("u",), "efficiency") and value == 0.9


def test_a_class_flag(schema_db_url, tmp_path) -> None:
    """``unit`` was made active.  u1 has no row; u2 is off in x.  Scenarios [x] and [y] share no alternative."""
    path = _model(schema_db_url, tmp_path, {("unit", None): True}, {"A": ["x"], "B": ["y"]},
                  {("unit", "u1"): {}, ("unit", "u2"): {"x": False}})
    outcome = reset_database(path)
    units = {s: sorted(byname[0] for cls, byname in got if cls == "unit") for s, got in _reads(path).items()}
    assert units == {"A": ["u1"], "B": ["u1", "u2"]}
    assert not outcome.staged.can_change
    assert "set to active for 2 entities, in alternative former_defaults: u1, u2" in outcome.report.read_text(
        encoding="utf-8")


# ── every scenario reads what it read ───────────────────────────────────────────────────────────────────────────


def _reads(path: Path, defaults: dict | None = None) -> dict[str, dict]:
    """``{scenario: {(class, byname): {parameter: value}}}`` as Spine's own scenario filter gives it: the entities of the
    scenario, and for each parameter of *defaults* its value, or the default where it has none (or a null)."""
    out = {}
    with open_database_mapping(url_of(path)) as db:
        scenarios = [s["name"] for s in db.find_scenarios()]
    for scenario in scenarios:
        with open_database_mapping(url_of(path)) as db:
            scenario_filter_from_dict(db, scenario_filter_config(scenario))
            got = {(e["entity_class_name"], tuple(e["entity_byname"])): {} for e in db.find_entities()}
            for (cls, name), default in (defaults or {}).items():
                for key in got:
                    if key[0] == cls:
                        got[key][name] = default
                for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name):
                    if pv["parsed_value"] is not None:
                        got[cls, tuple(pv["entity_byname"])][name] = pv["parsed_value"]
        out[scenario] = got
    return out


_LINK = ("unit__node__profile", "profile_method")
#: ``{parameter: (its default in the database, what a run reads for it, its values)}``.
_RANDOM = {
    EFFICIENCY: [(0.9, 0.9, (0.5, 0.6)), (1.0, 1.0, (0.5,))],
    ("unit", "invest_cost"): [(7.0, 7.0, (1.0, 2.0)), (None, None, (1.0,))],
    ("node", "node_type"): [("commodity", "commodity", ("balance",)), (None, "balance", ("commodity",))],
    ("unit__outputNode", "ramp_method"): [("ramp_limit", "ramp_limit", ("none",))],
    _LINK: [(None, "none", ("fixed", "lower_limit")), ("lower_limit", "lower_limit", ("fixed",)),
            ("upper_limit", "upper_limit", ("fixed",))],
}
#: The default run; ``FLEXTOOL_RESET_SEEDS=400`` for more.
_SEEDS = int(os.environ.get("FLEXTOOL_RESET_SEEDS", "8"))


@pytest.mark.parametrize("seed", range(_SEEDS))
def test_random_databases(schema_db_url, tmp_path, seed) -> None:
    rnd = random.Random(seed)
    alternatives = ["a", "b", "c", "d"]
    chosen = {key: rnd.choice(cases) for key, cases in _RANDOM.items()}
    flags = {(cls, None): rnd.random() < 0.5 for cls in ("unit", "node", "unit__outputNode")}
    scenarios = {f"S{i}": rnd.sample(alternatives, rnd.randint(1, 4)) for i in range(rnd.randint(1, 4))}
    entities = [("unit", "u1"), ("unit", "u2"), ("node", "n1"), ("node", "n2"), ("profile", "p"),
                ("unit__outputNode", "u1", "n1"), ("unit__outputNode", "u2", "n2"),
                ("unit__node__profile", "u1", "n1", "p"), ("unit__node__profile", "u2", "n1", "p")]
    active = {e: {a: rnd.random() < 0.75 for a in alternatives if rnd.random() < 0.3} for e in entities}
    values = [(cls, tuple(byname), name, a, rnd.choice((None, *own)))
              for (cls, name), (_default, _read, own) in chosen.items() for c, *byname in entities if c == cls
              for a in alternatives if rnd.random() < 0.3]
    path = _model(schema_db_url, tmp_path, {**{k: c[0] for k, c in chosen.items()}, **flags}, scenarios, active, values)
    before, original = _reads(path, {k: c[1] for k, c in chosen.items()}), _rows(path)
    old_values = stored_values(url_of(path))
    with open_database_mapping(url_of(path)) as db:
        old_active = {(r["entity_class_name"], r["entity_byname"], r["alternative_name"]): r["active"]
                      for r in db.find_entity_alternatives()}
        found = default_differences(db)
    outcome = reset_database(path)
    assert (outcome is None) == (not found)
    _passes(path)
    schema = shipped_schema()
    assert _reads(path, {k: schema.parameters[k].default for k in chosen}) == before
    if outcome is None:
        return
    assert _rows(outcome.backup) == original
    # Nothing of the user's changed but the nulls, and what is new stands in one alternative, the lowest of all.
    new_values = stored_values(url_of(path))
    assert {k: new_values[k] for k, v in old_values.items() if v is not None} == {
        k: v for k, v in old_values.items() if v is not None}
    with open_database_mapping(url_of(path)) as db:
        new_active = {(r["entity_class_name"], r["entity_byname"], r["alternative_name"]): r["active"]
                      for r in db.find_entity_alternatives()}
        ranked: dict[str, list[tuple[int, str]]] = {}
        for r in db.find_scenario_alternatives():
            ranked.setdefault(r["scenario_name"], []).append((r["rank"], r["alternative_name"]))
    assert {k: new_active[k] for k in old_active} == old_active
    homes = {k[-1] for k in (new_values.keys() - old_values.keys()) | (new_active.keys() - old_active.keys())}
    assert len(homes) <= 1 and all(min(rows)[1] in homes for rows in ranked.values() if homes)


# ── the result of a run ─────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.solver
@pytest.mark.parametrize(("key", "default", "honoured"), [
    (EFFICIENCY, 0.9, True), (("connection", "virtual_unitsize"), 50.0, False)], ids=["used", "never_used"])
def test_the_lp_before_and_after(tmp_path, monkeypatch, key, default, honoured) -> None:
    """A run used a changed ``unit.efficiency`` for every unit without a value, and never a ``connection.virtual_unitsize``.  After
    the command both have the LP of the values written by hand; only for the second is it another one than before."""
    def lps(url: str, work: str) -> list:
        return list(run_chain_from_db(url, "network_coal_wind", work_folder=tmp_path / work, keep_solutions=True).values())

    path = tmp_path / "model.sqlite"
    url = new_db(path, FIXTURES / "tests.json")
    by_hand = new_db(tmp_path / "hand.sqlite", FIXTURES / "tests.json")
    with open_database_mapping(url) as db:
        _set_defaults(db, {key: default})
        db.commit_session("changed")
    with open_database_mapping(by_hand) as db:
        chain = sorted((r["rank"], r["alternative_name"]) for r in db.find_scenario_alternatives(
            scenario_name="network_coal_wind"))
        held = {(tuple(pv["entity_byname"]), pv["alternative_name"]) for pv in db.find_parameter_values(
            entity_class_name=key[0], parameter_definition_name=key[1])}
        in_chain = {alternative for _rank, alternative in chain}
        for entity in db.find_entities(entity_class_name=key[0]):
            byname = tuple(entity["entity_byname"])
            if not any(b == byname and a in in_chain for b, a in held):
                _put(db, key[0], byname, key[1], chain[0][1], default)
        db.commit_session("by hand")
    with monkeypatch.context() as off:
        off.setattr(_database_checks, "check_defaults", lambda db, **_: None)
        before = lps(url, "before")
    outcome = reset_database(path)
    assert outcome.staged.can_change
    assert f"  {key[0]}.{key[1]}: " in outcome.report.read_text(encoding="utf-8").partition("Results do not change")[0]
    after = lps(url, "after")
    for a, b in zip(after, lps(by_hand, "hand"), strict=True):
        assert_same_lp(a, b)
    if honoured:
        for a, b in zip(before, after, strict=True):
            assert_same_lp(a, b)
    else:
        with pytest.raises(AssertionError):
            for a, b in zip(before, after, strict=True):
                assert_same_lp(a, b)


# ── values that are left out ────────────────────────────────────────────────────────────────────────────────────


def test_what_an_entity_cannot_take(schema_db_url, tmp_path) -> None:
    """``storage_method`` is *round_trip_combined_limit* by default.  *own* is its node in S2 only, where it would read the
    value; *valued* is its node there too, but has its own efficiency."""
    on = {"x": True}
    path = _model(
        schema_db_url, tmp_path, {("storage", "efficiency"): 0.8, ("solve", "invest_solve_branching_method"):
                                  "investments_after_reveal_period"}, TWO,
        {("storage", "node"): on, ("storage", "built_in"): on, ("storage", "own"): on, ("storage", "valued"): on,
         ("solve", "dispatch"): {}, ("solve", "invest"): {}, ("solve", "forecasts"): {}},
        [("storage", ("node",), "storage_method", "x", "node_is_the_storage"),
         ("storage", ("own",), "storage_method", "hi", "node_is_the_storage"),
         ("storage", ("valued",), "storage_method", "hi", "node_is_the_storage"),
         ("storage", ("valued",), "efficiency", "hi", 0.7),
         ("solve", ("invest",), "invest_periods", "x", Map(["m"], ["p"])),
         ("solve", ("forecasts",), "invest_periods", "x", Map(["m"], ["p"])),
         ("solve", ("forecasts",), "stochastic_branches", "x", Map(["p"], [Map(["b"], [1.0])]))])
    outcome = reset_database(path)
    branching, efficiency = outcome.staged.resets
    assert branching.written == ((("forecasts",), "x"),) and [e for e, _why in branching.left_out] == [("dispatch",), ("invest",)]
    assert efficiency.written == ((("built_in",), "x"), (("valued",), "x"))
    assert [e for e, _why in efficiency.left_out] == [("node",), ("own",)]
    assert branching.can_change and efficiency.can_change
    text = " ".join(outcome.report.read_text(encoding="utf-8").split())
    assert "not written on node: it is node_is_the_storage, which does not take the parameter" in text
    # S1 had 0.8 for *own*, whose method is a built-in one there.
    assert ("not written on own: in scenario S2 it is node_is_the_storage, which does not take the parameter. Scenario S1 "
            "had the default 0.8 for it and now has 1. To keep 0.8 there, give own the value in an alternative that only "
            "scenario S1 has.") in text
    assert "not written on dispatch, invest: only an investment solve with stochastic_branches takes the parameter" in text
    _passes(path)


@pytest.mark.parametrize("both", [False, True])
def test_the_console_does_not_say_cannot_take_of_a_value_that_a_scenario_had(schema_db_url, tmp_path, capsys, both) -> None:
    on = {"x": True}
    path = _model(schema_db_url, tmp_path, {("storage", "efficiency"): 0.8}, TWO,
                  {("storage", "own"): on, **({("storage", "node"): on} if both else {})},
                  [("storage", ("own",), "storage_method", "hi", "node_is_the_storage"),
                   *([("storage", ("node",), "storage_method", "x", "node_is_the_storage")] if both else [])])
    assert main([str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3 + both] == [
        "1 default of model.sqlite set back to FlexTool's.",
        "Nothing written on entities.  Results can change: see the report.",
        *(["1 value not written, because it cannot be used: see the report."] if both else []),
        "1 value not written although some scenarios had it: they now have FlexTool's default, see the report."]


def test_a_solve_that_invests_with_forecasts_in_one_scenario_only(schema_db_url, tmp_path) -> None:
    path = _model(
        schema_db_url, tmp_path, {("solve", "invest_solve_branching_method"): "investments_after_reveal_period"}, TWO,
        {("solve", "s"): {}},
        [("solve", ("s",), "invest_periods", "x", Map(["m"], ["p"])),
         ("solve", ("s",), "stochastic_branches", "hi", Map(["p"], [Map(["b"], [1.0])]))])
    text = " ".join(reset_database(path).report.read_text(encoding="utf-8").split())
    assert ("not written on s: in scenario S1 only an investment solve with stochastic_branches takes the parameter. "
            "Scenario S2 had the default investments_after_reveal_period for it and now has operations_only.") in text


# ── a default that a run reads beside an entity's own value ─────────────────────────────────────────────────────


def test_a_map_with_gaps_can_read_the_default(schema_db_url, tmp_path) -> None:
    """Nothing is written on any node, but where the map of *own* leaves out a period, a run reads the default.  *constant*
    has no gaps.  The storage's penalty becomes that of a node inside the engine, with the node's default."""
    on, gaps = {"x": True}, Map(["p2020", "p2025"], [500.0, 500.0])
    path = _model(schema_db_url, tmp_path, {("node", "penalty_up"): 3000.0, ("group", "co2_price"): 9.0}, TWO,
                  {("node", "own"): on, ("node", "constant"): on, ("node", "above"): on, ("storage", "s"): on, ("group", "g"): on},
                  [("node", ("own",), "penalty_up", "x", gaps), ("node", ("constant",), "penalty_up", "x", 400.0),
                   ("node", ("above",), "penalty_up", "x", 400.0), ("node", ("above",), "penalty_up", "hi", gaps),
                   ("storage", ("s",), "penalty_up", "x", gaps), ("group", ("g",), "co2_price", "x", 5.0)])
    outcome = reset_database(path)
    assert [(r.difference.parameter, r.can_change, r.written) for r in outcome.staged.resets] == [
        ("co2_price", False, ()), ("penalty_up", True, ())]
    text = " ".join(outcome.report.read_text(encoding="utf-8").split())
    assert ("node.penalty_up: 3000 (FlexTool: 10000) nothing written: no entity relied on it these have a map: above, own "
            "(node), s (storage). Where a map leaves out a period or a time step that a run uses, the run can read the "
            "default there: 3000 before, 10000 now. To keep the results, add the missing entries to the map.") in text


def test_the_discount_rate_of_units_reaches_the_other_classes(schema_db_url, tmp_path) -> None:
    """The engine takes a missing ``discount_rate`` of a connection or storage from the default of ``unit``."""
    on = {"x": True}
    path = _model(schema_db_url, tmp_path, {("unit", "discount_rate"): 0.1}, TWO,
                  {("unit", "u"): on, ("connection", "c"): on, ("connection", "own"): on, ("storage", "s"): on},
                  [("unit", ("u",), "discount_rate", "x", 0.07), ("connection", ("own",), "discount_rate", "x", 0.07)])
    (reset,) = reset_database(path).staged.resets
    assert reset.can_change and reset.written == ()
    assert "c (connection), s (storage)" in " ".join(reset.notes)


def test_the_parts_of_a_built_in_storage_read_the_default_of_their_class(schema_db_url, tmp_path) -> None:
    """The connection inside *b* has no value of its own; *n* is its node, without a connection."""
    on = {"x": True}
    path = _model(schema_db_url, tmp_path, {("connection", "other_operational_cost"): 3.0, ("unit", "fixed_cost"): 3.0}, TWO,
                  {("connection", "c"): on, ("storage", "b"): on, ("storage", "n"): on, ("unit", "u"): on},
                  [("connection", ("c",), "other_operational_cost", "x", 1.0), ("unit", ("u",), "fixed_cost", "x", 1.0),
                   ("storage", ("n",), "storage_method", "x", "node_is_the_storage")])
    cost, fixed = reset_database(path).staged.resets
    assert cost.written == () and cost.can_change and "read this default: b: 3 before, no default now." in cost.notes[0]
    assert fixed.written == () and not fixed.can_change


def test_a_model_value_that_equals_the_changed_default(schema_db_url, tmp_path) -> None:
    """The engine reads a model's own value that equals the default as no value, and takes its own default."""
    key = ("model", "discount_offset_operations")
    for name, own, can_change in (("equal", 0.3, True), ("other", 0.2, False)):
        (tmp_path / name).mkdir()
        path = _model(schema_db_url, tmp_path / name, {key: 0.3}, TWO, {("model", "m"): {}}, [(key[0], ("m",), key[1], "x", own)])
        (reset,) = reset_database(path).staged.resets
        assert (reset.can_change, reset.written) == (can_change, ())


@pytest.mark.solver
@pytest.mark.parametrize(("key", "default", "fills_gaps"), [(("node", "penalty_up"), 3000.0, True),
                                                            (("group", "co2_price"), 30.0, False)])
def test_the_lp_of_a_map_with_gaps_and_the_report(tmp_path, monkeypatch, key, default, fills_gaps) -> None:
    """*multi_year* has the periods p2020 to p2035; every entity has a map of the first two, without an index name.  A
    penalty takes the default in the other two, so the reset changes the LP; a CO2 price is none there, as with a map named
    ``period``, so every LP stays the same.  The report names the maps of both: the run *can* read the default."""
    path = tmp_path / "model.sqlite"
    url = new_db(path, FIXTURES / "tests.json")
    with open_database_mapping(url) as db:
        for scenario in [s for s in db.find_scenarios() if s["name"] != "multi_year"]:
            scenario.remove()
        chain = sorted((r["rank"], r["alternative_name"]) for r in db.find_scenario_alternatives(scenario_name="multi_year"))
        for pv in db.find_parameter_values(entity_class_name=key[0], parameter_definition_name=key[1]):
            pv.remove()
        for entity in db.find_entities(entity_class_name=key[0]):
            _put(db, key[0], tuple(entity["entity_byname"]), key[1], chain[0][1], Map(["p2020", "p2025"], [500.0, 500.0]))
        _set_defaults(db, {key: default})
        db.commit_session("maps with gaps")

    def lps(work: str) -> list:
        return list(run_chain_from_db(url, "multi_year", work_folder=tmp_path / work, keep_solutions=True).values())

    with monkeypatch.context() as off:
        off.setattr(_database_checks, "check_defaults", lambda db, **_: None)
        before = lps("before")
    (reset,) = reset_database(path).staged.resets
    assert reset.can_change and reset.written == ()
    after = lps("after")
    with pytest.raises(AssertionError) if fills_gaps else nullcontext():
        for a, b in zip(before, after, strict=True):
            assert_same_lp(a, b)


def test_every_reader_of_a_default_is_known() -> None:
    """What the engine takes from a definition's default beside the values, each covered by ``_beside_own_values`` or a
    text without gaps.  A new reader must be looked at there."""
    root = Path(reset_defaults.__file__).resolve().parents[1] / "engine"
    found = {(p.relative_to(root).as_posix(), n) for p in root.rglob("*.py")
             if (n := len(re.findall(r"\w\.parameter_default\(|\w\.parameter_defaults\(", p.read_text(encoding="utf-8"))))}
    assert found == {
        ("preprocess/_annuity.py", 1),                      # discount_rate, over the classes
        ("preprocess/params/_arithmetic.py", 1),            # the node penalties: gaps of a map
        ("preprocess/params/_direct/_groups.py", 1),        # the group penalties: gaps of a map
        ("preprocess/params/_discount.py", 1),              # a model value that equals the default
        ("preprocess/params/_projection/_topology.py", 1)}  # node_type: a text, only for a node without one


@pytest.mark.parametrize("empty", [False, True])
def test_a_storage_without_a_method_follows_the_default_of_the_database(schema_db_url, tmp_path, empty) -> None:
    """The default is *node_is_the_storage*, or empty, which a run reads so: the storage gets the method, not the 0.8."""
    path = _model(schema_db_url, tmp_path, {("storage", "efficiency"): 0.8, ("storage", "storage_method"):
                                            None if empty else "node_is_the_storage"}, TWO, {("storage", "s"): {"x": True}})
    outcome = reset_database(path)
    assert stored_values(url_of(path)) == {("storage", ("s",), "storage_method", "x"): "node_is_the_storage"}
    assert [r.can_change for r in outcome.staged.resets] == [True, not empty]


def test_defaults_that_are_no_value_of_the_parameter(schema_db_url, tmp_path) -> None:
    """A text for ``lifetime_technical`` and a map of two levels for ``payback_time``, which take a number or a map of one
    level, a map holding an array for ``availability``, which takes maps of one to three levels, and a default that cannot
    be read; ``unit.efficiency`` takes a period map."""
    period = Map(["p2020"], [0.9])
    path = _model(schema_db_url, tmp_path, {("unit", "lifetime_technical"): "20", ("unit", "payback_time"): Map(["p2020"], [period]),
                                            ("unit", "efficiency"): period, ("unit", "startup_cost"): 5.0,
                                            ("unit", "availability"): Map(["p2020"], [Array([0.9, 0.8])])}, TWO,
                  {("unit", "u"): {"x": True}})
    with sqlite3.connect(path) as con:
        con.execute("UPDATE parameter_definition SET default_value = ? WHERE name = 'startup_cost' AND entity_class_id = "
                    "(SELECT id FROM entity_class WHERE name = 'unit')", (b"{oops",))
    con.close()
    types = shipped_schema().value_types
    assert {k: types["unit", k] for k in ("lifetime_technical", "payback_time")} == {
        "lifetime_technical": (("float", 0), ("map", 1)), "payback_time": (("float", 0), ("map", 1))}
    outcome = reset_database(path)
    assert stored_values(url_of(path)) == {("unit", ("u",), "efficiency", "x"): period}
    assert {r.difference.parameter: [why for _e, why in r.left_out] for r in outcome.staged.resets} == {
        "availability": ["the parameter does not take a value of this type"], "efficiency": [], "lifetime_technical": ["the parameter does not take a value of this type"],
        "payback_time": ["the parameter does not take a value of this type"], "startup_cost": ["the default cannot be read"]}
    assert all(r.can_change for r in outcome.staged.resets)
    _passes(path)


# ── empty defaults ──────────────────────────────────────────────────────────────────────────────────────────────


def test_every_default_emptied(schema_db_url, tmp_path) -> None:
    """All 97 shipped defaults.  Written: what a run reads for the seven whose empty default is not FlexTool's.  Can change:
    the constraint, which now applies, and the numbers of the entities here."""
    schema = shipped_schema()
    keys = [k for k, p in schema.parameters.items() if p.default is not None and k != ("model", "version")]
    on = {"x": True}
    path = _model(schema_db_url, tmp_path, dict.fromkeys(keys), {"S1": ["x"]}, {
        **{(cls, name): on for cls, name in (("unit", "u"), ("node", "n"), ("profile", "p"), ("storage", "s"),
                                             ("constraint", "c"), ("reserve", "r"))},
        ("unit__node__profile", "u", "n", "p"): {}, ("reserve__upDown__unit__node", "r", "up", "u", "n"): {}})
    outcome = reset_database(path)
    assert stored_values(url_of(path)) == {
        ("unit__node__profile", ("u", "n", "p"), "profile_method", "x"): "none",
        ("storage", ("s",), "storage_method", "x"): "node_is_the_storage",
        ("reserve__upDown__unit__node", ("r", "up", "u", "n"), "max_share", "x"): 0.0}
    can = {(r.difference.entity_class, r.difference.parameter) for r in outcome.staged.resets if r.can_change}
    classes = {"unit", "node", "storage", "constraint", "reserve__upDown__unit__node"}
    assert can == {SENSE} | {k for k in keys if k[0] in classes and not schema.parameters[k].value_list
                             and k not in V90_CHANGED_DEFAULTS}
    assert ("node", "penalty_up") in can and ("node", "unit_of_measure") in can
    text = " ".join(outcome.report.read_text(encoding="utf-8").split())
    assert "now applies as equal: constraint c (scenario S1)" in text
    assert "a run read none for an empty default" in text
    assert "node.penalty_up: empty (FlexTool: 10000) no value stands for an empty default" in text


# ── nothing is written after a refusal or a failure ─────────────────────────────────────────────────────────────


def _refused(path: Path, capsys, code: int = 1) -> str:
    before = _files(path)
    assert main([str(path)]) == code
    assert _files(path) == before
    out, err = capsys.readouterr()
    assert out == "" and "Traceback" not in err
    return err


def test_refused_versions(schema_db_url, tmp_path, capsys) -> None:
    path = _case_1(schema_db_url, tmp_path)
    restamp_file(path, FLEXTOOL_DB_VERSION - 1)
    assert "Migrate it first:  flextool-migrate-database " in _refused(path, capsys)
    restamp_file(path, FLEXTOOL_DB_VERSION + 1)
    assert "newer than this FlexTool" in _refused(path, capsys)
    with sqlite3.connect(path) as con:
        con.execute("UPDATE alembic_version SET version_num = 'from_the_future'")
    con.close()
    assert "update FlexTool" in _refused(path, capsys)


def test_refused_files(tmp_path, capsys) -> None:
    path = tmp_path / "model.sqlite"
    assert main([str(path)]) == 1 and not path.exists()
    path.write_text("no database", encoding="utf-8")
    capsys.readouterr()
    _refused(path, capsys)
    path.write_bytes(b"")
    _refused(path, capsys)
    assert main(["postgresql://server/db"]) == 1
    assert "is not a local database file" in capsys.readouterr().err


def test_refused_after_the_old_fault(schema_db_url, tmp_path, capsys, monkeypatch) -> None:
    case = make_hit(tmp_path, schema_db_url)
    text = _refused(case.path, capsys)
    assert "flextool-repair-value-list" in text and "W-0490" in text

    from flextool.update_flextool import value_list_history

    def unreadable(*_args, **_kw):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(value_list_history, "possible_value_list_overwrite_ro", unreadable)
    assert "its upgrade history cannot be read (disk I/O error)" in _refused(case.path, capsys)


def test_refused_for_a_value_list_that_is_not_flextools(tmp_path, capsys) -> None:
    """The default cannot be set back; no backup is made, and a frozen database gets the same answer (a copy has the same
    list)."""
    path = tmp_path / "model.sqlite"
    url = foreign_list_db(path)
    text = "model.sqlite was not changed.\n" + NOT_FLEXTOOLS + WHAT_WORKS.format(url=quoted_for(url)) + "\n"
    assert _refused(path, capsys) == text
    freeze(path, "reference")
    assert _refused(path, capsys) == text


def test_refused_frozen_and_the_two_commands_it_names(schema_db_url, tmp_path, capsys) -> None:
    from flextool.cli.cmd_migrate_database import main as migrate

    path = _case_1(schema_db_url, tmp_path)
    freeze(path, "reference")
    err = _refused(path, capsys, code=2)
    assert err.startswith("model.sqlite is frozen ('reference', ") and "--copy-to NEW.sqlite" in err
    copy = tmp_path / "NEW.sqlite"
    assert migrate([str(path), "--copy-to", str(copy)]) == 0 and main([str(copy)]) == 0
    _passes(copy)


def test_refused_while_another_program_writes(schema_db_url, tmp_path, capsys, monkeypatch) -> None:
    path = _case_1(schema_db_url, tmp_path)
    monkeypatch.setattr(database_copy, "_BUSY_TIMEOUT_S", 0.1)
    monkeypatch.setattr(reset_defaults, "_BUSY_TIMEOUT_S", 0.1)
    con = sqlite3.connect(path, isolation_level=None)
    try:
        con.execute("BEGIN IMMEDIATE")
        assert _refused(path, capsys) == ("model.sqlite is in use: close Spine Toolbox / the FlexTool GUI and try "
                                          "again.\n")
    finally:
        con.close()


@pytest.mark.parametrize("what", ["a value", "a default"])
def test_a_change_of_another_program_after_the_backup_is_not_lost(schema_db_url, tmp_path, capsys, monkeypatch, what) -> None:
    """Committed after the session has read the database and before it writes: refused, nothing written, no files left."""
    path = _case_1(schema_db_url, tmp_path)
    real = reset_defaults.report_text

    def another_program(*args) -> str:
        with open_database_mapping(url_of(path)) as db:
            if what == "a value":
                _put(db, "unit", ("coal_plant",), "existing", "init", 5.0)
            else:
                _set_defaults(db, {("unit", "min_load"): 0.3})
            db.commit_session("someone else")
        return real(*args)

    monkeypatch.setattr(reset_defaults, "report_text", another_program)
    assert main([str(path)]) == 1
    assert "another program changed it meanwhile" in capsys.readouterr().err
    assert set(_files(path)) == {"model.sqlite"}
    monkeypatch.undo()
    with open_database_mapping(url_of(path)) as db:
        assert ("unit", "efficiency") in [(d.entity_class, d.parameter) for d in default_differences(db)]
    assert main([str(path)]) == 0
    _passes(path)


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt(), OSError("disk full")])
@pytest.mark.parametrize("where", ["stage", "report", "commit"])
def test_a_failure_leaves_nothing(schema_db_url, tmp_path, capsys, monkeypatch, where, error) -> None:
    from spinedb_api import DatabaseMapping

    from flextool import _atomic_write

    path = _case_1(schema_db_url, tmp_path)

    def fail(*_args, **_kw):
        raise error

    if where == "commit":
        monkeypatch.setattr(DatabaseMapping, "commit_session", fail)
    elif where == "report":
        monkeypatch.setattr(_atomic_write, "write_text_atomic", fail)
    else:
        monkeypatch.setattr(reset_defaults, "_reset_parameter", fail)
    err = _refused(path, capsys)
    assert err.rstrip().endswith("The database is unchanged.")


def test_a_default_that_stays_different_is_not_committed(schema_db_url, tmp_path, capsys, monkeypatch) -> None:
    path = _case_1(schema_db_url, tmp_path)
    real = reset_defaults._reset_parameter

    def forget(db, d, *args):
        return reset_defaults.Reset(d, False) if d.parameter == "node_type" else real(db, d, *args)

    monkeypatch.setattr(reset_defaults, "_reset_parameter", forget)
    assert "could not be set back: node.node_type: empty (FlexTool: balance)" in _refused(path, capsys)


def test_an_interruption_after_the_commit_keeps_the_backup(schema_db_url, tmp_path, capsys, monkeypatch) -> None:
    from spinedb_api import DatabaseMapping

    path = _case_1(schema_db_url, tmp_path)
    before, real = _rows(path), DatabaseMapping.commit_session

    def commit(self, *args, **kw):
        real(self, *args, **kw)
        raise KeyboardInterrupt

    monkeypatch.setattr(DatabaseMapping, "commit_session", commit)
    assert main([str(path)]) == 1
    monkeypatch.undo()
    assert BACKUP in capsys.readouterr().err
    assert _rows(tmp_path / BACKUP) == before and (tmp_path / REPORT).exists()


# ── the names ───────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_names_are_in_the_shipped_schema() -> None:
    """A renamed parameter must not drop out of a rule without a word."""
    schema = shipped_schema()
    names = [reset_defaults._BRANCHING, reset_defaults._STORAGE_METHOD, SENSE, *V90_CHANGED_DEFAULTS,
             *(("storage", name) for name in BUILT_IN_PARAMETERS),
             *(("solve", name) for name in (reset_defaults._FORECASTS, *reset_defaults._INVESTS)),
             *((cls, name) for table in (V90_METHOD_DEFAULTS, V91_METHOD_DEFAULTS) for cls, methods in table.items() for name in methods)]
    assert [key for key in names if key not in schema.parameters] == []
    assert {(cls, name): member for cls, methods in V91_METHOD_DEFAULTS.items() for name, member in methods.items()} == {
        (cls, name): schema.parameters[cls, name].default for cls, methods in V91_METHOD_DEFAULTS.items() for name in methods}
