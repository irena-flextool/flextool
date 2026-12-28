"""Data version 90: the names of the CO2 limits of a group and of the shares of a unit's outputs.

``co2_max_period`` is ``co2_max_annual`` and ``co2_max_total`` ``co2_max_cumulative``, their fees and the choices of
``co2_method`` with them: *period* is *annual*, *total* is *cumulative*.  Only names change.

The database at 89 (alternatives A, B, C; scenarios S = [A, B], SA = [A], SC = [A, C], lowest rank first), group g:

=============================  =========  =============================  ================
parameter (old name)           A          B                              C
=============================  =========  =============================  ================
``co2_method``                 period     price_period_total             null
``co2_max_period``             100        {p1: 50, p2: null}             null
``co2_max_total``                         500                            (empty map)
``fee_above_co2_max_period``   30         {p1: {1: {price, quantity}}}
``fee_above_co2_max_total``               {1: {price, quantity}}         null
=============================  =========  =============================  ================

After the step each value is under the new name with the same bytes, type and alternative, a method under its new
choice.  So SA reads *annual* with 100, S *price_annual_cumulative* with the map and 500, and SC null for the method and
the annual limit (a null cancels the value of A).

``unit__outputNode.capacity_max_coeff`` is ``max_share_of_capacity`` and ``capacity_min_coeff``
``min_share_of_min_load``: 0.8 and 0.5 in A, null and 0 in B, on the output (chp, heat).

One group per choice holds that choice in A.  A description or a value list of the user's own stays, the old choices in
that list are renamed too.  A parameter of the user's own that has a new name already is set aside under ``<name>_own``.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest
from spinedb_api import Map, append_filter_config, to_database
from spinedb_api.filters.scenario_filter import scenario_filter_config

from flextool._resources import package_data_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.extensions import extension_names, remove_from_new
from flextool.update_flextool.initialize_database import initialize_database

from tests.update_flextool._rerun import at_version, copy_db, diff, migrate, restamp_file, snapshot, url_of

_TIER = Map(["price", "quantity"], [10.0, 5.0])
_LADDER = Map(["1"], [_TIER], index_name="tier")
_BY_PERIOD = Map(["p1"], [_LADDER], index_name="period")
_ANNUAL = Map(["p1", "p2"], [50.0, None], index_name="period")
_EMPTY = Map([], [], index_type=str)
#: ``(old name, new name, {alternative: value})`` of group ``g``.
_LIMITS = (
    ("co2_max_period", "co2_max_annual", {"A": 100.0, "B": _ANNUAL, "C": None}),
    ("co2_max_total", "co2_max_cumulative", {"B": 500.0, "C": _EMPTY}),
    ("fee_above_co2_max_period", "fee_above_co2_max_annual", {"A": 30.0, "B": _BY_PERIOD}),
    ("fee_above_co2_max_total", "fee_above_co2_max_cumulative", {"B": _LADDER, "C": None}),
)
#: The choices of ``co2_method``: ``(old, new)``, in the order of the list.
_CHOICES = (("none", "none"), ("price", "price"), ("period", "annual"), ("total", "cumulative"),
            ("price_period", "price_annual"), ("price_total", "price_cumulative"),
            ("period_total", "annual_cumulative"), ("price_period_total", "price_annual_cumulative"))
#: ``(old name, new name, {alternative: value})`` of the unit output (chp, heat).
_OUTPUT = ("chp", "heat")
_SHARES = (("capacity_max_coeff", "max_share_of_capacity", {"A": 0.8, "B": None}),
           ("capacity_min_coeff", "min_share_of_min_load", {"A": 0.5, "B": 0.0}))
_SCENARIOS = {"S": ["A", "B"], "SA": ["A"], "SC": ["A", "C"]}
_OWN_TEXT = "[tCO2] My own note on the total."


def _byname(entity: "str | tuple[str, ...]") -> tuple[str, ...]:
    return (entity,) if isinstance(entity, str) else entity


def _add(db, cls: str, entity: "str | tuple[str, ...]", name: str, alternative: str, value) -> None:
    raw, kind = to_database(value)
    db.add_parameter_value(entity_class_name=cls, entity_byname=_byname(entity), parameter_definition_name=name,
                           alternative_name=alternative, value=raw, type=kind)


def _definition(db, name: str, cls: str = "group"):
    return db.get_item("parameter_definition", entity_class_name=cls, name=name)


def _members(db, name: str) -> list:
    return [lv["parsed_value"] for lv in sorted(db.get_items("list_value", parameter_value_list_name=name),
                                                key=lambda lv: lv["index"])]


def _choices_listed(path: Path) -> list:
    with open_database_mapping(url_of(path)) as db:
        return _members(db, "co2_methods")


def _add_unit(db, *arc_classes: str) -> None:
    """The unit chp and the node heat with an arc between them of each of *arc_classes*."""
    db.add_entity(entity_class_name="unit", name=_OUTPUT[0])
    db.add_entity(entity_class_name="node", name=_OUTPUT[1])
    for cls in arc_classes:
        db.add_entity(entity_class_name=cls, element_name_list=_OUTPUT)
    for cls, byname in (("unit", _OUTPUT[:1]), ("node", _OUTPUT[1:]), *((cls, _OUTPUT) for cls in arc_classes)):
        db.add_entity_alternative(entity_class_name=cls, entity_byname=byname, alternative_name="A", active=True)


def _alternatives(db) -> None:
    for name in ("A", "B", "C"):
        db.add_alternative(name=name)
    for scenario, alternatives in _SCENARIOS.items():
        db.add_scenario(name=scenario)
        for rank, alternative in enumerate(alternatives, start=1):
            db.add_scenario_alternative(scenario_name=scenario, alternative_name=alternative, rank=rank)


@pytest.fixture(scope="module")
def v89(tmp_path_factory) -> Path:
    """The database of the module text, at data version 89."""
    path = copy_db(at_version(tmp_path_factory, 89), tmp_path_factory.mktemp("v90_names") / "v89.sqlite")
    with open_database_mapping(url_of(path)) as db:
        _alternatives(db)
        db.add_entity(entity_class_name="group", name="g")
        for old, _new, values in _LIMITS:
            for alternative, value in values.items():
                _add(db, "group", "g", old, alternative, value)
        for alternative, value in (("A", "period"), ("B", "price_period_total"), ("C", None)):
            _add(db, "group", "g", "co2_method", alternative, value)
        for old, _new in _CHOICES:
            db.add_entity(entity_class_name="group", name=f"g_{old}")
            _add(db, "group", f"g_{old}", "co2_method", "A", old)
        _add_unit(db, "unit__outputNode")
        for old, _new, values in _SHARES:
            for alternative, value in values.items():
                _add(db, "unit__outputNode", _OUTPUT, old, alternative, value)
        db.update_parameter_definition(id=_definition(db, "co2_max_total")["id"], description=_OWN_TEXT)
        db.commit_session("v89 test data")
    return path


@pytest.fixture()
def path(v89, tmp_path) -> Path:
    return copy_db(v89, tmp_path / "db.sqlite")


def _upgrade(path: Path) -> str:
    """Migrate *path* to the current version; returns what it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        migrate_database(url_of(path), backup=False)
    return out.getvalue()


def _rows(db, name: str, entity: "str | tuple[str, ...]" = "g", cls: str = "group") -> dict:
    """``{alternative: (bytes, type)}`` of the values of *entity*."""
    return {pv["alternative_name"]: (pv["value"], pv["type"]) for pv in db.find_parameter_values(
        entity_class_name=cls, entity_byname=_byname(entity), parameter_definition_name=name)}


def _read(url: str) -> dict:
    """``{(entity, parameter): value}`` as a run reads the scenario of the filter in *url*."""
    with open_database_mapping(url) as db:
        return {(pv["entity_byname"][0], pv["parameter_definition_name"]): pv["parsed_value"]
                for cls in ("group", "unit__outputNode") for pv in db.find_parameter_values(entity_class_name=cls)}


def test_the_limits_keep_their_values_under_the_new_names(path) -> None:
    _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        for old, new, values in _LIMITS:
            assert not _definition(db, old)
            assert _rows(db, new) == {alternative: to_database(value) for alternative, value in values.items()}


def test_the_shares_of_a_unit_output_keep_their_values_and_definitions(path) -> None:
    def fields(name: str) -> dict:
        with open_database_mapping(url_of(path)) as db:
            pdef = _definition(db, name, "unit__outputNode")
            return {key: pdef[key] for key in ("description", "parameter_type_list", "parameter_group_name", "parsed_value")}

    before = [fields(old) for old, _new, _values in _SHARES]
    _upgrade(path)
    assert [fields(new) for _old, new, _values in _SHARES] == before
    assert [definition["parsed_value"] for definition in before] == [1.0, 0.0]
    with open_database_mapping(url_of(path)) as db:
        for old, new, values in _SHARES:
            assert not _definition(db, old, "unit__outputNode")
            assert _rows(db, new, _OUTPUT, "unit__outputNode") == {a: to_database(v) for a, v in values.items()}


def test_the_choices_of_co2_method(path) -> None:
    before = _choices_listed(path)
    assert set(before) == {old for old, _new in _CHOICES}
    _upgrade(path)
    assert _choices_listed(path) == [dict(_CHOICES)[old] for old in before]  # an upgrade never reorders a list
    with open_database_mapping(url_of(path)) as db:
        assert {old: _rows(db, "co2_method", f"g_{old}") for old, _new in _CHOICES} == {
            old: {"A": to_database(new)} for old, new in _CHOICES}
        assert _rows(db, "co2_method") == {"A": to_database("annual"), "B": to_database("price_annual_cumulative"),
                                           "C": to_database(None)}
        assert _definition(db, "co2_method")["parsed_value"] == "none"


def test_each_scenario_reads_what_it_read_before(path) -> None:
    def scenarios() -> dict:
        return {s: _read(append_filter_config(url_of(path), scenario_filter_config(s))) for s in _SCENARIOS}

    before = scenarios()
    _upgrade(path)
    names, choices = {old: new for old, new, _values in (*_LIMITS, *_SHARES)}, dict(_CHOICES)
    assert scenarios() == {s: {(entity, names.get(name, name)): choices[value] if name == "co2_method" and value else value
                               for (entity, name), value in rows.items()} for s, rows in before.items()}
    after = scenarios()
    assert after["SA"][("g", "co2_method")] == "annual" and after["SA"][("g", "co2_max_annual")] == 100.0
    assert after["S"][("g", "co2_method")] == "price_annual_cumulative"
    assert after["S"][("g", "co2_max_annual")] == _ANNUAL and after["S"][("g", "co2_max_cumulative")] == 500.0
    assert after["SC"][("g", "co2_method")] is None and after["SC"][("g", "co2_max_annual")] is None
    assert after["SA"][("chp", "max_share_of_capacity")] == 0.8 and after["S"][("chp", "max_share_of_capacity")] is None


def test_the_descriptions_are_the_shipped_ones_and_an_edited_one_stays(path, schema_db_url) -> None:
    _upgrade(path)
    names = ["co2_method", *(new for _old, new, _values in _LIMITS)]

    def fields(url: str) -> dict:
        with open_database_mapping(url) as db:
            return {name: {key: _definition(db, name)[key] for key in (
                "description", "parameter_type_list", "parameter_group_name", "parameter_value_list_name", "parsed_value")}
                for name in names}

    after, shipped = fields(url_of(path)), fields(schema_db_url)
    assert after.pop("co2_max_cumulative") == {**shipped.pop("co2_max_cumulative"), "description": _OWN_TEXT}
    assert after == shipped


@pytest.mark.parametrize("installed", [(), ("reserves", "stochastics")], ids=["core", "two"])
def test_a_database_with_few_extensions_ends_as_a_new_one(tmp_path, tmp_path_factory, installed) -> None:
    """Some descriptions depend on the extensions of the database (``extensions.DESCRIPTION_VARIANTS``).  A database of
    data version 89 without data, and with these extensions only, ends with the definitions and classes of a new database
    with the same extensions: it gets no text that names an item it does not have."""
    old, new = copy_db(at_version(tmp_path_factory, 89), tmp_path / "old.sqlite"), tmp_path / "new.sqlite"
    with open_database_mapping(url_of(old)) as db:
        remove_from_new(db, set(extension_names()) - set(installed))
        db.commit_session("only these extensions")
    _upgrade(old)
    with contextlib.redirect_stdout(io.StringIO()):
        initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(new), extensions=installed)
    expected, found = snapshot(new), snapshot(old)
    assert diff({part: expected[part] for part in ("definitions", "classes")}, found) == []


def test_nothing_else_changes_and_a_second_run_changes_nothing(path) -> None:
    from flextool.update_flextool.db_migration.v90 import _migrate_v90_schema_batch

    before = snapshot(path)
    migrate(path, up_to=90)
    after = snapshot(path)
    changed = {key for part, key, _old, _new in diff(before, after) if part == "values"}
    assert {key[2] for key in changed} == {"co2_method", *(name for old, new, _values in (*_LIMITS, *_SHARES) for name in (old, new))}
    assert len(after["values"]) == len(before["values"])
    for part in ("entities", "entity_alternatives", "alternatives", "scenario_alternatives", "lists", "classes"):
        assert before[part] == after[part]
    with open_database_mapping(url_of(path)) as db:
        _migrate_v90_schema_batch(db)
    assert diff(after, snapshot(path)) == []
    restamp_file(path, 89)  # the step was committed and the migration killed before the stamp
    migrate(path, up_to=90)
    assert diff(after, snapshot(path)) == []


@pytest.mark.parametrize("shared", [False, True])
def test_a_value_list_of_the_users_own(path, shared: bool) -> None:
    """``co2_method`` on the user's list ``mine`` = [mine_only, period, total], default *period*; *shared*: a parameter
    of the user's own is on the list too and keeps its *period*, so the list gets the new names beside the old ones."""
    with open_database_mapping(url_of(path)) as db:
        for pv in db.find_parameter_values(entity_class_name="group", parameter_definition_name="co2_method"):
            db.remove_parameter_value(id=pv["id"])
        db.add_parameter_value_list(name="mine")
        for index, member in enumerate(("mine_only", "period", "total")):
            raw, kind = to_database(member)
            db.add_list_value(parameter_value_list_name="mine", value=raw, type=kind, index=index)
        db.update_parameter_definition(id=_definition(db, "co2_method")["id"], default_value=None, default_type=None)
        db.commit_session("no values")
        raw, kind = to_database("period")
        db.update_parameter_definition(id=_definition(db, "co2_method")["id"], parameter_value_list_name="mine",
                                       default_value=raw, default_type=kind)
        for alternative, value in (("A", "total"), ("B", "mine_only"), ("C", "period")):
            _add(db, "group", "g", "co2_method", alternative, value)
        if shared:
            db.add_parameter_definition(entity_class_name="node", name="my_choice", parameter_value_list_name="mine")
            db.add_entity(entity_class_name="node", name="n")
            _add(db, "node", "n", "my_choice", "A", "period")
        db.commit_session("the user's list")
    _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        assert _rows(db, "co2_method") == {"A": to_database("cumulative"), "B": to_database("mine_only"),
                                           "C": to_database("annual")}
        assert _definition(db, "co2_method")["parsed_value"] == "annual"
        assert _definition(db, "co2_method")["parameter_value_list_name"] == "mine"
        assert set(_members(db, "co2_methods")) == {new for _old, new in _CHOICES}
        if shared:
            assert _members(db, "mine") == ["mine_only", "period", "total", "annual", "cumulative"]
            assert _rows(db, "my_choice", "n", "node") == {"A": to_database("period")}
        else:
            assert _members(db, "mine") == ["mine_only", "annual", "cumulative"]


def test_a_parameter_of_the_users_own_with_the_new_name_is_set_aside(path) -> None:
    """The user's ``co2_max_annual`` (7 in A) is ``co2_max_annual_own``; with the name ``co2_max_cumulative_own`` taken,
    their ``co2_max_cumulative`` is ``co2_max_cumulative_own_2``."""
    with open_database_mapping(url_of(path)) as db:
        for name, value in (("co2_max_annual", 7.0), ("co2_max_cumulative", 8.0), ("co2_max_cumulative_own", 9.0)):
            db.add_parameter_definition(entity_class_name="group", name=name, description="mine")
            _add(db, "group", "g", name, "A", value)
        db.add_parameter_definition(entity_class_name="unit__outputNode", name="max_share_of_capacity", description="mine")
        _add(db, "unit__outputNode", _OUTPUT, "max_share_of_capacity", "A", 0.3)
        db.commit_session("the user's own parameters")
    printed = _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        for _old, new, values in _LIMITS:
            assert _rows(db, new) == {alternative: to_database(value) for alternative, value in values.items()}
        assert {name: (_rows(db, name), _definition(db, name)["description"]) for name in (
            "co2_max_annual_own", "co2_max_cumulative_own", "co2_max_cumulative_own_2")} == {
            "co2_max_annual_own": ({"A": to_database(7.0)}, "mine"),
            "co2_max_cumulative_own": ({"A": to_database(9.0)}, "mine"),
            "co2_max_cumulative_own_2": ({"A": to_database(8.0)}, "mine")}
        assert _rows(db, "max_share_of_capacity_own", _OUTPUT, "unit__outputNode") == {"A": to_database(0.3)}
        assert _rows(db, "max_share_of_capacity", _OUTPUT, "unit__outputNode") == {
            "A": to_database(0.8), "B": to_database(None)}
    assert ("v90: group co2_max_period is now co2_max_annual; your own parameter co2_max_annual is kept as "
            "co2_max_annual_own") in printed
    assert "your own parameter co2_max_cumulative is kept as co2_max_cumulative_own_2" in printed


def test_a_database_of_an_old_version(tmp_path, tmp_path_factory) -> None:
    """Data version 25 (FlexTool 3.14): the off choice was *no_method*, and the total had no period map."""
    path = copy_db(at_version(tmp_path_factory, 25), tmp_path / "v25.sqlite")
    with open_database_mapping(url_of(path)) as db:
        _alternatives(db)
        for group in ("g", "off"):
            db.add_entity(entity_class_name="group", name=group)
        for alternative, method, annual, total in (("A", "period", 100.0, None), ("B", "price_period_total", _ANNUAL, 500.0)):
            _add(db, "group", "g", "co2_method", alternative, method)
            _add(db, "group", "g", "co2_max_period", alternative, annual)
            _add(db, "group", "g", "co2_max_total", alternative, total)
        _add(db, "group", "off", "co2_method", "A", "no_method")
        db.commit_session("v25 test data")
    _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        assert _definition(db, "version", "model")["parsed_value"] == FLEXTOOL_DB_VERSION
        assert _rows(db, "co2_method") == {"A": to_database("annual"), "B": to_database("price_annual_cumulative")}
        assert _rows(db, "co2_method", "off") == {"A": to_database("none")}
        assert _rows(db, "co2_max_annual") == {"A": to_database(100.0), "B": to_database(_ANNUAL)}
        assert _rows(db, "co2_max_cumulative") == {"A": to_database(None), "B": to_database(500.0)}
        assert set(_members(db, "co2_methods")) == {new for _old, new in _CHOICES}


def test_the_input_side_of_an_old_version_is_not_renamed_here(tmp_path, tmp_path_factory) -> None:
    """Data version 69 (FlexTool 4.0.1): input and output arcs had the same two names.  Step 70 gave those of the input
    a meaning and a name of their own (its minimum loses its value), step 90 renames those of the output."""
    path = copy_db(at_version(tmp_path_factory, 69), tmp_path / "v69.sqlite")
    with open_database_mapping(url_of(path)) as db:
        db.add_alternative(name="A")
        _add_unit(db, "unit__inputNode", "unit__outputNode")
        for cls, maximum, minimum in (("unit__inputNode", 0.7, 0.2), ("unit__outputNode", 0.8, 0.5)):
            _add(db, cls, _OUTPUT, "capacity_max_coeff", "A", maximum)
            _add(db, cls, _OUTPUT, "capacity_min_coeff", "A", minimum)
        db.commit_session("v69 test data")
    _upgrade(path)
    with open_database_mapping(url_of(path)) as db:
        def shares(cls: str) -> dict:
            return {pv["parameter_definition_name"]: pv["parsed_value"] for pv in db.find_parameter_values(entity_class_name=cls)}

        assert shares("unit__outputNode") == {"max_share_of_capacity": 0.8, "min_share_of_min_load": 0.5}
        assert shares("unit__inputNode") == {"input_share_max": 0.7}
