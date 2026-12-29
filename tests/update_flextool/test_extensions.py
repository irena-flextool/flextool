"""The extension tags of the shipped schema, the installed list of a database and the default fallback.

Design: ``specs/extensions/design.md`` §2 (user constraints: the ``constraint`` class and its parameters, every
``constraint_*_coeff`` on units, storages, connections and their flows), §3 (tags only in FlexTool's schema; the
installed list as ``flextool_extension:<name>`` metadata), §7 (a missing definition takes the shipped default) and
§12 (a tag names one extension, never a set).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from flextool._resources import package_data_path
from flextool.engine.input._db_reader import parameter_definition_default
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.extensions import (
    METADATA_PREFIX,
    SCHEMA_KEY,
    Extension,
    ExtensionTagError,
    import_sections,
    read_installed,
    shipped_tags,
    tag_section,
    uninstalled_items,
    with_dependencies,
    write_installed,
)

UC = "user_constraints"
RES = "reserves"
TP = "transfer_physics"
CI = "complex_investments"
ST = "stochastics"
CS = "complex_solves"


def _schema() -> dict:
    return json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8"))


def test_user_constraint_items_are_tagged() -> None:
    tags = shipped_tags()
    assert tags.dependencies == {UC: (), RES: (), TP: (), CI: (), ST: (), CS: ()}
    assert {cls for cls, ext in tags.classes.items() if ext == UC} == {"constraint"}
    for item in [("constraint", "sense"), ("constraint", "constant"), ("constraint", "constraint_period_method"),
                 ("unit", "constraint_capacity_coeff"), ("unit", "constraint_online_coeff"),
                 ("connection", "constraint_invested_capacity_coeff"),
                 ("unit__inputNode", "constraint_flow_coeff"), ("connection__node", "constraint_flow_coeff"),
                 ("storage", "constraint_state_coeff"), ("storage", "constraint_charge_coeff"),
                 # one extension, never a set: the capacity coeffs that also concern retirements and construction
                 ("unit", "constraint_retired_capacity_coeff"),
                 ("unit", "constraint_in_construction_capacity_coeff"),
                 ("unit", "constraint_cumulative_pre_built_capacity_coeff"),
                 ("storage", "constraint_energy_retired_capacity_coeff")]:
        assert tags.definitions[item] == UC, item
    # core: untagged
    for item in [("unit", "efficiency"), ("node", "inflow"), ("unit", "existing"), ("group", "co2_max_cumulative")]:
        assert item not in tags.definitions, item
    assert {e for e, ext in tags.value_list_entries.items() if ext == UC} == {
        ("senses", "equal"), ("senses", "greater_than"), ("senses", "less_than"),
        ("constraint_period_methods", "per_timestep"), ("constraint_period_methods", "period_total"),
        ("constraint_period_methods", "window_total")}
    # the parameter group of the constraint class holds only user-constraint definitions
    assert tags.parameter_groups["constraint"] == UC


def test_reserve_items_are_tagged() -> None:
    """Reserves (design §2): the ``reserve`` and ``upDown`` classes with every reserve relationship and its
    parameters, the ``reserve_methods`` and ``realization_release_methods`` lists and the non-synchronous limits."""
    tags = shipped_tags()
    assert {cls for cls, ext in tags.classes.items() if ext == RES} == {
        "reserve", "upDown", "reserve__upDown__group", "reserve__upDown__unit__node",
        "reserve__upDown__connection__node", "reserve__upDown__storage"}
    for item in [("reserve__upDown__group", "reserve_method"), ("reserve__upDown__group", "penalty_reserve"),
                 ("reserve__upDown__group", "reservation"), ("reserve__upDown__storage", "max_share"),
                 ("reserve__upDown__unit__node", "large_failure_ratio"),
                 ("reserve__upDown__connection__node", "reliability"),
                 ("group", "has_non_synchronous"), ("group", "non_synchronous_limit"),
                 ("group", "penalty_non_synchronous"), ("unit__outputNode", "is_non_synchronous"),
                 ("storage", "is_non_synchronous")]:
        assert tags.definitions[item] == RES, item
    assert {e for e, ext in tags.value_list_entries.items() if ext == RES} == {
        ("reserve_methods", m) for m in ("no_reserve", "timeseries_only", "dynamic_only", "large_failure_only",
                                         "timeseries_and_dynamic", "timeseries_and_large_failure",
                                         "dynamic_and_large_failure", "all")} | {
        ("realization_release_methods", m) for m in ("keep", "release")} | {
        ("large_failure_methods_unit", m) for m in (
            "whole_flow", "full_subunit_always", "full_subunit_when_online", "equal_subunit_share", "exact_subunit")} | {
        ("large_failure_methods_storage", m) for m in ("whole_flow", "full_subunit_always", "equal_subunit_share")}
    assert all(tags.definitions[(cls, "large_failure_method")] == RES for cls in ("unit", "storage"))
    # That of connections is core: N-1 security of transfer physics reads it too.
    assert ("connection", "large_failure_method") not in tags.definitions
    assert ("large_failure_methods_connection", "whole_flow") not in tags.value_list_entries
    assert tags.definitions[("reserve", "realization_release_method")] == RES
    assert tags.parameter_groups["reserve"] == RES
    # inertia is not reserves; the solve-detail reduction entries are complex solves (one tag per item)
    for item in [("group", "has_inertia"), ("group", "inertia_limit"), ("unit__outputNode", "inertia_constant")]:
        assert item not in tags.definitions, item
    assert tags.value_list_entries[("reduce_system_detail_methods", "reserves")] == CS
    assert "network" not in tags.parameter_groups


def test_transfer_physics_items_are_tagged() -> None:
    """Transfer physics (design §2): DC power flow; the group's ``transfer_method`` with its own list, while the
    connection's ``transfer_method`` and its list stay core."""
    tags = shipped_tags()
    assert {d for d, ext in tags.definitions.items() if ext == TP} == {
        ("connection", "reactance"), ("group", "base_MVA"), ("group", "reference_node"),
        ("group", "transfer_method"),
        ("group", "n_1_monitored_lines"), ("group", "penalty_n_1_overload"),
        ("connection", "post_outage_rating_ratio"), ("group", "n_1_outage_method"),
        ("solve", "reduce_network_detail_method"), ("solve", "n_1_solve_method")}
    # is_DC is core (owner decision): it feeds the non-synchronous limit (reserves) as well as the group override
    assert ("connection", "is_DC") not in tags.definitions
    assert TP not in tags.classes.values()
    assert ("connection", "transfer_method") not in tags.definitions
    assert tags.value_list_entries[("transfer_methods_group", "dc_power_flow_n_0")] == TP
    assert tags.value_list_entries[("reduce_network_detail_methods", "dc_power_flow")] == TP
    assert tags.value_list_entries[("n_1_solve_methods", "violated_constraints")] == TP
    assert tags.value_list_entries[("transfer_methods_group", "regular")] == TP
    assert ("transfer_methods", "regular") not in tags.value_list_entries


def test_complex_investment_items_are_tagged() -> None:
    """Complex investments and retirements (design §12, owner-approved split): retirements, lifetimes and end of
    life, life extension, salvage value, lead time, payback time, cumulative and group limits, capacity and energy
    margins, the age of existing capacity (``age_at_model_start``, ``build_year`` and ``model.start_year``, which only
    ``build_year`` reads) are the extension, and with them the ``retirement`` parameter group; plain investment stays
    core, and the ``invest_methods`` list is split by
    entry."""
    tags = shipped_tags()
    assert tags.titles[CI] == "Complex investments and retirements"
    assert CI not in tags.classes.values()
    for cls in ("unit", "connection", "storage"):
        for name in ("retire_max_period", "retire_max_total", "retire_min_period", "retire_min_total",
                     "cumulative_max_capacity", "cumulative_min_capacity", "lifetime_method", "end_of_life_method",
                     "life_extension_cost", "life_extension_years", "net_salvage_value", "construction_lead_time",
                     "construction_lead_time_method", "payback_time", "age_at_model_start", "build_year"):
            assert tags.definitions[(cls, name)] == CI, (cls, name)
        for name in ("invest_method", "invest_max_period", "invest_max_total", "invest_min_period",
                     "invest_min_total", "lifetime_technical", "discount_rate"):
            assert (cls, name) not in tags.definitions, (cls, name)
    for name in ("invest_method", "invest_max_period", "invest_max_total", "invest_min_period", "invest_min_total",
                 "retire_max_total", "cumulative_max_capacity", "capacity_margin_method",
                 "capacity_margin_absolute", "capacity_margin_relative", "penalty_capacity_margin"):
        assert tags.definitions[("group", name)] == CI, name
    for name in ("energy_margin_method", "energy_margin_adder", "energy_margin_multiplier"):
        assert tags.definitions[("node", name)] == CI, name
    assert tags.definitions[("model", "start_year")] == CI
    for item in [("unit", "invest_cost"), ("connection", "invest_cost"), ("storage", "invest_cost_energy"),
                 ("storage", "invest_cost_flow"), ("unit", "existing"),
                 ("storage", "number_of_existing_storages"), ("unit", "virtual_unitsize"),
                 ("model", "social_discount_rate"), ("model", "discount_offset_investment"),
                 ("model", "discount_offset_operations"), ("solve", "invest_periods"),
                 ("solve", "realized_invest_periods")]:
        assert item not in tags.definitions, item
    split = {value: tags.value_list_entries.get(("invest_methods", value)) for value in (
        "not_allowed", "invest_no_limit", "invest_period", "invest_total", "invest_period_total", "retire_no_limit",
        "retire_period", "retire_total", "retire_period_total", "invest_retire_no_limit", "invest_retire_period",
        "invest_retire_total", "invest_retire_period_total", "cumulative_limits")}
    assert [v for v, ext in split.items() if ext is None] == [
        "not_allowed", "invest_no_limit", "invest_period", "invest_total", "invest_period_total"]
    assert [v for v, ext in split.items() if ext == CI] == [
        "retire_no_limit", "retire_period", "retire_total", "retire_period_total", "invest_retire_no_limit",
        "invest_retire_period", "invest_retire_total", "invest_retire_period_total", "cumulative_limits"]
    for lst in ("group_invest_methods", "lifetime_methods", "end_of_life_methods", "construction_lead_time_methods",
                "capacity_margin_methods", "energy_margin_methods"):
        assert {ext for (name, _), ext in tags.value_list_entries.items() if name == lst} == {CI}, lst
    # the retirement group holds only the extension's items; the investment group holds core costs
    assert tags.parameter_groups["retirement"] == CI and "investment" not in tags.parameter_groups


def test_stochastic_and_complex_solve_items_are_tagged() -> None:
    """Stochastics: the branches, the realization and branching methods, the group's ``include_stochastics``.
    Complex solves: Benders, representative periods (with the ``*_blended_weights`` entries of
    ``storage_binding_methods``), the solve-level detail reduction (every entry, also those naming parts of other
    extensions).  Rolling and nested solves stay core, also the plans an upper solve hands down
    (``plans_to_lower_solve_periods``); neither extension depends on the other."""
    tags = shipped_tags()
    assert tags.titles[ST] == "Stochastics" and tags.titles[CS] == "Complex solves"
    assert tags.dependencies[ST] == () and tags.dependencies[CS] == ()
    assert {ST, CS}.isdisjoint(tags.classes.values())
    for item in [("solve", "stochastic_branches"), ("solve", "dispatch_realization_method"),
                 ("solve", "invest_solve_branching_method"), ("group", "include_stochastics")]:
        assert tags.definitions[item] == ST, item
    for item in [("solve", "decomposition"), ("solve", "benders_max_iter"), ("solve", "benders_tolerance"),
                 ("solve", "benders_in_out_weight"), ("group", "decomposition_method"),
                 ("timeset", "representative_period_weights"), ("solve", "representative_period_storage_window"),
                 ("group", "use_for_representative_periods"), ("solve", "reduce_system_detail_method"),
                 ("solve", "reduce_unit_detail_method")]:
        assert tags.definitions[item] == CS, item
    for item in [("solve", "contains_solves"), ("solve", "solve_mode"), ("solve", "rolling_solve_horizon"),
                 ("solve", "rolling_solve_jump"), ("solve", "realized_periods"), ("solve", "realized_invest_periods"),
                 ("solve", "new_stepduration"), ("timeset", "timeset_weights"), ("storage", "storage_nested_method"),
                 ("group", "co2_max_nested_method"), ("solve", "plans_to_lower_solve_periods"),
                 ("unit", "startup_method")]:
        assert item not in tags.definitions, item
    for lst, ext in (("dispatch_realization_methods", ST), ("invest_solve_branching_methods", ST),
                     ("decomposition_schemes", CS), ("decomposition_methods", CS),
                     ("reduce_system_detail_methods", CS), ("reduce_unit_detail_methods", CS)):
        assert {e for (name, _), e in tags.value_list_entries.items() if name == lst} == {ext}, lst
    assert tags.value_list_entries[("reduce_system_detail_methods", "reserves")] == CS
    assert ("reduce_system_detail_methods", "dc_power_flow") not in tags.value_list_entries
    binding = {v: e for (name, v), e in tags.value_list_entries.items() if name == "storage_binding_methods"}
    assert binding == {v: CS for v in ("bind_forward_only_blended_weights", "bind_within_period_blended_weights",
                                       "bind_within_solve_blended_weights")}
    assert ("startup_methods", "linear_fix_in_uc") not in tags.value_list_entries
    assert ("co2_max_nested_methods", "cap_from_upper_level") not in tags.value_list_entries
    assert "solve_advanced" not in tags.parameter_groups


def test_a_single_definition_rule_tags_only_that_class() -> None:
    schema = {"entity_classes": [["a", []], ["b", []]],
              "parameter_definitions": [["a", "p", None, None, "", None], ["b", "p", None, None, "", None]],
              "parameter_value_lists": []}
    section = tag_section(schema, (Extension("ext_a", "A", definitions=(("a", "p"),)),))
    assert section["parameter_definitions"] == [["a", "p", "ext_a"]]
    with pytest.raises(ExtensionTagError, match="names definition a.q"):
        tag_section(schema, (Extension("ext_a", "A", definitions=(("a", "q"),)),))


def test_every_coeff_on_every_class_is_tagged() -> None:
    """Each ``constraint_*_coeff`` definition of the schema, whatever its class, is in user constraints."""
    coeffs = {(r[0], r[1]) for r in _schema()["parameter_definitions"]
              if r[1].startswith("constraint_") and r[1].endswith("_coeff")}
    assert coeffs  # units, storages, connections and their flows have them
    assert {r[0] for r in _schema()["parameter_definitions"] if (r[0], r[1]) in coeffs} >= {
        "unit", "connection", "storage", "unit__inputNode", "unit__outputNode", "connection__node"}
    assert all(shipped_tags().definitions[c] == UC for c in coeffs)


def test_shipped_section_matches_the_rules() -> None:
    """``sync_master_json_template`` writes the section from :data:`EXTENSIONS`; the shipped file is current."""
    data = _schema()
    assert data[SCHEMA_KEY] == tag_section(import_sections(data))


def test_rules_class_dimensions_conflicts_and_dependencies() -> None:
    # ``r`` (a relationship of the relationship ``a__b``) comes first: it takes ``a``'s tag through two levels
    schema = {
        "entity_classes": [["r", ["a__b", "c"]], ["a", []], ["b", []], ["a__b", ["a", "b"]], ["c", []]],
        "parameter_definitions": [["a", "p", None, None, "", "ga"], ["a__b", "q", None, None, "", "ga"],
                                  ["b", "x_coeff", None, None, "", "mixed"], ["c", "r", None, None, "", "mixed"]],
        "parameter_value_lists": [["l", "one"], ["l", "two"], ["m", "only"]],
    }
    ext_a = Extension("ext_a", "A", classes=("a",), value_list_entries=(("l", "two"),))
    ext_b = Extension("ext_b", "B", depends_on=("ext_a",), definition_patterns=("*_coeff",), value_lists=("m",))
    section = tag_section(schema, (ext_b, ext_a))
    assert section == {
        "registry": [["ext_a", "A", []], ["ext_b", "B", ["ext_a"]]],
        # a relationship class with a tagged dimension takes its tag, with its definitions
        "entity_classes": [["a", "ext_a"], ["a__b", "ext_a"], ["r", "ext_a"]],
        "parameter_definitions": [["a", "p", "ext_a"], ["a__b", "q", "ext_a"], ["b", "x_coeff", "ext_b"]],
        "parameter_value_lists": [["l", "two", "ext_a"], ["m", "only", "ext_b"]],
        # ``ga`` holds only ext_a definitions; ``mixed`` holds an ext_b and a core one, so it stays core
        "parameter_groups": [["ga", "ext_a"]],
    }
    # two extensions on one item
    with pytest.raises(ExtensionTagError, match="tagged both"):
        tag_section(schema, (ext_a, Extension("ext_c", "C", definition_patterns=("p",))))
    with pytest.raises(ExtensionTagError, match="not in the schema"):
        tag_section(schema, (Extension("ext_c", "C", classes=("nope",)),))
    with pytest.raises(ExtensionTagError, match="matches no definition"):
        tag_section(schema, (Extension("ext_c", "C", definition_patterns=("*_coef",)),))
    with pytest.raises(ExtensionTagError, match="unknown"):
        tag_section(schema, (Extension("ext_c", "C", depends_on=("nope",)),))
    with pytest.raises(ExtensionTagError, match="cycle"):
        tag_section(schema, (Extension("x", "X", depends_on=("y",)), Extension("y", "Y", depends_on=("x",))))
    deps = {"a": (), "b": ("a",), "c": ("b",), "d": ()}
    assert with_dependencies(["c"], deps) == {"a", "b", "c"}
    assert with_dependencies(["d", "b"], deps) == {"a", "b", "d"}
    assert with_dependencies([UC]) == {UC}


def test_uninstalled_items() -> None:
    nothing = uninstalled_items([UC, RES, TP, CI, ST, CS])
    assert not (nothing.classes or nothing.definitions or nothing.value_list_entries or nothing.parameter_groups)
    missing = uninstalled_items([RES, TP, CI, ST, CS])
    assert missing.classes == {"constraint"}
    assert ("constraint", "sense") in missing.definitions and ("unit", "efficiency") not in missing.definitions
    assert ("senses", "equal") in missing.value_list_entries
    assert missing.parameter_groups == {"constraint"}
    core = uninstalled_items([])
    assert core.classes >= {"constraint", "reserve", "upDown", "reserve__upDown__storage"}
    assert {("connection", "reactance"), ("group", "transfer_method")} <= core.definitions
    assert ("connection", "transfer_method") not in core.definitions
    assert core.parameter_groups == {"constraint", "reserve", "retirement"}


def test_tags_never_reach_a_database(schema_db_url: str) -> None:
    """``initialize_database`` imports the shipped schema without its extension section (it would be an unknown
    ``import_data`` keyword); the new database has every class and no tag anywhere: the only metadata that names
    an extension is its installed list."""
    with open_database_mapping(schema_db_url) as db:
        assert "constraint" in {c["name"] for c in db.get_items("entity_class")}
        assert [md["name"] for md in db.get_items("metadata") if UC in str(md["name"]) + str(md["value"])] == [
            METADATA_PREFIX + UC]
    assert SCHEMA_KEY not in import_sections(_schema())


def _copy(url: str, path: Path) -> str:
    shutil.copy2(url.removeprefix("sqlite:///"), path)
    return f"sqlite:///{path.resolve().as_posix()}"


def test_installed_list_round_trip(tmp_path: Path) -> None:
    from flextool.update_flextool.initialize_database import initialize_database

    path = tmp_path / "db.sqlite"
    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path), extensions=())
    url = f"sqlite:///{path.resolve().as_posix()}"
    with open_database_mapping(url) as db:
        assert read_installed(db) == frozenset()
        assert write_installed(db, [UC]) == {UC}
        assert write_installed(db, [UC]) == frozenset()   # idempotent
        db.commit_session("installed")
    with open_database_mapping(url) as db:
        assert read_installed(db) == {UC}
        names = [md["name"] for md in db.get_items("metadata") if str(md["name"]).startswith(METADATA_PREFIX)]
        assert names == [METADATA_PREFIX + UC]
        with pytest.raises(ExtensionTagError, match="unknown"):
            write_installed(db, ["no_such_extension"])


def test_definition_default_falls_back_to_the_shipped_schema(schema_db_url: str, tmp_path: Path) -> None:
    """``constraint.sense`` defaults to ``equal`` and ``constraint.constant`` to 0.0 in the shipped schema
    (``spinedb_schema.json``); a database without the ``constraint`` class gives the same defaults, and a definition
    the schema does not know stays None."""
    url = _copy(schema_db_url, tmp_path / "db.sqlite")
    with open_database_mapping(url) as db:
        assert parameter_definition_default(db, "constraint", "sense") == "equal"
        db.remove_items("entity_class", *[c["id"] for c in db.get_items("entity_class") if c["name"] == "constraint"])
        db.commit_session("no constraint class")
    with open_database_mapping(url) as db:
        assert not db.find_parameter_definitions(entity_class_name="constraint", name="sense")
        assert parameter_definition_default(db, "constraint", "sense") == "equal"
        assert parameter_definition_default(db, "constraint", "constant") == 0.0
        assert parameter_definition_default(db, "constraint", "fee_above") is None
        assert parameter_definition_default(db, "unit", "no_such_parameter") is None
