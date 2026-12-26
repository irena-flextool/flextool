"""A database without an extension builds the same LP as the full database.

Design: ``specs/extensions/design.md`` §1, §7, §11, §12.  The full database is ``tests/fixtures/tests.json`` (built
and migrated by the session ``test_db_url``) without its values of the complex-investments, stochastics and
complex-solves definitions (*plain*: its investment scenarios set ``lifetime_method`` *reinvest_automatic*, which
takes the default *reinvest_choice* there, so they become plain investments), and with
the rolling dispatch ``dispatch_fullYear_roll`` shortened to fewer rolls (horizon 36 h, jump 24 h); each twin is a copy of it from which every item the shipped schema tags with the
removed extensions is taken out — their classes (with entities and values), definitions, value-list entries (and the
lists they empty) and parameter groups — and whose installed list names only the other extensions:

- without user constraints: the ``constraint`` class, every ``constraint_*_coeff``, ``senses`` and
  ``constraint_period_methods``;
- without reserves: ``reserve``, ``upDown`` and the four ``reserve__upDown__*`` classes, the non-synchronous
  limits, ``reserve_methods``;
- without transfer physics: ``reactance``, ``base_MVA``, ``reference_node``, the group's ``transfer_method`` with
  ``transfer_methods_group``, ``candidate_precapacity_to_avoid_big_m`` (the connection's ``is_DC`` is core);
- without complex investments: the retirement and cumulative limits, ``lifetime_method``, ``end_of_life_method``,
  life extension, ``net_salvage_value``, construction lead time, ``payback_time``, the age of existing capacity
  (``age_at_model_start``, ``build_year``, ``model.start_year``) with the ``retirement`` group, the group investment limits, capacity
  and energy margins, their lists, and the retire / invest_retire / cumulative_limits entries of ``invest_methods``
  (the list keeps not_allowed, invest_no_limit, invest_period, invest_total, invest_period_total);
- without stochastics: ``stochastic_branches``, ``dispatch_realization_method``, ``invest_solve_branching_method``,
  ``include_stochastics`` and their lists;
- without complex solves: Benders (``decomposition``, ``benders_*``, the group's ``decomposition_method``),
  representative periods (``representative_period_weights``, ``representative_period_storage_window``,
  ``use_for_representative_periods``, the ``*_blended_weights`` entries of ``storage_binding_methods``), the
  solve-level detail reduction (``contains_solves``, ``plans_to_lower_solve_periods`` and the rolling solve stay, so
  the nested storage solve ``storage_fullYear_6h`` still hands its battery plan to the rolling dispatch);
- core only: all of them.

Each scenario below has no value of the removed extensions, so its twin is the full database with those parameters
unset: every built LP must be byte-identical (the engine reads a missing class or definition from the shipped
schema).

On the full database, the scenarios that use an extension still build it: ``coal_chp`` has the user constraint
``coal_chp_fix`` (``process_constraint_equal`` rows), ``network_coal_wind_reserve`` the upward reserve of its group
(``reserveBalance_timeseries_eq`` rows), the case-14 ``dc_opf_test`` its DC power flow (``dc_flow_eq`` rows and one
``dc_reference_angle_eq``), ``coal_retire`` (``invest_method`` *retire_total* with ``retire_max_total``) its
retirement (``v_divest_p`` columns, the ``maxDivest_entity_total`` row), ``capacity_margin`` its capacity margin
(``capacityMargin`` rows) and ``wind_battery_invest_lifetime_renew`` (a 5-year wind lifetime, ``lifetime_method``
*reinvest_automatic*) an LP other than the plain one (the default *reinvest_choice*), the stochastic 2-day dispatch
its forecast branches (``v_flow`` columns of more than one period), the LH2 investment its Benders decomposition and
``lh2_three_region_rp_invest`` its representative periods (``rp_inter_period_*`` rows); the nested chain hands the
battery plan (``node_balance_fix_quantity_eq_lower`` rows) also without complex solves.  An age of the existing
``coal_plant`` of ``multi_year`` (500 MW, ``lifetime_technical`` 30) still runs on the full database and ends that
capacity earlier: ``age_at_model_start`` 25, or ``build_year`` 1995 with ``model.start_year`` 2020, builds the same
LP, other than the plain one (age 0, new at the model start).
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
    remove_schema_items,
    shipped_tags,
    uninstalled_items,
    write_installed,
)
from tests.engine import _solve_copy_models as scm
from tests.engine._lp_rows import lp_snapshot

UC, RES, TP, CI = "user_constraints", "reserves", "transfer_physics", "complex_investments"
ST, CS = "stochastics", "complex_solves"
ALL = (CI, CS, RES, ST, TP, UC)
#: The nested chain invest -> storage -> rolling dispatch; the storage solve hands its battery plan
#: (``plans_to_lower_solve_periods``, ``storage_nested_method`` *fix_quantity*).
NESTED = "multi_fullYear_battery_nested_24h_invest_one_solve"

#: ``(removed extensions, scenario of the plain database with no value of them)``: a plain investment chain over four
#: periods and a plain two-period investment (no extension), a network dispatch with reserves (no user constraint,
#: no DC power flow), a CHP with a user constraint (no reserve), a nested chain (with a user constraint) and a rolling
#: dispatch.
CASES = (
    ((UC,), "multi_year"),
    ((UC,), "network_coal_wind_reserve"),
    ((RES,), "multi_year"),
    ((RES,), "coal_chp"),
    ((TP,), "network_coal_wind_reserve"),
    ((CI,), "multi_year"),
    ((CI,), "y2020_2029_2x5y"),
    ((ST,), "multi_year"),
    ((CS,), NESTED),
    (ALL, "multi_year"),
    (ALL, "y2020_2029_2x5y"),
    ((CI, CS, RES, ST, TP), NESTED),     # its battery tie is a user constraint
    (ALL, "fullYear_roll"),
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
        remove_schema_items(db, items)
        db.remove_items("metadata", *[md["id"] for md in db.get_items("metadata")
                                      if md["name"] in {METADATA_PREFIX + name for name in removed}])
        write_installed(db, keep)
        db.commit_session(f"Removed the extensions {', '.join(removed)}")


def _schema_of(url: str) -> tuple[set, set, set]:
    with open_database_mapping(url) as db:
        return ({c["name"] for c in db.get_items("entity_class")},
                {(d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition")},
                {(v["parameter_value_list_name"], v["parsed_value"]) for v in db.get_items("list_value")})


def _without_values_of(url: str, removed: tuple[str, ...]) -> None:
    """Remove from the database at *url* every parameter value of a definition tagged with one of the extensions
    *removed* (the definitions stay)."""
    definitions = shipped_tags().definitions
    with open_database_mapping(url) as db:
        db.remove_items("parameter_value", *[v["id"] for v in db.get_items("parameter_value")
                                             if definitions.get((v["entity_class_name"],
                                                                 v["parameter_definition_name"])) in removed])
        db.commit_session(f"Removed the values of {', '.join(removed)}")


def _set_values(url: str, values: list[tuple[str, str, str, str, float]]) -> None:
    """Set the constant *values* ``(class, entity, parameter, alternative, value)`` of the database at *url*."""
    from spinedb_api import to_database

    with open_database_mapping(url) as db:
        for cls, entity, param, alternative, value in values:
            item = db.get_item("parameter_value", entity_class_name=cls, entity_byname=(entity,),
                               parameter_definition_name=param, alternative_name=alternative)
            raw, value_type = to_database(value)
            db.update_item("parameter_value", id=item["id"], value=raw, type=value_type)
        db.commit_session("Set values")


@pytest.fixture(scope="module")
def plain_db(test_db_url: str, tmp_path_factory: pytest.TempPathFactory) -> str:
    """The full database without its values of the complex-investments, stochastics and complex-solves definitions,
    with fewer rolls in the rolling dispatch."""
    url = _copy(test_db_url, tmp_path_factory.mktemp("ext_plain") / "plain.sqlite")
    _without_values_of(url, (CI, ST, CS))
    _set_values(url, [("solve", "dispatch_fullYear_roll", "rolling_solve_horizon", "dispatch_fullYear_roll", 36.0),
                      ("solve", "dispatch_fullYear_roll", "rolling_solve_jump", "dispatch_fullYear_roll", 24.0)])
    return url


@pytest.fixture(scope="module")
def twins(plain_db: str, tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, ...], str]:
    folder = tmp_path_factory.mktemp("ext_twin")
    out = {}
    for n, removed in enumerate(sorted({removed for removed, _ in CASES})):
        out[removed] = _copy(plain_db, folder / f"twin_{n}.sqlite")
        _without(out[removed], removed)
    return out


@pytest.fixture(scope="module")
def full_builds(plain_db: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, list]:
    """The LPs of each scenario of :data:`CASES` built from the plain full database, once."""
    folder = tmp_path_factory.mktemp("ext_full")
    return {scenario: scm.run_capturing(plain_db, scenario, folder / scenario)[0]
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
    assert not {("connection", "reactance"), ("group", "base_MVA"),
                ("group", "transfer_method"), ("group", "reference_node")} & definitions
    assert {("connection", "transfer_method"), ("connection", "is_DC")} <= definitions
    assert not {e for e in entries if e[0] == "transfer_methods_group"}
    classes, definitions, entries = _schema_of(twins[(CI,)])
    assert not {("unit", "retire_max_total"), ("unit", "lifetime_method"), ("storage", "payback_time"),
                ("group", "invest_method"), ("group", "invest_max_total"), ("group", "capacity_margin_method"),
                ("node", "energy_margin_method"), ("connection", "construction_lead_time"),
                ("unit", "age_at_model_start"), ("connection", "build_year"), ("storage", "age_at_model_start"),
                ("model", "start_year")} & definitions
    assert {("unit", "invest_method"), ("unit", "invest_max_total"), ("unit", "lifetime_technical"),
            ("storage", "invest_max_period"), ("model", "social_discount_rate")} <= definitions
    assert {v for lst, v in entries if lst == "invest_methods"} == {
        "not_allowed", "invest_no_limit", "invest_period", "invest_total", "invest_period_total"}
    assert not {e for e in entries if e[0] in ("lifetime_methods", "group_invest_methods", "capacity_margin_methods")}
    with open_database_mapping(twins[(CI,)]) as db:
        assert "retirement" not in {g["name"] for g in db.get_items("parameter_group")}
    classes, definitions, entries = _schema_of(twins[(ST,)])
    assert not {("solve", "stochastic_branches"), ("solve", "dispatch_realization_method"),
                ("solve", "invest_solve_branching_method"), ("group", "include_stochastics")} & definitions
    assert not {e for e in entries if e[0] in ("dispatch_realization_methods", "invest_solve_branching_methods")}
    assert ("solve", "decomposition") in definitions
    classes, definitions, entries = _schema_of(twins[(CS,)])
    assert not {("solve", "decomposition"), ("solve", "benders_max_iter"), ("group", "decomposition_method"),
                ("timeset", "representative_period_weights"), ("group", "use_for_representative_periods"),
                ("solve", "reduce_system_detail_method"), ("solve", "reduce_unit_detail_method")} & definitions
    assert {("solve", "contains_solves"), ("solve", "rolling_solve_horizon"), ("solve", "stochastic_branches"),
            ("solve", "plans_to_lower_solve_periods"), ("storage", "storage_nested_method")} <= definitions
    assert not {e for e in entries if e[0] in ("reduce_system_detail_methods", "decomposition_schemes")}
    assert not {e for e in entries if e[0] == "storage_binding_methods" and e[1].endswith("_blended_weights")}
    assert ("storage_binding_methods", "bind_within_period") in entries
    classes, definitions, _ = _schema_of(twins[ALL])
    assert not {"constraint", "reserve"} & classes
    assert not {("connection", "reactance"), ("group", "transfer_method"), ("unit", "lifetime_method"),
                ("solve", "stochastic_branches"), ("solve", "decomposition")} & definitions
    assert {("unit", "efficiency"), ("solve", "plans_to_lower_solve_periods")} <= definitions        # core stays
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


def test_nested_chain_hands_its_plan_without_complex_solves(full_builds) -> None:
    """The rolling dispatch under ``storage_fullYear_6h`` holds the battery at the planned level: the plan is
    handed down although the twins ``(CS,)`` and core-but-user-constraints (byte-identical to this build) lack
    complex solves."""
    rows = [r for _, mps, _ in full_builds[NESTED] for r in lp_snapshot().parse_mps(mps).rows]
    assert any(r.startswith("node_balance_fix_quantity_eq_lower[") for r in rows)


def test_user_constraint_runs_on_the_full_database(full_builds) -> None:
    rows = lp_snapshot().parse_mps(full_builds["coal_chp"][0][1]).rows
    assert any(r.startswith("process_constraint_equal[coal_chp_fix,") for r in rows)


def test_reserves_run_on_the_full_database(full_builds) -> None:
    rows = lp_snapshot().parse_mps(full_builds["network_coal_wind_reserve"][0][1]).rows
    assert any(r.startswith("reserveBalance_timeseries_eq") for r in rows)


@pytest.fixture(scope="module")
def original_builds(test_db_url: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, list]:
    """The LPs of the scenarios that use complex investments, built from the full database as it is."""
    folder = tmp_path_factory.mktemp("ext_original")
    full = _copy(test_db_url, folder / "full.sqlite")
    return {scenario: scm.run_capturing(full, scenario, folder / scenario)[0]
            for scenario in ("coal_retire", "capacity_margin", "wind_battery_invest_lifetime_renew")}


def test_complex_investments_run_on_the_full_database(original_builds, plain_db: str, tmp_path: Path) -> None:
    retire = lp_snapshot().parse_mps(original_builds["coal_retire"][0][1])
    assert any(c.startswith("v_divest_p[") for c in retire.cols)
    assert any(r.startswith("maxDivest_entity_total") for r in retire.rows)
    margin = lp_snapshot().parse_mps(original_builds["capacity_margin"][0][1]).rows
    assert any(r.startswith("capacityMargin[") for r in margin)
    # reinvest_automatic (the full database) and the default reinvest_choice (plain) build different LPs
    plain, _ = scm.run_capturing(plain_db, "wind_battery_invest_lifetime_renew", tmp_path / "plain")
    assert ([mps.read_bytes() for _, mps, _ in original_builds["wind_battery_invest_lifetime_renew"]]
            != [mps.read_bytes() for _, mps, _ in plain])


def _with_values(url: str, values: list[tuple[str, str, str, float]]) -> None:
    """Add constant *values* ``(class, entity, parameter, value)`` in the alternative ``coal_invest`` of
    ``multi_year`` to the database at *url*."""
    from spinedb_api import to_database

    with open_database_mapping(url) as db:
        for cls, entity, param, value in values:
            raw, value_type = to_database(value)
            db.add_parameter_value_item(entity_class_name=cls, entity_byname=(entity,), parameter_definition_name=param,
                                        alternative_name="coal_invest", value=raw, type=value_type)
        db.commit_session("Added the age of the existing coal_plant")


def test_age_of_existing_capacity_runs_on_the_full_database(plain_db: str, full_builds, tmp_path: Path) -> None:
    built = {}
    for name, values in (("age", [("unit", "coal_plant", "age_at_model_start", 25.0)]),
                         ("build_year", [("unit", "coal_plant", "build_year", 1995.0),
                                         ("model", "flexTool", "start_year", 2020.0)])):
        url = _copy(plain_db, tmp_path / f"{name}.sqlite")
        _with_values(url, values)
        built[name] = [mps.read_bytes() for _, mps, _ in scm.run_capturing(url, "multi_year", tmp_path / name)[0]]
        assert built[name]
    assert built["age"] == built["build_year"]
    assert built["age"] != [mps.read_bytes() for _, mps, _ in full_builds["multi_year"]]


def test_stochastics_run_on_the_full_database(stochastic_db_url: str, tmp_path: Path) -> None:
    full = _copy(stochastic_db_url, tmp_path / "stochastics.sqlite")
    built, _ = scm.run_capturing(full, "2_day_stochastic_dispatch", tmp_path / "run")
    periods = {c.split(",")[-2] for c in lp_snapshot().parse_mps(built[0][1]).cols if c.startswith("v_flow[")}
    assert len(periods) > 1, periods  # the forecast branches


def test_benders_runs_on_the_full_database(lh2_db_url: str, tmp_path: Path) -> None:
    from flextool.engine import run_chain_from_db

    full = _copy(lh2_db_url, tmp_path / "lh2.sqlite")
    steps = run_chain_from_db(full, "lh2_three_region_invest", work_folder=tmp_path / "run")
    assert steps["lh2_invest"].is_benders


def test_representative_periods_run_on_the_full_database(lh2_rp_invest_db_url: str, tmp_path: Path) -> None:
    full = _copy(lh2_rp_invest_db_url, tmp_path / "rp.sqlite")
    built, _ = scm.run_capturing(full, "lh2_three_region_rp_invest", tmp_path / "run")
    assert any(r.startswith("rp_inter_period_") for r in lp_snapshot().parse_mps(built[0][1]).rows)


def test_dc_power_flow_runs_on_the_full_database(case14_db_url: str, tmp_path: Path) -> None:
    full = _copy(case14_db_url, tmp_path / "case14.sqlite")
    with open_database_mapping(full) as db:
        assert TP in read_installed(db)
    built, _ = scm.run_capturing(full, "dc_opf_test", tmp_path / "run")
    rows = lp_snapshot().parse_mps(built[0][1]).rows
    assert any(r.startswith("dc_flow_eq") for r in rows)
    assert sum(r.startswith("dc_reference_angle_eq") for r in rows) == 1
